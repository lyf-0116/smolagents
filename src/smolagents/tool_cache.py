#!/usr/bin/env python
# coding=utf-8
# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Canonical tool-call caching, deduplication and consistency primitives.

When an AI data assistant exposes the same internal tools to both a
[`CodeAgent`][smolagents.CodeAgent] (the model writes Python that calls the
tools) and a [`ToolCallingAgent`][smolagents.ToolCallingAgent] (the model emits
direct tool calls), several failures show up around tool execution:

- The model repeats the same query twice in one turn, or asks it again in the
  next turn; every repetition reaches the billed downstream service.
- A read served from a stale cache after a write (write order then read still
  returns the pre-write value).
- Two agent entry points build different cache keys for identical arguments, so
  one side hits while the other misses and calls the downstream again.
- A cache owned by one agent is not visible to the other agent sharing the same
  tool; clearing one side leaves the other side stale.
- Results from a previous task/customer leak into a new task.
- Time-sensitive data (e.g. exchange rates) must be refreshed after a TTL.
- Image steps need stable, content-addressed artifacts and truthful memory
  records instead of a hard-coded "stored image" note.

This module provides the single coordination point that both agent execution
paths funnel through when a [`ToolCallCache`] is attached to an agent (or
directly to a [`Tool`][smolagents.Tool]):

- [`canonical_tool_key`] builds one stable key for a tool name and arguments,
  independent of argument insertion order and of whether the arguments arrived
  as Python objects from executed code or as JSON-parsed tool-call arguments.
- [`ToolCallCache`] memoizes read results, coalesces concurrent identical calls
  (in-flight deduplication), supports a controllable TTL clock, tag-based
  invalidation on writes, per-task namespaces and shared clearing.
- [`ArtifactStore`] stores images content-addressed (SHA-256), so rerunning an
  image step with identical pixels reuses the same artifact and never produces
  a phantom "stored image" record.

The cache is opt-in: without attaching one, tool execution behaves exactly as
before.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

import PIL.Image


if TYPE_CHECKING:
    from .tools import Tool


__all__ = [
    "ArtifactRef",
    "ArtifactStore",
    "CacheEntry",
    "ToolCallCache",
    "canonical_tool_key",
]


_KEY_SEPARATOR = "\x1f"


class _Missing:
    """Sentinel for absent cache entries."""

    _instance: "_Missing | None" = None

    def __new__(cls) -> "_Missing":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "MISSING"


MISSING = _Missing()


def _stable_sort_key(value: Any) -> tuple[str, str]:
    return (type(value).__name__, str(value))


def _image_fingerprint(image: PIL.Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _freeze(value: Any) -> Any:
    """Convert arbitrary Python values into a JSON-friendly, order-stable form.

    The goal is key parity between the CodeAgent path (native Python arguments
    evaluated from model-written code) and the ToolCallingAgent path (arguments
    parsed from the model's JSON tool call). Plain JSON types pass through;
    containers are normalized recursively so key insertion order and
    list/tuple distinctions do not change the key.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, PIL.Image.Image):
        return {"__smol_image__": _image_fingerprint(value)}
    if isinstance(value, bytes):
        return {"__smol_bytes__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): _freeze(item) for key, item in sorted(value.items(), key=lambda item: _stable_sort_key(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_freeze(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(
            (_freeze(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True, default=str)
        )
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return _freeze(value.to_dict())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return {key: _freeze(item) for key, item in vars(value).items() if not key.startswith("_")}
    return repr(value)


def canonical_tool_key(
    tool_name: str,
    arguments: Any = None,
    *,
    args: Sequence[Any] = (),
    namespace: str = "default",
) -> str:
    """Build the single canonical cache key for a tool invocation.

    Args:
        tool_name: Name of the tool being called.
        arguments: Keyword arguments (typically a dict). Insertion order of
            mapping keys is ignored.
        args: Positional arguments, if any.
        namespace: Task/session/customer scope. The same logical query in two
            namespaces gets different keys so tasks never share cached data.

    Returns:
        A stable string of the form ``"<namespace>\\x1f<tool_name>\\x1f<sha256>"``.
    """
    payload = {
        "tool": tool_name,
        "args": _freeze(list(args)),
        "kwargs": _freeze(arguments if arguments is not None else {}),
    }
    blob = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return f"{namespace}{_KEY_SEPARATOR}{tool_name}{_KEY_SEPARATOR}{digest}"


@dataclass
class CacheEntry:
    """One cached tool result."""

    key: str
    value: Any
    created_at: float
    expires_at: float | None
    tags: frozenset[str] = field(default_factory=frozenset)
    hits: int = 0

    def is_fresh(self, now: float) -> bool:
        return self.expires_at is None or now < self.expires_at


class _InflightCall:
    """Coalescing handle for concurrent identical calls."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._result: Any = None
        self._exception: BaseException | None = None

    def succeed(self, result: Any) -> None:
        self._result = result
        self._event.set()

    def fail(self, exception: BaseException) -> None:
        self._exception = exception
        self._event.set()

    def wait(self) -> Any:
        self._event.wait()
        if self._exception is not None:
            raise self._exception
        return self._result


@dataclass(frozen=True)
class ArtifactRef:
    """Stable reference to a content-addressed stored artifact."""

    artifact_id: str
    sha256: str
    path: Path
    media_type: str
    width: int
    height: int
    size_bytes: int
    created: bool

    def observation_line(self) -> str:
        verb = "Stored new image artifact" if self.created else "Reused image artifact"
        return (
            f"{verb} {self.artifact_id} ({self.media_type}, {self.width}x{self.height}, "
            f"{self.size_bytes} bytes, sha256={self.sha256[:16]}…) at {self.path}"
        )


class ArtifactStore:
    """Content-addressed storage for image artifacts.

    Images are written to ``root/<sha256>.png``. Storing identical pixels twice
    resolves to the same :class:`ArtifactRef` with ``created=False`` and never
    writes a second file, which keeps reruns of an image step from producing
    duplicate "stored image" memory records or handing the model a stale image
    path.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._refs: dict[str, ArtifactRef] = {}

    @staticmethod
    def _as_pil_image(image: Any) -> PIL.Image.Image:
        if hasattr(image, "to_raw") and callable(image.to_raw):
            raw = image.to_raw()
            if isinstance(raw, PIL.Image.Image):
                return raw
        if isinstance(image, PIL.Image.Image):
            return image
        if isinstance(image, bytes):
            return PIL.Image.open(BytesIO(image))
        if isinstance(image, (str, Path)):
            return PIL.Image.open(image)
        raise TypeError(f"ArtifactStore cannot store image of type {type(image).__name__}")

    def put_image(self, image: Any) -> ArtifactRef:
        """Store an image (PIL image, AgentImage, bytes or path) and return its ref."""
        pil_image = self._as_pil_image(image)
        buffer = BytesIO()
        pil_image.save(buffer, format="PNG")
        data = buffer.getvalue()
        sha256 = hashlib.sha256(data).hexdigest()
        path = self.root / f"{sha256}.png"

        with self._lock:
            created = not path.exists()
            if created:
                temporary_path = path.with_name(f".{sha256[:16]}.{os.getpid()}.tmp")
                temporary_path.write_bytes(data)
                os.replace(temporary_path, path)
            with PIL.Image.open(BytesIO(data)) as opened:
                width, height = opened.size
            ref = ArtifactRef(
                artifact_id=sha256[:16],
                sha256=sha256,
                path=path,
                media_type="image/png",
                width=width,
                height=height,
                size_bytes=len(data),
                created=created,
            )
            self._refs[sha256] = ref
            return ref

    def get(self, artifact_id: str) -> ArtifactRef:
        for ref in self._refs.values():
            if ref.artifact_id == artifact_id or ref.sha256 == artifact_id:
                return ref
        path = Path(artifact_id)
        if path.exists():
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            return ArtifactRef(
                artifact_id=sha256[:16],
                sha256=sha256,
                path=path,
                media_type="image/png",
                width=0,
                height=0,
                size_bytes=path.stat().st_size,
                created=False,
            )
        raise KeyError(f"Unknown artifact {artifact_id!r}")

    def load_image(self, artifact: str | ArtifactRef) -> PIL.Image.Image:
        ref = artifact if isinstance(artifact, ArtifactRef) else self.get(artifact)
        return PIL.Image.open(ref.path)

    def refs(self) -> list[ArtifactRef]:
        with self._lock:
            return list(self._refs.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._refs)


class ToolCallCache:
    """Shared canonical cache and in-flight dedup coordinator for tool calls.

    One instance can be attached to several agents (and the shared tool objects
    they use), so the CodeAgent Python path and the ToolCallingAgent direct-call
    path compute the same keys and observe the same entries and invalidations.
    Use a distinct ``namespace`` (typically the task or customer id) for each
    independent task to prevent cross-task result leakage.

    Args:
        namespace: Scope prepended to every key. Caches with different
            namespaces are fully isolated.
        ttl: Default time-to-live in clock seconds for cached results. ``None``
            (the default) keeps entries until they are invalidated or the cache
            is cleared. Individual tools may override with their
            ``cache_ttl`` attribute.
        clock: Zero-argument callable returning the current time in seconds.
            Defaults to :func:`time.monotonic`; tests inject a fake clock to
            pin time-sensitive refresh behavior without sleeping.
        max_entries: Optional maximum number of entries. Expired entries are
            removed first, then the oldest entries are evicted.
        artifacts: Optional :class:`ArtifactStore` used by the ToolCallingAgent
            image bookkeeping to record content-addressed image artifacts.
    """

    def __init__(
        self,
        *,
        namespace: str = "default",
        ttl: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_entries: int | None = None,
        artifacts: ArtifactStore | None = None,
    ) -> None:
        self.namespace = namespace
        self.default_ttl = ttl
        self._clock = clock
        self.max_entries = max_entries
        self.artifacts = artifacts
        self._lock = threading.RLock()
        self._entries: dict[str, CacheEntry] = {}
        self._inflight: dict[str, _InflightCall] = {}
        self.downstream_calls = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def key_for(self, tool_name: str, arguments: Any = None, *, args: Sequence[Any] = ()) -> str:
        """Return the canonical key for a tool call in this namespace."""
        return canonical_tool_key(tool_name, arguments, args=args, namespace=self.namespace)

    def get(self, key: str, default: Any = MISSING) -> Any:
        """Return a fresh cached value or ``default`` (MISSING by default)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return default
            if not entry.is_fresh(self._clock()):
                del self._entries[key]
                return default
            entry.hits += 1
            self.cache_hits += 1
            return entry.value

    def put(
        self,
        key: str,
        value: Any,
        *,
        ttl: float | None = None,
        tags: Iterable[str] = (),
    ) -> CacheEntry:
        """Store a value under ``key`` explicitly (usually not needed directly)."""
        now = self._clock()
        expires_at = now + ttl if ttl is not None else None
        entry = CacheEntry(
            key=key,
            value=value,
            created_at=now,
            expires_at=expires_at,
            tags=frozenset(tags),
        )
        with self._lock:
            self._entries[key] = entry
            self._evict_locked()
        return entry

    def call(
        self,
        key: str,
        producer: Callable[[], Any],
        *,
        ttl: float | None = None,
        tags: Iterable[str] = (),
    ) -> Any:
        """Return the cached value for ``key`` or run ``producer`` once.

        Concurrent calls with the same key share a single producer invocation
        (in-flight deduplication); all waiters receive the same result or
        exception. Exceptions are not cached, so a failed call is retried.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.is_fresh(self._clock()):
                entry.hits += 1
                self.cache_hits += 1
                return entry.value
            if entry is not None:
                del self._entries[key]

            inflight = self._inflight.get(key)
            if inflight is None:
                inflight = _InflightCall()
                self._inflight[key] = inflight
                leader = True
                self.cache_misses += 1
                self.downstream_calls += 1
            else:
                leader = False

        if not leader:
            return inflight.wait()

        try:
            value = producer()
        except BaseException as exc:  # noqa: BLE001 - shared with all waiters
            with self._lock:
                inflight.fail(exc)
                self._inflight.pop(key, None)
            raise

        with self._lock:
            inflight.succeed(value)
            self._inflight.pop(key, None)
            self.put(key, value, ttl=ttl, tags=tags)
        return value

    def invalidate(
        self,
        *,
        tags: Iterable[str] | None = None,
        tool: str | None = None,
    ) -> int:
        """Remove entries carrying any of ``tags`` or tagged ``tool:<name>``.

        Returns the number of removed entries. Called automatically after a
        successful write tool so subsequent reads observe the new state.
        """
        tag_set = frozenset(tags or ())
        removed = 0
        with self._lock:
            for key in list(self._entries):
                entry = self._entries[key]
                matches = bool(tag_set & entry.tags)
                if tool is not None and f"tool:{tool}" in entry.tags:
                    matches = True
                if matches:
                    del self._entries[key]
                    removed += 1
        return removed

    def clear(self) -> int:
        """Remove every entry in this cache namespace (in-flight calls finish)."""
        with self._lock:
            removed = len(self._entries)
            self._entries.clear()
            return removed

    def reset_stats(self) -> None:
        with self._lock:
            self.downstream_calls = 0
            self.cache_hits = 0
            self.cache_misses = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "namespace": self.namespace,
                "entries": len(self._entries),
                "inflight": len(self._inflight),
                "downstream_calls": self.downstream_calls,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
            }

    def _evict_locked(self) -> None:
        if self.max_entries is None:
            return
        now = self._clock()
        for key in [key for key, entry in self._entries.items() if not entry.is_fresh(now)]:
            del self._entries[key]
        while len(self._entries) > self.max_entries:
            oldest_key = min(self._entries, key=lambda key: self._entries[key].created_at)
            del self._entries[oldest_key]

    def invoke_tool(
        self, tool: "Tool", args: tuple[Any, ...], kwargs: dict[str, Any], producer: Callable[[], Any]
    ) -> Any:
        """Apply the tool's cache policy and execute through this coordinator.

        This is the single choke point used by :meth:`Tool.__call__` for both
        agent execution paths, which guarantees identical keys and shared
        invalidation semantics.
        """
        arguments = kwargs if isinstance(kwargs, dict) else {}
        key = self.key_for(tool.name, arguments, args=args)

        if getattr(tool, "is_write", False):
            result = producer()
            invalidation_tags = tool.cache_invalidation_tags(arguments)
            if invalidation_tags:
                self.invalidate(tags=invalidation_tags)
            return result

        if not getattr(tool, "cacheable", True):
            return producer()

        tags = tuple(tool.cache_tags_for(arguments)) + (f"tool:{tool.name}",)
        ttl = getattr(tool, "cache_ttl", None)
        if ttl is None:
            ttl = self.default_ttl
        return self.call(key, producer, ttl=ttl, tags=tags)
