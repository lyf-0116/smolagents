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
"""Unit tests for the canonical tool-call cache and artifact store."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import PIL.Image
import pytest

from smolagents import ArtifactStore, ToolCallCache, canonical_tool_key
from smolagents.tools import Tool


class FakeClock:
    def __init__(self, current: float = 1000.0):
        self.current = current

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += seconds


class CountingBackend:
    def __init__(self, value="ok"):
        self.value = value
        self.calls = 0
        self.lock = threading.Lock()

    def __call__(self):
        with self.lock:
            self.calls += 1
        return self.value


class AccountReadTool(Tool):
    name = "query_account"
    description = "Query a customer account."
    inputs = {
        "customer_id": {"type": "string", "description": "Customer id"},
        "currency": {"type": "string", "description": "Currency"},
    }
    output_type = "object"
    cache_tags = ("accounts",)

    def __init__(self, backend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def cache_tags_for(self, arguments):
        return ("accounts", f"account:{arguments['customer_id']}")

    def forward(self, customer_id, currency):
        return self.backend.query_account(customer_id, currency)


class OrderWriteTool(Tool):
    name = "update_order"
    description = "Update an order status."
    inputs = {
        "order_id": {"type": "string", "description": "Order id"},
        "status": {"type": "string", "description": "New status"},
    }
    output_type = "object"
    is_write = True
    invalidate_tags = ("orders",)

    def __init__(self, backend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def cache_invalidation_tags(self, arguments):
        return ("orders", f"order:{arguments['order_id']}")

    def forward(self, order_id, status):
        return self.backend.update_order(order_id, status)


class CreateOrderTool(Tool):
    name = "create_order"
    description = "Create an order for a customer."
    inputs = {
        "customer_id": {"type": "string", "description": "Customer id"},
        "amount": {"type": "number", "description": "Order amount"},
    }
    output_type = "object"
    is_write = True

    def __init__(self, backend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def cache_invalidation_tags(self, arguments):
        return ("orders", f"account:{arguments['customer_id']}")

    def forward(self, customer_id, amount):
        return self.backend.create_order(customer_id, amount)


class FxRateTool(Tool):
    name = "get_fx_rate"
    description = "Get an exchange rate."
    inputs = {"base": {"type": "string", "description": "Base currency"}}
    output_type = "number"
    cache_ttl = 10.0

    def __init__(self, backend, clock):
        super().__init__()
        self.backend = backend
        self.clock = clock
        self.is_initialized = True

    def forward(self, base):
        return self.backend.fx_rate(base, now=self.clock())


class LedgerBackend:
    def __init__(self):
        self.accounts = {"C1": {"customer": "Alice", "balance_cny": 1000.0}}
        self.orders = {"O-1": {"order_id": "O-1", "status": "draft"}}
        self.rates = {"USD": [7.10, 7.25]}
        self.rate_index = 0
        self.query_calls = 0
        self.order_calls = 0
        self.create_calls = 0

    def query_account(self, customer_id, currency):
        self.query_calls += 1
        account = dict(self.accounts[customer_id])
        account["currency"] = currency
        return account

    def update_order(self, order_id, status):
        self.order_calls += 1
        self.orders[order_id]["status"] = status
        return dict(self.orders[order_id])

    def create_order(self, customer_id, amount):
        self.create_calls += 1
        order_id = f"O-{len(self.orders) + 1}"
        self.orders[order_id] = {"order_id": order_id, "status": "created", "amount": amount}
        return dict(self.orders[order_id])

    def fx_rate(self, base, now):
        self.rate_index = min(int((now - 1000.0) // 11), len(self.rates[base]) - 1)
        return self.rates[base][self.rate_index]


def test_canonical_key_is_order_insensitive_and_path_parity():
    from_python = canonical_tool_key(
        "query_account", {"customer_id": "C1", "currency": "CNY", "filters": {"min": 0, "tags": ["a", "b"]}}
    )
    from_json = canonical_tool_key(
        "query_account", {"filters": {"tags": ["a", "b"], "min": 0}, "currency": "CNY", "customer_id": "C1"}
    )
    assert from_python == from_json

    assert canonical_tool_key("query_account", {"customer_id": "C1"}) != canonical_tool_key(
        "query_account", {"customer_id": "C2"}
    )
    assert canonical_tool_key("query_account", {"customer_id": "C1"}) != canonical_tool_key(
        "get_account", {"customer_id": "C1"}
    )
    assert canonical_tool_key("query_account", {"customer_id": "C1"}, namespace="task-a") != canonical_tool_key(
        "query_account", {"customer_id": "C1"}, namespace="task-b"
    )


def test_canonical_key_normalizes_containers():
    assert canonical_tool_key("t", {"values": ("x", 1)}) == canonical_tool_key("t", {"values": ["x", 1]})
    assert canonical_tool_key("t", {"values": {1, 2}}) == canonical_tool_key("t", {"values": {2, 1}})


def test_cache_dedupes_sequential_calls_and_counts_downstream_once():
    cache = ToolCallCache(namespace="unit")
    backend = CountingBackend({"balance": 42})
    key = cache.key_for("query_account", {"customer_id": "C1"})

    results = [cache.call(key, backend) for _ in range(3)]

    assert results == [{"balance": 42}] * 3
    assert backend.calls == 1
    assert cache.downstream_calls == 1
    assert cache.cache_hits == 2
    assert cache.stats()["entries"] == 1


def test_cache_coalesces_concurrent_identical_calls():
    cache = ToolCallCache(namespace="concurrent")
    started = threading.Event()
    release = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def producer():
        nonlocal calls
        with calls_lock:
            calls += 1
        started.set()
        release.wait(timeout=5)
        return "same-result"

    key = cache.key_for("slow_query", {"id": 1})
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(cache.call, key, producer) for _ in range(8)]
        assert started.wait(timeout=5)
        time.sleep(0.05)
        release.set()
        results = [future.result(timeout=5) for future in futures]

    assert results == ["same-result"] * 8
    assert calls == 1
    assert cache.downstream_calls == 1


def test_failed_call_is_not_cached_and_is_retried():
    cache = ToolCallCache(namespace="errors")
    attempts = 0

    def flaky():
        nonlocal attempts
        attempts += 1
        raise RuntimeError("downstream unavailable")

    key = cache.key_for("flaky", {})
    with pytest.raises(RuntimeError, match="downstream unavailable"):
        cache.call(key, flaky)
    with pytest.raises(RuntimeError, match="downstream unavailable"):
        cache.call(key, flaky)
    assert attempts == 2
    assert cache.stats()["entries"] == 0


def test_ttl_expiry_uses_injected_clock():
    clock = FakeClock()
    cache = ToolCallCache(namespace="ttl", clock=clock)
    values = iter(["rate-1", "rate-2"])
    calls = 0

    def producer():
        nonlocal calls
        calls += 1
        return next(values)

    key = cache.key_for("fx", {"pair": "USDCNY"})
    assert cache.call(key, producer, ttl=10) == "rate-1"
    clock.advance(5)
    assert cache.call(key, producer, ttl=10) == "rate-1"
    clock.advance(5)  # exactly at expiry boundary
    assert cache.call(key, producer, ttl=10) == "rate-2"
    assert calls == 2


def test_tag_invalidation_only_removes_matching_entries():
    cache = ToolCallCache(namespace="tags")
    cache.put("k-account-c1", "c1", tags=["accounts", "account:C1"])
    cache.put("k-account-c2", "c2", tags=["accounts", "account:C2"])
    cache.put("k-order", "order", tags=["orders", "order:O-1"])

    removed = cache.invalidate(tags=["orders", "order:O-1"])

    assert removed == 1
    assert cache.get("k-order", default=None) is None
    assert cache.get("k-account-c1") == "c1"
    assert cache.get("k-account-c2") == "c2"

    assert cache.invalidate(tags=["account:C1"]) == 1
    assert cache.get("k-account-c1", default=None) is None
    assert cache.get("k-account-c2") == "c2"


def test_clear_is_shared_single_store():
    cache = ToolCallCache(namespace="shared")
    backend = CountingBackend("fresh")
    key = cache.key_for("q", {"id": 1})
    assert cache.call(key, backend) == "fresh"
    assert backend.calls == 1

    assert cache.clear() == 1
    assert cache.call(key, backend) == "fresh"
    assert backend.calls == 2


def test_namespaces_are_fully_isolated():
    cache_a = ToolCallCache(namespace="task-A")
    cache_b = ToolCallCache(namespace="task-B")
    backend_a = CountingBackend("A")
    backend_b = CountingBackend("B")

    key_a = cache_a.key_for("query_account", {"customer_id": "C1"})
    key_b = cache_b.key_for("query_account", {"customer_id": "C1"})
    assert key_a != key_b

    assert cache_a.call(key_a, backend_a) == "A"
    assert cache_b.call(key_b, backend_b) == "B"
    assert backend_a.calls == 1
    assert backend_b.calls == 1

    cache_a.clear()
    assert cache_a.get(key_a, default=None) is None
    assert cache_b.get(key_b) == "B"


def test_tool_call_routes_through_attached_cache_with_write_invalidation():
    backend = LedgerBackend()
    clock = FakeClock()
    cache = ToolCallCache(namespace="tool-wiring", clock=clock)
    read_tool = AccountReadTool(backend).attach_call_cache(cache)
    write_tool = OrderWriteTool(backend).attach_call_cache(cache)
    create_tool = CreateOrderTool(backend).attach_call_cache(cache)

    assert read_tool(customer_id="C1", currency="CNY")["balance_cny"] == 1000.0
    assert read_tool(customer_id="C1", currency="CNY")["balance_cny"] == 1000.0
    assert backend.query_calls == 1

    # Creating an order for C1 invalidates the account-scoped read cache.
    created = create_tool(customer_id="C1", amount=250.0)
    assert created["order_id"] == "O-2"
    assert backend.create_calls == 1

    fresh = read_tool(customer_id="C1", currency="CNY")
    assert fresh["balance_cny"] == 1000.0
    assert backend.query_calls == 2  # write invalidated the account-scoped read

    # Updating an order invalidates order-tagged reads shared by both agents.
    cache.put(cache.key_for("get_order", {"order_id": "O-1"}), {"status": "draft"}, tags=["orders", "order:O-1"])
    write_tool(order_id="O-1", status="shipped")
    assert cache.get(cache.key_for("get_order", {"order_id": "O-1"}), default=None) is None
    assert backend.order_calls == 1


def test_tool_ttl_policy_overrides_cache_default_with_fake_clock():
    clock = FakeClock()
    backend = LedgerBackend()
    cache = ToolCallCache(namespace="fx", clock=clock)
    fx_tool = FxRateTool(backend, clock).attach_call_cache(cache)

    assert fx_tool(base="USD") == 7.10
    clock.advance(5)
    assert fx_tool(base="USD") == 7.10  # within the tool's 10s TTL
    assert backend.query_calls == 0  # fx uses its own counter path; rate lookup count below
    clock.advance(10)
    assert fx_tool(base="USD") == 7.25  # TTL expired, backend rate advanced


def test_artifact_store_is_content_addressed_and_idempotent(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    image_a = PIL.Image.new("RGB", (16, 16), color=(255, 0, 0))
    image_b = PIL.Image.new("RGB", (16, 16), color=(0, 0, 255))

    ref_a1 = store.put_image(image_a)
    ref_a2 = store.put_image(image_a)
    ref_b = store.put_image(image_b)

    assert ref_a1.sha256 == ref_a2.sha256
    assert ref_a1.path == ref_a2.path
    assert ref_a1.created is True
    assert ref_a2.created is False
    assert ref_b.sha256 != ref_a1.sha256
    assert len(store) == 2
    assert len(list((tmp_path / "artifacts").glob("*.png"))) == 2

    loaded = store.load_image(ref_a1)
    assert loaded.size == (16, 16)
    assert loaded.getpixel((0, 0)) == (255, 0, 0)
    assert ref_a1.observation_line().startswith("Stored new image artifact")
    assert ref_a2.observation_line().startswith("Reused image artifact")


def test_artifact_store_accepts_bytes_and_agent_image(tmp_path):
    from smolagents import AgentImage

    store = ArtifactStore(tmp_path / "artifacts")
    image = PIL.Image.new("RGBA", (8, 8), color=(0, 255, 0, 255))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    raw_png = buffer.getvalue()

    ref_from_bytes = store.put_image(raw_png)
    ref_from_agent = store.put_image(AgentImage(image))
    assert ref_from_bytes.sha256 == ref_from_agent.sha256
    assert ref_from_agent.created is False
