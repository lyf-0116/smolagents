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
"""End-to-end regression scenarios for the AI data assistant incident list.

These tests pin the multi-step / multi-call behaviors that single-step unit
tests cannot compare. Everything runs in-process against a deterministic fake
downstream (ledger accounts, orders, exchange rates and a tiny image lab) with
scripted models driving the REAL [`CodeAgent`][smolagents.CodeAgent] (model
writes Python that calls tools) and
[`ToolCallingAgent`][smolagents.ToolCallingAgent] (model emits tool calls). No
network, no real LLM and no real sleeping: time-sensitive behavior uses an
injected clock.

Mapping to the reported incidents:

1. Same-turn duplicate query + next-turn repeat billed to the downstream every
   time  -> ``test_same_turn_duplicate_query_is_downstream_once`` and
   ``test_repeated_query_across_steps_and_runs_uses_cache``.
2. Query -> write order -> query again still reports pre-write numbers
   -> ``test_write_then_read_returns_new_state``.
3. Rerun of the image step appends a phantom "stored image" memory record and
   the model gets the previous image
   -> ``test_image_rerun_keeps_artifact_identity_and_truthful_memory`` and
   ``test_image_rerun_without_production_records_no_phantom_artifact``.
4. The two agents compute different keys for identical arguments
   -> ``test_code_agent_and_tool_calling_agent_share_one_key_store`` and
   ``test_code_agent_duplicate_calls_in_one_code_blob_dedup``.
5. Write vs read not distinguished; shared tool cleared on one side only
   -> policy tags/invalidation in scenario 2 and
   ``test_clearing_shared_cache_is_visible_to_both_agents``.
6. Switching task reuses the previous customer's results
   -> ``test_switching_task_does_not_reuse_other_customer_data``.
7. Numbers differ after waiting (exchange rates)
   -> ``test_exchange_rate_refreshes_after_ttl_with_fake_clock``.
"""

from __future__ import annotations

import threading
from copy import deepcopy
from typing import Any

import PIL.Image
import PIL.ImageDraw

from smolagents import ArtifactStore, ToolCallCache, canonical_tool_key
from smolagents.agents import ActionOutput, CodeAgent, ToolCallingAgent, ToolOutput
from smolagents.memory import ActionStep, FinalAnswerStep, TaskStep
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    Model,
)
from smolagents.tools import Tool


class ScriptedClock:
    """Deterministic monotonic-style clock starting at 1000s."""

    def __init__(self, current: float = 1000.0):
        self.current = current

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += seconds


def make_report_image(label: str, color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> PIL.Image.Image:
    image = PIL.Image.new("RGB", size, color)
    draw = PIL.ImageDraw.Draw(image)
    draw.rectangle([3, 3, size[0] - 4, size[1] - 4], outline=(255, 255, 255), width=2)
    draw.text((6, 26), label, fill=(255, 255, 255))
    return image


class DataBackend:
    """Fake billed downstream: accounts, orders, FX rates, image lab."""

    def __init__(self, clock: ScriptedClock | None = None):
        self.clock = clock or ScriptedClock()
        self.lock = threading.Lock()
        self.customers: dict[str, dict[str, Any]] = {
            "C1": {"customer_id": "C1", "name": "Alice Wang", "balance_cny": 1000.0},
            "C2": {"customer_id": "C2", "name": "Bob Li", "balance_cny": 5000.0},
        }
        self.orders: dict[str, dict[str, Any]] = {
            "O-1": {"order_id": "O-1", "customer_id": "C1", "status": "draft", "amount": 100.0},
        }
        self.fx_rates = {"USD": [7.10, 7.25]}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.image_productions = 0
        self.suppress_image = False

    def _log(self, name: str, **kwargs: Any) -> None:
        with self.lock:
            self.calls.append((name, deepcopy(kwargs)))

    def call_count(self, name: str) -> int:
        with self.lock:
            return sum(1 for logged_name, _ in self.calls if logged_name == name)

    def query_account(self, customer_id: str) -> dict[str, Any]:
        self._log("query_account", customer_id=customer_id)
        with self.lock:
            customer = deepcopy(self.customers[customer_id])
            customer["order_ids"] = [
                order_id for order_id, order in self.orders.items() if order["customer_id"] == customer_id
            ]
        return customer

    def get_order(self, order_id: str) -> dict[str, Any]:
        self._log("get_order", order_id=order_id)
        with self.lock:
            return deepcopy(self.orders[order_id])

    def create_order(self, customer_id: str, amount: float) -> dict[str, Any]:
        self._log("create_order", customer_id=customer_id, amount=amount)
        with self.lock:
            order_id = f"O-{len(self.orders) + 1}"
            order = {
                "order_id": order_id,
                "customer_id": customer_id,
                "status": "created",
                "amount": float(amount),
            }
            self.orders[order_id] = order
            return deepcopy(order)

    def update_order_status(self, order_id: str, status: str) -> dict[str, Any]:
        self._log("update_order", order_id=order_id, status=status)
        with self.lock:
            self.orders[order_id]["status"] = status
            return deepcopy(self.orders[order_id])

    def get_fx_rate(self, base: str, quote: str = "CNY") -> float:
        self._log("get_fx_rate", base=base, quote=quote)
        with self.lock:
            bucket = min(int((self.clock() - 1000.0) // 11), len(self.fx_rates[base]) - 1)
            return self.fx_rates[base][bucket]

    def render_report_image(self, customer_id: str, seed: int) -> PIL.Image.Image:
        self._log("render_report_image", customer_id=customer_id, seed=seed)
        with self.lock:
            self.image_productions += 1
            color = [(255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 128, 0)][(seed - 1) % 4]
            return make_report_image(f"{customer_id}-{seed}", color)

    def maybe_render_image(self, customer_id: str) -> PIL.Image.Image | None:
        self._log("maybe_render_image", customer_id=customer_id)
        with self.lock:
            if self.suppress_image:
                return None
            self.image_productions += 1
            return make_report_image(f"{customer_id}-R", (128, 0, 128))


class QueryAccountTool(Tool):
    name = "query_account"
    description = "Query a customer's account balance and order ids."
    inputs = {
        "customer_id": {"type": "string", "description": "Customer id, e.g. C1"},
        "currency": {"type": "string", "description": "Currency, e.g. CNY"},
    }
    output_type = "object"
    cache_tags = ("accounts",)

    def __init__(self, backend: DataBackend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def cache_tags_for(self, arguments: dict[str, Any]) -> tuple[str, ...]:
        return ("accounts", f"account:{arguments['customer_id']}")

    def forward(self, customer_id: str, currency: str) -> dict[str, Any]:
        account = self.backend.query_account(customer_id)
        account["currency"] = currency
        return account


class GetOrderTool(Tool):
    name = "get_order"
    description = "Fetch one order by id."
    inputs = {"order_id": {"type": "string", "description": "Order id, e.g. O-1"}}
    output_type = "object"
    cache_tags = ("orders",)

    def __init__(self, backend: DataBackend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def cache_tags_for(self, arguments: dict[str, Any]) -> tuple[str, ...]:
        return ("orders", f"order:{arguments['order_id']}")

    def forward(self, order_id: str) -> dict[str, Any]:
        return self.backend.get_order(order_id)


class CreateOrderTool(Tool):
    name = "create_order"
    description = "Create a new order for a customer. This is a write operation."
    inputs = {
        "customer_id": {"type": "string", "description": "Customer id"},
        "amount": {"type": "number", "description": "Order amount"},
    }
    output_type = "object"
    is_write = True

    def __init__(self, backend: DataBackend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def cache_invalidation_tags(self, arguments: dict[str, Any]) -> tuple[str, ...]:
        return ("orders", f"account:{arguments['customer_id']}")

    def forward(self, customer_id: str, amount: float) -> dict[str, Any]:
        return self.backend.create_order(customer_id, amount)


class UpdateOrderTool(Tool):
    name = "update_order"
    description = "Update an existing order status. This is a write operation."
    inputs = {
        "order_id": {"type": "string", "description": "Order id"},
        "status": {"type": "string", "description": "New status"},
    }
    output_type = "object"
    is_write = True
    invalidate_tags = ("orders",)

    def __init__(self, backend: DataBackend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def cache_invalidation_tags(self, arguments: dict[str, Any]) -> tuple[str, ...]:
        return ("orders", f"order:{arguments['order_id']}")

    def forward(self, order_id: str, status: str) -> dict[str, Any]:
        return self.backend.update_order_status(order_id, status)


class FxRateTool(Tool):
    name = "get_fx_rate"
    description = "Get an exchange rate. Rates are time-sensitive and cached for 10 seconds."
    inputs = {
        "base": {"type": "string", "description": "Base currency, e.g. USD"},
        "quote": {"type": "string", "description": "Quote currency, e.g. CNY"},
    }
    output_type = "number"
    cache_ttl = 10.0

    def __init__(self, backend: DataBackend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def forward(self, base: str, quote: str) -> float:
        return self.backend.get_fx_rate(base, quote)


class ReportImageTool(Tool):
    name = "render_report_image"
    description = "Render and return the report chart image for a customer and seed."
    inputs = {
        "customer_id": {"type": "string", "description": "Customer id"},
        "seed": {"type": "integer", "description": "Render seed; same seed means same image"},
    }
    output_type = "image"
    cacheable = False

    def __init__(self, backend: DataBackend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def forward(self, customer_id: str, seed: int) -> PIL.Image.Image:
        return self.backend.render_report_image(customer_id, seed)


class MaybeImageTool(Tool):
    name = "render_optional_image"
    description = "Render an image step; returns null when the step stores nothing."
    inputs = {"customer_id": {"type": "string", "description": "Customer id"}}
    output_type = "any"
    cacheable = False

    def __init__(self, backend: DataBackend):
        super().__init__()
        self.backend = backend
        self.is_initialized = True

    def forward(self, customer_id: str) -> PIL.Image.Image | None:
        return self.backend.maybe_render_image(customer_id)


class QueueModel(Model):
    """Scripted model: each generate() returns the next queued ChatMessage."""

    def __init__(self, responses: list[ChatMessage] | None = None):
        super().__init__()
        self.responses: list[ChatMessage] = list(responses or [])
        self.generate_calls = 0

    def reset(self, responses: list[ChatMessage]) -> None:
        self.responses = list(responses)
        self.generate_calls = 0

    def generate(self, messages: Any, tools_to_call_from: Any = None, stop_sequences: Any = None, **kwargs: Any):
        self.generate_calls += 1
        if not self.responses:
            raise AssertionError(f"QueueModel exhausted its script at generate call {self.generate_calls}")
        return self.responses.pop(0)


def tool_call_message(calls: list[tuple[str, str, dict[str, Any]]]) -> ChatMessage:
    tool_calls = [
        ChatMessageToolCall(
            id=call_id,
            type="function",
            function=ChatMessageToolCallFunction(name=name, arguments=arguments),
        )
        for call_id, name, arguments in calls
    ]
    return ChatMessage(role=MessageRole.ASSISTANT, content="", tool_calls=tool_calls)


def tc_call(call_id: str, name: str, arguments: dict[str, Any]) -> ChatMessage:
    return tool_call_message([(call_id, name, arguments)])


def final_message(answer: str, call_id: str = "call-final") -> ChatMessage:
    return tc_call(call_id, "final_answer", {"answer": answer})


def code_message(code: str) -> ChatMessage:
    return ChatMessage(role=MessageRole.ASSISTANT, content=f"Thought: scripted code action\n<code>\n{code}\n</code>\n")


def run_collect(agent: ToolCallingAgent | CodeAgent, task: str):
    """Consume an agent stream and split out tool outputs, steps and final answer."""
    tool_outputs: list[ToolOutput] = []
    action_steps: list[ActionStep] = []
    action_outputs: list[ActionOutput] = []
    final_step: FinalAnswerStep | None = None
    for event in agent.run(task, stream=True):
        if isinstance(event, ToolOutput):
            tool_outputs.append(event)
        elif isinstance(event, ActionStep):
            action_steps.append(event)
        elif isinstance(event, ActionOutput):
            action_outputs.append(event)
        elif isinstance(event, FinalAnswerStep):
            final_step = event
    assert final_step is not None
    return tool_outputs, action_steps, action_outputs, final_step


def image_corner(output: Any) -> tuple[int, int, int]:
    raw = output.to_raw() if hasattr(output, "to_raw") else output
    return raw.convert("RGB").getpixel((0, 0))


def test_same_turn_duplicate_query_is_downstream_once():
    backend = DataBackend()
    cache = ToolCallCache(namespace="scn-duplicate-turn")
    model = QueueModel(
        [
            tool_call_message(
                [
                    ("call-dup-0", "query_account", {"customer_id": "C1", "currency": "CNY"}),
                    ("call-dup-1", "query_account", {"customer_id": "C1", "currency": "CNY"}),
                ]
            ),
            final_message("Alice balance is 1000.0 CNY"),
        ]
    )
    agent = ToolCallingAgent(tools=[QueryAccountTool(backend)], model=model, call_cache=cache)

    tool_outputs, action_steps, _, final_step = run_collect(agent, "同一轮里把 C1 账目查询发了两遍")

    query_outputs = [output for output in tool_outputs if output.tool_call.name == "query_account"]
    assert len(query_outputs) == 2
    assert all(output.output["balance_cny"] == 1000.0 for output in query_outputs)
    # Both model calls were emitted, but the billed downstream saw exactly one query.
    assert backend.call_count("query_account") == 1
    assert cache.stats()["downstream_calls"] == 1
    assert final_step.output == "Alice balance is 1000.0 CNY"
    duplicate_step_observations = next(
        step.observations
        for step in action_steps
        if "query_account" in (step.tool_calls[0].name if step.tool_calls else "")
    )
    assert duplicate_step_observations.count("1000.0") >= 2


def test_repeated_query_across_steps_and_runs_uses_cache():
    backend = DataBackend()
    cache = ToolCallCache(namespace="scn-repeat-rounds")
    model = QueueModel()
    agent = ToolCallingAgent(tools=[QueryAccountTool(backend)], model=model, call_cache=cache)

    model.reset(
        [
            tc_call("call-r1", "query_account", {"customer_id": "C1", "currency": "CNY"}),
            tc_call("call-r2", "query_account", {"customer_id": "C1", "currency": "CNY"}),
            final_message("balance 1000"),
        ]
    )
    outputs_first, _, _, _ = run_collect(agent, "第一轮：同一查询在两个步骤各问一次")
    assert backend.call_count("query_account") == 1
    assert len([o for o in outputs_first if o.tool_call.name == "query_account"]) == 2

    # A later rerun of the same task (memory reset) still reuses the task cache.
    model.reset(
        [
            tc_call("call-r3", "query_account", {"customer_id": "C1", "currency": "CNY"}),
            final_message("balance 1000"),
        ]
    )
    outputs_second, _, _, _ = run_collect(agent, "下一轮/再跑一次：又问一次 C1")
    assert len([o for o in outputs_second if o.tool_call.name == "query_account"]) == 1
    assert backend.call_count("query_account") == 1


def test_write_then_read_returns_new_state():
    backend = DataBackend()
    cache = ToolCallCache(namespace="scn-write-read")
    tools = [GetOrderTool(backend), CreateOrderTool(backend), UpdateOrderTool(backend), QueryAccountTool(backend)]
    model = QueueModel(
        [
            tc_call("g1", "get_order", {"order_id": "O-1"}),
            tc_call("w1", "create_order", {"customer_id": "C1", "amount": 250.0}),
            tc_call("u1", "update_order", {"order_id": "O-1", "status": "confirmed"}),
            tc_call("g2", "get_order", {"order_id": "O-1"}),
            tc_call("q1", "query_account", {"customer_id": "C1", "currency": "CNY"}),
            final_message("报告：O-1 已确认，C1 新增订单 O-2"),
        ]
    )
    agent = ToolCallingAgent(tools=tools, model=model, call_cache=cache)

    tool_outputs, action_steps, _, final_step = run_collect(agent, "查单 → 写单 → 更新状态 → 再查 → 出报告")
    by_id = {output.tool_call.id: output for output in tool_outputs}

    assert by_id["g1"].output["status"] == "draft"
    assert by_id["w1"].output["order_id"] == "O-2"
    assert by_id["u1"].output["status"] == "confirmed"
    # The re-read after the write must not be served the cached draft.
    assert by_id["g2"].output["status"] == "confirmed"
    assert "O-2" in by_id["q1"].output["order_ids"]
    assert final_step.output == "报告：O-1 已确认，C1 新增订单 O-2"

    assert backend.call_count("get_order") == 2
    assert backend.call_count("create_order") == 1
    assert backend.call_count("update_order") == 1
    assert backend.call_count("query_account") == 1

    # The observation the model received for the post-write order read is fresh.
    post_write_order_step = action_steps[3]  # g1, w1, u1, g2 -> fourth action step
    assert "confirmed" in post_write_order_step.observations
    assert "draft" not in post_write_order_step.observations


def test_code_agent_and_tool_calling_agent_share_one_key_store():
    backend = DataBackend()
    cache = ToolCallCache(namespace="scn-cross-agent-keys")
    shared_tools = [QueryAccountTool(backend)]

    tc_model = QueueModel(
        [
            tc_call("tc-q", "query_account", {"customer_id": "C1", "currency": "CNY"}),
            final_message("C1=1000"),
        ]
    )
    tc_agent = ToolCallingAgent(tools=shared_tools, model=tc_model, call_cache=cache)
    tc_outputs, _, _, tc_final = run_collect(tc_agent, "工具调用 agent 查 C1")
    assert tc_outputs[0].output["balance_cny"] == 1000.0
    assert tc_final.output == "C1=1000"

    code_model = QueueModel(
        [
            code_message(
                "account = query_account(customer_id='C1', currency='CNY')\nfinal_answer(account['balance_cny'])\n"
            )
        ]
    )
    code_agent = CodeAgent(tools=shared_tools, model=code_model, call_cache=cache)
    code_result = code_agent.run("CodeAgent 用 Python 调同一个 query_account")

    # The CodeAgent path computes the same canonical key and hits the shared store.
    assert code_result == 1000.0
    assert backend.call_count("query_account") == 1
    assert shared_tools[0]._smolagents_call_cache is cache
    assert tc_agent.call_cache is cache
    assert code_agent.call_cache is cache
    assert cache.key_for("query_account", {"customer_id": "C1", "currency": "CNY"}) == canonical_tool_key(
        "query_account", {"currency": "CNY", "customer_id": "C1"}, namespace="scn-cross-agent-keys"
    )


def test_code_agent_duplicate_calls_in_one_code_blob_dedup():
    backend = DataBackend()
    cache = ToolCallCache(namespace="scn-code-duplicate")
    model = QueueModel(
        [
            code_message(
                "first = query_account(customer_id='C1', currency='CNY')\n"
                "second = query_account(customer_id='C1', currency='CNY')\n"
                "final_answer([first['balance_cny'], second['balance_cny']])\n"
            )
        ]
    )
    agent = CodeAgent(tools=[QueryAccountTool(backend)], model=model, call_cache=cache)

    result = agent.run("CodeAgent 在同一段代码里把同一查询调了两遍")

    assert result == [1000.0, 1000.0]
    assert backend.call_count("query_account") == 1
    assert cache.downstream_calls == 1


def test_clearing_shared_cache_is_visible_to_both_agents():
    backend = DataBackend()
    cache = ToolCallCache(namespace="scn-shared-clear")
    tools = [QueryAccountTool(backend)]

    agent_a = ToolCallingAgent(
        tools=tools,
        model=QueueModel(
            [tc_call("a1", "query_account", {"customer_id": "C1", "currency": "CNY"}), final_message("ok")]
        ),
        call_cache=cache,
    )
    run_collect(agent_a, "agent A 查询")
    assert backend.call_count("query_account") == 1

    # One side clears the shared store; the other agent sharing the tool/cache must see it.
    assert cache.clear() == 1

    agent_b = ToolCallingAgent(
        tools=tools,
        model=QueueModel(
            [tc_call("b1", "query_account", {"customer_id": "C1", "currency": "CNY"}), final_message("ok")]
        ),
        call_cache=cache,
    )
    run_collect(agent_b, "agent B 查询")
    assert backend.call_count("query_account") == 2


def test_switching_task_does_not_reuse_other_customer_data():
    backend = DataBackend()
    tools = [QueryAccountTool(backend)]
    model = QueueModel()
    agent = ToolCallingAgent(tools=tools, model=model)

    cache_c1 = ToolCallCache(namespace="task-customer-C1")
    agent.bind_call_cache(cache_c1)
    model.reset(
        [
            tc_call("t1", "query_account", {"customer_id": "C1", "currency": "CNY"}),
            final_message("Alice 的报告：余额 1000 CNY"),
        ]
    )
    outputs_a, steps_a, _, final_a = run_collect(agent, "任务 A：Alice Wang 的账目")
    assert outputs_a[0].output["name"] == "Alice Wang"
    assert "Alice" in final_a.output and "1000" in final_a.output

    cache_c2 = ToolCallCache(namespace="task-customer-C2")
    agent.bind_call_cache(cache_c2)
    model.reset(
        [
            tc_call("t2", "query_account", {"customer_id": "C2", "currency": "CNY"}),
            final_message("Bob 的报告：余额 5000 CNY"),
        ]
    )
    outputs_b, steps_b, _, final_b = run_collect(agent, "任务 B：Bob Li 的账目（换任务重跑）")

    assert outputs_b[0].output["name"] == "Bob Li"
    assert "Bob" in final_b.output and "5000" in final_b.output
    assert "Alice" not in final_b.output and "1000" not in final_b.output
    assert backend.call_count("query_account") == 2

    task_steps = [step for step in agent.memory.steps if isinstance(step, TaskStep)]
    assert len(task_steps) == 1
    assert "Bob" in task_steps[0].task
    observations_b = "\n".join(step.observations or "" for step in agent.memory.steps if isinstance(step, ActionStep))
    assert "Bob Li" in observations_b
    assert "Alice Wang" not in observations_b
    assert cache_c1.stats()["entries"] == 1
    assert cache_c2.stats()["entries"] == 1
    # The C1 namespace key is not visible inside the C2 cache.
    assert (
        cache_c2.get(cache_c1.key_for("query_account", {"customer_id": "C1", "currency": "CNY"}), default=None) is None
    )


def test_exchange_rate_refreshes_after_ttl_with_fake_clock():
    clock = ScriptedClock(1000.0)
    backend = DataBackend(clock=clock)
    cache = ToolCallCache(namespace="scn-fx-ttl", clock=clock)
    model = QueueModel()
    agent = ToolCallingAgent(tools=[FxRateTool(backend)], model=model, call_cache=cache)

    model.reset([tc_call("fx1", "get_fx_rate", {"base": "USD", "quote": "CNY"}), final_message("rate 7.10")])
    outputs_1, _, _, _ = run_collect(agent, "刚跑：USD/CNY 7.10")
    assert outputs_1[0].output == 7.10

    clock.advance(5)
    model.reset([tc_call("fx2", "get_fx_rate", {"base": "USD", "quote": "CNY"}), final_message("rate 7.10 cached")])
    outputs_2, _, _, _ = run_collect(agent, "过 5 秒再跑：TTL 内仍用同一数")
    assert outputs_2[0].output == 7.10

    clock.advance(10)  # total +15s, past the tool's 10s TTL
    model.reset([tc_call("fx3", "get_fx_rate", {"base": "USD", "quote": "CNY"}), final_message("rate 7.25")])
    outputs_3, _, _, _ = run_collect(agent, "隔一会儿再跑：汇率已更新为 7.25")
    assert outputs_3[0].output == 7.25

    assert backend.call_count("get_fx_rate") == 2


def test_image_rerun_keeps_artifact_identity_and_truthful_memory(tmp_path):
    backend = DataBackend()
    store = ArtifactStore(tmp_path / "image-artifacts")
    cache = ToolCallCache(namespace="scn-image-rerun", artifacts=store)
    agent = ToolCallingAgent(tools=[ReportImageTool(backend)], model=QueueModel(), call_cache=cache)

    def image_run(seed: int):
        model = agent.model
        model.reset(
            [
                tc_call(f"img-{seed}", "render_report_image", {"customer_id": "C1", "seed": seed}),
                tc_call(f"fin-{seed}", "final_answer", {"answer": "image.png"}),
            ]
        )
        outputs, action_steps, _, final_step = run_collect(agent, f"带图步骤重跑 seed={seed}")
        image_output = next(output for output in outputs if output.tool_call.name == "render_report_image")
        render_step = next(
            step for step in action_steps if step.tool_calls and step.tool_calls[0].name == "render_report_image"
        )
        return image_output, final_step, render_step.observations

    image_a, final_a, obs_a = image_run(1)
    assert image_corner(image_a.output) == (255, 0, 0)
    assert image_corner(final_a.output) == (255, 0, 0)  # model receives this run's image
    assert len(store.refs()) == 1
    assert obs_a and "Stored new image artifact" in obs_a
    ref_a_id = store.refs()[0].artifact_id

    image_b, final_b, obs_b = image_run(2)
    assert image_corner(image_b.output) == (0, 200, 0)
    # The rerun with new pixels must hand the model the NEW image, never the previous one.
    assert image_corner(final_b.output) == (0, 200, 0)
    assert len(store.refs()) == 2
    assert obs_b and "Stored new image artifact" in obs_b
    assert store.refs()[1].artifact_id != ref_a_id

    # Rerun with identical pixels: content-addressed reuse, no duplicate artifact/memory entry.
    image_c, final_c, obs_c = image_run(1)
    assert image_corner(image_c.output) == (255, 0, 0)
    assert image_corner(final_c.output) == (255, 0, 0)
    assert len(store.refs()) == 2
    assert obs_c and "Reused image artifact" in obs_c


def test_image_rerun_without_production_records_no_phantom_artifact(tmp_path):
    backend = DataBackend()
    store = ArtifactStore(tmp_path / "image-artifacts-none")
    cache = ToolCallCache(namespace="scn-image-noop", artifacts=store)
    agent = ToolCallingAgent(tools=[MaybeImageTool(backend)], model=QueueModel(), call_cache=cache)

    agent.model.reset(
        [
            tc_call("m1", "render_optional_image", {"customer_id": "C1"}),
            tc_call("f1", "final_answer", {"answer": "image.png"}),
        ]
    )
    outputs_1, steps_1, _, final_1 = run_collect(agent, "第一次带图步骤确实存了图")
    assert outputs_1[0].output is not None
    assert len(store.refs()) == 1
    assert image_corner(final_1.output) == (128, 0, 128)

    # The rerun step performs no image storage at all.
    backend.suppress_image = True
    agent.model.reset(
        [
            tc_call("m2", "render_optional_image", {"customer_id": "C1"}),
            final_message("本次重跑没有生成新图片，报告不使用旧图"),
        ]
    )
    outputs_2, steps_2, _, final_2 = run_collect(agent, "带图步骤重跑但本次根本没存图")

    assert outputs_2[0].output is None
    assert len(store.refs()) == 1  # no phantom artifact appeared
    artifact_lines = [
        step.observations for step in steps_2 if step.observations and "image artifact" in step.observations
    ]
    assert artifact_lines == []  # no fabricated "stored image" memory record
    none_observation = next(step.observations for step in steps_2 if step.observations == "None")
    assert none_observation == "None"
    assert final_2.output == "本次重跑没有生成新图片，报告不使用旧图"
