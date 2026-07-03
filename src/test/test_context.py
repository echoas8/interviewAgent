from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from context import (
    Compressor,
    ContextConfig,
    ContextManager,
    estimate_tokens,
)
from core.messages import Message
from core.tools import ToolCall


def make_config(**overrides: int) -> ContextConfig:
    values = {
        "max_total_tokens": 500,
        "system_prompt_budget": 60,
        "profile_budget": 30,
        "task_budget": 80,
        "history_budget": 100,
        "recent_budget": 100,
        "output_reserve": 100,
    }
    values.update(overrides)
    return ContextConfig(**values)


def test_context_config_accepts_ts_aliases_and_validates_total() -> None:
    config = ContextConfig.from_overrides(
        {
            "maxTotalTokens": 1_000,
            "systemPromptBudget": 100,
            "profileBudget": 50,
            "taskBudget": 200,
            "historyBudget": 100,
            "recentBudget": 200,
            "outputReserve": 200,
        }
    )

    assert config.max_total_tokens == 1_000
    assert config.input_budget == 800

    with pytest.raises(ValueError, match="layer budgets"):
        ContextConfig(
            max_total_tokens=100,
            output_reserve=20,
            system_prompt_budget=20,
            profile_budget=20,
            task_budget=20,
            history_budget=20,
            recent_budget=20,
        )


def test_estimate_tokens_handles_mixed_text() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("上下文") == 5
    assert estimate_tokens("上下文abcd") == 6


def test_truncate_never_exceeds_budget() -> None:
    compressor = Compressor()
    text = "上下文压缩" * 100 + "a" * 100

    result = compressor.truncate(text, 30)

    assert result.endswith("[... 已截断]")
    assert estimate_tokens(result) <= 30


def test_compress_tool_output_keeps_valid_json_within_budget() -> None:
    compressor = Compressor()
    output = json.dumps(
        {
            "results": [
                {"id": index, "content": "内容" * 200}
                for index in range(10)
            ],
            "metadata": {"source": "knowledge-base", "count": 10},
        },
        ensure_ascii=False,
    )

    compressed = compressor.compress_tool_output(output, 80)

    assert isinstance(json.loads(compressed), dict)
    assert estimate_tokens(compressed) <= 80


def test_build_assembles_layers_and_returns_defensive_message_copies() -> None:
    manager = ContextManager(make_config())
    manager.set_system_prompt("你是面试教练")
    manager.set_profile("后端工程师")
    manager.set_task_context("诊断当前回答")
    manager.add_message(Message(role="user", content="我的回答"))

    window = manager.build()

    assert "## 用户背景" in window.system_prompt
    assert window.messages[0].content == "诊断当前回答"
    assert window.messages[1].role == "assistant"
    assert window.messages[-1].content == "我的回答"
    assert window.layers.system == estimate_tokens("你是面试教练")
    assert window.token_count > sum(window.layers.model_dump().values())

    window.messages[-1].content = "mutated"
    assert manager.build().messages[-1].content == "我的回答"


def test_recent_window_evicts_complete_tool_call_unit() -> None:
    manager = ContextManager(make_config(recent_budget=55))
    manager.add_message(Message(role="user", content="u" * 80))
    manager.add_message(
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="call_1", name="lookup", arguments={"q": "x"})
            ],
        )
    )
    manager.add_tool_result("call_1", "r" * 50)

    first_window = manager.recent_messages
    assert [message.role for message in first_window] == ["assistant", "tool"]

    manager.add_message(Message(role="user", content="n" * 80))

    assert [message.role for message in manager.recent_messages] == ["user"]
    assert "调用工具" in manager.history_summary


class FakeQueryEngine:
    def __init__(self) -> None:
        self.calls = []

    async def query(self, params):
        self.calls.append(params)
        return SimpleNamespace(content="- 已压缩的关键结论")


@pytest.mark.asyncio
async def test_auto_compact_summarizes_old_messages_and_keeps_recent() -> None:
    manager = ContextManager(
        make_config(
            max_total_tokens=420,
            output_reserve=80,
            system_prompt_budget=60,
            profile_budget=20,
            task_budget=80,
            history_budget=80,
            recent_budget=100,
        )
    )
    manager.set_system_prompt("系统" * 35)
    manager.set_profile("画像" * 12)
    manager.set_task_context("任务" * 45)
    manager.set_history_summary("历史结论" * 10)
    for index in range(5):
        manager.add_message(
            Message(role="assistant", content=f"结论 {index} " + "x" * 36)
        )

    engine = FakeQueryEngine()
    assert manager.needs_compaction() is True

    await manager.auto_compact(engine)

    assert engine.calls
    assert len(manager.recent_messages) == 3
    assert manager.history_summary == "- 已压缩的关键结论"
    assert manager.build().token_count <= manager.config.input_budget


def test_add_tool_result_compresses_before_storing() -> None:
    manager = ContextManager(make_config(recent_budget=100))
    output = json.dumps({"items": ["值" * 300 for _ in range(10)]}, ensure_ascii=False)

    manager.add_tool_result("call_1", output)

    stored = manager.all_messages[0]
    assert stored.role == "tool"
    assert stored.tool_call_id == "call_1"
    assert stored.content is not None
    assert estimate_tokens(stored.content) <= 100
    assert json.loads(stored.content)
