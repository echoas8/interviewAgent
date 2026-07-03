from __future__ import annotations

import pytest

from query_engine.provider import (
    MessageEndEvent,
    TextDeltaEvent,
    TokenUsage,
    ToolUseDeltaEvent,
    ToolUseEndEvent,
    ToolUseStartEvent,
)
from query_engine.stream import parse_stream


async def _events():
    yield TextDeltaEvent(content="hello")
    yield TextDeltaEvent(content=" world")
    yield MessageEndEvent(
        usage=TokenUsage(input_tokens=10, output_tokens=2),
        stop_reason="end_turn",
    )


@pytest.mark.asyncio
async def test_parse_text_stream() -> None:
    response = await parse_stream(_events())

    assert response.type == "text"
    assert response.content == "hello world"
    assert response.tool_calls == []
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 2
    assert response.stop_reason == "end_turn"


async def _tool_events():
    yield ToolUseStartEvent(id="call_1", name="split_qa")
    yield ToolUseDeltaEvent(id="call_1", input='{"transcript":')
    yield ToolUseDeltaEvent(id="call_1", input='"hello"}')
    yield ToolUseEndEvent(id="call_1")
    yield MessageEndEvent(
        usage=TokenUsage(input_tokens=20, output_tokens=5),
        stop_reason="tool_use",
    )


@pytest.mark.asyncio
async def test_parse_tool_stream() -> None:
    response = await parse_stream(_tool_events())

    assert response.type == "tool_use"
    assert response.tool_calls[0].id == "call_1"
    assert response.tool_calls[0].name == "split_qa"
    assert response.tool_calls[0].arguments == {"transcript": "hello"}
    assert response.stop_reason == "tool_use"