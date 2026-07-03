from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

from core.messages import Message
from tools import create_tool_registry
from tools.types import ToolSchema
from query_engine.provider import (
    MessageEndEvent,
    StreamEvent,
    StreamParams,
    TextDeltaEvent,
    ToolUseDeltaEvent,
    ToolUseEndEvent,
    ToolUseStartEvent,
)
from query_engine.providers.openai_provider import OpenAIProvider


def test_registry_schemas_can_be_used_by_stream_params() -> None:
    schemas = create_tool_registry().get_schemas()

    params = StreamParams(
        model="mock-model",
        messages=[Message(role="user", content="use a tool")],
        tools=schemas,
    )

    assert params.tools == schemas
    assert all(isinstance(schema, ToolSchema) for schema in params.tools)


class _FakeCompletions:
    def __init__(self, chunks: list[object]) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> AsyncIterator[object]:
        self.calls.append(kwargs)
        return _iter_chunks(self.chunks)


async def _iter_chunks(chunks: list[object]) -> AsyncIterator[object]:
    for chunk in chunks:
        yield chunk


async def _collect(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


def _chunk(
    *,
    content: str | None = None,
    tool_calls: list[object] | None = None,
    finish_reason: str | None = None,
    usage: object | None = None,
) -> object:
    return SimpleNamespace(
        usage=usage,
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ],
    )


def _usage(prompt_tokens: int, completion_tokens: int) -> object:
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


def _tool_delta(
    *,
    index: int = 0,
    tool_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> object:
    return SimpleNamespace(
        index=index,
        id=tool_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


@pytest.mark.asyncio
async def test_openai_provider_converts_text_stream_chunks() -> None:
    completions = _FakeCompletions(
        [
            _chunk(content="hel"),
            _chunk(content="lo"),
            _chunk(
                finish_reason="stop",
                usage=_usage(prompt_tokens=7, completion_tokens=2),
            ),
        ]
    )
    provider = OpenAIProvider(api_key="test")
    provider.client = SimpleNamespace(  # type: ignore[assignment]
        chat=SimpleNamespace(completions=completions)
    )

    events = await _collect(
        provider.stream(
            StreamParams(
                model="mock-model",
                messages=[Message(role="user", content="hello")],
                max_tokens=16,
                temperature=0,
            )
        )
    )

    assert [event.type for event in events] == [
        "text_delta",
        "text_delta",
        "message_end",
    ]
    assert isinstance(events[0], TextDeltaEvent)
    assert events[0].content == "hel"
    assert isinstance(events[1], TextDeltaEvent)
    assert events[1].content == "lo"
    assert isinstance(events[2], MessageEndEvent)
    assert events[2].usage.input_tokens == 7
    assert events[2].usage.output_tokens == 2
    assert events[2].stop_reason == "end_turn"

    assert completions.calls[0]["model"] == "mock-model"
    assert completions.calls[0]["stream"] is True
    assert completions.calls[0]["stream_options"] == {"include_usage": True}


@pytest.mark.asyncio
async def test_openai_provider_converts_tool_call_stream_chunks() -> None:
    completions = _FakeCompletions(
        [
            _chunk(
                tool_calls=[
                    _tool_delta(
                        tool_id="call_1",
                        name="lookup_candidate",
                        arguments='{"candidate"',
                    )
                ]
            ),
            _chunk(
                tool_calls=[
                    _tool_delta(arguments=':"Ada"}')
                ]
            ),
            _chunk(
                finish_reason="tool_calls",
                usage=_usage(prompt_tokens=11, completion_tokens=4),
            ),
        ]
    )
    provider = OpenAIProvider(api_key="test")
    provider.client = SimpleNamespace(  # type: ignore[assignment]
        chat=SimpleNamespace(completions=completions)
    )

    events = await _collect(
        provider.stream(
            StreamParams(
                model="mock-model",
                messages=[Message(role="user", content="use the tool")],
                tools=[
                    ToolSchema(
                        name="lookup_candidate",
                        description="Look up a candidate.",
                        parameters={
                            "type": "object",
                            "properties": {"candidate": {"type": "string"}},
                            "required": ["candidate"],
                        },
                    )
                ],
            )
        )
    )

    assert [event.type for event in events] == [
        "tool_use_start",
        "tool_use_delta",
        "tool_use_delta",
        "tool_use_end",
        "message_end",
    ]
    assert isinstance(events[0], ToolUseStartEvent)
    assert events[0].id == "call_1"
    assert events[0].name == "lookup_candidate"
    assert isinstance(events[1], ToolUseDeltaEvent)
    assert events[1].input == '{"candidate"'
    assert isinstance(events[2], ToolUseDeltaEvent)
    assert events[2].id == "call_1"
    assert events[2].input == ':"Ada"}'
    assert isinstance(events[3], ToolUseEndEvent)
    assert events[3].id == "call_1"
    assert isinstance(events[4], MessageEndEvent)
    assert events[4].stop_reason == "tool_use"

    assert completions.calls[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup_candidate",
                "description": "Look up a candidate.",
                "parameters": {
                    "type": "object",
                    "properties": {"candidate": {"type": "string"}},
                    "required": ["candidate"],
                },
            },
        }
    ]
