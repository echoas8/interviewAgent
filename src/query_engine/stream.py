# src/interview_diagnosis_agent/query_engine/stream.py

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from core.tools import ToolCall
from query_engine.provider import (
    StopReason,
    StreamEvent,
    TokenUsage,
)


OnTextDelta = Callable[[str], None | Awaitable[None]]


class StreamParseError(ValueError):
    def __init__(self, message: str, *, tool_call_id: str | None = None, raw_input: str = "") -> None:
        super().__init__(message)
        self.tool_call_id = tool_call_id
        self.raw_input = raw_input


class ParsedResponse(BaseModel):
    type: Literal["text", "tool_use"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage
    stop_reason: StopReason


@dataclass
class _ToolCallBuffer:
    id: str
    name: str
    chunks: list[str] = field(default_factory=list)

    @property
    def raw_input(self) -> str:
        return "".join(self.chunks)


async def parse_stream(
    events: AsyncIterable[StreamEvent],
    on_text_delta: OnTextDelta | None = None,
) -> ParsedResponse:
    text_content: list[str] = []
    tool_calls: list[ToolCall] = []

    buffers: dict[str, _ToolCallBuffer] = {}
    current_tool_id: str | None = None
    finished_tool_ids: set[str] = set()

    usage = TokenUsage(input_tokens=0, output_tokens=0)
    stop_reason: StopReason = "end_turn"

    async for event in events:
        if event.type == "text_delta":
            text_content.append(event.content)
            if on_text_delta is not None:
                result = on_text_delta(event.content)
                if inspect.isawaitable(result):
                    await result
            continue

        if event.type == "tool_use_start":
            current_tool_id = event.id
            buffers[event.id] = _ToolCallBuffer(
                id=event.id,
                name=event.name,
            )
            continue

        if event.type == "tool_use_delta":
            tool_id = event.id or current_tool_id
            if not tool_id:
                raise StreamParseError("Received tool_use_delta before tool_use_start")

            if tool_id not in buffers:
                # 兼容某些 OpenAI-compatible 服务：可能先发 arguments delta，
                # name 在前面 chunk 缺失或未被正常解析。
                buffers[tool_id] = _ToolCallBuffer(id=tool_id, name="")

            buffers[tool_id].chunks.append(event.input)
            continue

        if event.type == "tool_use_end":
            tool_id = event.id or current_tool_id
            if not tool_id:
                raise StreamParseError("Received tool_use_end before tool_use_start")

            if tool_id in finished_tool_ids:
                continue

            tool_calls.append(_build_tool_call(buffers[tool_id]))
            finished_tool_ids.add(tool_id)

            if current_tool_id == tool_id:
                current_tool_id = None

            continue

        if event.type == "message_end":
            usage = event.usage
            stop_reason = event.stop_reason
            continue

    # 兼容 Provider 没有明确发 tool_use_end 的情况。
    for tool_id, buffer in buffers.items():
        if tool_id not in finished_tool_ids:
            tool_calls.append(_build_tool_call(buffer))
            finished_tool_ids.add(tool_id)

    content = "".join(text_content)

    return ParsedResponse(
        type="tool_use" if tool_calls else "text",
        content=content or None,
        tool_calls=tool_calls,
        usage=usage,
        stop_reason=stop_reason,
    )


def _build_tool_call(buffer: _ToolCallBuffer) -> ToolCall:
    raw_input = buffer.raw_input.strip()

    if not raw_input:
        parsed_input = {}
    else:
        try:
            parsed_input = json.loads(raw_input)
        except json.JSONDecodeError as exc:
            raise StreamParseError(
                f"Invalid tool input JSON for tool call {buffer.id}: {exc.msg}",
                tool_call_id=buffer.id,
                raw_input=raw_input,
            ) from exc

    if not isinstance(parsed_input, dict):
        raise StreamParseError(
            f"Tool input must be a JSON object for tool call {buffer.id}",
            tool_call_id=buffer.id,
            raw_input=raw_input,
        )

    return ToolCall(
        id=buffer.id,
        name=buffer.name,
        arguments=parsed_input,
    )