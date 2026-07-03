from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, Protocol, TypeAlias

from pydantic import BaseModel, Field

from core.messages import Message
from tools.types import ToolSchema


StopReason: TypeAlias = Literal["end_turn", "tool_use", "max_tokens"]


class StreamParams(BaseModel):
    model: str
    messages: list[Message]
    tools: list[ToolSchema] = Field(default_factory=list)
    max_tokens: int | None = None
    temperature: float | None = None
    system_prompt: str | None = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None


class TextDeltaEvent(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    content: str


class ToolUseStartEvent(BaseModel):
    type: Literal["tool_use_start"] = "tool_use_start"
    id: str
    name: str


class ToolUseDeltaEvent(BaseModel):
    type: Literal["tool_use_delta"] = "tool_use_delta"
    input: str
    id: str | None = None


class ToolUseEndEvent(BaseModel):
    type: Literal["tool_use_end"] = "tool_use_end"
    id: str | None = None


class MessageEndEvent(BaseModel):
    type: Literal["message_end"] = "message_end"
    usage: TokenUsage
    stop_reason: StopReason


StreamEvent: TypeAlias = (
    TextDeltaEvent
    | ToolUseStartEvent
    | ToolUseDeltaEvent
    | ToolUseEndEvent
    | MessageEndEvent
)


class LLMProvider(Protocol):
    name: str

    async def stream(self, params: StreamParams) -> AsyncIterator[StreamEvent]:
        ...

    async def count_tokens(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> int:
        ...