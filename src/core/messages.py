from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from core.tools import ToolCall


MessageRole = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    role: MessageRole
    content: str | None = None

    # assistant message 中由模型产生的 tool calls
    tool_calls: list[ToolCall] = Field(default_factory=list)

    # tool result message 需要关联原 tool_call_id
    tool_call_id: str | None = None