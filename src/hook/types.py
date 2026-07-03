from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeAlias, TypedDict

from core.tools import ToolCall
from session.types import Session
from tools.types import ToolResult


HookTiming: TypeAlias = Literal["pre-tool", "post-tool"]


@dataclass(slots=True)
class HookContext:
    tool_call: ToolCall
    session: Session
    result: ToolResult[Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ContinueOutcome(TypedDict):
    action: Literal["continue"]


class ModifyInputOutcome(TypedDict):
    action: Literal["modify_input"]
    input: dict[str, Any]


class ModifyResultOutcome(TypedDict):
    action: Literal["modify_result"]
    result: ToolResult[Any]


class BlockOutcome(TypedDict):
    action: Literal["block"]
    reason: str


class SkipOutcome(TypedDict):
    action: Literal["skip"]


HookOutcome: TypeAlias = (
    ContinueOutcome
    | ModifyInputOutcome
    | ModifyResultOutcome
    | BlockOutcome
    | SkipOutcome
)


class Hook(Protocol):
    name: str
    timing: HookTiming
    priority: int
    enabled: bool

    async def execute(self, ctx: HookContext) -> HookOutcome:
        ...
