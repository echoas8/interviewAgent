from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeAlias

from session.types import Session


CommandArgType: TypeAlias = Literal["string", "number", "boolean"]
CommandAction: TypeAlias = Literal["continue", "exit", "new_session"]
FlagValue: TypeAlias = str | bool


@dataclass(frozen=True, slots=True)
class CommandArg:
    name: str
    description: str
    required: bool
    type: CommandArgType
    choices: list[str] | None = None


@dataclass(slots=True)
class ParsedArgs:
    positional: list[str] = field(default_factory=list)
    flags: dict[str, FlagValue] = field(default_factory=dict)


@dataclass(slots=True)
class CommandResult:
    output: str
    action: CommandAction | None = None
    data: Any = None


class CommandSession(Session, total=False):
    """Session fields supplied by the command-hosting runtime."""

    query_engine: Any
    session_manager: Any
    restorer: Any
    skill_registry: Any
    command_parser: Any
    make_skill_context: Callable[[], Any]


class Command(Protocol):
    name: str
    aliases: list[str]
    description: str
    args: list[CommandArg]
    examples: list[str]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        ...
