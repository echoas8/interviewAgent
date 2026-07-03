from __future__ import annotations

from dataclasses import dataclass

from command.types import Command, CommandResult, CommandSession, ParsedArgs


@dataclass(frozen=True, slots=True)
class ParsedCommand:
    command: Command
    args: ParsedArgs


class CommandParser:
    def __init__(self) -> None:
        self._commands: dict[str, Command] = {}
        self._alias_map: dict[str, str] = {}

    def register(self, command: Command) -> None:
        self._commands[command.name] = command
        for alias in command.aliases:
            self._alias_map[alias] = command.name

    def is_command(self, input_: str) -> bool:
        return input_.lstrip().startswith("/")

    def parse(self, input_: str) -> ParsedCommand | None:
        if not self.is_command(input_):
            return None

        parts = input_.lstrip()[1:].split()
        if not parts:
            return None

        name = parts[0].lower()
        resolved_name = self._alias_map.get(name, name)
        command = self._commands.get(resolved_name)
        if command is None:
            return None

        return ParsedCommand(
            command=command,
            args=self._parse_args(parts[1:]),
        )

    async def execute(self, input_: str, session: CommandSession) -> CommandResult:
        parsed = self.parse(input_)
        if parsed is None:
            return CommandResult(
                output="\u672a\u77e5\u547d\u4ee4\u3002\u8f93\u5165 /help "
                "\u67e5\u770b\u53ef\u7528\u547d\u4ee4\u3002"
            )

        try:
            return await parsed.command.execute(parsed.args, session)
        except Exception as error:
            return CommandResult(
                output=f"\u547d\u4ee4\u6267\u884c\u5931\u8d25: {error}"
            )

    def list_commands(self) -> list[dict[str, str | list[str]]]:
        return [
            {
                "name": command.name,
                "aliases": command.aliases,
                "description": command.description,
            }
            for command in self._commands.values()
        ]

    @staticmethod
    def _parse_args(parts: list[str]) -> ParsedArgs:
        positional: list[str] = []
        flags: dict[str, str | bool] = {}

        index = 0
        while index < len(parts):
            part = parts[index]
            if part.startswith("--"):
                key = part[2:]
                next_index = index + 1
                if next_index < len(parts) and not parts[next_index].startswith("--"):
                    flags[key] = parts[next_index]
                    index += 2
                    continue
                flags[key] = True
            else:
                positional.append(part)
            index += 1

        return ParsedArgs(positional=positional, flags=flags)
