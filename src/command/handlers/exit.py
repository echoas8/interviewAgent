from __future__ import annotations

from command.types import CommandResult, CommandSession, ParsedArgs


class ExitCommand:
    name = "exit"
    aliases = ["quit", "q"]
    description = "退出当前会话"
    args = []
    examples = ["/exit", "/quit"]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        del args, session
        return CommandResult(output="再见。", action="exit")


exit_command = ExitCommand()
