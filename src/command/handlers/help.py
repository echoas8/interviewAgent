from __future__ import annotations

from command.types import CommandArg, CommandResult, CommandSession, ParsedArgs


class HelpCommand:
    name = "help"
    aliases = ["?", "commands"]
    description = "显示所有可用命令"
    args = [
        CommandArg(
            name="command",
            description="查看某个命令的详细帮助",
            required=False,
            type="string",
        )
    ]
    examples = ["/help", "/help mock"]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        parser = session["command_parser"]

        if args.positional:
            command_name = args.positional[0]
            parsed = parser.parse(f"/{command_name}")
            if parsed is None:
                return CommandResult(output=f"未知命令: {command_name}")

            command = parsed.command
            aliases = (
                f" ({', '.join('/' + alias for alias in command.aliases)})"
                if command.aliases
                else ""
            )
            lines = [
                f"/{command.name}{aliases}",
                command.description,
                "",
                "参数:",
                *[
                    f"  {arg.name}{'' if arg.required else '?'}  {arg.description}"
                    for arg in command.args
                ],
                "",
                "示例:",
                *[f"  {example}" for example in command.examples],
            ]
            return CommandResult(output="\n".join(lines))

        lines = ["可用命令:", ""]
        for command in parser.list_commands():
            lines.append(
                f"  /{str(command['name']).ljust(12)} {command['description']}"
            )
        lines.extend(["", "输入 /help <command> 查看详细帮助"])
        return CommandResult(output="\n".join(lines))


help_command = HelpCommand()
