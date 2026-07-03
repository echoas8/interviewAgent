from __future__ import annotations

from command.types import CommandArg, CommandResult, CommandSession, ParsedArgs


_STATUS_SYMBOLS = {
    "created": "○",
    "processing": "●",
    "paused": "◐",
    "completed": "✓",
    "failed": "✗",
}


class HistoryCommand:
    name = "history"
    aliases = ["h", "sessions"]
    description = "查看历史诊断会话"
    args = [
        CommandArg(
            name="limit",
            description="显示条数",
            required=False,
            type="number",
        )
    ]
    examples = ["/history", "/history 5"]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        try:
            limit = int(args.positional[0]) if args.positional else 10
        except ValueError:
            return CommandResult(output="显示条数必须是正整数。")
        if limit <= 0:
            return CommandResult(output="显示条数必须是正整数。")

        sessions = session["session_manager"].list(limit=limit)
        if not sessions:
            return CommandResult(output="暂无历史会话。")

        lines = []
        for item in sessions:
            progress = item["progress"]
            symbol = _STATUS_SYMBOLS[item["status"]]
            lines.append(
                f"{symbol} {item['id'][:8]}  "
                f"{progress['done']}/{progress['total']}题  "
                f"{item['input_type']}  {item['updated_at'][:10]}"
            )

        return CommandResult(
            output="\n".join(["ID        进度    类型        日期", *lines])
        )


history_command = HistoryCommand()
