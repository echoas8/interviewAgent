from __future__ import annotations

from command.types import CommandResult, CommandSession, ParsedArgs


class StatusCommand:
    name = "status"
    aliases = ["s", "info"]
    description = "查看当前诊断进度和资源使用"
    args = []
    examples = ["/status"]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        del args
        progress = session["progress"]
        context_stats = session["context_manager"].get_stats()
        budget_summary = session["query_engine"].get_usage_summary()

        lines = [
            f"Session: {session['id'][:8]}  Status: {session['status']}",
            (
                f"Progress: {progress['done']}/{progress['total']}  "
                f"Phase: {progress['phase']}"
            ),
            str(context_stats),
            str(budget_summary),
        ]

        state = session["state"]
        if state.get("mode") == "mock-interview":
            current_index = int(state.get("currentIndex", 0))
            lines.append(f"Mode: 模拟面试  当前第 {current_index + 1} 题")

        return CommandResult(output="\n".join(lines))


status_command = StatusCommand()
