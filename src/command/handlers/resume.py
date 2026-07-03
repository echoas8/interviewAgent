from __future__ import annotations

from command.types import CommandArg, CommandResult, CommandSession, ParsedArgs


class ResumeCommand:
    name = "resume"
    aliases = ["r", "continue"]
    description = "从上次中断处继续诊断"
    args = [
        CommandArg(
            name="session-id",
            description="Session ID（可选，默认最近一次）",
            required=False,
            type="string",
        )
    ]
    examples = ["/resume", "/resume abc123"]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        session_manager = session["session_manager"]
        restorer = session["restorer"]

        if args.positional:
            target_id = args.positional[0]
        else:
            paused = session_manager.list(status="paused", limit=1)
            if not paused:
                return CommandResult(output="没有可恢复的会话。")
            target_id = paused[0]["id"]

        restored = restorer.resume(target_id)
        progress = restored["progress"]
        return CommandResult(
            output=(
                f"已恢复会话 {target_id[:8]}\n"
                f"进度: {progress['done']}/{progress['total']}  "
                f"从第 {progress['current']} 题继续"
            ),
            action="continue",
            data=restored,
        )


resume_command = ResumeCommand()
