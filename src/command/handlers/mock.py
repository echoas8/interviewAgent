from __future__ import annotations

from command.types import CommandArg, CommandResult, CommandSession, ParsedArgs
from skills.types import SkillInput


class MockCommand:
    name = "mock"
    aliases = ["interview", "practice"]
    description = "开始模拟面试"
    args = [
        CommandArg(
            name="dimension",
            description="维度（可选）",
            required=False,
            type="string",
            choices=[
                "architecture",
                "tool",
                "memory",
                "planning",
                "multi-agent",
                "engineering",
                "rag",
            ],
        ),
        CommandArg(
            name="count",
            description="题数（默认5）",
            required=False,
            type="number",
        ),
    ]
    examples = ["/mock", "/mock memory", "/mock rag --count 10"]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        dimension = args.positional[0] if args.positional else None
        raw_count = args.flags.get("count", "5")
        try:
            count = int(raw_count)
        except (TypeError, ValueError):
            return CommandResult(output="题数必须是正整数。")
        if count <= 0:
            return CommandResult(output="题数必须是正整数。")

        skill = session["skill_registry"].resolve("mock-interview")
        result = await skill.execute(
            SkillInput(
                raw_input="",
                parsed_args={"dimension": dimension, "count": count},
            ),
            session["make_skill_context"](),
        )

        if result.success and isinstance(result.result, dict):
            session["state"].update(result.result)

        output = result.report or result.error or "模拟面试启动失败"
        return CommandResult(
            output=output,
            action="continue" if result.success else None,
            data=result.result,
        )


mock_command = MockCommand()
