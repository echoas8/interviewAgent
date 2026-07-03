from __future__ import annotations

from command.types import CommandArg, CommandResult, CommandSession, ParsedArgs


class SkipCommand:
    name = "skip"
    aliases: list[str] = []
    description = "跳过当前题目（或指定编号的题目）"
    args = [
        CommandArg(
            name="n",
            description="题目编号（可选）",
            required=False,
            type="number",
        )
    ]
    examples = ["/skip", "/skip 5"]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        state = session["state"]
        if state.get("mode") == "mock-interview":
            return self._skip_mock_question(args, session)

        qa_pairs = state.get("qa_pairs")
        if not qa_pairs:
            return CommandResult(output="当前没有正在诊断的题目列表。")

        if args.positional:
            try:
                target_index = int(args.positional[0]) - 1
            except ValueError:
                return CommandResult(output=f"无效的题号。范围: 1-{len(qa_pairs)}")
        else:
            target_index = session["progress"]["current"] - 1

        if target_index < 0 or target_index >= len(qa_pairs):
            return CommandResult(output=f"无效的题号。范围: 1-{len(qa_pairs)}")

        skipped = state.setdefault("skipped", [])
        if target_index not in skipped:
            skipped.append(target_index)

        pair = qa_pairs[target_index]
        question = (
            str(pair.get("question", ""))
            if isinstance(pair, dict)
            else pair.question
        )[:50]
        return CommandResult(
            output=f'已跳过第 {target_index + 1} 题: "{question}..."'
        )

    @staticmethod
    def _skip_mock_question(
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        state = session["state"]
        questions = state.get("questions") or []
        current_index = int(state.get("currentIndex", 0))
        if not questions or current_index >= len(questions):
            return CommandResult(output="当前没有可跳过的模拟面试题目。")

        if args.positional:
            try:
                target_index = int(args.positional[0]) - 1
            except ValueError:
                return CommandResult(
                    output=f"无效的题号。范围: 1-{len(questions)}"
                )
        else:
            target_index = current_index

        if target_index < 0 or target_index >= len(questions):
            return CommandResult(output=f"无效的题号。范围: 1-{len(questions)}")

        skipped = state.setdefault("skipped", [])
        if target_index not in skipped:
            skipped.append(target_index)

        if target_index != current_index:
            return CommandResult(output=f"已标记跳过第 {target_index + 1} 题。")

        next_index = current_index + 1
        state["currentIndex"] = next_index
        session["progress"] = {
            **session["progress"],
            "total": len(questions),
            "done": next_index,
            "current": min(next_index + 1, len(questions)),
            "phase": f"模拟面试（{next_index}/{len(questions)}）",
        }
        if next_index >= len(questions):
            state["mode"] = "mock-interview-completed"
            session["status"] = "completed"
            return CommandResult(output="已跳过最后一题，模拟面试结束。")

        next_question = questions[next_index]
        if isinstance(next_question, dict):
            question_text = str(
                next_question.get("question")
                or next_question.get("title")
                or "未命名题目"
            )
        else:
            question_text = str(
                getattr(next_question, "question", None)
                or getattr(next_question, "title", "未命名题目")
            )
        return CommandResult(
            output=(
                f"已跳过第 {current_index + 1} 题。\n\n"
                f"第 {next_index + 1} 题：\n{question_text}\n\n"
                "请回答，或输入 /skip 跳过。"
            )
        )


skip_command = SkipCommand()
