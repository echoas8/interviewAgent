# src/interview_diagnosis_agent/skills/mock_interview.py

from __future__ import annotations

import inspect
from typing import Any

from skills.base import BaseSkill
from skills.types import SkillContext, SkillInput, SkillOutput


class MockInterviewSkill(BaseSkill):
    name = "mock-interview"
    description = "模拟面试：从知识库抽题 → 逐题提问 → 收集回答 → 即时反馈"
    triggers = ["模拟面试", "练一下", "mock", "面试练习"]

    required_tools = [
        "query_knowledge_base",
        "analyze_content",
    ]

    async def _execute(
        self,
        input: SkillInput,
        ctx: SkillContext,
    ) -> SkillOutput:
        parsed_args = input.parsed_args or {}

        dimension = parsed_args.get("dimension")
        if dimension is not None:
            dimension = str(dimension)

        count = int(parsed_args.get("count") or 5)
        count = max(1, min(count, 20))

        if ctx.knowledge_base is None:
            return SkillOutput(
                success=False,
                error="mock-interview 需要 knowledge_base 依赖",
            )

        questions = await _sample_questions(
            ctx.knowledge_base,
            dimension=dimension,
            count=count,
        )

        if not questions:
            return SkillOutput(
                success=False,
                error="知识库中没有可用于模拟面试的题目",
            )

        state = {
            "mode": "mock-interview",
            "questions": questions,
            "currentIndex": 0,
            "answers": [],
            "diagnoses": [],
            "dimension": dimension,
        }

        _set_session_state(ctx.session, state)

        first_question = _get_question_text(questions[0])

        return SkillOutput(
            success=True,
            result=state,
            report=(
                f"模拟面试开始！共 {len(questions)} 道题，"
                f"维度：{dimension or '综合'}。\n\n"
                f"**第 1 题：**\n{first_question}\n\n"
                "请回答。输入你的答案，或输入 `/skip` 跳过。"
            ),
        )


async def _sample_questions(
    knowledge_base: Any,
    *,
    dimension: str | None,
    count: int,
) -> list[dict[str, Any]]:
    method = (
        getattr(knowledge_base, "sample_questions", None)
        or getattr(knowledge_base, "sampleQuestions", None)
    )

    if method is None:
        raise RuntimeError("knowledge_base must implement sample_questions() or sampleQuestions()")

    try:
        result = method(
            dimension=dimension,
            count=count,
        )
    except TypeError:
        result = method(
            {
                "dimension": dimension,
                "count": count,
            }
        )

    if inspect.isawaitable(result):
        result = await result

    if not isinstance(result, list):
        return []

    questions: list[dict[str, Any]] = []

    for item in result:
        if isinstance(item, dict):
            questions.append(item)
            continue

        model_dump = getattr(item, "model_dump", None)
        if callable(model_dump):
            dumped = model_dump(by_alias=True)
            if isinstance(dumped, dict):
                questions.append(dumped)

    return questions


def _set_session_state(session: Any, state: dict[str, Any]) -> None:
    if session is None:
        return

    if isinstance(session, dict):
        current = session.get("state")
        if isinstance(current, dict):
            current.update(state)
        return

    set_state = getattr(session, "set_state", None)
    if callable(set_state):
        set_state(state)
        return

    set_state = getattr(session, "setState", None)
    if callable(set_state):
        set_state(state)


def _get_question_text(question: dict[str, Any]) -> str:
    value = question.get("question")

    if isinstance(value, str) and value.strip():
        return value.strip()

    value = question.get("title")
    if isinstance(value, str) and value.strip():
        return value.strip()

    return "未命名题目"
