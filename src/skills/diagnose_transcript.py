# src/interview_diagnosis_agent/skills/diagnose_transcript.py

from __future__ import annotations

from typing import Any

from skills.base import BaseSkill
from skills.types import (
    SkillContext,
    SkillInput,
    SkillOutput,
)
from tools.types import ToolResult


class DiagnoseTranscriptSkill(BaseSkill):
    name = "diagnose-transcript"
    description = "从面试文字稿完成全流程诊断：拆题 → 逐题检索知识库 → 逐题诊断 → 生成报告"
    triggers = ["诊断", "分析面试", "帮我看看", "面试稿", "diagnose"]

    required_tools = [
        "split_qa_pairs",
        "query_knowledge_base",
        "analyze_content",
        "generate_report",
    ]

    async def _execute(
        self,
        input: SkillInput,
        ctx: SkillContext,
    ) -> SkillOutput:
        transcript = _resolve_transcript(input)

        if not transcript or len(transcript.strip()) < 50:
            return SkillOutput(
                success=False,
                error="文字稿内容过短，无法诊断",
            )

        await _run_hook(ctx, "skill_start", {"skill": self.name})

        # Step 1: 拆分 Q&A
        split_result = await ctx.execute_tool(
            "split_qa_pairs",
            {
                "transcript": transcript,
                "format": "auto",
            },
        )

        if not split_result.success:
            return SkillOutput(
                success=False,
                error=f"拆题失败: {_tool_error_message(split_result)}",
            )

        pairs = _get_list(split_result.data, "pairs")

        if not pairs:
            return SkillOutput(
                success=False,
                error="拆题失败: 未识别到有效 Q&A 对",
            )

        _update_progress(ctx.session, 0, len(pairs))

        content_diagnoses: list[dict[str, Any]] = []
        per_question_errors: list[dict[str, Any]] = []

        # Step 2 & 3: 逐题检索知识库 + 内容诊断
        for position, pair in enumerate(pairs, start=1):
            question = str(pair.get("question", "")).strip()
            answer = str(pair.get("answer", "")).strip()
            pair_index = int(pair.get("index", position))

            if not question or not answer:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": "问题或回答为空，跳过诊断",
                    }
                )
                _update_progress(ctx.session, pair_index, len(pairs))
                continue

            await _run_hook(
                ctx,
                "skill_progress",
                {
                    "skill": self.name,
                    "step": "query_knowledge_base",
                    "index": pair_index,
                    "total": len(pairs),
                    "question": question,
                },
            )

            kb_result = await ctx.execute_tool(
                "query_knowledge_base",
                {
                    "question": question,
                    "limit": 3,
                },
            )

            references = []
            if kb_result.success and kb_result.data:
                references = _get_list(kb_result.data, "results")
            else:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": f"知识库检索失败: {_tool_error_message(kb_result)}",
                    }
                )

            if not references:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": "未检索到参考答案，跳过内容诊断",
                    }
                )
                _update_progress(ctx.session, pair_index, len(pairs))
                continue

            await _run_hook(
                ctx,
                "skill_progress",
                {
                    "skill": self.name,
                    "step": "analyze_content",
                    "index": pair_index,
                    "total": len(pairs),
                    "question": question,
                },
            )

            diag_result = await ctx.execute_tool(
                "analyze_content",
                {
                    "question": question,
                    "userAnswer": answer,
                    "referenceAnswers": references,
                },
            )

            if diag_result.success and diag_result.data:
                content_diagnoses.append(
                    {**diag_result.data, "questionIndex": pair_index}
                )
            else:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": f"内容诊断失败: {_tool_error_message(diag_result)}",
                    }
                )

            _update_progress(ctx.session, pair_index, len(pairs))

        if not content_diagnoses:
            return SkillOutput(
                success=False,
                error="诊断失败: 所有题目的内容诊断均失败",
                result={
                    "pairs": pairs,
                    "errors": per_question_errors,
                },
            )

        # Step 4: 生成报告
        await _run_hook(
            ctx,
            "skill_progress",
            {
                "skill": self.name,
                "step": "generate_report",
                "total": len(pairs),
            },
        )

        report_result = await ctx.execute_tool(
            "generate_report",
            {
                "qaPairs": pairs,
                "contentDiagnoses": content_diagnoses,
            },
        )

        if not report_result.success or not report_result.data:
            return SkillOutput(
                success=False,
                error=f"报告生成失败: {_tool_error_message(report_result)}",
                result={
                    "pairs": pairs,
                    "contentDiagnoses": content_diagnoses,
                    "errors": per_question_errors,
                },
            )

        report_text = format_report_for_user(report_result.data)

        await _run_hook(
            ctx,
            "skill_end",
            {
                "skill": self.name,
                "success": True,
                "totalQuestions": len(pairs),
            },
        )

        return SkillOutput(
            success=True,
            result={
                "pairs": pairs,
                "contentDiagnoses": content_diagnoses,
                "report": report_result.data,
                "errors": per_question_errors,
            },
            report=report_text,
        )


def _resolve_transcript(input: SkillInput) -> str:
    """
    优先从 parsed_args.transcript 读取；
    没有则使用 raw_input。

    这样 CLI / command parser 后续可以传：
    SkillInput(rawInput="...", parsedArgs={"transcript": "..."})
    """
    parsed_args = input.parsed_args or {}

    transcript = parsed_args.get("transcript")
    if isinstance(transcript, str) and transcript.strip():
        return transcript

    return input.raw_input


def _get_list(data: Any, key: str) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []

    value = data.get(key)

    if not isinstance(value, list):
        return []

    return [
        item
        for item in value
        if isinstance(item, dict)
    ]


def _tool_error_message(result: ToolResult[Any]) -> str:
    if result.error is None:
        return "unknown error"

    return result.error.message


def _update_progress(session: Any, current: int, total: int) -> None:
    """
    兼容 Python snake_case 和 TypeScript 风格 camelCase session。
    """
    if session is None:
        return

    if isinstance(session, dict):
        progress = session.get("progress")
        if isinstance(progress, dict):
            done = max(0, min(current, total))
            session["progress"] = {
                **progress,
                "done": done,
                "total": total,
                "current": min(done + 1, total) if total else 0,
                "phase": f"诊断中 ({done}/{total})",
            }
        return

    update_progress = getattr(session, "update_progress", None)

    if callable(update_progress):
        update_progress(current, total)
        return

    update_progress = getattr(session, "updateProgress", None)

    if callable(update_progress):
        update_progress(current, total)


async def _run_hook(
    ctx: SkillContext,
    event_name: str,
    payload: dict[str, Any],
) -> None:
    """
    HookPipeline 还没重构完成，所以这里做弱适配：
    - hooks.run(event_name, payload)
    - hooks.emit(event_name, payload)
    - hooks.execute(event_name, payload)

    hook 失败不阻断主流程。
    """
    hooks = ctx.hooks

    if hooks is None:
        return

    for method_name in ("run", "emit", "execute"):
        method = getattr(hooks, method_name, None)

        if method is None:
            continue

        try:
            result = method(event_name, payload)
            if hasattr(result, "__await__"):
                await result
            return
        except Exception:
            return


def format_report_for_user(report: dict[str, Any]) -> str:
    summary = report.get("summary", {})
    per_question = report.get("perQuestion", [])
    improvement_plan = report.get("improvementPlan", {})
    compared_to_last = report.get("comparedToLast")

    lines: list[str] = []

    lines.append("# 面试诊断报告")
    lines.append("")

    lines.append("## 总览")
    lines.append(f"- 题目数量：{summary.get('totalQuestions', 0)}")
    lines.append(f"- 综合得分：{summary.get('overallScore', 0)}")
    lines.append(f"- 内容平均分：{summary.get('contentAvg', 0)}")

    if summary.get("speechAvg") is not None:
        lines.append(f"- 语音平均分：{summary.get('speechAvg')}")

    top_strengths = summary.get("topStrengths") or []
    top_weaknesses = summary.get("topWeaknesses") or []

    if top_strengths:
        lines.append("")
        lines.append("## 主要优势")
        for item in top_strengths:
            lines.append(f"- {item}")

    if top_weaknesses:
        lines.append("")
        lines.append("## 主要问题")
        for item in top_weaknesses:
            lines.append(f"- {item}")

    if per_question:
        lines.append("")
        lines.append("## 分题诊断")
        for item in per_question:
            index = item.get("index")
            question = item.get("question", "")
            content_score = item.get("contentScore", 0)
            speech_score = item.get("speechScore")
            key_issue = item.get("keyIssue", "无明显问题")

            score_part = f"内容 {content_score}"
            if speech_score is not None:
                score_part += f" / 语音 {speech_score}"

            lines.append("")
            lines.append(f"### Q{index}. {question}")
            lines.append(f"- 得分：{score_part}")
            lines.append(f"- 关键问题：{key_issue}")

    if improvement_plan:
        lines.append("")
        lines.append("## 改进计划")

        immediate = improvement_plan.get("immediate") or []
        short_term = improvement_plan.get("shortTerm") or []
        long_term = improvement_plan.get("longTerm") or []

        if immediate:
            lines.append("")
            lines.append("### 立即可改")
            for item in immediate:
                lines.append(f"- {item}")

        if short_term:
            lines.append("")
            lines.append("### 1-2 周提升")
            for item in short_term:
                lines.append(f"- {item}")

        if long_term:
            lines.append("")
            lines.append("### 长期积累")
            for item in long_term:
                lines.append(f"- {item}")

    if compared_to_last:
        lines.append("")
        lines.append("## 与上次相比")
        score_change = compared_to_last.get("scoreChange", 0)
        lines.append(f"- 分数变化：{score_change:+d}")

        improved = compared_to_last.get("improvedDimensions") or []
        declined = compared_to_last.get("declinedDimensions") or []

        if improved:
            lines.append(f"- 提升维度：{', '.join(improved)}")

        if declined:
            lines.append(f"- 下降维度：{', '.join(declined)}")

    return "\n".join(lines).strip()
