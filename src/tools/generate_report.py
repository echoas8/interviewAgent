# src/interview_diagnosis_agent/tools/generate_report.py

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.messages import Message
from query_engine.engine import QueryParams
from tools.base import BaseTool
from tools.types import ToolContext, ToolResult


class ReportQaPair(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    index: int
    question: str
    answer: str | None = None
    start_offset: int = Field(default=0, alias="startOffset")
    end_offset: int = Field(default=0, alias="endOffset")


class DimensionDiagnosis(BaseModel):
    score: int = Field(ge=0, le=100)
    detail: str = ""


class DiagnosisDimensions(BaseModel):
    completeness: DimensionDiagnosis | None = None
    depth: DimensionDiagnosis | None = None
    accuracy: DimensionDiagnosis | None = None
    practicality: DimensionDiagnosis | None = None


class ContentDiagnosisInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    overall_score: int = Field(alias="overallScore", ge=0, le=100)
    dimensions: DiagnosisDimensions | None = None
    key_missing: list[str] = Field(default_factory=list, alias="keyMissing")
    inaccuracies: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    improvement_plan: str | None = Field(default=None, alias="improvementPlan")
    question_index: int | None = Field(default=None, alias="questionIndex")


class SpeechDiagnosisInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    overall_score: int = Field(alias="overallScore", ge=0, le=100)
    metrics: dict[str, Any] = Field(default_factory=dict)
    filler_words: list[dict[str, Any]] = Field(default_factory=list, alias="fillerWords")
    long_pauses: list[dict[str, Any]] = Field(default_factory=list, alias="longPauses")
    suggestion: str | None = None
    question_index: int | None = Field(default=None, alias="questionIndex")


class UserProfile(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    user_id: str | None = Field(default=None, alias="userId")
    last_diagnosis_score: int | None = Field(default=None, alias="lastDiagnosisScore")
    last_dimension_scores: dict[str, int] = Field(
        default_factory=dict,
        alias="lastDimensionScores",
    )


class ReportInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    qa_pairs: list[ReportQaPair] = Field(alias="qaPairs", min_length=1)
    content_diagnoses: list[ContentDiagnosisInput] = Field(
        alias="contentDiagnoses",
        min_length=1,
    )
    speech_diagnoses: list[SpeechDiagnosisInput] | None = Field(
        default=None,
        alias="speechDiagnoses",
    )
    user_profile: UserProfile | None = Field(default=None, alias="userProfile")


class ReportSummary(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    total_questions: int = Field(alias="totalQuestions")
    overall_score: int = Field(alias="overallScore")
    content_avg: int = Field(alias="contentAvg")
    speech_avg: int | None = Field(default=None, alias="speechAvg")
    top_strengths: list[str] = Field(alias="topStrengths")
    top_weaknesses: list[str] = Field(alias="topWeaknesses")


class PerQuestionReport(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    index: int
    question: str
    content_score: int = Field(alias="contentScore")
    speech_score: int | None = Field(default=None, alias="speechScore")
    key_issue: str = Field(alias="keyIssue")


class ImprovementPlan(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    immediate: list[str]
    short_term: list[str] = Field(alias="shortTerm")
    long_term: list[str] = Field(alias="longTerm")


class ComparedToLast(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    score_change: int = Field(alias="scoreChange")
    improved_dimensions: list[str] = Field(alias="improvedDimensions")
    declined_dimensions: list[str] = Field(alias="declinedDimensions")


class DiagnosisReport(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    summary: ReportSummary
    per_question: list[PerQuestionReport] = Field(alias="perQuestion")
    improvement_plan: ImprovementPlan = Field(alias="improvementPlan")
    compared_to_last: ComparedToLast | None = Field(default=None, alias="comparedToLast")


class GenerateReportTool(BaseTool[ReportInput, dict[str, Any]]):
    name = "generate_report"
    description = (
        "汇总所有题目的诊断结果，生成结构化的面试诊断报告。"
        "包含总分、分题得分、强弱项和改进路径。"
    )
    input_model = ReportInput

    async def _execute(
        self,
        input: ReportInput,
        ctx: ToolContext,
    ) -> ToolResult[dict[str, Any]]:
        qa_pairs = input.qa_pairs
        content_diagnoses = input.content_diagnoses
        speech_diagnoses = input.speech_diagnoses or []

        if len(content_diagnoses) == 0:
            return ToolResult.input_error("contentDiagnoses 不能为空")

        content_scores = [item.overall_score for item in content_diagnoses]
        content_avg = round(sum(content_scores) / len(content_scores))

        speech_avg: int | None = None
        if speech_diagnoses:
            speech_scores = [item.overall_score for item in speech_diagnoses]
            speech_avg = round(sum(speech_scores) / len(speech_scores))

        overall_score = (
            round(content_avg * 0.75 + speech_avg * 0.25)
            if speech_avg is not None
            else content_avg
        )

        all_strengths = [
            strength
            for diagnosis in content_diagnoses
            for strength in diagnosis.strengths
            if strength.strip()
        ]
        all_missing = [
            missing
            for diagnosis in content_diagnoses
            for missing in diagnosis.key_missing
            if missing.strip()
        ]

        top_strengths = find_top_recurring(all_strengths, 3)
        top_weaknesses = find_top_recurring(all_missing, 3)

        per_question = build_per_question_report(
            qa_pairs=qa_pairs,
            content_diagnoses=content_diagnoses,
            speech_diagnoses=speech_diagnoses,
        )

        improvement_plan = await generate_improvement_plan(
            top_weaknesses=top_weaknesses,
            content_diagnoses=content_diagnoses,
            ctx=ctx,
        )

        compared_to_last = build_compared_to_last(
            overall_score=overall_score,
            content_diagnoses=content_diagnoses,
            user_profile=input.user_profile,
        )

        report = DiagnosisReport(
            summary=ReportSummary(
                totalQuestions=len(qa_pairs),
                overallScore=overall_score,
                contentAvg=content_avg,
                speechAvg=speech_avg,
                topStrengths=top_strengths,
                topWeaknesses=top_weaknesses,
            ),
            perQuestion=per_question,
            improvementPlan=improvement_plan,
            comparedToLast=compared_to_last,
        )

        return ToolResult.ok_result(report.model_dump(by_alias=True, exclude_none=True))


def build_per_question_report(
    *,
    qa_pairs: list[ReportQaPair],
    content_diagnoses: list[ContentDiagnosisInput],
    speech_diagnoses: list[SpeechDiagnosisInput],
) -> list[PerQuestionReport]:
    items: list[PerQuestionReport] = []

    content_by_question = {
        item.question_index: item
        for item in content_diagnoses
        if item.question_index is not None
    }
    speech_by_question = {
        item.question_index: item
        for item in speech_diagnoses
        if item.question_index is not None
    }
    has_content_indexes = bool(content_by_question)
    has_speech_indexes = bool(speech_by_question)

    for index, qa in enumerate(qa_pairs):
        content = (
            content_by_question.get(qa.index)
            if has_content_indexes
            else content_diagnoses[index] if index < len(content_diagnoses) else None
        )
        speech = (
            speech_by_question.get(qa.index)
            if has_speech_indexes
            else speech_diagnoses[index] if index < len(speech_diagnoses) else None
        )

        key_issue = "无明显问题"
        if content and content.key_missing:
            key_issue = content.key_missing[0]
        elif content and content.inaccuracies:
            key_issue = content.inaccuracies[0]

        items.append(
            PerQuestionReport(
                index=qa.index,
                question=truncate_text(qa.question, 80),
                contentScore=content.overall_score if content else 0,
                speechScore=speech.overall_score if speech else None,
                keyIssue=key_issue,
            )
        )

    return items


async def generate_improvement_plan(
    *,
    top_weaknesses: list[str],
    content_diagnoses: list[ContentDiagnosisInput],
    ctx: ToolContext,
) -> ImprovementPlan:
    fallback = generate_rule_based_improvement_plan(
        top_weaknesses=top_weaknesses,
        content_diagnoses=content_diagnoses,
    )

    if ctx.query_engine is None:
        return fallback

    prompt = build_improvement_plan_prompt(
        top_weaknesses=top_weaknesses,
        content_diagnoses=content_diagnoses,
    )

    try:
        response = await ctx.query_engine.query(
            QueryParams(
                task="generate_report",
                messages=[
                    Message(role="user", content=prompt),
                ],
                system_prompt=(
                    "你是技术面试训练教练。"
                    "请根据诊断结果生成具体、可执行、分阶段的改进计划。"
                    "只输出 JSON，不要输出 Markdown 或解释。"
                ),
                temperature=0.2,
                use_cache=False,
            )
        )

        if not response.content:
            return fallback

        payload = parse_json_object(response.content)
        return ImprovementPlan.model_validate(payload)

    except Exception:
        return fallback


def build_improvement_plan_prompt(
    *,
    top_weaknesses: list[str],
    content_diagnoses: list[ContentDiagnosisInput],
) -> str:
    compact_diagnoses = [
        {
            "overallScore": item.overall_score,
            "keyMissing": item.key_missing[:5],
            "inaccuracies": item.inaccuracies[:5],
            "strengths": item.strengths[:5],
            "improvementPlan": item.improvement_plan,
        }
        for item in content_diagnoses
    ]

    return f"""
请基于以下面试诊断结果生成改进计划。

要求：
- 输出 JSON object
- 字段必须是 immediate、shortTerm、longTerm
- 每个字段是字符串数组
- immediate: 立即可改，偏表达结构和答题习惯
- shortTerm: 1-2 周内可提升，偏专项训练
- longTerm: 需要持续积累，偏系统能力和项目经验
- 每组 3 条以内
- 每条建议必须具体、可执行

Top weaknesses:
{json.dumps(top_weaknesses, ensure_ascii=False)}

Content diagnoses:
{json.dumps(compact_diagnoses, ensure_ascii=False)}
""".strip()


def generate_rule_based_improvement_plan(
    *,
    top_weaknesses: list[str],
    content_diagnoses: list[ContentDiagnosisInput],
) -> ImprovementPlan:
    immediate = [
        "每道题先用 1 句话给结论，再按 2-3 个要点展开，避免直接堆细节。",
        "回答结束前补一句总结，明确自己解决了什么问题、产生了什么结果。",
    ]

    if top_weaknesses:
        immediate.append(f"优先补齐最高频缺口：{top_weaknesses[0]}。")

    short_term = [
        "把高频面试题整理成“定义 → 原理 → 项目例子 → 权衡”的回答模板。",
        "针对每次遗漏的关键点建立错题表，并在 1-2 周内反复复述。",
    ]

    if len(top_weaknesses) >= 2:
        short_term.append(f"围绕“{top_weaknesses[1]}”做专项复盘，补充至少 2 个项目案例。")

    long_term = [
        "持续积累真实项目中的设计取舍、失败案例和指标结果，增强回答的实践可信度。",
        "建立个人知识库，把每次诊断中的遗漏点转化为可复用的面试素材。",
    ]

    dimension_scores = collect_dimension_averages(content_diagnoses)
    weak_dimensions = [
        name
        for name, score in sorted(dimension_scores.items(), key=lambda item: item[1])
        if score < 70
    ]

    if weak_dimensions:
        long_term.append(
            f"长期重点提升维度：{', '.join(weak_dimensions[:3])}。"
        )

    return ImprovementPlan(
        immediate=immediate[:3],
        shortTerm=short_term[:3],
        longTerm=long_term[:3],
    )


def build_compared_to_last(
    *,
    overall_score: int,
    content_diagnoses: list[ContentDiagnosisInput],
    user_profile: UserProfile | None,
) -> ComparedToLast | None:
    if user_profile is None or user_profile.last_diagnosis_score is None:
        return None

    current_dimension_scores = collect_dimension_averages(content_diagnoses)

    improved: list[str] = []
    declined: list[str] = []

    for dimension, current_score in current_dimension_scores.items():
        previous_score = user_profile.last_dimension_scores.get(dimension)

        if previous_score is None:
            continue

        delta = current_score - previous_score

        if delta >= 5:
            improved.append(dimension)
        elif delta <= -5:
            declined.append(dimension)

    return ComparedToLast(
        scoreChange=overall_score - user_profile.last_diagnosis_score,
        improvedDimensions=improved,
        declinedDimensions=declined,
    )


def collect_dimension_averages(
    content_diagnoses: list[ContentDiagnosisInput],
) -> dict[str, int]:
    buckets: dict[str, list[int]] = {
        "completeness": [],
        "depth": [],
        "accuracy": [],
        "practicality": [],
    }

    for diagnosis in content_diagnoses:
        if diagnosis.dimensions is None:
            continue

        for name in buckets:
            value = getattr(diagnosis.dimensions, name)
            if value is not None:
                buckets[name].append(value.score)

    averages: dict[str, int] = {}

    for name, scores in buckets.items():
        if scores:
            averages[name] = round(sum(scores) / len(scores))

    return averages


def find_top_recurring(items: list[str], limit: int) -> list[str]:
    normalized_items = [normalize_text(item) for item in items if normalize_text(item)]

    if not normalized_items:
        return []

    counts = Counter(normalized_items)

    return [
        item
        for item, _count in counts.most_common(limit)
    ]


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def truncate_text(text: str, max_length: int) -> str:
    text = text.strip()

    if len(text) <= max_length:
        return text

    return text[:max_length].rstrip() + "..."


def parse_json_object(content: str) -> dict[str, Any]:
    cleaned = strip_json_code_fence(content.strip())

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise

        data = json.loads(match.group(0))

    if not isinstance(data, dict):
        raise ValueError("expected JSON object")

    return data


def strip_json_code_fence(content: str) -> str:
    if content.startswith("```"):
        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )
        content = re.sub(r"\s*```$", "", content)

    return content.strip()
