
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.messages import Message
from query_engine.engine import QueryParams
from tools.base import BaseTool
from tools.knowledge_base import KBResult
from tools.types import ToolContext, ToolResult


class AnalyzeInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    question: str = Field(min_length=1, description="面试问题")
    user_answer: str = Field(
        alias="userAnswer",
        min_length=1,
        description="用户的回答",
    )
    reference_answers: list[KBResult] = Field(
        alias="referenceAnswers",
        min_length=1,
        description="知识库中的参考答案",
    )
    rubric: str | None = Field(
        default=None,
        description="额外的评分标准",
    )


class DimensionDiagnosis(BaseModel):
    score: int = Field(ge=0, le=100)
    detail: str


class DiagnosisDimensions(BaseModel):
    completeness: DimensionDiagnosis
    depth: DimensionDiagnosis
    accuracy: DimensionDiagnosis
    practicality: DimensionDiagnosis


class ContentDiagnosis(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    overall_score: int = Field(alias="overallScore", ge=0, le=100)
    dimensions: DiagnosisDimensions
    key_missing: list[str] = Field(alias="keyMissing")
    inaccuracies: list[str]
    strengths: list[str]
    improvement_plan: str = Field(alias="improvementPlan")


class AnalyzeContentTool(BaseTool[AnalyzeInput, dict[str, Any]]):
    name = "analyze_content"
    description = (
        "对比用户的面试回答与知识库参考答案，"
        "从完整性、深度、准确性、实践性四个维度诊断内容质量。"
    )
    input_model = AnalyzeInput

    async def _execute(
        self,
        input: AnalyzeInput,
        ctx: ToolContext,
    ) -> ToolResult[dict[str, Any]]:
        if ctx.query_engine is None:
            return ToolResult.service_error(
                "query_engine dependency is required for analyze_content"
            )

        system_prompt = _build_system_prompt()
        user_prompt = _build_user_prompt(input)

        response = await ctx.query_engine.query(
            QueryParams(
                task="diagnose_content",
                messages=[
                    Message(role="user", content=user_prompt),
                ],
                system_prompt=system_prompt,
                temperature=0,
                use_cache=True,
            )
        )

        if not response.content:
            return ToolResult.service_error("LLM 返回内容为空")

        try:
            payload = _parse_json_object(response.content)
            diagnosis = ContentDiagnosis.model_validate(payload)
        except Exception as exc:
            return ToolResult.service_error(f"LLM 输出非法 JSON 或不符合诊断 schema: {exc}")

        # by_alias=True 保持和 TypeScript 输出字段一致：
        # overallScore / keyMissing / improvementPlan
        return ToolResult.ok_result(
            diagnosis.model_dump(by_alias=True)
        )


def _build_system_prompt() -> str:
    schema = ContentDiagnosis.model_json_schema(by_alias=True)

    return f"""
你是一位资深技术面试官和诊断专家。你的任务是对比候选人的回答与参考答案，给出精确的结构化诊断。

评分维度，各 0-100：
- completeness: 是否覆盖了所有关键点
- depth: 是否有递进分析，不只是表面描述
- accuracy: 技术细节是否正确
- practicality: 是否有实际经验支撑

诊断要求：
- 不要客气，直接指出问题
- keyMissing 只列遗漏的关键点
- inaccuracies 只列技术错误或明显误导
- strengths 只列真实做得好的地方
- improvementPlan 必须具体、可执行

你必须只输出 JSON，不要输出 Markdown，不要输出解释。
JSON 必须符合以下 schema：

{json.dumps(schema, ensure_ascii=False, indent=2)}
""".strip()


def _build_user_prompt(input: AnalyzeInput) -> str:
    references = "\n\n".join(
        _format_reference_answer(reference, index)
        for index, reference in enumerate(input.reference_answers, start=1)
    )

    rubric_block = (
        f"\n\n## 额外评分标准\n{input.rubric.strip()}"
        if input.rubric
        else ""
    )

    return f"""
## 面试问题
{input.question}

## 候选人回答
{input.user_answer}

## 参考答案
{references}
{rubric_block}

请输出诊断结果 JSON。
""".strip()


def _format_reference_answer(reference: KBResult, index: int) -> str:
    return f"""
### 参考 {index}

维度：
{reference.dimension}

高手答：
{reference.expert_answer}

新手答：
{reference.novice_answer}

差距分析：
{reference.gap}

相似度：
{reference.similarity}
""".strip()


def _parse_json_object(content: str) -> dict[str, Any]:
    cleaned = _strip_json_code_fence(content.strip())

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # 兜底处理：有些模型会在 JSON 前后加解释文本。
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise

        data = json.loads(match.group(0))

    if not isinstance(data, dict):
        raise ValueError("expected JSON object")

    return data


def _strip_json_code_fence(content: str) -> str:
    if content.startswith("```"):
        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )
        content = re.sub(r"\s*```$", "", content)

    return content.strip()