# src/interview_diagnosis_agent/tools/knowledge_base.py

from __future__ import annotations

import inspect
from typing import Any, Literal, Mapping, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field

from tools.base import BaseTool
from tools.types import ToolContext, ToolResult


KBDimension = Literal[
    "agent-concepts",
    "ai-code-testing",
    "architecture-design",
    "business-ai-engineering",
    "engineering-pitfalls",
    "eval-and-vision",
    "fault-tolerance",
    "memory-context",
    "multi-agent-collab",
    "project-deep-dive",
    "prompt-engineering",
    "rag-retrieval",
    "tool-management",
    "training-and-data",
    # 兼容早期 Tool schema 中的维度名称。
    "agent-basic",
    "tool-calling",
    "memory",
    "planning",
    "multi-agent",
    "engineering",
    "model-capability",
]


class KBQueryInput(BaseModel):
    question: str = Field(
        min_length=1,
        description="要检索的面试问题",
    )
    dimension: KBDimension | None = Field(
        default=None,
        description="限定检索的维度",
    )
    limit: int = Field(
        default=3,
        ge=1,
        le=10,
        description="返回结果数量，默认 3",
    )


class KBResult(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    question: str
    novice_answer: str = Field(alias="noviceAnswer")
    expert_answer: str = Field(alias="expertAnswer")
    gap: str
    dimension: str
    dimension_label: str | None = Field(default=None, alias="dimensionLabel")
    similarity: float = Field(ge=0)


class KBQueryOutput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    results: list[KBResult]
    total_matched: int = Field(alias="totalMatched")


class KnowledgeBaseLike(Protocol):
    def search_fts(
        self,
        question: str,
        *,
        dimension: str | None = None,
        limit: int = 6,
    ) -> Sequence[KBResult | Mapping[str, Any]]:
        ...

    async def search_embedding(
        self,
        question: str,
        *,
        dimension: str | None = None,
        limit: int = 6,
    ) -> Sequence[KBResult | Mapping[str, Any]]:
        ...


class KnowledgeBaseTool(BaseTool[KBQueryInput, dict[str, Any]]):
    name = "query_knowledge_base"
    description = (
        "从面试知识库中检索与给定问题最相关的参考答案。"
        "返回高手答、新手答和差距分析。"
    )
    input_model = KBQueryInput

    async def _execute(
        self,
        input: KBQueryInput,
        ctx: ToolContext,
    ) -> ToolResult[dict[str, Any]]:
        kb = ctx.knowledge_base

        if kb is None:
            return ToolResult.service_error(
                "knowledge_base dependency is required for query_knowledge_base"
            )

        dimension = _normalize_dimension(input.dimension)
        unified_search = getattr(kb, "search", None)

        if callable(unified_search):
            unified_raw = await _call_unified_search(
                unified_search,
                question=input.question,
                dimension=dimension,
                limit=input.limit,
            )
            merged = [_coerce_kb_result(item) for item in unified_raw]
        else:
            search_limit = input.limit * 2

            fts_raw = await _call_kb_search(
                kb,
                snake_name="search_fts",
                camel_name="searchFTS",
                question=input.question,
                dimension=dimension,
                limit=search_limit,
            )

            embedding_raw = await _call_kb_search(
                kb,
                snake_name="search_embedding",
                camel_name="searchEmbedding",
                question=input.question,
                dimension=dimension,
                limit=search_limit,
            )

            fts_results = [_coerce_kb_result(item) for item in fts_raw]
            embedding_results = [_coerce_kb_result(item) for item in embedding_raw]

            merged = merge_and_rank(
                fts=fts_results,
                embedding=embedding_results,
                limit=input.limit,
            )

        output = KBQueryOutput(
            results=merged,
            totalMatched=len(merged),
        )

        # by_alias=True 保持和 TS 输出一致：noviceAnswer / expertAnswer / totalMatched
        return ToolResult.ok_result(
            output.model_dump(by_alias=True, exclude_none=True)
        )


async def _call_unified_search(
    method: Any,
    *,
    question: str,
    dimension: str | None,
    limit: int,
) -> Sequence[Any]:
    options = {
        "dimension": dimension,
        "limit": limit,
    }

    try:
        result = method(question, options)
    except TypeError:
        result = method(
            question,
            dimension=dimension,
            limit=limit,
        )

    if inspect.isawaitable(result):
        result = await result

    return result or []


async def _call_kb_search(
    kb: Any,
    *,
    snake_name: str,
    camel_name: str,
    question: str,
    dimension: str | None,
    limit: int,
) -> Sequence[Any]:
    method = getattr(kb, snake_name, None) or getattr(kb, camel_name, None)

    if method is None:
        raise RuntimeError(
            f"knowledge_base must implement {snake_name}() or {camel_name}()"
        )

    try:
        result = method(
            question,
            dimension=dimension,
            limit=limit,
        )
    except TypeError:
        result = method(
            question,
            {
                "dimension": dimension,
                "limit": limit,
            },
        )

    if inspect.isawaitable(result):
        result = await result

    if result is None:
        return []

    return result


def _coerce_kb_result(item: KBResult | Mapping[str, Any]) -> KBResult:
    if isinstance(item, KBResult):
        return item

    to_tool_result = getattr(item, "to_tool_result", None)
    if callable(to_tool_result):
        return KBResult.model_validate(to_tool_result())

    return KBResult.model_validate(item)


def _normalize_dimension(dimension: str | None) -> str | None:
    aliases = {
        "agent-basic": "agent-concepts",
        "tool-calling": "tool-management",
        "memory": "memory-context",
        "planning": "architecture-design",
        "multi-agent": "multi-agent-collab",
        "engineering": "engineering-pitfalls",
        "model-capability": "eval-and-vision",
    }
    return aliases.get(dimension, dimension)


def merge_and_rank(
    *,
    fts: list[KBResult],
    embedding: list[KBResult],
    limit: int,
) -> list[KBResult]:
    """
    合并 FTS 和 embedding 结果。

    策略：
    1. embedding 优先进入候选集；
    2. FTS 补充召回；
    3. 相同 question + dimension 去重；
    4. 如果同一结果被两个通道召回，给轻微加权；
    5. 最终按 similarity 降序。
    """
    merged: dict[str, KBResult] = {}

    for result in embedding:
        key = _dedupe_key(result)
        merged[key] = result

    for result in fts:
        key = _dedupe_key(result)

        if key not in merged:
            merged[key] = result
            continue

        existing = merged[key]

        boosted_similarity = min(
            1.0,
            max(existing.similarity, result.similarity) + 0.03,
        )

        merged[key] = existing.model_copy(
            update={
                "similarity": boosted_similarity,
            }
        )

    return sorted(
        merged.values(),
        key=lambda item: item.similarity,
        reverse=True,
    )[:limit]


def _dedupe_key(result: KBResult) -> str:
    normalized_question = " ".join(result.question.lower().split())
    return f"{result.dimension}:{normalized_question[:80]}"
