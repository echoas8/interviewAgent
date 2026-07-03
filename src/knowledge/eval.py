from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from knowledge.search import (
    DEFAULT_SIMILARITY_THRESHOLD,
    KnowledgeSearch,
)
from knowledge.store import KnowledgeStore
from knowledge.types import MatchType


class SearchEvaluationCase(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    query: str = Field(min_length=1)
    expected_dimension: str = Field(alias="expectedDimension", min_length=1)
    expected_keywords: list[str] = Field(
        default_factory=list,
        alias="expectedKeywords",
    )


class SearchEvaluationItem(BaseModel):
    query: str
    expected_dimension: str
    actual_dimension: str | None
    matched_keywords: list[str]
    similarity: float | None
    match_type: MatchType | None
    dimension_match: bool
    keyword_match: bool
    hit: bool


class SearchEvaluationReport(BaseModel):
    total: int
    hits: int
    dimension_hits: int
    keyword_hits: int
    accuracy: float = Field(ge=0, le=1)
    items: list[SearchEvaluationItem]


DEFAULT_TEST_CASES: tuple[SearchEvaluationCase, ...] = (
    SearchEvaluationCase(
        query="Agent 的记忆系统怎么设计",
        expectedDimension="memory-context",
        expectedKeywords=["长短期", "memory"],
    ),
    SearchEvaluationCase(
        query="ReAct 和 Plan-and-Execute 怎么选",
        expectedDimension="architecture-design",
        expectedKeywords=["ReAct", "Plan"],
    ),
    SearchEvaluationCase(
        query="RAG 检索质量怎么提升",
        expectedDimension="rag-retrieval",
        expectedKeywords=["chunk", "embedding", "rerank"],
    ),
    SearchEvaluationCase(
        query="多 Agent 之间怎么通信",
        expectedDimension="multi-agent-collab",
        expectedKeywords=["消息", "协议"],
    ),
    SearchEvaluationCase(
        query="Tool 调用失败了怎么兜底",
        expectedDimension="fault-tolerance",
        expectedKeywords=["重试", "fallback"],
    ),
)


async def evaluate_search(
    search: KnowledgeSearch,
    test_cases: Sequence[SearchEvaluationCase | Mapping[str, Any]],
    *,
    limit: int = 3,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    output: Callable[[str], None] | None = print,
) -> SearchEvaluationReport:
    if not test_cases:
        raise ValueError("test_cases cannot be empty")
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")

    cases = [
        case
        if isinstance(case, SearchEvaluationCase)
        else SearchEvaluationCase.model_validate(case)
        for case in test_cases
    ]
    items: list[SearchEvaluationItem] = []

    for case in cases:
        results = await search.search(
            case.query,
            {
                "limit": limit,
                "threshold": threshold,
            },
        )
        top_result = results[0] if results else None
        dimension_match = (
            top_result is not None
            and top_result.dimension == case.expected_dimension
        )
        matched_keywords = (
            _find_matching_keywords(
                top_result.expert_answer,
                case.expected_keywords,
            )
            if top_result is not None
            else []
        )
        keyword_match = bool(matched_keywords)
        hit = dimension_match or keyword_match

        item = SearchEvaluationItem(
            query=case.query,
            expected_dimension=case.expected_dimension,
            actual_dimension=(top_result.dimension if top_result else None),
            matched_keywords=matched_keywords,
            similarity=(top_result.similarity if top_result else None),
            match_type=(top_result.match_type if top_result else None),
            dimension_match=dimension_match,
            keyword_match=keyword_match,
            hit=hit,
        )
        items.append(item)

        if output is not None:
            output(_format_item(item))

    hits = sum(item.hit for item in items)
    dimension_hits = sum(item.dimension_match for item in items)
    keyword_hits = sum(item.keyword_match for item in items)
    report = SearchEvaluationReport(
        total=len(items),
        hits=hits,
        dimension_hits=dimension_hits,
        keyword_hits=keyword_hits,
        accuracy=hits / len(items),
        items=items,
    )

    if output is not None:
        output("")
        output(
            f"Accuracy: {report.hits}/{report.total} "
            f"({report.accuracy * 100:.1f}%)"
        )
        output(
            f"Dimension hits: {report.dimension_hits}/{report.total} | "
            f"Keyword hits: {report.keyword_hits}/{report.total}"
        )

    return report


async def run_default_evaluation(
    db_path: str | Path,
    *,
    limit: int = 3,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> SearchEvaluationReport:
    with KnowledgeStore(db_path) as store:
        async with KnowledgeSearch(store) as search:
            return await evaluate_search(
                search,
                DEFAULT_TEST_CASES,
                limit=limit,
                threshold=threshold,
            )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate-knowledge-search",
        description="Evaluate hybrid retrieval against the default test cases.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        required=True,
        help="SQLite knowledge database path.",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=3,
        help="Number of search results considered per query (default: 3).",
    )
    parser.add_argument(
        "--threshold",
        type=_probability,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help=(
            "Minimum embedding cosine similarity from 0 to 1 "
            f"(default: {DEFAULT_SIMILARITY_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--min-accuracy",
        type=_probability,
        default=0.0,
        help="Exit with status 1 if accuracy is below this 0-1 value.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if not args.db_path.is_file():
        parser.error(f"Knowledge database does not exist: {args.db_path}")
    if not os.getenv("GITEE_AI_API_KEY"):
        parser.error("GITEE_AI_API_KEY must be set for embedding search")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = asyncio.run(
        run_default_evaluation(
            args.db_path,
            limit=args.limit,
            threshold=args.threshold,
        )
    )

    return 0 if report.accuracy >= args.min_accuracy else 1


def _find_matching_keywords(text: str, keywords: Sequence[str]) -> list[str]:
    normalized_text = text.casefold()
    return [
        keyword
        for keyword in keywords
        if keyword and keyword.casefold() in normalized_text
    ]


def _format_item(item: SearchEvaluationItem) -> str:
    indicator = "✓" if item.hit else "✗"
    query = item.query[:40] + ("..." if len(item.query) > 40 else "")
    dimension = item.actual_dimension or "NO RESULT"
    similarity = (
        f"{item.similarity:.3f}" if item.similarity is not None else "N/A"
    )
    return f'[{indicator}] "{query}" → {dimension} (sim: {similarity})'


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
