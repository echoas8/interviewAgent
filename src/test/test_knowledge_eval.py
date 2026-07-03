from __future__ import annotations

from pathlib import Path

import pytest

import knowledge.eval as eval_module
from knowledge.eval import (
    SearchEvaluationCase,
    SearchEvaluationReport,
    evaluate_search,
)
from knowledge.types import SearchResult


class _FakeSearch:
    def __init__(self, responses: dict[str, list[SearchResult]]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, object]] = []

    async def search(self, query: str, opts=None) -> list[SearchResult]:
        self.calls.append((query, opts))
        return self.responses.get(query, [])


def _result(
    *,
    dimension: str,
    expert_answer: str,
    similarity: float = 0.9,
) -> SearchResult:
    return SearchResult(
        id=f"{dimension}:1",
        dimension=dimension,
        dimensionLabel=dimension,
        question="reference question",
        source=None,
        noviceAnswer="novice",
        expertAnswer=expert_answer,
        gapAnalysis="gap",
        keywords=[],
        similarity=similarity,
        matchType="embedding",
    )


@pytest.mark.asyncio
async def test_evaluate_search_reports_dimension_keyword_and_miss(
    capsys: pytest.CaptureFixture[str],
) -> None:
    search = _FakeSearch(
        {
            "dimension hit": [
                _result(
                    dimension="memory-context",
                    expert_answer="unrelated wording",
                )
            ],
            "keyword hit": [
                _result(
                    dimension="other",
                    expert_answer="Use RERANK after retrieval.",
                )
            ],
            "miss": [],
        }
    )
    cases = [
        SearchEvaluationCase(
            query="dimension hit",
            expectedDimension="memory-context",
            expectedKeywords=["memory"],
        ),
        {
            "query": "keyword hit",
            "expectedDimension": "rag-retrieval",
            "expectedKeywords": ["rerank"],
        },
        SearchEvaluationCase(
            query="miss",
            expectedDimension="fault-tolerance",
            expectedKeywords=["fallback"],
        ),
    ]

    report = await evaluate_search(search, cases, limit=3, threshold=0.4)  # type: ignore[arg-type]

    assert report.total == 3
    assert report.hits == 2
    assert report.dimension_hits == 1
    assert report.keyword_hits == 1
    assert report.accuracy == pytest.approx(2 / 3)
    assert report.items[1].matched_keywords == ["rerank"]
    assert [call[1] for call in search.calls] == [
        {"limit": 3, "threshold": 0.4},
        {"limit": 3, "threshold": 0.4},
        {"limit": 3, "threshold": 0.4},
    ]

    output = capsys.readouterr().out
    assert output.count("[✓]") == 2
    assert output.count("[✗]") == 1
    assert "Accuracy: 2/3 (66.7%)" in output
    assert "Dimension hits: 1/3 | Keyword hits: 1/3" in output


@pytest.mark.asyncio
async def test_evaluate_search_rejects_empty_cases() -> None:
    with pytest.raises(ValueError, match="test_cases"):
        await evaluate_search(_FakeSearch({}), [])  # type: ignore[arg-type]


def test_eval_cli_returns_failure_below_minimum_accuracy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "knowledge.db"
    db_path.touch()

    async def fake_run_default_evaluation(*args, **kwargs):
        return SearchEvaluationReport(
            total=5,
            hits=3,
            dimension_hits=2,
            keyword_hits=2,
            accuracy=0.6,
            items=[],
        )

    monkeypatch.setenv("GITEE_AI_API_KEY", "test-key")
    monkeypatch.setattr(
        eval_module,
        "run_default_evaluation",
        fake_run_default_evaluation,
    )

    exit_code = eval_module.main(
        [
            "--db-path",
            str(db_path),
            "--min-accuracy",
            "0.8",
        ]
    )

    assert exit_code == 1
