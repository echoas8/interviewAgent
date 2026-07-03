from __future__ import annotations

import pytest

from knowledge.embed import build_embedding_text, generate_embeddings
from knowledge.types import KnowledgeEntry
from query_engine.embedding import EmbeddingParams, EmbeddingResponse
from query_engine.provider import TokenUsage


class _FakeEmbeddingProvider:
    name = "fake_embedding"

    def __init__(self) -> None:
        self.calls: list[EmbeddingParams] = []
        self.next_value = 0

    async def embed(self, params: EmbeddingParams) -> EmbeddingResponse:
        self.calls.append(params)
        inputs = [params.input] if isinstance(params.input, str) else params.input
        embeddings: list[list[float]] = []

        for _ in inputs:
            embeddings.append([float(self.next_value)])
            self.next_value += 1

        return EmbeddingResponse(
            embeddings=embeddings,
            model=params.model or "fake-model",
            usage=TokenUsage(input_tokens=len(inputs)),
        )


def _entry(index: int, *, expert_answer: str = "expert answer") -> KnowledgeEntry:
    return KnowledgeEntry(
        id=f"test:{index}",
        dimension="test",
        dimensionLabel="Test",
        question=f"question {index}",
        source=None,
        noviceAnswer="novice answer",
        expertAnswer=expert_answer,
        gapAnalysis="gap",
    )


def test_build_embedding_text_truncates_only_the_expert_answer() -> None:
    entry = _entry(1, expert_answer="答" * 600)

    text = build_embedding_text(entry)

    assert text == f"问题：question 1\n答案：{'答' * 500}"


@pytest.mark.asyncio
async def test_generate_embeddings_batches_and_preserves_entry_order() -> None:
    provider = _FakeEmbeddingProvider()
    entries = [_entry(1), _entry(2), _entry(3)]

    results = await generate_embeddings(
        entries,
        provider=provider,
        instruction="Represent interview knowledge for semantic retrieval",
        batch_size=2,
        batch_delay_seconds=0,
        dimensions=1,
    )

    assert [len(call.input) for call in provider.calls] == [2, 1]
    assert all(call.model == "Qwen3-Embedding-0.6B" for call in provider.calls)
    assert all(call.dimensions == 1 for call in provider.calls)
    assert all(
        call.instruction == "Represent interview knowledge for semantic retrieval"
        for call in provider.calls
    )
    assert [entry.embedding for entry in results] == [[0.0], [1.0], [2.0]]
    assert all(entry.embedding is None for entry in entries)


@pytest.mark.asyncio
async def test_generate_embeddings_returns_empty_without_creating_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITEE_AI_API_KEY", raising=False)

    assert await generate_embeddings([]) == []
