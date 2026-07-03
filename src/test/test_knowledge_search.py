from __future__ import annotations

import pytest

from knowledge.search import KnowledgeSearch, cosine_similarity, tokenize
from knowledge.store import KnowledgeStore
from knowledge.types import KnowledgeEntry, SearchResult
from query_engine.embedding import EmbeddingParams, EmbeddingResponse
from query_engine.provider import TokenUsage
from tools.knowledge_base import KnowledgeBaseTool
from tools.types import ToolContext


class _FakeEmbeddingProvider:
    name = "fake_embedding"

    def __init__(self, query_embedding: list[float]) -> None:
        self.query_embedding = query_embedding
        self.calls: list[EmbeddingParams] = []

    async def embed(self, params: EmbeddingParams) -> EmbeddingResponse:
        self.calls.append(params)
        return EmbeddingResponse(
            embeddings=[self.query_embedding],
            model=params.model or "fake-model",
            usage=TokenUsage(input_tokens=3),
        )


def _entry(
    entry_id: str,
    *,
    question: str,
    embedding: list[float] | None,
    dimension: str = "agent-basic",
) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=entry_id,
        dimension=dimension,
        dimensionLabel="Agent 基础",
        question=question,
        source=None,
        noviceAnswer="简单回答",
        expertAnswer="包含状态管理、检索和失败恢复的专家回答。",
        gapAnalysis="缺少工程细节。",
        keywords=["Agent"],
        embedding=embedding,
    )


def _ranked_result(
    entry_id: str,
    *,
    question: str,
    dimension: str,
    similarity: float,
    match_type: str,
) -> SearchResult:
    entry = _entry(
        entry_id,
        question=question,
        embedding=None,
        dimension=dimension,
    )
    return SearchResult.model_validate(
        {
            **entry.model_dump(),
            "similarity": similarity,
            "matchType": match_type,
            "ftsScore": similarity if match_type == "fts" else None,
            "embeddingScore": (
                similarity if match_type == "embedding" else None
            ),
        }
    )


def test_tokenize_splits_languages_and_deduplicates() -> None:
    assert tokenize("RAG，RAG Agent；工具调用 A") == [
        "RAG",
        "Agent",
        "工具调用",
    ]


def test_tokenize_expands_domain_specific_query_terms() -> None:
    tokens = tokenize("多 Agent 之间怎么通信")

    assert "multi-agent" in tokens
    assert "A2A" in tokens
    assert "Agent协作" in tokens
    assert "通信机制" in tokens


def test_cosine_similarity_handles_normal_zero_and_invalid_dimensions() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    with pytest.raises(ValueError, match="dimensions"):
        cosine_similarity([1.0], [1.0, 0.0])


def test_search_fts_uses_schema_index_and_dimension_filter(tmp_path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch(
        [
            _entry(
                "agent-basic:1",
                question="Reliable RAG retrieval architecture",
                embedding=None,
            ),
            _entry(
                "memory:1",
                question="Reliable retrieval for memory",
                embedding=None,
                dimension="memory",
            ),
        ]
    )
    search = KnowledgeSearch(
        store,
        _FakeEmbeddingProvider([1.0, 0.0]),
        dimensions=2,
    )

    results = search.search_fts(
        "RAG retrieval",
        dimension="agent-basic",
        limit=5,
    )

    assert [result.id for result in results] == ["agent-basic:1"]
    assert results[0].match_type == "fts"
    assert results[0].similarity == pytest.approx(1.0)
    store.close()


def test_search_fts_matches_chinese_substrings_with_trigram(tmp_path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch(
        [
            _entry(
                "memory:1",
                question="Agent 记忆系统的长期状态应该怎样维护？",
                embedding=None,
                dimension="memory",
            )
        ]
    )
    search = KnowledgeSearch(
        store,
        _FakeEmbeddingProvider([1.0, 0.0]),
        dimensions=2,
    )

    results = search.search_fts("记忆系统", limit=3)

    assert [result.id for result in results] == ["memory:1"]
    store.close()


@pytest.mark.asyncio
async def test_hybrid_search_merges_both_channels_and_preserves_types(
    tmp_path,
) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch(
        [
            _entry(
                "agent-basic:1",
                question="Reliable retrieval architecture",
                embedding=[1.0, 0.0],
            ),
            _entry(
                "agent-basic:2",
                question="Semantic alternative wording",
                embedding=[0.9, 0.1],
            ),
            _entry(
                "agent-basic:3",
                question="Reliable retrieval exact match",
                embedding=[0.0, 1.0],
            ),
        ]
    )
    provider = _FakeEmbeddingProvider([1.0, 0.0])
    search = KnowledgeSearch(store, provider, dimensions=2)

    results = await search.search(
        "reliable retrieval",
        {"limit": 3, "threshold": 0.5},
    )

    by_id = {result.id: result for result in results}
    assert set(by_id) == {
        "agent-basic:1",
        "agent-basic:2",
        "agent-basic:3",
    }
    assert by_id["agent-basic:1"].match_type == "both"
    assert by_id["agent-basic:2"].match_type == "embedding"
    assert by_id["agent-basic:3"].match_type == "fts"
    assert 0 < by_id["agent-basic:1"].similarity < 1.0
    assert by_id["agent-basic:1"].fts_score is not None
    assert by_id["agent-basic:1"].embedding_score == pytest.approx(1.0)
    assert by_id["agent-basic:2"].similarity > by_id["agent-basic:3"].similarity

    assert len(provider.calls) == 1
    assert provider.calls[0].input == "reliable retrieval"
    assert provider.calls[0].dimensions == 2
    assert provider.calls[0].instruction is not None
    store.close()


def test_dynamic_weights_prefer_high_confidence_fts_for_exact_failure_query(
    tmp_path,
) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    search = KnowledgeSearch(
        store,
        _FakeEmbeddingProvider([1.0, 0.0]),
        dimensions=2,
    )
    fts = [
        _ranked_result(
            "fault-tolerance:1",
            question="Tool 调用失败了怎么兜底？",
            dimension="fault-tolerance",
            similarity=1.0,
            match_type="fts",
        ),
        _ranked_result(
            "tool-management:1",
            question="Tool 调用参数怎么管理？",
            dimension="tool-management",
            similarity=0.70,
            match_type="fts",
        ),
    ]
    embedding = [
        _ranked_result(
            "project-deep-dive:1",
            question="如何复盘项目故障？",
            dimension="project-deep-dive",
            similarity=0.90,
            match_type="embedding",
        ),
        _ranked_result(
            "engineering-pitfalls:1",
            question="常见工程问题有哪些？",
            dimension="engineering-pitfalls",
            similarity=0.80,
            match_type="embedding",
        ),
    ]

    results = search.merge_results(
        fts,
        embedding,
        query="Tool 调用失败了怎么兜底",
        limit=3,
    )

    assert results[0].id == "fault-tolerance:1"
    assert results[0].similarity == pytest.approx(0.60)
    assert next(
        result for result in results if result.id == "project-deep-dive:1"
    ).similarity == pytest.approx(0.40)
    store.close()


def test_dynamic_weights_prefer_embedding_when_fts_is_ambiguous(tmp_path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    search = KnowledgeSearch(
        store,
        _FakeEmbeddingProvider([1.0, 0.0]),
        dimensions=2,
    )
    fts = [
        _ranked_result(
            "fts:1",
            question="A broad lexical match",
            dimension="other",
            similarity=1.0,
            match_type="fts",
        ),
        _ranked_result(
            "fts:2",
            question="Another broad lexical match",
            dimension="other",
            similarity=0.98,
            match_type="fts",
        ),
    ]
    embedding = [
        _ranked_result(
            "memory:1",
            question="How should memory be designed?",
            dimension="memory",
            similarity=0.90,
            match_type="embedding",
        ),
        _ranked_result(
            "memory:2",
            question="A weaker semantic match",
            dimension="memory",
            similarity=0.70,
            match_type="embedding",
        ),
    ]

    results = search.merge_results(
        fts,
        embedding,
        query="memory architecture",
        limit=4,
    )

    assert results[0].id == "memory:1"
    assert results[0].similarity == pytest.approx(0.65)
    fts_top = next(result for result in results if result.id == "fts:1")
    assert fts_top.similarity == pytest.approx(0.35)
    store.close()


@pytest.mark.asyncio
async def test_embedding_search_skips_stale_vector_dimensions(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch(
        [
            _entry(
                "agent-basic:legacy",
                question="Legacy vector",
                embedding=[1.0, 0.0, 0.0],
            )
        ]
    )
    search = KnowledgeSearch(
        store,
        _FakeEmbeddingProvider([1.0, 0.0]),
        dimensions=2,
    )

    results = await search.search_embedding("legacy", threshold=0)

    assert results == []
    assert "Skipping knowledge entry agent-basic:legacy" in caplog.text
    store.close()


@pytest.mark.asyncio
async def test_knowledge_search_is_compatible_with_knowledge_base_tool(
    tmp_path,
) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch(
        [
            _entry(
                "agent-basic:1",
                question="Reliable retrieval architecture",
                embedding=[1.0, 0.0],
                dimension="agent-concepts",
            )
        ]
    )
    search = KnowledgeSearch(
        store,
        _FakeEmbeddingProvider([1.0, 0.0]),
        dimensions=2,
    )

    result = await KnowledgeBaseTool().execute(
        {
            "question": "reliable retrieval",
            "dimension": "agent-basic",
            "limit": 1,
        },
        ToolContext(knowledge_base=search),
    )

    assert result.success is True
    assert result.data is not None
    assert result.data["totalMatched"] == 1
    assert result.data["results"][0]["question"] == (
        "Reliable retrieval architecture"
    )
    store.close()
