from __future__ import annotations

import inspect
import logging
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from knowledge.store import FTSMatch, KnowledgeStore
from knowledge.types import KnowledgeEntry, SearchOptions, SearchResult
from query_engine.embedding import EmbeddingParams, EmbeddingProvider
from query_engine.providers.gitee_embedding import (
    DEFAULT_GITEE_EMBEDDING_DIMENSIONS,
    DEFAULT_GITEE_EMBEDDING_MODEL,
    GiteeEmbeddingProvider,
)
from query_engine.retry import DEFAULT_RETRY_CONFIG, RetryConfig, with_retry


DEFAULT_SIMILARITY_THRESHOLD = 0.5
DEFAULT_CANDIDATE_MULTIPLIER = 3
DEFAULT_FTS_WEIGHT = 0.45
DEFAULT_EMBEDDING_WEIGHT = 0.55
DEFAULT_RRF_K = 10
HIGH_CONFIDENCE_FTS_WEIGHT = 0.60
HIGH_CONFIDENCE_EMBEDDING_WEIGHT = 0.65
FTS_MARGIN_THRESHOLD = 0.15
EMBEDDING_MARGIN_THRESHOLD = 0.05
QUERY_COVERAGE_THRESHOLD = 0.50
DEFAULT_QUERY_INSTRUCTION = (
    "Given an interview question, retrieve relevant expert answers and "
    "interview knowledge."
)

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_][A-Za-z0-9_.+#-]*|[\u3400-\u4dbf\u4e00-\u9fff]+"
)
_CHINESE_QUESTION_FILLERS_RE = re.compile(
    r"(?:怎么|如何|什么|为什么|是否|能否|之间|以及|还是|的|了|呢|吗|和|与)"
)
_QUERY_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "记忆系统": ("memory system", "记忆架构", "记忆机制"),
    "记忆": ("memory", "长期记忆", "短期记忆", "上下文管理"),
    "多 Agent": ("multi-agent", "A2A", "Agent协作", "多智能体"),
    "多Agent": ("multi-agent", "A2A", "Agent协作", "多智能体"),
    "通信": ("message", "消息机制", "通信机制", "协作协议"),
    "检索质量": ("rerank", "重排序", "召回率", "检索评估"),
    "失败": ("retry", "重试机制", "fallback", "容错机制"),
    "兜底": ("fallback", "降级策略", "容错机制"),
}
_GENERIC_QUERY_TERMS = {"agent", "tool", "rag", "llm", "ai"}

logger = logging.getLogger(__name__)


class KnowledgeSearch:
    """Hybrid FTS5 and embedding retrieval over a :class:`KnowledgeStore`."""

    def __init__(
        self,
        store: KnowledgeStore,
        embedding_provider: EmbeddingProvider | None = None,
        *,
        model: str = DEFAULT_GITEE_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_GITEE_EMBEDDING_DIMENSIONS,
        query_instruction: str | None = DEFAULT_QUERY_INSTRUCTION,
        retry_config: RetryConfig = DEFAULT_RETRY_CONFIG,
        fts_weight: float = DEFAULT_FTS_WEIGHT,
        embedding_weight: float = DEFAULT_EMBEDDING_WEIGHT,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero")
        if fts_weight < 0 or embedding_weight < 0:
            raise ValueError("retrieval channel weights cannot be negative")
        total_weight = fts_weight + embedding_weight
        if total_weight <= 0:
            raise ValueError("at least one retrieval channel weight must be positive")
        if rrf_k < 0:
            raise ValueError("rrf_k cannot be negative")

        self.store = store
        self._embedding_provider = embedding_provider
        self._owns_embedding_provider = embedding_provider is None
        self.model = model
        self.dimensions = dimensions
        self.query_instruction = query_instruction
        self.retry_config = retry_config
        self.fts_weight = fts_weight / total_weight
        self.embedding_weight = embedding_weight / total_weight
        self.rrf_k = rrf_k

    async def search(
        self,
        query: str,
        opts: SearchOptions | Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        _validate_query(query)
        options = (
            opts
            if isinstance(opts, SearchOptions)
            else SearchOptions.model_validate(opts or {})
        )
        threshold = (
            options.threshold
            if options.threshold is not None
            else DEFAULT_SIMILARITY_THRESHOLD
        )
        candidate_limit = options.limit * DEFAULT_CANDIDATE_MULTIPLIER

        fts_results = self.search_fts(
            query,
            dimension=options.dimension,
            limit=candidate_limit,
        )
        embedding_results = await self.search_embedding(
            query,
            dimension=options.dimension,
            limit=candidate_limit,
            threshold=threshold,
        )

        return self.merge_results(
            fts_results,
            embedding_results,
            query=query,
            limit=options.limit,
        )

    def search_fts(
        self,
        query: str,
        *,
        dimension: str | None = None,
        limit: int = 6,
    ) -> list[SearchResult]:
        _validate_query(query)
        _validate_limit(limit)

        tokens = tokenize(query)
        if not tokens:
            return []

        fts_query = " OR ".join(_quote_fts_token(token) for token in tokens)
        matches = self.store.find_fts_matches(
            fts_query,
            dimension=dimension,
            limit=limit,
        )

        return _fts_matches_to_results(matches)

    async def search_embedding(
        self,
        query: str,
        *,
        dimension: str | None = None,
        limit: int = 6,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> list[SearchResult]:
        _validate_query(query)
        _validate_limit(limit)
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        provider = self._get_embedding_provider()
        response = await with_retry(
            lambda: provider.embed(
                EmbeddingParams(
                    input=query,
                    model=self.model,
                    dimensions=self.dimensions,
                    instruction=self.query_instruction,
                )
            ),
            config=self.retry_config,
        )

        if len(response.embeddings) != 1:
            raise ValueError(
                "Query embedding response must contain exactly one vector, "
                f"got {len(response.embeddings)}"
            )

        query_embedding = response.embeddings[0]
        scored: list[SearchResult] = []

        for entry in self.store.get_embedded_entries(dimension=dimension):
            embedding = entry.embedding
            if embedding is None:
                continue
            if len(embedding) != len(query_embedding):
                logger.warning(
                    "Skipping knowledge entry %s with embedding dimension %d; "
                    "query dimension is %d",
                    entry.id,
                    len(embedding),
                    len(query_embedding),
                )
                continue

            similarity = cosine_similarity(query_embedding, embedding)
            if similarity < threshold:
                continue

            scored.append(
                _make_search_result(
                    entry,
                    similarity=similarity,
                    match_type="embedding",
                    embedding_score=similarity,
                )
            )

        scored.sort(key=lambda result: (-result.similarity, result.id))
        return scored[:limit]

    def merge_results(
        self,
        fts: Sequence[SearchResult],
        embedding: Sequence[SearchResult],
        *,
        query: str | None = None,
        limit: int,
    ) -> list[SearchResult]:
        _validate_limit(limit)
        fts_weight, embedding_weight, reason = self._select_channel_weights(
            query,
            fts,
            embedding,
        )
        logger.debug(
            "Hybrid fusion weights: fts=%.2f embedding=%.2f reason=%s",
            fts_weight,
            embedding_weight,
            reason,
        )
        merged: dict[str, SearchResult] = {}
        rrf_scores: dict[str, float] = {}
        fts_ids: set[str] = set()
        embedding_ids: set[str] = set()

        for rank, result in enumerate(fts, start=1):
            fts_ids.add(result.id)
            merged[result.id] = result.model_copy(
                update={"fts_score": result.fts_score or result.similarity}
            )
            rrf_scores[result.id] = rrf_scores.get(result.id, 0.0) + (
                fts_weight / (self.rrf_k + rank)
            )

        for rank, result in enumerate(embedding, start=1):
            embedding_ids.add(result.id)
            existing = merged.get(result.id)
            update: dict[str, object] = {
                "embedding_score": (
                    result.embedding_score
                    if result.embedding_score is not None
                    else result.similarity
                )
            }
            if existing is not None:
                update["fts_score"] = existing.fts_score

            merged[result.id] = result.model_copy(update=update)
            rrf_scores[result.id] = rrf_scores.get(result.id, 0.0) + (
                embedding_weight / (self.rrf_k + rank)
            )

        max_rrf_score = 1.0 / (self.rrf_k + 1)
        fused: list[SearchResult] = []

        for entry_id, result in merged.items():
            in_fts = entry_id in fts_ids
            in_embedding = entry_id in embedding_ids
            match_type = "both" if in_fts and in_embedding else result.match_type
            fused.append(
                result.model_copy(
                    update={
                        "similarity": min(
                            1.0,
                            rrf_scores[entry_id] / max_rrf_score,
                        ),
                        "match_type": match_type,
                    }
                )
            )

        return sorted(
            fused,
            key=lambda result: (
                -result.similarity,
                -(
                    result.embedding_score
                    if result.embedding_score is not None
                    else -1.0
                ),
                -(result.fts_score if result.fts_score is not None else -1.0),
                result.id,
            ),
        )[:limit]

    def _select_channel_weights(
        self,
        query: str | None,
        fts: Sequence[SearchResult],
        embedding: Sequence[SearchResult],
    ) -> tuple[float, float, str]:
        if not fts:
            return 0.0, 1.0, "no_fts_results"
        if not embedding:
            return 1.0, 0.0, "no_embedding_results"

        if fts[0].id == embedding[0].id:
            return 0.5, 0.5, "top1_consensus"

        fts_margin = _result_margin(fts, channel="fts")
        embedding_margin = _result_margin(embedding, channel="embedding")
        query_coverage = (
            _query_coverage(query, fts[0]) if query is not None else 0.0
        )

        if (
            fts_margin >= FTS_MARGIN_THRESHOLD
            and query_coverage >= QUERY_COVERAGE_THRESHOLD
        ):
            return (
                HIGH_CONFIDENCE_FTS_WEIGHT,
                1.0 - HIGH_CONFIDENCE_FTS_WEIGHT,
                "high_confidence_fts",
            )

        if embedding_margin >= EMBEDDING_MARGIN_THRESHOLD:
            return (
                1.0 - HIGH_CONFIDENCE_EMBEDDING_WEIGHT,
                HIGH_CONFIDENCE_EMBEDDING_WEIGHT,
                "high_confidence_embedding",
            )

        return self.fts_weight, self.embedding_weight, "baseline"

    async def aclose(self) -> None:
        if not self._owns_embedding_provider or self._embedding_provider is None:
            return

        client = getattr(self._embedding_provider, "client", None)
        close = getattr(client, "close", None) or getattr(client, "aclose", None)
        if close is None:
            return

        result = close()
        if inspect.isawaitable(result):
            await result

    async def __aenter__(self) -> KnowledgeSearch:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()

    def _get_embedding_provider(self) -> EmbeddingProvider:
        if self._embedding_provider is None:
            self._embedding_provider = GiteeEmbeddingProvider()

        return self._embedding_provider


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()

    def add_token(token: str) -> None:
        token = token.strip()
        if len(token) < 2:
            return

        key = token.casefold()
        if key in seen:
            return

        seen.add(key)
        tokens.append(token)

    for match in _TOKEN_RE.finditer(text):
        token = match.group(0).strip()
        add_token(token)

        if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", token):
            for part in _CHINESE_QUESTION_FILLERS_RE.split(token):
                if len(part) >= 3:
                    add_token(part)

    for phrase, expansions in _QUERY_EXPANSIONS.items():
        if phrase in text:
            for expansion in expansions:
                add_token(expansion)

    return tokens


def _result_margin(
    results: Sequence[SearchResult],
    *,
    channel: str,
) -> float:
    def score(result: SearchResult) -> float:
        if channel == "fts":
            return (
                result.fts_score
                if result.fts_score is not None
                else result.similarity
            )
        return (
            result.embedding_score
            if result.embedding_score is not None
            else result.similarity
        )

    top_score = score(results[0])
    second_score = score(results[1]) if len(results) > 1 else 0.0
    return max(0.0, top_score - second_score)


def _query_coverage(query: str, result: SearchResult) -> float:
    terms = _coverage_terms(query)
    if not terms:
        return 0.0

    searchable_text = " ".join(
        [
            result.question,
            *result.keywords,
        ]
    ).casefold()
    matched = sum(term.casefold() in searchable_text for term in terms)
    return matched / len(terms)


def _coverage_terms(query: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        term = term.strip()
        key = term.casefold()
        if len(term) < 2 or key in seen or key in _GENERIC_QUERY_TERMS:
            return
        seen.add(key)
        terms.append(term)

    for match in _TOKEN_RE.finditer(query):
        token = match.group(0).strip()
        if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", token):
            parts = [
                part
                for part in _CHINESE_QUESTION_FILLERS_RE.split(token)
                if len(part) >= 2
            ]
            if parts:
                for part in parts:
                    add(part)
            else:
                add(token)
        else:
            add(token)

    return terms


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(
            f"Embedding dimensions do not match: {len(a)} != {len(b)}"
        )
    if not a:
        return 0.0

    dot = math.fsum(left * right for left, right in zip(a, b, strict=True))
    norm_a = math.sqrt(math.fsum(value * value for value in a))
    norm_b = math.sqrt(math.fsum(value * value for value in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    similarity = dot / (norm_a * norm_b)
    if not math.isfinite(similarity):
        return 0.0

    return max(-1.0, min(1.0, similarity))


def _fts_matches_to_results(matches: Sequence[FTSMatch]) -> list[SearchResult]:
    if not matches:
        return []

    relevances = [max(0.0, -match.rank) for match in matches]
    max_relevance = max(relevances, default=0.0)
    results: list[SearchResult] = []

    for index, (match, relevance) in enumerate(
        zip(matches, relevances, strict=True)
    ):
        if max_relevance > 0:
            similarity = relevance / max_relevance
        else:
            similarity = 1.0 / (index + 1)

        results.append(
            _make_search_result(
                match.entry,
                similarity=max(0.0, min(1.0, similarity)),
                match_type="fts",
                fts_score=max(0.0, min(1.0, similarity)),
            )
        )

    return results


def _make_search_result(
    entry: KnowledgeEntry,
    *,
    similarity: float,
    match_type: str,
    fts_score: float | None = None,
    embedding_score: float | None = None,
) -> SearchResult:
    return SearchResult.model_validate(
        {
            **entry.model_dump(mode="python"),
            "similarity": similarity,
            "matchType": match_type,
            "ftsScore": fts_score,
            "embeddingScore": embedding_score,
        }
    )


def _quote_fts_token(token: str) -> str:
    return f'"{token.replace(chr(34), chr(34) * 2)}"'


def _validate_query(query: str) -> None:
    if not query.strip():
        raise ValueError("query cannot be empty")


def _validate_limit(limit: int) -> None:
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
