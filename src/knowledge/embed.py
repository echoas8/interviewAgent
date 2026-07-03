from __future__ import annotations

import asyncio
import inspect
import logging
from array import array
from collections.abc import Sequence

from knowledge.types import KnowledgeEntry
from query_engine.embedding import EmbeddingParams, EmbeddingProvider
from query_engine.providers.gitee_embedding import (
    DEFAULT_GITEE_EMBEDDING_DIMENSIONS,
    DEFAULT_GITEE_EMBEDDING_MODEL,
    GiteeEmbeddingProvider,
)
from query_engine.retry import DEFAULT_RETRY_CONFIG, RetryConfig, with_retry


DEFAULT_BATCH_SIZE = 100
DEFAULT_BATCH_DELAY_SECONDS = 0.2
DEFAULT_EXPERT_ANSWER_CHARS = 500

logger = logging.getLogger(__name__)


async def generate_embeddings(
    entries: Sequence[KnowledgeEntry],
    *,
    provider: EmbeddingProvider | None = None,
    model: str = DEFAULT_GITEE_EMBEDDING_MODEL,
    dimensions: int = DEFAULT_GITEE_EMBEDDING_DIMENSIONS,
    instruction: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    batch_delay_seconds: float = DEFAULT_BATCH_DELAY_SECONDS,
    expert_answer_chars: int = DEFAULT_EXPERT_ANSWER_CHARS,
    retry_config: RetryConfig = DEFAULT_RETRY_CONFIG,
) -> list[KnowledgeEntry]:
    """Generate embeddings for knowledge entries in stable, rate-limited batches.

    When ``provider`` is omitted, the Gitee provider reads its API key from
    ``GITEE_AI_API_KEY``.  Injecting a provider is useful for tests or for a
    caller that already owns a configured provider instance.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if batch_delay_seconds < 0:
        raise ValueError("batch_delay_seconds cannot be negative")
    if expert_answer_chars < 0:
        raise ValueError("expert_answer_chars cannot be negative")
    if not entries:
        return []

    owns_provider = provider is None
    resolved_provider = provider or GiteeEmbeddingProvider()
    results: list[KnowledgeEntry] = []

    try:
        for start in range(0, len(entries), batch_size):
            batch = entries[start : start + batch_size]
            texts = [
                build_embedding_text(
                    entry,
                    expert_answer_chars=expert_answer_chars,
                )
                for entry in batch
            ]

            response = await with_retry(
                lambda: resolved_provider.embed(
                    EmbeddingParams(
                        input=texts,
                        model=model,
                        dimensions=dimensions,
                        instruction=instruction,
                    )
                ),
                config=retry_config,
            )

            if len(response.embeddings) != len(batch):
                raise ValueError(
                    "Embedding response count does not match request count: "
                    f"expected {len(batch)}, got {len(response.embeddings)}"
                )

            results.extend(
                entry.model_copy(
                    update={"embedding": array("f", embedding).tolist()}
                )
                for entry, embedding in zip(
                    batch,
                    response.embeddings,
                    strict=True,
                )
            )

            completed = min(start + batch_size, len(entries))
            logger.info("Embedded %d/%d knowledge entries", completed, len(entries))

            if completed < len(entries) and batch_delay_seconds:
                await asyncio.sleep(batch_delay_seconds)
    finally:
        if owns_provider:
            await _close_provider(resolved_provider)

    return results


def build_embedding_text(
    entry: KnowledgeEntry,
    *,
    expert_answer_chars: int = DEFAULT_EXPERT_ANSWER_CHARS,
) -> str:
    """Build the same question-plus-truncated-answer text used by the TS version."""
    if expert_answer_chars < 0:
        raise ValueError("expert_answer_chars cannot be negative")

    expert_answer = entry.expert_answer[:expert_answer_chars]
    return f"问题：{entry.question}\n答案：{expert_answer}"


async def _close_provider(provider: EmbeddingProvider) -> None:
    client = getattr(provider, "client", None)
    close = getattr(client, "close", None) or getattr(client, "aclose", None)

    if close is None:
        return

    result = close()
    if inspect.isawaitable(result):
        await result
