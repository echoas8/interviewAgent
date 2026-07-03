from __future__ import annotations

import asyncio
import math
import os

import pytest

from query_engine.embedding import EmbeddingParams
from query_engine.providers.gitee_embedding import (
    DEFAULT_GITEE_EMBEDDING_DIMENSIONS,
    DEFAULT_GITEE_EMBEDDING_MODEL,
    GiteeEmbeddingProvider,
)


pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_gitee_embedding_api_returns_real_embedding() -> None:
    """Send one real request; this test may consume Gitee API quota."""
    if not os.getenv("GITEE_AI_API_KEY"):
        pytest.skip(
            "GITEE_AI_API_KEY is required for Gitee embedding integration tests"
        )

    provider = GiteeEmbeddingProvider()

    try:
        response = await asyncio.wait_for(
            provider.embed(
                EmbeddingParams(
                    input=[
                        "面试知识库向量化集成测试一",
                        "面试知识库向量化集成测试二",
                    ],
                    instruction=(
                        "Represent interview knowledge for semantic retrieval"
                    ),
                )
            ),
            timeout=60,
        )
    finally:
        await provider.client.close()

    print(response)

    assert response.model == DEFAULT_GITEE_EMBEDDING_MODEL
    assert len(response.embeddings) == 2

    for embedding in response.embeddings:
        assert len(embedding) == DEFAULT_GITEE_EMBEDDING_DIMENSIONS
        assert all(math.isfinite(value) for value in embedding)
        assert any(value != 0 for value in embedding)

    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens == 0
