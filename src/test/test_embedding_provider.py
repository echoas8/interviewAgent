from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

from core.messages import Message
from tools.types import ToolSchema
from query_engine.embedding import (
    EmbeddingParams,
    EmbeddingResponse,
)
from query_engine.engine import (
    EmbeddingQueryParams,
    QueryParams,
    QueryEngine,
    QueryEngineConfig,
)
from query_engine.errors import QueryEngineError
from query_engine.provider import TokenUsage
from query_engine.provider import (
    MessageEndEvent,
    StreamEvent,
    StreamParams,
    TextDeltaEvent,
)
from query_engine.providers.gitee_embedding import GiteeEmbeddingProvider
from query_engine.router import RouteRule


class _FakeEmbeddingsClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=0, embedding=[0.1] * 1024),
            ],
            model="Qwen3-Embedding-0.6B",
            usage=SimpleNamespace(prompt_tokens=9),
        )


@pytest.mark.asyncio
async def test_gitee_embedding_provider_calls_embeddings_endpoint() -> None:
    embeddings_client = _FakeEmbeddingsClient()
    provider = GiteeEmbeddingProvider(api_key="test-key")
    provider.client = SimpleNamespace(embeddings=embeddings_client)  # type: ignore[assignment]

    response = await provider.embed(
        EmbeddingParams(
            input="hello",
            instruction="向量化面试回答",
        )
    )

    assert embeddings_client.calls == [
        {
            "input": "hello",
            "model": "Qwen3-Embedding-0.6B",
            "dimensions": 1024,
            "extra_body": {"instruction": "向量化面试回答"},
        }
    ]
    assert len(response.embeddings) == 1
    assert len(response.embeddings[0]) == 1024
    assert response.embeddings[0][:3] == [0.1, 0.1, 0.1]
    assert response.model == "Qwen3-Embedding-0.6B"
    assert response.usage.input_tokens == 9
    assert response.usage.output_tokens == 0


@pytest.mark.asyncio
async def test_gitee_embedding_provider_splits_array_input_into_single_requests() -> None:
    class _SingleInputEmbeddingsClient:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def create(self, **kwargs: object) -> object:
            self.calls.append(kwargs)
            input_text = kwargs["input"]
            await asyncio.sleep(0.01 if input_text == "first" else 0)
            value = 1.0 if input_text == "first" else 2.0
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=0, embedding=[value]),
                ],
                model="served-embedding-model",
                usage=SimpleNamespace(prompt_tokens=2, total_tokens=2),
            )

    embeddings_client = _SingleInputEmbeddingsClient()
    provider = GiteeEmbeddingProvider(api_key="test-key", max_concurrency=2)
    provider.client = SimpleNamespace(  # type: ignore[assignment]
        embeddings=embeddings_client
    )

    response = await provider.embed(
        EmbeddingParams(input=["first", "second"], dimensions=1)
    )

    assert response.embeddings == [[1.0], [2.0]]
    assert response.model == "served-embedding-model"
    assert response.usage.input_tokens == 4
    assert [call["input"] for call in embeddings_client.calls] == [
        "first",
        "second",
    ]
    assert all(isinstance(call["input"], str) for call in embeddings_client.calls)


class _FakeEmbeddingProvider:
    name = "gitee_embedding"

    def __init__(self) -> None:
        self.params: EmbeddingParams | None = None

    async def embed(self, params: EmbeddingParams) -> EmbeddingResponse:
        self.params = params
        return EmbeddingResponse(
            embeddings=[[1.0, 2.0]],
            model=params.model,
            usage=TokenUsage(input_tokens=3, output_tokens=0),
        )

    async def count_tokens(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> int:
        return 1


class _FakeChatProvider:
    name = "deepseek"

    async def stream(self, params: StreamParams) -> AsyncIterator[StreamEvent]:
        yield TextDeltaEvent(content="chat-ok")
        yield MessageEndEvent(
            usage=TokenUsage(input_tokens=1, output_tokens=1),
            stop_reason="end_turn",
        )

    async def count_tokens(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> int:
        return 1


@pytest.mark.asyncio
async def test_query_engine_embed_uses_embedding_route(tmp_path) -> None:
    provider = _FakeEmbeddingProvider()
    engine = QueryEngine(
        QueryEngineConfig(
            cache_path=tmp_path / "cache.sqlite3",
            embedding_providers={provider.name: provider},
            routes=[
                RouteRule(
                    task="embedding",
                    provider=provider.name,
                    model="Qwen3-Embedding-0.6B",
                    reason="向量化",
                )
            ],
        )
    )

    response = await engine.embed(
        EmbeddingQueryParams(
            input="hello",
            instruction="面试语义检索",
        )
    )

    assert response.embeddings == [[1.0, 2.0]]
    assert provider.params is not None
    assert provider.params.input == "hello"
    assert provider.params.model == "Qwen3-Embedding-0.6B"
    assert provider.params.dimensions == 1024
    assert provider.params.instruction == "面试语义检索"

    await engine.aclose()


@pytest.mark.asyncio
async def test_embedding_route_does_not_affect_chat_routes(tmp_path) -> None:
    chat_provider = _FakeChatProvider()
    embedding_provider = _FakeEmbeddingProvider()
    engine = QueryEngine(
        QueryEngineConfig(
            cache_path=tmp_path / "cache.sqlite3",
            providers={chat_provider.name: chat_provider},
            embedding_providers={embedding_provider.name: embedding_provider},
            routes=[
                RouteRule(
                    task="diagnose_content",
                    provider=chat_provider.name,
                    model="deepseek-v4-flash",
                    reason="chat route",
                ),
                RouteRule(
                    task="embedding",
                    provider=embedding_provider.name,
                    model="Qwen3-Embedding-0.6B",
                    reason="向量化",
                ),
            ],
        )
    )

    response = await engine.query(
        QueryParams(
            messages=[Message(role="user", content="hello")],
            task="diagnose_content",
            use_cache=False,
        )
    )

    assert response.type == "text"
    assert response.content == "chat-ok"
    assert embedding_provider.params is None

    await engine.aclose()


@pytest.mark.asyncio
async def test_query_rejects_embedding_route_with_clear_error(tmp_path) -> None:
    embedding_provider = _FakeEmbeddingProvider()
    engine = QueryEngine(
        QueryEngineConfig(
            cache_path=tmp_path / "cache.sqlite3",
            embedding_providers={embedding_provider.name: embedding_provider},
            routes=[
                RouteRule(
                    task="embedding",
                    provider=embedding_provider.name,
                    model="Qwen3-Embedding-0.6B",
                    reason="向量化",
                )
            ],
        )
    )

    with pytest.raises(QueryEngineError) as exc_info:
        await engine.query(
            QueryParams(
                messages=[Message(role="user", content="hello")],
                task="embedding",
                use_cache=False,
            )
        )

    assert exc_info.value.category == "invalid_request"
    assert "Use QueryEngine.embed()" in str(exc_info.value)
    assert embedding_provider.params is None

    await engine.aclose()
