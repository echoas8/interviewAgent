# src/interview_diagnosis_agent/query_engine/engine.py

from __future__ import annotations

import inspect
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.messages import Message
from tools.types import ToolSchema
from query_engine.cache import QueryCache
from query_engine.embedding import (
    EmbeddingInput,
    EmbeddingParams,
    EmbeddingProvider,
    EmbeddingResponse,
)
from query_engine.errors import QueryEngineError
from query_engine.provider import (
    LLMProvider,
    StreamParams,
)
from query_engine.providers.claude import ClaudeProvider
from query_engine.providers.deepseek import DeepSeekProvider
from query_engine.providers.gitee_embedding import (
    DEFAULT_GITEE_EMBEDDING_MODEL,
    GiteeEmbeddingProvider,
)
from query_engine.providers.openai_provider import OpenAIProvider
from query_engine.rate_limiter import TokenBucketLimiter
from query_engine.retry import (
    DEFAULT_RETRY_CONFIG,
    RetryConfig,
    with_retry,
)
from query_engine.router import (
    ModelRouter,
    RouteDecision,
    RouteRule,
    load_default_fallback_rule,
)
from query_engine.stream import (
    OnTextDelta,
    ParsedResponse,
    parse_stream,
)
from query_engine.token_counter import (
    TokenBudget,
    TokenCounter,
)


@dataclass
class QueryEngineConfig:
    cache_path: str | Path

    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    deepseek_api_key: str | None = None
    gitee_ai_api_key: str | None = None

    rate_limit: int = 10
    refill_rate: float = 2.0

    config_dir: str | Path | None = None
    routes: list[RouteRule] | None = None
    budget: TokenBudget | None = None
    retry_config: RetryConfig = DEFAULT_RETRY_CONFIG

    default_provider: str | None = None
    default_model: str | None = None

    # 用于测试或外部注入自定义 Provider。
    providers: dict[str, LLMProvider] = field(default_factory=dict)
    embedding_providers: dict[str, EmbeddingProvider] = field(default_factory=dict)

    def __post_init__(self) -> None:
        fallback_rule = load_default_fallback_rule(self.config_dir)

        if self.default_provider is None:
            self.default_provider = fallback_rule.provider

        if self.default_model is None:
            self.default_model = fallback_rule.model


@dataclass
class QueryParams:
    messages: list[Message]
    task: str | None = None

    # 手动覆盖路由。
    provider: str | None = None
    model: str | None = None

    tools: list[ToolSchema] = field(default_factory=list)
    max_tokens: int | None = None
    temperature: float | None = None
    system_prompt: str | None = None

    use_cache: bool = True
    cache_ttl: int = 3600

    on_text_delta: OnTextDelta | None = None


@dataclass
class EmbeddingQueryParams:
    input: EmbeddingInput
    task: str = "embedding"

    # 手动覆盖路由。
    provider: str | None = None
    model: str | None = None

    dimensions: int | None = 1024
    instruction: str | None = None


class QueryEngine:
    def __init__(self, config: QueryEngineConfig) -> None:
        self.config = config

        self.providers: dict[str, LLMProvider] = {}
        self.embedding_providers: dict[str, EmbeddingProvider] = {}
        self._register_configured_providers(config)

        self.cache = QueryCache(config.cache_path)
        self.rate_limiter = TokenBucketLimiter(
            max_tokens=config.rate_limit,
            refill_rate=config.refill_rate,
        )
        self.router = ModelRouter(config.routes, config_dir=config.config_dir)
        self.token_counter = TokenCounter(config.budget, config_dir=config.config_dir)
        self.retry_config = config.retry_config

    async def query(self, params: QueryParams) -> ParsedResponse:
        self._assert_budget()

        route = self._resolve_route(params)
        self._assert_chat_route(route)

        stream_params = StreamParams(
            model=route.model,
            messages=params.messages,
            tools=params.tools,
            max_tokens=params.max_tokens,
            temperature=params.temperature,
            system_prompt=params.system_prompt,
        )

        cache_key: str | None = None

        if params.use_cache:
            cache_key = self.cache.generate_key(stream_params)
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        provider = self._get_provider(route.provider)

        async with self.rate_limiter:
            response = await with_retry(
                lambda: parse_stream(
                    provider.stream(stream_params),
                    on_text_delta=params.on_text_delta,
                ),
                config=self.retry_config,
            )

        self.token_counter.record(
            response.usage,
            provider=route.provider,
            model=route.model,
        )

        self._assert_budget()

        if params.use_cache and cache_key is not None and response.type == "text":
            self.cache.set(
                key=cache_key,
                response=response,
                ttl_seconds=params.cache_ttl,
            )

        return response

    async def embed(self, params: EmbeddingQueryParams) -> EmbeddingResponse:
        self._assert_budget()

        route = self._resolve_route_for_embedding(params)
        provider = self._get_embedding_provider(route.provider)

        response = await with_retry(
            lambda: provider.embed(
                EmbeddingParams(
                    input=params.input,
                    model=route.model,
                    dimensions=params.dimensions,
                    instruction=params.instruction,
                )
            ),
            config=self.retry_config,
        )

        self.token_counter.record(
            response.usage,
            provider=route.provider,
            model=route.model,
        )

        self._assert_budget()

        return response

    def get_usage_summary(self) -> str:
        return self.token_counter.get_summary()

    def evict_expired_cache(self) -> int:
        return self.cache.evict_expired()

    def close(self) -> None:
        self.cache.close()

    async def aclose(self) -> None:
        self.cache.close()

        for provider in self.providers.values():
            client = getattr(provider, "client", None)
            close = getattr(client, "close", None) or getattr(client, "aclose", None)

            if close is None:
                continue

            result = close()
            if inspect.isawaitable(result):
                await result

        for provider in self.embedding_providers.values():
            client = getattr(provider, "client", None)
            close = getattr(client, "close", None) or getattr(client, "aclose", None)

            if close is None:
                continue

            result = close()
            if inspect.isawaitable(result):
                await result

    async def __aenter__(self) -> QueryEngine:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()

    def _register_configured_providers(self, config: QueryEngineConfig) -> None:
        for provider in config.providers.values():
            self.providers[provider.name] = provider

        for provider in config.embedding_providers.values():
            self.embedding_providers[provider.name] = provider

        if config.anthropic_api_key:
            self.providers["claude"] = ClaudeProvider(config.anthropic_api_key)

        if config.openai_api_key:
            self.providers["openai"] = OpenAIProvider(config.openai_api_key)

        if config.deepseek_api_key:
            self.providers["deepseek"] = DeepSeekProvider(config.deepseek_api_key)

        if config.gitee_ai_api_key or os.getenv("GITEE_AI_API_KEY"):
            self.embedding_providers["gitee_embedding"] = GiteeEmbeddingProvider(
                config.gitee_ai_api_key
            )

    def _resolve_route(self, params: QueryParams) -> RouteDecision:
        if params.provider or params.model:
            return RouteDecision(
                task=params.task or "__manual__",
                provider=params.provider or self.config.default_provider,
                model=params.model or self.config.default_model,
                reason="手动指定 provider/model",
                is_default=False,
            )

        if params.task:
            return self.router.resolve(params.task)

        return RouteDecision(
            task="__default__",
            provider=self.config.default_provider,
            model=self.config.default_model,
            reason="未指定 task，使用默认模型",
            is_default=True,
        )

    def _assert_chat_route(self, route: RouteDecision) -> None:
        if route.provider in self.embedding_providers and route.provider not in self.providers:
            raise QueryEngineError(
                (
                    f"Task '{route.task}' is routed to embedding provider "
                    f"'{route.provider}'. Use QueryEngine.embed() instead."
                ),
                category="invalid_request",
                retryable=False,
            )

    def _resolve_route_for_embedding(
        self,
        params: EmbeddingQueryParams,
    ) -> RouteDecision:
        if params.provider or params.model:
            return RouteDecision(
                task=params.task,
                provider=params.provider or "gitee_embedding",
                model=params.model or DEFAULT_GITEE_EMBEDDING_MODEL,
                reason="手动指定 embedding provider/model",
                is_default=False,
            )

        return self.router.resolve(params.task)

    def _get_provider(self, provider_name: str) -> LLMProvider:
        provider = self.providers.get(provider_name)

        if provider is None:
            raise QueryEngineError(
                f"Provider not configured: {provider_name}",
                category="provider_not_configured",
                retryable=False,
            )

        return provider

    def _get_embedding_provider(self, provider_name: str) -> EmbeddingProvider:
        provider = self.embedding_providers.get(provider_name)

        if provider is None:
            raise QueryEngineError(
                f"Embedding provider not configured: {provider_name}",
                category="provider_not_configured",
                retryable=False,
            )

        return provider

    def _assert_budget(self) -> None:
        check = self.token_counter.check_budget()

        if not check.ok:
            raise QueryEngineError(
                check.reason or "Token budget exceeded",
                category="budget_exceeded",
                retryable=False,
            )
