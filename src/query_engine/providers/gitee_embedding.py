from __future__ import annotations

import asyncio
import os
from typing import Any

from openai import AsyncOpenAI

from query_engine.embedding import (
    EmbeddingParams,
    EmbeddingProvider,
    EmbeddingResponse,
)
from query_engine.provider import TokenUsage


GITEE_EMBEDDING_BASE_URL = "https://ai.gitee.com/v1"
DEFAULT_GITEE_EMBEDDING_MODEL = "Qwen3-Embedding-0.6B"
DEFAULT_GITEE_EMBEDDING_DIMENSIONS = 1024
DEFAULT_GITEE_EMBEDDING_CONCURRENCY = 5


class GiteeEmbeddingProvider(EmbeddingProvider):
    name = "gitee_embedding"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = GITEE_EMBEDDING_BASE_URL,
        default_model: str = DEFAULT_GITEE_EMBEDDING_MODEL,
        default_dimensions: int = DEFAULT_GITEE_EMBEDDING_DIMENSIONS,
        default_instruction: str | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        resolved_api_key = api_key or os.getenv("GITEE_AI_API_KEY")
        if not resolved_api_key:
            raise ValueError("GITEE_AI_API_KEY is required for Gitee embeddings")

        self.client = AsyncOpenAI(
            api_key=resolved_api_key,
            base_url=base_url,
            default_headers={"X-Failover-Enabled": "true"},
        )
        self.default_model = default_model
        self.default_dimensions = default_dimensions
        self.default_instruction = default_instruction
        self.max_concurrency = _resolve_max_concurrency(max_concurrency)
        self._semaphore = asyncio.Semaphore(self.max_concurrency)

    async def embed(self, params: EmbeddingParams) -> EmbeddingResponse:
        model = params.model or self.default_model
        dimensions = (
            params.dimensions
            if params.dimensions is not None
            else self.default_dimensions
        )
        instruction = params.instruction or self.default_instruction
        extra_body: dict[str, Any] | None = None

        if instruction:
            extra_body = {"instruction": instruction}

        inputs = [params.input] if isinstance(params.input, str) else params.input
        if not inputs:
            return EmbeddingResponse(
                embeddings=[],
                model=model,
                usage=TokenUsage(),
            )

        # Gitee's endpoint currently validates `input` as a single string even
        # though the OpenAI SDK also permits a string array.  Preserve the
        # provider-level batch contract by issuing bounded concurrent requests
        # and aggregating the responses in input order.
        responses = await asyncio.gather(
            *(
                self._create_single_embedding(
                    text,
                    model=model,
                    dimensions=dimensions,
                    extra_body=extra_body,
                )
                for text in inputs
            )
        )

        embeddings: list[list[float]] = []
        input_tokens = 0
        response_model = model

        for response in responses:
            data = list(response.data)
            if len(data) != 1:
                raise ValueError(
                    "Single-input embedding response must contain one vector, "
                    f"got {len(data)}"
                )

            item = data[0]
            index = getattr(item, "index", 0)
            if index != 0:
                raise ValueError(
                    f"Invalid single-input embedding response index: {index}"
                )

            embeddings.append(list(item.embedding))
            usage = getattr(response, "usage", None)
            input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            response_model = getattr(response, "model", None) or response_model

        invalid_dimensions = [
            len(embedding)
            for embedding in embeddings
            if len(embedding) != dimensions
        ]
        if invalid_dimensions:
            raise ValueError(
                "Embedding response dimensions do not match request: "
                f"expected {dimensions}, got {invalid_dimensions}"
            )

        return EmbeddingResponse(
            embeddings=embeddings,
            model=response_model,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=0,
            ),
        )

    async def _create_single_embedding(
        self,
        text: str,
        *,
        model: str,
        dimensions: int,
        extra_body: dict[str, Any] | None,
    ) -> Any:
        async with self._semaphore:
            return await self.client.embeddings.create(
                input=text,
                model=model,
                dimensions=dimensions,
                extra_body=extra_body,
            )


def _resolve_max_concurrency(value: int | None) -> int:
    if value is None:
        raw_value = os.getenv(
            "GITEE_EMBEDDING_CONCURRENCY",
            str(DEFAULT_GITEE_EMBEDDING_CONCURRENCY),
        )
        try:
            value = int(raw_value)
        except ValueError as exc:
            raise ValueError(
                "GITEE_EMBEDDING_CONCURRENCY must be an integer"
            ) from exc

    if value <= 0:
        raise ValueError("max_concurrency must be greater than zero")

    return value
