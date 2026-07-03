from __future__ import annotations

from typing import Protocol, TypeAlias

from pydantic import BaseModel, Field

from query_engine.provider import TokenUsage


EmbeddingInput: TypeAlias = str | list[str]


class EmbeddingParams(BaseModel):
    input: EmbeddingInput
    model: str | None = None
    dimensions: int | None = Field(default=None, ge=1)
    instruction: str | None = None


class EmbeddingResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    usage: TokenUsage


class EmbeddingProvider(Protocol):
    name: str

    async def embed(self, params: EmbeddingParams) -> EmbeddingResponse:
        ...
