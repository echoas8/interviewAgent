from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator

import pytest

from core.messages import Message
from tools.types import ToolSchema
from query_engine.engine import QueryEngine, QueryEngineConfig, QueryParams
from query_engine.provider import (
    LLMProvider,
    MessageEndEvent,
    StreamEvent,
    StreamParams,
    TextDeltaEvent,
    TokenUsage,
)
from query_engine.providers.deepseek import DeepSeekProvider
from query_engine.router import RouteRule
from query_engine.stream import parse_stream


def _deepseek_api_key() -> str | None:
    return os.getenv("DEEPSEEK_API_KEY")


def _deepseek_model() -> str:
    return os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_deepseek_api_streams_complete_text_response() -> None:
    api_key = _deepseek_api_key()
    if not api_key:
        pytest.skip("DEEPSEEK_API_KEY is required for DeepSeek integration tests")

    provider = DeepSeekProvider(api_key, default_model=_deepseek_model())

    chunks: list[str] = []
    response = await parse_stream(
        provider.stream(
            StreamParams(
                model=_deepseek_model(),
                messages=[
                    Message(
                        role="user",
                        content="Reply with exactly this text: stream-ok",
                    )
                ],
                max_tokens=32,
                temperature=0,
            )
        ),
        on_text_delta=chunks.append,
    )

    assert response.type == "text"
    assert response.content is not None
    assert "stream-ok" in response.content.lower()
    assert "".join(chunks) == response.content
    assert response.usage.input_tokens >= 0
    assert response.usage.output_tokens >= 0

    await provider.client.close()


@pytest.mark.asyncio
async def test_deepseek_api_parses_tool_use() -> None:
    api_key = _deepseek_api_key()
    if not api_key:
        pytest.skip("DEEPSEEK_API_KEY is required for DeepSeek integration tests")

    provider = DeepSeekProvider(api_key, default_model=_deepseek_model())

    response = await parse_stream(
        provider.stream(
            StreamParams(
                model=_deepseek_model(),
                messages=[
                    Message(
                        role="user",
                        content=(
                            "Call the lookup_candidate tool exactly once with "
                            'candidate set to "Ada". Do not answer directly.'
                        ),
                    )
                ],
                tools=[
                    ToolSchema(
                        name="lookup_candidate",
                        description="Look up a candidate by name.",
                        parameters={
                            "type": "object",
                            "properties": {
                                "candidate": {
                                    "type": "string",
                                    "description": "Candidate name.",
                                }
                            },
                            "required": ["candidate"],
                            "additionalProperties": False,
                        },
                    )
                ],
                max_tokens=128,
                temperature=0,
            )
        )
    )

    assert response.type == "tool_use"
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "lookup_candidate"
    assert response.tool_calls[0].arguments["candidate"].lower() == "ada"
    assert response.stop_reason == "tool_use"

    await provider.client.close()


class _SlowFakeProvider(LLMProvider):
    name = "fake"

    def __init__(self) -> None:
        self.started_at: list[float] = []

    async def stream(self, params: StreamParams) -> AsyncIterator[StreamEvent]:
        self.started_at.append(time.monotonic())
        await asyncio.sleep(0.01)
        yield TextDeltaEvent(content=params.messages[0].content or "ok")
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
async def test_query_engine_concurrent_requests_respect_rate_limit(tmp_path) -> None:
    provider = _SlowFakeProvider()
    engine = QueryEngine(
        QueryEngineConfig(
            cache_path=tmp_path / "cache.sqlite3",
            providers={provider.name: provider},
            routes=[
                RouteRule(
                    task="limited",
                    provider=provider.name,
                    model="fake-model",
                    reason="test route",
                )
            ],
            rate_limit=2,
            refill_rate=20,
            default_provider=provider.name,
            default_model="fake-model",
        )
    )

    start = time.monotonic()

    responses = await asyncio.gather(
        *(
            engine.query(
                QueryParams(
                    messages=[Message(role="user", content=f"request-{index}")],
                    task="limited",
                    use_cache=False,
                )
            )
            for index in range(10)
        )
    )

    elapsed = time.monotonic() - start
    relative_starts = sorted(started - start for started in provider.started_at)

    assert len(responses) == 10
    assert all(response.type == "text" for response in responses)
    assert len(provider.started_at) == 10
    assert relative_starts[0] < 0.04
    assert relative_starts[1] < 0.04
    assert relative_starts[2] >= 0.035
    assert relative_starts[-1] >= 0.35
    assert elapsed >= 0.35

    await engine.aclose()
