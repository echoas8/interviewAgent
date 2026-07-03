from __future__ import annotations

import asyncio

import pytest

from query_engine.errors import QueryEngineError
from query_engine.retry import RetryConfig, with_retry


@pytest.mark.asyncio
async def test_with_retry_retries_retryable_error() -> None:
    calls = 0

    async def fn() -> str:
        nonlocal calls
        calls += 1

        if calls < 2:
            raise QueryEngineError(
                "temporary",
                category="overloaded",
                retryable=True,
                retry_after_ms=1,
            )

        return "ok"

    result = await with_retry(
        fn,
        RetryConfig(
            max_retries=2,
            base_delay_ms=1,
            max_delay_ms=1,
            jitter_ratio=0,
        ),
    )

    assert result == "ok"
    assert calls == 2


@pytest.mark.asyncio
async def test_with_retry_does_not_retry_non_retryable_error() -> None:
    calls = 0

    async def fn() -> str:
        nonlocal calls
        calls += 1

        raise QueryEngineError(
            "bad request",
            category="invalid_request",
            retryable=False,
        )

    with pytest.raises(QueryEngineError) as exc_info:
        await with_retry(fn)

    assert exc_info.value.category == "invalid_request"
    assert calls == 1


@pytest.mark.asyncio
async def test_with_retry_stops_after_max_retries(monkeypatch) -> None:
    calls = 0
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr("query_engine.retry.asyncio.sleep", fake_sleep)

    async def fn() -> str:
        nonlocal calls
        calls += 1
        raise QueryEngineError(
            "still overloaded",
            category="overloaded",
            retryable=True,
        )

    with pytest.raises(QueryEngineError) as exc_info:
        await with_retry(
            fn,
            RetryConfig(
                max_retries=2,
                base_delay_ms=10,
                max_delay_ms=100,
                backoff_multiplier=2,
                jitter_ratio=0,
            ),
        )

    assert exc_info.value.category == "overloaded"
    assert calls == 3
    assert delays == [0.01, 0.02]


@pytest.mark.asyncio
async def test_with_retry_uses_retry_after_delay(monkeypatch) -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr("query_engine.retry.asyncio.sleep", fake_sleep)

    calls = 0

    async def fn() -> str:
        nonlocal calls
        calls += 1

        if calls == 1:
            raise QueryEngineError(
                "rate limited",
                category="rate_limit",
                retryable=True,
                retry_after_ms=250,
            )

        return "ok"

    result = await with_retry(
        fn,
        RetryConfig(max_retries=1, jitter_ratio=0),
    )

    assert result == "ok"
    assert delays == [0.25]


@pytest.mark.asyncio
async def test_with_retry_classifies_timeout_as_retryable(monkeypatch) -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr("query_engine.retry.asyncio.sleep", fake_sleep)

    calls = 0

    async def fn() -> str:
        nonlocal calls
        calls += 1

        if calls == 1:
            raise asyncio.TimeoutError

        return "ok"

    result = await with_retry(fn, RetryConfig(max_retries=1, jitter_ratio=0))

    assert result == "ok"
    assert delays == [3.0]


@pytest.mark.asyncio
async def test_with_retry_does_not_swallow_cancelled_error() -> None:
    calls = 0

    async def fn() -> str:
        nonlocal calls
        calls += 1
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await with_retry(fn)

    assert calls == 1
