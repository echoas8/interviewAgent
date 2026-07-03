from __future__ import annotations

import asyncio
import time

import pytest

from query_engine.rate_limiter import TokenBucketLimiter


@pytest.mark.asyncio
async def test_token_bucket_allows_initial_burst() -> None:
    limiter = TokenBucketLimiter(
        max_tokens=2,
        refill_rate=1,
    )

    start = time.monotonic()

    await limiter.acquire()
    await limiter.acquire()

    elapsed = time.monotonic() - start

    assert elapsed < 0.1


@pytest.mark.asyncio
async def test_token_bucket_waits_when_empty() -> None:
    limiter = TokenBucketLimiter(
        max_tokens=1,
        refill_rate=10,
    )

    await limiter.acquire()

    start = time.monotonic()
    await limiter.acquire()
    elapsed = time.monotonic() - start

    assert elapsed >= 0.09


@pytest.mark.asyncio
async def test_token_bucket_queues_concurrent_acquires() -> None:
    limiter = TokenBucketLimiter(
        max_tokens=2,
        refill_rate=20,
    )

    start = time.monotonic()
    acquired_at: list[float] = []

    async def worker() -> None:
        await limiter.acquire()
        acquired_at.append(time.monotonic() - start)

    await asyncio.gather(*(worker() for _ in range(5)))

    acquired_at.sort()

    assert acquired_at[0] < 0.03
    assert acquired_at[1] < 0.03
    assert acquired_at[2] >= 0.04
    assert acquired_at[-1] >= 0.13


@pytest.mark.asyncio
async def test_token_bucket_rejects_invalid_token_requests() -> None:
    limiter = TokenBucketLimiter(
        max_tokens=2,
        refill_rate=1,
    )

    with pytest.raises(ValueError, match="tokens"):
        await limiter.acquire(0)

    with pytest.raises(ValueError, match="capacity"):
        await limiter.acquire(3)
