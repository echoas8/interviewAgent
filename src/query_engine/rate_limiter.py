# src/interview_diagnosis_agent/query_engine/rate_limiter.py

from __future__ import annotations

import asyncio
import time


class TokenBucketLimiter:
    def __init__(
        self,
        max_tokens: int,
        refill_rate: float,
    ) -> None:
        """
        Token bucket rate limiter.

        Args:
            max_tokens: 桶容量，也就是允许的最大突发请求数。
            refill_rate: 每秒补充多少 token。
        """
        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than 0")

        if refill_rate <= 0:
            raise ValueError("refill_rate must be greater than 0")

        self.max_tokens = float(max_tokens)
        self.refill_rate = float(refill_rate)

        self._tokens = float(max_tokens)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int = 1) -> None:
        if tokens <= 0:
            raise ValueError("tokens must be greater than 0")

        if tokens > self.max_tokens:
            raise ValueError(
                f"Cannot acquire {tokens} tokens from bucket with capacity {self.max_tokens:g}"
            )

        requested = float(tokens)

        while True:
            async with self._lock:
                self._refill()

                if self._tokens >= requested:
                    self._tokens -= requested
                    return

                missing = requested - self._tokens
                wait_seconds = missing / self.refill_rate

            await asyncio.sleep(wait_seconds)

    def available_tokens(self) -> float:
        self._refill()
        return self._tokens

    async def __aenter__(self) -> TokenBucketLimiter:
        await self.acquire()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill

        if elapsed <= 0:
            return

        self._tokens = min(
            self.max_tokens,
            self._tokens + elapsed * self.refill_rate,
        )
        self._last_refill = now