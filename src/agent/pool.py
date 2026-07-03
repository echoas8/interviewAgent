from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class PoolStats:
    running: int
    queued: int
    max: int


class ConcurrencyPool:
    """A cancellation-safe concurrency limiter for async work."""

    def __init__(self, max_concurrency: int) -> None:
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be greater than zero")
        self._max_concurrency = max_concurrency
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._running = 0
        self._queued = 0

    async def acquire(self) -> None:
        self._queued += 1
        try:
            await self._semaphore.acquire()
        finally:
            self._queued -= 1
        self._running += 1

    def release(self) -> None:
        if self._running <= 0:
            raise RuntimeError("release called without a matching acquire")
        self._running -= 1
        self._semaphore.release()

    async def run(self, fn: Callable[[], Awaitable[T]]) -> T:
        await self.acquire()
        try:
            return await fn()
        finally:
            self.release()

    async def run_all(
        self,
        tasks: Iterable[Callable[[], Awaitable[T]]],
    ) -> list[T]:
        return list(await asyncio.gather(*(self.run(task) for task in tasks)))

    def get_stats(self) -> PoolStats:
        return PoolStats(
            running=self._running,
            queued=self._queued,
            max=self._max_concurrency,
        )

