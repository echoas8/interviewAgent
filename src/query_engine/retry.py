# src/interview_diagnosis_agent/query_engine/retry.py

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from query_engine.errors import (
    QueryEngineError,
    classify_error,
)


T = TypeVar("T")


@dataclass(frozen=True)
class RetryConfig:
    max_retries: int = 3
    base_delay_ms: int = 1_000
    max_delay_ms: int = 30_000
    backoff_multiplier: float = 2.0
    jitter_ratio: float = 0.2


DEFAULT_RETRY_CONFIG = RetryConfig()


async def with_retry(
    fn: Callable[[], Awaitable[T]],
    config: RetryConfig = DEFAULT_RETRY_CONFIG,
) -> T:
    last_error: QueryEngineError | None = None

    for attempt in range(config.max_retries + 1):
        try:
            return await fn()

        except asyncio.CancelledError:
            raise

        except BaseException as err:
            classified = classify_error(err)

            if not classified.retryable or attempt == config.max_retries:
                raise classified from err

            last_error = classified

            delay_ms = _compute_delay_ms(
                classified=classified,
                attempt=attempt,
                config=config,
            )

            await asyncio.sleep(delay_ms / 1000)

    if last_error is not None:
        raise last_error

    raise QueryEngineError(
        "Retry failed without captured error",
        category="unknown",
        retryable=False,
    )


def _compute_delay_ms(
    *,
    classified: QueryEngineError,
    attempt: int,
    config: RetryConfig,
) -> int:
    if classified.retry_after_ms is not None:
        delay_ms = classified.retry_after_ms
    else:
        delay_ms = min(
            int(config.base_delay_ms * (config.backoff_multiplier**attempt)),
            config.max_delay_ms,
        )

    if config.jitter_ratio <= 0:
        return delay_ms

    jitter = delay_ms * config.jitter_ratio
    jittered = random.uniform(delay_ms - jitter, delay_ms + jitter)

    return max(0, int(jittered))