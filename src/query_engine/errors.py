# src/interview_diagnosis_agent/query_engine/errors.py

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Literal


ErrorCategory = Literal[
    "rate_limit",
    "overloaded",
    "timeout",
    "network",
    "invalid_request",
    "auth",
    "context_length",
    "budget_exceeded",
    "provider_not_configured",
    "unknown",
]


class QueryEngineError(Exception):
    def __init__(
        self,
        message: str,
        category: ErrorCategory,
        retryable: bool,
        retry_after_ms: int | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        self.retry_after_ms = retry_after_ms

    def __repr__(self) -> str:
        return (
            f"QueryEngineError("
            f"category={self.category!r}, "
            f"retryable={self.retryable!r}, "
            f"retry_after_ms={self.retry_after_ms!r}, "
            f"message={str(self)!r}"
            f")"
        )


def classify_error(err: BaseException) -> QueryEngineError:
    if isinstance(err, QueryEngineError):
        return err

    if isinstance(err, asyncio.TimeoutError):
        return QueryEngineError(
            "Request timed out",
            category="timeout",
            retryable=True,
            retry_after_ms=3_000,
        )

    anthropic_error = _classify_anthropic_error(err)
    if anthropic_error is not None:
        return anthropic_error

    openai_error = _classify_openai_error(err)
    if openai_error is not None:
        return openai_error

    httpx_error = _classify_httpx_error(err)
    if httpx_error is not None:
        return httpx_error

    message = str(err)

    if _looks_like_context_length_error(message):
        return QueryEngineError(
            message or "Context length exceeded",
            category="context_length",
            retryable=False,
        )

    if "timeout" in message.lower():
        return QueryEngineError(
            "Request timed out",
            category="timeout",
            retryable=True,
            retry_after_ms=3_000,
        )

    return QueryEngineError(
        message or err.__class__.__name__,
        category="unknown",
        retryable=False,
    )


def _classify_anthropic_error(err: BaseException) -> QueryEngineError | None:
    try:
        import anthropic
    except ImportError:
        return None

    if isinstance(err, anthropic.RateLimitError):
        return QueryEngineError(
            "Rate limited",
            category="rate_limit",
            retryable=True,
            retry_after_ms=_retry_after_ms(getattr(err, "headers", None)) or 5_000,
        )

    if isinstance(err, anthropic.APITimeoutError):
        return QueryEngineError(
            "Request timed out",
            category="timeout",
            retryable=True,
            retry_after_ms=3_000,
        )

    if isinstance(err, anthropic.APIConnectionError):
        return QueryEngineError(
            "Network error",
            category="network",
            retryable=True,
            retry_after_ms=2_000,
        )

    if isinstance(err, anthropic.APIStatusError):
        return _classify_status_error(
            message=str(err),
            status_code=err.status_code,
            headers=getattr(err, "headers", None),
        )

    return None


def _classify_openai_error(err: BaseException) -> QueryEngineError | None:
    try:
        import openai
    except ImportError:
        return None

    if isinstance(err, openai.RateLimitError):
        return QueryEngineError(
            "Rate limited",
            category="rate_limit",
            retryable=True,
            retry_after_ms=_retry_after_ms(getattr(err, "headers", None)) or 5_000,
        )

    if isinstance(err, openai.APITimeoutError):
        return QueryEngineError(
            "Request timed out",
            category="timeout",
            retryable=True,
            retry_after_ms=3_000,
        )

    if isinstance(err, openai.APIConnectionError):
        return QueryEngineError(
            "Network error",
            category="network",
            retryable=True,
            retry_after_ms=2_000,
        )

    if isinstance(err, openai.APIStatusError):
        return _classify_status_error(
            message=str(err),
            status_code=err.status_code,
            headers=getattr(err, "headers", None),
        )

    return None


def _classify_httpx_error(err: BaseException) -> QueryEngineError | None:
    try:
        import httpx
    except ImportError:
        return None

    if isinstance(err, httpx.TimeoutException):
        return QueryEngineError(
            "Request timed out",
            category="timeout",
            retryable=True,
            retry_after_ms=3_000,
        )

    if isinstance(err, httpx.NetworkError):
        return QueryEngineError(
            "Network error",
            category="network",
            retryable=True,
            retry_after_ms=2_000,
        )

    if isinstance(err, httpx.HTTPStatusError):
        return _classify_status_error(
            message=str(err),
            status_code=err.response.status_code,
            headers=err.response.headers,
        )

    return None


def _classify_status_error(
    *,
    message: str,
    status_code: int,
    headers: object | None,
) -> QueryEngineError:
    if _looks_like_context_length_error(message):
        return QueryEngineError(
            message or "Context length exceeded",
            category="context_length",
            retryable=False,
        )

    if status_code == 429:
        return QueryEngineError(
            "Rate limited",
            category="rate_limit",
            retryable=True,
            retry_after_ms=_retry_after_ms(headers) or 5_000,
        )

    if status_code in {500, 502, 503, 504, 529}:
        return QueryEngineError(
            f"Provider overloaded or unavailable: HTTP {status_code}",
            category="overloaded",
            retryable=True,
            retry_after_ms=_retry_after_ms(headers) or 10_000,
        )

    if status_code == 408:
        return QueryEngineError(
            "Request timed out",
            category="timeout",
            retryable=True,
            retry_after_ms=3_000,
        )

    if status_code in {401, 403}:
        return QueryEngineError(
            f"Authentication failed: HTTP {status_code}",
            category="auth",
            retryable=False,
        )

    if status_code == 400:
        return QueryEngineError(
            message or "Invalid request",
            category="invalid_request",
            retryable=False,
        )

    return QueryEngineError(
        message or f"Provider error: HTTP {status_code}",
        category="unknown",
        retryable=status_code >= 500,
    )


def _looks_like_context_length_error(message: str) -> bool:
    normalized = message.lower()

    return any(
        keyword in normalized
        for keyword in (
            "context length",
            "maximum context",
            "max context",
            "prompt is too long",
            "input is too long",
            "too many tokens",
            "context_length_exceeded",
            "maximum number of tokens",
        )
    )


def _retry_after_ms(headers: object | None) -> int | None:
    if not headers:
        return None

    retry_after = _get_header(headers, "retry-after")
    if not retry_after:
        return None

    retry_after = retry_after.strip()

    # Retry-After: 5
    try:
        seconds = float(retry_after)
        return max(0, int(seconds * 1000))
    except ValueError:
        pass


    try:
        retry_at = parsedate_to_datetime(retry_after)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=UTC)

        delay = retry_at - datetime.now(UTC)
        return max(0, int(delay.total_seconds() * 1000))
    except Exception:
        return None


def _get_header(headers: object, name: str) -> str | None:
    if not hasattr(headers, "get"):
        return None

    value = (
        headers.get(name)
        or headers.get(name.lower())
        or headers.get(name.title())
    )

    return str(value) if value is not None else None