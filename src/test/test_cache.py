# tests/query_engine/test_cache.py

from __future__ import annotations

import time

import pytest

from core.messages import Message
import query_engine.cache as cache_module
from query_engine.cache import QueryCache
from query_engine.provider import (
    StreamParams,
    TokenUsage,
)
from query_engine.stream import ParsedResponse


def test_query_cache_set_and_get(tmp_path) -> None:
    cache = QueryCache(tmp_path / "cache.sqlite3")

    params = StreamParams(
        model="test-model",
        messages=[
            Message(role="user", content="hello"),
        ],
        temperature=0,
    )

    response = ParsedResponse(
        type="text",
        content="world",
        usage=TokenUsage(
            input_tokens=10,
            output_tokens=5,
        ),
        stop_reason="end_turn",
    )

    key = cache.generate_key(params)

    cache.set(
        key=key,
        response=response,
        ttl_seconds=60,
    )

    cached = cache.get(key)

    assert cached is not None
    assert cached.type == "text"
    assert cached.content == "world"
    assert cached.usage.input_tokens == 10
    assert cached.usage.output_tokens == 5


def test_query_cache_returns_none_on_miss(tmp_path) -> None:
    cache = QueryCache(tmp_path / "cache.sqlite3")

    assert cache.get("missing-key") is None
    assert cache.get_entry("missing-key") is None

    cache.close()


def test_query_cache_expires(tmp_path) -> None:
    cache = QueryCache(tmp_path / "cache.sqlite3")

    response = ParsedResponse(
        type="text",
        content="expired",
        usage=TokenUsage(
            input_tokens=1,
            output_tokens=1,
        ),
        stop_reason="end_turn",
    )

    cache.set(
        key="expired-key",
        response=response,
        ttl_seconds=1,
    )

    assert cache.get("expired-key") is not None

    time.sleep(1.1)

    assert cache.get("expired-key") is None

    cache.close()


def test_query_cache_entry_tracks_tokens_saved(tmp_path) -> None:
    cache = QueryCache(tmp_path / "cache.sqlite3")

    response = ParsedResponse(
        type="text",
        content="cached",
        usage=TokenUsage(
            input_tokens=8,
            output_tokens=3,
        ),
        stop_reason="end_turn",
    )

    cache.set(
        key="entry-key",
        response=response,
        ttl_seconds=60,
    )

    entry = cache.get_entry("entry-key")

    assert entry is not None
    assert entry.key == "entry-key"
    assert entry.tokens_saved == 11
    assert entry.response.content == "cached"
    assert entry.expires_at > entry.created_at

    cache.close()


def test_query_cache_evicts_expired_rows(tmp_path, monkeypatch) -> None:
    now = 1_700_000_000
    monkeypatch.setattr(cache_module.time, "time", lambda: now)

    cache = QueryCache(tmp_path / "cache.sqlite3")
    response = ParsedResponse(
        type="text",
        content="temporary",
        usage=TokenUsage(
            input_tokens=1,
            output_tokens=1,
        ),
        stop_reason="end_turn",
    )

    cache.set("expired", response, ttl_seconds=10)
    cache.set("fresh", response, ttl_seconds=100)

    monkeypatch.setattr(cache_module.time, "time", lambda: now + 20)

    assert cache.evict_expired() == 1
    assert cache.get("expired") is None
    assert cache.get("fresh") is not None

    cache.close()


def test_query_cache_rejects_non_positive_ttl(tmp_path) -> None:
    cache = QueryCache(tmp_path / "cache.sqlite3")
    response = ParsedResponse(
        type="text",
        content="no ttl",
        usage=TokenUsage(input_tokens=1, output_tokens=1),
        stop_reason="end_turn",
    )

    with pytest.raises(ValueError, match="ttl_seconds"):
        cache.set("bad-ttl", response, ttl_seconds=0)

    cache.close()


def test_query_cache_generate_key_is_stable(tmp_path) -> None:
    cache = QueryCache(tmp_path / "cache.sqlite3")

    params_1 = StreamParams(
        model="test-model",
        messages=[
            Message(role="user", content="same input"),
        ],
        temperature=0,
    )

    params_2 = StreamParams(
        model="test-model",
        messages=[
            Message(role="user", content="same input"),
        ],
        temperature=0,
    )

    assert cache.generate_key(params_1) == cache.generate_key(params_2)
