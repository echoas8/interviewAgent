# src/interview_diagnosis_agent/query_engine/cache.py

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from query_engine.provider import StreamParams
from query_engine.stream import ParsedResponse


@dataclass(frozen=True)
class CacheEntry:
    key: str
    response: ParsedResponse
    tokens_saved: int
    created_at: int
    expires_at: int


class QueryCache:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

        if self.db_path.parent != Path("."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row

        self._init_db()

    def get(self, key: str) -> ParsedResponse | None:
        now = int(time.time())

        row = self._conn.execute(
            """
            SELECT response
            FROM query_cache
            WHERE key = ?
              AND expires_at > ?
            """,
            (key, now),
        ).fetchone()

        if row is None:
            return None

        return ParsedResponse.model_validate_json(row["response"])

    def get_entry(self, key: str) -> CacheEntry | None:
        now = int(time.time())

        row = self._conn.execute(
            """
            SELECT key, response, tokens_saved, created_at, expires_at
            FROM query_cache
            WHERE key = ?
              AND expires_at > ?
            """,
            (key, now),
        ).fetchone()

        if row is None:
            return None

        return CacheEntry(
            key=row["key"],
            response=ParsedResponse.model_validate_json(row["response"]),
            tokens_saved=int(row["tokens_saved"]),
            created_at=int(row["created_at"]),
            expires_at=int(row["expires_at"]),
        )

    def set(
        self,
        key: str,
        response: ParsedResponse,
        ttl_seconds: int,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than 0")

        now = int(time.time())
        expires_at = now + ttl_seconds

        tokens_saved = response.usage.input_tokens + response.usage.output_tokens

        self._conn.execute(
            """
            INSERT OR REPLACE INTO query_cache (
                key,
                response,
                tokens_saved,
                created_at,
                expires_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                key,
                response.model_dump_json(),
                tokens_saved,
                now,
                expires_at,
            ),
        )
        self._conn.commit()

    def generate_key(self, params: StreamParams) -> str:
        payload = {
            "model": params.model,
            "messages": [
                message.model_dump(mode="json", exclude_none=True)
                for message in params.messages
            ],
            "tools": [
                tool.model_dump(mode="json", exclude_none=True)
                for tool in params.tools
            ],
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "system_prompt": params.system_prompt,
        }

        normalized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def evict_expired(self) -> int:
        now = int(time.time())

        cursor = self._conn.execute(
            """
            DELETE FROM query_cache
            WHERE expires_at <= ?
            """,
            (now,),
        )
        self._conn.commit()

        return int(cursor.rowcount)

    def clear(self) -> int:
        cursor = self._conn.execute("DELETE FROM query_cache")
        self._conn.commit()
        return int(cursor.rowcount)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> QueryCache:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _init_db(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")

        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_cache (
                key TEXT PRIMARY KEY,
                response TEXT NOT NULL,
                tokens_saved INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            )
            """
        )

        self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_query_cache_expires_at
            ON query_cache (expires_at)
            """
        )

        self._conn.commit()