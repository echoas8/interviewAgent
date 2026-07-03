from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from memory.types import MemoryEntry, MemoryStats, MemoryType, UserProfile


DEFAULT_NAMESPACE = "default"
DEFAULT_CONFIDENCE = 0.5


class MemoryStore:
    """SQLite persistence for user-scoped, cross-session memories."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        namespace: str = DEFAULT_NAMESPACE,
    ) -> None:
        if not namespace.strip():
            raise ValueError("namespace cannot be empty")

        self.db_path = Path(db_path)
        self.namespace = namespace.strip()
        if self.db_path.parent != Path("."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def create(
        self,
        memory_type: MemoryType,
        key: str,
        value: Any,
        *,
        confidence: float = DEFAULT_CONFIDENCE,
        expires_at: str | datetime | None = None,
    ) -> str:
        _validate_memory_type(memory_type)
        normalized_key = key.strip()
        if not normalized_key:
            raise ValueError("key cannot be empty")
        _validate_confidence(confidence)

        memory_id = f"{memory_type}:{normalized_key}:{uuid4().hex}"
        serialized = _serialize_value(value)
        normalized_expiry = _normalize_datetime(expires_at)

        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO memories (
                    id,
                    namespace,
                    type,
                    key,
                    value,
                    confidence,
                    expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    self.namespace,
                    memory_type,
                    normalized_key,
                    serialized,
                    confidence,
                    normalized_expiry,
                ),
            )

        return memory_id

    def retrieve(
        self,
        *,
        memory_type: MemoryType | None = None,
        key: str | None = None,
        exact_key: bool = False,
        limit: int | None = None,
        min_confidence: float | None = None,
        increment_access: bool = True,
    ) -> list[MemoryEntry]:
        if memory_type is not None:
            _validate_memory_type(memory_type)
        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than zero")
        if min_confidence is not None:
            _validate_confidence(min_confidence)

        sql = """
            SELECT
                id,
                type,
                key,
                value,
                confidence,
                created_at,
                updated_at,
                expires_at,
                access_count
            FROM memories
            WHERE namespace = ?
              AND (
                expires_at IS NULL
                OR datetime(expires_at) > datetime('now')
              )
        """
        params: list[Any] = [self.namespace]

        if memory_type is not None:
            sql += " AND type = ?"
            params.append(memory_type)
        if key is not None:
            sql += " AND key = ?" if exact_key else " AND key LIKE ? ESCAPE '\\'"
            params.append(key if exact_key else f"%{_escape_like(key)}%")
        if min_confidence is not None:
            sql += " AND confidence >= ?"
            params.append(min_confidence)

        sql += " ORDER BY confidence DESC, updated_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

            if increment_access and rows:
                with self._conn:
                    self._conn.executemany(
                        """
                        UPDATE memories
                        SET access_count = access_count + 1
                        WHERE namespace = ? AND id = ?
                        """,
                        [(self.namespace, str(row["id"])) for row in rows],
                    )

        return [
            _row_to_entry(
                row,
                access_count_offset=1 if increment_access else 0,
            )
            for row in rows
        ]

    def get_entry(
        self,
        memory_id: str,
        *,
        include_expired: bool = False,
    ) -> MemoryEntry | None:
        sql = """
            SELECT
                id,
                type,
                key,
                value,
                confidence,
                created_at,
                updated_at,
                expires_at,
                access_count
            FROM memories
            WHERE namespace = ? AND id = ?
        """
        if not include_expired:
            sql += " AND (expires_at IS NULL OR datetime(expires_at) > datetime('now'))"

        with self._lock:
            row = self._conn.execute(
                sql,
                (self.namespace, memory_id),
            ).fetchone()
        return _row_to_entry(row) if row is not None else None

    def record_access(self, memory_ids: list[str]) -> int:
        unique_ids = list(dict.fromkeys(memory_ids))
        if not unique_ids:
            return 0

        changed = 0
        with self._lock, self._conn:
            for memory_id in unique_ids:
                cursor = self._conn.execute(
                    """
                    UPDATE memories
                    SET access_count = access_count + 1
                    WHERE namespace = ? AND id = ?
                    """,
                    (self.namespace, memory_id),
                )
                changed += int(cursor.rowcount)
        return changed

    def update(
        self,
        memory_id: str,
        value: Any,
        *,
        boost_confidence: bool = False,
    ) -> bool:
        serialized = _serialize_value(value)
        confidence_sql = (
            ", confidence = MIN(1.0, confidence + 0.1)"
            if boost_confidence
            else ""
        )

        with self._lock, self._conn:
            cursor = self._conn.execute(
                f"""
                UPDATE memories
                SET value = ?, updated_at = {_SQLITE_NOW}{confidence_sql}
                WHERE namespace = ? AND id = ?
                """,
                (serialized, self.namespace, memory_id),
            )
        return cursor.rowcount > 0

    def delete(self, memory_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM memories WHERE namespace = ? AND id = ?",
                (self.namespace, memory_id),
            )
        return cursor.rowcount > 0

    def delete_all(self, memory_type: MemoryType | None = None) -> int:
        if memory_type is not None:
            _validate_memory_type(memory_type)
            sql = "DELETE FROM memories WHERE namespace = ? AND type = ?"
            params: tuple[Any, ...] = (self.namespace, memory_type)
        else:
            sql = "DELETE FROM memories WHERE namespace = ?"
            params = (self.namespace,)

        with self._lock, self._conn:
            cursor = self._conn.execute(sql, params)
        return int(cursor.rowcount)

    def get_profile(self) -> UserProfile:
        from memory.profile import ProfileManager

        return ProfileManager(self).get()

    def update_profile(
        self,
        patch: UserProfile | Mapping[str, Any],
    ) -> UserProfile:
        from memory.profile import ProfileManager

        return ProfileManager(self).update(patch)

    def evict_expired(self) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                DELETE FROM memories
                WHERE namespace = ?
                  AND expires_at IS NOT NULL
                  AND datetime(expires_at) <= datetime('now')
                """,
                (self.namespace,),
            )
        return int(cursor.rowcount)

    def get_stats(self) -> MemoryStats:
        with self._lock:
            total_row = self._conn.execute(
                "SELECT COUNT(*) AS count FROM memories WHERE namespace = ?",
                (self.namespace,),
            ).fetchone()
            rows = self._conn.execute(
                """
                SELECT type, COUNT(*) AS count
                FROM memories
                WHERE namespace = ?
                GROUP BY type
                ORDER BY type
                """,
                (self.namespace,),
            ).fetchall()

        return MemoryStats(
            total=int(total_row["count"] if total_row is not None else 0),
            byType={str(row["type"]): int(row["count"]) for row in rows},
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL DEFAULT '{DEFAULT_NAMESPACE}',
                    type TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT {DEFAULT_CONFIDENCE}
                        CHECK(confidence >= 0.0 AND confidence <= 1.0),
                    created_at TEXT NOT NULL DEFAULT ({_SQLITE_NOW}),
                    updated_at TEXT NOT NULL DEFAULT ({_SQLITE_NOW}),
                    expires_at TEXT,
                    access_count INTEGER NOT NULL DEFAULT 0
                        CHECK(access_count >= 0)
                )
                """
            )

            columns = {
                str(row["name"])
                for row in self._conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            if "namespace" not in columns:
                self._conn.execute(
                    """
                    ALTER TABLE memories
                    ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default'
                    """
                )

            self._conn.executescript(
                """
                CREATE INDEX IF NOT EXISTS idx_memories_namespace_type
                ON memories(namespace, type);

                CREATE INDEX IF NOT EXISTS idx_memories_namespace_key
                ON memories(namespace, key);

                CREATE INDEX IF NOT EXISTS idx_memories_namespace_type_key
                ON memories(namespace, type, key);

                CREATE INDEX IF NOT EXISTS idx_memories_namespace_expires
                ON memories(namespace, expires_at);
                """
            )
            self._conn.commit()


_SQLITE_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
_MEMORY_TYPES = {
    "user_profile",
    "diagnosis_summary",
    "weak_point",
    "preference",
}


def _validate_memory_type(memory_type: str) -> None:
    if memory_type not in _MEMORY_TYPES:
        raise ValueError(f"Unsupported memory type: {memory_type}")


def _validate_confidence(confidence: float) -> None:
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")


def _normalize_datetime(value: str | datetime | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        resolved = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return resolved.astimezone(UTC).isoformat().replace("+00:00", "Z")
    if not value.strip():
        raise ValueError("expires_at cannot be empty")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("expires_at must be an ISO-8601 datetime") from exc
    resolved = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return resolved.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _serialize_value(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(by_alias=True, exclude_none=True, mode="json")
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            default=_json_default,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("memory value must be JSON serializable") from exc


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return _normalize_datetime(value)
    raise TypeError(f"Object is not JSON serializable: {type(value).__name__}")


def _row_to_entry(
    row: sqlite3.Row,
    *,
    access_count_offset: int = 0,
) -> MemoryEntry:
    try:
        value = json.loads(str(row["value"]))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in memory entry {row['id']!r}") from exc

    return MemoryEntry(
        id=str(row["id"]),
        type=str(row["type"]),
        key=str(row["key"]),
        value=value,
        confidence=float(row["confidence"]),
        createdAt=str(row["created_at"]),
        updatedAt=str(row["updated_at"]),
        expiresAt=(
            str(row["expires_at"])
            if row["expires_at"] is not None
            else None
        ),
        accessCount=int(row["access_count"]) + access_count_offset,
    )


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
