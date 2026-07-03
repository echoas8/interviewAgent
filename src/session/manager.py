from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any, cast
from uuid import uuid4

from audio.config import resolve_audio_config
from context.manager import ContextManager
from session._codec import dumps, load_messages, load_state, loads_object
from session.types import (
    Session,
    SessionConfig,
    SessionConfigPatch,
    SessionInput,
    SessionInputType,
    SessionProgress,
    SessionStatus,
    SessionSummary,
)


DEFAULT_MODEL = "claude-sonnet-4-20250514"
_SESSION_STATUSES = {"created", "processing", "paused", "completed", "failed"}
_INPUT_TYPES = {"transcript", "audio"}


class SessionManager:
    """Creates and persists resumable interview sessions in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if self.db_path.parent != Path("."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = RLock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._active_sessions: dict[str, Session] = {}
        self._init_schema()

    @property
    def connection(self) -> sqlite3.Connection:
        """Shared connection for collaborators such as CheckpointManager."""
        return self._db

    @property
    def lock(self) -> RLock:
        return self._lock

    def create(
        self,
        session_input: SessionInput,
        config: SessionConfigPatch | Mapping[str, Any] | None = None,
    ) -> Session:
        input_type = session_input["type"]
        content = session_input["content"]
        _validate_input(input_type, content)

        resolved_config = _resolve_config(config)
        now = _utc_now()
        session: Session = {
            "id": str(uuid4()),
            "status": "created",
            "input_type": input_type,
            "input_content": content,
            "config": resolved_config,
            "progress": {
                "total": 0,
                "done": 0,
                "current": 0,
                "phase": "初始化",
            },
            "state": {},
            "created_at": now,
            "updated_at": now,
            "abort_controller": asyncio.Event(),
            "context_manager": ContextManager(),
        }
        self._persist(session)
        self._active_sessions[session["id"]] = session
        return session

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            active = self._active_sessions.get(session_id)
            if active is not None:
                return active

            session = self._load(session_id)
            if session is not None:
                self._active_sessions[session_id] = session
            return session

    def list(
        self,
        *,
        status: SessionStatus | None = None,
        limit: int | None = None,
    ) -> list[SessionSummary]:
        if status is not None:
            _validate_status(status)
        if limit is not None and limit <= 0:
            raise ValueError("limit must be greater than zero")

        sql = """
            SELECT id, status, input_type, progress, created_at, updated_at
            FROM sessions
        """
        params: list[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY updated_at DESC, id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [_row_to_summary(row) for row in rows]

    def update_status(self, session_id: str, status: SessionStatus) -> None:
        _validate_status(status)
        session = self._require(session_id)
        session["status"] = status
        session["updated_at"] = _utc_now()
        self._persist(session)

    def update_progress(
        self,
        session_id: str,
        done: int,
        total: int,
        phase: str | None = None,
    ) -> None:
        if done < 0 or total < 0:
            raise ValueError("done and total cannot be negative")
        if done > total:
            raise ValueError("done cannot be greater than total")

        session = self.get(session_id)
        if session is None:
            return
        progress = session["progress"]
        session["progress"] = {
            "done": done,
            "total": total,
            "current": min(done + 1, total) if total else 0,
            "phase": phase if phase is not None else progress["phase"],
        }
        session["updated_at"] = _utc_now()
        self._persist(session)

    def update_state(
        self,
        session_id: str,
        patch: Mapping[str, Any],
    ) -> None:
        session = self.get(session_id)
        if session is None:
            return
        session["state"].update(patch)  # type: ignore[typeddict-item]
        session["updated_at"] = _utc_now()
        self._persist(session)

    def save(self, session: Session) -> None:
        session["updated_at"] = _utc_now()
        self._persist(session)
        self._active_sessions[session["id"]] = session

    def delete(self, session_id: str) -> None:
        with self._lock, self._db:
            self._active_sessions.pop(session_id, None)
            self._db.execute(
                "DELETE FROM checkpoints WHERE session_id = ?",
                (session_id,),
            )
            self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def close(self) -> None:
        with self._lock:
            self._active_sessions.clear()
            self._db.close()

    def __enter__(self) -> SessionManager:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _require(self, session_id: str) -> Session:
        session = self.get(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found")
        return session

    def _persist(self, session: Session) -> None:
        messages = session["context_manager"].all_messages
        with self._lock, self._db:
            self._db.execute(
                """
                INSERT INTO sessions (
                    id, status, input_type, input_content, config, progress,
                    state, messages, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    input_type = excluded.input_type,
                    input_content = excluded.input_content,
                    config = excluded.config,
                    progress = excluded.progress,
                    state = excluded.state,
                    messages = excluded.messages,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at
                """,
                (
                    session["id"],
                    session["status"],
                    session["input_type"],
                    session["input_content"],
                    dumps(session["config"]),
                    dumps(session["progress"]),
                    dumps(session["state"]),
                    dumps(messages),
                    session["created_at"],
                    session["updated_at"],
                ),
            )

    def _load(self, session_id: str) -> Session | None:
        row = self._db.execute(
            "SELECT * FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None

        context_manager = ContextManager()
        for message in load_messages(row["messages"]):
            context_manager.add_message(message)

        status = cast(SessionStatus, row["status"])
        input_type = cast(SessionInputType, row["input_type"])
        _validate_status(status)
        if input_type not in _INPUT_TYPES:
            raise ValueError(f"invalid persisted input type: {input_type}")

        return {
            "id": row["id"],
            "status": status,
            "input_type": input_type,
            "input_content": row["input_content"],
            "config": _resolve_config(
                cast(
                    Mapping[str, Any],
                    loads_object(row["config"], field="config"),
                )
            ),
            "progress": cast(
                SessionProgress,
                loads_object(row["progress"], field="progress"),
            ),
            "state": load_state(row["state"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "abort_controller": asyncio.Event(),
            "context_manager": context_manager,
        }

    def _init_schema(self) -> None:
        with self._lock, self._db:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    input_content TEXT NOT NULL,
                    config TEXT NOT NULL,
                    progress TEXT NOT NULL,
                    state TEXT NOT NULL,
                    messages TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id)
                        ON DELETE CASCADE,
                    progress TEXT NOT NULL,
                    state TEXT NOT NULL,
                    messages TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_status
                    ON sessions(status);
                CREATE INDEX IF NOT EXISTS idx_checkpoints_session
                    ON checkpoints(session_id);
                """
            )


def _resolve_config(
    config: SessionConfigPatch | Mapping[str, Any] | None,
) -> SessionConfig:
    values = config or {}
    resolved: SessionConfig = {
        "model": str(values.get("model", DEFAULT_MODEL)),
        "temperature": float(values.get("temperature", 0)),
        "max_budget": float(values.get("max_budget", 1.0)),
        "prefer_skills": bool(values.get("prefer_skills", True)),
        "audio": resolve_audio_config(
            cast(Mapping[str, Any] | None, values.get("audio"))
        ),
    }
    if not resolved["model"].strip():
        raise ValueError("model cannot be empty")
    if resolved["max_budget"] <= 0:
        raise ValueError("max_budget must be greater than zero")
    return resolved


def _validate_input(input_type: str, content: str) -> None:
    if input_type not in _INPUT_TYPES:
        raise ValueError(f"unsupported input type: {input_type}")
    if not content.strip():
        raise ValueError("input content cannot be empty")


def _validate_status(status: str) -> None:
    if status not in _SESSION_STATUSES:
        raise ValueError(f"unsupported session status: {status}")


def _row_to_summary(row: sqlite3.Row) -> SessionSummary:
    return {
        "id": row["id"],
        "status": cast(SessionStatus, row["status"]),
        "input_type": cast(SessionInputType, row["input_type"]),
        "progress": cast(
            SessionProgress,
            loads_object(row["progress"], field="progress"),
        ),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()
