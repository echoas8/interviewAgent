from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from threading import RLock
from uuid import uuid4

from core.messages import Message
from session._codec import dumps, load_messages, load_state, loads_object
from session.manager import SessionManager
from session.types import Session, SessionCheckpoint, SessionProgress
from typing import cast


class CheckpointManager:
    """Stores periodic, immutable snapshots for a SessionManager."""

    def __init__(
        self,
        session_manager: SessionManager,
        interval: int = 5,
    ) -> None:
        if interval <= 0:
            raise ValueError("interval must be greater than zero")
        self._db: sqlite3.Connection = session_manager.connection
        self._lock: RLock = session_manager.lock
        self.checkpoint_interval = interval

    def should_checkpoint(self, session: Session) -> bool:
        done = session["progress"]["done"]
        return done > 0 and done % self.checkpoint_interval == 0

    def create(self, session: Session, messages: list[Message]) -> str:
        checkpoint_id = str(uuid4())
        with self._lock, self._db:
            self._db.execute(
                """
                INSERT INTO checkpoints (
                    id, session_id, progress, state, messages, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    session["id"],
                    dumps(session["progress"]),
                    dumps(session["state"]),
                    dumps(messages),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return checkpoint_id

    def list(self, session_id: str) -> list[SessionCheckpoint]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT * FROM checkpoints
                WHERE session_id = ?
                ORDER BY created_at, rowid
                """,
                (session_id,),
            ).fetchall()
        return [_row_to_checkpoint(row) for row in rows]

    def get_latest(self, session_id: str) -> SessionCheckpoint | None:
        with self._lock:
            row = self._db.execute(
                """
                SELECT * FROM checkpoints
                WHERE session_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return _row_to_checkpoint(row) if row is not None else None

    def rewind(
        self,
        session_id: str,
        checkpoint_id: str,
    ) -> SessionCheckpoint | None:
        with self._lock, self._db:
            row = self._db.execute(
                """
                SELECT rowid, * FROM checkpoints
                WHERE id = ? AND session_id = ?
                """,
                (checkpoint_id, session_id),
            ).fetchone()
            if row is None:
                return None
            self._db.execute(
                """
                DELETE FROM checkpoints
                WHERE session_id = ? AND rowid > ?
                """,
                (session_id, row["rowid"]),
            )
        return _row_to_checkpoint(row)


def _row_to_checkpoint(row: sqlite3.Row) -> SessionCheckpoint:
    return {
        "id": row["id"],
        "session_id": row["session_id"],
        "progress": cast(
            SessionProgress,
            loads_object(row["progress"], field="progress"),
        ),
        "state": load_state(row["state"]),
        "messages": load_messages(row["messages"]),
        "created_at": row["created_at"],
    }
