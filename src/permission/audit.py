"""SQLite-backed permission audit log."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from threading import Lock

from .types import PermissionDecision


class AuditLogger:
    def __init__(self, db_path: str | Path | None = None) -> None:
        path = str(db_path) if db_path is not None else ":memory:"
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = Lock()
        with self._db:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS permission_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    tool_args TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    confirmed_by TEXT,
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_session
                    ON permission_audit(session_id);
                CREATE INDEX IF NOT EXISTS idx_audit_time
                    ON permission_audit(timestamp);
                CREATE TABLE IF NOT EXISTS tool_execution_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    input_summary TEXT NOT NULL,
                    output_summary TEXT NOT NULL,
                    success INTEGER NOT NULL,
                    timestamp TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tool_execution_session
                    ON tool_execution_audit(session_id);
                CREATE INDEX IF NOT EXISTS idx_tool_execution_time
                    ON tool_execution_audit(timestamp);
                """
            )

    def log(
        self,
        session_id: str,
        tool_call: Mapping[str, object],
        decision: PermissionDecision,
    ) -> None:
        tool_input = tool_call.get("input", {})
        with self._lock, self._db:
            self._db.execute(
                """
                INSERT INTO permission_audit (
                    session_id, tool_name, tool_args, rule_id, risk_level,
                    decision, confirmed_by, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    str(tool_call["name"]),
                    json.dumps(tool_input, ensure_ascii=False, default=str),
                    decision.rule.id,
                    decision.rule.level,
                    "allowed" if decision.allowed else "denied",
                    decision.confirmed_by,
                    decision.timestamp,
                ),
            )

    def get_session_log(self, session_id: str) -> list[dict[str, object]]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT * FROM permission_audit
                WHERE session_id = ? ORDER BY timestamp
                """,
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_stats(self) -> dict[str, int]:
        with self._lock:
            row = self._db.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(decision = 'allowed'), 0) AS allowed,
                    COALESCE(SUM(decision = 'denied'), 0) AS denied,
                    COALESCE(SUM(confirmed_by = 'user'), 0) AS confirmed
                FROM permission_audit
                """
            ).fetchone()
        assert row is not None
        return {key: int(row[key]) for key in ("total", "allowed", "denied", "confirmed")}

    def log_tool_execution(
        self,
        *,
        session_id: str,
        tool_name: str,
        input_summary: str,
        output_summary: str,
        success: bool,
        timestamp: str,
    ) -> None:
        with self._lock, self._db:
            self._db.execute(
                """
                INSERT INTO tool_execution_audit (
                    session_id, tool_name, input_summary, output_summary,
                    success, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    tool_name,
                    input_summary,
                    output_summary,
                    int(success),
                    timestamp,
                ),
            )

    def get_tool_execution_log(self, session_id: str) -> list[dict[str, object]]:
        with self._lock:
            rows = self._db.execute(
                """
                SELECT * FROM tool_execution_audit
                WHERE session_id = ? ORDER BY timestamp, id
                """,
                (session_id,),
            ).fetchall()
        entries = [dict(row) for row in rows]
        for entry in entries:
            entry["success"] = bool(entry["success"])
        return entries

    def close(self) -> None:
        self._db.close()

    getSessionLog = get_session_log
    getStats = get_stats
    logToolExecution = log_tool_execution
    getToolExecutionLog = get_tool_execution_log
