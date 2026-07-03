from __future__ import annotations

import json
import logging
import sqlite3
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TypedDict

from knowledge.types import KnowledgeEntry


logger = logging.getLogger(__name__)


class DimensionSummary(TypedDict):
    id: str
    label: str
    count: int


class KnowledgeStats(TypedDict):
    totalEntries: int
    dimensions: int
    withEmbedding: int


@dataclass(frozen=True)
class FTSMatch:
    entry: KnowledgeEntry
    rank: float


_UPSERT_SQL = """
    INSERT INTO knowledge (
        id,
        dimension,
        dimension_label,
        question,
        source,
        novice_answer,
        expert_answer,
        gap_analysis,
        keywords,
        embedding
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
        dimension = excluded.dimension,
        dimension_label = excluded.dimension_label,
        question = excluded.question,
        source = excluded.source,
        novice_answer = excluded.novice_answer,
        expert_answer = excluded.expert_answer,
        gap_analysis = excluded.gap_analysis,
        keywords = excluded.keywords,
        embedding = excluded.embedding,
        updated_at = datetime('now')
"""

_ENTRY_COLUMNS = """
    id,
    dimension,
    dimension_label,
    question,
    source,
    novice_answer,
    expert_answer,
    gap_analysis,
    keywords,
    embedding
"""

_QUALIFIED_ENTRY_COLUMNS = """
    k.id AS id,
    k.dimension AS dimension,
    k.dimension_label AS dimension_label,
    k.question AS question,
    k.source AS source,
    k.novice_answer AS novice_answer,
    k.expert_answer AS expert_answer,
    k.gap_analysis AS gap_analysis,
    k.keywords AS keywords,
    k.embedding AS embedding
"""


class KnowledgeStore:
    """SQLite-backed persistence for imported and embedded knowledge entries."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

        if self.db_path.parent != Path("."):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row

        self._init_schema()

    def insert_batch(self, entries: Sequence[KnowledgeEntry]) -> None:
        rows = [_entry_to_row(entry) for entry in entries]

        with self._lock, self._conn:
            self._conn.executemany(_UPSERT_SQL, rows)

        logger.info("Stored %d knowledge entries", len(entries))

    def get_entry(self, entry_id: str) -> KnowledgeEntry | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_ENTRY_COLUMNS} FROM knowledge WHERE id = ?",
                (entry_id,),
            ).fetchone()

        return _row_to_entry(row) if row is not None else None

    def get_dimensions(self) -> list[DimensionSummary]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    dimension AS id,
                    MIN(dimension_label) AS label,
                    COUNT(*) AS count
                FROM knowledge
                GROUP BY dimension
                ORDER BY dimension
                """
            ).fetchall()

        return [
            DimensionSummary(
                id=str(row["id"]),
                label=str(row["label"]),
                count=int(row["count"]),
            )
            for row in rows
        ]

    def get_stats(self) -> KnowledgeStats:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_entries,
                    COUNT(DISTINCT dimension) AS dimensions,
                    COUNT(embedding) AS with_embedding
                FROM knowledge
                """
            ).fetchone()

        if row is None:
            raise RuntimeError("Failed to read knowledge store statistics")

        return KnowledgeStats(
            totalEntries=int(row["total_entries"]),
            dimensions=int(row["dimensions"]),
            withEmbedding=int(row["with_embedding"]),
        )

    def sample_questions(
        self,
        *,
        dimension: str | None = None,
        count: int,
    ) -> list[KnowledgeEntry]:
        if count <= 0:
            raise ValueError("count must be greater than zero")

        sql = f"SELECT {_ENTRY_COLUMNS} FROM knowledge"
        params: list[str | int] = []

        if dimension is not None:
            sql += " WHERE dimension = ?"
            params.append(dimension)

        sql += " ORDER BY RANDOM() LIMIT ?"
        params.append(count)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        return [_row_to_entry(row) for row in rows]

    def find_fts_matches(
        self,
        fts_query: str,
        *,
        dimension: str | None = None,
        limit: int,
    ) -> list[FTSMatch]:
        if not fts_query.strip():
            return []
        if limit <= 0:
            raise ValueError("limit must be greater than zero")

        sql = f"""
            SELECT
                {_QUALIFIED_ENTRY_COLUMNS},
                bm25(knowledge_fts, 0.0, 6.0, 1.0, 3.0) AS fts_rank
            FROM knowledge_fts
            JOIN knowledge AS k ON k.rowid = knowledge_fts.rowid
            WHERE knowledge_fts MATCH ?
        """
        params: list[str | int] = [fts_query]

        if dimension is not None:
            sql += " AND k.dimension = ?"
            params.append(dimension)

        sql += " ORDER BY fts_rank LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        return [
            FTSMatch(
                entry=_row_to_entry(row),
                rank=float(row["fts_rank"]),
            )
            for row in rows
        ]

    def get_embedded_entries(
        self,
        *,
        dimension: str | None = None,
    ) -> list[KnowledgeEntry]:
        sql = f"""
            SELECT {_ENTRY_COLUMNS}
            FROM knowledge
            WHERE embedding IS NOT NULL
        """
        params: list[str] = []

        if dimension is not None:
            sql += " AND dimension = ?"
            params.append(dimension)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        return [_row_to_entry(row) for row in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> KnowledgeStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        schema_path = Path(__file__).with_name("schema.sql")
        schema_sql = schema_path.read_text(encoding="utf-8")

        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            fts_schema = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE name = 'knowledge_fts'"
            ).fetchone()
            migrate_fts = (
                fts_schema is not None
                and "trigram" not in str(fts_schema["sql"]).lower()
            )

            if migrate_fts:
                self._conn.executescript(
                    """
                    DROP TRIGGER IF EXISTS knowledge_ai;
                    DROP TRIGGER IF EXISTS knowledge_ad;
                    DROP TRIGGER IF EXISTS knowledge_au;
                    DROP TABLE IF EXISTS knowledge_fts;
                    """
                )

            self._conn.executescript(schema_sql)

            if migrate_fts:
                self._conn.execute(
                    "INSERT INTO knowledge_fts(knowledge_fts) VALUES ('rebuild')"
                )

            self._conn.commit()


def _entry_to_row(entry: KnowledgeEntry) -> tuple[object, ...]:
    embedding = (
        _serialize_embedding(entry.embedding)
        if entry.embedding is not None
        else None
    )

    return (
        entry.id,
        entry.dimension,
        entry.dimension_label,
        entry.question,
        entry.source,
        entry.novice_answer,
        entry.expert_answer,
        entry.gap_analysis,
        json.dumps(
            entry.keywords,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        embedding,
    )


def _row_to_entry(row: sqlite3.Row) -> KnowledgeEntry:
    keywords = json.loads(str(row["keywords"]))
    if not isinstance(keywords, list) or not all(
        isinstance(keyword, str) for keyword in keywords
    ):
        raise ValueError(f"Invalid keywords JSON for knowledge entry {row['id']!r}")

    embedding_blob = row["embedding"]
    embedding = (
        _deserialize_embedding(embedding_blob)
        if embedding_blob is not None
        else None
    )

    return KnowledgeEntry(
        id=str(row["id"]),
        dimension=str(row["dimension"]),
        dimension_label=str(row["dimension_label"]),
        question=str(row["question"]),
        source=str(row["source"]) if row["source"] is not None else None,
        novice_answer=str(row["novice_answer"]),
        expert_answer=str(row["expert_answer"]),
        gap_analysis=str(row["gap_analysis"]),
        keywords=keywords,
        embedding=embedding,
    )


def _serialize_embedding(embedding: Sequence[float]) -> bytes:
    if not embedding:
        return b""

    return struct.pack(f"<{len(embedding)}f", *embedding)


def _deserialize_embedding(value: object) -> list[float]:
    blob = bytes(value)
    if len(blob) % 4 != 0:
        raise ValueError(
            "Invalid embedding BLOB length: "
            f"expected a multiple of 4 bytes, got {len(blob)}"
        )
    if not blob:
        return []

    return list(struct.unpack(f"<{len(blob) // 4}f", blob))
