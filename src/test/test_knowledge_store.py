from __future__ import annotations

import sqlite3

import pytest

from knowledge.store import KnowledgeStore
from knowledge.types import KnowledgeEntry
from skills.mock_interview import _sample_questions


def _entry(
    entry_id: str,
    *,
    dimension: str = "architecture",
    dimension_label: str = "架构设计",
    question: str = "如何设计 Agent？",
    embedding: list[float] | None = None,
) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=entry_id,
        dimension=dimension,
        dimensionLabel=dimension_label,
        question=question,
        source="项目复盘",
        noviceAnswer="直接调用模型。",
        expertAnswer="使用可观测的状态机和明确的失败恢复策略。",
        gapAnalysis="缺少状态管理与容错设计。",
        keywords=["Agent", "状态机", "容错"],
        embedding=embedding,
    )


def test_store_initializes_schema_and_wal_mode(tmp_path) -> None:
    db_path = tmp_path / "nested" / "knowledge.db"

    with KnowledgeStore(db_path):
        pass

    with sqlite3.connect(db_path) as connection:
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        table_names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            )
        }

    assert journal_mode == "wal"
    assert "knowledge" in table_names
    assert "knowledge_fts" in table_names


def test_store_migrates_legacy_unicode_fts_to_trigram(tmp_path) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE knowledge (
              id TEXT PRIMARY KEY,
              dimension TEXT NOT NULL,
              dimension_label TEXT NOT NULL,
              question TEXT NOT NULL,
              source TEXT,
              novice_answer TEXT NOT NULL,
              expert_answer TEXT NOT NULL,
              gap_analysis TEXT NOT NULL,
              keywords TEXT NOT NULL,
              embedding BLOB,
              created_at TEXT NOT NULL DEFAULT (datetime('now')),
              updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE VIRTUAL TABLE knowledge_fts USING fts5(
              id UNINDEXED,
              question,
              expert_answer,
              keywords,
              content='knowledge',
              content_rowid='rowid',
              tokenize='unicode61'
            );
            INSERT INTO knowledge (
              id, dimension, dimension_label, question, source,
              novice_answer, expert_answer, gap_analysis, keywords, embedding
            ) VALUES (
              'memory:1', 'memory', 'Memory', '如何设计记忆系统？', NULL,
              'novice', 'expert', 'gap', '[]', NULL
            );
            """
        )

    store = KnowledgeStore(db_path)
    matches = store.find_fts_matches('"记忆系统"', limit=3)
    store.close()

    with sqlite3.connect(db_path) as connection:
        fts_sql = connection.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'knowledge_fts'"
        ).fetchone()[0]

    assert "trigram" in fts_sql
    assert [match.entry.id for match in matches] == ["memory:1"]


def test_insert_batch_round_trips_entries_embeddings_and_stats(tmp_path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch(
        [
            _entry("architecture:1", embedding=[0.1, -0.2, 0.3]),
            _entry(
                "tools:1",
                dimension="tools",
                dimension_label="工具管理",
                question="如何管理工具调用？",
            ),
        ]
    )

    restored = store.get_entry("architecture:1")

    assert restored is not None
    assert restored.dimension_label == "架构设计"
    assert restored.source == "项目复盘"
    assert restored.keywords == ["Agent", "状态机", "容错"]
    assert restored.embedding == pytest.approx([0.1, -0.2, 0.3])
    assert store.get_entry("missing") is None

    assert store.get_dimensions() == [
        {"id": "architecture", "label": "架构设计", "count": 1},
        {"id": "tools", "label": "工具管理", "count": 1},
    ]
    assert store.get_stats() == {
        "totalEntries": 2,
        "dimensions": 2,
        "withEmbedding": 1,
    }

    store.close()


def test_insert_batch_upserts_and_keeps_fts_in_sync(tmp_path) -> None:
    db_path = tmp_path / "knowledge.db"
    store = KnowledgeStore(db_path)
    store.insert_batch([_entry("architecture:1", question="Original question")])
    store.insert_batch([_entry("architecture:1", question="Updated retrieval question")])

    restored = store.get_entry("architecture:1")
    assert restored is not None
    assert restored.question == "Updated retrieval question"
    assert store.get_stats()["totalEntries"] == 1
    store.close()

    with sqlite3.connect(db_path) as connection:
        updated = connection.execute(
            "SELECT id FROM knowledge_fts WHERE knowledge_fts MATCH ?",
            ("updated",),
        ).fetchall()
        original = connection.execute(
            "SELECT id FROM knowledge_fts WHERE knowledge_fts MATCH ?",
            ("original",),
        ).fetchall()

    assert updated == [("architecture:1",)]
    assert original == []


def test_sample_questions_filters_dimension_and_validates_count(tmp_path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch(
        [
            _entry("architecture:1"),
            _entry("architecture:2"),
            _entry(
                "tools:1",
                dimension="tools",
                dimension_label="工具管理",
            ),
        ]
    )

    sampled = store.sample_questions(dimension="architecture", count=10)

    assert {entry.id for entry in sampled} == {
        "architecture:1",
        "architecture:2",
    }

    with pytest.raises(ValueError, match="count"):
        store.sample_questions(count=0)

    store.close()


@pytest.mark.asyncio
async def test_mock_interview_accepts_store_knowledge_entries(tmp_path) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch([_entry("architecture:1")])

    questions = await _sample_questions(
        store,
        dimension="architecture",
        count=1,
    )

    assert questions[0]["id"] == "architecture:1"
    assert questions[0]["dimensionLabel"] == "架构设计"
    assert questions[0]["expertAnswer"]

    store.close()
