from __future__ import annotations

from pathlib import Path

import pytest

import knowledge.incremental as incremental_module
from knowledge.incremental import incremental_update
from knowledge.store import KnowledgeStore
from knowledge.types import KnowledgeEntry


def _entry(
    entry_id: str,
    *,
    question: str | None = None,
    expert_answer: str | None = None,
    novice_answer: str = "novice",
    embedding: list[float] | None = None,
) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=entry_id,
        dimension="test",
        dimensionLabel="Test",
        question=question or f"question {entry_id}",
        source=None,
        noviceAnswer=novice_answer,
        expertAnswer=expert_answer or f"expert {entry_id}",
        gapAnalysis="gap",
        keywords=["test"],
        embedding=embedding,
    )


@pytest.mark.asyncio
async def test_incremental_update_batches_new_and_embedding_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    store.insert_batch(
        [
            _entry("test:1", embedding=[1.0, 0.0]),
            _entry("test:2", expert_answer="old expert", embedding=[2.0, 0.0]),
            _entry("test:4", novice_answer="old novice", embedding=[4.0, 0.0]),
        ]
    )
    imported = [
        _entry("test:1"),
        _entry("test:2", expert_answer="new expert"),
        _entry("test:3"),
        _entry("test:4", novice_answer="new novice"),
    ]
    generated_ids: list[str] = []

    monkeypatch.setattr(
        incremental_module,
        "import_all",
        lambda interview_dir, strict: imported,
    )

    async def fake_generate(entries, **kwargs):
        generated_ids.extend(entry.id for entry in entries)
        return [
            entry.model_copy(update={"embedding": [9.0, float(index)]})
            for index, entry in enumerate(entries)
        ]

    monkeypatch.setattr(
        incremental_module,
        "generate_embeddings",
        fake_generate,
    )

    stats = await incremental_update(
        store,
        tmp_path / "interview",
        strict=True,
        batch_size=20,
    )

    assert stats == {"added": 1, "updated": 2}
    assert generated_ids == ["test:2", "test:3"]
    assert store.get_stats()["totalEntries"] == 4

    updated_answer = store.get_entry("test:2")
    new_entry = store.get_entry("test:3")
    metadata_only = store.get_entry("test:4")
    assert updated_answer is not None
    assert updated_answer.expert_answer == "new expert"
    assert updated_answer.embedding == pytest.approx([9.0, 0.0])
    assert new_entry is not None
    assert new_entry.embedding == pytest.approx([9.0, 1.0])
    assert metadata_only is not None
    assert metadata_only.novice_answer == "new novice"
    assert metadata_only.embedding == pytest.approx([4.0, 0.0])
    store.close()


@pytest.mark.asyncio
async def test_incremental_update_skips_unchanged_entries_without_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.db")
    stored = _entry("test:1", embedding=[1.0, 0.0])
    store.insert_batch([stored])

    monkeypatch.setattr(
        incremental_module,
        "import_all",
        lambda interview_dir, strict: [stored.model_copy(update={"embedding": None})],
    )

    async def unexpected_generate(*args, **kwargs):
        raise AssertionError("embedding API should not be called")

    monkeypatch.setattr(
        incremental_module,
        "generate_embeddings",
        unexpected_generate,
    )

    stats = await incremental_update(store, tmp_path / "interview")

    assert stats == {"added": 0, "updated": 0}
    store.close()
