from __future__ import annotations

from pathlib import Path

import pytest

import knowledge.cli as cli
from knowledge.store import KnowledgeStore
from knowledge.types import KnowledgeEntry


def _entry() -> KnowledgeEntry:
    return KnowledgeEntry(
        id="architecture:1",
        dimension="architecture",
        dimensionLabel="架构设计",
        question="如何设计可靠的 Agent？",
        source=None,
        noviceAnswer="直接调用模型。",
        expertAnswer="使用状态机、重试和可观测性。",
        gapAnalysis="缺少工程化设计。",
        keywords=["Agent", "状态机"],
    )


@pytest.mark.asyncio
async def test_build_knowledge_base_runs_all_three_steps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source_entry = _entry()
    calls: dict[str, object] = {}

    def fake_import_all(interview_dir: Path, *, strict: bool):
        calls["interview_dir"] = interview_dir
        calls["strict"] = strict
        return [source_entry]

    async def fake_generate_embeddings(entries, *, batch_size: int):
        calls["entries"] = entries
        calls["batch_size"] = batch_size
        return [
            entry.model_copy(update={"embedding": [0.25, -0.5]})
            for entry in entries
        ]

    monkeypatch.setattr(cli, "import_all", fake_import_all)
    monkeypatch.setattr(cli, "generate_embeddings", fake_generate_embeddings)

    interview_dir = tmp_path / "interview"
    db_path = tmp_path / "data" / "knowledge.db"
    stats = await cli.build_knowledge_base(
        interview_dir,
        db_path,
        strict=True,
        batch_size=8,
    )

    assert calls == {
        "interview_dir": interview_dir,
        "strict": True,
        "entries": [source_entry],
        "batch_size": 8,
    }
    assert stats == {
        "totalEntries": 1,
        "dimensions": 1,
        "withEmbedding": 1,
    }

    with KnowledgeStore(db_path) as store:
        restored = store.get_entry(source_entry.id)

    assert restored is not None
    assert restored.embedding == pytest.approx([0.25, -0.5])

    output = capsys.readouterr().out
    assert "Step 1/3" in output
    assert "Step 2/3" in output
    assert "Step 3/3" in output
    assert "Total entries: 1" in output


def test_main_parses_cli_arguments_and_uses_environment_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {}

    async def fake_build(
        interview_dir: Path,
        db_path: Path,
        *,
        strict: bool,
        batch_size: int,
    ):
        calls.update(
            interview_dir=interview_dir,
            db_path=db_path,
            strict=strict,
            batch_size=batch_size,
        )
        return {
            "totalEntries": 0,
            "dimensions": 0,
            "withEmbedding": 0,
        }

    monkeypatch.setenv("GITEE_AI_API_KEY", "test-key")
    monkeypatch.setattr(cli, "build_knowledge_base", fake_build)

    interview_dir = tmp_path / "interview"
    db_path = tmp_path / "knowledge.db"
    exit_code = cli.main(
        [
            "--interview-dir",
            str(interview_dir),
            "--db-path",
            str(db_path),
            "--strict",
            "--batch-size",
            "16",
        ]
    )

    assert exit_code == 0
    assert calls == {
        "interview_dir": interview_dir,
        "db_path": db_path,
        "strict": True,
        "batch_size": 16,
    }


def test_main_requires_gitee_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITEE_AI_API_KEY", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "--interview-dir",
                str(tmp_path / "interview"),
                "--db-path",
                str(tmp_path / "knowledge.db"),
            ]
        )

    assert exc_info.value.code == 2
