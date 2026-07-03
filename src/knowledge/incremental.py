from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from knowledge.embed import DEFAULT_BATCH_SIZE, generate_embeddings
from knowledge.importer import import_all
from knowledge.store import KnowledgeStore
from knowledge.types import KnowledgeEntry
from query_engine.embedding import EmbeddingProvider


logger = logging.getLogger(__name__)


class IncrementalUpdateStats(TypedDict):
    added: int
    updated: int


async def incremental_update(
    store: KnowledgeStore,
    interview_dir: str | Path,
    *,
    embedding_provider: EmbeddingProvider | None = None,
    strict: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> IncrementalUpdateStats:
    """Insert new entries and update changed entries without rebuilding the DB."""
    entries = import_all(interview_dir, strict=strict)
    needs_embedding: list[KnowledgeEntry] = []
    reuse_embedding: list[KnowledgeEntry] = []
    added = 0
    updated = 0

    for entry in entries:
        existing = store.get_entry(entry.id)

        if existing is None:
            needs_embedding.append(entry)
            added += 1
            continue

        if _stored_content(existing) == _stored_content(entry):
            if existing.embedding is None:
                needs_embedding.append(entry)
                updated += 1
            continue

        updated += 1
        if _embedding_content(existing) != _embedding_content(entry):
            needs_embedding.append(entry)
        elif existing.embedding is None:
            needs_embedding.append(entry)
        else:
            reuse_embedding.append(
                entry.model_copy(update={"embedding": existing.embedding})
            )

    generated: list[KnowledgeEntry] = []
    if needs_embedding:
        generated = await generate_embeddings(
            needs_embedding,
            provider=embedding_provider,
            batch_size=batch_size,
        )

    changed_entries = [*generated, *reuse_embedding]
    if changed_entries:
        store.insert_batch(changed_entries)

    logger.info(
        "Incremental knowledge update complete: %d added, %d updated",
        added,
        updated,
    )
    return IncrementalUpdateStats(added=added, updated=updated)


def _embedding_content(entry: KnowledgeEntry) -> tuple[str, str]:
    return entry.question, entry.expert_answer


def _stored_content(entry: KnowledgeEntry) -> tuple[object, ...]:
    return (
        entry.dimension,
        entry.dimension_label,
        entry.question,
        entry.source,
        entry.novice_answer,
        entry.expert_answer,
        entry.gap_analysis,
        tuple(entry.keywords),
    )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="incremental-knowledge-update",
        description="Incrementally add or update knowledge entries in SQLite.",
    )
    parser.add_argument(
        "--interview-dir",
        type=Path,
        required=True,
        help="Directory containing dimension folders and index.md files.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        required=True,
        help="Existing or new SQLite knowledge database path.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any configured dimension index.md is missing.",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Embedding batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with KnowledgeStore(args.db_path) as store:
        stats = asyncio.run(
            incremental_update(
                store,
                args.interview_dir,
                strict=args.strict,
                batch_size=args.batch_size,
            )
        )
        database_stats = store.get_stats()

    print(
        f"Done: {stats['added']} added, {stats['updated']} updated | "
        f"total={database_stats['totalEntries']} | "
        f"embedded={database_stats['withEmbedding']}"
    )
    return 0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
