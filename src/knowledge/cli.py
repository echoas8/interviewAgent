from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from knowledge.embed import DEFAULT_BATCH_SIZE, generate_embeddings
from knowledge.importer import import_all
from knowledge.store import KnowledgeStats, KnowledgeStore


async def build_knowledge_base(
    interview_dir: str | Path,
    db_path: str | Path,
    *,
    strict: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> KnowledgeStats:
    """Parse Markdown, generate embeddings, and persist a complete knowledge DB."""
    interview_path = Path(interview_dir)
    database_path = Path(db_path)

    print("Step 1/3: Parsing Markdown files...")
    entries = import_all(interview_path, strict=strict)
    print(f"  → Parsed {len(entries)} questions")

    print("Step 2/3: Generating embeddings...")
    entries_with_embeddings = await generate_embeddings(
        entries,
        batch_size=batch_size,
    )
    print(f"  → Generated {len(entries_with_embeddings)} embeddings")

    print("Step 3/3: Storing to SQLite...")
    with KnowledgeStore(database_path) as store:
        store.insert_batch(entries_with_embeddings)
        stats = store.get_stats()

    print("\nDone! Knowledge base ready:")
    print(f"  Total entries: {stats['totalEntries']}")
    print(f"  Dimensions: {stats['dimensions']}")
    print(f"  With embedding: {stats['withEmbedding']}")
    print(f"  Database: {database_path.resolve()}")

    return stats


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build-knowledge-base",
        description=(
            "Parse interview Markdown files, generate Gitee embeddings, "
            "and build the SQLite knowledge database."
        ),
    )
    parser.add_argument(
        "--interview-dir",
        type=Path,
        required=True,
        help="Directory containing the dimension folders and index.md files.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        required=True,
        help="Destination SQLite database path.",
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
        help=f"Embedding request batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if not os.getenv("GITEE_AI_API_KEY"):
        parser.error("GITEE_AI_API_KEY must be set before building embeddings")

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        asyncio.run(
            build_knowledge_base(
                args.interview_dir,
                args.db_path,
                strict=args.strict,
                batch_size=args.batch_size,
            )
        )
    except KeyboardInterrupt:
        print("\nBuild cancelled.")
        return 130

    return 0


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
