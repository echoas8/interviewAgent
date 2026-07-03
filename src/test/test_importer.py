from __future__ import annotations

import re
from pathlib import Path

import pytest

from knowledge import importer
from knowledge.importer import (
    DimensionConfig,
    extract_keywords,
    import_all,
    parse_markdown,
    split_question_sections,
    strip_wrapping_quotes,
)


FULLWIDTH_COLON = "\uff1a"
SOURCE = "\u6765\u6e90"
NOVICE = "\u65b0\u624b\u7b54"
EXPERT = "\u9ad8\u624b\u7b54"
GAP_ANALYSIS = "\u5dee\u8ddd\u5206\u6790"
GAP_WHERE = "\u5dee\u8ddd\u5728\u54ea"
KEY_GAP = "\u5173\u952e\u5dee\u8ddd"
EXAM_POINT = "\u8003\u5bdf\u70b9"


@pytest.fixture
def dimension() -> DimensionConfig:
    return DimensionConfig(
        dir="01-test",
        id="test-dimension",
        label="Test Dimension",
    )


def test_parse_markdown_builds_complete_knowledge_entry(
    dimension: DimensionConfig,
) -> None:
    content = f"""
# Test knowledge base

## Q1{FULLWIDTH_COLON}How to design a reliable RAG Agent?
> {SOURCE}{FULLWIDTH_COLON}Project retrospective

**{NOVICE}**{FULLWIDTH_COLON}\u201cUse vector retrieval directly.\u201d

**{EXPERT}**{FULLWIDTH_COLON}
First apply query rewrite and retrieval, then rerank the results.
Add fallback behavior around Tool calls.

**{GAP_ANALYSIS}**{FULLWIDTH_COLON}\u7f3a\u5c11\u68c0\u7d22\u8bc4\u4f30\u4e0e\u5bb9\u9519\u8bbe\u8ba1\u3002
"""

    entries = parse_markdown(content, dimension)

    assert len(entries) == 1
    entry = entries[0]
    assert entry.id == "test-dimension:1"
    assert entry.dimension == "test-dimension"
    assert entry.dimension_label == "Test Dimension"
    assert entry.question == "How to design a reliable RAG Agent?"
    assert entry.source == "Project retrospective"
    assert entry.novice_answer == "Use vector retrieval directly."
    assert "query rewrite" in entry.expert_answer
    assert entry.gap_analysis == "\u7f3a\u5c11\u68c0\u7d22\u8bc4\u4f30\u4e0e\u5bb9\u9519\u8bbe\u8ba1\u3002"
    assert "rag" in entry.keywords
    assert "agent" in entry.keywords
    assert "retrieval" in entry.keywords
    assert "rerank" in entry.keywords
    assert "tool" in entry.keywords
    assert "fallback" in entry.keywords


def test_code_fence_content_is_not_split_or_parsed_as_field_marker(
    dimension: DimensionConfig,
) -> None:
    content = f"""
## Q{FULLWIDTH_COLON}How should fenced code be handled?

**{EXPERT}**{FULLWIDTH_COLON}
The following is a Markdown example:

```markdown
## Q{FULLWIDTH_COLON}This is not a new question
**{KEY_GAP}**{FULLWIDTH_COLON}This is not a field marker
```

This line still belongs to the expert answer.

**{EXAM_POINT}**{FULLWIDTH_COLON}Recognize fenced code correctly.
"""

    sections = split_question_sections(content)
    entries = parse_markdown(content, dimension)

    assert len(sections) == 1
    assert len(entries) == 1
    assert "This is not a new question" in entries[0].expert_answer
    assert "This is not a field marker" in entries[0].expert_answer
    assert entries[0].gap_analysis == "Recognize fenced code correctly."


def test_parse_markdown_supports_multiple_questions_and_gap_aliases(
    dimension: DimensionConfig,
) -> None:
    content = f"""
## Q1: First question
**{EXPERT}**{FULLWIDTH_COLON}First answer
**{GAP_WHERE}**{FULLWIDTH_COLON}First gap

---

### Q2{FULLWIDTH_COLON}Second question
**{EXPERT}**{FULLWIDTH_COLON}Second answer
**{KEY_GAP}**{FULLWIDTH_COLON}Second gap
"""

    entries = parse_markdown(content, dimension)

    assert [entry.id for entry in entries] == [
        "test-dimension:1",
        "test-dimension:2",
    ]
    assert [entry.question for entry in entries] == [
        "First question",
        "Second question",
    ]
    assert [entry.gap_analysis for entry in entries] == [
        "First gap",
        "Second gap",
    ]


def test_parse_markdown_skips_question_without_expert_answer(
    dimension: DimensionConfig,
) -> None:
    content = f"""
## Q1{FULLWIDTH_COLON}Missing expert answer
**{NOVICE}**{FULLWIDTH_COLON}Only a novice answer
**{GAP_ANALYSIS}**{FULLWIDTH_COLON}A required field is missing

## Q2{FULLWIDTH_COLON}Complete question
**{EXPERT}**{FULLWIDTH_COLON}Complete answer
"""

    entries = parse_markdown(content, dimension)

    assert len(entries) == 1
    # IDs reflect source question positions; skipped entries are not renumbered.
    assert entries[0].id == "test-dimension:2"
    assert entries[0].question == "Complete question"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('"plain quotes"', "plain quotes"),
        ('"""triple quotes"""', "triple quotes"),
        ("\u201cChinese quotes\u201d", "Chinese quotes"),
        ("\u300ccorner quotes\u300d", "corner quotes"),
        ("no wrapping quotes", "no wrapping quotes"),
    ],
)
def test_strip_wrapping_quotes(value: str, expected: str) -> None:
    assert strip_wrapping_quotes(value) == expected


def test_extract_keywords_normalizes_and_deduplicates_keywords() -> None:
    keywords = extract_keywords(
        "RAG rag RETRIEVAL retrieval Tool tool "
        "\u5411\u91cf\u68c0\u7d22\u548c\u5de5\u5177\u8c03\u7528"
    )

    assert keywords.count("rag") == 1
    assert keywords.count("retrieval") == 1
    assert keywords.count("tool") == 1
    assert "\u5de5\u5177" in keywords
    assert "\u5de5\u5177\u8c03\u7528" in keywords
    assert "\u68c0\u7d22" in keywords
    assert "\u5411\u91cf" in keywords


def test_import_all_reads_configured_dimensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dimensions = (
        DimensionConfig("01-first", "first", "First Dimension"),
        DimensionConfig("02-second", "second", "Second Dimension"),
    )
    monkeypatch.setattr(importer, "DIMENSIONS", dimensions)

    _write_index(
        tmp_path,
        "01-first",
        f"## Q{FULLWIDTH_COLON}First question\n"
        f"**{EXPERT}**{FULLWIDTH_COLON}First answer\n",
    )
    _write_index(
        tmp_path,
        "02-second",
        f"## Q{FULLWIDTH_COLON}Second question\n"
        f"**{EXPERT}**{FULLWIDTH_COLON}Second answer\n",
    )

    entries = import_all(tmp_path, strict=True)

    assert [entry.id for entry in entries] == ["first:1", "second:1"]
    assert [entry.dimension_label for entry in entries] == [
        "First Dimension",
        "Second Dimension",
    ]


def test_import_all_skips_missing_file_when_not_strict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        importer,
        "DIMENSIONS",
        (DimensionConfig("missing", "missing", "Missing Dimension"),),
    )

    assert import_all(tmp_path) == []


def test_import_all_raises_for_missing_file_in_strict_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        importer,
        "DIMENSIONS",
        (DimensionConfig("missing", "missing", "Missing Dimension"),),
    )

    expected_path = tmp_path / "missing" / "index.md"
    with pytest.raises(
        FileNotFoundError,
        match=re.escape(f"Knowledge file not found: {expected_path}"),
    ):
        import_all(tmp_path, strict=True)


def _write_index(root: Path, directory: str, content: str) -> None:
    target = root / directory / "index.md"
    target.parent.mkdir(parents=True)
    target.write_text(content, encoding="utf-8")
