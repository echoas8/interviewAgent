# src/interview_diagnosis_agent/knowledge/importer.py

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from knowledge.types import KnowledgeEntry


@dataclass(frozen=True)
class DimensionConfig:
    dir: str
    id: str
    label: str


DIMENSIONS: tuple[DimensionConfig, ...] = (
    DimensionConfig(
        dir="01-architecture-design",
        id="architecture-design",
        label="架构选型",
    ),
    DimensionConfig(
        dir="02-tool-management",
        id="tool-management",
        label="工具管理",
    ),
    DimensionConfig(
        dir="03-fault-tolerance",
        id="fault-tolerance",
        label="容错与兜底",
    ),
    DimensionConfig(
        dir="04-memory-context",
        id="memory-context",
        label="记忆与上下文",
    ),
    DimensionConfig(
        dir="05-eval-and-vision",
        id="eval-and-vision",
        label="评估与愿景",
    ),
    DimensionConfig(
        dir="06-multi-agent-collab",
        id="multi-agent-collab",
        label="多Agent协作",
    ),
    DimensionConfig(
        dir="07-engineering-pitfalls",
        id="engineering-pitfalls",
        label="工程踩坑",
    ),
    DimensionConfig(
        dir="08-prompt-engineering",
        id="prompt-engineering",
        label="Prompt工程",
    ),
    DimensionConfig(
        dir="09-rag-retrieval",
        id="rag-retrieval",
        label="RAG检索",
    ),
    DimensionConfig(
        dir="10-training-and-data",
        id="training-and-data",
        label="训练与数据",
    ),
    DimensionConfig(
        dir="11-ai-code-testing",
        id="ai-code-testing",
        label="AI代码测试",
    ),
    DimensionConfig(
        dir="12-business-ai-engineering",
        id="business-ai-engineering",
        label="业务AI工程",
    ),
    DimensionConfig(
        dir="13-project-deep-dive",
        id="project-deep-dive",
        label="项目深挖",
    ),
    DimensionConfig(
        dir="15-agent-concepts",
        id="agent-concepts",
        label="Agent概念",
    ),
)


QUESTION_HEADING_RE = re.compile(
    r"^\s*#{2,3}\s*Q(?:\d+)?\s*[：:]\s*(?P<question>.+?)\s*$",
    flags=re.IGNORECASE | re.MULTILINE
)

SOURCE_RE = re.compile(
    r"^\s*>\s*来源\s*[：:]\s*(?P<source>.+?)\s*$",
    flags=re.MULTILINE,
)

FIELD_MARKER_RE = re.compile(
    r"^\s*\*\*(?P<label>新手答|高手答|差距在哪|差距分析|考察点|关键差距)\*\*\s*[：:]?\s*(?P<rest>.*)$"
)

HORIZONTAL_RULE_RE = re.compile(r"^\s*-{3,}\s*$")


FIELD_ALIASES: dict[str, str] = {
    "新手答": "novice",
    "高手答": "expert",
    "差距在哪": "gap",
    "差距分析": "gap",
    "考察点": "gap",
    "关键差距": "gap",
}


TECH_TERM_RE = re.compile(
    r"\b("
    r"ReAct|LangGraph|RAG|CoT|ToT|Agent|Tool|MCP|"
    r"embedding|vector|prompt|token|LLM|fine-?tune|RLHF|"
    r"hallucination|context|memory|planning|reflection|"
    r"retrieval|rerank|function calling|tool calling|workflow|"
    r"orchestration|fallback|guardrail|evaluation|eval|"
    r"benchmark|dataset|chunk|index|router|executor"
    r")\b",
    flags=re.IGNORECASE,
)


CHINESE_KEYWORDS = (
    "架构",
    "选型",
    "工具",
    "工具调用",
    "记忆",
    "上下文",
    "长期记忆",
    "短期记忆",
    "检索",
    "召回",
    "重排",
    "向量",
    "嵌入",
    "规划",
    "反思",
    "容错",
    "兜底",
    "降级",
    "评估",
    "幻觉",
    "多Agent",
    "协作",
    "工程化",
    "提示词",
    "微调",
    "训练",
    "数据",
    "测试",
    "代码生成",
    "业务落地",
)


def import_all(
    interview_dir: str | Path,
    *,
    strict: bool = False,
) -> list[KnowledgeEntry]:
    """
    从 interviewDir 下的各维度 index.md 导入知识条目。

    strict=False:
        文件不存在时跳过，适合开发阶段。

    strict=True:
        文件不存在时抛 FileNotFoundError，适合 CI 或正式导入。
    """
    root = Path(interview_dir)
    entries: list[KnowledgeEntry] = []

    for dimension in DIMENSIONS:
        file_path = root / dimension.dir / "index.md"

        if not file_path.exists():
            if strict:
                raise FileNotFoundError(f"Knowledge file not found: {file_path}")
            continue

        content = file_path.read_text(encoding="utf-8")
        entries.extend(parse_markdown(content, dimension))

    return entries


def parse_markdown(
    content: str,
    dimension: DimensionConfig,
) -> list[KnowledgeEntry]:
    entries: list[KnowledgeEntry] = []

    sections = split_question_sections(content)
    index = 0

    for section in sections:
        if not QUESTION_HEADING_RE.search(section):
            continue

        index += 1
        entry = parse_question(section, dimension, index)

        if entry is not None:
            entries.append(entry)

    return entries


def split_question_sections(content: str) -> list[str]:
    """
    按 ## Q: / ### Q: 分割。

    这里不用简单 re.split，因为高手答里可能有代码块。
    如果代码块中出现 '## Q:'，不应该被误判为新题。
    """
    lines = content.splitlines(keepends=True)

    sections: list[list[str]] = []
    current: list[str] = []
    in_fence = False

    for line in lines:
        if is_fence_line(line):
            in_fence = not in_fence

        is_question_heading = (
            not in_fence
            and QUESTION_HEADING_RE.match(line) is not None
        )

        if is_question_heading:
            if current:
                sections.append(current)
            current = [line]
            continue

        if current:
            current.append(line)

    if current:
        sections.append(current)

    return ["".join(section).strip() for section in sections if "".join(section).strip()]


def parse_question(
    section: str,
    dimension: DimensionConfig,
    index: int,
) -> KnowledgeEntry | None:
    question_match = QUESTION_HEADING_RE.search(section)

    if question_match is None:
        return None

    question = question_match.group("question").strip()

    source_match = SOURCE_RE.search(section)
    source = source_match.group("source").strip() if source_match else None

    fields = extract_marked_fields(section)

    novice_answer = strip_wrapping_quotes(fields.get("novice", "")).strip()
    expert_answer = fields.get("expert", "").strip()
    gap_analysis = fields.get("gap", "").strip()

    if not expert_answer:
        return None

    keywords = extract_keywords(f"{question} {expert_answer}")

    return KnowledgeEntry(
        id=f"{dimension.id}:{index}",
        dimension=dimension.id,
        dimensionLabel=dimension.label,
        question=question,
        source=source,
        noviceAnswer=novice_answer,
        expertAnswer=expert_answer,
        gapAnalysis=gap_analysis,
        keywords=keywords,
    )


def extract_marked_fields(section: str) -> dict[str, str]:
    """
    提取 **新手答**、**高手答**、**差距在哪/考察点/关键差距**。

    特性：
    - 支持 marker 后同一行有内容；
    - 支持 marker 后多行内容；
    - 高手答内部允许代码块、列表、多级标题；
    - 只有遇到下一个受支持 marker 才结束当前字段；
    - 代码块内出现 marker 不会被识别。
    """
    fields: dict[str, list[str]] = {}

    current_key: str | None = None
    in_fence = False

    for raw_line in section.splitlines():
        line = raw_line.rstrip("\n")

        if is_fence_line(line):
            if current_key is not None:
                fields.setdefault(current_key, []).append(line)
            in_fence = not in_fence
            continue

        if not in_fence:
            marker_match = FIELD_MARKER_RE.match(line)

            if marker_match:
                label = marker_match.group("label")
                key = FIELD_ALIASES[label]
                rest = marker_match.group("rest").strip()

                current_key = key
                fields.setdefault(current_key, [])

                if rest:
                    fields[current_key].append(rest)

                continue

            if HORIZONTAL_RULE_RE.match(line):
                current_key = None
                continue

        if current_key is not None:
            fields.setdefault(current_key, []).append(line)

    return {
        key: clean_field_value("\n".join(lines))
        for key, lines in fields.items()
    }


def clean_field_value(value: str) -> str:
    value = value.strip()

    # 去掉字段末尾常见分隔线。
    value = re.sub(r"\n\s*-{3,}\s*$", "", value).strip()

    return value


def strip_wrapping_quotes(value: str) -> str:
    value = value.strip()

    quote_pairs = (
        ('"""', '"""'),
        ("'''", "'''"),
        ("“", "”"),
        ("「", "」"),
        ("『", "』"),
        ('"', '"'),
        ("'", "'"),
    )

    for left, right in quote_pairs:
        if value.startswith(left) and value.endswith(right) and len(value) >= len(left) + len(right):
            return value[len(left):-len(right)].strip()

    return value


def extract_keywords(text: str) -> list[str]:
    keywords: list[str] = []

    for match in TECH_TERM_RE.finditer(text):
        keywords.append(normalize_keyword(match.group(0)))

    for keyword in CHINESE_KEYWORDS:
        if keyword in text:
            keywords.append(keyword)

    return unique_preserve_order(
        keyword
        for keyword in keywords
        if keyword
    )


def normalize_keyword(keyword: str) -> str:
    keyword = " ".join(keyword.strip().split())

    # 中文关键词保留原样；英文术语统一小写。
    if re.search(r"[\u4e00-\u9fff]", keyword):
        return keyword

    return keyword.lower()


def unique_preserve_order(items: object) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []

    for item in items:
        value = str(item).strip()

        if not value:
            continue

        key = value.lower()

        if key in seen:
            continue

        seen.add(key)
        result.append(value)

    return result


def is_fence_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("```") or stripped.startswith("~~~")