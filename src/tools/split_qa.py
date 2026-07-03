# src//tools/split_qa.py

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.messages import Message
from query_engine.engine import QueryParams
from tools.base import BaseTool
from tools.types import ToolContext, ToolResult


TranscriptFormat = Literal["labeled", "raw", "auto"]


class SplitQaInput(BaseModel):
    transcript: str = Field(description="面试文字稿全文")
    format: TranscriptFormat = Field(
        default="auto",
        description="文稿格式。labeled=有角色标签，raw=无标签纯文本，auto=自动检测",
    )


class QaPair(BaseModel):
    index: int
    question: str
    answer: str
    start_offset: int
    end_offset: int


class SplitQaOutput(BaseModel):
    pairs: list[QaPair]
    total_questions: int
    format: Literal["labeled", "raw"]


class SplitQaPairsTool(BaseTool[SplitQaInput, dict[str, Any]]):
    name = "split_qa_pairs"
    description = (
        "从面试文字稿中识别并拆分出问答对。"
        "支持带标签格式（面试官:/候选人:）和无标签的原始对话格式。"
    )
    input_model = SplitQaInput

    async def _execute(
        self,
        input: SplitQaInput,
        ctx: ToolContext,
    ) -> ToolResult[dict[str, Any]]:
        transcript = input.transcript.strip()

        if not transcript or len(transcript) < 50:
            return ToolResult.input_error("文字稿内容过短，无法拆分")

        detected_format = (
            detect_format(transcript)
            if input.format == "auto"
            else input.format
        )

        if detected_format == "labeled":
            pairs = split_labeled(transcript)

            # 有些“带标签”文本可能标签混乱，规则解析失败时兜底 LLM。
            if not pairs:
                if ctx.query_engine is None:
                    return ToolResult.service_error(
                        "无法从带标签文本中解析出 Q&A，且 query_engine 未配置，无法兜底"
                    )
                pairs = await split_with_llm(transcript, ctx)

        else:
            if ctx.query_engine is None:
                return ToolResult.service_error(
                    "raw 格式拆分需要 query_engine 依赖"
                )
            pairs = await split_with_llm(transcript, ctx)

        output = SplitQaOutput(
            pairs=pairs,
            total_questions=len(pairs),
            format=detected_format,
        )

        return ToolResult.ok_result(output.model_dump())


def detect_format(text: str) -> Literal["labeled", "raw"]:
    label_patterns = [
        r"面试官\s*[：:]",
        r"候选人\s*[：:]",
        r"应聘者\s*[：:]",
        r"求职者\s*[：:]",
        r"Q\s*[：:]",
        r"A\s*[：:]",
        r"Question\s*[：:]",
        r"Answer\s*[：:]",
        r"Interviewer\s*[：:]",
        r"Candidate\s*[：:]",
    ]

    matches = sum(
        1
        for pattern in label_patterns
        if re.search(pattern, text, flags=re.IGNORECASE)
    )

    return "labeled" if matches >= 2 else "raw"


_LABEL_RE = re.compile(
    r"(?P<label>"
    r"面试官|候选人|应聘者|求职者|"
    r"Q|A|"
    r"Question|Answer|"
    r"Interviewer|Candidate"
    r")\s*[：:]",
    flags=re.IGNORECASE,
)


QUESTION_LABELS = {
    "面试官",
    "q",
    "question",
    "interviewer",
}

ANSWER_LABELS = {
    "候选人",
    "应聘者",
    "求职者",
    "a",
    "answer",
    "candidate",
}


def split_labeled(text: str) -> list[QaPair]:
    segments = _extract_labeled_segments(text)
    pairs: list[QaPair] = []

    current_question: str | None = None
    current_start_offset: int | None = None

    for segment in segments:
        label = _normalize_label(segment["label"])
        content = segment["content"].strip()

        if not content:
            continue

        if label in QUESTION_LABELS:
            current_question = content
            current_start_offset = segment["start"]
            continue

        if label in ANSWER_LABELS and current_question:
            pair = QaPair(
                index=len(pairs) + 1,
                question=current_question,
                answer=content,
                start_offset=current_start_offset or segment["start"],
                end_offset=segment["end"],
            )
            pairs.append(pair)

            current_question = None
            current_start_offset = None

    return pairs


def _extract_labeled_segments(text: str) -> list[dict[str, Any]]:
    matches = list(_LABEL_RE.finditer(text))

    if not matches:
        return []

    segments: list[dict[str, Any]] = []

    for index, match in enumerate(matches):
        content_start = match.end()
        content_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)

        segments.append(
            {
                "label": match.group("label"),
                "content": text[content_start:content_end],
                "start": match.start(),
                "end": content_end,
            }
        )

    return segments


def _normalize_label(label: str) -> str:
    return label.strip().lower()


async def split_with_llm(
    text: str,
    ctx: ToolContext,
) -> list[QaPair]:
    query_engine = ctx.query_engine

    if query_engine is None:
        raise RuntimeError("query_engine dependency is required")

    response = await query_engine.query(
        QueryParams(
            task="split_qa",
            messages=[
                Message(
                    role="user",
                    content=(
                        "请从以下面试文字稿中识别出所有问答对。\n\n"
                        "要求：\n"
                        "1. 只输出 JSON，不要输出解释。\n"
                        "2. JSON 可以是数组，也可以是 {\"pairs\": [...]}。\n"
                        "3. 每个元素必须包含 question 和 answer 字段。\n"
                        "4. 如果无法确定 offset，可以省略 start_offset 和 end_offset。\n\n"
                        f"文字稿：\n{text[:8000]}"
                    ),
                )
            ],
            system_prompt="你是一个面试稿解析器。只输出 JSON，不加任何解释。",
            temperature=0,
            use_cache=True,
        )
    )

    if not response.content:
        raise RuntimeError("LLM split_qa returned empty content")

    raw_items = _parse_llm_json(response.content)

    pairs: list[QaPair] = []

    for index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue

        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()

        if not question or not answer:
            continue

        pairs.append(
            QaPair(
                index=index + 1,
                question=question,
                answer=answer,
                start_offset=int(item.get("start_offset", 0) or 0),
                end_offset=int(item.get("end_offset", 0) or 0),
            )
        )

    return pairs


def _parse_llm_json(content: str) -> list[Any]:
    cleaned = _strip_json_code_fence(content.strip())

    data = json.loads(cleaned)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        pairs = data.get("pairs") or data.get("items")
        if isinstance(pairs, list):
            return pairs

    raise ValueError("LLM output is not a JSON array or object containing pairs/items")


def _strip_json_code_fence(content: str) -> str:
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)

    return content.strip()