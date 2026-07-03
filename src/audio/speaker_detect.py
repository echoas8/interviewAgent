from __future__ import annotations

import json
import re
from statistics import median
from typing import Any

from audio.types import SpeakerRole, SpeakerSegment, TranscriptSegment
from core.messages import Message
from query_engine.engine import QueryParams


_EXPLICIT_ROLE = re.compile(
    r"^\s*(?P<role>面试官|采访者|interviewer|候选人|应聘者|candidate)\s*[:：]",
    re.IGNORECASE,
)
_QUESTION_START_CUES = (
    "请介绍",
    "请谈",
    "谈谈",
    "说说",
    "为什么",
    "怎么",
    "如何",
    "什么",
    "哪些",
    "哪个",
    "能否",
    "是否",
    "你能",
    "你会",
    "你认为",
    "你觉得",
    "请你",
)
_ANSWER_START_CUES = (
    "我",
    "我们",
    "当时",
    "首先",
    "其次",
    "然后",
    "因为",
    "我的",
    "这个项目",
    "该项目",
)
_ANSWER_CUES = ("我负责", "我使用", "我采用", "我的职责", "我的方案")
_VALID_ROLES = {"interviewer", "candidate"}


class SpeakerDetector:
    """Text-based role labeling with an optional LLM fallback.

    This is not acoustic diarization. Explicit/source labels are trusted first;
    textual and duration cues only label sufficiently clear segments. Ambiguous
    segments remain unknown so callers may resolve them with surrounding context.
    """

    def detect(self, segments: list[TranscriptSegment]) -> list[SpeakerSegment]:
        if not segments:
            return []

        # A provider without real timestamps commonly returns the whole transcript
        # as one segment. Do not invent turns inside it, but still honor real labels.
        if len(segments) == 1:
            segment = segments[0]
            trusted_role = _trusted_role(segment)
            return [self._convert(segment, trusted_role)]

        typical_duration = _median_positive_duration(segments)
        roles = [
            _role_from_evidence(segment, typical_duration)
            for segment in segments
        ]

        # A clear interviewer turn followed by a non-question is normally the
        # beginning of an answer. Further answer fragments stay unknown unless
        # they have their own evidence; the LLM fallback can resolve those safely.
        for index, role in enumerate(roles):
            if role != "unknown" or index == 0:
                continue
            if roles[index - 1] == "interviewer" and not _looks_like_question(
                segments[index].text
            ):
                roles[index] = "candidate"

        return [
            self._convert(segment, role)
            for segment, role in zip(segments, roles, strict=True)
        ]

    async def resolve_unknown_with_llm(
        self,
        segments: list[SpeakerSegment],
        query_engine: Any,
    ) -> list[SpeakerSegment]:
        """Resolve only unknown roles; return heuristic output on LLM failure."""
        uncertain_indexes = [
            index for index, segment in enumerate(segments)
            if segment.speaker == "unknown"
        ]
        if not uncertain_indexes:
            return segments

        transcript = "\n".join(
            f"[{index}] {segment.speaker}: {segment.text.strip()}"
            for index, segment in enumerate(segments)
        )
        prompt = f"""
以下是按时间顺序排列的面试转写片段。interviewer/candidate 是规则已经确定的角色，
unknown 才需要判断。请利用完整上下文判断 unknown 是面试官还是候选人。

转写：
{transcript}

只输出 JSON 数组，不要输出 Markdown。每项格式为：
{{"index": 片段编号, "speaker": "interviewer" 或 "candidate"}}
只返回这些编号：{uncertain_indexes}
""".strip()

        try:
            response = await query_engine.query(
                QueryParams(
                    task="split_qa",
                    messages=[Message(role="user", content=prompt)],
                    system_prompt=(
                        "你是面试转写的角色分类器。面试官负责提问和追问，"
                        "候选人负责回答和解释。必须保持编号并只输出 JSON。"
                    ),
                    temperature=0,
                    use_cache=True,
                )
            )
            labels = _parse_llm_labels(response.content or "", uncertain_indexes)
        except Exception:
            return segments

        return [
            SpeakerSegment(
                speaker=labels.get(index, segment.speaker),
                start=segment.start,
                end=segment.end,
                text=segment.text,
            )
            for index, segment in enumerate(segments)
        ]

    def labeled_transcript(self, segments: list[SpeakerSegment]) -> str:
        if not any(segment.speaker != "unknown" for segment in segments):
            return "\n".join(segment.text.strip() for segment in segments if segment.text.strip())

        labels = {
            "interviewer": "面试官",
            "candidate": "候选人",
            "unknown": "未知说话人",
        }
        return "\n".join(
            f"{labels[segment.speaker]}：{_strip_explicit_role(segment.text)}"
            for segment in segments
            if segment.text.strip()
        )

    @staticmethod
    def _convert(segment: TranscriptSegment, role: SpeakerRole) -> SpeakerSegment:
        return SpeakerSegment(
            speaker=role,
            start=segment.start,
            end=segment.end,
            text=segment.text,
        )


def _trusted_role(segment: TranscriptSegment) -> SpeakerRole:
    if segment.speaker in _VALID_ROLES:
        return segment.speaker
    return _explicit_role(segment.text)


def _role_from_evidence(
    segment: TranscriptSegment,
    typical_duration: float | None,
) -> SpeakerRole:
    trusted_role = _trusted_role(segment)
    if trusted_role != "unknown":
        return trusted_role

    text = segment.text.strip()
    interviewer_score = 0.0
    candidate_score = 0.0

    if text.endswith(("?", "？")):
        interviewer_score += 3
    if _starts_with_any(text, _QUESTION_START_CUES):
        interviewer_score += 2
    if re.search(r"(?:吗|么|呢)[？?。！!]*$", text):
        interviewer_score += 2

    if _starts_with_any(text, _ANSWER_START_CUES):
        candidate_score += 2
    if any(cue in text for cue in _ANSWER_CUES):
        candidate_score += 2

    duration = max(0, segment.end - segment.start)
    if typical_duration and duration:
        if duration < typical_duration * 0.45:
            interviewer_score += 0.5
        elif duration > typical_duration * 1.8:
            candidate_score += 0.5

    difference = interviewer_score - candidate_score
    if difference >= 2:
        return "interviewer"
    if difference <= -2:
        return "candidate"
    return "unknown"


def _median_positive_duration(segments: list[TranscriptSegment]) -> float | None:
    durations = [
        segment.end - segment.start
        for segment in segments
        if segment.end > segment.start
    ]
    return float(median(durations)) if durations else None


def _starts_with_any(text: str, cues: tuple[str, ...]) -> bool:
    normalized = text.lstrip("，,。.!！？? ")
    return normalized.startswith(cues)


def _explicit_role(text: str) -> SpeakerRole:
    match = _EXPLICIT_ROLE.match(text)
    if match is None:
        return "unknown"
    role = match.group("role").casefold()
    if role in {"面试官", "采访者", "interviewer"}:
        return "interviewer"
    return "candidate"


def _looks_like_question(text: str) -> bool:
    stripped = text.strip()
    return (
        stripped.endswith(("?", "？"))
        or _starts_with_any(stripped, _QUESTION_START_CUES)
        or re.search(r"(?:吗|么|呢)[？?。！!]*$", stripped) is not None
    )


def _parse_llm_labels(
    content: str,
    uncertain_indexes: list[int],
) -> dict[int, SpeakerRole]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if match is None:
            return {}
        payload = json.loads(match.group(0))

    if isinstance(payload, dict):
        payload = payload.get("labels", [])
    if not isinstance(payload, list):
        return {}

    allowed_indexes = set(uncertain_indexes)
    labels: dict[int, SpeakerRole] = {}
    for position, item in enumerate(payload):
        if isinstance(item, str):
            index = uncertain_indexes[position] if position < len(uncertain_indexes) else -1
            speaker = item.casefold()
        elif isinstance(item, dict):
            raw_index = item.get("index")
            index = raw_index if isinstance(raw_index, int) else -1
            speaker = str(item.get("speaker", "")).casefold()
        else:
            continue

        if index in allowed_indexes and speaker in _VALID_ROLES:
            labels[index] = speaker  # type: ignore[assignment]
    return labels


def _strip_explicit_role(text: str) -> str:
    return _EXPLICIT_ROLE.sub("", text, count=1).strip()
