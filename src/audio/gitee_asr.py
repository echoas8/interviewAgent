from __future__ import annotations

import os
import math
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from audio.preprocessor import AudioPreprocessor
from audio.types import TranscriptResult, TranscriptSegment, TranscriptWord


GITEE_ASR_BASE_URL = "https://ai.gitee.com/v1"
DEFAULT_GITEE_ASR_MODEL = "GLM-ASR"


class GiteeASRAdapter:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = GITEE_ASR_BASE_URL,
        default_model: str = DEFAULT_GITEE_ASR_MODEL,
        client: Any | None = None,
        preprocessor: AudioPreprocessor | None = None,
    ) -> None:
        resolved_api_key = api_key or os.getenv("GITEE_AI_API_KEY")
        if client is None and not resolved_api_key:
            raise ValueError("GITEE_AI_API_KEY is required for Gitee ASR")

        self.client = client or AsyncOpenAI(
            api_key=resolved_api_key,
            base_url=base_url,
            default_headers={"X-Failover-Enabled": "true"},
        )
        self.default_model = default_model
        self.preprocessor = preprocessor or AudioPreprocessor()

    async def transcribe(
        self,
        file_path: str | Path,
        *,
        language: str = "zh",
        model: str | None = None,
    ) -> TranscriptResult:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("rb") as audio_file:
            # Only send parameters demonstrated by Gitee. Optional Whisper-only
            # fields such as verbose_json and timestamp_granularities may be rejected.
            response = await self.client.audio.transcriptions.create(
                file=audio_file,
                model=model or self.default_model,
            )

        return self._parse_response(response, path=path, fallback_language=language)

    async def transcribe_long(
        self,
        segment_paths: list[str | Path],
        *,
        language: str = "zh",
        model: str | None = None,
        on_progress: Any | None = None,
    ) -> TranscriptResult:
        all_segments: list[TranscriptSegment] = []
        texts: list[str] = []
        offset = 0
        precise = True

        for index, path in enumerate(segment_paths):
            result = await self.transcribe(path, language=language, model=model)
            texts.append(result.full_text)
            all_segments.extend(_offset_segment(segment, offset) for segment in result.segments)
            offset += result.duration
            precise = precise and result.has_precise_timestamps
            if on_progress is not None:
                on_progress(index + 1, len(segment_paths))

        return TranscriptResult(
            full_text="\n".join(text for text in texts if text).strip(),
            segments=all_segments,
            language=language,
            duration=offset,
            has_precise_timestamps=precise and bool(all_segments),
        )

    def _parse_response(
        self,
        response: Any,
        *,
        path: Path,
        fallback_language: str,
    ) -> TranscriptResult:
        response_text = str(_value(response, "text", "") or "").strip()
        raw_segments = _value(response, "segments", None) or []
        segments: list[TranscriptSegment] = []

        for raw in raw_segments:
            segment = _parse_segment(raw)
            if segment is not None:
                segments.append(segment)

        segment_text = "".join(segment.text for segment in segments).strip()
        text = _select_full_text(response_text, segment_text)

        duration_ms = _duration_ms(response, segments)
        if duration_ms == 0:
            try:
                duration_ms = round(self.preprocessor.probe(path).duration * 1000)
            except Exception:
                duration_ms = 0

        has_precise_timestamps = bool(segments)
        if not segments and text:
            # This is deliberately marked imprecise: it preserves duration/WPM
            # fallback without pretending GLM-ASR returned sentence timestamps.
            segments = [TranscriptSegment(start=0, end=duration_ms, text=text)]

        return TranscriptResult(
            full_text=text,
            segments=segments,
            language=str(_value(response, "language", fallback_language) or fallback_language),
            duration=duration_ms,
            has_precise_timestamps=has_precise_timestamps,
        )

    async def aclose(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            await close()


def _value(value: Any, key: str, default: Any) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _duration_ms(response: Any, segments: list[TranscriptSegment]) -> int:
    response_duration = _value(response, "duration", None)
    if response_duration is not None:
        return _seconds_to_ms(response_duration)
    return segments[-1].end if segments else 0


def _offset_segment(segment: TranscriptSegment, offset: int) -> TranscriptSegment:
    return TranscriptSegment(
        id=segment.id,
        seek=segment.seek,
        start=segment.start + offset,
        end=segment.end + offset,
        text=segment.text,
        confidence=segment.confidence,
        speaker=segment.speaker,
        tokens=segment.tokens,
        temperature=segment.temperature,
        compression_ratio=segment.compression_ratio,
        no_speech_probability=segment.no_speech_probability,
        words=tuple(
            TranscriptWord(
                word=word.word,
                start=word.start + offset,
                end=word.end + offset,
                probability=word.probability,
            )
            for word in segment.words
        ),
    )


def _parse_segment(raw: Any) -> TranscriptSegment | None:
    text = str(_value(raw, "text", "") or "").strip()
    if not text:
        return None

    words = tuple(
        word
        for item in (_value(raw, "words", None) or [])
        if (word := _parse_word(item)) is not None
    )
    avg_logprob = _optional_float(_value(raw, "avg_logprob", None))

    return TranscriptSegment(
        id=_optional_int(_value(raw, "id", None)),
        seek=_optional_int(_value(raw, "seek", None)),
        start=_seconds_to_ms(_value(raw, "start", 0)),
        end=_seconds_to_ms(_value(raw, "end", 0)),
        text=text,
        confidence=_segment_confidence(words, avg_logprob),
        tokens=tuple(
            token
            for item in (_value(raw, "tokens", None) or [])
            if (token := _optional_int(item)) is not None
        ),
        temperature=_optional_float(_value(raw, "temperature", None)),
        compression_ratio=_optional_float(
            _value(raw, "compression_ratio", None)
        ),
        no_speech_probability=_optional_float(
            _value(raw, "no_speech_prob", None)
        ),
        words=words,
    )


def _parse_word(raw: Any) -> TranscriptWord | None:
    word = str(_value(raw, "word", "") or "")
    if not word:
        return None
    return TranscriptWord(
        word=word,
        start=_seconds_to_ms(_value(raw, "start", 0)),
        end=_seconds_to_ms(_value(raw, "end", 0)),
        probability=_probability(_value(raw, "probability", None)),
    )


def _segment_confidence(
    words: tuple[TranscriptWord, ...],
    avg_logprob: float | None,
) -> float | None:
    word_probabilities = [
        word.probability
        for word in words
        if word.probability is not None
    ]
    if word_probabilities:
        return sum(word_probabilities) / len(word_probabilities)
    if avg_logprob is not None:
        return _probability(math.exp(avg_logprob))
    return None


def _select_full_text(response_text: str, segment_text: str) -> str:
    if not response_text:
        return segment_text
    if not segment_text:
        return response_text

    response_normalized = _normalize_for_comparison(response_text)
    segments_normalized = _normalize_for_comparison(segment_text)
    if not response_normalized or not segments_normalized:
        return response_text

    similarity = SequenceMatcher(
        None,
        response_normalized,
        segments_normalized,
        autojunk=False,
    ).ratio()
    # Segments are the source used for timestamps. If the top-level text is an
    # unrelated placeholder or malformed summary, keep text/timestamps coherent.
    return segment_text if similarity < 0.5 else response_text


def _normalize_for_comparison(text: str) -> str:
    return "".join(re.findall(r"[\w\u4e00-\u9fff]", text.casefold()))


def _seconds_to_ms(value: Any) -> int:
    parsed = _optional_float(value)
    if parsed is None:
        return 0
    return max(0, round(parsed * 1000))


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _probability(value: Any) -> float | None:
    parsed = _optional_float(value)
    if parsed is None:
        return None
    return min(1.0, max(0.0, parsed))
