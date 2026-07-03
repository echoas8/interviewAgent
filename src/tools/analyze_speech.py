
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from audio.config import (
    DEFAULT_FILLER_WORDS,
    DEFAULT_IDEAL_WPM_MAX,
    DEFAULT_IDEAL_WPM_MIN,
    DEFAULT_LONG_PAUSE_THRESHOLD_MS,
)
from tools.base import BaseTool
from tools.types import ToolContext, ToolResult


TimeUnit = Literal["auto", "ms", "s"]


class TimestampSegment(BaseModel):
    start: float
    end: float
    text: str


class IdealWpmRange(BaseModel):
    min: int = Field(default=DEFAULT_IDEAL_WPM_MIN, ge=30, le=600)
    max: int = Field(default=DEFAULT_IDEAL_WPM_MAX, ge=30, le=600)

    @model_validator(mode="after")
    def validate_range(self) -> IdealWpmRange:
        if self.min >= self.max:
            raise ValueError("idealWpm.min must be less than idealWpm.max")
        return self


class SpeechInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    audio_segment_path: str | None = Field(
        default=None,
        alias="audioSegmentPath",
        description="音频片段文件路径",
    )
    transcript: str = Field(
        min_length=1,
        description="该片段的转写文本",
    )
    timestamps: list[TimestampSegment] = Field(
        min_length=1,
        description="带时间戳的逐句转写",
    )
    time_unit: TimeUnit = Field(
        default="auto",
        alias="timeUnit",
        description="timestamps 的时间单位。auto=自动判断，ms=毫秒，s=秒",
    )
    filler_words: list[str] = Field(
        default_factory=lambda: list(DEFAULT_FILLER_WORDS),
        alias="fillerWords",
    )
    long_pause_threshold_ms: int = Field(
        default=DEFAULT_LONG_PAUSE_THRESHOLD_MS,
        alias="longPauseThresholdMs",
        ge=100,
        le=30_000,
    )
    ideal_wpm: IdealWpmRange = Field(
        default_factory=IdealWpmRange,
        alias="idealWpm",
    )

    @field_validator("filler_words")
    @classmethod
    def validate_filler_words(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for value in values:
            word = value.strip()
            if not word:
                raise ValueError("fillerWords must not contain empty strings")
            if word not in cleaned:
                cleaned.append(word)
        return cleaned


class FluencyMetric(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    score: int = Field(ge=0, le=100)
    words_per_minute: int = Field(alias="wordsPerMinute")
    detail: str


class PaceMetric(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    score: int = Field(ge=0, le=100)
    avg_pause_ms: int = Field(alias="avgPauseMs")
    detail: str


class ConfidenceMetric(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    score: int = Field(ge=0, le=100)
    filler_count: int = Field(alias="fillerCount")
    detail: str


class RhythmMetric(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    score: int = Field(ge=0, le=100)
    long_pauses: int = Field(alias="longPauses")
    detail: str


class SpeechMetrics(BaseModel):
    fluency: FluencyMetric
    pace: PaceMetric
    confidence: ConfidenceMetric
    rhythm: RhythmMetric


class FillerWordHit(BaseModel):
    word: str
    count: int
    timestamps: list[int]


class LongPause(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    start_ms: int = Field(alias="startMs")
    duration_ms: int = Field(alias="durationMs")


class SpeechDiagnosis(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    overall_score: int = Field(alias="overallScore", ge=0, le=100)
    metrics: SpeechMetrics
    filler_words: list[FillerWordHit] = Field(alias="fillerWords")
    long_pauses: list[LongPause] = Field(alias="longPauses")
    suggestion: str


class AnalyzeSpeechTool(BaseTool[SpeechInput, dict[str, Any]]):
    name = "analyze_speech"
    description = (
        "分析面试回答的语音特征：语速、停顿、填充词（嗯/那个/就是）、节奏感。"
        "需要带时间戳的转写结果。"
    )
    input_model = SpeechInput

    async def _execute(
        self,
        input: SpeechInput,
        ctx: ToolContext,
    ) -> ToolResult[dict[str, Any]]:
        transcript = input.transcript.strip()
        timestamps = normalize_timestamps(input.timestamps, input.time_unit)

        if len(timestamps) == 0:
            return ToolResult.input_error("timestamps 不能为空")

        if len(transcript) < 2:
            return ToolResult.input_error("transcript 内容过短，无法分析语音特征")

        total_duration_ms = max(1, timestamps[-1].end - timestamps[0].start)
        total_words = max(1, estimate_word_count(transcript))
        words_per_minute = round((total_words / total_duration_ms) * 60_000)

        filler_words = detect_fillers(
            transcript=transcript,
            timestamps=timestamps,
            patterns=input.filler_words,
        )
        filler_count = sum(item.count for item in filler_words)

        long_pauses = detect_long_pauses(
            timestamps=timestamps,
            threshold_ms=input.long_pause_threshold_ms,
        )

        avg_pause_ms = avg_pause(timestamps)

        fluency_score = calculate_fluency_score(
            words_per_minute=words_per_minute,
            filler_count=filler_count,
            total_words=total_words,
            ideal_min=input.ideal_wpm.min,
            ideal_max=input.ideal_wpm.max,
        )
        pace_score = calculate_pace_score(avg_pause_ms)
        confidence_score = calculate_confidence_score(
            filler_count=filler_count,
            total_words=total_words,
        )
        rhythm_score = calculate_rhythm_score(
            long_pause_count=len(long_pauses),
            total_duration_ms=total_duration_ms,
        )

        overall_score = round(
            fluency_score * 0.30
            + pace_score * 0.20
            + confidence_score * 0.30
            + rhythm_score * 0.20
        )

        diagnosis = SpeechDiagnosis(
            overallScore=overall_score,
            metrics=SpeechMetrics(
                fluency=FluencyMetric(
                    score=fluency_score,
                    wordsPerMinute=words_per_minute,
                    detail=fluency_detail(
                        words_per_minute,
                        filler_count,
                        ideal_min=input.ideal_wpm.min,
                        ideal_max=input.ideal_wpm.max,
                    ),
                ),
                pace=PaceMetric(
                    score=pace_score,
                    avgPauseMs=avg_pause_ms,
                    detail=pace_detail(pace_score, avg_pause_ms),
                ),
                confidence=ConfidenceMetric(
                    score=confidence_score,
                    fillerCount=filler_count,
                    detail=confidence_detail(filler_count, total_words),
                ),
                rhythm=RhythmMetric(
                    score=rhythm_score,
                    longPauses=len(long_pauses),
                    detail=rhythm_detail(
                        len(long_pauses),
                        threshold_ms=input.long_pause_threshold_ms,
                    ),
                ),
            ),
            fillerWords=filler_words,
            longPauses=long_pauses,
            suggestion=generate_speech_suggestion(
                overall_score=overall_score,
                words_per_minute=words_per_minute,
                filler_words=filler_words,
                long_pauses=long_pauses,
                avg_pause_ms=avg_pause_ms,
                ideal_min=input.ideal_wpm.min,
                ideal_max=input.ideal_wpm.max,
            ),
        )

        return ToolResult.ok_result(
            diagnosis.model_dump(by_alias=True)
        )


def normalize_timestamps(
    timestamps: list[TimestampSegment],
    time_unit: TimeUnit,
) -> list[TimestampSegment]:
    if not timestamps:
        return []

    sorted_items = sorted(timestamps, key=lambda item: item.start)

    unit = time_unit
    if unit == "auto":
        unit = infer_time_unit(sorted_items)

    if unit == "ms":
        return sorted_items

    return [
        TimestampSegment(
            start=item.start * 1000,
            end=item.end * 1000,
            text=item.text,
        )
        for item in sorted_items
    ]


def infer_time_unit(timestamps: list[TimestampSegment]) -> Literal["ms", "s"]:
    """
    启发式判断时间单位。

    大多数 STT 输出是秒，例如 12.4。
    如果最后一个 end 小于 3600，基本可判断为秒。
    如果是毫秒，通常会是几万或几十万。
    """
    max_end = max(item.end for item in timestamps)

    if max_end <= 3600:
        return "s"

    return "ms"


def estimate_word_count(text: str) -> int:
    """
    混合中英文粗略词数估算。

    英文按单词计数。
    中文没有分词依赖，这里用 CJK 字符数 / 1.5 近似“词数”。
    """
    english_words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+", text)
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)

    return max(1, len(english_words) + round(len(cjk_chars) / 1.5))


def detect_fillers(
    transcript: str,
    timestamps: list[TimestampSegment],
    patterns: list[str],
) -> list[FillerWordHit]:
    results: list[FillerWordHit] = []

    for word in patterns:
        hits: list[int] = []
        count = 0

        for segment in timestamps:
            occurrences = count_occurrences(segment.text, word)
            if occurrences > 0:
                count += occurrences
                hits.extend([round(segment.start)] * occurrences)

        # 如果 timestamps 分段文本漏掉了填充词，兜底用全文统计。
        if count == 0:
            count = count_occurrences(transcript, word)

        if count > 0:
            results.append(
                FillerWordHit(
                    word=word,
                    count=count,
                    timestamps=hits,
                )
            )

    return results


def count_occurrences(text: str, word: str) -> int:
    if not word.strip():
        return 0

    if re.fullmatch(r"[A-Za-z\s]+", word):
        pattern = r"\b" + re.escape(word.strip()) + r"\b"
        return len(re.findall(pattern, text, flags=re.IGNORECASE))

    return text.count(word)


def detect_long_pauses(
    timestamps: list[TimestampSegment],
    threshold_ms: int,
) -> list[LongPause]:
    pauses: list[LongPause] = []

    for index in range(1, len(timestamps)):
        previous = timestamps[index - 1]
        current = timestamps[index]

        gap = current.start - previous.end

        if gap > threshold_ms:
            pauses.append(
                LongPause(
                    startMs=round(previous.end),
                    durationMs=round(gap),
                )
            )

    return pauses


def avg_pause(timestamps: list[TimestampSegment]) -> int:
    if len(timestamps) < 2:
        return 0

    gaps: list[float] = []

    for index in range(1, len(timestamps)):
        gap = timestamps[index].start - timestamps[index - 1].end
        if gap > 0:
            gaps.append(gap)

    if not gaps:
        return 0

    return round(sum(gaps) / len(gaps))


def calculate_fluency_score(
    *,
    words_per_minute: int,
    filler_count: int,
    total_words: int,
    ideal_min: int = DEFAULT_IDEAL_WPM_MIN,
    ideal_max: int = DEFAULT_IDEAL_WPM_MAX,
) -> int:
    if ideal_min <= words_per_minute <= ideal_max:
        speed_score = 100
    else:
        distance = (
            ideal_min - words_per_minute
            if words_per_minute < ideal_min
            else words_per_minute - ideal_max
        )
        near_tolerance = max(20, round((ideal_max - ideal_min) * 0.25))
        far_tolerance = max(60, round((ideal_max - ideal_min) * 0.75))
        if distance <= near_tolerance:
            speed_score = 85
        elif distance <= far_tolerance:
            speed_score = 70
        else:
            speed_score = 55

    filler_rate = filler_count / max(1, total_words)
    penalty = min(35, round(filler_rate * 300))

    return clamp_score(speed_score - penalty)


def calculate_pace_score(avg_pause_ms: int) -> int:
    if avg_pause_ms <= 300:
        return 90
    if avg_pause_ms <= 800:
        return 100
    if avg_pause_ms <= 1500:
        return 80
    if avg_pause_ms <= 2500:
        return 65
    return 50


def calculate_confidence_score(
    *,
    filler_count: int,
    total_words: int,
) -> int:
    filler_rate = filler_count / max(1, total_words)

    if filler_count == 0:
        return 100

    penalty = round(filler_count * 6 + filler_rate * 200)

    return clamp_score(100 - penalty)


def calculate_rhythm_score(
    *,
    long_pause_count: int,
    total_duration_ms: float,
) -> int:
    minutes = max(total_duration_ms / 60_000, 0.1)
    pauses_per_minute = long_pause_count / minutes

    penalty = round(pauses_per_minute * 18)

    return clamp_score(100 - penalty)


def fluency_detail(
    words_per_minute: int,
    filler_count: int,
    *,
    ideal_min: int = DEFAULT_IDEAL_WPM_MIN,
    ideal_max: int = DEFAULT_IDEAL_WPM_MAX,
) -> str:
    if words_per_minute < ideal_min:
        base = "语速偏慢，可能显得犹豫或组织语言时间过长。"
    elif words_per_minute > ideal_max:
        base = "语速偏快，可能影响面试官理解重点。"
    else:
        base = "语速整体处于较自然区间。"

    if filler_count > 0:
        return f"{base} 检测到 {filler_count} 个填充词，会降低表达流畅度。"

    return base


def pace_detail(score: int, avg_pause_ms: int) -> str:
    if avg_pause_ms == 0:
        return "没有检测到明显句间停顿。"
    if score >= 90:
        return f"平均停顿约 {avg_pause_ms}ms，节奏较自然。"
    if score >= 70:
        return f"平均停顿约 {avg_pause_ms}ms，部分位置停顿略长。"
    return f"平均停顿约 {avg_pause_ms}ms，停顿偏长，容易显得不够熟练。"


def confidence_detail(filler_count: int, total_words: int) -> str:
    if filler_count == 0:
        return "未检测到明显填充词，表达较干净。"

    rate = filler_count / max(1, total_words)

    if rate < 0.03:
        return f"检测到 {filler_count} 个填充词，整体影响较小。"
    if rate < 0.08:
        return f"检测到 {filler_count} 个填充词，表达中有一定犹豫感。"
    return f"检测到 {filler_count} 个填充词，犹豫感较明显，需要刻意减少。"


def rhythm_detail(
    long_pause_count: int,
    *,
    threshold_ms: int = DEFAULT_LONG_PAUSE_THRESHOLD_MS,
) -> str:
    if long_pause_count == 0:
        threshold_seconds = threshold_ms / 1_000
        return f"没有检测到超过 {threshold_seconds:g} 秒的长停顿，节奏稳定。"
    if long_pause_count <= 2:
        return f"检测到 {long_pause_count} 次长停顿，整体可接受，但可进一步压缩思考间隔。"
    return f"检测到 {long_pause_count} 次长停顿，回答节奏被明显打断。"


def generate_speech_suggestion(
    *,
    overall_score: int,
    words_per_minute: int,
    filler_words: list[FillerWordHit],
    long_pauses: list[LongPause],
    avg_pause_ms: int,
    ideal_min: int = DEFAULT_IDEAL_WPM_MIN,
    ideal_max: int = DEFAULT_IDEAL_WPM_MAX,
) -> str:
    suggestions: list[str] = []

    if words_per_minute < ideal_min:
        suggestions.append("语速偏慢，建议先用 3-5 个关键词搭建回答框架，再展开细节。")
    elif words_per_minute > ideal_max:
        suggestions.append("语速偏快，建议在结论、关键证据和转折处主动放慢。")

    filler_count = sum(item.count for item in filler_words)
    if filler_count > 0:
        top_fillers = sorted(filler_words, key=lambda item: item.count, reverse=True)[:3]
        words = "、".join(item.word for item in top_fillers)
        suggestions.append(f"减少填充词，尤其是：{words}。可以用短暂停顿替代口头禅。")

    if len(long_pauses) > 0:
        suggestions.append("长停顿较明显，建议使用“结论先行 + 分点展开”的结构减少现场组织压力。")

    if avg_pause_ms > 1500:
        suggestions.append("句间停顿偏长，可以提前准备常见问题的回答模板。")

    if not suggestions:
        if overall_score >= 85:
            return "表达节奏较稳定。建议继续保持结论先行，并在关键技术点后补充具体案例。"
        return "整体表达可接受。建议进一步提升回答结构，让重点更清晰。"

    return " ".join(suggestions)


def clamp_score(value: int) -> int:
    return max(0, min(100, round(value)))
