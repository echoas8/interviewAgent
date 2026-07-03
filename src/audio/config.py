from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypeAlias, TypedDict


AudioLanguage: TypeAlias = Literal["zh", "en"]
SpeakerDetectionMode: TypeAlias = Literal["heuristic", "llm_assisted"]

DEFAULT_FILLER_WORDS = ("嗯", "呃", "额", "那个", "就是")
DEFAULT_LONG_PAUSE_THRESHOLD_MS = 2_000
DEFAULT_IDEAL_WPM_MIN = 110
DEFAULT_IDEAL_WPM_MAX = 190


class WpmRange(TypedDict):
    min: int
    max: int


class WpmRangePatch(TypedDict, total=False):
    min: int
    max: int


class AudioConfig(TypedDict):
    language: AudioLanguage
    denoise: bool
    speaker_detection: SpeakerDetectionMode
    filler_words: list[str]
    long_pause_threshold_ms: int
    ideal_wpm: WpmRange


class AudioConfigPatch(TypedDict, total=False):
    language: AudioLanguage
    denoise: bool
    speaker_detection: SpeakerDetectionMode
    filler_words: list[str]
    long_pause_threshold_ms: int
    ideal_wpm: WpmRangePatch


def default_audio_config() -> AudioConfig:
    return {
        "language": "zh",
        "denoise": False,
        "speaker_detection": "llm_assisted",
        "filler_words": list(DEFAULT_FILLER_WORDS),
        "long_pause_threshold_ms": DEFAULT_LONG_PAUSE_THRESHOLD_MS,
        "ideal_wpm": {
            "min": DEFAULT_IDEAL_WPM_MIN,
            "max": DEFAULT_IDEAL_WPM_MAX,
        },
    }


def resolve_audio_config(value: Mapping[str, Any] | None) -> AudioConfig:
    if value is not None and not isinstance(value, Mapping):
        raise ValueError("audio config must be an object")
    defaults = default_audio_config()
    values = value or {}

    language = values.get("language", defaults["language"])
    if language not in {"zh", "en"}:
        raise ValueError("audio.language must be 'zh' or 'en'")

    denoise = values.get("denoise", defaults["denoise"])
    if not isinstance(denoise, bool):
        raise ValueError("audio.denoise must be a boolean")

    speaker_detection = values.get(
        "speaker_detection",
        defaults["speaker_detection"],
    )
    if speaker_detection not in {"heuristic", "llm_assisted"}:
        raise ValueError(
            "audio.speaker_detection must be 'heuristic' or 'llm_assisted'"
        )

    raw_fillers = values.get("filler_words", defaults["filler_words"])
    if not isinstance(raw_fillers, (list, tuple)):
        raise ValueError("audio.filler_words must be a list of strings")
    filler_words: list[str] = []
    for item in raw_fillers:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("audio.filler_words must contain non-empty strings")
        word = item.strip()
        if word not in filler_words:
            filler_words.append(word)

    threshold = values.get(
        "long_pause_threshold_ms",
        defaults["long_pause_threshold_ms"],
    )
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise ValueError("audio.long_pause_threshold_ms must be an integer")
    if not 100 <= threshold <= 30_000:
        raise ValueError("audio.long_pause_threshold_ms must be between 100 and 30000")

    raw_wpm = values.get("ideal_wpm", defaults["ideal_wpm"])
    if not isinstance(raw_wpm, Mapping):
        raise ValueError("audio.ideal_wpm must be an object")
    minimum = raw_wpm.get("min", defaults["ideal_wpm"]["min"])
    maximum = raw_wpm.get("max", defaults["ideal_wpm"]["max"])
    if any(isinstance(item, bool) or not isinstance(item, int) for item in (minimum, maximum)):
        raise ValueError("audio.ideal_wpm min/max must be integers")
    if not 30 <= minimum < maximum <= 600:
        raise ValueError("audio.ideal_wpm must satisfy 30 <= min < max <= 600")

    return {
        "language": language,
        "denoise": denoise,
        "speaker_detection": speaker_detection,
        "filler_words": filler_words,
        "long_pause_threshold_ms": threshold,
        "ideal_wpm": {"min": minimum, "max": maximum},
    }
