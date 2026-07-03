from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


SpeakerRole = Literal["interviewer", "candidate", "unknown"]


@dataclass(frozen=True)
class TranscriptWord:
    word: str
    start: int
    end: int
    probability: float | None = None


@dataclass(frozen=True)
class TranscriptSegment:
    start: int
    end: int
    text: str
    confidence: float | None = None
    speaker: SpeakerRole | None = None
    id: int | None = None
    seek: int | None = None
    tokens: tuple[int, ...] = ()
    temperature: float | None = None
    compression_ratio: float | None = None
    no_speech_probability: float | None = None
    words: tuple[TranscriptWord, ...] = ()


@dataclass(frozen=True)
class TranscriptResult:
    full_text: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    language: str = "zh"
    duration: int = 0
    has_precise_timestamps: bool = False


@dataclass(frozen=True)
class AudioMetadata:
    path: str
    format: str
    sample_rate: int
    channels: int
    duration: float
    file_size: int


@dataclass(frozen=True)
class SpeakerSegment:
    speaker: SpeakerRole
    start: int
    end: int
    text: str
