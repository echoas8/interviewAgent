from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypedDict

from audio.config import AudioConfig, AudioConfigPatch

if TYPE_CHECKING:
    from context.manager import ContextManager
    from core.messages import Message
    from tools.analyze_content import ContentDiagnosis
    from tools.analyze_speech import SpeechDiagnosis
    from tools.split_qa import QaPair


SessionStatus: TypeAlias = Literal[
    "created",
    "processing",
    "paused",
    "completed",
    "failed",
]
SessionInputType: TypeAlias = Literal["transcript", "audio"]


class SessionInput(TypedDict):
    type: SessionInputType
    content: str


class SessionConfig(TypedDict):
    model: str
    temperature: float
    max_budget: float
    prefer_skills: bool
    audio: AudioConfig


class SessionConfigPatch(TypedDict, total=False):
    model: str
    temperature: float
    max_budget: float
    prefer_skills: bool
    audio: AudioConfigPatch


class SessionProgress(TypedDict):
    total: int
    done: int
    current: int
    phase: str


class SessionState(TypedDict, total=False):
    """Built-in session state fields.

    A session state is still a normal dict, so skills may add arbitrary keys at
    runtime. This TypedDict describes the fields shared by the built-in skills.
    """

    mode: str
    questions: list[dict[str, Any]]
    answers: list[dict[str, Any]]
    diagnoses: list[dict[str, Any]]
    qa_pairs: list[QaPair]
    content_diagnoses: list[ContentDiagnosis]
    speech_diagnoses: list[SpeechDiagnosis]
    currentIndex: int
    skipped: list[int]
    report: dict[str, Any]
    latest_report: dict[str, Any]
    latestReport: dict[str, Any]


class Session(TypedDict):
    id: str
    status: SessionStatus
    input_type: SessionInputType
    input_content: str
    config: SessionConfig
    progress: SessionProgress
    state: SessionState
    created_at: str
    updated_at: str
    abort_controller: asyncio.Event
    context_manager: ContextManager


class SessionCheckpoint(TypedDict):
    id: str
    session_id: str
    progress: SessionProgress
    state: SessionState
    messages: list[Message]
    created_at: str


class SessionSummary(TypedDict):
    id: str
    status: SessionStatus
    input_type: SessionInputType
    progress: SessionProgress
    created_at: str
    updated_at: str
