from __future__ import annotations

from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field


MemoryType: TypeAlias = Literal[
    "user_profile",
    "diagnosis_summary",
    "weak_point",
    "preference",
]


class MemoryEntry(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    type: MemoryType
    key: str
    value: Any
    confidence: float = Field(ge=0, le=1)
    created_at: str = Field(alias="createdAt")
    updated_at: str = Field(alias="updatedAt")
    expires_at: str | None = Field(default=None, alias="expiresAt")
    access_count: int = Field(default=0, alias="accessCount", ge=0)


class ScoreHistoryItem(BaseModel):
    date: str
    score: int = Field(ge=0, le=100)


class UserProfile(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    target_role: str | None = Field(default=None, alias="targetRole")
    tech_stack: list[str] | None = Field(default=None, alias="techStack")
    experience: str | None = None
    weak_dimensions: list[str] | None = Field(default=None, alias="weakDimensions")
    strong_dimensions: list[str] | None = Field(default=None, alias="strongDimensions")
    last_diagnosis_score: int | None = Field(
        default=None,
        alias="lastDiagnosisScore",
        ge=0,
        le=100,
    )
    total_diagnoses: int | None = Field(
        default=None,
        alias="totalDiagnoses",
        ge=0,
    )
    score_history: list[ScoreHistoryItem] | None = Field(
        default=None,
        alias="scoreHistory",
    )


class RetrievedMemories(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    profile: UserProfile
    weak_points: list[MemoryEntry] = Field(alias="weakPoints")
    history: list[MemoryEntry]


class MemoryStats(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    total: int = Field(ge=0)
    by_type: dict[str, int] = Field(alias="byType")
