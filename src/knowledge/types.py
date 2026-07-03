# src/interview_diagnosis_agent/knowledge/types.py

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


MatchType = Literal["fts", "embedding", "both"]


class KnowledgeEntry(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    dimension: str
    dimension_label: str = Field(alias="dimensionLabel")
    question: str
    source: str | None = None

    novice_answer: str = Field(alias="noviceAnswer")
    expert_answer: str = Field(alias="expertAnswer")
    gap_analysis: str = Field(alias="gapAnalysis")

    keywords: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None

    @property
    def text_for_embedding(self) -> str:
        return f"{self.question}\n\n{self.expert_answer}"

    @property
    def text_for_fts(self) -> str:
        parts = [
            self.question,
            self.expert_answer,
            self.novice_answer,
            self.gap_analysis,
            " ".join(self.keywords),
            self.source or "",
            self.dimension_label,
        ]
        return "\n".join(part for part in parts if part.strip())

    def to_tool_result(self, *, similarity: float) -> dict:
        return {
            "question": self.question,
            "noviceAnswer": self.novice_answer,
            "expertAnswer": self.expert_answer,
            "gap": self.gap_analysis,
            "dimension": self.dimension,
            "similarity": similarity,
        }


class SearchOptions(BaseModel):
    dimension: str | None = None
    limit: int = Field(default=3, ge=1, le=50)
    threshold: float | None = Field(default=0.5, ge=0, le=1)


class SearchResult(KnowledgeEntry):
    similarity: float = Field(ge=0, le=1)
    match_type: MatchType = Field(alias="matchType")
    fts_score: float | None = Field(default=None, alias="ftsScore", ge=0, le=1)
    embedding_score: float | None = Field(
        default=None,
        alias="embeddingScore",
        ge=-1,
        le=1,
    )

    def to_tool_result(self) -> dict:
        return {
            "question": self.question,
            "noviceAnswer": self.novice_answer,
            "expertAnswer": self.expert_answer,
            "gap": self.gap_analysis,
            "dimension": self.dimension,
            "dimensionLabel": self.dimension_label,
            "similarity": self.similarity,
        }


def make_entry_id(
    *,
    dimension: str,
    index: int,
) -> str:
    return f"{dimension}:{index}"
