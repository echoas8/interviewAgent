from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from memory.store import MemoryStore
from memory.types import ScoreHistoryItem, UserProfile


LOW_SCORE_THRESHOLD = 50
MAX_SCORE_HISTORY = 20
MAX_WEAK_DIMENSIONS = 5


class MemoryTriggers:
    def __init__(
        self,
        store: MemoryStore,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self._clock = clock or (lambda: datetime.now(UTC))

    def after_diagnosis(self, report: Any) -> str:
        summary = _require_mapping(_get_value(report, "summary"), "report.summary")
        overall_score = _required_int(summary, "overallScore", "overall_score")
        total_questions = _required_int(
            summary,
            "totalQuestions",
            "total_questions",
        )
        content_avg = _required_int(summary, "contentAvg", "content_avg")
        speech_avg = _optional_number(summary, "speechAvg", "speech_avg")
        top_weaknesses = _string_list(
            _get_value(summary, "topWeaknesses", "top_weaknesses")
        )

        today = self._clock().astimezone(UTC).date().isoformat()
        profile = self.store.get_profile()
        score_history = list(profile.score_history or [])
        score_history.append(ScoreHistoryItem(date=today, score=overall_score))

        self.store.update_profile(
            {
                "lastDiagnosisScore": overall_score,
                "totalDiagnoses": (profile.total_diagnoses or 0) + 1,
                "scoreHistory": [
                    item.model_dump(mode="json")
                    for item in score_history[-MAX_SCORE_HISTORY:]
                ],
            }
        )

        if top_weaknesses:
            self._update_weak_dimensions(top_weaknesses)

        return self.store.create(
            "diagnosis_summary",
            f"diag-{self._clock().astimezone(UTC).isoformat()}",
            {
                "date": today,
                "totalQuestions": total_questions,
                "overallScore": overall_score,
                "contentAvg": content_avg,
                "speechAvg": speech_avg,
                "topWeaknesses": top_weaknesses[:3],
            },
        )

    def after_single_question(
        self,
        question: str,
        diagnosis: Any,
        dimension: str,
    ) -> str | None:
        score = _required_int(diagnosis, "overallScore", "overall_score")
        if score >= LOW_SCORE_THRESHOLD:
            return None

        key_missing = _string_list(
            _get_value(diagnosis, "keyMissing", "key_missing")
        )
        description = key_missing[0] if key_missing else "回答深度不足"
        existing = self.store.retrieve(
            memory_type="weak_point",
            key=dimension,
            exact_key=True,
            increment_access=False,
        )

        match = next(
            (
                entry
                for entry in existing
                if _same_weakness(entry.value, description)
            ),
            None,
        )
        if match is not None:
            self.store.update(
                match.id,
                match.value,
                boost_confidence=True,
            )
            return match.id

        return self.store.create(
            "weak_point",
            dimension,
            {
                "question": question.strip()[:80],
                "score": score,
                "description": description,
                "dimension": dimension,
            },
        )

    def on_user_info(
        self,
        info: UserProfile | Mapping[str, Any],
    ) -> UserProfile:
        return self.store.update_profile(info)

    def _update_weak_dimensions(self, weaknesses: list[str]) -> None:
        profile = self.store.get_profile()
        current = list(profile.weak_dimensions or [])
        for weakness in weaknesses:
            if weakness not in current:
                current.append(weakness)
        self.store.update_profile(
            {"weakDimensions": current[-MAX_WEAK_DIMENSIONS:]}
        )


def _get_value(value: Any, *names: str) -> Any:
    if isinstance(value, BaseModel):
        value = value.model_dump(by_alias=True, mode="python")
    if isinstance(value, Mapping):
        for name in names:
            if name in value:
                return value[name]
    return None


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if isinstance(value, BaseModel):
        value = value.model_dump(by_alias=True, mode="python")
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _required_int(value: Any, *names: str) -> int:
    raw = _get_value(value, *names)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"{names[0]} must be numeric")
    return int(raw)


def _optional_number(value: Any, *names: str) -> int | float | None:
    raw = _get_value(value, *names)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"{names[0]} must be numeric or null")
    return raw


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _same_weakness(value: Any, description: str) -> bool:
    if not isinstance(value, Mapping):
        return False
    existing = str(value.get("description", "")).strip().casefold()
    target = description.strip().casefold()
    return bool(existing and target and (target in existing or existing in target))
