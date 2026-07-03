from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from memory.profile import ProfileManager
from memory.store import MemoryStore
from memory.types import MemoryEntry, RetrievedMemories


_TERM_RE = re.compile(r"[A-Za-z0-9_+#.-]+|[\u3400-\u4dbf\u4e00-\u9fff]")


class MemoryRetriever:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.profile_manager = ProfileManager(store)

    def retrieve_for_diagnosis(
        self,
        question: str,
        dimension: str | None = None,
    ) -> RetrievedMemories:
        profile = self.profile_manager.get(increment_access=True)

        candidates = self.store.retrieve(
            memory_type="weak_point",
            key=dimension,
            limit=12,
            min_confidence=0.6,
            increment_access=False,
        )
        weak_points = sorted(
            candidates,
            key=lambda entry: (
                -_relevance(question, entry),
                -entry.confidence,
                entry.id,
            ),
        )[:3]
        if self.store.record_access([entry.id for entry in weak_points]):
            weak_points = [
                entry.model_copy(
                    update={"access_count": entry.access_count + 1}
                )
                for entry in weak_points
            ]

        history = self.store.retrieve(
            memory_type="diagnosis_summary",
            limit=2,
        )

        return RetrievedMemories(
            profile=profile,
            weakPoints=weak_points,
            history=history,
        )

    def format_for_context(self, memories: RetrievedMemories) -> str:
        parts: list[str] = []
        profile_text = self.profile_manager.format_for_context(memories.profile)
        if profile_text:
            parts.append(profile_text)

        weak_lines = [
            line
            for entry in memories.weak_points
            if (line := _format_weak_point(entry))
        ]
        if weak_lines:
            parts.append("近期同维度弱点:\n" + "\n".join(weak_lines))

        history_lines = [
            line
            for entry in memories.history
            if (line := _format_history(entry))
        ]
        if history_lines:
            parts.append("近期诊断:\n" + "\n".join(history_lines))

        return "\n\n".join(parts)


def _relevance(question: str, entry: MemoryEntry) -> float:
    query_terms = _terms(question)
    if not query_terms:
        return 0.0

    value_text = json.dumps(entry.value, ensure_ascii=False)
    memory_terms = _terms(f"{entry.key} {value_text}")
    if not memory_terms:
        return 0.0

    return len(query_terms & memory_terms) / len(query_terms)


def _terms(text: str) -> set[str]:
    return {match.group(0).casefold() for match in _TERM_RE.finditer(text)}


def _format_weak_point(entry: MemoryEntry) -> str:
    if not isinstance(entry.value, Mapping):
        return ""
    description = str(entry.value.get("description", "")).strip()
    if not description:
        return ""
    score = entry.value.get("score")
    suffix = f"（当时得分: {score}）" if isinstance(score, int | float) else ""
    return f"- {description}{suffix}"


def _format_history(entry: MemoryEntry) -> str:
    if not isinstance(entry.value, Mapping):
        return ""
    date = str(entry.value.get("date", "未知日期"))
    score = entry.value.get("overallScore", entry.value.get("overall_score"))
    weaknesses = entry.value.get("topWeaknesses", entry.value.get("top_weaknesses"))

    details: list[str] = []
    if isinstance(score, int | float):
        details.append(f"总分 {score}")
    if isinstance(weaknesses, list) and weaknesses:
        details.append("弱项: " + "、".join(str(item) for item in weaknesses[:3]))
    return f"- {date}: " + ("；".join(details) if details else "已完成诊断")
