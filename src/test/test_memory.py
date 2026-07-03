from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from context import ContextManager
from memory import (
    MemoryRetriever,
    MemoryStore,
    MemoryTriggers,
    ProfileManager,
    UserProfile,
)


def test_memory_store_crud_confidence_and_stats(tmp_path) -> None:
    with MemoryStore(tmp_path / "memory.db") as store:
        memory_id = store.create(
            "weak_point",
            "architecture",
            {"description": "缺少权衡分析"},
        )

        results = store.retrieve(
            memory_type="weak_point",
            key="arch",
            min_confidence=0.5,
        )
        assert [entry.id for entry in results] == [memory_id]
        assert results[0].access_count == 1

        assert store.update(
            memory_id,
            {"description": "缺少成本与延迟权衡"},
            boost_confidence=True,
        )
        updated = store.get_entry(memory_id)
        assert updated is not None
        assert updated.confidence == pytest.approx(0.6)
        assert updated.value["description"] == "缺少成本与延迟权衡"

        stats = store.get_stats()
        assert stats.total == 1
        assert stats.by_type == {"weak_point": 1}
        assert store.delete(memory_id) is True
        assert store.get_stats().total == 0


def test_memory_store_hides_and_evicts_expired_entries(tmp_path) -> None:
    with MemoryStore(tmp_path / "memory.db") as store:
        expired_id = store.create(
            "preference",
            "temporary-tone",
            {"tone": "concise"},
            expires_at=datetime.now(UTC) - timedelta(minutes=1),
        )
        active_id = store.create(
            "preference",
            "stable-tone",
            {"tone": "direct"},
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )

        assert [item.id for item in store.retrieve()] == [active_id]
        assert store.get_entry(expired_id) is None
        assert store.get_entry(expired_id, include_expired=True) is not None
        assert store.evict_expired() == 1
        assert store.get_stats().total == 1


def test_memory_store_isolates_namespaces_in_one_database(tmp_path) -> None:
    path = tmp_path / "shared-memory.db"
    with (
        MemoryStore(path, namespace="user-a") as user_a,
        MemoryStore(path, namespace="user-b") as user_b,
    ):
        user_a.create("preference", "language", {"value": "zh"})
        user_b.create("preference", "language", {"value": "en"})

        assert user_a.retrieve()[0].value == {"value": "zh"}
        assert user_b.retrieve()[0].value == {"value": "en"}
        assert user_a.get_stats().total == 1
        assert user_b.get_stats().total == 1


def test_profile_manager_merges_patches_and_formats_context(tmp_path) -> None:
    with MemoryStore(tmp_path / "memory.db") as store:
        profile_manager = ProfileManager(store)

        profile_manager.update(
            {
                "targetRole": "AI 工程师",
                "techStack": ["Python", "RAG"],
            }
        )
        profile = profile_manager.update(
            UserProfile(experience="3 年", weakDimensions=["系统设计"])
        )

        assert profile.target_role == "AI 工程师"
        assert profile.tech_stack == ["Python", "RAG"]
        assert profile.experience == "3 年"
        assert profile.weak_dimensions == ["系统设计"]
        assert "目标岗位: AI 工程师" in profile_manager.format_for_context(profile)

        entries = store.retrieve(
            memory_type="user_profile",
            increment_access=False,
        )
        assert len(entries) == 1
        assert entries[0].confidence == pytest.approx(0.6)


def test_retriever_selects_confirmed_weaknesses_and_formats_for_context(
    tmp_path,
) -> None:
    with MemoryStore(tmp_path / "memory.db") as store:
        store.update_profile(
            {
                "targetRole": "后端工程师",
                "techStack": ["Python", "SQLite"],
                "weakDimensions": ["架构权衡"],
            }
        )
        relevant_id = store.create(
            "weak_point",
            "architecture",
            {"description": "没有解释缓存与数据库的延迟权衡", "score": 42},
            confidence=0.8,
        )
        store.create(
            "weak_point",
            "architecture",
            {"description": "缺少监控指标", "score": 45},
            confidence=0.7,
        )
        store.create(
            "weak_point",
            "architecture",
            {"description": "尚未确认的弱点", "score": 48},
            confidence=0.5,
        )
        store.create(
            "diagnosis_summary",
            "diag-1",
            {
                "date": "2026-06-30",
                "overallScore": 62,
                "topWeaknesses": ["架构权衡"],
            },
        )

        retriever = MemoryRetriever(store)
        memories = retriever.retrieve_for_diagnosis(
            "缓存和数据库应该如何权衡延迟？",
            "architecture",
        )
        text = retriever.format_for_context(memories)

        assert memories.weak_points[0].id == relevant_id
        assert len(memories.weak_points) == 2
        assert "目标岗位: 后端工程师" in text
        assert "近期同维度弱点" in text
        assert "近期诊断" in text

        manager = ContextManager()
        manager.set_profile(text)
        assert "后端工程师" in manager.build().system_prompt


def test_single_question_trigger_creates_then_confirms_weak_point(tmp_path) -> None:
    with MemoryStore(tmp_path / "memory.db") as store:
        triggers = MemoryTriggers(store)
        diagnosis = {
            "overallScore": 42,
            "keyMissing": ["没有说明失败兜底策略"],
        }

        first_id = triggers.after_single_question(
            "工具调用失败怎么办？",
            diagnosis,
            "fault-tolerance",
        )
        second_id = triggers.after_single_question(
            "如何处理超时？",
            diagnosis,
            "fault-tolerance",
        )

        assert first_id == second_id
        entries = store.retrieve(
            memory_type="weak_point",
            increment_access=False,
        )
        assert len(entries) == 1
        assert entries[0].confidence == pytest.approx(0.6)

        assert triggers.after_single_question(
            "简单题",
            {"overallScore": 80, "keyMissing": []},
            "other",
        ) is None


def test_after_diagnosis_updates_profile_and_writes_compact_summary(tmp_path) -> None:
    fixed_time = datetime(2026, 6, 30, 10, 0, tzinfo=UTC)
    with MemoryStore(tmp_path / "memory.db") as store:
        triggers = MemoryTriggers(store, clock=lambda: fixed_time)
        summary_id = triggers.after_diagnosis(
            {
                "summary": {
                    "totalQuestions": 3,
                    "overallScore": 68,
                    "contentAvg": 70,
                    "speechAvg": 62,
                    "topWeaknesses": ["缺少指标", "权衡不足"],
                },
                "perQuestion": [{"large": "payload"}],
            }
        )

        profile = store.get_profile()
        assert profile.last_diagnosis_score == 68
        assert profile.total_diagnoses == 1
        assert profile.weak_dimensions == ["缺少指标", "权衡不足"]
        assert profile.score_history is not None
        assert profile.score_history[0].date == "2026-06-30"

        summary = store.get_entry(summary_id)
        assert summary is not None
        assert summary.type == "diagnosis_summary"
        assert summary.value == {
            "date": "2026-06-30",
            "totalQuestions": 3,
            "overallScore": 68,
            "contentAvg": 70,
            "speechAvg": 62,
            "topWeaknesses": ["缺少指标", "权衡不足"],
        }


def test_score_history_is_bounded_to_twenty_items(tmp_path) -> None:
    fixed_time = datetime(2026, 6, 30, tzinfo=UTC)
    with MemoryStore(tmp_path / "memory.db") as store:
        triggers = MemoryTriggers(store, clock=lambda: fixed_time)
        for score in range(21):
            triggers.after_diagnosis(
                {
                    "summary": {
                        "totalQuestions": 1,
                        "overallScore": score,
                        "contentAvg": score,
                        "speechAvg": None,
                        "topWeaknesses": [],
                    }
                }
            )

        profile = store.get_profile()
        assert profile.total_diagnoses == 21
        assert profile.score_history is not None
        assert len(profile.score_history) == 20
        assert profile.score_history[0].score == 1
        assert profile.score_history[-1].score == 20
