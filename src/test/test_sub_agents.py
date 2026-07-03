from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agent.orchestrator import Orchestrator
from agent.pool import ConcurrencyPool
from agent.sub_agent import SubAgentRuntime
from agent.types import (
    OrchestratorConfig,
    SubAgentResult,
    SubAgentTask,
    TokenUsage,
)


class FakeRuntime:
    def __init__(
        self,
        *,
        fail_first: bool = False,
        content_score: int = 80,
    ) -> None:
        self.active = 0
        self.max_active = 0
        self.calls: dict[str, int] = {}
        self.call_order: list[str] = []
        self.fail_first = fail_first
        self.content_score = content_score

    async def run(self, task: SubAgentTask) -> SubAgentResult:
        agent_id = task.agent_config.id
        self.calls[agent_id] = self.calls.get(agent_id, 0) + 1
        self.call_order.append(agent_id)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.01)
        finally:
            self.active -= 1

        failed = self.fail_first and self.calls[agent_id] == 1
        score = {
            "content-agent": self.content_score,
            "expression-agent": 60,
            "speech-agent": 100,
            "report-agent": 0,
        }[agent_id]
        return SubAgentResult(
            agent_id=agent_id,
            agent_name=task.agent_config.name,
            success=not failed,
            output=None if failed else {"overallScore": score},
            usage=TokenUsage(10, 5),
            turns=1,
            duration_ms=10,
            error="transient" if failed else None,
        )


@pytest.mark.asyncio
async def test_pool_enforces_limit_and_releases_slots() -> None:
    pool = ConcurrencyPool(2)
    active = 0
    maximum = 0

    async def work() -> int:
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0.01)
        active -= 1
        return maximum

    results = await pool.run_all([work for _ in range(6)])

    assert len(results) == 6
    assert maximum == 2
    assert pool.get_stats().running == 0


@pytest.mark.asyncio
async def test_batch_uses_one_global_sub_agent_pool_without_deadlock() -> None:
    runtime = FakeRuntime()
    orchestrator = Orchestrator(
        runtime,  # type: ignore[arg-type]
        OrchestratorConfig(max_concurrency=3, timeout=1),
    )
    progress: list[tuple[int, int]] = []
    questions = [
        {"question": f"q{index}", "userAnswer": f"a{index}"}
        for index in range(5)
    ]

    results = await asyncio.wait_for(
        orchestrator.diagnose_batch(
            questions,
            lambda done, total: progress.append((done, total)),
        ),
        timeout=1,
    )

    assert len(results) == 5
    assert runtime.max_active == 3
    assert progress[-1] == (5, 5)


@pytest.mark.asyncio
async def test_recommended_mode_keeps_questions_sequential() -> None:
    runtime = FakeRuntime()
    orchestrator = Orchestrator(
        runtime,  # type: ignore[arg-type]
        OrchestratorConfig(max_concurrency=3, timeout=1),
    )
    reported: list[int] = []
    progress: list[tuple[int, int]] = []

    diagnoses = await orchestrator.diagnose_all(
        [
            {"index": 10, "question": "q1", "answer": "a1"},
            {"index": 20, "question": "q2", "answer": "a2"},
        ],
        on_diagnosis=lambda index, _: reported.append(index),
        on_progress=lambda done, total: progress.append((done, total)),
    )

    assert len(diagnoses) == 2
    assert runtime.call_order == [
        "content-agent",
        "expression-agent",
        "content-agent",
        "expression-agent",
    ]
    assert reported == [10, 20]
    assert progress == [(1, 2), (2, 2)]


@pytest.mark.asyncio
async def test_retry_strategy_retries_each_failed_agent_once() -> None:
    runtime = FakeRuntime(fail_first=True)
    orchestrator = Orchestrator(
        runtime,  # type: ignore[arg-type]
        OrchestratorConfig(failure_strategy="retry", timeout=1),
    )

    diagnosis = await orchestrator.diagnose_question(
        question="question",
        user_answer="answer",
    )

    assert diagnosis.content == {"overallScore": 80}
    assert diagnosis.expression == {"overallScore": 60}
    assert runtime.calls == {"content-agent": 2, "expression-agent": 2}


@pytest.mark.asyncio
async def test_smart_diagnose_uses_content_only_for_high_score() -> None:
    runtime = FakeRuntime(content_score=85)
    orchestrator = Orchestrator(runtime)  # type: ignore[arg-type]

    diagnosis = await orchestrator.smart_diagnose(
        question="question",
        user_answer="answer",
    )

    assert diagnosis.content == {"overallScore": 85}
    assert diagnosis.expression is None
    assert runtime.calls == {"content-agent": 2}


@pytest.mark.asyncio
async def test_smart_diagnose_expands_low_score_to_all_dimensions() -> None:
    runtime = FakeRuntime(content_score=60)
    orchestrator = Orchestrator(runtime)  # type: ignore[arg-type]

    diagnosis = await orchestrator.smart_diagnose(
        question="question",
        user_answer="answer",
        transcript="answer",
        timestamps=[],
    )

    assert diagnosis.expression == {"overallScore": 60}
    assert diagnosis.speech == {"overallScore": 100}
    assert runtime.calls == {
        "content-agent": 2,
        "expression-agent": 1,
        "speech-agent": 1,
    }


def test_weighted_score_applies_weights_before_normalizing() -> None:
    def result(agent_id: str, score: int) -> SubAgentResult:
        return SubAgentResult(
            agent_id=agent_id,
            agent_name=agent_id,
            success=True,
            output={"overallScore": score},
        )

    score = Orchestrator._calculate_overall(
        result("content-agent", 80),
        result("expression-agent", 60),
        result("speech-agent", 100),
    )

    assert score == 78


def test_parse_output_accepts_fenced_and_embedded_json() -> None:
    assert SubAgentRuntime.parse_output('```json\n{"score": 90}\n```') == {
        "score": 90
    }
    assert SubAgentRuntime.parse_output('诊断如下：{"score": 80}。') == {"score": 80}
