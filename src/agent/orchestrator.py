from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from typing import Any

from agent.pool import ConcurrencyPool
from agent.roles import CONTENT_AGENT, EXPRESSION_AGENT, REPORT_AGENT, SPEECH_AGENT
from agent.sub_agent import SubAgentRuntime
from agent.types import (
    AgentStats,
    OrchestratorConfig,
    QaPair,
    QuestionDiagnosis,
    SubAgentResult,
    SubAgentTask,
    TokenUsage,
)


ProgressCallback = Callable[[int, int], Any]
DiagnosisCallback = Callable[[int, QuestionDiagnosis], Any]


class Orchestrator:
    """Agent-as-Tool entry point for isolated sub-agent workflows."""

    def __init__(
        self,
        runtime: SubAgentRuntime,
        config: OrchestratorConfig | None = None,
    ) -> None:
        self.runtime = runtime
        self.config = config or OrchestratorConfig()
        self.pool = ConcurrencyPool(self.config.max_concurrency)

    async def diagnose_question(
        self,
        *,
        question: str,
        user_answer: str,
        transcript: str | None = None,
        timestamps: Sequence[dict[str, Any]] | None = None,
    ) -> QuestionDiagnosis:
        """Diagnose one question with independent dimensions in parallel."""

        tasks = self._dimension_tasks(
            question=question,
            user_answer=user_answer,
            transcript=transcript,
            timestamps=timestamps,
        )
        async with asyncio.timeout(self.config.timeout):
            return self._aggregate_question_results(await self.parallel(tasks))

    async def diagnose_all(
        self,
        pairs: Sequence[QaPair | Mapping[str, Any]],
        on_diagnosis: DiagnosisCallback | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> list[QuestionDiagnosis]:
        """Recommended mode: questions sequential, dimensions concurrent."""

        diagnoses: list[QuestionDiagnosis] = []
        total = len(pairs)
        for position, pair in enumerate(pairs, start=1):
            normalized = self._normalize_pair(pair, position)
            diagnosis = await self.diagnose_question(
                question=normalized.question,
                user_answer=normalized.answer,
                transcript=normalized.transcript,
                timestamps=normalized.timestamps,
            )
            diagnoses.append(diagnosis)
            await self._notify(on_diagnosis, normalized.index, diagnosis)
            await self._notify(on_progress, position, total)
        return diagnoses

    async def diagnose_batch(
        self,
        questions: Sequence[QaPair | Mapping[str, Any]],
        on_progress: ProgressCallback | None = None,
    ) -> list[QuestionDiagnosis]:
        """Aggressive mode: questions and dimensions run concurrently."""

        done = 0
        progress_lock = asyncio.Lock()

        async def diagnose(
            question: QaPair | Mapping[str, Any],
            position: int,
        ) -> QuestionDiagnosis:
            nonlocal done
            normalized = self._normalize_pair(question, position)
            result = await self.diagnose_question(
                question=normalized.question,
                user_answer=normalized.answer,
                transcript=normalized.transcript,
                timestamps=normalized.timestamps,
            )
            async with progress_lock:
                done += 1
                await self._notify(on_progress, done, len(questions))
            return result

        # Only sub-agent calls consume pool slots. Acquiring the same pool at
        # this outer level would deadlock when a full batch launches nested work.
        return list(
            await asyncio.gather(
                *(
                    diagnose(question, position)
                    for position, question in enumerate(questions, start=1)
                )
            )
        )

    async def diagnose_content_only(
        self,
        *,
        question: str,
        user_answer: str,
    ) -> QuestionDiagnosis:
        """Run a detailed content diagnosis without other dimensions."""

        task = self._dimension_tasks(
            question=question,
            user_answer=user_answer,
            include_expression=False,
        )[0]
        result = await self.pool.run(lambda: self._run_with_timeout(task))
        return self._aggregate_question_results([result])

    async def smart_diagnose(
        self,
        *,
        question: str,
        user_answer: str,
        transcript: str | None = None,
        timestamps: Sequence[dict[str, Any]] | None = None,
        full_diagnosis_threshold: float = 80.0,
    ) -> QuestionDiagnosis:
        """Use a one-turn score to reserve full diagnosis for weaker answers."""

        quick_config = replace(
            CONTENT_AGENT,
            max_turns=1,
            tools=[],
            use_cache=True,
        )
        quick_task = SubAgentTask(
            agent_config=quick_config,
            input=(
                "快速评估以下回答，只输出 JSON：{\"overallScore\": 0-100}。"
                f"\n\n问题: {question}\n\n回答: {user_answer[:200]}"
            ),
            context={"question": question, "userAnswer": user_answer[:200]},
        )
        quick_result = await self.pool.run(
            lambda: self._run_with_timeout(quick_task)
        )
        quick_score = self._read_score(quick_result, default=50.0)
        if quick_score >= full_diagnosis_threshold:
            return await self.diagnose_content_only(
                question=question,
                user_answer=user_answer,
            )
        return await self.diagnose_question(
            question=question,
            user_answer=user_answer,
            transcript=transcript,
            timestamps=timestamps,
        )

    async def generate_final_report(
        self,
        diagnoses: Sequence[QuestionDiagnosis],
    ) -> SubAgentResult:
        task = SubAgentTask(
            agent_config=REPORT_AGENT,
            input="请汇总以下所有题目的诊断结果，生成最终诊断报告。",
            context={"allDiagnoses": [asdict(item) for item in diagnoses]},
        )
        return await self.pool.run(lambda: self._run_with_timeout(task))

    async def parallel(self, tasks: Sequence[SubAgentTask]) -> list[SubAgentResult]:
        results = await self.pool.run_all(
            (lambda task=task: self._run_with_timeout(task)) for task in tasks
        )
        if self.config.failure_strategy == "retry":
            results = list(results)
            for index, (task, result) in enumerate(zip(tasks, results, strict=True)):
                if not result.success:
                    results[index] = await self.pool.run(
                        lambda task=task: self._run_with_timeout(task)
                    )
        if self.config.failure_strategy == "fail_fast":
            failed = next((result for result in results if not result.success), None)
            if failed is not None:
                raise RuntimeError(
                    f'Sub-agent "{failed.agent_name}" failed: {failed.error}'
                )
        return results

    def _dimension_tasks(
        self,
        *,
        question: str,
        user_answer: str,
        transcript: str | None = None,
        timestamps: Sequence[dict[str, Any]] | None = None,
        include_expression: bool = True,
    ) -> list[SubAgentTask]:
        tasks = [
            SubAgentTask(
                agent_config=CONTENT_AGENT,
                input=f"请诊断以下面试回答的内容质量。\n\n问题: {question}\n\n回答: {user_answer}",
                context={"question": question, "userAnswer": user_answer},
            )
        ]
        if include_expression:
            tasks.append(
                SubAgentTask(
                    agent_config=EXPRESSION_AGENT,
                    input=(
                        "请分析以下面试回答的表达质量（不评估内容正确性）。"
                        f"\n\n问题: {question}\n\n回答: {user_answer}"
                    ),
                    context={"question": question, "userAnswer": user_answer},
                )
            )
        if timestamps is not None:
            tasks.append(
                SubAgentTask(
                    agent_config=SPEECH_AGENT,
                    input="请分析以下面试回答的语音特征。",
                    context={
                        "transcript": transcript,
                        "timestamps": list(timestamps),
                    },
                )
            )
        return tasks

    async def _run_with_timeout(self, task: SubAgentTask) -> SubAgentResult:
        timeout = min(task.agent_config.timeout, self.config.timeout)
        try:
            async with asyncio.timeout(timeout):
                return await self.runtime.run(task)
        except TimeoutError:
            return SubAgentResult(
                agent_id=task.agent_config.id,
                agent_name=task.agent_config.name,
                success=False,
                output=None,
                usage=TokenUsage(),
                error=f"Timed out after {timeout:g}s",
                duration_ms=round(timeout * 1_000),
            )

    @classmethod
    def _aggregate_question_results(
        cls,
        results: Sequence[SubAgentResult],
    ) -> QuestionDiagnosis:
        by_id = {result.agent_id: result for result in results}
        content = by_id.get("content-agent")
        expression = by_id.get("expression-agent")
        speech = by_id.get("speech-agent")
        return QuestionDiagnosis(
            content=content.output if content and content.success else None,
            expression=expression.output if expression and expression.success else None,
            speech=speech.output if speech and speech.success else None,
            overall_score=cls._calculate_overall(content, expression, speech),
            agent_stats=[
                AgentStats(
                    name=result.agent_name,
                    success=result.success,
                    turns=result.turns,
                    duration_ms=result.duration_ms,
                    tokens=result.usage.total_tokens,
                )
                for result in results
            ],
        )

    @staticmethod
    def _calculate_overall(*results: SubAgentResult | None) -> int:
        weights = (0.60, 0.25, 0.15)
        weighted_score = 0.0
        available_weight = 0.0
        for result, weight in zip(results, weights, strict=True):
            if result is None or not result.success or not isinstance(result.output, dict):
                continue
            raw_score = result.output.get("overallScore", result.output.get("overall_score"))
            if not isinstance(raw_score, (int, float)) or isinstance(raw_score, bool):
                continue
            weighted_score += float(raw_score) * weight
            available_weight += weight
        return round(weighted_score / available_weight) if available_weight else 0

    @staticmethod
    def _read_score(result: SubAgentResult, *, default: float) -> float:
        if not result.success or not isinstance(result.output, dict):
            return default
        value = result.output.get("overallScore", result.output.get("overall_score"))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return default

    @staticmethod
    def _normalize_pair(
        pair: QaPair | Mapping[str, Any],
        fallback_index: int,
    ) -> QaPair:
        if isinstance(pair, QaPair):
            return pair
        answer = pair.get("answer", pair.get("user_answer", pair.get("userAnswer")))
        if answer is None:
            raise ValueError("Each question requires answer, user_answer, or userAnswer")
        if "question" not in pair:
            raise ValueError("Each pair requires question")
        timestamps = pair.get("timestamps")
        return QaPair(
            index=int(pair.get("index", fallback_index)),
            question=str(pair["question"]),
            answer=str(answer),
            transcript=pair.get("transcript"),
            timestamps=list(timestamps) if timestamps is not None else None,
        )

    @staticmethod
    async def _notify(callback: Callable[..., Any] | None, *args: Any) -> None:
        if callback is None:
            return
        result = callback(*args)
        if inspect.isawaitable(result):
            await result
