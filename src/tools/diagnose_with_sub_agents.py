from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent.orchestrator import Orchestrator
from agent.types import QuestionDiagnosis
from tools.base import BaseTool
from tools.types import ToolContext, ToolResult


class TimestampInput(BaseModel):
    start: float
    end: float
    text: str


class DiagnoseWithSubAgentsInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    question: str = Field(min_length=1, description="面试问题")
    user_answer: str = Field(
        alias="userAnswer",
        min_length=1,
        description="候选人的回答",
    )
    transcript: str | None = Field(
        default=None,
        description="可选的语音转写文本",
    )
    timestamps: list[TimestampInput] | None = Field(
        default=None,
        description="可选的逐句时间戳；提供后会启用语音分析 Agent",
    )


class DiagnoseWithSubAgentsTool(
    BaseTool[DiagnoseWithSubAgentsInput, dict[str, Any]]
):
    name = "diagnose_with_sub_agents"
    description = (
        "使用内容、表达和可选的语音子 Agent，对单个面试问题及候选人回答进行"
        "多维度诊断。用户要求评价、打分或改进面试回答时使用此工具。"
    )
    input_model = DiagnoseWithSubAgentsInput

    def __init__(self, orchestrator: Orchestrator) -> None:
        self.orchestrator = orchestrator

    async def _execute(
        self,
        input: DiagnoseWithSubAgentsInput,
        ctx: ToolContext,
    ) -> ToolResult[dict[str, Any]]:
        if ctx.cancellation_event is not None and ctx.cancellation_event.is_set():
            return ToolResult.timeout("Sub-agent diagnosis cancelled")

        diagnosis = await self.orchestrator.diagnose_question(
            question=input.question,
            user_answer=input.user_answer,
            transcript=input.transcript,
            timestamps=(
                [item.model_dump() for item in input.timestamps]
                if input.timestamps is not None
                else None
            ),
        )
        return ToolResult.ok_result(_serialize_diagnosis(diagnosis))


def _serialize_diagnosis(diagnosis: QuestionDiagnosis) -> dict[str, Any]:
    return {
        "content": diagnosis.content,
        "expression": diagnosis.expression,
        "speech": diagnosis.speech,
        "overallScore": diagnosis.overall_score,
        "agentStats": [
            {
                "name": item.name,
                "success": item.success,
                "turns": item.turns,
                "durationMs": item.duration_ms,
                "tokens": item.tokens,
            }
            for item in diagnosis.agent_stats
        ],
    }
