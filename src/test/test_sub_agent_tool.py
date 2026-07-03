from __future__ import annotations

from typing import Any

import pytest

from agent.types import AgentStats, QuestionDiagnosis
from permission.classifier import RiskClassifier
from tools import create_tool_registry
from tools.diagnose_with_sub_agents import DiagnoseWithSubAgentsTool
from tools.types import ToolContext


class FakeOrchestrator:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def diagnose_question(self, **kwargs: Any) -> QuestionDiagnosis:
        self.calls.append(kwargs)
        return QuestionDiagnosis(
            content={"overallScore": 82},
            expression={"overallScore": 76},
            speech=None,
            overall_score=80,
            agent_stats=[
                AgentStats(
                    name="内容诊断 Agent",
                    success=True,
                    turns=1,
                    duration_ms=12,
                    tokens=30,
                )
            ],
        )


@pytest.mark.asyncio
async def test_sub_agent_tool_delegates_and_serializes_result() -> None:
    orchestrator = FakeOrchestrator()
    tool = DiagnoseWithSubAgentsTool(orchestrator)  # type: ignore[arg-type]

    result = await tool.execute(
        {
            "question": "什么是索引？",
            "userAnswer": "索引类似书的目录。",
        },
        ToolContext(),
    )

    assert result.success is True
    assert result.data == {
        "content": {"overallScore": 82},
        "expression": {"overallScore": 76},
        "speech": None,
        "overallScore": 80,
        "agentStats": [
            {
                "name": "内容诊断 Agent",
                "success": True,
                "turns": 1,
                "durationMs": 12,
                "tokens": 30,
            }
        ],
    }
    assert orchestrator.calls == [
        {
            "question": "什么是索引？",
            "user_answer": "索引类似书的目录。",
            "transcript": None,
            "timestamps": None,
        }
    ]


def test_main_registry_exposes_orchestrator_but_sub_registry_does_not() -> None:
    orchestrator = FakeOrchestrator()

    sub_registry = create_tool_registry()
    main_registry = create_tool_registry(
        orchestrator=orchestrator,  # type: ignore[arg-type]
    )

    assert sub_registry.has("diagnose_with_sub_agents") is False
    assert main_registry.has("diagnose_with_sub_agents") is True
    schema = next(
        item
        for item in main_registry.get_schemas()
        if item.name == "diagnose_with_sub_agents"
    )
    assert "userAnswer" in schema.parameters["properties"]


def test_sub_agent_tool_is_allowed_by_default_permission_rules() -> None:
    rule = RiskClassifier().find_matching_rule(
        "diagnose_with_sub_agents",
        {"question": "q", "userAnswer": "a"},
    )

    assert rule is not None
    assert rule.action == "allow"


def test_speaker_detection_is_allowed_by_default_permission_rules() -> None:
    rule = RiskClassifier().find_matching_rule("detect_speakers", {})

    assert rule is not None
    assert rule.action == "allow"
