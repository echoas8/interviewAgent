from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from command.registry import create_command_parser
from command.types import CommandSession
from skills.types import SkillOutput
from tools.split_qa import QaPair


class _ContextManager:
    def get_stats(self) -> str:
        return "context stats"


class _QueryEngine:
    def get_usage_summary(self) -> str:
        return "budget summary"


class _SessionManager:
    def __init__(self, sessions: list[dict[str, Any]]) -> None:
        self.sessions = sessions

    def list(self, **filters: Any) -> list[dict[str, Any]]:
        sessions = self.sessions
        status = filters.get("status")
        if status is not None:
            sessions = [item for item in sessions if item["status"] == status]
        return sessions[: filters.get("limit")]


class _Restorer:
    def __init__(self, restored: dict[str, Any]) -> None:
        self.restored = restored

    def resume(self, session_id: str) -> dict[str, Any]:
        assert session_id == self.restored["id"]
        return self.restored


class _MockSkill:
    async def execute(self, input: Any, context: Any) -> SkillOutput:
        assert input.parsed_args == {"dimension": "rag", "count": 3}
        assert context == "skill context"
        return SkillOutput(
            success=True,
            result={"mode": "mock-interview", "currentIndex": 0},
            report="模拟面试开始",
        )


class _SkillRegistry:
    def resolve(self, name: str) -> _MockSkill:
        assert name == "mock-interview"
        return _MockSkill()


def _session(**overrides: Any) -> CommandSession:
    value: dict[str, Any] = {
        "id": "12345678-abcd",
        "status": "processing",
        "progress": {"done": 2, "total": 5, "current": 3, "phase": "诊断"},
        "state": {},
        "context_manager": _ContextManager(),
        "query_engine": _QueryEngine(),
    }
    value.update(overrides)
    return cast(CommandSession, value)


def test_registry_registers_commands_and_aliases() -> None:
    parser = create_command_parser()

    assert [item["name"] for item in parser.list_commands()] == [
        "status",
        "skip",
        "resume",
        "history",
        "mock",
        "export",
        "help",
        "exit",
    ]
    parsed = parser.parse("/practice rag --count 3")
    assert parsed is not None
    assert parsed.command.name == "mock"
    assert parsed.args.positional == ["rag"]
    assert parsed.args.flags == {"count": "3"}


@pytest.mark.asyncio
async def test_status_and_skip_commands() -> None:
    parser = create_command_parser()
    qa_pair = QaPair(
        index=1,
        question="如何设计一个可靠的任务调度系统？",
        answer="",
        start_offset=0,
        end_offset=10,
    )
    session = _session(state={"qa_pairs": [qa_pair]})
    session["command_parser"] = parser

    status = await parser.execute("/status", session)
    skipped = await parser.execute("/skip 1", session)

    assert "Progress: 2/5" in status.output
    assert "context stats" in status.output
    assert skipped.output.startswith("已跳过第 1 题")
    assert session["state"]["skipped"] == [0]


@pytest.mark.asyncio
async def test_skip_accepts_serialized_qa_pairs_and_advances_mock_interview() -> None:
    parser = create_command_parser()
    serialized = _session(
        state={
            "qa_pairs": [{"index": 1, "question": "字典题目", "answer": ""}],
        }
    )
    skipped = await parser.execute("/skip 1", serialized)

    assert "字典题目" in skipped.output
    assert serialized["state"]["skipped"] == [0]

    mock = _session(
        state={
            "mode": "mock-interview",
            "questions": [
                {"question": "第一题"},
                {"question": "第二题"},
            ],
            "currentIndex": 0,
        },
        progress={"done": 0, "total": 2, "current": 1, "phase": "模拟面试"},
    )
    next_question = await parser.execute("/skip", mock)

    assert "第二题" in next_question.output
    assert mock["state"]["currentIndex"] == 1
    assert mock["progress"]["done"] == 1


@pytest.mark.asyncio
async def test_resume_and_history_commands() -> None:
    parser = create_command_parser()
    summary = {
        "id": "paused-session",
        "status": "paused",
        "input_type": "transcript",
        "progress": {"done": 2, "total": 4, "current": 3, "phase": "诊断"},
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
    }
    restored = {"id": "paused-session", "progress": summary["progress"]}
    session = _session(
        session_manager=_SessionManager([summary]),
        restorer=_Restorer(restored),
    )

    history = await parser.execute("/history 1", session)
    resumed = await parser.execute("/resume", session)

    assert "paused-s" in history.output
    assert "2/4题" in history.output
    assert resumed.action == "continue"
    assert "从第 3 题继续" in resumed.output
    assert resumed.data is restored


@pytest.mark.asyncio
async def test_mock_and_help_commands() -> None:
    parser = create_command_parser()
    session = _session(
        skill_registry=_SkillRegistry(),
        make_skill_context=lambda: "skill context",
        command_parser=parser,
    )

    mock_result = await parser.execute("/mock rag --count 3", session)
    help_result = await parser.execute("/help mock", session)

    assert mock_result.output == "模拟面试开始"
    assert mock_result.action == "continue"
    assert session["state"]["mode"] == "mock-interview"
    assert "/mock (/interview, /practice)" in help_result.output
    assert "/mock rag --count 10" in help_result.output


@pytest.mark.asyncio
async def test_export_command(tmp_path: Any) -> None:
    parser = create_command_parser()
    output_path = tmp_path / "report.json"
    session = _session(
        state={
            "report": {
                "summary": {"totalQuestions": 1, "overallScore": 80},
                "perQuestion": [],
                "improvementPlan": {},
            }
        }
    )

    result = await parser.execute(f"/export json {output_path}", session)

    assert result.output.endswith("(json)")
    assert '"overallScore": 80' in output_path.read_text(encoding="utf-8")
