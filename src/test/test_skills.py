from __future__ import annotations

import pytest

from skills.base import BaseSkill
from skills.types import SkillContext, SkillInput, SkillOutput
from tools.registry import ToolRegistry


def _context(tool_registry: ToolRegistry | None = None) -> SkillContext:
    return SkillContext(
        toolRegistry=tool_registry or ToolRegistry(),
        queryEngine=None,
        session=None,
    )


class SuccessfulSkill(BaseSkill):
    name = "successful"
    description = "test skill"
    triggers = ["test"]
    required_tools: list[str] = []

    async def _execute(
        self,
        input: SkillInput,
        ctx: SkillContext,
    ) -> SkillOutput:
        return SkillOutput(success=True, result=input.raw_input)


class FailingSkill(SuccessfulSkill):
    name = "failing"

    async def _execute(
        self,
        input: SkillInput,
        ctx: SkillContext,
    ) -> SkillOutput:
        raise RuntimeError("boom")


class ToolDependentSkill(SuccessfulSkill):
    name = "tool-dependent"
    required_tools = ["required_tool"]


@pytest.mark.asyncio
async def test_base_skill_execute_delegates_to_execute_implementation() -> None:
    result = await SuccessfulSkill().execute(
        SkillInput(rawInput="payload"),
        _context(),
    )

    assert result.success is True
    assert result.result == "payload"


@pytest.mark.asyncio
async def test_base_skill_reports_missing_required_tools() -> None:
    result = await ToolDependentSkill().execute(
        SkillInput(rawInput="payload"),
        _context(),
    )

    assert result.success is False
    assert result.error == "Missing required tools: required_tool"


@pytest.mark.asyncio
async def test_base_skill_converts_unhandled_exception_to_output() -> None:
    result = await FailingSkill().execute(
        SkillInput(rawInput="payload"),
        _context(),
    )

    assert result.success is False
    assert result.error == "failing failed: boom"
