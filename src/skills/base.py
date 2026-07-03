# src/interview_diagnosis_agent/skills/base.py

from __future__ import annotations

from abc import ABC, abstractmethod

from skills.types import (
    SkillContext,
    SkillInput,
    SkillOutput,
)


class BaseSkill(ABC):
    """
    Skill 的公共执行入口。

    具体 Skill 只实现 ``_execute``；依赖检查和未处理异常统一由这里处理。
    """

    name: str
    description: str
    triggers: list[str]
    required_tools: list[str]

    async def execute(
        self,
        input: SkillInput,
        ctx: SkillContext,
    ) -> SkillOutput:
        missing_tools = [
            tool_name
            for tool_name in self.required_tools
            if not ctx.tool_registry.has(tool_name)
        ]

        if missing_tools:
            return SkillOutput(
                success=False,
                error=f"Missing required tools: {', '.join(missing_tools)}",
            )

        try:
            return await self._execute(input, ctx)
        except Exception as exc:
            return SkillOutput(
                success=False,
                error=f"{self.name} failed: {exc}",
            )

    @abstractmethod
    async def _execute(
        self,
        input: SkillInput,
        ctx: SkillContext,
    ) -> SkillOutput:
        ...
