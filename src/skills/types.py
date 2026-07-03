# src/interview_diagnosis_agent/skills/types.py

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from tools.types import ToolContext, ToolResult


class SkillInput(BaseModel):
    raw_input: str = Field(alias="rawInput")
    parsed_args: dict[str, Any] | None = Field(default=None, alias="parsedArgs")

    model_config = ConfigDict(populate_by_name=True)


class SkillContext(BaseModel):
    tool_registry: Any = Field(alias="toolRegistry")
    query_engine: Any = Field(alias="queryEngine")
    session: Any
    hooks: Any | None = None

    # 常用依赖透传给 ToolContext。
    knowledge_base: Any | None = Field(default=None, alias="knowledgeBase")
    workspace_root: str | None = Field(default=None, alias="workspaceRoot")

    metadata: dict[str, Any] = Field(default_factory=dict)
    tool_executor: Callable[
        [str, dict[str, Any]], Awaitable[ToolResult[Any]]
    ] | None = Field(default=None, exclude=True)

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
    )

    async def execute_tool(
        self,
        name: str,
        input_: dict[str, Any],
    ) -> ToolResult[Any]:
        if self.tool_executor is not None:
            return await self.tool_executor(name, input_)

        return await self.tool_registry.execute(
            name,
            input_,
            ToolContext(
                session=self.session,
                query_engine=self.query_engine,
                knowledge_base=self.knowledge_base,
                workspace_root=self.workspace_root,
                metadata=self.metadata.copy(),
            ),
        )


class SkillOutput(BaseModel):
    success: bool
    result: Any | None = None
    report: str | None = None
    error: str | None = None


class Skill(Protocol):
    name: str
    description: str
    triggers: list[str]
    required_tools: list[str]

    async def execute(
        self,
        input: SkillInput,
        ctx: SkillContext,
    ) -> SkillOutput:
        ...
