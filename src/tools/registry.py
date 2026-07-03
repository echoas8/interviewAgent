# src/interview_diagnosis_agent/tools/registry.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tools.types import (
    Tool,
    ToolContext,
    ToolResult,
    ToolSchema,
)


@dataclass(frozen=True)
class ToolInfo:
    name: str
    description: str


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool[Any, Any]] = {}

    def register(self, tool: Tool[Any, Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f'Tool "{tool.name}" already registered')

        self._tools[tool.name] = tool

    def register_many(self, tools: list[Tool[Any, Any]]) -> None:
        for tool in tools:
            self.register(tool)

    def resolve(self, name: str) -> Tool[Any, Any]:
        tool = self._tools.get(name)

        if tool is None:
            raise KeyError(f'Tool "{name}" not found')

        return tool

    def get_schemas(self) -> list[ToolSchema]:
        return [
            ToolSchema(
                name=tool.name,
                description=tool.description,
                parameters=tool.parameters,
            )
            for tool in self._tools.values()
        ]

    def get_schemas_for(self, names: list[str]) -> list[ToolSchema]:
        schemas: list[ToolSchema] = []

        for name in names:
            tool = self.resolve(name)
            schemas.append(
                ToolSchema(
                    name=tool.name,
                    description=tool.description,
                    parameters=tool.parameters,
                )
            )

        return schemas

    def list(self) -> list[ToolInfo]:
        return [
            ToolInfo(
                name=tool.name,
                description=tool.description,
            )
            for tool in self._tools.values()
        ]

    def has(self, name: str) -> bool:
        return name in self._tools

    async def execute(
        self,
        name: str,
        input: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolResult[Any]:
        """
        方便 Dispatcher 直接调用。

        Tool 不存在属于系统配置错误，但这里为了让 Agent Loop 更稳，
        返回 ToolResult，而不是抛异常。
        """
        if not self.has(name):
            return ToolResult.service_error(f'Tool "{name}" not found')

        tool = self.resolve(name)
        return await tool.execute(input, ctx)