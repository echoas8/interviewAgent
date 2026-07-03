# src/interview_diagnosis_agent/tools/base.py

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from tools.types import (
    ToolContext,
    ToolResult,
)


InputModelT = TypeVar("InputModelT", bound=BaseModel)
OutputT = TypeVar("OutputT")


class BaseTool(ABC, Generic[InputModelT, OutputT]):
    name: str
    description: str
    input_model: type[InputModelT]

    @property
    def parameters(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return schema

    async def execute(
        self,
        input: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolResult[OutputT]:
        """
        execute 永远返回 ToolResult，不把业务异常抛给上层。
        """
        if ctx.cancellation_event is not None and ctx.cancellation_event.is_set():
            return ToolResult.timeout("Tool execution cancelled")

        try:
            parsed_input = self.input_model.model_validate(input)
        except ValidationError as exc:
            return ToolResult.input_error(exc.json())

        try:
            return await self._execute(parsed_input, ctx)

        except asyncio.TimeoutError:
            return ToolResult.timeout()

        except PermissionError as exc:
            return ToolResult.permission_denied(str(exc))

        except Exception as exc:
            return ToolResult.service_error(
                f"{self.name} failed: {exc}"
            )

    @abstractmethod
    async def _execute(
        self,
        input: InputModelT,
        ctx: ToolContext,
    ) -> ToolResult[OutputT]:
        ...