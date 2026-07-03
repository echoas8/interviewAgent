# src/interview_diagnosis_agent/tools/types.py

from __future__ import annotations

import asyncio
from typing import Any, Literal, Protocol, TypeVar, Generic

from pydantic import BaseModel, Field


ToolErrorCode = Literal[
    "input_error",
    "service_error",
    "timeout",
    "permission_denied",
]


class ToolSchema(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


class ToolError(BaseModel):
    code: ToolErrorCode
    message: str


TData = TypeVar("TData")


class ToolResult(BaseModel, Generic[TData]):
    success: bool
    data: TData | None = None
    error: ToolError | None = None

    @property
    def ok(self) -> bool:
        """
        兼容之前 Python 代码里使用 result.ok 的写法。
        新代码推荐统一使用 result.success。
        """
        return self.success

    @classmethod
    def ok_result(cls, data: TData | None = None) -> ToolResult[TData]:
        return cls(success=True, data=data)

    @classmethod
    def input_error(cls, message: str) -> ToolResult[Any]:
        return cls(
            success=False,
            error=ToolError(
                code="input_error",
                message=message,
            ),
        )

    @classmethod
    def service_error(cls, message: str) -> ToolResult[Any]:
        return cls(
            success=False,
            error=ToolError(
                code="service_error",
                message=message,
            ),
        )

    @classmethod
    def timeout(cls, message: str = "Tool execution timed out") -> ToolResult[Any]:
        return cls(
            success=False,
            error=ToolError(
                code="timeout",
                message=message,
            ),
        )

    @classmethod
    def permission_denied(cls, message: str) -> ToolResult[Any]:
        return cls(
            success=False,
            error=ToolError(
                code="permission_denied",
                message=message,
            ),
        )


class ToolContext(BaseModel):
    """
    Tool 运行时上下文
    {
      session: Session;
      queryEngine: QueryEngine;
      knowledgeBase: KnowledgeBase;
      abortSignal: AbortSignal;
    }
    后续如果 session / knowledge_base 类型稳定，可以再换成强类型。
    """

    session: Any | None = None
    query_engine: Any | None = None
    knowledge_base: Any | None = None

    # Python 中没有 AbortSignal，通常用 asyncio.Event 或任务取消机制表达。
    cancellation_event: asyncio.Event | None = None

    # 额外运行时信息，例如 workspace_root、user_id、trace_id。
    workspace_root: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


TInput = TypeVar("TInput")
TOutput = TypeVar("TOutput")


class Tool(Protocol, Generic[TInput, TOutput]):
    name: str
    description: str
    parameters: dict[str, Any]

    async def execute(
        self,
        input: TInput,
        ctx: ToolContext,
    ) -> ToolResult[TOutput]:
        ...