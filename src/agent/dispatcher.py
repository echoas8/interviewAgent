from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from core.tools import ToolCall
from hook.pipeline import HookPipeline
from hook.types import HookContext
from query_engine.engine import QueryEngine
from session.types import Session
from tools.registry import ToolRegistry
from tools.types import ToolContext, ToolResult, ToolSchema


class Dispatcher:
    """The single execution boundary around all agent tool calls."""

    def __init__(
        self,
        registry: ToolRegistry,
        hooks: HookPipeline,
        *,
        query_engine: QueryEngine,
        knowledge_base: Any | None = None,
        workspace_root: str | None = None,
    ) -> None:
        self.registry = registry
        self.hooks = hooks
        self.query_engine = query_engine
        self.knowledge_base = knowledge_base
        self.workspace_root = workspace_root or str(Path.cwd())

    def get_schemas(self) -> list[ToolSchema]:
        return self.registry.get_schemas()

    async def execute(
        self,
        tool_call: ToolCall,
        session: Session,
    ) -> ToolResult[Any]:
        metadata: dict[str, Any] = {
            "toolStartTime": int(time.time() * 1_000),
        }
        dimension = _current_dimension(tool_call.arguments)
        if dimension is not None:
            metadata["currentDimension"] = dimension

        ctx = HookContext(
            tool_call=tool_call.model_copy(deep=True),
            session=session,
            metadata=metadata,
        )

        pre_outcome = await self.hooks.run_pre(ctx)
        if pre_outcome["action"] == "block":
            return ToolResult.permission_denied(pre_outcome["reason"])

        tool_context = ToolContext(
            session=session,
            query_engine=self.query_engine,
            knowledge_base=self.knowledge_base,
            cancellation_event=session["abort_controller"],
            workspace_root=self.workspace_root,
            metadata=ctx.metadata,
        )

        try:
            result = await self.registry.execute(
                ctx.tool_call.name,
                ctx.tool_call.arguments,
                tool_context,
            )
        except Exception as exc:
            result = ToolResult.service_error(
                f"{ctx.tool_call.name} failed outside tool boundary: {exc}"
            )

        ctx.result = result
        await self.hooks.run_post(ctx)
        assert ctx.result is not None
        return ctx.result


def _current_dimension(tool_input: dict[str, Any]) -> str | None:
    references = tool_input.get("referenceAnswers")
    if not isinstance(references, list) or not references:
        return None
    first = references[0]
    if not isinstance(first, dict):
        return None
    dimension = first.get("dimension")
    if not isinstance(dimension, str) or not dimension.strip():
        return None
    return dimension.strip()
