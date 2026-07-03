from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from agent.dispatcher import Dispatcher
from context.manager import ContextManager
from core.tools import ToolCall
from hook.pipeline import HookPipeline
from hook.types import HookContext, HookOutcome, HookTiming
from tools.types import ToolResult


@dataclass
class FakeHook:
    name: str
    timing: HookTiming
    priority: int
    outcome: HookOutcome
    enabled: bool = True

    async def execute(self, ctx: HookContext) -> HookOutcome:
        return self.outcome


@dataclass
class CapturingHook:
    name: str
    timing: HookTiming
    priority: int
    enabled: bool = True
    contexts: list[HookContext] = field(default_factory=list)

    async def execute(self, ctx: HookContext) -> HookOutcome:
        self.contexts.append(ctx)
        return {"action": "continue"}


class FakeRegistry:
    def __init__(
        self,
        result: ToolResult[Any] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result or ToolResult.ok_result()
        self.error = error
        self.calls: list[tuple[str, dict[str, Any], Any]] = []

    def get_schemas(self):
        return []

    async def execute(self, name, input, ctx):
        self.calls.append((name, input, ctx))
        if self.error is not None:
            raise self.error
        return self.result


def session() -> dict[str, Any]:
    return {
        "id": "session-1",
        "progress": {"total": 1, "done": 0, "current": 1, "phase": "test"},
        "abort_controller": asyncio.Event(),
        "context_manager": ContextManager(),
    }


def dispatcher(registry: FakeRegistry, hooks: HookPipeline) -> Dispatcher:
    return Dispatcher(  # type: ignore[arg-type]
        registry,
        hooks,
        query_engine=SimpleNamespace(),  # type: ignore[arg-type]
        knowledge_base="kb",
        workspace_root="/workspace",
    )


@pytest.mark.asyncio
async def test_dispatcher_uses_modified_input_and_runs_post_hooks() -> None:
    registry = FakeRegistry(ToolResult.ok_result({"raw": True}))
    hooks = HookPipeline()
    hooks.register(
        FakeHook(
            "modify-input",
            "pre-tool",
            10,
            {"action": "modify_input", "input": {"sanitized": True}},
        )
    )
    post = CapturingHook("capture", "post-tool", 10)
    hooks.register(post)
    tool_call = ToolCall(
        id="call-1",
        name="demo",
        input={"secret": "value"},
    )

    result = await dispatcher(registry, hooks).execute(
        tool_call,
        session(),  # type: ignore[arg-type]
    )

    assert result.data == {"raw": True}
    assert registry.calls[0][0:2] == ("demo", {"sanitized": True})
    tool_context = registry.calls[0][2]
    assert tool_context.session["id"] == "session-1"
    assert tool_context.knowledge_base == "kb"
    assert tool_context.workspace_root == "/workspace"
    assert isinstance(tool_context.metadata["toolStartTime"], int)
    assert post.contexts[0].result is result
    assert tool_call.arguments == {"secret": "value"}


@pytest.mark.asyncio
async def test_dispatcher_does_not_execute_blocked_tool() -> None:
    registry = FakeRegistry()
    hooks = HookPipeline()
    hooks.register(
        FakeHook(
            "block",
            "pre-tool",
            10,
            {"action": "block", "reason": "denied"},
        )
    )

    result = await dispatcher(registry, hooks).execute(
        ToolCall(id="call-1", name="demo", input={}),
        session(),  # type: ignore[arg-type]
    )

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "permission_denied"
    assert result.error.message == "denied"
    assert registry.calls == []


@pytest.mark.asyncio
async def test_dispatcher_returns_post_hook_modified_result() -> None:
    registry = FakeRegistry(ToolResult.ok_result({"large": True}))
    hooks = HookPipeline()
    replacement = ToolResult.ok_result({"compressed": True})
    hooks.register(
        FakeHook(
            "modify-result",
            "post-tool",
            10,
            {"action": "modify_result", "result": replacement},
        )
    )

    result = await dispatcher(registry, hooks).execute(
        ToolCall(id="call-1", name="demo", input={}),
        session(),  # type: ignore[arg-type]
    )

    assert result is replacement


@pytest.mark.asyncio
async def test_dispatcher_converts_tool_exception_and_still_runs_post_hooks() -> None:
    registry = FakeRegistry(error=RuntimeError("boom"))
    hooks = HookPipeline()
    post = CapturingHook("capture", "post-tool", 10)
    hooks.register(post)

    result = await dispatcher(registry, hooks).execute(
        ToolCall(id="call-1", name="demo", input={}),
        session(),  # type: ignore[arg-type]
    )

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "service_error"
    assert "boom" in result.error.message
    assert post.contexts[0].result is result


@pytest.mark.asyncio
async def test_dispatcher_extracts_current_dimension_for_post_hooks() -> None:
    registry = FakeRegistry()
    hooks = HookPipeline()
    post = CapturingHook("capture", "post-tool", 10)
    hooks.register(post)

    await dispatcher(registry, hooks).execute(
        ToolCall(
            id="call-1",
            name="analyze_content",
            input={"referenceAnswers": [{"dimension": " system-design "}]},
        ),
        session(),  # type: ignore[arg-type]
    )

    assert post.contexts[0].metadata["currentDimension"] == "system-design"
