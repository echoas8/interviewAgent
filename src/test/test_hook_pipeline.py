from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pytest

from core.tools import ToolCall
from hook.pipeline import HookPipeline
from hook.types import HookContext, HookOutcome, HookTiming
from tools.types import ToolResult


@dataclass
class FakeHook:
    name: str
    timing: HookTiming
    priority: int
    outcome: HookOutcome | Exception
    enabled: bool = True
    calls: list[str] = field(default_factory=list)
    on_execute: Callable[[HookContext], None] | None = None

    async def execute(self, ctx: HookContext) -> HookOutcome:
        self.calls.append(self.name)
        if self.on_execute is not None:
            self.on_execute(ctx)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def context() -> HookContext:
    return HookContext(
        tool_call=ToolCall(
            name="demo",
            id="call-1",
            input={"value": 1},
        ),
        session={},  # type: ignore[typeddict-item]
    )


@pytest.mark.asyncio
async def test_runs_enabled_hooks_for_timing_in_priority_order() -> None:
    pipeline = HookPipeline()
    calls: list[str] = []
    post = FakeHook("post", "post-tool", 0, {"action": "continue"})
    later = FakeHook("later", "pre-tool", 20, {"action": "continue"})
    earlier = FakeHook("earlier", "pre-tool", 10, {"action": "continue"})
    later.on_execute = lambda _: calls.append("later")
    earlier.on_execute = lambda _: calls.append("earlier")

    pipeline.register(later)
    pipeline.register(post)
    pipeline.register(earlier)
    pipeline.disable("post")

    assert await pipeline.run_pre(context()) == {"action": "continue"}
    assert calls == ["earlier", "later"]
    assert post.calls == []


@pytest.mark.asyncio
async def test_applies_input_and_result_modifications_to_context() -> None:
    pipeline = HookPipeline()
    result = ToolResult.ok_result({"changed": True})
    pipeline.register(
        FakeHook(
            "input",
            "pre-tool",
            0,
            {"action": "modify_input", "input": {"value": 2}},
        )
    )
    pipeline.register(
        FakeHook(
            "result",
            "post-tool",
            0,
            {"action": "modify_result", "result": result},
        )
    )
    ctx = context()

    await pipeline.run_pre(ctx)
    await pipeline.run_post(ctx)

    assert ctx.tool_call.arguments == {"value": 2}
    assert ctx.result is result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal", "expected"),
    [
        ({"action": "block", "reason": "denied"}, {"action": "block", "reason": "denied"}),
        ({"action": "skip"}, {"action": "continue"}),
    ],
)
async def test_terminal_outcomes_skip_remaining_hooks(
    terminal: HookOutcome,
    expected: HookOutcome,
) -> None:
    pipeline = HookPipeline()
    first = FakeHook("first", "pre-tool", 0, terminal)
    remaining = FakeHook("remaining", "pre-tool", 1, {"action": "continue"})
    pipeline.register(remaining)
    pipeline.register(first)

    assert await pipeline.run_pre(context()) == expected
    assert remaining.calls == []


@pytest.mark.asyncio
async def test_hook_failure_does_not_interrupt_pipeline(caplog: pytest.LogCaptureFixture) -> None:
    pipeline = HookPipeline()
    failing = FakeHook("failing", "pre-tool", 0, RuntimeError("boom"))
    remaining = FakeHook("remaining", "pre-tool", 1, {"action": "continue"})
    pipeline.register(failing)
    pipeline.register(remaining)

    assert await pipeline.run_pre(context()) == {"action": "continue"}
    assert remaining.calls == ["remaining"]
    assert 'Hook "failing" failed' in caplog.text


def test_enable_disable_unregister_and_list() -> None:
    pipeline = HookPipeline()
    hook = FakeHook("demo", "pre-tool", 10, {"action": "continue"})
    pipeline.register(hook)

    pipeline.disable("demo")
    assert pipeline.list()[0].enabled is False

    pipeline.enable("demo")
    assert pipeline.list()[0].enabled is True

    pipeline.unregister("demo")
    assert pipeline.list() == []
