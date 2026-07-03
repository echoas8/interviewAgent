from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from core.tools import ToolCall
from hook.pre_tool import (
    create_budget_check_hook,
    create_permission_check_hook,
    input_sanitize_hook,
)
from hook.types import HookContext
from permission.types import PermissionDecision, PermissionRule
from query_engine.token_counter import BudgetCheck


def context(input: dict[str, Any] | None = None) -> HookContext:
    return HookContext(
        tool_call=ToolCall(
            name="demo",
            id="call-1",
            input=input or {},
        ),
        session={"id": "session-1"},  # type: ignore[typeddict-item]
    )


def decision(allowed: bool, reason: str = "test rule") -> PermissionDecision:
    return PermissionDecision(
        allowed=allowed,
        rule=PermissionRule(
            id="test",
            name="test",
            match={"type": "tool_name", "pattern": "demo"},
            level="low",
            action="allow" if allowed else "deny",
            reason=reason,
        ),
        timestamp="now",
    )


@dataclass
class FakeGate:
    result: PermissionDecision
    call: tuple[dict[str, object], str] | None = None

    async def check_tool(
        self,
        tool_call: dict[str, object],
        session_id: str,
    ) -> PermissionDecision:
        self.call = (tool_call, session_id)
        return self.result


@pytest.mark.asyncio
async def test_permission_check_passes_and_shares_decision() -> None:
    allowed = decision(True)
    gate = FakeGate(allowed)
    hook = create_permission_check_hook(gate)  # type: ignore[arg-type]
    ctx = context({"query": "hello"})

    assert await hook.execute(ctx) == {"action": "continue"}
    assert gate.call == (
        {"name": "demo", "input": {"query": "hello"}},
        "session-1",
    )
    assert ctx.metadata["permissionDecision"] is allowed


@pytest.mark.asyncio
async def test_permission_check_blocks_denied_call() -> None:
    hook = create_permission_check_hook(  # type: ignore[arg-type]
        FakeGate(decision(False, "dangerous operation"))
    )

    assert await hook.execute(context()) == {
        "action": "block",
        "reason": "Permission denied: dangerous operation",
    }


@pytest.mark.asyncio
async def test_input_sanitize_redacts_top_level_phone_and_email() -> None:
    original_nested = {"email": "nested@example.com"}
    ctx = context(
        {
            "text": "Call 13812345678 or mail user.name@example.com",
            "nested": original_nested,
            "count": 2,
        }
    )

    outcome = await input_sanitize_hook.execute(ctx)

    assert outcome == {
        "action": "modify_input",
        "input": {
            "text": "Call ***PHONE*** or mail ***EMAIL***",
            "nested": original_nested,
            "count": 2,
        },
    }
    assert ctx.tool_call.arguments["text"] == (
        "Call 13812345678 or mail user.name@example.com"
    )


@pytest.mark.asyncio
async def test_input_sanitize_continues_when_unchanged() -> None:
    assert await input_sanitize_hook.execute(context({"text": "safe"})) == {
        "action": "continue"
    }


@dataclass
class FakeTokenCounter:
    result: BudgetCheck

    def check_budget(self) -> BudgetCheck:
        return self.result


@pytest.mark.asyncio
async def test_budget_check_passes_with_available_budget() -> None:
    hook = create_budget_check_hook(  # type: ignore[arg-type]
        FakeTokenCounter(BudgetCheck(ok=True))
    )
    assert await hook.execute(context()) == {"action": "continue"}


@pytest.mark.asyncio
async def test_budget_check_blocks_when_budget_is_exceeded() -> None:
    hook = create_budget_check_hook(  # type: ignore[arg-type]
        FakeTokenCounter(BudgetCheck(ok=False, reason="Input token limit reached"))
    )
    assert await hook.execute(context()) == {
        "action": "block",
        "reason": (
            "Budget exceeded: Input token limit reached. "
            "Use /budget to check or /config to increase limit."
        ),
    }


def test_pre_tool_hook_defaults() -> None:
    gate_hook = create_permission_check_hook(  # type: ignore[arg-type]
        FakeGate(decision(True))
    )
    budget_hook = create_budget_check_hook(  # type: ignore[arg-type]
        FakeTokenCounter(BudgetCheck(ok=True))
    )

    assert (gate_hook.name, gate_hook.timing, gate_hook.priority, gate_hook.enabled) == (
        "permission-check",
        "pre-tool",
        10,
        True,
    )
    assert (
        input_sanitize_hook.name,
        input_sanitize_hook.timing,
        input_sanitize_hook.priority,
        input_sanitize_hook.enabled,
    ) == ("input-sanitize", "pre-tool", 20, True)
    assert (
        budget_hook.name,
        budget_hook.timing,
        budget_hook.priority,
        budget_hook.enabled,
    ) == ("budget-check", "pre-tool", 30, True)
