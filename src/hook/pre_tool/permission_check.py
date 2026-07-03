from __future__ import annotations

from dataclasses import dataclass

from hook.types import Hook, HookContext, HookOutcome, HookTiming
from permission.gate import PermissionGate


@dataclass
class PermissionCheckHook:
    gate: PermissionGate
    name: str = "permission-check"
    timing: HookTiming = "pre-tool"
    priority: int = 10
    enabled: bool = True

    async def execute(self, ctx: HookContext) -> HookOutcome:
        decision = await self.gate.check_tool(
            {
                "name": ctx.tool_call.name,
                "input": ctx.tool_call.arguments,
            },
            ctx.session["id"],
        )

        if not decision.allowed:
            return {
                "action": "block",
                "reason": f"Permission denied: {decision.rule.reason}",
            }

        ctx.metadata["permissionDecision"] = decision
        return {"action": "continue"}


def create_permission_check_hook(gate: PermissionGate) -> Hook:
    return PermissionCheckHook(gate)
