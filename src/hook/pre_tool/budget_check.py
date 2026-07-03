from __future__ import annotations

from dataclasses import dataclass

from hook.types import Hook, HookContext, HookOutcome, HookTiming
from query_engine.token_counter import TokenCounter


@dataclass
class BudgetCheckHook:
    token_counter: TokenCounter
    name: str = "budget-check"
    timing: HookTiming = "pre-tool"
    priority: int = 30
    enabled: bool = True

    async def execute(self, ctx: HookContext) -> HookOutcome:
        del ctx
        check = self.token_counter.check_budget()

        if not check.ok:
            return {
                "action": "block",
                "reason": (
                    f"Budget exceeded: {check.reason}. "
                    "Use /budget to check or /config to increase limit."
                ),
            }

        return {"action": "continue"}


def create_budget_check_hook(token_counter: TokenCounter) -> Hook:
    return BudgetCheckHook(token_counter)
