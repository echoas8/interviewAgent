from __future__ import annotations

from dataclasses import dataclass

from hook.types import Hook, HookContext, HookOutcome, HookTiming
from memory.triggers import MemoryTriggers


@dataclass
class MemoryTriggerHook:
    triggers: MemoryTriggers
    name: str = "memory-trigger"
    timing: HookTiming = "post-tool"
    priority: int = 30
    enabled: bool = True

    async def execute(self, ctx: HookContext) -> HookOutcome:
        result = ctx.result

        if (
            ctx.tool_call.name == "analyze_content"
            and result is not None
            and result.success
        ):
            self.triggers.after_single_question(
                str(ctx.tool_call.arguments.get("question", "")),
                result.data,
                ctx.metadata.get("currentDimension"),  # type: ignore[arg-type]
            )

        if (
            ctx.tool_call.name == "generate_report"
            and result is not None
            and result.success
        ):
            self.triggers.after_diagnosis(result.data)

        return {"action": "continue"}


def create_memory_trigger_hook(triggers: MemoryTriggers) -> Hook:
    return MemoryTriggerHook(triggers)
