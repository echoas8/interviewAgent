from __future__ import annotations

from dataclasses import dataclass

from hook.types import HookContext, HookOutcome, HookTiming


@dataclass
class ProgressUpdateHook:
    name: str = "progress-update"
    timing: HookTiming = "post-tool"
    priority: int = 40
    enabled: bool = True

    async def execute(self, ctx: HookContext) -> HookOutcome:
        result = ctx.result
        if (
            ctx.tool_call.name == "analyze_content"
            and result is not None
            and result.success
        ):
            progress = ctx.session["progress"]
            done = progress["done"]
            total = progress["total"]
            ctx.session["progress"] = {
                **progress,
                "done": done + 1,
                "current": done + 2,
                "phase": f"诊断中 ({done + 1}/{total})",
            }

        return {"action": "continue"}


progress_update_hook = ProgressUpdateHook()
