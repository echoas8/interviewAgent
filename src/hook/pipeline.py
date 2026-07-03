from __future__ import annotations

import logging
from dataclasses import dataclass

from hook.types import Hook, HookContext, HookOutcome, HookTiming


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class HookInfo:
    name: str
    timing: HookTiming
    priority: int
    enabled: bool


class HookPipeline:
    def __init__(self) -> None:
        self._hooks: list[Hook] = []

    def register(self, hook: Hook) -> None:
        self._hooks.append(hook)
        self._hooks.sort(key=lambda item: item.priority)

    def unregister(self, name: str) -> None:
        self._hooks = [hook for hook in self._hooks if hook.name != name]

    def enable(self, name: str) -> None:
        hook = self._find(name)
        if hook is not None:
            hook.enabled = True

    def disable(self, name: str) -> None:
        hook = self._find(name)
        if hook is not None:
            hook.enabled = False

    async def run_pre(self, ctx: HookContext) -> HookOutcome:
        return await self._run("pre-tool", ctx)

    async def run_post(self, ctx: HookContext) -> HookOutcome:
        return await self._run("post-tool", ctx)

    async def _run(self, timing: HookTiming, ctx: HookContext) -> HookOutcome:
        applicable = [
            hook
            for hook in self._hooks
            if hook.timing == timing and hook.enabled
        ]

        for hook in applicable:
            try:
                outcome = await hook.execute(ctx)
            except Exception:
                logger.exception('Hook "%s" failed', hook.name)
                continue

            match outcome["action"]:
                case "continue":
                    continue
                case "modify_input":
                    ctx.tool_call.arguments = outcome["input"]
                case "modify_result":
                    ctx.result = outcome["result"]
                case "block":
                    return outcome
                case "skip":
                    return {"action": "continue"}

        return {"action": "continue"}

    def list(self) -> list[HookInfo]:
        return [
            HookInfo(
                name=hook.name,
                timing=hook.timing,
                priority=hook.priority,
                enabled=hook.enabled,
            )
            for hook in self._hooks
        ]

    def _find(self, name: str) -> Hook | None:
        return next((hook for hook in self._hooks if hook.name == name), None)
