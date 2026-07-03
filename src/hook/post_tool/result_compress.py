from __future__ import annotations

import json
from dataclasses import dataclass

from context.compressor import Compressor
from hook.types import Hook, HookContext, HookOutcome, HookTiming


@dataclass
class ResultCompressHook:
    compressor: Compressor
    max_tokens: int = 1_000
    name: str = "result-compress"
    timing: HookTiming = "post-tool"
    priority: int = 20
    enabled: bool = True

    async def execute(self, ctx: HookContext) -> HookOutcome:
        result = ctx.result
        if result is None or not result.data:
            return {"action": "continue"}

        raw = json.dumps(
            result.data,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        estimated_tokens = (len(raw) + 3) // 4
        if estimated_tokens <= self.max_tokens:
            return {"action": "continue"}

        compressed = self.compressor.compress_tool_output(raw, self.max_tokens)
        return {
            "action": "modify_result",
            "result": result.model_copy(update={"data": json.loads(compressed)}),
        }


def create_result_compress_hook(
    compressor: Compressor,
    max_tokens: int = 1_000,
) -> Hook:
    return ResultCompressHook(compressor, max_tokens)
