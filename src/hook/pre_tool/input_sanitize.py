from __future__ import annotations

import re
from dataclasses import dataclass

from hook.types import HookContext, HookOutcome, HookTiming


_PHONE_PATTERN = re.compile(r"1[3-9]\d{9}", flags=re.ASCII)
_EMAIL_PATTERN = re.compile(r"[\w.-]+@[\w.-]+\.\w+", flags=re.ASCII)


@dataclass
class InputSanitizeHook:
    name: str = "input-sanitize"
    timing: HookTiming = "pre-tool"
    priority: int = 20
    enabled: bool = True

    async def execute(self, ctx: HookContext) -> HookOutcome:
        sanitized = dict(ctx.tool_call.arguments)
        modified = False

        for key, value in sanitized.items():
            if not isinstance(value, str):
                continue

            redacted = _PHONE_PATTERN.sub("***PHONE***", value)
            redacted = _EMAIL_PATTERN.sub("***EMAIL***", redacted)
            if redacted != value:
                sanitized[key] = redacted
                modified = True

        if modified:
            return {"action": "modify_input", "input": sanitized}
        return {"action": "continue"}


input_sanitize_hook = InputSanitizeHook()
