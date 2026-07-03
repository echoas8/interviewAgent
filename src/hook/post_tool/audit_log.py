from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

from hook.types import Hook, HookContext, HookOutcome, HookTiming
from permission.audit import AuditLogger


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return str(value)


def _summarize(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        default=_json_default,
    )[:200]


@dataclass
class AuditLogHook:
    logger: AuditLogger
    name: str = "audit-log"
    timing: HookTiming = "post-tool"
    priority: int = 10
    enabled: bool = True

    async def execute(self, ctx: HookContext) -> HookOutcome:
        result = ctx.result
        self.logger.log_tool_execution(
            session_id=ctx.session["id"],
            tool_name=ctx.tool_call.name,
            input_summary=_summarize(ctx.tool_call.arguments),
            output_summary=_summarize(result) if result is not None else "no result",
            success=result.success if result is not None else False,
            timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        )
        return {"action": "continue"}


def create_audit_log_hook(logger: AuditLogger) -> Hook:
    return AuditLogHook(logger)
