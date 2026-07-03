"""Permission gate implementation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from .audit import AuditLogger
from .classifier import RiskClassifier
from .confirm import ConfirmationHandler, PermissionConfirm
from .rules import DEFAULT_RULES
from .types import ConfirmRequest, PermissionDecision, PermissionRule


def _now() -> str:
    return datetime.now(UTC).isoformat()


class PermissionGate:
    def __init__(
        self,
        rules: Sequence[PermissionRule] | None = None,
        confirm: ConfirmationHandler | None = None,
        audit: AuditLogger | None = None,
    ) -> None:
        self.rules = list(DEFAULT_RULES if rules is None else rules)
        self.classifier = RiskClassifier(self.rules)
        self.approval_cache: dict[str, bool] = {}
        self.confirm = confirm or PermissionConfirm()
        self.audit = audit or AuditLogger()

    async def check_tool(
        self,
        tool_call: Mapping[str, object],
        session_id: str,
    ) -> PermissionDecision:
        name = str(tool_call["name"])
        raw_input = tool_call.get("input", {})
        tool_input = dict(raw_input) if isinstance(raw_input, Mapping) else {}
        normalized = {"name": name, "input": tool_input}
        rule = self.classifier.find_matching_rule(name, tool_input)

        if rule is None:
            rule = PermissionRule(
                id="default-deny",
                name="默认拒绝",
                match={"type": "tool_name", "pattern": "*"},
                level="critical",
                action="deny",
                reason="无匹配规则",
            )
            decision = PermissionDecision(False, rule, _now())
            self.audit.log(session_id, normalized, decision)
            return decision

        if rule.action == "allow":
            decision = PermissionDecision(True, rule, _now(), "rule")
        elif rule.action == "deny":
            decision = PermissionDecision(False, rule, _now())
        elif rule.action == "confirm":
            decision = await self._handle_confirm(rule, normalized)
        else:
            decision = PermissionDecision(False, rule, _now())

        self.audit.log(session_id, normalized, decision)
        return decision

    def add_rule(self, rule: PermissionRule) -> None:
        self.rules.insert(0, rule)

    def clear_approval_cache(self) -> None:
        self.approval_cache.clear()

    async def _handle_confirm(
        self,
        rule: PermissionRule,
        tool_call: Mapping[str, object],
    ) -> PermissionDecision:
        name = str(tool_call["name"])
        cache_key = f"{rule.id}:{name}"
        if rule.remember_approval and cache_key in self.approval_cache:
            return PermissionDecision(
                self.approval_cache[cache_key], rule, _now(), "remembered"
            )

        result = await self.confirm.ask(
            ConfirmRequest(
                tool_name=name,
                reason=rule.reason,
                level=rule.level,
                details=self._format_tool_details(tool_call),
            )
        )
        allowed = result == "approved"
        if rule.remember_approval:
            self.approval_cache[cache_key] = allowed
        return PermissionDecision(allowed, rule, _now(), "user")

    @staticmethod
    def _format_tool_details(tool_call: Mapping[str, object]) -> str:
        raw_input = tool_call.get("input", {})
        items = raw_input.items() if isinstance(raw_input, Mapping) else ()
        args = "\n".join(f"  {key}: {str(value)[:100]}" for key, value in items)
        return f"工具: {tool_call['name']}\n参数:\n{args}"

    checkTool = check_tool
    addRule = add_rule
    clearApprovalCache = clear_approval_cache
