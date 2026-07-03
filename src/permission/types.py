

"""Permission system data types."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Pattern, TypedDict, TypeAlias

RiskLevel: TypeAlias = Literal["low", "medium", "high", "critical"]
PermissionAction: TypeAlias = Literal["allow", "confirm", "deny"]
ConfirmResult: TypeAlias = Literal["approved", "denied", "timeout"]
ConfirmedBy: TypeAlias = Literal["rule", "user", "remembered"]
PatternValue: TypeAlias = str | Pattern[str]


class ToolNameMatcher(TypedDict):
    type: Literal["tool_name"]
    pattern: PatternValue


class ToolArgMatcher(TypedDict):
    type: Literal["tool_arg"]
    tool: str
    arg: str
    pattern: PatternValue


class OperationMatcher(TypedDict):
    type: Literal["operation"]
    category: str


RuleMatcher: TypeAlias = ToolNameMatcher | ToolArgMatcher | OperationMatcher


class ToolCall(TypedDict):
    name: str
    input: dict[str, object]


@dataclass(frozen=True, slots=True)
class ConfirmRequest:
    tool_name: str
    reason: str
    level: RiskLevel
    details: str


@dataclass(frozen=True, slots=True)
class PermissionRule:
    id: str
    name: str
    match: RuleMatcher
    level: RiskLevel
    action: PermissionAction
    reason: str
    remember_approval: bool = False

    @property
    def rememberApproval(self) -> bool:  # noqa: N802 - TypeScript compatibility
        """Compatibility alias for the original TypeScript field name."""
        return self.remember_approval


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    allowed: bool
    rule: PermissionRule
    timestamp: str
    confirmed_by: ConfirmedBy | None = None

    @property
    def confirmedBy(self) -> ConfirmedBy | None:  # noqa: N802
        return self.confirmed_by


@dataclass(frozen=True, slots=True)
class AuditEntry:
    id: str
    session_id: str
    tool_name: str
    tool_args: dict[str, object]
    decision: PermissionDecision
    timestamp: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        data = asdict(self)
        data["sessionId"] = data.pop("session_id")
        data["toolName"] = data.pop("tool_name")
        data["toolArgs"] = data.pop("tool_args")
        decision = data["decision"]
        if isinstance(decision, dict):
            decision["confirmedBy"] = decision.pop("confirmed_by")
            rule = decision.get("rule")
            if isinstance(rule, dict):
                rule["rememberApproval"] = rule.pop("remember_approval")
                matcher = rule.get("match")
                if isinstance(matcher, dict) and hasattr(matcher.get("pattern"), "pattern"):
                    matcher["pattern"] = matcher["pattern"].pattern
        return data
