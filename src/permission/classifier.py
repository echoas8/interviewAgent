"""Find the first permission rule matching a tool call."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .rules import DEFAULT_RULES
from .types import PatternValue, PermissionRule


def _matches_pattern(value: object, pattern: PatternValue) -> bool:
    text = str(value)
    if isinstance(pattern, str):
        return text == pattern
    return pattern.search(text) is not None


class RiskClassifier:
    """Select the first tool rule from an ordered rule set."""

    def __init__(self, rules: Sequence[PermissionRule] = DEFAULT_RULES) -> None:
        self.rules = rules

    def find_matching_rule(
        self,
        tool_name: str,
        tool_args: Mapping[str, object] | None = None,
    ) -> PermissionRule | None:
        """Return the first matching rule, or ``None`` when no rule matches."""
        args = tool_args or {}
        for rule in self.rules:
            if self._matches_rule(rule, tool_name, args):
                return rule
        return None

    @staticmethod
    def _matches_rule(
        rule: PermissionRule,
        tool_name: str,
        tool_args: Mapping[str, object],
    ) -> bool:
        matcher = rule.match
        if matcher["type"] == "tool_name":
            return _matches_pattern(tool_name, matcher["pattern"])
        if matcher["type"] == "tool_arg":
            return (
                tool_name == matcher["tool"]
                and matcher["arg"] in tool_args
                and _matches_pattern(tool_args[matcher["arg"]], matcher["pattern"])
            )
        # Operation rules require an explicit operation-aware entry point.
        return False
