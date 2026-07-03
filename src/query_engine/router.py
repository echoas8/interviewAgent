# src/interview_diagnosis_agent/query_engine/router.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from query_engine.config_loader import load_yaml_config


@dataclass(frozen=True)
class RouteRule:
    task: str
    provider: str
    model: str
    reason: str


@dataclass(frozen=True)
class RouteDecision:
    task: str
    provider: str
    model: str
    reason: str
    is_default: bool = False


def load_default_routes(
    config_dir: str | Path | None = None,
) -> tuple[RouteRule, ...]:
    data = load_yaml_config("routes.yaml", config_dir=config_dir)
    routes = data.get("routes")

    if not isinstance(routes, list):
        raise ValueError("routes.yaml must define a 'routes' list")

    return tuple(_route_rule_from_config(route) for route in routes)


def load_default_fallback_rule(
    config_dir: str | Path | None = None,
) -> RouteRule:
    data = load_yaml_config("routes.yaml", config_dir=config_dir)
    fallback = data.get("fallback")

    if not isinstance(fallback, dict):
        raise ValueError("routes.yaml must define a 'fallback' mapping")

    return _route_rule_from_config(fallback)


def _route_rule_from_config(value: Any) -> RouteRule:
    if not isinstance(value, dict):
        raise ValueError(f"Route rule must be a mapping: {value!r}")

    try:
        task = value["task"]
        provider = value["provider"]
        model = value["model"]
        reason = value["reason"]
    except KeyError as exc:
        raise ValueError(f"Route rule missing required field: {exc.args[0]}") from exc

    if not all(isinstance(item, str) for item in (task, provider, model, reason)):
        raise ValueError(f"Route rule fields must be strings: {value!r}")

    return RouteRule(
        task=task,
        provider=provider,
        model=model,
        reason=reason,
    )


class ModelRouter:
    def __init__(
        self,
        rules: list[RouteRule] | tuple[RouteRule, ...] | None = None,
        *,
        fallback_rule: RouteRule | None = None,
        config_dir: str | Path | None = None,
    ) -> None:
        self._rules: dict[str, RouteRule] = {
            rule.task: rule for rule in (rules or load_default_routes(config_dir))
        }
        self._fallback_rule = fallback_rule or load_default_fallback_rule(config_dir)

    def resolve(self, task: str) -> RouteDecision:
        rule = self._rules.get(task)

        if rule is None:
            return RouteDecision(
                task=task,
                provider=self._fallback_rule.provider,
                model=self._fallback_rule.model,
                reason=self._fallback_rule.reason,
                is_default=True,
            )

        return RouteDecision(
            task=task,
            provider=rule.provider,
            model=rule.model,
            reason=rule.reason,
            is_default=False,
        )

    def add_rule(self, rule: RouteRule, *, replace: bool = False) -> None:
        if rule.task in self._rules and not replace:
            raise ValueError(f"Route rule already exists for task: {rule.task}")

        self._rules[rule.task] = rule

    def remove_rule(self, task: str) -> None:
        self._rules.pop(task, None)

    def list_rules(self) -> list[RouteRule]:
        return list(self._rules.values())
