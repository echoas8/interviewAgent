# src/interview_diagnosis_agent/query_engine/token_counter.py

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from query_engine.config_loader import load_yaml_config
from query_engine.provider import TokenUsage


@dataclass(frozen=True)
class ModelPricing:
    input_per_token: float
    output_per_token: float
    cached_input_per_token: float | None = None


@dataclass
class TokenSpent:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_cost: float = 0.0
    requests: int = 0


@dataclass
class TokenBudget:
    max_input_tokens: int = 500_000
    max_output_tokens: int = 100_000
    max_total_cost: float = 1.0
    spent: TokenSpent = field(default_factory=TokenSpent)


@dataclass(frozen=True)
class BudgetCheck:
    ok: bool
    reason: str | None = None


def load_default_pricing(
    config_dir: str | Path | None = None,
) -> dict[str, ModelPricing]:
    data = load_yaml_config("pricing.yaml", config_dir=config_dir)
    pricing = data.get("pricing", data)

    if not isinstance(pricing, dict):
        raise ValueError("pricing.yaml must define a 'pricing' mapping")

    return {
        str(model_key): _model_pricing_from_config(model_key, value)
        for model_key, value in pricing.items()
    }


def _model_pricing_from_config(model_key: object, value: Any) -> ModelPricing:
    if not isinstance(value, dict):
        raise ValueError(f"Pricing entry must be a mapping: {model_key!r}")

    return ModelPricing(
        input_per_token=_read_rate(
            value,
            per_token_key="input_per_token",
            per_million_key="input_per_1m_tokens",
            required=True,
        ),
        output_per_token=_read_rate(
            value,
            per_token_key="output_per_token",
            per_million_key="output_per_1m_tokens",
            required=True,
        ),
        cached_input_per_token=_read_rate(
            value,
            per_token_key="cached_input_per_token",
            per_million_key="cached_input_per_1m_tokens",
            required=False,
        ),
    )


def _read_rate(
    value: dict[str, Any],
    *,
    per_token_key: str,
    per_million_key: str,
    required: bool,
) -> float | None:
    if per_token_key in value:
        raw_rate = value[per_token_key]
        divisor = 1.0
    elif per_million_key in value:
        raw_rate = value[per_million_key]
        divisor = 1_000_000.0
    elif required:
        raise ValueError(
            f"Pricing entry missing '{per_token_key}' or '{per_million_key}'"
        )
    else:
        return None

    if raw_rate is None and not required:
        return None
    if not isinstance(raw_rate, int | float):
        raise ValueError(f"Pricing rate must be numeric: {raw_rate!r}")

    return float(raw_rate) / divisor


class TokenCounter:
    def __init__(
        self,
        budget: TokenBudget | None = None,
        *,
        pricing: dict[str, ModelPricing] | None = None,
        config_dir: str | Path | None = None,
    ) -> None:
        self.budget = budget or TokenBudget()
        self.pricing = pricing or load_default_pricing(config_dir)

    def record(
        self,
        usage: TokenUsage,
        provider: str,
        *,
        model: str | None = None,
    ) -> None:
        self.budget.spent.input_tokens += usage.input_tokens
        self.budget.spent.output_tokens += usage.output_tokens
        self.budget.spent.cache_read_tokens += usage.cache_read_tokens or 0
        self.budget.spent.cache_write_tokens += usage.cache_write_tokens or 0
        self.budget.spent.total_cost += self.calculate_cost(
            usage,
            provider=provider,
            model=model,
        )
        self.budget.spent.requests += 1

    def check_budget(self) -> BudgetCheck:
        spent = self.budget.spent

        if spent.total_cost >= self.budget.max_total_cost:
            return BudgetCheck(
                ok=False,
                reason=f"Cost limit reached: ${spent.total_cost:.4f}",
            )

        if spent.input_tokens >= self.budget.max_input_tokens:
            return BudgetCheck(
                ok=False,
                reason="Input token limit reached",
            )

        if spent.output_tokens >= self.budget.max_output_tokens:
            return BudgetCheck(
                ok=False,
                reason="Output token limit reached",
            )

        return BudgetCheck(ok=True)

    def assert_budget(self) -> None:
        check = self.check_budget()
        if not check.ok:
            raise TokenBudgetExceeded(check.reason or "Token budget exceeded")

    def get_summary(self) -> str:
        spent = self.budget.spent

        return (
            f"Requests: {spent.requests} | "
            f"Tokens: {spent.input_tokens}in + {spent.output_tokens}out | "
            f"Cache: {spent.cache_read_tokens}read + {spent.cache_write_tokens}write | "
            f"Cost: ${spent.total_cost:.4f}"
        )

    def calculate_cost(
        self,
        usage: TokenUsage,
        *,
        provider: str,
        model: str | None = None,
    ) -> float:
        pricing = self._resolve_pricing(provider=provider, model=model)

        cache_read_tokens = usage.cache_read_tokens or 0
        non_cached_input_tokens = max(0, usage.input_tokens - cache_read_tokens)

        input_cost = non_cached_input_tokens * pricing.input_per_token

        if cache_read_tokens > 0:
            cached_rate = pricing.cached_input_per_token or pricing.input_per_token
            input_cost += cache_read_tokens * cached_rate

        output_cost = usage.output_tokens * pricing.output_per_token

        return input_cost + output_cost

    def snapshot(self) -> TokenBudget:
        return TokenBudget(
            max_input_tokens=self.budget.max_input_tokens,
            max_output_tokens=self.budget.max_output_tokens,
            max_total_cost=self.budget.max_total_cost,
            spent=TokenSpent(
                input_tokens=self.budget.spent.input_tokens,
                output_tokens=self.budget.spent.output_tokens,
                cache_read_tokens=self.budget.spent.cache_read_tokens,
                cache_write_tokens=self.budget.spent.cache_write_tokens,
                total_cost=self.budget.spent.total_cost,
                requests=self.budget.spent.requests,
            ),
        )

    def _resolve_pricing(
        self,
        *,
        provider: str,
        model: str | None,
    ) -> ModelPricing:
        if model is not None:
            model_key = f"{provider}:{model}"
            if model_key in self.pricing:
                return self.pricing[model_key]

        if provider in self.pricing:
            return self.pricing[provider]

        return self.pricing["claude"]


class TokenBudgetExceeded(RuntimeError):
    pass
