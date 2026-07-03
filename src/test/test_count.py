import pytest

from query_engine.provider import TokenUsage
from query_engine.token_counter import (
    ModelPricing,
    TokenBudget,
    TokenBudgetExceeded,
    TokenCounter,
)


def test_token_counter_records_usage_and_cost() -> None:
    counter = TokenCounter(
        pricing={
            "test": ModelPricing(
                input_per_token=1.0,
                output_per_token=2.0,
            )
        }
    )

    counter.record(
        TokenUsage(
            input_tokens=3,
            output_tokens=4,
        ),
        provider="test",
    )

    spent = counter.budget.spent

    assert spent.input_tokens == 3
    assert spent.output_tokens == 4
    assert spent.total_cost == 11.0
    assert spent.requests == 1


def test_token_counter_checks_cost_budget() -> None:
    counter = TokenCounter(
        budget=TokenBudget(max_total_cost=0.01),
        pricing={
            "test": ModelPricing(
                input_per_token=1.0,
                output_per_token=1.0,
            )
        },
    )

    counter.record(
        TokenUsage(
            input_tokens=1,
            output_tokens=1,
        ),
        provider="test",
    )

    check = counter.check_budget()

    assert check.ok is False
    assert check.reason is not None


def test_token_counter_assert_budget_raises() -> None:
    counter = TokenCounter(
        budget=TokenBudget(max_total_cost=0.01),
        pricing={
            "test": ModelPricing(
                input_per_token=1.0,
                output_per_token=1.0,
            )
        },
    )

    counter.record(
        TokenUsage(
            input_tokens=1,
            output_tokens=1,
        ),
        provider="test",
    )

    with pytest.raises(TokenBudgetExceeded):
        counter.assert_budget()


def test_token_counter_uses_cached_input_price() -> None:
    counter = TokenCounter(
        pricing={
            "test": ModelPricing(
                input_per_token=10.0,
                cached_input_per_token=1.0,
                output_per_token=100.0,
            )
        }
    )

    cost = counter.calculate_cost(
        TokenUsage(
            input_tokens=10,
            output_tokens=1,
            cache_read_tokens=4,
        ),
        provider="test",
    )

    # 6 non-cached input * 10
    # 4 cached input * 1
    # 1 output * 100
    assert cost == 164.0


def test_token_counter_prefers_model_specific_pricing() -> None:
    counter = TokenCounter(
        pricing={
            "test": ModelPricing(
                input_per_token=100.0,
                output_per_token=100.0,
            ),
            "test:cheap-model": ModelPricing(
                input_per_token=1.0,
                output_per_token=2.0,
            ),
        }
    )

    cost = counter.calculate_cost(
        TokenUsage(
            input_tokens=3,
            output_tokens=4,
        ),
        provider="test",
        model="cheap-model",
    )

    assert cost == 11.0


def test_token_counter_falls_back_to_claude_pricing_for_unknown_provider() -> None:
    counter = TokenCounter(
        pricing={
            "claude": ModelPricing(
                input_per_token=1.0,
                output_per_token=2.0,
            )
        }
    )

    cost = counter.calculate_cost(
        TokenUsage(
            input_tokens=2,
            output_tokens=3,
        ),
        provider="unknown",
    )

    assert cost == 8.0


def test_token_counter_checks_input_and_output_budget_thresholds() -> None:
    input_counter = TokenCounter(
        budget=TokenBudget(max_input_tokens=5),
        pricing={
            "test": ModelPricing(
                input_per_token=0.0,
                output_per_token=0.0,
            )
        },
    )
    output_counter = TokenCounter(
        budget=TokenBudget(max_output_tokens=5),
        pricing={
            "test": ModelPricing(
                input_per_token=0.0,
                output_per_token=0.0,
            )
        },
    )

    input_counter.record(TokenUsage(input_tokens=5, output_tokens=0), provider="test")
    output_counter.record(TokenUsage(input_tokens=0, output_tokens=5), provider="test")

    input_check = input_counter.check_budget()
    output_check = output_counter.check_budget()

    assert input_check.ok is False
    assert input_check.reason == "Input token limit reached"
    assert output_check.ok is False
    assert output_check.reason == "Output token limit reached"
