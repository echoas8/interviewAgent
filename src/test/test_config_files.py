from query_engine.provider import TokenUsage
from query_engine.router import ModelRouter
from query_engine.token_counter import TokenCounter


def test_model_router_loads_routes_from_yaml(tmp_path) -> None:
    (tmp_path / "routes.yaml").write_text(
        """
fallback:
  task: "__default__"
  provider: "claude"
  model: "claude-test"
  reason: "fallback"

routes:
  - task: "diagnose_content"
    provider: "deepseek"
    model: "deepseek-test"
    reason: "configured route"
""".strip(),
        encoding="utf-8",
    )

    router = ModelRouter(config_dir=tmp_path)

    decision = router.resolve("diagnose_content")
    fallback = router.resolve("unknown")

    assert decision.provider == "deepseek"
    assert decision.model == "deepseek-test"
    assert decision.reason == "configured route"
    assert decision.is_default is False

    assert fallback.provider == "claude"
    assert fallback.model == "claude-test"
    assert fallback.reason == "fallback"
    assert fallback.is_default is True


def test_token_counter_loads_pricing_from_yaml(tmp_path) -> None:
    (tmp_path / "pricing.yaml").write_text(
        """
pricing:
  claude:
    input_per_1m_tokens: 3.0
    output_per_1m_tokens: 15.0
  test:
    input_per_1m_tokens: 1.0
    cached_input_per_1m_tokens: 0.25
    output_per_1m_tokens: 2.0
""".strip(),
        encoding="utf-8",
    )

    counter = TokenCounter(config_dir=tmp_path)

    cost = counter.calculate_cost(
        TokenUsage(
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=4,
        ),
        provider="test",
    )

    assert cost == 0.000017
