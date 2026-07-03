from __future__ import annotations

from query_engine.providers.openai_provider import OpenAIProvider


class DeepSeekProvider(OpenAIProvider):
    name = "deepseek"

    def __init__(
        self,
        api_key: str,
        *,
        default_model: str = "deepseek-v4-flash",
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url="https://api.deepseek.com",
            default_model=default_model,
        )