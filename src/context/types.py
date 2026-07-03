from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field

from core.messages import Message


_CONFIG_ALIASES = {
    "maxTotalTokens": "max_total_tokens",
    "systemPromptBudget": "system_prompt_budget",
    "profileBudget": "profile_budget",
    "taskBudget": "task_budget",
    "historyBudget": "history_budget",
    "recentBudget": "recent_budget",
    "outputReserve": "output_reserve",
}


@dataclass(frozen=True)
class ContextConfig:
    """Token allocations used to assemble one model request."""

    max_total_tokens: int = 16_000
    system_prompt_budget: int = 2_000
    profile_budget: int = 500
    task_budget: int = 4_000
    history_budget: int = 2_000
    recent_budget: int = 3_000
    output_reserve: int = 4_000

    def __post_init__(self) -> None:
        if self.max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be greater than zero")
        if self.output_reserve < 0:
            raise ValueError("output_reserve cannot be negative")
        if self.output_reserve >= self.max_total_tokens:
            raise ValueError("output_reserve must be smaller than max_total_tokens")

        layer_budgets = {
            "system_prompt_budget": self.system_prompt_budget,
            "profile_budget": self.profile_budget,
            "task_budget": self.task_budget,
            "history_budget": self.history_budget,
            "recent_budget": self.recent_budget,
        }
        for name, value in layer_budgets.items():
            if value < 0:
                raise ValueError(f"{name} cannot be negative")

        if sum(layer_budgets.values()) > self.input_budget:
            raise ValueError(
                "context layer budgets exceed the input budget "
                "(max_total_tokens - output_reserve)"
            )

    @property
    def input_budget(self) -> int:
        return self.max_total_tokens - self.output_reserve

    @classmethod
    def from_overrides(
        cls,
        overrides: ContextConfig | Mapping[str, Any] | None = None,
    ) -> ContextConfig:
        if overrides is None:
            return cls()
        if isinstance(overrides, cls):
            return overrides

        valid_names = {field.name for field in fields(cls)}
        normalized: dict[str, Any] = {}
        for key, value in overrides.items():
            name = _CONFIG_ALIASES.get(key, key)
            if name not in valid_names:
                raise TypeError(f"Unknown ContextConfig field: {key}")
            normalized[name] = value

        return cls(**normalized)


DEFAULT_CONTEXT_CONFIG = ContextConfig()


class ContextLayers(BaseModel):
    system: int = Field(ge=0)
    profile: int = Field(ge=0)
    task: int = Field(ge=0)
    history: int = Field(ge=0)
    recent: int = Field(ge=0)


class ContextWindow(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    system_prompt: str = Field(alias="systemPrompt")
    messages: list[Message]
    token_count: int = Field(alias="tokenCount", ge=0)
    layers: ContextLayers
