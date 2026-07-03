from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


FailureStrategy = Literal["fail_fast", "continue", "retry"]


@dataclass(frozen=True)
class SubAgentConfig:
    id: str
    name: str
    description: str
    system_prompt: str
    tools: list[str]
    max_turns: int
    timeout: float
    context_boundary: list[str]
    route_task: str = "sub_agent"
    use_cache: bool = False

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("id cannot be empty")
        if self.max_turns <= 0:
            raise ValueError("max_turns must be greater than zero")
        if self.timeout <= 0:
            raise ValueError("timeout must be greater than zero")


@dataclass(frozen=True)
class SubAgentTask:
    agent_config: SubAgentConfig
    input: str
    context: dict[str, Any] | None = None


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class SubAgentResult:
    agent_id: str
    agent_name: str
    success: bool
    output: Any
    usage: TokenUsage = field(default_factory=TokenUsage)
    turns: int = 0
    duration_ms: int = 0
    error: str | None = None


@dataclass(frozen=True)
class OrchestratorConfig:
    max_concurrency: int = 3
    timeout: float = 60.0
    failure_strategy: FailureStrategy = "continue"

    def __post_init__(self) -> None:
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be greater than zero")
        if self.timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if self.failure_strategy not in {"fail_fast", "continue", "retry"}:
            raise ValueError(f"Unknown failure strategy: {self.failure_strategy}")


@dataclass(frozen=True)
class AgentStats:
    name: str
    success: bool
    turns: int
    duration_ms: int
    tokens: int


@dataclass(frozen=True)
class QuestionDiagnosis:
    content: Any | None
    expression: Any | None
    speech: Any | None
    overall_score: int
    agent_stats: list[AgentStats]


@dataclass(frozen=True)
class QaPair:
    index: int
    question: str
    answer: str
    transcript: str | None = None
    timestamps: list[dict[str, Any]] | None = None
