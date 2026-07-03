from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence

from core.messages import Message
from context.types import ContextConfig


_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def estimate_tokens(text: str) -> int:
    """Conservative dependency-free estimate for mixed Chinese/ASCII text."""
    if not text:
        return 0

    cjk_count = len(_CJK_RE.findall(text))
    ascii_and_other_count = len(text) - cjk_count
    return math.ceil(cjk_count * 1.5 + ascii_and_other_count * 0.25)


class TokenBudget:
    """Tracks per-layer limits for one context window.

    This is deliberately separate from ``query_engine.TokenCounter``, which
    tracks cumulative provider usage and cost across requests.
    """

    def __init__(self, config: ContextConfig) -> None:
        self.config = config

    @property
    def input_limit(self) -> int:
        return self.config.input_budget

    def estimate_text(self, text: str) -> int:
        return estimate_tokens(text)

    def count_messages(self, messages: Sequence[Message]) -> int:
        total = 0
        for message in messages:
            # Include a small role/envelope allowance. Tool calls are serialized
            # because their arguments also occupy provider context.
            total += 4 + estimate_tokens(message.role)
            total += estimate_tokens(message.content or "")
            total += estimate_tokens(message.tool_call_id or "")
            if message.tool_calls:
                serialized = json.dumps(
                    [call.model_dump(by_alias=True) for call in message.tool_calls],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                total += estimate_tokens(serialized)
        return total

    def count_window(self, system_prompt: str, messages: Sequence[Message]) -> int:
        return estimate_tokens(system_prompt) + self.count_messages(messages)

    def remaining(self, used_tokens: int) -> int:
        return max(0, self.input_limit - used_tokens)

    def is_within_limit(self, used_tokens: int) -> bool:
        return used_tokens <= self.input_limit

    def is_near_limit(self, used_tokens: int, *, threshold: float = 0.9) -> bool:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        return used_tokens > self.input_limit * threshold
