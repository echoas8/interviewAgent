from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from core.messages import Message
from context.budget import TokenBudget
from context.compressor import Compressor
from context.system_prompt import build_system_prompt
from context.types import (
    ContextConfig,
    ContextLayers,
    ContextWindow,
)


TASK_ACKNOWLEDGEMENT = "好的，我已了解当前任务上下文。请继续。"
DEFAULT_TOOL_OUTPUT_BUDGET = 1_000
COMPACT_TOOL_OUTPUT_BUDGET = 500
RECENT_MESSAGES_TO_KEEP = 3


class ContextManager:
    def __init__(
        self,
        config: ContextConfig | Mapping[str, Any] | None = None,
        *,
        compressor: Compressor | None = None,
    ) -> None:
        self.config = ContextConfig.from_overrides(config)
        self.compressor = compressor or Compressor()
        self.budget = TokenBudget(self.config)

        self._system_prompt = ""
        self._profile_block = ""
        self._task_block = ""
        self._history_summary = ""
        self._history_notes: list[str] = []
        self._recent_messages: list[Message] = []
        self._all_messages: list[Message] = []

    @property
    def all_messages(self) -> list[Message]:
        return [message.model_copy(deep=True) for message in self._all_messages]

    @property
    def recent_messages(self) -> list[Message]:
        return [message.model_copy(deep=True) for message in self._recent_messages]

    @property
    def history_summary(self) -> str:
        return self._history_text()

    def set_system_prompt(self, prompt: str) -> None:
        self._system_prompt = self.compressor.truncate(
            prompt,
            self.config.system_prompt_budget,
        )

    def set_profile(self, profile: str) -> None:
        self._profile_block = self.compressor.truncate(
            profile,
            self.config.profile_budget,
        )

    def set_task_context(self, context: str) -> None:
        self._task_block = self.compressor.truncate(
            context,
            self.config.task_budget,
        )

    def set_history_summary(self, summary: str) -> None:
        self._history_summary = self.compressor.truncate(
            summary,
            self.config.history_budget,
        )
        self._history_notes.clear()

    def add_message(self, message: Message | Mapping[str, Any]) -> None:
        parsed = (
            message
            if isinstance(message, Message)
            else Message.model_validate(message)
        )
        stored = parsed.model_copy(deep=True)
        self._all_messages.append(stored)
        self._recent_messages.append(stored.model_copy(deep=True))
        self._enforce_recent_budget()

    def add_tool_result(self, tool_call_id: str, result: str) -> None:
        compressed = self.compressor.compress_tool_output(
            result,
            min(DEFAULT_TOOL_OUTPUT_BUDGET, self.config.recent_budget),
        )
        self.add_message(
            Message(
                role="tool",
                tool_call_id=tool_call_id,
                content=compressed,
            )
        )

    def build(self) -> ContextWindow:
        history = self._history_text()
        full_system = build_system_prompt(
            self._system_prompt,
            profile=self._profile_block,
            history_summary=history,
        )
        messages = self._build_messages()
        token_count = self.budget.count_window(full_system, messages)

        return ContextWindow(
            systemPrompt=full_system,
            messages=messages,
            tokenCount=token_count,
            layers=ContextLayers(
                system=self.budget.estimate_text(self._system_prompt),
                profile=self.budget.estimate_text(self._profile_block),
                task=self.budget.estimate_text(self._task_block),
                history=self.budget.estimate_text(history),
                recent=self.budget.count_messages(self._recent_messages),
            ),
        )

    def needs_compaction(self) -> bool:
        return self.budget.is_near_limit(self.build().token_count, threshold=0.9)

    async def auto_compact(self, query_engine: Any) -> None:
        if not self.needs_compaction():
            return

        self._compress_recent_tool_outputs()
        if not self.needs_compaction():
            return

        to_summarize, protected = self._split_recent_for_summary()
        existing_history = self._history_text()
        if to_summarize:
            self._history_summary = await self.compressor.summarize_history(
                existing_history,
                to_summarize,
                query_engine,
                max_tokens=self.config.history_budget,
            )
            self._history_notes.clear()
            self._recent_messages = protected
        elif existing_history:
            self._history_summary = await self.compressor.summarize(
                existing_history,
                query_engine,
                self.config.history_budget,
            )
            self._history_notes.clear()

        if self.needs_compaction() and self._task_block:
            self._task_block = await self.compressor.summarize(
                self._task_block,
                query_engine,
                min(1_000, self.config.task_budget),
            )

        # Deterministic final fallback. It keeps the newest complete tool unit
        # and avoids sending a request above the configured input ceiling even
        # when a summarizer returns unexpectedly verbose content.
        while (
            not self.budget.is_within_limit(self.build().token_count)
            and len(self._recent_messages) > 1
        ):
            evicted = self._pop_oldest_unit()
            self._append_to_history(evicted)

        self._history_summary = self.compressor.truncate(
            self._history_text(),
            self.config.history_budget,
        )
        self._history_notes.clear()
        self._shrink_to_input_limit()

    def get_stats(self) -> str:
        window = self.build()
        used = window.token_count
        maximum = self.config.max_total_tokens
        percent = round((used / maximum) * 100)
        layers = window.layers
        return (
            f"Context: {used}/{maximum} tokens ({percent}%) | "
            f"system:{layers.system} profile:{layers.profile} "
            f"task:{layers.task} history:{layers.history} recent:{layers.recent}"
        )

    def clear(self) -> None:
        self._system_prompt = ""
        self._profile_block = ""
        self._task_block = ""
        self._history_summary = ""
        self._history_notes.clear()
        self._recent_messages.clear()
        self._all_messages.clear()

    def _build_messages(self) -> list[Message]:
        messages: list[Message] = []
        if self._task_block:
            messages.extend(
                [
                    Message(role="user", content=self._task_block),
                    Message(role="assistant", content=TASK_ACKNOWLEDGEMENT),
                ]
            )

        messages.extend(
            message.model_copy(deep=True)
            for message in self._recent_messages
        )
        return messages

    def _enforce_recent_budget(self) -> None:
        while (
            self._recent_messages
            and self.budget.count_messages(self._recent_messages)
            > self.config.recent_budget
        ):
            evicted = self._pop_oldest_unit()
            self._append_to_history(evicted)

    def _pop_oldest_unit(self) -> list[Message]:
        if not self._recent_messages:
            return []

        end = 1
        first = self._recent_messages[0]
        if first.role == "assistant" and first.tool_calls:
            tool_ids = {call.id for call in first.tool_calls}
            while end < len(self._recent_messages):
                candidate = self._recent_messages[end]
                if candidate.role != "tool" or candidate.tool_call_id not in tool_ids:
                    break
                end += 1

        evicted = self._recent_messages[:end]
        del self._recent_messages[:end]
        return evicted

    def _append_to_history(self, messages: Sequence[Message]) -> None:
        for message in messages:
            note = self._history_note(message)
            if note:
                self._history_notes.append(note)

        # Bound local notes even before the optional LLM summarization runs.
        while (
            self._history_notes
            and self.budget.estimate_text(self._history_text_unbounded())
            > self.config.history_budget
        ):
            self._history_notes.pop(0)

    def _history_note(self, message: Message) -> str:
        if message.role == "assistant" and message.content:
            return f"- 助手：{message.content.strip()[:200]}"
        if message.role == "user" and message.content:
            return f"- 用户：{message.content.strip()[:200]}"
        if message.role == "assistant" and message.tool_calls:
            names = ", ".join(call.name for call in message.tool_calls)
            return f"- 助手调用工具：{names}"
        return ""

    def _history_text_unbounded(self) -> str:
        return "\n".join(
            part
            for part in (self._history_summary, *self._history_notes)
            if part.strip()
        )

    def _history_text(self) -> str:
        return self.compressor.truncate(
            self._history_text_unbounded(),
            self.config.history_budget,
        )

    def _compress_recent_tool_outputs(self) -> None:
        max_tokens = min(
            COMPACT_TOOL_OUTPUT_BUDGET,
            self.config.recent_budget,
        )
        self._recent_messages = [
            message.model_copy(
                update={
                    "content": self.compressor.compress_tool_output(
                        message.content,
                        max_tokens,
                    )
                }
            )
            if message.role == "tool"
            and message.content
            and self.budget.estimate_text(message.content) > max_tokens
            else message
            for message in self._recent_messages
        ]

    def _split_recent_for_summary(self) -> tuple[list[Message], list[Message]]:
        cutoff = max(0, len(self._recent_messages) - RECENT_MESSAGES_TO_KEEP)

        if cutoff < len(self._recent_messages) and self._recent_messages[cutoff].role == "tool":
            assistant_index = cutoff - 1
            while (
                assistant_index >= 0
                and self._recent_messages[assistant_index].role == "tool"
            ):
                assistant_index -= 1

            if (
                assistant_index >= 0
                and self._recent_messages[assistant_index].role == "assistant"
                and self._recent_messages[assistant_index].tool_calls
            ):
                cutoff = assistant_index

        return (
            self._recent_messages[:cutoff],
            self._recent_messages[cutoff:],
        )

    def _shrink_to_input_limit(self) -> None:
        """Enforce the hard input ceiling after semantic compaction."""
        for attribute in (
            "_history_summary",
            "_profile_block",
            "_task_block",
        ):
            current_tokens = self.build().token_count
            if self.budget.is_within_limit(current_tokens):
                return

            value = getattr(self, attribute)
            if not value:
                continue

            overflow = current_tokens - self.budget.input_limit
            target = max(0, self.budget.estimate_text(value) - overflow - 2)
            setattr(self, attribute, self.compressor.truncate(value, target))

        while (
            not self.budget.is_within_limit(self.build().token_count)
            and self._recent_messages
        ):
            # These are the last-resort removals. Older messages were already
            # summarized above, and units keep assistant tool calls paired with
            # their tool results.
            self._pop_oldest_unit()

        current_tokens = self.build().token_count
        if not self.budget.is_within_limit(current_tokens) and self._system_prompt:
            overflow = current_tokens - self.budget.input_limit
            target = max(
                0,
                self.budget.estimate_text(self._system_prompt) - overflow - 2,
            )
            self._system_prompt = self.compressor.truncate(
                self._system_prompt,
                target,
            )
