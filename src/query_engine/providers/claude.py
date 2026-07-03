from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, cast

from anthropic import AsyncAnthropic

from core.messages import Message
from tools.types import ToolSchema
from query_engine.provider import (
    LLMProvider,
    MessageEndEvent,
    StopReason,
    StreamEvent,
    StreamParams,
    TextDeltaEvent,
    TokenUsage,
    ToolUseDeltaEvent,
    ToolUseEndEvent,
    ToolUseStartEvent,
)


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(self, api_key: str, *, default_model: str = "claude-sonnet-4-20250514") -> None:
        self.client = AsyncAnthropic(api_key=api_key)
        self.default_model = default_model

    async def stream(self, params: StreamParams) -> AsyncIterator[StreamEvent]:
        stop_reason: StopReason = "end_turn"
        current_tool_id: str | None = None

        async with self.client.messages.stream(
            model=params.model,
            max_tokens=params.max_tokens or 4096,
            temperature=params.temperature if params.temperature is not None else 0,
            system=params.system_prompt,
            messages=self._to_anthropic_messages(params.messages),
            tools=self._to_anthropic_tools(params.tools) if params.tools else None,
        ) as stream:
            async for event in stream:
                event_type = getattr(event, "type", None)

                if event_type == "content_block_start":
                    block = getattr(event, "content_block", None)
                    if getattr(block, "type", None) == "tool_use":
                        current_tool_id = cast(str, block.id)
                        yield ToolUseStartEvent(
                            id=cast(str, block.id),
                            name=cast(str, block.name),
                        )

                elif event_type == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    delta_type = getattr(delta, "type", None)

                    if delta_type == "text_delta":
                        yield TextDeltaEvent(content=cast(str, delta.text))

                    elif delta_type == "input_json_delta":
                        yield ToolUseDeltaEvent(
                            id=current_tool_id,
                            input=cast(str, delta.partial_json),
                        )

                elif event_type == "content_block_stop":
                    if current_tool_id is not None:
                        yield ToolUseEndEvent(id=current_tool_id)
                        current_tool_id = None

                elif event_type == "message_delta":
                    delta = getattr(event, "delta", None)
                    raw_stop_reason = getattr(delta, "stop_reason", None)
                    if raw_stop_reason:
                        stop_reason = self._map_stop_reason(raw_stop_reason)

                elif event_type == "message_stop":
                    final_message = await stream.get_final_message()
                    usage = final_message.usage

                    yield MessageEndEvent(
                        usage=TokenUsage(
                            input_tokens=usage.input_tokens,
                            output_tokens=usage.output_tokens,
                            cache_read_tokens=getattr(usage, "cache_read_input_tokens", None),
                            cache_write_tokens=getattr(
                                usage,
                                "cache_creation_input_tokens",
                                None,
                            ),
                        ),
                        stop_reason=stop_reason,
                    )

    async def count_tokens(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> int:
        result = await self.client.messages.count_tokens(
            model=model or self.default_model,
            system=system_prompt,
            messages=self._to_anthropic_messages(messages),
            tools=self._to_anthropic_tools(tools or []) if tools else None,
        )
        return int(result.input_tokens)

    def _to_anthropic_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                # Anthropic system prompt 走顶层 system 参数，不放 messages。
                continue

            if msg.role == "user":
                result.append(
                    {
                        "role": "user",
                        "content": msg.content or "",
                    }
                )
                continue

            if msg.role == "assistant":
                content_blocks: list[dict[str, Any]] = []

                if msg.content:
                    content_blocks.append(
                        {
                            "type": "text",
                            "text": msg.content,
                        }
                    )

                for tool_call in msg.tool_calls:
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tool_call.id,
                            "name": tool_call.name,
                            "input": tool_call.arguments,
                        }
                    )

                result.append(
                    {
                        "role": "assistant",
                        "content": content_blocks or "",
                    }
                )
                continue

            if msg.role == "tool":
                if not msg.tool_call_id:
                    raise ValueError("Tool result message requires tool_call_id")

                result.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": msg.tool_call_id,
                                "content": msg.content or "",
                            }
                        ],
                    }
                )
                continue

            raise ValueError(f"Unsupported message role for Claude: {msg.role}")

        return result

    def _to_anthropic_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in tools
        ]

    def _map_stop_reason(self, reason: str) -> StopReason:
        if reason == "tool_use":
            return "tool_use"
        if reason == "max_tokens":
            return "max_tokens"
        return "end_turn"
