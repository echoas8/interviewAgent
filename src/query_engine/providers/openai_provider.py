from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from openai import AsyncOpenAI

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


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str | None = None,
        default_model: str = "gpt-4.1-mini",
    ) -> None:
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.default_model = default_model

    async def stream(self, params: StreamParams) -> AsyncIterator[StreamEvent]:
        stream = await self.client.chat.completions.create(
            model=params.model,
            messages=self._to_openai_messages(params),
            tools=self._to_openai_tools(params.tools) if params.tools else None,
            max_tokens=params.max_tokens or 4096,
            temperature=params.temperature if params.temperature is not None else 0,
            stream=True,
            stream_options={"include_usage": True},
        )

        tool_ids_by_index: dict[int, str] = {}
        stop_reason: StopReason | None = None
        usage = TokenUsage()
        message_end_sent = False

        async for chunk in stream:
            if chunk.usage is not None:
                usage = TokenUsage(
                    input_tokens=chunk.usage.prompt_tokens,
                    output_tokens=chunk.usage.completion_tokens,
                )

                # OpenAI include_usage 的最后一个 chunk 通常 choices 为空。
                if not chunk.choices and stop_reason is not None and not message_end_sent:
                    yield MessageEndEvent(usage=usage, stop_reason=stop_reason)
                    message_end_sent = True
                    continue

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if delta.content:
                yield TextDeltaEvent(content=delta.content)

            if delta.tool_calls:
                for tool_call_delta in delta.tool_calls:
                    index = int(tool_call_delta.index)

                    if tool_call_delta.id:
                        tool_ids_by_index[index] = tool_call_delta.id
                        tool_name = ""
                        if tool_call_delta.function and tool_call_delta.function.name:
                            tool_name = tool_call_delta.function.name

                        yield ToolUseStartEvent(
                            id=tool_call_delta.id,
                            name=tool_name,
                        )

                    if tool_call_delta.function and tool_call_delta.function.arguments:
                        yield ToolUseDeltaEvent(
                            id=tool_ids_by_index.get(index),
                            input=tool_call_delta.function.arguments,
                        )

            if choice.finish_reason:
                stop_reason = self._map_stop_reason(choice.finish_reason)

                if tool_ids_by_index:
                    for tool_id in tool_ids_by_index.values():
                        yield ToolUseEndEvent(id=tool_id)
                    tool_ids_by_index.clear()

                # 有些 OpenAI-compatible 服务不返回最终 usage chunk。
                if chunk.usage is not None and not message_end_sent:
                    yield MessageEndEvent(usage=usage, stop_reason=stop_reason)
                    message_end_sent = True

        if stop_reason is not None and not message_end_sent:
            yield MessageEndEvent(usage=usage, stop_reason=stop_reason)

    async def count_tokens(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
        *,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> int:
        # OpenAI Chat Completions 没有像 Anthropic messages.count_tokens
        # 那样的统一精确计数接口；这里优先用 tiktoken，失败后退化为粗估。
        payload = {
            "messages": [
                self._message_to_plain_dict(message)
                for message in messages
            ],
            "tools": [tool.model_dump() for tool in tools or []],
            "system_prompt": system_prompt,
        }
        text = json.dumps(payload, ensure_ascii=False)

        try:
            import tiktoken

            encoding = tiktoken.encoding_for_model(model or self.default_model)
            return len(encoding.encode(text))
        except Exception:
            return max(1, len(text) // 4)

    def _to_openai_messages(self, params: StreamParams) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []

        if params.system_prompt:
            result.append(
                {
                    "role": "system",
                    "content": params.system_prompt,
                }
            )

        for msg in params.messages:
            if msg.role == "system":
                if msg.content:
                    result.append(
                        {
                            "role": "system",
                            "content": msg.content,
                        }
                    )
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
                openai_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content,
                }

                if msg.tool_calls:
                    openai_msg["tool_calls"] = [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.name,
                                "arguments": json.dumps(
                                    tool_call.arguments,
                                    ensure_ascii=False,
                                ),
                            },
                        }
                        for tool_call in msg.tool_calls
                    ]

                result.append(openai_msg)
                continue

            if msg.role == "tool":
                if not msg.tool_call_id:
                    raise ValueError("Tool result message requires tool_call_id")

                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id,
                        "content": msg.content or "",
                    }
                )
                continue

            raise ValueError(f"Unsupported message role for OpenAI: {msg.role}")

        return result

    def _to_openai_tools(self, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    def _map_stop_reason(self, reason: str) -> StopReason:
        if reason in {"tool_calls", "function_call"}:
            return "tool_use"
        if reason == "length":
            return "max_tokens"
        return "end_turn"

    def _message_to_plain_dict(self, message: Message) -> dict[str, Any]:
        return {
            "role": message.role,
            "content": message.content,
            "tool_calls": [tc.model_dump() for tc in message.tool_calls],
            "tool_call_id": message.tool_call_id,
        }
