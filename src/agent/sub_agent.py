from __future__ import annotations

import asyncio
import json
import re
from time import monotonic
from typing import Any

from context.manager import ContextManager
from core.messages import Message
from query_engine.engine import QueryEngine, QueryParams
from tools.registry import ToolRegistry
from tools.types import ToolContext

from agent.types import SubAgentResult, SubAgentTask, TokenUsage


_JSON_FENCE = re.compile(r"```json\s*([\s\S]*?)\s*```", re.IGNORECASE)


class SubAgentRuntime:
    """Runs an isolated, bounded agent loop over shared model/tool services."""

    def __init__(
        self,
        query_engine: QueryEngine,
        tool_registry: ToolRegistry,
        *,
        knowledge_base: Any | None = None,
    ) -> None:
        self.query_engine = query_engine
        self.tool_registry = tool_registry
        self.knowledge_base = knowledge_base

    async def run(self, task: SubAgentTask) -> SubAgentResult:
        started = monotonic()
        config = task.agent_config
        turns = 0
        input_tokens = 0
        output_tokens = 0
        cancellation_event = asyncio.Event()

        context = ContextManager(
            {
                "max_total_tokens": 8_000,
                "system_prompt_budget": 1_600,
                "profile_budget": 0,
                "task_budget": 1_600,
                "history_budget": 800,
                "recent_budget": 2_000,
                "output_reserve": 2_000,
            }
        )
        context.set_system_prompt(config.system_prompt)
        task_context = self._select_context(task)
        if task_context:
            context.set_task_context(task_context)
        context.add_message(Message(role="user", content=task.input))

        try:
            tool_schemas = self.tool_registry.get_schemas_for(config.tools)
            async with asyncio.timeout(config.timeout):
                while turns < config.max_turns:
                    turns += 1
                    if context.needs_compaction():
                        await context.auto_compact(self.query_engine)
                    window = context.build()
                    response = await self.query_engine.query(
                        QueryParams(
                            task=config.route_task,
                            messages=window.messages,
                            system_prompt=window.system_prompt,
                            tools=tool_schemas,
                            max_tokens=2_000,
                            use_cache=config.use_cache,
                        )
                    )
                    input_tokens += response.usage.input_tokens
                    output_tokens += response.usage.output_tokens

                    if response.type == "text":
                        return self._result(
                            task,
                            started,
                            True,
                            self.parse_output(response.content or ""),
                            turns,
                            input_tokens,
                            output_tokens,
                        )

                    if response.type != "tool_use" or not response.tool_calls:
                        break

                    context.add_message(
                        Message(
                            role="assistant",
                            content=response.content,
                            tool_calls=response.tool_calls,
                        )
                    )
                    for tool_call in response.tool_calls:
                        result = await self.tool_registry.execute(
                            tool_call.name,
                            tool_call.arguments,
                            ToolContext(
                                query_engine=self.query_engine,
                                knowledge_base=self.knowledge_base,
                                cancellation_event=cancellation_event,
                                metadata={"sub_agent_id": config.id},
                            ),
                        )
                        context.add_tool_result(
                            tool_call.id,
                            result.model_dump_json(by_alias=True, exclude_none=True),
                        )
        except TimeoutError:
            cancellation_event.set()
            return self._result(
                task,
                started,
                False,
                None,
                turns,
                input_tokens,
                output_tokens,
                f"Timed out after {config.timeout:g}s",
            )
        except asyncio.CancelledError:
            cancellation_event.set()
            raise
        except Exception as error:
            return self._result(
                task,
                started,
                False,
                None,
                turns,
                input_tokens,
                output_tokens,
                str(error),
            )

        return self._result(
            task,
            started,
            False,
            None,
            turns,
            input_tokens,
            output_tokens,
            f"Exceeded max turns ({config.max_turns})",
        )

    @staticmethod
    def _select_context(task: SubAgentTask) -> str:
        if not task.context:
            return ""
        selected = []
        for key in task.agent_config.context_boundary:
            if key not in task.context:
                continue
            value = json.dumps(task.context[key], ensure_ascii=False, default=str)
            selected.append(f"{key}: {value}")
        return "\n\n".join(selected)

    @staticmethod
    def parse_output(content: str) -> Any:
        text = content.strip()
        fenced = _JSON_FENCE.search(text)
        candidate = fenced.group(1).strip() if fenced else text
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            decoder = json.JSONDecoder()
            for index, character in enumerate(candidate):
                if character not in "[{":
                    continue
                try:
                    value, _ = decoder.raw_decode(candidate[index:])
                    return value
                except json.JSONDecodeError:
                    continue
        return content

    @staticmethod
    def _result(
        task: SubAgentTask,
        started: float,
        success: bool,
        output: Any,
        turns: int,
        input_tokens: int,
        output_tokens: int,
        error: str | None = None,
    ) -> SubAgentResult:
        return SubAgentResult(
            agent_id=task.agent_config.id,
            agent_name=task.agent_config.name,
            success=success,
            output=output,
            usage=TokenUsage(input_tokens, output_tokens),
            turns=turns,
            duration_ms=round((monotonic() - started) * 1_000),
            error=error,
        )
