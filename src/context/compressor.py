from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

from core.messages import Message
from context.budget import estimate_tokens

if TYPE_CHECKING:
    from query_engine.engine import QueryEngine


TRUNCATION_MARKER = "\n\n[... 已截断]"


class Compressor:
    def estimate_tokens(self, text: str) -> int:
        return estimate_tokens(text)

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens < 0:
            raise ValueError("max_tokens cannot be negative")
        if max_tokens == 0 or not text:
            return ""
        if estimate_tokens(text) <= max_tokens:
            return text

        marker = TRUNCATION_MARKER
        if estimate_tokens(marker) > max_tokens:
            return self._largest_prefix(marker, max_tokens)

        low = 0
        high = len(text)
        best = marker

        while low <= high:
            middle = (low + high) // 2
            candidate = text[:middle].rstrip() + marker
            if estimate_tokens(candidate) <= max_tokens:
                best = candidate
                low = middle + 1
            else:
                high = middle - 1

        return best

    def compress_tool_output(self, output: str, max_tokens: int) -> str:
        if max_tokens < 0:
            raise ValueError("max_tokens cannot be negative")
        if estimate_tokens(output) <= max_tokens:
            return output

        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError):
            return self.truncate(output, max_tokens)

        for string_limit, array_limit, max_depth in (
            (100, 3, 6),
            (50, 2, 5),
            (20, 1, 4),
            (8, 1, 3),
        ):
            compact = self._compress_object(
                parsed,
                string_limit=string_limit,
                array_limit=array_limit,
                max_depth=max_depth,
            )
            serialized = self._serialize(compact)
            if estimate_tokens(serialized) <= max_tokens:
                return serialized

        pruned = self._prune_top_level(parsed, max_tokens)
        if pruned is not None:
            return pruned

        for minimal in ('{"_truncated":true}', '"..."', "null"):
            if estimate_tokens(minimal) <= max_tokens:
                return minimal

        return self._largest_prefix("...", max_tokens)

    async def summarize_history(
        self,
        existing_summary: str,
        messages: Sequence[Message],
        query_engine: QueryEngine,
        *,
        max_tokens: int = 500,
    ) -> str:
        content = "\n".join(
            self._format_summary_message(message)
            for message in messages
            if message.content or message.tool_calls
        )

        if not content:
            return self.truncate(existing_summary, max_tokens)

        from query_engine.engine import QueryParams

        prompt = (
            "请将以下对话历史压缩为简洁摘要（保留用户目标、关键结论、"
            "工具结果和数字，删除过程细节）：\n\n"
            f"已有摘要：\n{existing_summary or '无'}\n\n"
            f"新增内容：\n{content}"
        )

        try:
            response = await query_engine.query(
                QueryParams(
                    task="knowledge_summary",
                    messages=[Message(role="user", content=prompt)],
                    system_prompt=(
                        "你是一个对话压缩器。只输出简洁 bullet points，"
                        "保留数字、决策和未完成事项。"
                    ),
                    max_tokens=min(max_tokens, 1_000),
                    temperature=0,
                )
            )
        except Exception:
            fallback = "\n".join(part for part in (existing_summary, content) if part)
            return self.truncate(fallback, max_tokens)

        summarized = response.content or existing_summary or content
        return self.truncate(summarized, max_tokens)

    async def summarize(
        self,
        text: str,
        query_engine: QueryEngine,
        max_tokens: int,
    ) -> str:
        if max_tokens < 0:
            raise ValueError("max_tokens cannot be negative")
        if estimate_tokens(text) <= max_tokens:
            return text

        from query_engine.engine import QueryParams

        try:
            response = await query_engine.query(
                QueryParams(
                    task="knowledge_summary",
                    messages=[
                        Message(
                            role="user",
                            content=(
                                f"请将以下内容压缩到 {max_tokens} tokens 以内，"
                                f"保留关键信息：\n\n{text}"
                            ),
                        )
                    ],
                    max_tokens=min(max_tokens, 1_000),
                    temperature=0,
                )
            )
        except Exception:
            return self.truncate(text, max_tokens)

        return self.truncate(response.content or text, max_tokens)

    def _compress_object(
        self,
        value: Any,
        *,
        string_limit: int,
        array_limit: int,
        max_depth: int,
        depth: int = 0,
    ) -> Any:
        if depth >= max_depth:
            if isinstance(value, dict):
                return {"_truncated": f"{len(value)} fields"}
            if isinstance(value, list):
                return [f"... {len(value)} items"] if value else []

        if isinstance(value, str):
            if len(value) <= string_limit:
                return value
            return value[:string_limit] + "..."

        if isinstance(value, list):
            result = [
                self._compress_object(
                    item,
                    string_limit=string_limit,
                    array_limit=array_limit,
                    max_depth=max_depth,
                    depth=depth + 1,
                )
                for item in value[:array_limit]
            ]
            if len(value) > array_limit:
                result.append(f"... {len(value) - array_limit} more items")
            return result

        if isinstance(value, dict):
            return {
                str(key): self._compress_object(
                    item,
                    string_limit=string_limit,
                    array_limit=array_limit,
                    max_depth=max_depth,
                    depth=depth + 1,
                )
                for key, item in value.items()
            }

        return value

    def _prune_top_level(self, value: Any, max_tokens: int) -> str | None:
        if isinstance(value, dict):
            result: dict[str, Any] = {}
            omitted = 0
            for key, item in value.items():
                compact = self._compress_object(
                    item,
                    string_limit=8,
                    array_limit=1,
                    max_depth=2,
                )
                candidate = {**result, str(key): compact}
                if estimate_tokens(self._serialize(candidate)) <= max_tokens:
                    result[str(key)] = compact
                else:
                    omitted += 1

            if omitted:
                marker_key = "_truncated"
                marker_value: Any = f"{omitted} fields omitted"
                candidate = {**result, marker_key: marker_value}
                if estimate_tokens(self._serialize(candidate)) <= max_tokens:
                    result[marker_key] = marker_value

            serialized = self._serialize(result)
            return serialized if estimate_tokens(serialized) <= max_tokens else None

        if isinstance(value, list):
            result: list[Any] = []
            for item in value:
                compact = self._compress_object(
                    item,
                    string_limit=8,
                    array_limit=1,
                    max_depth=2,
                )
                candidate = [*result, compact]
                if estimate_tokens(self._serialize(candidate)) > max_tokens:
                    break
                result.append(compact)
            serialized = self._serialize(result)
            return serialized if estimate_tokens(serialized) <= max_tokens else None

        serialized = self._serialize(self._compress_object(
            value,
            string_limit=8,
            array_limit=1,
            max_depth=2,
        ))
        return serialized if estimate_tokens(serialized) <= max_tokens else None

    def _format_summary_message(self, message: Message) -> str:
        role_labels = {
            "system": "系统",
            "user": "用户",
            "assistant": "助手",
            "tool": "工具",
        }
        content = (message.content or "").strip()
        if message.tool_calls:
            tool_names = ", ".join(call.name for call in message.tool_calls)
            content = f"{content}\n调用工具：{tool_names}".strip()
        return f"- {role_labels[message.role]}：{content[:400]}"

    def _largest_prefix(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""

        low = 0
        high = len(text)
        best = ""
        while low <= high:
            middle = (low + high) // 2
            candidate = text[:middle]
            if estimate_tokens(candidate) <= max_tokens:
                best = candidate
                low = middle + 1
            else:
                high = middle - 1
        return best

    def _serialize(self, value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
