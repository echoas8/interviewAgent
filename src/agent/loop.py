from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

from agent.dispatcher import Dispatcher
from command.parser import CommandParser
from command.types import CommandSession
from context.manager import ContextManager
from core.messages import Message
from core.tools import ToolCall
from memory.retriever import MemoryRetriever
from memory.store import MemoryStore
from memory.triggers import MemoryTriggers
from query_engine.engine import QueryEngine, QueryParams
from query_engine.errors import QueryEngineError
from query_engine.provider import TokenUsage
from session.checkpoint import CheckpointManager
from session.manager import SessionManager
from session.rewind import SessionRestorer
from session.types import Session
from skills.registry import SkillRegistry
from skills.types import Skill, SkillContext, SkillInput
from tools.registry import ToolRegistry
from tools.types import ToolResult


DEFAULT_SYSTEM_PROMPT = """
你是 InterviewAgent，一名严谨、直接、友善的技术面试教练。
普通交流可以直接回答；需要结构化诊断、知识库参考或报告时使用工具。
评价具体面试回答时，优先查询知识库，再基于参考答案进行诊断。
不要编造工具结果。工具失败时说明原因，并尽可能提供替代帮助。
最终回答使用中文，结论先行。
""".strip()

DEFAULT_SYSTEM_PROMPT += """

当用户提供一个面试问题和候选人回答，并要求评价、打分或改进时，优先调用
diagnose_with_sub_agents。不要自行串联 analyze_content、analyze_speech 等内部维度工具；
编排工具会负责上下文隔离、并发、失败降级与结果聚合。
""".strip()

DEFAULT_TASK_CONTEXT = (
    "当前运行在交互式诊断会话中。保持多轮对话连续性，"
    "并在必要时调用可用工具。"
)
MAX_FALLBACK_TEXT = "本轮达到迭代或 token 上限，请缩小问题后重试。"

_AUDIO_EXTENSIONS = "wav|mp3|m4a|mp4|flac|ogg|opus|aac|wma|webm"
_QUOTED_AUDIO_PATH_RE = re.compile(
    rf"(?P<quote>[\"'])(?P<path>.+?\.(?:{_AUDIO_EXTENSIONS}))(?P=quote)",
    re.IGNORECASE,
)
_AUDIO_PATH_RES = (
    re.compile(
        rf"(?P<path>(?:[A-Za-z]:[\\/]|\\\\)[^\r\n\"<>|?*]*?\.(?:{_AUDIO_EXTENSIONS}))",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?P<path>(?:\.{1,2}|~)[\\/][^\r\n\"'，。！？；;]*?\.(?:{_AUDIO_EXTENSIONS}))",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?P<path>[^\s\"'，。！？；;]*[\\/][^\s\"'，。！？；;]*?\.(?:{_AUDIO_EXTENSIONS}))",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?P<path>[A-Za-z0-9_.-]+\.(?:{_AUDIO_EXTENSIONS}))",
        re.IGNORECASE,
    ),
)


@dataclass
class UsageStats:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    iterations: int = 0

    def snapshot(self) -> UsageStats:
        return UsageStats(**self.__dict__)


@dataclass
class AgentConfig:
    query_engine: QueryEngine
    tool_registry: ToolRegistry
    context_manager: ContextManager
    memory_store: MemoryStore
    memory_retriever: MemoryRetriever
    memory_triggers: MemoryTriggers
    dispatcher: Dispatcher | None = None
    session: Session | None = None
    skill_registry: SkillRegistry | None = None
    command_parser: CommandParser | None = None
    session_manager: SessionManager | None = None
    checkpoint_manager: CheckpointManager | None = None
    restorer: SessionRestorer | None = None
    knowledge_base: Any | None = None
    max_iterations: int = 8
    max_budget_tokens: int | None = None
    provider: str | None = None
    model: str | None = None
    temperature: float = 0.2
    cancellation_event: asyncio.Event | None = None
    on_text_delta: Callable[[str], None] | None = None
    on_tool_call: Callable[[str, dict[str, Any]], None] | None = None
    on_tool_result: Callable[[str, str], None] | None = None

    def __post_init__(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be greater than zero")
        if self.max_budget_tokens is not None and self.max_budget_tokens <= 0:
            raise ValueError("max_budget_tokens must be greater than zero")
        if self.session is None:
            self.session = _create_runtime_session(
                context_manager=self.context_manager,
                cancellation_event=self.cancellation_event,
                model=self.model,
                temperature=self.temperature,
            )
        elif self.cancellation_event is None:
            self.cancellation_event = self.session["abort_controller"]

        if self.dispatcher is None:
            from hook.pipeline import HookPipeline
            from hook.post_tool.memory_trigger import create_memory_trigger_hook

            hooks = HookPipeline()
            hooks.register(create_memory_trigger_hook(self.memory_triggers))
            self.dispatcher = Dispatcher(
                self.tool_registry,
                hooks,
                query_engine=self.query_engine,
                knowledge_base=self.knowledge_base,
            )


@dataclass(frozen=True)
class ToolExecution:
    call: ToolCall
    output: str
    success: bool


@dataclass(frozen=True)
class LoopResult:
    output: str
    action: Literal["continue", "exit", "new_session"] = "continue"
    route: Literal["command", "skill", "agent"] = "agent"
    data: Any = None


def _create_runtime_session(
    *,
    context_manager: ContextManager,
    cancellation_event: asyncio.Event | None,
    model: str | None,
    temperature: float,
) -> Session:
    now = datetime.now(UTC).isoformat()
    return {
        "id": str(uuid4()),
        "status": "created",
        "input_type": "transcript",
        "input_content": "Interactive conversation",
        "config": {
            "model": model or "default",
            "temperature": temperature,
            "max_budget": 1.0,
            "prefer_skills": True,
        },
        "progress": {
            "total": 0,
            "done": 0,
            "current": 0,
            "phase": "等待输入",
        },
        "state": {},
        "created_at": now,
        "updated_at": now,
        "abort_controller": cancellation_event or asyncio.Event(),
        "context_manager": context_manager,
    }


class AgentLoop:
    """Routes commands and skills before entering the free LLM/tool loop."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self._usage = UsageStats()
        self._install_base_context(config.context_manager)

    def get_usage(self) -> UsageStats:
        return self._usage.snapshot()

    def reset_conversation(self, session: Session | None = None) -> None:
        context = (session or self.config.session)["context_manager"]
        context.clear()
        self._install_base_context(context)

    async def handle_input(
        self,
        input_: str,
        session: Session | None = None,
    ) -> LoopResult:
        current = session or self.config.session
        message = input_.strip()
        if not message:
            raise ValueError("input cannot be empty")

        parser = self.config.command_parser
        if parser is not None and parser.is_command(message):
            command_session = self._prepare_command_session(current)
            result = await parser.execute(message, command_session)
            return LoopResult(
                output=result.output,
                action=result.action or "continue",
                route="command",
                data=result.data,
            )

        output, route, data = await self._run_managed(message, current)
        return LoopResult(output=output, route=route, data=data)

    async def run(
        self,
        user_message: str,
        session: Session | None = None,
    ) -> str:
        """Compatibility API returning only display text."""

        result = await self.handle_input(user_message, session)
        return result.output

    async def run_skill(
        self,
        skill_name: str,
        raw_input: str,
        session: Session | None = None,
        *,
        parsed_args: dict[str, Any] | None = None,
    ) -> LoopResult:
        current = session or self.config.session
        registry = self.config.skill_registry
        if registry is None:
            raise RuntimeError("skill_registry is not configured")

        manager = self.config.session_manager
        current["status"] = "processing"
        if manager is not None:
            manager.save(current)
        try:
            self._refresh_memory(raw_input, current["context_manager"])
            output, data, completed = await self._run_skill(
                registry.resolve(skill_name),
                raw_input,
                current,
                parsed_args=parsed_args,
            )
            current["status"] = "completed" if completed else "failed"
            return LoopResult(output=output, route="skill", data=data)
        except Exception:
            current["status"] = "failed"
            raise
        finally:
            if manager is not None:
                manager.save(current)

    async def _run_managed(
        self,
        message: str,
        session: Session,
    ) -> tuple[str, Literal["skill", "agent"], Any]:
        manager = self.config.session_manager
        session["status"] = "processing"
        if manager is not None:
            manager.save(session)

        try:
            context = session["context_manager"]
            self._install_base_context(context)
            self._refresh_memory(message, context)

            if session["state"].get("mode") == "mock-interview":
                output, data, completed = await self._continue_mock_interview(
                    message,
                    session,
                )
                if completed:
                    session["status"] = "completed"
                return output, "skill", data

            skill = self._find_preferred_skill(message, session)
            if skill is not None:
                output, data, completed = await self._run_skill(
                    skill,
                    message,
                    session,
                    parsed_args=self._parsed_args_for_skill(skill, message),
                )
                if completed:
                    session["status"] = "completed"
                return output, "skill", data

            output, completed = await self._run_free_loop(message, session)
            if completed:
                session["status"] = "completed"
            return output, "agent", None

        except asyncio.CancelledError:
            session["status"] = "paused"
            raise
        except QueryEngineError as error:
            session["status"] = "paused" if error.retryable else "failed"
            if error.retryable:
                return (
                    f"Session paused: {error}。输入 /resume 继续。",
                    "agent",
                    None,
                )
            return f"Session failed: {error}", "agent", None
        except Exception:
            session["status"] = "failed"
            raise
        finally:
            if manager is not None:
                manager.save(session)

    def _find_preferred_skill(
        self,
        message: str,
        session: Session,
    ) -> Skill | None:
        registry = self.config.skill_registry
        if registry is None or not session["config"]["prefer_skills"]:
            return None
        return registry.find(message)

    @staticmethod
    def _parsed_args_for_skill(
        skill: Skill,
        message: str,
    ) -> dict[str, Any] | None:
        if skill.name != "diagnose-audio":
            return None
        path = extract_audio_path(message)
        return {"path": path} if path is not None else None

    async def _run_skill(
        self,
        skill: Skill,
        message: str,
        session: Session,
        *,
        parsed_args: dict[str, Any] | None = None,
    ) -> tuple[str, Any, bool]:
        context = session["context_manager"]
        context.add_message(Message(role="user", content=message))
        result = await skill.execute(
            SkillInput(raw_input=message, parsed_args=parsed_args),
            self.make_skill_context(session),
        )
        output = result.report or result.error or "Skill 未返回结果"
        context.add_message(Message(role="assistant", content=output))

        if isinstance(result.result, dict):
            self._apply_skill_result(session, result.result)
        self._maybe_checkpoint(session, 0, force=result.success)
        completed = bool(
            result.success
            and isinstance(result.result, dict)
            and result.result.get("report")
        )
        return output, result.result, completed

    async def _run_free_loop(
        self,
        message: str,
        session: Session,
    ) -> tuple[str, bool]:
        context = session["context_manager"]
        context.add_message(Message(role="user", content=message))
        final_text = ""
        completed = False
        stop_reason = "max_iterations"

        for iteration in range(self.config.max_iterations):
            self._raise_if_cancelled(session)
            if self._budget_exhausted():
                stop_reason = "token_budget"
                break

            if iteration > 0:
                reset_stream = getattr(self.config.on_text_delta, "reset", None)
                if callable(reset_stream):
                    reset_stream()

            if context.needs_compaction():
                await context.auto_compact(self.config.query_engine)

            window = context.build()
            response = await self.config.query_engine.query(
                QueryParams(
                    task="agent_loop",
                    provider=self.config.provider,
                    model=self.config.model,
                    messages=window.messages,
                    tools=self.config.dispatcher.get_schemas(),
                    max_tokens=context.config.output_reserve,
                    temperature=self.config.temperature,
                    system_prompt=window.system_prompt,
                    use_cache=False,
                    on_text_delta=self.config.on_text_delta,
                )
            )
            self._track_usage(response.usage)

            if response.type == "text":
                final_text = (response.content or "").strip()
                if final_text:
                    context.add_message(Message(role="assistant", content=final_text))
                    break
                stop_reason = "empty_response"
                continue

            if response.type != "tool_use" or not response.tool_calls:
                stop_reason = "invalid_tool_response"
                break

            context.add_message(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )
            previous_done = session["progress"]["done"]
            executions = await asyncio.gather(
                *(self._execute_tool(call, session) for call in response.tool_calls)
            )
            for execution in executions:
                context.add_tool_result(execution.call.id, execution.output)
                if execution.success and execution.call.name == "generate_report":
                    completed = True
            self._maybe_checkpoint(session, previous_done)

        if final_text:
            return final_text, completed

        fallback = (
            "本轮累计 token 已达到预算上限，请使用 /status 查看用量。"
            if stop_reason == "token_budget"
            else MAX_FALLBACK_TEXT
        )
        context.add_message(Message(role="assistant", content=fallback))
        return fallback, completed

    async def _continue_mock_interview(
        self,
        answer: str,
        session: Session,
    ) -> tuple[str, dict[str, Any], bool]:
        state = session["state"]
        questions = state.get("questions") or []
        current_index = int(state.get("currentIndex", 0))
        context = session["context_manager"]
        context.add_message(Message(role="user", content=answer))

        if current_index >= len(questions):
            output = "模拟面试已经结束，请输入 /mock 开始新一轮。"
            context.add_message(Message(role="assistant", content=output))
            return output, dict(state), True

        raw_question = questions[current_index]
        question = (
            raw_question
            if isinstance(raw_question, dict)
            else raw_question.model_dump(by_alias=True)
        )
        question_text = str(
            question.get("question") or question.get("title") or "未命名题目"
        ).strip()
        question_number = current_index + 1

        kb_result = await self._execute_skill_tool(
            "query_knowledge_base",
            {"question": question_text, "limit": 3},
            session,
        )
        references = []
        if kb_result.success and isinstance(kb_result.data, dict):
            value = kb_result.data.get("results")
            if isinstance(value, list):
                references = [item for item in value if isinstance(item, dict)]
        if not references:
            fallback_reference = self._mock_question_reference(question)
            if fallback_reference is not None:
                references = [fallback_reference]

        if not references:
            output = "当前题目没有可用参考答案，暂时无法评分；请重试或输入 /skip。"
            context.add_message(Message(role="assistant", content=output))
            return output, {"questionIndex": question_number}, False

        diagnosis_result = await self._execute_skill_tool(
            "analyze_content",
            {
                "question": question_text,
                "userAnswer": answer,
                "referenceAnswers": references,
            },
            session,
        )
        if not diagnosis_result.success or not isinstance(diagnosis_result.data, dict):
            message = (
                diagnosis_result.error.message
                if diagnosis_result.error is not None
                else "unknown error"
            )
            output = f"本题诊断失败：{message}。请重试或输入 /skip。"
            context.add_message(Message(role="assistant", content=output))
            return output, {"questionIndex": question_number}, False

        diagnosis = {
            **diagnosis_result.data,
            "questionIndex": question_number,
        }
        answers = state.setdefault("answers", [])
        diagnoses = state.setdefault("diagnoses", [])
        qa_pairs = state.setdefault("qa_pairs", [])
        answers.append(
            {
                "index": question_number,
                "question": question_text,
                "answer": answer,
            }
        )
        diagnoses.append(diagnosis)
        qa_pairs.append(
            {
                "index": question_number,
                "question": question_text,
                "answer": answer,
                "startOffset": 0,
                "endOffset": 0,
            }
        )

        next_index = current_index + 1
        state["currentIndex"] = next_index
        session["progress"] = {
            **session["progress"],
            "total": len(questions),
            "done": next_index,
            "current": min(next_index + 1, len(questions)),
            "phase": f"模拟面试（{next_index}/{len(questions)}）",
        }

        score = diagnosis.get("overallScore", 0)
        missing = diagnosis.get("keyMissing") or []
        feedback = f"本题得分：{score}。"
        if missing:
            feedback += f" 主要遗漏：{'；'.join(str(item) for item in missing[:2])}。"

        if next_index < len(questions):
            next_question = questions[next_index]
            if not isinstance(next_question, dict):
                next_question = next_question.model_dump(by_alias=True)
            next_text = str(
                next_question.get("question")
                or next_question.get("title")
                or "未命名题目"
            ).strip()
            output = (
                f"{feedback}\n\n"
                f"第 {next_index + 1} 题：\n{next_text}\n\n"
                "请回答，或输入 /skip 跳过。"
            )
            context.add_message(Message(role="assistant", content=output))
            return output, {"diagnosis": diagnosis, "currentIndex": next_index}, False

        report_result = await self._execute_skill_tool(
            "generate_report",
            {
                "qaPairs": qa_pairs,
                "contentDiagnoses": diagnoses,
            },
            session,
        )
        if not report_result.success or not isinstance(report_result.data, dict):
            message = (
                report_result.error.message
                if report_result.error is not None
                else "unknown error"
            )
            output = f"{feedback}\n\n模拟面试已结束，但报告生成失败：{message}"
            context.add_message(Message(role="assistant", content=output))
            return output, {"diagnosis": diagnosis}, False

        from skills.diagnose_transcript import format_report_for_user

        state["report"] = report_result.data
        state["latest_report"] = report_result.data
        state["mode"] = "mock-interview-completed"
        output = f"{feedback}\n\n{format_report_for_user(report_result.data)}"
        context.add_message(Message(role="assistant", content=output))
        return output, {"diagnosis": diagnosis, "report": report_result.data}, True

    @staticmethod
    def _mock_question_reference(question: dict[str, Any]) -> dict[str, Any] | None:
        expert_answer = question.get("expertAnswer") or question.get("expert_answer")
        novice_answer = question.get("noviceAnswer") or question.get("novice_answer")
        gap = (
            question.get("gap")
            or question.get("gapAnalysis")
            or question.get("gap_analysis")
        )
        if not all(isinstance(value, str) and value.strip() for value in (
            expert_answer,
            novice_answer,
            gap,
        )):
            return None
        return {
            "question": str(question.get("question") or question.get("title") or ""),
            "noviceAnswer": novice_answer,
            "expertAnswer": expert_answer,
            "gap": gap,
            "dimension": str(question.get("dimension") or "general"),
            "dimensionLabel": question.get("dimensionLabel")
            or question.get("dimension_label"),
            "similarity": float(question.get("similarity", 1.0)),
        }

    async def _execute_tool(
        self,
        tool_call: ToolCall,
        session: Session,
    ) -> ToolExecution:
        self._raise_if_cancelled(session)
        if self.config.on_tool_call is not None:
            self.config.on_tool_call(tool_call.name, tool_call.arguments)

        try:
            result = await self.config.dispatcher.execute(tool_call, session)
        except Exception as error:
            result = ToolResult.service_error(
                f"{tool_call.name} failed outside tool boundary: {error}"
            )

        output = result.model_dump_json(by_alias=True, exclude_none=True)
        if self.config.on_tool_result is not None:
            self.config.on_tool_result(tool_call.name, output)
        return ToolExecution(tool_call, output, result.success)

    async def _execute_skill_tool(
        self,
        name: str,
        input_: dict[str, Any],
        session: Session,
    ) -> ToolResult[Any]:
        previous_done = session["progress"]["done"]
        call = ToolCall(id=str(uuid4()), name=name, arguments=input_)
        execution = await self._execute_tool(call, session)
        self._maybe_checkpoint(session, previous_done)
        return ToolResult[Any].model_validate_json(execution.output)

    def make_skill_context(self, session: Session) -> SkillContext:
        return SkillContext(
            tool_registry=self.config.tool_registry,
            query_engine=self.config.query_engine,
            session=session,
            hooks=self.config.dispatcher.hooks,
            knowledge_base=self.config.knowledge_base,
            workspace_root=self.config.dispatcher.workspace_root,
            metadata={},
            tool_executor=lambda name, input_: self._execute_skill_tool(
                name,
                input_,
                session,
            ),
        )

    def _prepare_command_session(self, session: Session) -> CommandSession:
        runtime = cast(CommandSession, session)
        runtime["query_engine"] = self.config.query_engine
        runtime["skill_registry"] = self.config.skill_registry
        runtime["command_parser"] = self.config.command_parser
        runtime["make_skill_context"] = lambda: self.make_skill_context(session)
        if self.config.session_manager is not None:
            runtime["session_manager"] = self.config.session_manager
        if self.config.restorer is not None:
            runtime["restorer"] = self.config.restorer
        return runtime

    def _refresh_memory(self, question: str, context: ContextManager) -> None:
        memories = self.config.memory_retriever.retrieve_for_diagnosis(question)
        context.set_profile(self.config.memory_retriever.format_for_context(memories))

    def _apply_skill_result(
        self,
        session: Session,
        result: dict[str, Any],
    ) -> None:
        state = session["state"]
        mappings = {
            "pairs": "qa_pairs",
            "contentDiagnoses": "content_diagnoses",
            "speechDiagnoses": "speech_diagnoses",
        }
        for source, target in mappings.items():
            if source in result:
                state[target] = result[source]  # type: ignore[literal-required]
        if "report" in result:
            state["report"] = result["report"]
            state["latest_report"] = result["report"]
        for key in (
            "mode",
            "questions",
            "currentIndex",
            "dimension",
            "answers",
            "diagnoses",
        ):
            if key in result:
                state[key] = result[key]  # type: ignore[literal-required]

    def _maybe_checkpoint(
        self,
        session: Session,
        previous_done: int,
        *,
        force: bool = False,
    ) -> None:
        manager = self.config.checkpoint_manager
        if manager is None:
            return
        current_done = session["progress"]["done"]
        interval = manager.checkpoint_interval
        crossed_boundary = current_done // interval > previous_done // interval
        if not force and not crossed_boundary:
            return
        manager.create(session, session["context_manager"].all_messages)

    def _track_usage(self, usage: TokenUsage) -> None:
        self._usage.input_tokens += usage.input_tokens
        self._usage.output_tokens += usage.output_tokens
        self._usage.total_tokens += usage.input_tokens + usage.output_tokens
        self._usage.iterations += 1

    def _budget_exhausted(self) -> bool:
        limit = self.config.max_budget_tokens
        return limit is not None and self._usage.total_tokens >= limit

    def _raise_if_cancelled(self, session: Session) -> None:
        if session["abort_controller"].is_set():
            raise asyncio.CancelledError("Agent loop cancelled")

    @staticmethod
    def _install_base_context(context: ContextManager) -> None:
        context.set_system_prompt(DEFAULT_SYSTEM_PROMPT)
        context.set_task_context(DEFAULT_TASK_CONTEXT)


def extract_audio_path(message: str) -> str | None:
    """Extract and normalize an audio file path embedded in natural language."""

    quoted = _QUOTED_AUDIO_PATH_RE.search(message)
    if quoted is not None:
        return _normalize_audio_path(quoted.group("path"))

    for pattern in _AUDIO_PATH_RES:
        match = pattern.search(message)
        if match is not None:
            return _normalize_audio_path(match.group("path"))
    return None


def _normalize_audio_path(value: str) -> str:
    path = Path(value.strip()).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return str(path.resolve(strict=False))
