from __future__ import annotations

import json
import os
from argparse import Namespace
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.dispatcher import Dispatcher
from agent.loop import AgentConfig, AgentLoop, LoopResult
from agent.orchestrator import Orchestrator
from agent.sub_agent import SubAgentRuntime
from command.registry import create_command_parser
from context.manager import ContextManager
from hook.pipeline import HookPipeline
from hook.post_tool import (
    create_audit_log_hook,
    create_memory_trigger_hook,
    create_result_compress_hook,
    progress_update_hook,
)
from hook.pre_tool import (
    create_budget_check_hook,
    create_permission_check_hook,
    input_sanitize_hook,
)
from knowledge.search import KnowledgeSearch
from knowledge.store import KnowledgeStore
from knowledge.types import SearchOptions, SearchResult
from memory.retriever import MemoryRetriever
from memory.store import MemoryStore
from memory.triggers import MemoryTriggers
from permission.audit import AuditLogger
from permission.gate import PermissionGate
from query_engine.engine import QueryEngine, QueryEngineConfig
from session.checkpoint import CheckpointManager
from session.manager import SessionManager
from session.rewind import SessionRestorer
from session.types import Session
from skills import create_skill_registry
from tools import create_tool_registry


DATA_DIR = Path(__file__).resolve().parent / "data"
MAX_TOOL_PREVIEW_CHARS = 240


@dataclass
class AppOptions:
    model: str | None = None
    provider: str | None = None
    stt: str = "gitee"
    offline: bool = False
    user: str = "default"
    knowledge_db: Path = DATA_DIR / "knowledge.db"
    memory_db: Path = DATA_DIR / "memory.db"
    cache_db: Path = DATA_DIR / "cache.db"
    session_db: Path = DATA_DIR / "sessions.db"
    audit_db: Path = DATA_DIR / "audit.db"
    max_iterations: int = 8
    max_budget_tokens: int | None = None
    temperature: float = 0.2
    no_stream: bool = False

    @classmethod
    def from_value(
        cls,
        value: AppOptions | Namespace | Mapping[str, Any] | None,
    ) -> AppOptions:
        if isinstance(value, cls):
            return value
        if isinstance(value, Namespace):
            data = vars(value)
        else:
            data = dict(value or {})
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: data[key] for key in allowed if key in data})


class CliKnowledgeBase:
    def __init__(
        self,
        store: KnowledgeStore,
        search: KnowledgeSearch,
        *,
        use_embeddings: bool,
    ) -> None:
        self.store = store
        self.search_engine = search
        self.use_embeddings = use_embeddings

    async def search(
        self,
        question: str,
        options: SearchOptions | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[SearchResult]:
        if options is None and kwargs:
            options = kwargs
        resolved = (
            options
            if isinstance(options, SearchOptions)
            else SearchOptions.model_validate(options or {})
        )
        if self.use_embeddings:
            return await self.search_engine.search(question, resolved)
        return self.search_engine.search_fts(
            question,
            dimension=resolved.dimension,
            limit=resolved.limit,
        )

    def sample_questions(
        self,
        *,
        dimension: str | None = None,
        count: int,
    ) -> list[Any]:
        return self.store.sample_questions(dimension=dimension, count=count)


class ConsoleStream:
    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.wrote = False

    def reset(self) -> None:
        self.wrote = False

    def __call__(self, text: str) -> None:
        if not self.enabled:
            return
        if not self.wrote:
            print("Agent> ", end="", flush=True)
        print(text, end="", flush=True)
        self.wrote = True


class InterviewApp:
    def __init__(self, options: AppOptions) -> None:
        self.options = options
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        self.engine = QueryEngine(
            QueryEngineConfig(
                anthropic_api_key=None if options.offline else os.getenv("ANTHROPIC_API_KEY"),
                openai_api_key=None if options.offline else os.getenv("OPENAI_API_KEY"),
                deepseek_api_key=None if options.offline else os.getenv("DEEPSEEK_API_KEY"),
                gitee_ai_api_key=None if options.offline else os.getenv("GITEE_AI_API_KEY"),
                cache_path=options.cache_db,
            )
        )
        self.knowledge_store = KnowledgeStore(options.knowledge_db)
        self.memory_store = MemoryStore(options.memory_db, namespace=options.user)
        self.session_manager = SessionManager(options.session_db)
        self.checkpoint_manager = CheckpointManager(self.session_manager)
        self.restorer = SessionRestorer(
            self.session_manager,
            self.checkpoint_manager,
        )
        self.audit_logger = AuditLogger(options.audit_db)

        embedding_provider = self.engine.embedding_providers.get("gitee_embedding")
        self.knowledge_search = KnowledgeSearch(
            self.knowledge_store,
            embedding_provider=embedding_provider,
        )
        self.knowledge_base = CliKnowledgeBase(
            self.knowledge_store,
            self.knowledge_search,
            use_embeddings=embedding_provider is not None,
        )
        self.memory_retriever = MemoryRetriever(self.memory_store)
        self.memory_triggers = MemoryTriggers(self.memory_store)
        # Sub-agents receive only the primitive tool set. The main agent gets
        # an additional orchestration tool, preventing recursive delegation.
        self.sub_agent_tool_registry = create_tool_registry()
        self.sub_agent_runtime = SubAgentRuntime(
            self.engine,
            self.sub_agent_tool_registry,
            knowledge_base=self.knowledge_base,
        )
        self.orchestrator = Orchestrator(self.sub_agent_runtime)
        self.tool_registry = create_tool_registry(orchestrator=self.orchestrator)
        self.skill_registry = create_skill_registry()
        self.command_parser = create_command_parser()
        self.stream = ConsoleStream(enabled=not options.no_stream)

        context_manager = ContextManager()
        hooks = self._create_hooks(context_manager)
        self.dispatcher = Dispatcher(
            self.tool_registry,
            hooks,
            query_engine=self.engine,
            knowledge_base=self.knowledge_base,
        )
        provider, model = self._resolve_chat_route()
        self.agent = AgentLoop(
            AgentConfig(
                query_engine=self.engine,
                tool_registry=self.tool_registry,
                context_manager=context_manager,
                memory_store=self.memory_store,
                memory_retriever=self.memory_retriever,
                memory_triggers=self.memory_triggers,
                dispatcher=self.dispatcher,
                skill_registry=self.skill_registry,
                command_parser=self.command_parser,
                session_manager=self.session_manager,
                checkpoint_manager=self.checkpoint_manager,
                restorer=self.restorer,
                knowledge_base=self.knowledge_base,
                max_iterations=options.max_iterations,
                max_budget_tokens=options.max_budget_tokens,
                provider=provider,
                model=model,
                temperature=options.temperature,
                on_text_delta=self.stream if self.stream.enabled else None,
                on_tool_call=_console_tool_call,
                on_tool_result=_console_tool_result,
            )
        )
        self.session = self.agent.config.session

    async def repl(self) -> int:
        selected_provider = self.agent.config.provider
        if selected_provider not in self.engine.providers:
            mode = (
                "离线模式尚未配置本地 LLM"
                if self.options.offline
                else f"未配置 {selected_provider} 的 API Key"
            )
            print(f"无法启动诊断会话：{mode}。")
            return 2

        self.new_session()
        self._print_banner()
        try:
            while True:
                try:
                    input_ = input("你> ").strip()
                except EOFError:
                    print()
                    break
                if not input_:
                    continue

                self.stream.reset()
                result = await self.agent.handle_input(input_, self.session)
                self._accept_result_session(result)
                if self.stream.wrote:
                    print()
                elif result.output:
                    print(f"Agent> {result.output}")

                if result.action == "exit":
                    break
                if result.action == "new_session":
                    self.new_session()
        except KeyboardInterrupt:
            print("\n已停止。")
        return 0

    async def diagnose_file(
        self,
        file: str | Path,
        *,
        format_: str = "transcript",
        output: str | Path | None = None,
    ) -> LoopResult:
        path = Path(file)
        if not path.is_file():
            raise FileNotFoundError(path)
        if format_ not in {"transcript", "audio"}:
            raise ValueError("format must be transcript or audio")

        if format_ == "transcript":
            content = path.read_text(encoding="utf-8")
            raw_input = content
            parsed_args = {"transcript": content}
            skill_name = "diagnose-transcript"
        else:
            raw_input = str(path)
            parsed_args = {"path": str(path), "stt": self.options.stt}
            skill_name = "diagnose-audio"

        self.session = self._create_session(
            ContextManager(),
            input_type=format_,
            content=str(path),
        )
        self._bind_session(self.session)
        result = await self.agent.run_skill(
            skill_name,
            raw_input,
            self.session,
            parsed_args=parsed_args,
        )
        if output is not None:
            destination = Path(output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(result.output, encoding="utf-8")
        return result

    def print_stats(self) -> None:
        knowledge = self.knowledge_store.get_stats()
        memory = self.memory_store.get_stats()
        sessions = self.session_manager.list()
        completed = sum(item["status"] == "completed" for item in sessions)
        print(
            f"知识库: {knowledge['totalEntries']} 条，"
            f"{knowledge['dimensions']} 个维度，"
            f"{knowledge['withEmbedding']} 条向量\n"
            f"记忆: {memory.total} 条，按类型 {memory.by_type}\n"
            f"会话: {len(sessions)} 次，已完成 {completed} 次"
        )

    def new_session(self) -> Session:
        self.session = self._create_session(ContextManager())
        self._bind_session(self.session)
        return self.session

    async def close(self) -> None:
        self.audit_logger.close()
        await self.knowledge_search.aclose()
        await self.engine.aclose()
        self.session_manager.close()
        self.memory_store.close()
        self.knowledge_store.close()

    def _create_hooks(self, context_manager: ContextManager) -> HookPipeline:
        hooks = HookPipeline()
        hooks.register(create_permission_check_hook(PermissionGate(audit=self.audit_logger)))
        hooks.register(input_sanitize_hook)
        hooks.register(create_budget_check_hook(self.engine.token_counter))
        hooks.register(create_audit_log_hook(self.audit_logger))
        hooks.register(create_result_compress_hook(context_manager.compressor))
        hooks.register(create_memory_trigger_hook(self.memory_triggers))
        hooks.register(progress_update_hook)
        return hooks

    def _create_session(
        self,
        context_manager: ContextManager,
        *,
        input_type: str = "transcript",
        content: str = "Interactive conversation",
    ) -> Session:
        session = self.session_manager.create(
            {"type": input_type, "content": content},  # type: ignore[typeddict-item]
            {
                "model": self.options.model or "default",
                "temperature": self.options.temperature,
                "max_budget": 1.0,
                "prefer_skills": True,
            },
        )
        session["context_manager"] = context_manager
        self.session_manager.save(session)
        return session

    def _bind_session(self, session: Session) -> None:
        self.agent.config.session = session
        self.agent.config.context_manager = session["context_manager"]
        self.agent.config.cancellation_event = session["abort_controller"]

    def _accept_result_session(self, result: LoopResult) -> None:
        if result.route == "command" and isinstance(result.data, dict):
            if "id" in result.data and "context_manager" in result.data:
                self.session = result.data  # type: ignore[assignment]
                self._bind_session(self.session)

    def _resolve_chat_route(self) -> tuple[str, str]:
        requested_provider = self.options.provider
        if requested_provider is None and self.options.model:
            if self.options.model.startswith("claude"):
                requested_provider = "claude"
            elif self.options.model.startswith("gpt"):
                requested_provider = "openai"

        provider = requested_provider or self.engine.config.default_provider
        if provider not in self.engine.providers and requested_provider is None:
            provider = next(iter(self.engine.providers), provider)
        model = self.options.model or self.engine.config.default_model
        return str(provider), str(model)

    def _print_banner(self) -> None:
        stats = self.knowledge_store.get_stats()
        provider = self.agent.config.provider
        model = self.agent.config.model
        print(
            "InterviewAgent 已启动\n"
            f"模型: {provider}/{model}\n"
            f"用户: {self.options.user} | 知识条目: {stats['totalEntries']}\n"
            "输入 /help 查看命令，/exit 退出。\n"
        )


async def create_app(
    options: AppOptions | Namespace | Mapping[str, Any] | None = None,
) -> InterviewApp:
    return InterviewApp(AppOptions.from_value(options))


def _console_tool_call(name: str, arguments: dict[str, Any]) -> None:
    preview = json.dumps(arguments, ensure_ascii=False)
    print(f"\n[调用工具] {name} {preview[:MAX_TOOL_PREVIEW_CHARS]}")


def _console_tool_result(name: str, output: str) -> None:
    compact = " ".join(output.split())
    suffix = "..." if len(compact) > MAX_TOOL_PREVIEW_CHARS else ""
    print(f"[工具结果] {name}: {compact[:MAX_TOOL_PREVIEW_CHARS]}{suffix}")
