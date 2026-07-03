from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from context import ContextManager
from core.tools import ToolCall
from agent.dispatcher import Dispatcher
from agent.loop import extract_audio_path
from command.registry import create_command_parser
from hook.pipeline import HookPipeline
from main import AgentConfig, AgentLoop, _handle_command
from main import create_parser
from memory import MemoryRetriever, MemoryStore, MemoryTriggers
from query_engine.provider import TokenUsage
from query_engine.stream import ParsedResponse
from tools.types import ToolResult
from skills.types import SkillOutput
from skills import create_skill_registry


class FakeQueryEngine:
    def __init__(self, responses: list[ParsedResponse]) -> None:
        self.responses = list(responses)
        self.calls = []

    async def query(self, params):
        self.calls.append(params)
        response = self.responses.pop(0)
        if params.on_text_delta is not None and response.type == "text":
            params.on_text_delta(response.content or "")
        return response

    def get_usage_summary(self) -> str:
        return "fake usage"


class FakeToolRegistry:
    def __init__(self, result: ToolResult[Any]) -> None:
        self.result = result
        self.calls = []

    def get_schemas(self):
        return []

    async def execute(self, name, input, ctx):
        self.calls.append((name, input, ctx))
        return self.result

    def list(self):
        return [SimpleNamespace(name="analyze_content", description="test tool")]


class FakeSkill:
    name = "test-skill"

    async def execute(self, input, ctx):
        result = await ctx.execute_tool("echo", {"text": input.raw_input})
        return SkillOutput(
            success=result.success,
            result={"tool": result.data},
            report="skill result",
        )


class FakeSkillRegistry:
    def find(self, query):
        return FakeSkill() if "use skill" in query else None

    def resolve(self, name):
        assert name == "test-skill"
        return FakeSkill()


class CapturingAudioSkill:
    name = "diagnose-audio"

    def __init__(self) -> None:
        self.inputs = []

    async def execute(self, input, ctx):
        self.inputs.append(input)
        return SkillOutput(
            success=True,
            result={"path": input.parsed_args["path"]},
            report="audio routed",
        )


class AudioSkillRegistry:
    def __init__(self, skill: CapturingAudioSkill) -> None:
        self.skill = skill

    def find(self, query):
        return self.skill if "音频" in query else None

    def resolve(self, name):
        assert name == "diagnose-audio"
        return self.skill


class RecordingHook:
    def __init__(self, timing, events):
        self.name = f"record-{timing}"
        self.timing = timing
        self.priority = 1
        self.enabled = True
        self.events = events

    async def execute(self, ctx):
        self.events.append((self.timing, ctx.tool_call.name))
        return {"action": "continue"}


def test_cli_start_uses_route_config_by_default() -> None:
    args = create_parser().parse_args(["start"])

    assert args.provider is None
    assert args.model is None


def make_response(
    *,
    response_type: str,
    content: str | None,
    tool_calls: list[ToolCall] | None = None,
    input_tokens: int = 10,
    output_tokens: int = 5,
) -> ParsedResponse:
    return ParsedResponse(
        type=response_type,
        content=content,
        tool_calls=tool_calls or [],
        usage=TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        ),
        stop_reason="tool_use" if response_type == "tool_use" else "end_turn",
    )


@pytest.mark.asyncio
async def test_agent_loop_executes_tool_and_returns_second_model_response(
    tmp_path,
) -> None:
    tool_call = ToolCall(
        id="call_1",
        name="analyze_content",
        arguments={
            "question": "如何设计重试？",
            "userAnswer": "直接重试。",
            "referenceAnswers": [{"dimension": "fault-tolerance"}],
        },
    )
    engine = FakeQueryEngine(
        [
            make_response(
                response_type="tool_use",
                content=None,
                tool_calls=[tool_call],
            ),
            make_response(
                response_type="text",
                content="诊断完成：需要补充退避和重试上限。",
                input_tokens=20,
                output_tokens=8,
            ),
        ]
    )
    registry = FakeToolRegistry(
        ToolResult.ok_result(
            {
                "overallScore": 42,
                "keyMissing": ["没有说明指数退避"],
            }
        )
    )
    deltas: list[str] = []
    tool_events: list[str] = []

    with MemoryStore(tmp_path / "memory.db") as memory_store:
        agent = AgentLoop(
            AgentConfig(
                query_engine=engine,
                tool_registry=registry,
                context_manager=ContextManager(),
                memory_store=memory_store,
                memory_retriever=MemoryRetriever(memory_store),
                memory_triggers=MemoryTriggers(memory_store),
                on_text_delta=deltas.append,
                on_tool_call=lambda name, _input: tool_events.append(f"call:{name}"),
                on_tool_result=lambda name, _output: tool_events.append(
                    f"result:{name}"
                ),
            )
        )

        result = await agent.run("帮我诊断这个回答")

        assert result == "诊断完成：需要补充退避和重试上限。"
        assert deltas == [result]
        assert tool_events == [
            "call:analyze_content",
            "result:analyze_content",
        ]
        assert len(registry.calls) == 1
        assert len(engine.calls) == 2

        second_roles = [message.role for message in engine.calls[1].messages]
        assert second_roles[-3:] == ["user", "assistant", "tool"]
        assert '"success":true' in engine.calls[1].messages[-1].content
        assert engine.calls[0].use_cache is False

        usage = agent.get_usage()
        assert usage.input_tokens == 30
        assert usage.output_tokens == 13
        assert usage.total_tokens == 43
        assert usage.iterations == 2

        weak_points = memory_store.retrieve(
            memory_type="weak_point",
            increment_access=False,
        )
        assert len(weak_points) == 1
        assert weak_points[0].key == "fault-tolerance"


@pytest.mark.asyncio
async def test_agent_loop_returns_fallback_after_tool_iteration_limit(
    tmp_path,
) -> None:
    engine = FakeQueryEngine(
        [
            make_response(
                response_type="tool_use",
                content=None,
                tool_calls=[
                    ToolCall(id="call_1", name="echo", arguments={"text": "hi"})
                ],
            )
        ]
    )
    registry = FakeToolRegistry(ToolResult.ok_result({"text": "hi"}))

    with MemoryStore(tmp_path / "memory.db") as memory_store:
        agent = AgentLoop(
            AgentConfig(
                query_engine=engine,
                tool_registry=registry,
                context_manager=ContextManager(),
                memory_store=memory_store,
                memory_retriever=MemoryRetriever(memory_store),
                memory_triggers=MemoryTriggers(memory_store),
                max_iterations=1,
            )
        )

        result = await agent.run("echo")

        assert "达到迭代或 token 上限" in result
        assert agent.config.context_manager.all_messages[-1].content == result


@pytest.mark.asyncio
async def test_commands_precede_llm_and_skill_tools_use_dispatcher_hooks(
    tmp_path,
) -> None:
    engine = FakeQueryEngine([])
    registry = FakeToolRegistry(ToolResult.ok_result({"text": "ok"}))
    events = []
    hooks = HookPipeline()
    hooks.register(RecordingHook("pre-tool", events))
    hooks.register(RecordingHook("post-tool", events))

    with MemoryStore(tmp_path / "memory.db") as memory_store:
        context = ContextManager()
        agent = AgentLoop(
            AgentConfig(
                query_engine=engine,
                tool_registry=registry,
                context_manager=context,
                memory_store=memory_store,
                memory_retriever=MemoryRetriever(memory_store),
                memory_triggers=MemoryTriggers(memory_store),
                dispatcher=Dispatcher(
                    registry,
                    hooks,
                    query_engine=engine,
                ),
                skill_registry=FakeSkillRegistry(),
                command_parser=create_command_parser(),
            )
        )

        command = await agent.handle_input("/help")
        skill = await agent.handle_input("use skill")

        assert command.route == "command"
        assert skill.route == "skill"
        assert skill.output == "skill result"
        assert engine.calls == []
        assert events == [("pre-tool", "echo"), ("post-tool", "echo")]


@pytest.mark.asyncio
async def test_interactive_audio_request_extracts_path_before_running_skill(
    tmp_path,
) -> None:
    audio = tmp_path / "demo file.wav"
    audio.write_bytes(b"RIFF")
    skill = CapturingAudioSkill()
    engine = FakeQueryEngine([])
    registry = FakeToolRegistry(ToolResult.ok_result())

    with MemoryStore(tmp_path / "memory.db") as memory_store:
        agent = AgentLoop(
            AgentConfig(
                query_engine=engine,
                tool_registry=registry,
                context_manager=ContextManager(),
                memory_store=memory_store,
                memory_retriever=MemoryRetriever(memory_store),
                memory_triggers=MemoryTriggers(memory_store),
                skill_registry=AudioSkillRegistry(skill),
            )
        )

        result = await agent.handle_input(f'请分析一下"{audio}"的音频')

        assert result.route == "skill"
        assert result.output == "audio routed"
        assert skill.inputs[0].raw_input.endswith("的音频")
        assert skill.inputs[0].parsed_args == {"path": str(audio.resolve())}
        assert engine.calls == []


def test_extract_audio_path_supports_unquoted_windows_and_runtime_relative_paths(
    tmp_path,
    monkeypatch,
) -> None:
    windows_path = r"D:\Downloads\interviewAgent\samples\demo.wav"
    assert extract_audio_path(f"你分析一下{windows_path}的音频") == windows_path

    monkeypatch.chdir(tmp_path)
    expected = tmp_path / "samples" / "demo.mp3"
    assert extract_audio_path("分析 ./samples/demo.mp3 的音频") == str(
        expected.resolve()
    )


def test_cli_profile_and_clear_commands(tmp_path, capsys) -> None:
    engine = FakeQueryEngine([])
    registry = FakeToolRegistry(ToolResult.ok_result())

    with MemoryStore(tmp_path / "memory.db") as memory_store:
        retriever = MemoryRetriever(memory_store)
        agent = AgentLoop(
            AgentConfig(
                query_engine=engine,
                tool_registry=registry,
                context_manager=ContextManager(),
                memory_store=memory_store,
                memory_retriever=retriever,
                memory_triggers=MemoryTriggers(memory_store),
            )
        )
        agent.config.context_manager.add_message(
            {"role": "user", "content": "temporary"}
        )

        assert _handle_command(
            '/profile {"targetRole":"后端工程师","techStack":["Python"]}',
            agent=agent,
            engine=engine,
            registry=registry,
            memory_store=memory_store,
            memory_retriever=retriever,
        ) is False
        assert memory_store.get_profile().target_role == "后端工程师"

        assert _handle_command(
            "/clear",
            agent=agent,
            engine=engine,
            registry=registry,
            memory_store=memory_store,
            memory_retriever=retriever,
        ) is False
        assert agent.config.context_manager.all_messages == []
        assert "InterviewAgent" in agent.config.context_manager.build().system_prompt
        assert "画像已更新" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_mock_interview_runs_answer_through_tools_and_finishes_report(
    tmp_path,
) -> None:
    report = {
        "summary": {
            "totalQuestions": 1,
            "overallScore": 82,
            "contentAvg": 82,
            "topStrengths": [],
            "topWeaknesses": ["缺少边界条件"],
        },
        "perQuestion": [
            {
                "index": 1,
                "question": "如何设计重试？",
                "contentScore": 82,
                "keyIssue": "缺少边界条件",
            }
        ],
        "improvementPlan": {
            "immediate": [],
            "shortTerm": [],
            "longTerm": [],
        },
    }

    class KnowledgeBase:
        def sample_questions(self, *, dimension, count):
            assert dimension is None
            assert count == 1
            return [{"question": "如何设计重试？"}]

    class Registry:
        def __init__(self):
            self.calls = []

        def has(self, name):
            return name in {
                "query_knowledge_base",
                "analyze_content",
                "generate_report",
            }

        def get_schemas(self):
            return []

        async def execute(self, name, input, ctx):
            self.calls.append((name, input))
            if name == "query_knowledge_base":
                return ToolResult.ok_result(
                    {
                        "results": [
                            {
                                "question": input["question"],
                                "noviceAnswer": "直接重试",
                                "expertAnswer": "指数退避并设置上限",
                                "gap": "缺少退避策略",
                                "dimension": "fault-tolerance",
                                "similarity": 1.0,
                            }
                        ]
                    }
                )
            if name == "analyze_content":
                return ToolResult.ok_result(
                    {
                        "overallScore": 82,
                        "keyMissing": ["缺少边界条件"],
                        "inaccuracies": [],
                        "strengths": ["提到了指数退避"],
                    }
                )
            assert name == "generate_report"
            return ToolResult.ok_result(report)

    engine = FakeQueryEngine([])
    registry = Registry()
    knowledge_base = KnowledgeBase()
    hooks = HookPipeline()
    with MemoryStore(tmp_path / "memory.db") as memory_store:
        agent = AgentLoop(
            AgentConfig(
                query_engine=engine,
                tool_registry=registry,
                context_manager=ContextManager(),
                memory_store=memory_store,
                memory_retriever=MemoryRetriever(memory_store),
                memory_triggers=MemoryTriggers(memory_store),
                dispatcher=Dispatcher(
                    registry,
                    hooks,
                    query_engine=engine,
                    knowledge_base=knowledge_base,
                ),
                skill_registry=create_skill_registry(),
                command_parser=create_command_parser(),
                knowledge_base=knowledge_base,
            )
        )

        started = await agent.handle_input("/mock --count 1")
        finished = await agent.handle_input("我会使用指数退避，并限制最大次数。")

        assert started.route == "command"
        assert "如何设计重试" in started.output
        assert finished.route == "skill"
        assert "面试诊断报告" in finished.output
        assert [name for name, _ in registry.calls] == [
            "query_knowledge_base",
            "analyze_content",
            "generate_report",
        ]
        assert agent.config.session["state"]["answers"][0]["answer"].startswith(
            "我会使用"
        )
        assert agent.config.session["state"]["latest_report"] == report
        assert agent.config.session["state"]["mode"] == "mock-interview-completed"
        assert engine.calls == []
