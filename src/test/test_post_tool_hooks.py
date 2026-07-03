from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from core.tools import ToolCall
from hook.post_tool import (
    create_audit_log_hook,
    create_memory_trigger_hook,
    create_result_compress_hook,
    progress_update_hook,
)
from hook.types import HookContext
from permission.audit import AuditLogger
from tools.types import ToolResult


def context(
    *,
    tool_name: str = "demo",
    input: dict[str, Any] | None = None,
    result: ToolResult[Any] | None = None,
    metadata: dict[str, Any] | None = None,
    done: int = 0,
    total: int = 3,
) -> HookContext:
    return HookContext(
        tool_call=ToolCall(
            name=tool_name,
            id="call-1",
            input=input or {},
        ),
        session={  # type: ignore[typeddict-item]
            "id": "session-1",
            "progress": {
                "done": done,
                "total": total,
                "current": done + 1,
                "phase": "诊断中",
            },
        },
        result=result,
        metadata=metadata or {},
    )


@pytest.mark.asyncio
async def test_audit_log_records_tool_execution(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.db")
    hook = create_audit_log_hook(logger)
    ctx = context(
        input={"text": "你" * 300},
        result=ToolResult.ok_result({"answer": "ok"}),
    )

    try:
        assert await hook.execute(ctx) == {"action": "continue"}
        entries = logger.get_tool_execution_log("session-1")
    finally:
        logger.close()

    assert len(entries) == 1
    assert entries[0]["tool_name"] == "demo"
    assert entries[0]["success"] is True
    assert len(str(entries[0]["input_summary"])) == 200
    assert '"success":true' in str(entries[0]["output_summary"])
    assert str(entries[0]["timestamp"]).endswith("Z")


@pytest.mark.asyncio
async def test_audit_log_handles_missing_result(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.db")
    try:
        hook = create_audit_log_hook(logger)
        await hook.execute(context())
        entry = logger.get_tool_execution_log("session-1")[0]
    finally:
        logger.close()

    assert entry["output_summary"] == "no result"
    assert entry["success"] is False


@dataclass
class FakeCompressor:
    compressed: str = '{"compressed":true}'
    calls: list[tuple[str, int]] = field(default_factory=list)

    def compress_tool_output(self, output: str, max_tokens: int) -> str:
        self.calls.append((output, max_tokens))
        return self.compressed


@pytest.mark.asyncio
async def test_result_compress_replaces_large_result_data() -> None:
    compressor = FakeCompressor()
    hook = create_result_compress_hook(compressor, max_tokens=5)  # type: ignore[arg-type]
    original = ToolResult.ok_result({"text": "x" * 100})

    outcome = await hook.execute(context(result=original))

    assert outcome["action"] == "modify_result"
    assert outcome["result"].data == {"compressed": True}
    assert outcome["result"].success is True
    assert original.data == {"text": "x" * 100}
    assert compressor.calls[0][1] == 5


@pytest.mark.asyncio
async def test_result_compress_ignores_small_empty_and_missing_data() -> None:
    compressor = FakeCompressor()
    hook = create_result_compress_hook(compressor, max_tokens=100)  # type: ignore[arg-type]

    for result in (None, ToolResult.ok_result({}), ToolResult.ok_result({"ok": True})):
        assert await hook.execute(context(result=result)) == {"action": "continue"}

    assert compressor.calls == []


@dataclass
class FakeMemoryTriggers:
    single_question_calls: list[tuple[str, Any, Any]] = field(default_factory=list)
    diagnosis_calls: list[Any] = field(default_factory=list)

    def after_single_question(
        self,
        question: str,
        diagnosis: Any,
        dimension: str,
    ) -> None:
        self.single_question_calls.append((question, diagnosis, dimension))

    def after_diagnosis(self, report: Any) -> None:
        self.diagnosis_calls.append(report)


@pytest.mark.asyncio
async def test_memory_trigger_routes_successful_tool_results() -> None:
    triggers = FakeMemoryTriggers()
    hook = create_memory_trigger_hook(triggers)  # type: ignore[arg-type]
    diagnosis = {"overallScore": 42}
    report = {"summary": {"overallScore": 80}}

    await hook.execute(
        context(
            tool_name="analyze_content",
            input={"question": "介绍一下你自己"},
            result=ToolResult.ok_result(diagnosis),
            metadata={"currentDimension": "表达能力"},
        )
    )
    await hook.execute(
        context(
            tool_name="generate_report",
            result=ToolResult.ok_result(report),
        )
    )

    assert triggers.single_question_calls == [
        ("介绍一下你自己", diagnosis, "表达能力")
    ]
    assert triggers.diagnosis_calls == [report]


@pytest.mark.asyncio
async def test_memory_trigger_ignores_failed_or_unrelated_results() -> None:
    triggers = FakeMemoryTriggers()
    hook = create_memory_trigger_hook(triggers)  # type: ignore[arg-type]

    await hook.execute(
        context(
            tool_name="analyze_content",
            result=ToolResult.service_error("failed"),
        )
    )
    await hook.execute(
        context(tool_name="other", result=ToolResult.ok_result({"value": 1}))
    )

    assert triggers.single_question_calls == []
    assert triggers.diagnosis_calls == []


@pytest.mark.asyncio
async def test_progress_update_advances_successful_content_analysis() -> None:
    ctx = context(
        tool_name="analyze_content",
        result=ToolResult.ok_result({"score": 80}),
        done=1,
        total=3,
    )

    assert await progress_update_hook.execute(ctx) == {"action": "continue"}
    assert ctx.session["progress"] == {
        "done": 2,
        "total": 3,
        "current": 3,
        "phase": "诊断中 (2/3)",
    }


@pytest.mark.asyncio
async def test_progress_update_ignores_failed_and_other_tools() -> None:
    failed = context(
        tool_name="analyze_content",
        result=ToolResult.service_error("failed"),
    )
    unrelated = context(tool_name="generate_report", result=ToolResult.ok_result({}))

    await progress_update_hook.execute(failed)
    await progress_update_hook.execute(unrelated)

    assert failed.session["progress"]["done"] == 0
    assert unrelated.session["progress"]["done"] == 0


def test_post_tool_hook_defaults() -> None:
    logger = AuditLogger()
    try:
        audit = create_audit_log_hook(logger)
        compress = create_result_compress_hook(FakeCompressor())  # type: ignore[arg-type]
        memory = create_memory_trigger_hook(FakeMemoryTriggers())  # type: ignore[arg-type]
    finally:
        logger.close()

    assert (audit.name, audit.timing, audit.priority, audit.enabled) == (
        "audit-log",
        "post-tool",
        10,
        True,
    )
    assert (compress.name, compress.timing, compress.priority, compress.enabled) == (
        "result-compress",
        "post-tool",
        20,
        True,
    )
    assert (memory.name, memory.timing, memory.priority, memory.enabled) == (
        "memory-trigger",
        "post-tool",
        30,
        True,
    )
    assert (
        progress_update_hook.name,
        progress_update_hook.timing,
        progress_update_hook.priority,
        progress_update_hook.enabled,
    ) == ("progress-update", "post-tool", 40, True)
