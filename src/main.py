from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agent.loop import AgentConfig, AgentLoop, LoopResult, ToolExecution, UsageStats
from app import AppOptions, CliKnowledgeBase, ConsoleStream, create_app
from knowledge.cli import build_knowledge_base
from knowledge.embed import DEFAULT_BATCH_SIZE
from memory.retriever import MemoryRetriever
from memory.store import MemoryStore
from query_engine.engine import QueryEngine
from tools.registry import ToolRegistry


VERSION = "0.1.0"
DATA_DIR = Path(__file__).resolve().parent / "data"


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="interview-diag",
        description="面试诊断 Agent —— 诊断你的面试回答质量",
    )
    parser.add_argument("--version", action="version", version=VERSION)
    commands = parser.add_subparsers(dest="command", required=True)

    start = commands.add_parser("start", help="启动交互式诊断会话")
    _add_runtime_options(start)

    diagnose = commands.add_parser("diagnose", help="直接诊断一个文件")
    diagnose.add_argument("file", type=Path)
    diagnose.add_argument(
        "-f",
        "--format",
        choices=("transcript", "audio"),
        default="transcript",
        help="输入格式",
    )
    diagnose.add_argument("-o", "--output", type=Path, help="报告输出路径")
    _add_runtime_options(diagnose)

    build = commands.add_parser("build-kb", help="构建面试知识库")
    build.add_argument(
        "-d",
        "--dir",
        dest="interview_dir",
        type=Path,
        default=Path("../learn-agent-interview"),
        help="面试题目录",
    )
    build.add_argument(
        "--db",
        dest="db_path",
        type=Path,
        default=DATA_DIR / "knowledge.db",
        help="数据库路径",
    )
    build.add_argument("--strict", action="store_true")
    build.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
    )

    stats = commands.add_parser("stats", help="查看知识库和历史诊断统计")
    _add_storage_options(stats)
    stats.add_argument("--user", default="default")
    return parser


def _add_runtime_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="主力模型（默认使用 config/routes.yaml）",
    )
    parser.add_argument(
        "--provider",
        choices=("deepseek", "openai", "claude"),
    )
    parser.add_argument(
        "--stt",
        choices=("gitee",),
        default="gitee",
        help="STT 引擎（Gitee AI GLM-ASR）",
    )
    parser.add_argument("--offline", action="store_true", help="离线模式")
    parser.add_argument("--user", default="default")
    parser.add_argument("--max-iterations", type=_positive_int, default=8)
    parser.add_argument("--max-budget-tokens", type=_positive_int)
    parser.add_argument("--temperature", type=_temperature, default=0.2)
    parser.add_argument("--no-stream", action="store_true")
    _add_storage_options(parser)


def _add_storage_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--knowledge-db", type=Path, default=DATA_DIR / "knowledge.db")
    parser.add_argument("--memory-db", type=Path, default=DATA_DIR / "memory.db")
    parser.add_argument("--cache-db", type=Path, default=DATA_DIR / "cache.db")
    parser.add_argument("--session-db", type=Path, default=DATA_DIR / "sessions.db")
    parser.add_argument("--audit-db", type=Path, default=DATA_DIR / "audit.db")


async def main(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command == "build-kb":
        if not os.getenv("GITEE_AI_API_KEY"):
            parser.error("build-kb 需要设置 GITEE_AI_API_KEY")
        await build_knowledge_base(
            args.interview_dir,
            args.db_path,
            strict=args.strict,
            batch_size=args.batch_size,
        )
        return 0

    app = await create_app(AppOptions.from_value(args))
    try:
        if args.command == "start":
            return await app.repl()
        if args.command == "diagnose":
            result = await app.diagnose_file(
                args.file,
                format_=args.format,
                output=args.output,
            )
            print(result.output)
            if args.output is not None:
                print(f"报告已写入: {args.output}")
            return 0 if app.session["status"] == "completed" else 1
        if args.command == "stats":
            app.print_stats()
            return 0
        parser.error(f"未知子命令: {args.command}")
    finally:
        await app.close()
    return 2


def sync_main(argv: Sequence[str] | None = None) -> int:
    try:
        return asyncio.run(main(argv))
    except KeyboardInterrupt:
        print("\n已取消。")
        return 130


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("必须大于 0")
    return parsed


def _temperature(value: str) -> float:
    parsed = float(value)
    if not 0 <= parsed <= 2:
        raise argparse.ArgumentTypeError("必须在 0 到 2 之间")
    return parsed


def _handle_command(
    command: str,
    *,
    agent: AgentLoop,
    engine: QueryEngine,
    registry: ToolRegistry,
    memory_store: MemoryStore,
    memory_retriever: MemoryRetriever,
) -> bool:
    """Compatibility adapter for callers using the former CLI helper."""

    name, _, argument = command.partition(" ")
    normalized = name.casefold()
    if normalized in {"/quit", "/exit", "/q"}:
        print("再见。")
        return True
    if normalized == "/clear":
        agent.reset_conversation()
        print("当前对话已清空，长期记忆保留。")
        return False
    if normalized == "/profile":
        if not argument.strip():
            print('用法: /profile {"targetRole":"后端工程师"}')
            return False
        try:
            patch = json.loads(argument)
            if not isinstance(patch, dict):
                raise ValueError("profile JSON 必须是 object")
            profile = memory_store.update_profile(patch)
        except (json.JSONDecodeError, ValueError) as error:
            print(f"画像更新失败: {error}")
            return False
        print("画像已更新：\n" + memory_retriever.profile_manager.format_for_context(profile))
        return False
    if normalized == "/stats":
        usage = agent.get_usage()
        print(
            f"Agent: iterations={usage.iterations}, tokens={usage.total_tokens}\n"
            f"Engine: {engine.get_usage_summary()}\n"
            f"{agent.config.context_manager.get_stats()}"
        )
        return False
    if normalized == "/tools":
        for item in registry.list():
            print(f"- {item.name}: {item.description}")
        return False
    print(f"未知命令: {name}")
    return False


__all__ = [
    "AgentConfig",
    "AgentLoop",
    "AppOptions",
    "CliKnowledgeBase",
    "ConsoleStream",
    "LoopResult",
    "ToolExecution",
    "UsageStats",
    "create_app",
    "create_parser",
    "main",
    "sync_main",
]


if __name__ == "__main__":
    raise SystemExit(sync_main())
