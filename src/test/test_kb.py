# tests/tools/test_knowledge_base.py

from __future__ import annotations

import pytest

from knowledge.types import SearchResult
from tools.knowledge_base import (
    KnowledgeBaseTool,
    merge_and_rank,
    KBResult,
)
from tools.types import ToolContext


class FakeKnowledgeBase:
    def search_fts(self, question: str, *, dimension=None, limit=6):
        return [
            {
                "question": "什么是 tool calling？",
                "noviceAnswer": "就是调用工具。",
                "expertAnswer": "Tool calling 是模型通过结构化参数调用外部函数或系统能力的机制。",
                "gap": "新手回答缺少结构化调用、参数 schema 和执行闭环。",
                "dimension": "tool-calling",
                "similarity": 0.72,
            }
        ]


    async def search_embedding(self, question: str, *, dimension=None, limit=6):
        result = dict(self.search_fts(question, dimension=dimension, limit=limit)[0])
        result["question"] = "How should tool calling be understood?"
        result["similarity"] = 0.91
        return [result]


class UnifiedKnowledgeBase:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def search(self, question: str, opts: dict[str, object]):
        self.calls.append((question, opts))
        return [
            SearchResult(
                id="memory-context:1",
                dimension="memory-context",
                dimensionLabel="记忆与上下文",
                question="Agent 的记忆系统怎么设计？",
                source=None,
                noviceAnswer="保存聊天记录。",
                expertAnswer="分层设计短期、长期和情景记忆。",
                gapAnalysis="缺少生命周期和检索策略。",
                keywords=["memory"],
                similarity=0.91,
                matchType="both",
            )
        ]

    def search_fts(self, *args, **kwargs):
        raise AssertionError("unified search should be preferred")

    async def search_embedding(self, *args, **kwargs):
        raise AssertionError("unified search should be preferred")

    async def _unused_embedding_fixture(self, question: str, *, dimension=None, limit=6):
        return [
            {
                "question": "如何理解 tool calling？",
                "noviceAnswer": "模型会用工具。",
                "expertAnswer": "模型根据上下文选择工具，生成符合 JSON Schema 的参数，并由外部执行器返回结果。",
                "gap": "新手回答没有说明 schema、dispatcher 和 tool result 回传。",
                "dimension": "tool-calling",
                "similarity": 0.91,
            }
        ]


@pytest.mark.asyncio
async def test_query_knowledge_base_tool() -> None:
    tool = KnowledgeBaseTool()

    result = await tool.execute(
        {
            "question": "请解释 tool calling",
            "dimension": "tool-calling",
            "limit": 2,
        },
        ToolContext(
            knowledge_base=FakeKnowledgeBase()
        ),
    )

    assert result.success is True
    assert result.data is not None
    assert result.data["totalMatched"] == 2
    assert result.data["results"][0]["similarity"] == 0.91
    assert "expertAnswer" in result.data["results"][0]


@pytest.mark.asyncio
async def test_query_knowledge_base_requires_dependency() -> None:
    tool = KnowledgeBaseTool()

    result = await tool.execute(
        {
            "question": "什么是 memory？",
        },
        ToolContext(),
    )

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "service_error"


@pytest.mark.asyncio
async def test_query_knowledge_base_prefers_unified_hybrid_search() -> None:
    knowledge_base = UnifiedKnowledgeBase()

    result = await KnowledgeBaseTool().execute(
        {
            "question": "Agent 怎么保存长期记忆？",
            "dimension": "memory",
            "limit": 1,
        },
        ToolContext(knowledge_base=knowledge_base),
    )

    assert result.success is True
    assert knowledge_base.calls == [
        (
            "Agent 怎么保存长期记忆？",
            {"dimension": "memory-context", "limit": 1},
        )
    ]
    assert result.data is not None
    assert result.data["totalMatched"] == 1
    assert result.data["results"][0]["dimension"] == "memory-context"
    assert result.data["results"][0]["dimensionLabel"] == "记忆与上下文"


def test_merge_and_rank_deduplicates_and_boosts() -> None:
    fts = [
        KBResult(
            question="什么是 memory？",
            noviceAnswer="记住信息。",
            expertAnswer="Memory 是 Agent 在会话内外保存、召回和更新状态的机制。",
            gap="缺少生命周期和召回策略。",
            dimension="memory",
            similarity=0.7,
        )
    ]

    embedding = [
        KBResult(
            question="什么是 memory？",
            noviceAnswer="保存上下文。",
            expertAnswer="Memory 是 Agent 在任务中维护长期和短期状态的机制。",
            gap="缺少持久化和检索策略。",
            dimension="memory",
            similarity=0.8,
        )
    ]

    merged = merge_and_rank(
        fts=fts,
        embedding=embedding,
        limit=3,
    )

    assert len(merged) == 1
    assert merged[0].similarity == pytest.approx(0.83)
