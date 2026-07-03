# tests/tools/test_generate_report.py

from __future__ import annotations

import pytest

from tools.generate_report import (
    GenerateReportTool,
    find_top_recurring,
)
from tools.types import ToolContext


def test_find_top_recurring() -> None:
    result = find_top_recurring(
        [
            "召回策略",
            "上下文压缩",
            "召回策略",
            "权限控制",
            "上下文压缩",
            "召回策略",
        ],
        2,
    )

    assert result == ["召回策略", "上下文压缩"]


@pytest.mark.asyncio
async def test_generate_report_without_query_engine_uses_fallback_plan() -> None:
    tool = GenerateReportTool()

    result = await tool.execute(
        {
            "qaPairs": [
                {
                    "index": 1,
                    "question": "Agent memory 如何设计？",
                    "answer": "保存历史记录。",
                },
                {
                    "index": 2,
                    "question": "Tool calling 如何设计？",
                    "answer": "模型调用函数。",
                },
            ],
            "contentDiagnoses": [
                {
                    "overallScore": 60,
                    "dimensions": {
                        "completeness": {"score": 55, "detail": "遗漏关键点。"},
                        "depth": {"score": 50, "detail": "分析偏浅。"},
                        "accuracy": {"score": 80, "detail": "基本准确。"},
                        "practicality": {"score": 55, "detail": "缺少案例。"},
                    },
                    "keyMissing": ["召回策略", "上下文压缩"],
                    "inaccuracies": [],
                    "strengths": ["知道需要保存上下文"],
                    "improvementPlan": "补充 memory 分层。",
                },
                {
                    "overallScore": 70,
                    "dimensions": {
                        "completeness": {"score": 65, "detail": "覆盖部分。"},
                        "depth": {"score": 60, "detail": "还可以更深入。"},
                        "accuracy": {"score": 75, "detail": "基本正确。"},
                        "practicality": {"score": 60, "detail": "实践不足。"},
                    },
                    "keyMissing": ["Schema 设计", "召回策略"],
                    "inaccuracies": [],
                    "strengths": ["知道 tool calling 是函数调用"],
                    "improvementPlan": "补充 schema 和 dispatcher。",
                },
            ],
        },
        ToolContext(),
    )

    assert result.success is True
    assert result.data is not None

    summary = result.data["summary"]

    assert summary["totalQuestions"] == 2
    assert summary["contentAvg"] == 65
    assert summary["overallScore"] == 65
    assert summary["topWeaknesses"][0] == "召回策略"

    assert len(result.data["perQuestion"]) == 2
    assert result.data["perQuestion"][0]["contentScore"] == 60
    assert "improvementPlan" in result.data


@pytest.mark.asyncio
async def test_generate_report_with_speech_scores() -> None:
    tool = GenerateReportTool()

    result = await tool.execute(
        {
            "qaPairs": [
                {
                    "index": 1,
                    "question": "请介绍项目。",
                    "answer": "我做了推荐系统。",
                }
            ],
            "contentDiagnoses": [
                {
                    "overallScore": 80,
                    "dimensions": {
                        "completeness": {"score": 80, "detail": ""},
                        "depth": {"score": 75, "detail": ""},
                        "accuracy": {"score": 85, "detail": ""},
                        "practicality": {"score": 80, "detail": ""},
                    },
                    "keyMissing": [],
                    "inaccuracies": [],
                    "strengths": ["结构清晰"],
                    "improvementPlan": "补充更多指标。",
                }
            ],
            "speechDiagnoses": [
                {
                    "overallScore": 60,
                    "metrics": {},
                    "fillerWords": [],
                    "longPauses": [],
                    "suggestion": "减少停顿。",
                }
            ],
        },
        ToolContext(),
    )

    assert result.success is True
    assert result.data["summary"]["contentAvg"] == 80
    assert result.data["summary"]["speechAvg"] == 60
    assert result.data["summary"]["overallScore"] == 75


@pytest.mark.asyncio
async def test_generate_report_keeps_sparse_diagnosis_on_original_question() -> None:
    tool = GenerateReportTool()
    result = await tool.execute(
        {
            "qaPairs": [
                {"index": 1, "question": "第一题", "answer": "跳过"},
                {"index": 2, "question": "第二题", "answer": "有效回答"},
            ],
            "contentDiagnoses": [
                {
                    "questionIndex": 2,
                    "overallScore": 88,
                    "keyMissing": ["第二题遗漏"],
                    "inaccuracies": [],
                    "strengths": [],
                }
            ],
        },
        ToolContext(),
    )

    assert result.success is True
    assert result.data["perQuestion"][0]["contentScore"] == 0
    assert result.data["perQuestion"][1]["contentScore"] == 88
    assert result.data["perQuestion"][1]["keyIssue"] == "第二题遗漏"


@pytest.mark.asyncio
async def test_generate_report_compared_to_last() -> None:
    tool = GenerateReportTool()

    result = await tool.execute(
        {
            "qaPairs": [
                {
                    "index": 1,
                    "question": "Agent memory 如何设计？",
                    "answer": "保存历史记录。",
                }
            ],
            "contentDiagnoses": [
                {
                    "overallScore": 70,
                    "dimensions": {
                        "completeness": {"score": 70, "detail": ""},
                        "depth": {"score": 65, "detail": ""},
                        "accuracy": {"score": 80, "detail": ""},
                        "practicality": {"score": 60, "detail": ""},
                    },
                    "keyMissing": ["召回策略"],
                    "inaccuracies": [],
                    "strengths": ["方向正确"],
                    "improvementPlan": "补充召回策略。",
                }
            ],
            "userProfile": {
                "lastDiagnosisScore": 60,
                "lastDimensionScores": {
                    "completeness": 60,
                    "depth": 70,
                    "accuracy": 75,
                    "practicality": 60,
                },
            },
        },
        ToolContext(),
    )

    assert result.success is True
    assert result.data["comparedToLast"]["scoreChange"] == 10
    assert "completeness" in result.data["comparedToLast"]["improvedDimensions"]
    assert "depth" in result.data["comparedToLast"]["declinedDimensions"]
