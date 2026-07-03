# tests/tools/test_split_qa.py

from __future__ import annotations

import pytest

from tools.split_qa import (
    SplitQaPairsTool,
    detect_format,
    split_labeled,
)
from tools.types import ToolContext


def test_detect_format_labeled() -> None:
    text = """
面试官：请介绍一下你最近做的项目。
候选人：我最近负责一个推荐系统项目。
面试官：你在里面负责什么？
候选人：我主要负责召回和排序。
"""
    assert detect_format(text) == "labeled"


def test_detect_format_raw() -> None:
    text = "请介绍一下你最近做的项目。我最近负责一个推荐系统项目，主要做召回和排序。"
    assert detect_format(text) == "raw"


def test_split_labeled_chinese() -> None:
    text = """
面试官：请介绍一下你最近做的项目。
候选人：我最近负责一个推荐系统项目。
面试官：你在里面负责什么？
候选人：我主要负责召回和排序。
"""

    pairs = split_labeled(text)

    assert len(pairs) == 2
    assert pairs[0].index == 1
    assert pairs[0].question == "请介绍一下你最近做的项目。"
    assert pairs[0].answer == "我最近负责一个推荐系统项目。"
    assert pairs[1].question == "你在里面负责什么？"


def test_split_labeled_english() -> None:
    text = """
Interviewer: Tell me about your latest project.
Candidate: I built a recommendation system.
Q: What was your role?
A: I owned retrieval and ranking.
"""

    pairs = split_labeled(text)

    assert len(pairs) == 2
    assert pairs[0].question == "Tell me about your latest project."
    assert pairs[0].answer == "I built a recommendation system."
    assert pairs[1].question == "What was your role?"
    assert pairs[1].answer == "I owned retrieval and ranking."


@pytest.mark.asyncio
async def test_split_qa_tool_rejects_short_transcript() -> None:
    tool = SplitQaPairsTool()

    result = await tool.execute(
        {
            "transcript": "太短",
            "format": "auto",
        },
        ToolContext(),
    )

    assert result.success is False
    assert result.error is not None
    assert result.error.code == "input_error"


@pytest.mark.asyncio
async def test_split_qa_tool_labeled() -> None:
    tool = SplitQaPairsTool()

    transcript = """
面试官：请介绍一下你最近做的项目。
候选人：我最近负责一个推荐系统项目，主要做召回和排序。
面试官：你遇到的最大挑战是什么？
候选人：主要是冷启动问题，我通过规则和 embedding 混合召回解决。
"""

    result = await tool.execute(
        {
            "transcript": transcript,
            "format": "labeled",
        },
        ToolContext(),
    )

    assert result.success is True
    assert result.data is not None
    assert result.data["total_questions"] == 2
    assert result.data["format"] == "labeled"