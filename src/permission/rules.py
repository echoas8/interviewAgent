"""Built-in permission rules."""

from __future__ import annotations

import re

from .types import PermissionRule

DEFAULT_RULES: tuple[PermissionRule, ...] = (
    PermissionRule(
        id="allow-sub-agent-diagnosis",
        name="允许子 Agent 多维诊断",
        match={"type": "tool_name", "pattern": "diagnose_with_sub_agents"},
        level="low",
        action="allow",
        reason="只读诊断流程，不写入外部系统",
    ),
    PermissionRule(
        id="allow-split-qa",
        name="允许拆分Q&A",
        match={"type": "tool_name", "pattern": "split_qa_pairs"},
        level="low",
        action="allow",
        reason="纯文本处理，无副作用",
    ),
    PermissionRule(
        id="allow-analyze-content",
        name="允许内容诊断",
        match={"type": "tool_name", "pattern": "analyze_content"},
        level="low",
        action="allow",
        reason="LLM 分析，不写入外部系统",
    ),
    PermissionRule(
        id="allow-analyze-speech",
        name="允许语音分析",
        match={"type": "tool_name", "pattern": "analyze_speech"},
        level="low",
        action="allow",
        reason="本地计算，无外部调用",
    ),
    PermissionRule(
        id="allow-detect-speakers",
        name="允许说话人角色标注",
        match={"type": "tool_name", "pattern": "detect_speakers"},
        level="low",
        action="allow",
        reason="基于转写文本标注面试官和候选人角色",
    ),
    PermissionRule(
        id="allow-knowledge-query",
        name="允许知识库检索",
        match={"type": "tool_name", "pattern": "query_knowledge_base"},
        level="low",
        action="allow",
        reason="只读本地数据库",
    ),
    PermissionRule(
        id="allow-generate-report",
        name="允许生成报告",
        match={"type": "tool_name", "pattern": "generate_report"},
        level="low",
        action="allow",
        reason="汇总已有数据，无新副作用",
    ),
    PermissionRule(
        id="confirm-transcribe",
        name="STT 转写确认",
        match={"type": "tool_name", "pattern": "transcribe_audio"},
        level="medium",
        action="confirm",
        reason="将上传音频到外部 STT 服务处理",
        remember_approval=True,
    ),
    PermissionRule(
        id="confirm-read-file",
        name="读取文件确认",
        match={"type": "tool_name", "pattern": "read_file"},
        level="medium",
        action="confirm",
        reason="读取用户本地文件",
        remember_approval=True,
    ),
    PermissionRule(
        id="confirm-save-memory",
        name="保存记忆确认",
        match={"type": "operation", "category": "memory_write"},
        level="high",
        action="confirm",
        reason="将面试相关内容持久化保存",
    ),
    PermissionRule(
        id="confirm-export",
        name="导出确认",
        match={"type": "tool_name", "pattern": re.compile(r"export|share")},
        level="high",
        action="confirm",
        reason="将诊断报告导出到外部",
    ),
    PermissionRule(
        id="deny-network-unknown",
        name="拒绝未知网络请求",
        match={"type": "operation", "category": "network_unknown"},
        level="critical",
        action="deny",
        reason="未识别的外部网络调用",
    ),
)
