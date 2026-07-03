from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.orchestrator import Orchestrator
    from tools.registry import ToolRegistry


def create_tool_registry(
    *,
    orchestrator: Orchestrator | None = None,
) -> ToolRegistry:
    from tools.analyze_content import AnalyzeContentTool
    from tools.analyze_speech import AnalyzeSpeechTool
    from tools.generate_report import GenerateReportTool
    from tools.knowledge_base import KnowledgeBaseTool
    from tools.registry import ToolRegistry
    from tools.split_qa import SplitQaPairsTool
    from tools.transcribe_audio import TranscribeAudioTool
    from tools.detect_speakers import DetectSpeakersTool

    registry = ToolRegistry()

    registry.register(SplitQaPairsTool())
    registry.register(TranscribeAudioTool())
    registry.register(DetectSpeakersTool())
    registry.register(KnowledgeBaseTool())
    registry.register(AnalyzeContentTool())
    registry.register(AnalyzeSpeechTool())
    registry.register(GenerateReportTool())

    if orchestrator is not None:
        from tools.diagnose_with_sub_agents import DiagnoseWithSubAgentsTool

        registry.register(DiagnoseWithSubAgentsTool(orchestrator))

    return registry
