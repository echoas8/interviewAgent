from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from audio.types import TranscriptResult, TranscriptSegment
from skills.diagnose_audio import DiagnoseAudioSkill
from skills.types import SkillContext, SkillInput
from tools.analyze_speech import AnalyzeSpeechTool
from tools.detect_speakers import DetectSpeakersTool
from tools.transcribe_audio import TranscribeAudioTool
from tools.types import ToolContext, ToolResult


@pytest.mark.asyncio
async def test_detect_speakers_respects_configured_mode() -> None:
    class _Engine:
        def __init__(self) -> None:
            self.calls = 0

        async def query(self, params: object) -> object:
            self.calls += 1
            return SimpleNamespace(
                content='[{"index": 2, "speaker": "candidate"}]'
            )

    payload = {
        "transcript": "请介绍项目。我负责后端。系统成功上线。",
        "timestamps": [
            {"start": 0, "end": 1000, "text": "请介绍项目。"},
            {"start": 1100, "end": 2200, "text": "我负责后端。"},
            {"start": 2300, "end": 3300, "text": "系统成功上线。"},
        ],
    }
    engine = _Engine()
    tool = DetectSpeakersTool()

    heuristic = await tool.execute(
        {**payload, "speakerDetection": "heuristic"},
        ToolContext(query_engine=engine),
    )
    assisted = await tool.execute(
        {**payload, "speakerDetection": "llm_assisted"},
        ToolContext(query_engine=engine),
    )

    assert heuristic.data is not None
    assert heuristic.data["unresolvedCount"] == 1
    assert assisted.data is not None
    assert assisted.data["unresolvedCount"] == 0
    assert engine.calls == 1


@pytest.mark.asyncio
async def test_analyze_speech_uses_custom_threshold_fillers_and_wpm() -> None:
    result = await AnalyzeSpeechTool().execute(
        {
            "transcript": "那个我负责项目开发",
            "timestamps": [
                {"start": 0, "end": 1000, "text": "那个我负责"},
                {"start": 1700, "end": 2700, "text": "项目开发"},
            ],
            "timeUnit": "ms",
            "fillerWords": ["那个"],
            "longPauseThresholdMs": 500,
            "idealWpm": {"min": 200, "max": 280},
        },
        ToolContext(),
    )

    assert result.success is True
    assert result.data is not None
    assert result.data["fillerWords"][0]["word"] == "那个"
    assert result.data["longPauses"] == [{"startMs": 1000, "durationMs": 700}]
    assert "语速偏慢" in result.data["metrics"]["fluency"]["detail"]


@pytest.mark.asyncio
async def test_transcribe_audio_applies_denoise_when_enabled(tmp_path) -> None:
    audio_path = tmp_path / "answer.wav"
    audio_path.write_bytes(b"raw")

    class _Preprocessor:
        available = True

        def denoise(self, source: Path, destination: Path) -> Path:
            destination.write_bytes(source.read_bytes() + b"-denoised")
            return destination

        def probe(self, path: Path) -> object:
            return SimpleNamespace(duration=1)

    class _Adapter:
        preprocessor = _Preprocessor()

        def __init__(self) -> None:
            self.paths: list[Path] = []

        async def transcribe(
            self,
            path: Path,
            *,
            language: str,
            model: str | None,
        ) -> TranscriptResult:
            self.paths.append(path)
            assert path.read_bytes().endswith(b"-denoised")
            return TranscriptResult(
                full_text="测试转写",
                segments=[TranscriptSegment(start=0, end=1000, text="测试转写")],
                language=language,
                duration=1000,
                has_precise_timestamps=True,
            )

    adapter = _Adapter()
    result = await TranscribeAudioTool(adapter).execute(  # type: ignore[arg-type]
        {"audioFilePath": str(audio_path), "language": "zh", "denoise": True},
        ToolContext(),
    )

    assert result.success is True
    assert len(adapter.paths) == 1
    assert adapter.paths[0].name == "denoised.wav"


@pytest.mark.asyncio
async def test_diagnose_audio_passes_session_audio_config_to_tools() -> None:
    calls: dict[str, list[dict[str, Any]]] = {}

    async def execute_tool(name: str, input_: dict[str, Any]) -> ToolResult[Any]:
        calls.setdefault(name, []).append(input_)
        responses: dict[str, dict[str, Any]] = {
            "transcribe_audio": {
                "transcript": "请介绍项目。回答内容很完整。",
                "timestamps": [
                    {"start": 0, "end": 1000, "text": "请介绍项目。"},
                    {"start": 1100, "end": 3000, "text": "回答内容很完整。"},
                ],
                "hasPreciseTimestamps": True,
            },
            "detect_speakers": {
                "labeledTranscript": "面试官：请介绍项目。\n候选人：回答内容很完整。"
            },
            "split_qa_pairs": {
                "pairs": [
                    {
                        "index": 1,
                        "question": "请介绍项目。",
                        "answer": "回答内容很完整。",
                    }
                ]
            },
            "query_knowledge_base": {"results": [{"answer": "参考"}]},
            "analyze_content": {"overallScore": 80},
            "analyze_speech": {"overallScore": 80},
            "generate_report": {
                "summary": {"totalQuestions": 1, "overallScore": 80},
                "perQuestion": [],
                "improvementPlan": {},
            },
        }
        return ToolResult.ok_result(responses[name])

    session = {
        "config": {
            "audio": {
                "language": "en",
                "denoise": True,
                "speaker_detection": "heuristic",
                "filler_words": ["um", "uh"],
                "long_pause_threshold_ms": 1200,
                "ideal_wpm": {"min": 130, "max": 180},
            }
        },
        "progress": {},
    }
    ctx = SkillContext(
        toolRegistry=SimpleNamespace(),
        queryEngine=SimpleNamespace(),
        session=session,
        tool_executor=execute_tool,
    )

    output = await DiagnoseAudioSkill()._execute(
        SkillInput(rawInput="answer.wav"),
        ctx,
    )

    assert output.success is True
    assert calls["transcribe_audio"][0]["language"] == "en"
    assert calls["transcribe_audio"][0]["denoise"] is True
    assert calls["detect_speakers"][0]["speakerDetection"] == "heuristic"
    speech_input = calls["analyze_speech"][0]
    assert speech_input["fillerWords"] == ["um", "uh"]
    assert speech_input["longPauseThresholdMs"] == 1200
    assert speech_input["idealWpm"] == {"min": 130, "max": 180}
