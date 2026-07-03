from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from audio.gitee_asr import GiteeASRAdapter
from audio.types import AudioMetadata
from audio.speaker_detect import SpeakerDetector
from audio.types import TranscriptResult, TranscriptSegment, TranscriptWord
from audio.utils import transcript_result_to_dict
from tools import create_tool_registry
from tools.transcribe_audio import TranscribeAudioTool
from tools.types import ToolContext


class _FakeTranscriptions:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self.response


class _UnavailablePreprocessor:
    available = False

    def probe(self, path: Path) -> object:
        raise FileNotFoundError("ffprobe")


@pytest.mark.asyncio
async def test_gitee_asr_uses_minimal_compatible_request_and_text_fallback(tmp_path) -> None:
    audio = tmp_path / "answer.mp3"
    audio.write_bytes(b"fake audio")
    transcriptions = _FakeTranscriptions(SimpleNamespace(text="测试转写"))
    client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=transcriptions),
    )
    adapter = GiteeASRAdapter(
        client=client,
        preprocessor=_UnavailablePreprocessor(),  # type: ignore[arg-type]
    )

    result = await adapter.transcribe(audio)

    assert set(transcriptions.calls[0]) == {"file", "model"}
    assert transcriptions.calls[0]["model"] == "GLM-ASR"
    assert result.full_text == "测试转写"
    assert result.has_precise_timestamps is False
    assert result.segments == [TranscriptSegment(start=0, end=0, text="测试转写")]


@pytest.mark.asyncio
async def test_gitee_asr_parses_verbose_segments_if_provider_adds_them(tmp_path) -> None:
    audio = tmp_path / "answer.wav"
    audio.write_bytes(b"fake audio")
    response = {
        "text": "你好 世界",
        "language": "zh",
        "duration": 2.5,
        "segments": [
            {
                "id": 3,
                "seek": 8,
                "start": 0.25,
                "end": 1.5,
                "text": "你好",
                "tokens": [50364, 24184],
                "temperature": 0,
                "avg_logprob": -0.1,
                "compression_ratio": 1.2,
                "no_speech_prob": 0.01,
                "words": [
                    {"word": "你", "start": 0.25, "end": 0.8, "probability": 0.98},
                    {"word": "好", "start": 0.8, "end": 1.5, "probability": 0.96},
                ],
            },
            {"start": 1.5, "end": 2.5, "text": "世界"},
        ],
    }
    client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=_FakeTranscriptions(response)),
    )
    adapter = GiteeASRAdapter(client=client)

    result = await adapter.transcribe(audio)

    assert result.duration == 2500
    assert result.has_precise_timestamps is True
    assert [(item.start, item.end, item.text) for item in result.segments] == [
        (250, 1500, "你好"),
        (1500, 2500, "世界"),
    ]
    first = result.segments[0]
    assert first.id == 3
    assert first.seek == 8
    assert first.tokens == (50364, 24184)
    assert first.temperature == 0
    assert first.compression_ratio == pytest.approx(1.2)
    assert first.no_speech_probability == pytest.approx(0.01)
    assert first.confidence == pytest.approx(0.97)
    assert first.words == (
        TranscriptWord(word="你", start=250, end=800, probability=0.98),
        TranscriptWord(word="好", start=800, end=1500, probability=0.96),
    )


@pytest.mark.asyncio
async def test_gitee_asr_prefers_segments_when_top_level_text_is_unrelated(tmp_path) -> None:
    audio = tmp_path / "answer.wav"
    audio.write_bytes(b"fake audio")
    response = {
        "text": "Hello",
        "language": "zh",
        "segments": [
            {
                "start": 0,
                "end": 4.48,
                "text": "燃气泄漏的时间越长,设备内的基存物就受热挥发",
            }
        ],
    }
    client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=_FakeTranscriptions(response)),
    )
    adapter = GiteeASRAdapter(client=client)

    result = await adapter.transcribe(audio)

    assert result.full_text == "燃气泄漏的时间越长,设备内的基存物就受热挥发"
    assert result.duration == 4480


def test_speaker_detector_keeps_single_segment_unknown() -> None:
    detector = SpeakerDetector()
    segments = detector.detect(
        [TranscriptSegment(start=0, end=1000, text="请介绍一下你的项目经验")]
    )

    assert segments[0].speaker == "unknown"
    assert detector.labeled_transcript(segments) == "请介绍一下你的项目经验"


def test_speaker_detector_labels_question_and_following_answer() -> None:
    detector = SpeakerDetector()
    segments = detector.detect(
        [
            TranscriptSegment(start=0, end=1000, text="你为什么选择 Python？"),
            TranscriptSegment(start=1200, end=3000, text="因为生态完整。"),
        ]
    )

    assert [item.speaker for item in segments] == ["interviewer", "candidate"]
    assert detector.labeled_transcript(segments) == (
        "面试官：你为什么选择 Python？\n候选人：因为生态完整。"
    )


def test_speaker_detector_honors_trusted_role_on_single_segment() -> None:
    detector = SpeakerDetector()

    explicit = detector.detect(
        [TranscriptSegment(start=0, end=1000, text="候选人：我负责后端开发")]
    )
    provider_labeled = detector.detect(
        [
            TranscriptSegment(
                start=0,
                end=1000,
                text="请继续",
                speaker="interviewer",
            )
        ]
    )

    assert explicit[0].speaker == "candidate"
    assert provider_labeled[0].speaker == "interviewer"


def test_speaker_detector_keeps_ambiguous_continuation_unknown() -> None:
    detector = SpeakerDetector()
    segments = detector.detect(
        [
            TranscriptSegment(start=0, end=1000, text="请介绍一下你的项目经验。"),
            TranscriptSegment(start=1100, end=2500, text="我负责后端开发。"),
            TranscriptSegment(start=2600, end=3600, text="系统后来顺利上线。"),
        ]
    )

    assert [item.speaker for item in segments] == [
        "interviewer",
        "candidate",
        "unknown",
    ]


@pytest.mark.asyncio
async def test_speaker_detector_resolves_only_unknown_segments_with_llm() -> None:
    class _FakeSpeakerQueryEngine:
        def __init__(self) -> None:
            self.calls: list[object] = []

        async def query(self, params: object) -> object:
            self.calls.append(params)
            return SimpleNamespace(
                content='```json\n[{"index": 2, "speaker": "candidate"}]\n```'
            )

    detector = SpeakerDetector()
    heuristic = detector.detect(
        [
            TranscriptSegment(start=0, end=1000, text="请介绍一下你的项目经验。"),
            TranscriptSegment(start=1100, end=2500, text="我负责后端开发。"),
            TranscriptSegment(start=2600, end=3600, text="系统后来顺利上线。"),
        ]
    )
    engine = _FakeSpeakerQueryEngine()

    resolved = await detector.resolve_unknown_with_llm(heuristic, engine)

    assert [item.speaker for item in resolved] == [
        "interviewer",
        "candidate",
        "candidate",
    ]
    assert len(engine.calls) == 1


@pytest.mark.asyncio
async def test_transcribe_tool_returns_existing_contract(tmp_path) -> None:
    audio = tmp_path / "answer.wav"
    audio.write_bytes(b"fake audio")

    class _Adapter:
        preprocessor = _UnavailablePreprocessor()

        async def transcribe(self, path: Path, *, language: str, model: str | None) -> TranscriptResult:
            return TranscriptResult(
                full_text="回答",
                segments=[TranscriptSegment(start=0, end=800, text="回答")],
                language=language,
                duration=800,
                has_precise_timestamps=True,
            )

    result = await TranscribeAudioTool(_Adapter()).execute(  # type: ignore[arg-type]
        {"audioFilePath": str(audio), "language": "zh"},
        ToolContext(),
    )

    assert result.success is True
    assert result.data == transcript_result_to_dict(
        TranscriptResult(
            full_text="回答",
            segments=[TranscriptSegment(start=0, end=800, text="回答")],
            language="zh",
            duration=800,
            has_precise_timestamps=True,
        )
    )


def test_default_registry_contains_audio_tools() -> None:
    registry = create_tool_registry()

    assert registry.has("transcribe_audio")
    assert registry.has("detect_speakers")


@pytest.mark.asyncio
async def test_transcribe_tool_splits_audio_above_model_limit(tmp_path) -> None:
    audio = tmp_path / "long.m4a"
    audio.write_bytes(b"fake audio")

    class _Preprocessor:
        available = True

        def __init__(self) -> None:
            self.split_calls: list[tuple[Path, int]] = []

        def probe(self, path: Path) -> AudioMetadata:
            return AudioMetadata(
                path=str(path),
                format="m4a",
                sample_rate=44_100,
                channels=2,
                duration=700,
                file_size=10,
            )

        def split(
            self,
            path: Path,
            output_dir: str,
            *,
            segment_seconds: int,
        ) -> list[Path]:
            self.split_calls.append((path, segment_seconds))
            return [Path(output_dir) / "segment_000000.wav"]

    class _Adapter:
        def __init__(self) -> None:
            self.preprocessor = _Preprocessor()
            self.long_calls: list[list[Path]] = []

        async def transcribe_long(self, paths: list[Path], **kwargs: object) -> TranscriptResult:
            self.long_calls.append(paths)
            return TranscriptResult(full_text="长音频", duration=700_000)

        async def transcribe(self, *args: object, **kwargs: object) -> TranscriptResult:
            raise AssertionError("long audio should be split before upload")

    adapter = _Adapter()
    result = await TranscribeAudioTool(adapter).execute(  # type: ignore[arg-type]
        {"audioFilePath": str(audio)},
        ToolContext(),
    )

    assert result.success is True
    assert adapter.preprocessor.split_calls == [(audio, 600)]
    assert len(adapter.long_calls) == 1
