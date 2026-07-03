from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from audio.speaker_detect import SpeakerDetector
from audio.types import SpeakerRole, TranscriptSegment
from tools.base import BaseTool
from tools.types import ToolContext, ToolResult


class SpeakerTimestamp(BaseModel):
    start: int
    end: int
    text: str
    speaker: SpeakerRole | None = None


class DetectSpeakersInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    transcript: str = Field(min_length=1)
    audio_file_path: str | None = Field(default=None, alias="audioFilePath")
    timestamps: list[SpeakerTimestamp] = Field(default_factory=list)
    speaker_detection: Literal["heuristic", "llm_assisted"] = Field(
        default="llm_assisted",
        alias="speakerDetection",
    )


class DetectSpeakersTool(BaseTool[DetectSpeakersInput, dict[str, Any]]):
    name = "detect_speakers"
    description = "根据转写分段和问答线索标注面试官、候选人；不执行声纹级分离"
    input_model = DetectSpeakersInput

    def __init__(self, detector: SpeakerDetector | None = None) -> None:
        self.detector = detector or SpeakerDetector()

    async def _execute(
        self,
        input: DetectSpeakersInput,
        ctx: ToolContext,
    ) -> ToolResult[dict[str, Any]]:
        source_segments = [
            TranscriptSegment(
                start=item.start,
                end=item.end,
                text=item.text,
                speaker=item.speaker,
            )
            for item in input.timestamps
        ]
        if not source_segments:
            source_segments = [TranscriptSegment(start=0, end=0, text=input.transcript)]

        segments = self.detector.detect(source_segments)
        uncertain_count = sum(
            segment.speaker == "unknown" for segment in segments
        )
        used_llm_fallback = bool(
            input.speaker_detection == "llm_assisted"
            and uncertain_count
            and ctx.query_engine is not None
        )
        if used_llm_fallback:
            segments = await self.detector.resolve_unknown_with_llm(
                segments,
                ctx.query_engine,
            )
        return ToolResult.ok_result(
            {
                "labeledTranscript": self.detector.labeled_transcript(segments),
                "segments": [
                    {
                        "speaker": segment.speaker,
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text,
                    }
                    for segment in segments
                ],
                "method": (
                    "text_heuristic_with_llm_fallback"
                    if used_llm_fallback
                    else "text_heuristic"
                ),
                "unresolvedCount": sum(
                    segment.speaker == "unknown" for segment in segments
                ),
            }
        )
