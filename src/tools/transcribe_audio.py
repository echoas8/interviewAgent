from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from openai import APIStatusError
from pydantic import BaseModel, ConfigDict, Field

from audio.gitee_asr import GiteeASRAdapter
from audio.utils import transcript_result_to_dict
from tools.base import BaseTool
from tools.types import ToolContext, ToolResult


class TranscribeAudioInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    audio_file_path: str = Field(alias="audioFilePath", min_length=1)
    language: str = "zh"
    model: str | None = None
    denoise: bool = False


class TranscribeAudioTool(BaseTool[TranscribeAudioInput, dict[str, Any]]):
    name = "transcribe_audio"
    description = "使用 Gitee AI GLM-ASR 将本地音频转写为文本"
    input_model = TranscribeAudioInput

    def __init__(self, adapter: GiteeASRAdapter | None = None) -> None:
        self._adapter = adapter

    async def _execute(
        self,
        input: TranscribeAudioInput,
        ctx: ToolContext,
    ) -> ToolResult[dict[str, Any]]:
        path = Path(input.audio_file_path).expanduser()
        if not path.is_file():
            return ToolResult.input_error(f"音频文件不存在: {path}")

        adapter = self._adapter or GiteeASRAdapter()
        owns_adapter = self._adapter is None
        try:
            if input.denoise:
                if not adapter.preprocessor.available:
                    return ToolResult.service_error(
                        "已启用降噪，但当前环境缺少 ffmpeg/ffprobe"
                    )
                with tempfile.TemporaryDirectory(prefix="interview-denoise-") as temp_dir:
                    denoised = Path(temp_dir) / "denoised.wav"
                    await asyncio.to_thread(
                        adapter.preprocessor.denoise,
                        path,
                        denoised,
                    )
                    result = await self._transcribe_path(adapter, denoised, input)
            else:
                result = await self._transcribe_path(adapter, path, input)
            return ToolResult.ok_result(transcript_result_to_dict(result))
        finally:
            if owns_adapter:
                await adapter.aclose()

    async def _transcribe_path(
        self,
        adapter: GiteeASRAdapter,
        path: Path,
        input: TranscribeAudioInput,
    ) -> Any:
        preprocessor = adapter.preprocessor

        # The model processor is 16 kHz and declares max_audio_len=655. Use a
        # 600-second margin for long recordings, but leave normal files untouched.
        if preprocessor.available:
            try:
                metadata = await asyncio.to_thread(preprocessor.probe, path)
            except Exception:
                metadata = None
            if metadata is not None and metadata.duration > 600:
                with tempfile.TemporaryDirectory(prefix="interview-audio-") as temp_dir:
                    segments = await asyncio.to_thread(
                        preprocessor.split,
                        path,
                        temp_dir,
                        segment_seconds=600,
                    )
                    return await adapter.transcribe_long(
                        segments,
                        language=input.language,
                        model=input.model,
                    )

        try:
            return await adapter.transcribe(
                path,
                language=input.language,
                model=input.model,
            )
        except APIStatusError as exc:
            if not preprocessor.available or exc.status_code not in {400, 413, 415}:
                raise

            with tempfile.TemporaryDirectory(prefix="interview-audio-") as temp_dir:
                normalized = Path(temp_dir) / "normalized.wav"
                await asyncio.to_thread(preprocessor.normalize, path, normalized)
                return await adapter.transcribe(
                    normalized,
                    language=input.language,
                    model=input.model,
                )
