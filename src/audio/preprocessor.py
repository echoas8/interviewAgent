from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from audio.types import AudioMetadata


class AudioPreprocessor:
    """Optional ffmpeg compatibility layer.

    Gitee does not publicly document a complete upload compatibility matrix, so
    callers should try the original file first and use this class as fallback.
    """

    def __init__(
        self,
        *,
        ffmpeg: str = "ffmpeg",
        ffprobe: str = "ffprobe",
    ) -> None:
        self.ffmpeg = ffmpeg
        self.ffprobe = ffprobe

    @property
    def available(self) -> bool:
        return shutil.which(self.ffmpeg) is not None and shutil.which(self.ffprobe) is not None

    def probe(self, file_path: str | Path) -> AudioMetadata:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(path)

        completed = subprocess.run(
            [
                self.ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        info = json.loads(completed.stdout)
        audio_stream = next(
            (
                stream
                for stream in info.get("streams", [])
                if stream.get("codec_type") == "audio"
            ),
            {},
        )
        format_info = info.get("format", {})

        return AudioMetadata(
            path=str(path),
            format=str(format_info.get("format_name", path.suffix.lstrip("."))),
            sample_rate=int(audio_stream.get("sample_rate") or 16_000),
            channels=int(audio_stream.get("channels") or 1),
            duration=float(format_info.get("duration") or 0),
            file_size=path.stat().st_size,
        )

    def normalize(self, input_path: str | Path, output_path: str | Path) -> Path:
        source = Path(input_path)
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._run_ffmpeg(
            ["-y", "-i", str(source), "-ar", "16000", "-ac", "1", "-f", "wav", str(destination)]
        )
        return destination

    def split(
        self,
        input_path: str | Path,
        output_dir: str | Path,
        *,
        segment_seconds: int = 600,
    ) -> list[Path]:
        if segment_seconds <= 0:
            raise ValueError("segment_seconds must be greater than zero")

        source = Path(input_path)
        metadata = self.probe(source)
        if metadata.duration <= segment_seconds:
            return [source]

        destination_dir = Path(output_dir)
        destination_dir.mkdir(parents=True, exist_ok=True)
        segments: list[Path] = []
        start = 0
        while start < metadata.duration:
            output = destination_dir / f"segment_{start:06d}.wav"
            self._run_ffmpeg(
                [
                    "-y",
                    "-ss",
                    str(start),
                    "-i",
                    str(source),
                    "-t",
                    str(segment_seconds),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(output),
                ]
            )
            segments.append(output)
            start += segment_seconds
        return segments

    def denoise(self, input_path: str | Path, output_path: str | Path) -> Path:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._run_ffmpeg(
            [
                "-y",
                "-i",
                str(input_path),
                "-af",
                "anlmdn=s=7:p=0.002:r=0.002",
                str(destination),
            ]
        )
        return destination

    def _run_ffmpeg(self, arguments: list[str]) -> None:
        subprocess.run(
            [self.ffmpeg, *arguments],
            check=True,
            capture_output=True,
        )
