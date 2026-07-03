from __future__ import annotations

from audio.types import TranscriptResult


def transcript_result_to_dict(result: TranscriptResult) -> dict[str, object]:
    return {
        "transcript": result.full_text,
        "timestamps": [
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
                **(
                    {"confidence": segment.confidence}
                    if segment.confidence is not None
                    else {}
                ),
                **({"speaker": segment.speaker} if segment.speaker else {}),
                **({"id": segment.id} if segment.id is not None else {}),
                **({"seek": segment.seek} if segment.seek is not None else {}),
                **({"tokens": list(segment.tokens)} if segment.tokens else {}),
                **(
                    {"temperature": segment.temperature}
                    if segment.temperature is not None
                    else {}
                ),
                **(
                    {"compressionRatio": segment.compression_ratio}
                    if segment.compression_ratio is not None
                    else {}
                ),
                **(
                    {"noSpeechProbability": segment.no_speech_probability}
                    if segment.no_speech_probability is not None
                    else {}
                ),
                **(
                    {
                        "words": [
                            {
                                "word": word.word,
                                "start": word.start,
                                "end": word.end,
                                **(
                                    {"probability": word.probability}
                                    if word.probability is not None
                                    else {}
                                ),
                            }
                            for word in segment.words
                        ]
                    }
                    if segment.words
                    else {}
                ),
            }
            for segment in result.segments
        ],
        "language": result.language,
        "duration": result.duration,
        "hasPreciseTimestamps": result.has_precise_timestamps,
    }
