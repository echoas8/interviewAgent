# src/interview_diagnosis_agent/skills/diagnose_audio.py

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from audio.config import AudioConfig, resolve_audio_config
from skills.base import BaseSkill
from skills.diagnose_transcript import format_report_for_user
from skills.types import SkillContext, SkillInput, SkillOutput
from tools.types import ToolResult


class DiagnoseAudioSkill(BaseSkill):
    name = "diagnose-audio"
    description = "从录音完成全流程诊断：STT转写 → 说话人分离 → 拆题 → 内容诊断 + 语音分析 → 报告"
    triggers = ["录音", "音频", "audio", "语音诊断"]

    required_tools = [
        "transcribe_audio",
        "detect_speakers",
        "split_qa_pairs",
        "query_knowledge_base",
        "analyze_content",
        "analyze_speech",
        "generate_report",
    ]

    async def _execute(
        self,
        input: SkillInput,
        ctx: SkillContext,
    ) -> SkillOutput:
        audio_path = _resolve_audio_path(input)
        audio_config = _session_audio_config(ctx.session)

        if not audio_path:
            return SkillOutput(
                success=False,
                error="缺少音频文件路径。请通过 parsedArgs.path 或 rawInput 提供音频路径。",
            )

        # Step 1: STT 转写
        transcribe_result = await ctx.execute_tool(
            "transcribe_audio",
            {
                "audioFilePath": audio_path,
                "language": audio_config["language"],
                "denoise": audio_config["denoise"],
            },
        )

        if not transcribe_result.success or not transcribe_result.data:
            return SkillOutput(
                success=False,
                error=f"转写失败: {_tool_error_message(transcribe_result)}",
            )

        transcript = str(transcribe_result.data.get("transcript", "")).strip()
        timestamps = _get_list(transcribe_result.data, "timestamps")
        has_precise_timestamps = bool(
            transcribe_result.data.get("hasPreciseTimestamps", False)
        )

        if not transcript:
            return SkillOutput(
                success=False,
                error="转写失败: transcript 为空",
            )

        # Step 2: 说话人分离
        speaker_result = await ctx.execute_tool(
            "detect_speakers",
            {
                "transcript": transcript,
                "audioFilePath": audio_path,
                "timestamps": timestamps,
                "speakerDetection": audio_config["speaker_detection"],
            },
        )

        labeled_transcript = transcript

        if speaker_result.success and speaker_result.data:
            labeled_transcript = (
                speaker_result.data.get("labeledTranscript")
                or speaker_result.data.get("labeled_transcript")
                or transcript
            )

        # Step 3: 拆题
        split_result = await ctx.execute_tool(
            "split_qa_pairs",
            {
                "transcript": labeled_transcript,
                "format": "auto",
            },
        )

        if not split_result.success or not split_result.data:
            return SkillOutput(
                success=False,
                error=f"拆题失败: {_tool_error_message(split_result)}",
            )

        pairs = _get_list(split_result.data, "pairs")

        if not pairs:
            return SkillOutput(
                success=False,
                error="拆题失败: 未识别到有效 Q&A 对",
            )

        _update_progress(ctx.session, 0, len(pairs))

        content_diagnoses: list[dict[str, Any]] = []
        speech_diagnoses: list[dict[str, Any]] = []
        per_question_errors: list[dict[str, Any]] = []

        # Step 4: 逐题内容诊断 + 语音诊断
        for position, pair in enumerate(pairs, start=1):
            pair_index = int(pair.get("index", position))
            question = str(pair.get("question", "")).strip()
            answer = str(pair.get("answer", "")).strip()

            if not question or not answer:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": "问题或回答为空，跳过该题",
                    }
                )
                _update_progress(ctx.session, pair_index, len(pairs))
                continue

            # 4.1 知识库检索
            kb_result = await ctx.execute_tool(
                "query_knowledge_base",
                {
                    "question": question,
                    "limit": 3,
                },
            )

            references = []
            if kb_result.success and kb_result.data:
                references = _get_list(kb_result.data, "results")
            else:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": f"知识库检索失败: {_tool_error_message(kb_result)}",
                    }
                )

            # 4.2 内容诊断
            if references:
                content_result = await ctx.execute_tool(
                    "analyze_content",
                    {
                        "question": question,
                        "userAnswer": answer,
                        "referenceAnswers": references,
                    },
                )

                if content_result.success and content_result.data:
                    content_diagnoses.append(
                        {**content_result.data, "questionIndex": pair_index}
                    )
                else:
                    per_question_errors.append(
                        {
                            "index": pair_index,
                            "error": f"内容诊断失败: {_tool_error_message(content_result)}",
                        }
                    )
            else:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": "未检索到参考答案，跳过内容诊断",
                    }
                )

            # 4.3 语音诊断
            seg_timestamps = select_timestamps_for_answer(
                answer=answer,
                timestamps=timestamps,
            )

            if not has_precise_timestamps:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": (
                            "GLM-ASR 未返回真实句级时间戳，"
                            "跳过依赖停顿和节奏的语音诊断"
                        ),
                    }
                )
            elif seg_timestamps:
                speech_result = await ctx.execute_tool(
                    "analyze_speech",
                    {
                        "audioSegmentPath": audio_path,
                        "transcript": answer,
                        "timestamps": seg_timestamps,
                        "timeUnit": "auto",
                        "fillerWords": audio_config["filler_words"],
                        "longPauseThresholdMs": audio_config[
                            "long_pause_threshold_ms"
                        ],
                        "idealWpm": audio_config["ideal_wpm"],
                    },
                )

                if speech_result.success and speech_result.data:
                    speech_diagnoses.append(
                        {**speech_result.data, "questionIndex": pair_index}
                    )
                else:
                    per_question_errors.append(
                        {
                            "index": pair_index,
                            "error": f"语音诊断失败: {_tool_error_message(speech_result)}",
                        }
                    )
            else:
                per_question_errors.append(
                    {
                        "index": pair_index,
                        "error": "未匹配到该回答对应的时间戳，跳过语音诊断",
                    }
                )

            _update_progress(ctx.session, pair_index, len(pairs))

        if not content_diagnoses:
            return SkillOutput(
                success=False,
                error="诊断失败: 所有题目的内容诊断均失败",
                result={
                    "transcript": transcript,
                    "pairs": pairs,
                    "errors": per_question_errors,
                },
            )

        # Step 5: 生成报告
        report_result = await ctx.execute_tool(
            "generate_report",
            {
                "qaPairs": pairs,
                "contentDiagnoses": content_diagnoses,
                "speechDiagnoses": speech_diagnoses,
            },
        )

        if not report_result.success or not report_result.data:
            return SkillOutput(
                success=False,
                error=f"报告生成失败: {_tool_error_message(report_result)}",
                result={
                    "transcript": transcript,
                    "pairs": pairs,
                    "contentDiagnoses": content_diagnoses,
                    "speechDiagnoses": speech_diagnoses,
                    "errors": per_question_errors,
                },
            )

        return SkillOutput(
            success=True,
            result={
                "transcript": transcript,
                "pairs": pairs,
                "contentDiagnoses": content_diagnoses,
                "speechDiagnoses": speech_diagnoses,
                "report": report_result.data,
                "errors": per_question_errors,
            },
            report=format_report_for_user(report_result.data),
        )


def _resolve_audio_path(input: SkillInput) -> str:
    parsed_args = input.parsed_args or {}

    path = parsed_args.get("path") or parsed_args.get("audioPath") or parsed_args.get("audio_path")
    if isinstance(path, str) and path.strip():
        return path.strip()

    return input.raw_input.strip()


def _session_audio_config(session: Any) -> AudioConfig:
    if not isinstance(session, Mapping):
        return resolve_audio_config(None)

    session_config = session.get("config")
    if not isinstance(session_config, Mapping):
        return resolve_audio_config(None)

    audio_config = session_config.get("audio")
    if not isinstance(audio_config, Mapping):
        return resolve_audio_config(None)

    return resolve_audio_config(audio_config)


def select_timestamps_for_answer(
    *,
    answer: str,
    timestamps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    QaPair.startOffset/endOffset 是文本 offset，不是音频时间。
    因此这里不能用 start/end 直接比较，而是用回答文本与 timestamp segment.text 做近似匹配。

    简单策略：
    1. segment.text 出现在 answer 中，则选中；
    2. answer 中的片段出现在 segment.text 中，也选中；
    3. 如果完全匹配不到，返回空列表，让上层跳过该题语音诊断。
    """
    answer_norm = _normalize_text(answer)
    selected: list[dict[str, Any]] = []

    if not answer_norm:
        return selected

    for segment in timestamps:
        text = str(segment.get("text", "")).strip()
        text_norm = _normalize_text(text)

        if not text_norm:
            continue

        if text_norm in answer_norm or answer_norm in text_norm:
            selected.append(segment)
            continue

        overlap = _char_overlap_ratio(answer_norm, text_norm)
        if overlap >= 0.45:
            selected.append(segment)

    return selected


def _normalize_text(text: str) -> str:
    return "".join(text.split())


def _char_overlap_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0

    a_chars = set(a)
    b_chars = set(b)

    if not a_chars or not b_chars:
        return 0.0

    return len(a_chars & b_chars) / max(1, len(b_chars))


def _get_list(data: Any, key: str) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []

    value = data.get(key)
    if not isinstance(value, list):
        return []

    return [item for item in value if isinstance(item, dict)]


def _tool_error_message(result: ToolResult[Any]) -> str:
    if result.error is None:
        return "unknown error"

    return result.error.message


def _update_progress(session: Any, current: int, total: int) -> None:
    if session is None:
        return

    if isinstance(session, dict):
        progress = session.get("progress")
        if isinstance(progress, dict):
            done = max(0, min(current, total))
            session["progress"] = {
                **progress,
                "done": done,
                "total": total,
                "current": min(done + 1, total) if total else 0,
                "phase": f"诊断中 ({done}/{total})",
            }
        return

    update_progress = getattr(session, "update_progress", None)
    if callable(update_progress):
        update_progress(current, total)
        return

    update_progress = getattr(session, "updateProgress", None)
    if callable(update_progress):
        update_progress(current, total)
