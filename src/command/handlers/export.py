from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from command.types import CommandArg, CommandResult, CommandSession, ParsedArgs
from skills.diagnose_transcript import format_report_for_user


class ExportCommand:
    name = "export"
    aliases = ["save", "download"]
    description = "导出诊断报告"
    args = [
        CommandArg(
            name="format",
            description="格式",
            required=False,
            type="string",
            choices=["md", "json", "pdf"],
        ),
        CommandArg(
            name="path",
            description="输出路径",
            required=False,
            type="string",
        ),
    ]
    examples = ["/export", "/export md ./report.md", "/export json"]

    async def execute(
        self,
        args: ParsedArgs,
        session: CommandSession,
    ) -> CommandResult:
        export_format = args.positional[0].lower() if args.positional else "md"
        output_path = Path(
            args.positional[1]
            if len(args.positional) > 1
            else f"./diagnosis-report-{int(time.time() * 1000)}.{export_format}"
        )

        state = session["state"]
        report = (
            state.get("latest_report")
            or state.get("latestReport")
            or state.get("report")
        )
        if report is None:
            return CommandResult(
                output="当前会话没有可导出的报告。请先完成诊断。"
            )

        report_data = _report_to_dict(report)
        if export_format == "json":
            content = json.dumps(report_data, ensure_ascii=False, indent=2)
        elif export_format == "md":
            content = format_report_for_user(report_data)
        else:
            return CommandResult(
                output="PDF 导出暂未实现，请使用 md 或 json 格式。"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        return CommandResult(
            output=f"报告已导出: {output_path} ({export_format})",
            data={"path": str(output_path), "format": export_format},
        )


def _report_to_dict(report: Any) -> dict[str, Any]:
    if isinstance(report, dict):
        return report
    model_dump = getattr(report, "model_dump", None)
    if callable(model_dump):
        data = model_dump(mode="json", by_alias=True, exclude_none=True)
        if isinstance(data, dict):
            return data
    raise TypeError("报告必须是字典或 Pydantic model")


export_command = ExportCommand()
