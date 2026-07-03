from __future__ import annotations


PROFILE_HEADING = "## 用户背景"
HISTORY_HEADING = "## 已完成诊断摘要"


def build_system_prompt(
    base_prompt: str,
    *,
    profile: str = "",
    history_summary: str = "",
) -> str:
    """Render stable global prompt sections without task-specific prompting."""
    parts: list[str] = []

    if base_prompt.strip():
        parts.append(base_prompt.strip())
    if profile.strip():
        parts.append(f"{PROFILE_HEADING}\n{profile.strip()}")
    if history_summary.strip():
        parts.append(f"{HISTORY_HEADING}\n{history_summary.strip()}")

    return "\n\n".join(parts)
