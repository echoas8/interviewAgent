# src/interview_diagnosis_agent/core/tools.py

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

class ToolCall(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict, alias="input")
