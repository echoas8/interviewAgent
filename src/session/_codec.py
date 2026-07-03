from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from core.messages import Message
from session.types import SessionState


def dumps(value: Any) -> str:
    return json.dumps(
        value,
        default=_json_default,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def loads_object(value: str, *, field: str) -> dict[str, Any]:
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError(f"{field} must contain a JSON object")
    return parsed


def load_state(value: str) -> SessionState:
    # Skill state is intentionally open-ended. Keep its JSON representation
    # instead of coupling persistence to every skill-specific model.
    return loads_object(value, field="state")  # type: ignore[return-value]


def load_messages(value: str) -> list[Message]:
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("messages must contain a JSON array")
    return [Message.model_validate(item) for item in parsed]


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
