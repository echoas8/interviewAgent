from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

from memory.types import UserProfile

if TYPE_CHECKING:
    from memory.store import MemoryStore


PROFILE_KEY = "main"


class ProfileManager:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def get(self, *, increment_access: bool = False) -> UserProfile:
        entries = self.store.retrieve(
            memory_type="user_profile",
            key=PROFILE_KEY,
            exact_key=True,
            limit=1,
            increment_access=increment_access,
        )
        if not entries:
            return UserProfile()
        if not isinstance(entries[0].value, Mapping):
            raise ValueError("user_profile memory value must be a JSON object")
        return UserProfile.model_validate(entries[0].value)

    def update(
        self,
        patch: UserProfile | Mapping[str, Any],
    ) -> UserProfile:
        existing_entries = self.store.retrieve(
            memory_type="user_profile",
            key=PROFILE_KEY,
            exact_key=True,
            limit=1,
            increment_access=False,
        )
        current = self.get().model_dump(
            by_alias=True,
            exclude_none=True,
            mode="json",
        )
        patch_data = _profile_patch_data(patch)
        merged = {**current, **patch_data}
        profile = UserProfile.model_validate(merged)
        serialized = profile.model_dump(
            by_alias=True,
            exclude_none=True,
            mode="json",
        )

        if existing_entries:
            self.store.update(
                existing_entries[0].id,
                serialized,
                boost_confidence=True,
            )
        else:
            self.store.create("user_profile", PROFILE_KEY, serialized)

        return profile

    def format_for_context(self, profile: UserProfile | None = None) -> str:
        resolved = profile or self.get()
        parts: list[str] = []

        if resolved.target_role:
            parts.append(f"目标岗位: {resolved.target_role}")
        if resolved.tech_stack:
            parts.append(f"技术栈: {', '.join(resolved.tech_stack)}")
        if resolved.experience:
            parts.append(f"工作经验: {resolved.experience}")
        if resolved.weak_dimensions:
            parts.append(f"历史弱项: {', '.join(resolved.weak_dimensions)}")
        if resolved.strong_dimensions:
            parts.append(f"历史强项: {', '.join(resolved.strong_dimensions)}")
        if resolved.last_diagnosis_score is not None:
            parts.append(f"上次诊断总分: {resolved.last_diagnosis_score}")
        if resolved.total_diagnoses is not None:
            parts.append(f"累计诊断次数: {resolved.total_diagnoses}")

        return "\n".join(parts)


def _profile_patch_data(
    patch: UserProfile | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(patch, UserProfile):
        return patch.model_dump(
            by_alias=True,
            exclude_unset=True,
            mode="json",
        )
    validated = UserProfile.model_validate(patch)
    return validated.model_dump(
        by_alias=True,
        exclude_unset=True,
        mode="json",
    )
