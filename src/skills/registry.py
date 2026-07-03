# src/interview_diagnosis_agent/skills/registry.py

from __future__ import annotations

from dataclasses import dataclass

from skills.types import Skill


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str
    triggers: list[str]


class SkillRegistry:
    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill) -> None:
        if skill.name in self._skills:
            raise ValueError(f'Skill "{skill.name}" already registered')

        self._skills[skill.name] = skill

    def register_many(self, skills: list[Skill]) -> None:
        for skill in skills:
            self.register(skill)

    def find(self, query: str) -> Skill | None:
        normalized_query = query.lower()

        for skill in self._skills.values():
            for trigger in skill.triggers:
                if trigger.lower() in normalized_query:
                    return skill

        return None

    def resolve(self, name: str) -> Skill:
        skill = self._skills.get(name)

        if skill is None:
            raise KeyError(f'Skill "{name}" not found')

        return skill

    def list(self) -> list[SkillInfo]:
        return [
            SkillInfo(
                name=skill.name,
                description=skill.description,
                triggers=skill.triggers,
            )
            for skill in self._skills.values()
        ]

    def has(self, name: str) -> bool:
        return name in self._skills

    def validate_required_tools(self, skill: Skill, tool_names: set[str]) -> list[str]:
        return [
            tool_name
            for tool_name in skill.required_tools
            if tool_name not in tool_names
        ]