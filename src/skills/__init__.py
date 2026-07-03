# src/interview_diagnosis_agent/skills/__init__.py

from skills.diagnose_transcript import DiagnoseTranscriptSkill
from skills.diagnose_audio import DiagnoseAudioSkill
from skills.mock_interview import MockInterviewSkill
from skills.registry import SkillRegistry




def create_skill_registry() -> SkillRegistry:
    registry = SkillRegistry()

    registry.register(DiagnoseTranscriptSkill())
    registry.register(DiagnoseAudioSkill())
    registry.register(MockInterviewSkill())

    return registry