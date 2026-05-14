"""Agent implementations for the 6-agent Gen2Anno pipeline."""

from Gen2Anno.core.agents.agent1_source_profiler import SourceProfilerAgent
from Gen2Anno.core.agents.agent2_forgery_executor import ForgeryExecutorAgent
from Gen2Anno.core.agents.agent3_director import DirectorAgent
from Gen2Anno.core.agents.agent4_reference import ReferenceAnalystAgent
from Gen2Anno.core.agents.agent5_inspector import ForgeryInspectorAgent
from Gen2Anno.core.agents.agent6_judge import ChiefJudgeAgent

__all__ = [
    "SourceProfilerAgent",
    "ForgeryExecutorAgent",
    "DirectorAgent",
    "ReferenceAnalystAgent",
    "ForgeryInspectorAgent",
    "ChiefJudgeAgent",
]

