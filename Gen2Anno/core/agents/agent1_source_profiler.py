"""Agent 1: Source Profiler."""

from __future__ import annotations

import json

from Gen2Anno.core.agents.base import BaseAgent
from Gen2Anno.core.state import Gen2AnnoState
from Gen2Anno.prompts.generation_prompts import SOURCE_PROFILER_SYSTEM


class SourceProfilerAgent(BaseAgent):
    """Extract a semantic and physical baseline from the real video."""

    node_name = "agent1_source_profiler"

    def run(self, state: Gen2AnnoState) -> Gen2AnnoState:
        real_video = state["real_video_path"]
        user_prompt = json.dumps(
            {
                "real_video_path": real_video,
                "source_video_metadata": state.get("source_video_metadata", {}),
                "task": "Produce source_description.json for contrastive annotation.",
            },
            ensure_ascii=False,
            indent=2,
        )
        source_description = self.context.mllm.invoke_multimodal_json(
            SOURCE_PROFILER_SYSTEM,
            user_prompt,
            media_paths=[real_video],
        )
        state["source_description"] = source_description
        path = self.checkpoint("source_description.json", source_description)
        state["source_description_path"] = str(path)
        return state

