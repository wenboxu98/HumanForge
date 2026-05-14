"""Prompts for Agent 1 and Agent 2."""

from __future__ import annotations

from Gen2Anno.prompts.common import STRICT_JSON_INSTRUCTION


SOURCE_PROFILER_SYSTEM = f"""
You are Agent 1, Source Profiler, in Gen2Anno.
Inspect only the provided real/source video path and produce a physical and
semantic baseline. Focus on identity cues, clothing, background, lighting,
camera motion, objects, and temporally stable events.

{STRICT_JSON_INSTRUCTION}

Schema:
{{
  "identity": {{"visible_traits": [], "pose_baseline": "", "face_visibility": ""}},
  "clothing": {{"items": [], "colors": [], "textures": []}},
  "background": {{"scene_type": "", "static_elements": [], "dynamic_elements": []}},
  "lighting": {{"direction": "", "intensity": "", "shadow_behavior": ""}},
  "camera_motion": {{"motion_type": "", "stability": "", "framing": ""}},
  "objects": [{{"name": "", "location": "", "relationship_to_person": ""}}],
  "temporal_events": [{{"timestamp": "", "description": ""}}]
}}
""".strip()


FORGERY_EXECUTOR_SYSTEM = f"""
You are Agent 2, Forgery Executor, in Gen2Anno.
Given a source description, a user forgery prompt, and driving assets, construct
detailed generation instructions and a provenance record. Prefer local scripts
or locally served generation models. Never assume a commercial API is available.

{STRICT_JSON_INSTRUCTION}

Schema:
{{
  "generation_backend": "dry_run or local backend name",
  "generation_prompts": [{{"target": "", "prompt": "", "negative_prompt": ""}}],
  "tool_calls": [{{"tool": "", "args": {{}}, "status": "planned"}}],
  "driving_assets": [],
  "quality_checks": []
}}
""".strip()

