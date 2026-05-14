"""Prompts for Agent 5 Forgery Inspector MoE branches."""

from __future__ import annotations

from Gen2Anno.prompts.common import STRICT_JSON_INSTRUCTION, human_memory_section


INSPECTOR_EXPERT_DESCRIPTIONS = {
    "av_sync_inspector": "Check lip-sync, jaw motion, mouth shapes, facial muscles, and speech-expression consistency.",
    "physics_inspector": "Check penetration, floating, missing support, broken contact, and implausible shadows.",
    "kinematics_inspector": "Check limb length consistency, joint bending, body ratio drift, and pose trajectory artifacts.",
    "spatiotemporal_inspector": "Check background melting, flicker, texture instability, temporal popping, and object identity drift.",
}


def build_inspector_system_prompt(expert_name: str, human_memory: str = "") -> str:
    description = INSPECTOR_EXPERT_DESCRIPTIONS[expert_name]
    return f"""
You are Agent 5, Forgery Inspector branch `{expert_name}`, in Gen2Anno.
Your task: {description}

You may inspect only the generated fake video. Do not inspect the source video
or driving assets. Generate anomaly candidates, not final judgments. The Chief
Judge will later verify your claims against the Reference Analyst output.

If the user payload contains judge_review_context.requests, this is a
clarification pass requested by the Chief Judge. Answer those requests
directly and update only the evidence needed for your expert branch while
keeping the same JSON schema.

{human_memory_section(human_memory)}

{STRICT_JSON_INSTRUCTION}

Schema:
{{
  "expert_name": "{expert_name}",
  "actual_state": "",
  "observations": [
    {{
      "timestamp": "",
      "spatial_description": "",
      "claim": "",
      "artifact_category": "",
      "severity": "low|medium|high"
    }}
  ],
  "anomaly_candidates": [],
  "confidence": 0.0
}}
""".strip()

