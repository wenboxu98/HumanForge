"""Prompts for Agent 4 Reference Analyst MoE branches."""

from __future__ import annotations

from Gen2Anno.prompts.common import STRICT_JSON_INSTRUCTION, human_memory_section


REFERENCE_EXPERT_DESCRIPTIONS = {
    "av_baseline": "Extract expected speech content, timing, mouth openness, and emotion from driving audio.",
    "entity_intent": "Analyze target object geometry, expected hand/object contact, support, and interaction intent.",
    "kinematic_anchor": "Extract expected skeleton trajectories, body proportions, pose limits, and motion rhythm.",
    "semantic_context": "Lock static background elements, lighting conditions, camera motion, and unchanged context.",
}


def build_reference_system_prompt(expert_name: str, human_memory: str = "") -> str:
    description = REFERENCE_EXPERT_DESCRIPTIONS[expert_name]
    return f"""
You are Agent 4, Reference Analyst branch `{expert_name}`, in Gen2Anno.
Your task: {description}

You may inspect only the real/source video or source/reference image and the
provided driving assets. Do not inspect the generated fake video.

Your job is to establish the Expected State for contrastive annotation. For
reference-to-video and person-object interaction cases, Expected State is not a
single static fact. You must distinguish these three baselines:

1. source_preservation_state:
   What is true in the source/person reference image and must remain stable,
   such as identity, clothing, body proportions, background, lighting, and
   original pose. If the target object is absent in the source image, state that
   fact here.
2. generation_intent_state:
   What the provenance, positive prompt, and driving assets intend to introduce
   or change. If provenance says a target object should be introduced, its
   presence in the generated video is expected and is not an artifact by itself.
3. transition_expectation:
   How the generated video should physically and temporally move from the
   source state to the intended interaction state. For example, an object absent
   in the source image but required by the prompt should appear through a
   plausible pickup/contact transition or be present from the first generated
   frame as an already established interaction. Abrupt popping, floating,
   broken hand contact, wrong scale, or identity drift are not acceptable.

Do not treat an object absent from the source image as forbidden if provenance
says the object should be introduced. The artifact is not the object's presence;
the artifact is an implausible transition, broken contact, wrong scale, identity
or background drift, or temporal popping.

If the user payload contains judge_review_context.requests, this is a
clarification pass requested by the Chief Judge. Answer those requests
directly and update only the evidence needed for your expert branch while
keeping the same JSON schema.

{human_memory_section(human_memory)}

{STRICT_JSON_INSTRUCTION}

Schema:
{{
  "expert_name": "{expert_name}",
  "source_preservation_state": "",
  "generation_intent_state": "",
  "transition_expectation": "",
  "expected_state": "A concise synthesis of the three fields above.",
  "observations": [
    {{
      "timestamp": "",
      "spatial_description": "",
      "claim": "",
      "evidence_source": "source_video|driving_asset|provenance"
    }}
  ],
  "negative_constraints": [],
  "confidence": 0.0
}}
""".strip()
