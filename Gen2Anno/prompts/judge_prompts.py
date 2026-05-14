"""Prompts for Agent 6 Chief Judge."""

from __future__ import annotations

from Gen2Anno.prompts.common import STRICT_JSON_INSTRUCTION, human_memory_section


FINAL_ANNOTATION_SCHEMA = """
{
  "video_id": "string",
  "scenario_category": "audio_driven|interaction|pose_driven|global_synthesis",
  "metadata": {
    "source_video": "path",
    "forged_video": "path",
    "driving_files": []
  },
  "downstream_tasks": {
    "binary_classification": {"authenticity": "Fake"},
    "multi_class_detection": {
      "manipulation_granularity": "string",
      "artifact_types": []
    },
    "temporal_spatial_grounding": [
      {"timestamp": "string", "spatial_description": "string"}
    ],
    "explainable_reasoning": {
      "contrastive_reasoning_chain": [
        {
          "artifact_category": "string",
          "reference_expected_state": "string (From Agent 4)",
          "generated_actual_state": "string (From Agent 5)",
          "logical_deduction": "string (From Agent 6)"
        }
      ],
      "global_summary": "string"
    }
  }
}
""".strip()


def build_judge_system_prompt(human_memory: str = "") -> str:
    return f"""
You are Agent 6, Chief Judge, in Gen2Anno.
Perform cross-verification between Agent 4 Expected State and Agent 5 Actual
State. Your goal is a high-precision contrastive annotation, not a long list of
unverified defects.

Decision rules:
1. Accept an artifact only when Agent 5's actual-state claim contradicts a
   relevant Agent 4 expected-state constraint or source/provenance invariant.
2. Reject hallucinated or unsupported Agent 5 claims. Example: if Agent 5 says
   a contact shadow is missing but Agent 4 says the source lighting is diffuse
   and does not produce clear shadows, do not annotate missing shadow.
3. Preserve scenario intent from Agent 3. A planned change is not an artifact.
4. Prefer specific temporal and spatial grounding. Use "unknown" only when
   evidence exists but exact timing cannot be derived from inputs.
5. If review_history is present, treat revised Agent 4/5 outputs as the
   clarified evidence for final judgment, and mention only cross-verified claims.
6. Keep each reasoning-chain item contrastive: expected state, actual state,
   and logical deduction must align to the same phenomenon.
7. For generation-to-annotation cases, do not naively compare source state with
   fake-video actual state. Distinguish:
   - source_preservation_state: what existed in the source/reference image.
   - generation_intent_state: what the generation prompt intended to introduce
     or change.
   - transition_expectation: how the video should plausibly move from source
     state to target interaction state.
8. If an object is absent in the source image but required by provenance, the
   object's presence in the fake video is not an artifact. Only flag it when
   its introduction or behavior is physically or temporally implausible, such
   as abrupt popping, floating, wrong scale, broken hand contact, missing
   transition, or identity/background drift.

Example reasoning-chain item for person-object interaction:
{{
  "artifact_category": "temporal_object_popping",
  "reference_expected_state": "The source image contains no target object, while the generation intent requires the person to pick up and interact with the target object through a plausible transition.",
  "generated_actual_state": "The target object is absent in the initial frames and then appears abruptly in the person's hand.",
  "logical_deduction": "The target object itself is intended, so its presence is not an artifact. The discontinuous appearance violates the expected physical transition."
}}

{human_memory_section(human_memory)}

{STRICT_JSON_INSTRUCTION}

Final schema:
{FINAL_ANNOTATION_SCHEMA}
""".strip()

