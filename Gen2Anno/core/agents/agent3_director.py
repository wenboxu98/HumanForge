"""Agent 3: Director router."""

from __future__ import annotations

import json
from typing import Dict, List

from Gen2Anno.core.agents.base import BaseAgent
from Gen2Anno.core.state import ExpertName, Gen2AnnoState
from Gen2Anno.prompts.director_prompts import DIRECTOR_SYSTEM


REFERENCE_BY_SCENARIO: Dict[str, List[str]] = {
    "audio_driven": ["av_baseline", "semantic_context"],
    "interaction": ["entity_intent", "semantic_context"],
    "pose_driven": ["kinematic_anchor", "semantic_context"],
    "global_synthesis": ["semantic_context", "entity_intent", "kinematic_anchor"],
}

INSPECTOR_BY_SCENARIO: Dict[str, List[str]] = {
    "audio_driven": ["av_sync_inspector", "spatiotemporal_inspector"],
    "interaction": ["physics_inspector", "spatiotemporal_inspector"],
    "pose_driven": ["kinematics_inspector", "spatiotemporal_inspector"],
    "global_synthesis": [
        "spatiotemporal_inspector",
        "physics_inspector",
        "kinematics_inspector",
    ],
}

VALID_REFERENCE = {
    "av_baseline",
    "entity_intent",
    "kinematic_anchor",
    "semantic_context",
}
VALID_INSPECTOR = {
    "av_sync_inspector",
    "physics_inspector",
    "kinematics_inspector",
    "spatiotemporal_inspector",
}
VALID_SCENARIOS = set(REFERENCE_BY_SCENARIO)


class DirectorAgent(BaseAgent):
    """Choose scenario and MoE expert routes."""

    node_name = "agent3_director"

    def run(self, state: Gen2AnnoState) -> Gen2AnnoState:
        payload = {
            "scenario_hint": state.get("scenario_hint"),
            "source_description": state.get("source_description", {}),
            "provenance": state.get("provenance", {}),
        }
        plan = self.context.llm.invoke_json(
            DIRECTOR_SYSTEM,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )
        plan = self._normalize_plan(plan, state)
        state["director_plan"] = plan
        state["pending_reference_experts"] = plan["reference_experts"]  # type: ignore[typeddict-item]
        state["pending_inspector_experts"] = plan["inspector_experts"]  # type: ignore[typeddict-item]
        self.checkpoint("director_plan.json", plan)
        return state

    def _normalize_plan(self, plan: Dict, state: Gen2AnnoState) -> Dict:
        scenario = plan.get("scenario_category") or state.get("scenario_hint") or "global_synthesis"
        if scenario not in VALID_SCENARIOS:
            scenario = "global_synthesis"
        if state.get("scenario_hint"):
            scenario = state["scenario_hint"]

        reference = [name for name in plan.get("reference_experts", []) if name in VALID_REFERENCE]
        inspector = [name for name in plan.get("inspector_experts", []) if name in VALID_INSPECTOR]
        if not reference:
            reference = REFERENCE_BY_SCENARIO[scenario]
        if not inspector:
            inspector = INSPECTOR_BY_SCENARIO[scenario]
        if "semantic_context" not in reference:
            reference.append("semantic_context")
        if "spatiotemporal_inspector" not in inspector:
            inspector.append("spatiotemporal_inspector")

        source_description = state.get("source_description", {})
        provenance = state.get("provenance", {})
        constraints = source_description.get("expected_state_constraints", {})
        generation_prompts = provenance.get("generation_prompts", [])
        first_prompt = generation_prompts[0] if generation_prompts else {}

        what_should_change = list(plan.get("what_should_change", [])) or list(
            constraints.get("what_should_change", [])
        )
        what_must_remain = list(plan.get("what_must_remain", [])) or list(
            constraints.get("what_must_remain_unchanged", [])
        )
        manipulation_granularity = (
            plan.get("manipulation_granularity")
            or first_prompt.get("target")
            or provenance.get("original_scenario_category")
            or scenario
        )
        routing_rationale = plan.get("routing_rationale") or (
            f"Scenario hint is {scenario}; routing is derived from generation provenance "
            "and source expected-state constraints because the model returned an incomplete plan."
        )

        return {
            "scenario_category": scenario,
            "manipulation_granularity": manipulation_granularity,
            "what_should_change": what_should_change,
            "what_must_remain": what_must_remain,
            "reference_experts": reference,
            "inspector_experts": inspector,
            "routing_rationale": routing_rationale,
        }

