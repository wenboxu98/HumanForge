"""Agent 4: Reference Analyst MoE."""

from __future__ import annotations

import json
from typing import Dict

from Gen2Anno.core.agents.base import BaseAgent
from Gen2Anno.core.state import Gen2AnnoState
from Gen2Anno.prompts.reference_prompts import build_reference_system_prompt


class ReferenceAnalystAgent(BaseAgent):
    """Run one selected Reference Analyst branch."""

    node_name = "agent4_reference"

    def run_expert(self, state: Gen2AnnoState, expert_name: str) -> Gen2AnnoState:
        self.node_name = f"agent4_{expert_name}"
        payload = {
            "director_plan": state.get("director_plan", {}),
            "source_description": state.get("source_description", {}),
            "real_video_path": state.get("real_video_path", ""),
            "driving_assets": state.get("driving_assets", []),
            "judge_review_context": self._review_context(state, "reference", expert_name),
        }
        result = self.context.mllm.invoke_multimodal_json(
            build_reference_system_prompt(expert_name, state.get("human_memory", "")),
            json.dumps(payload, ensure_ascii=False, indent=2),
            media_paths=[
                state.get("real_video_path", ""),
                *[asset.get("path", "") for asset in state.get("driving_assets", [])],
            ],
        )
        result = self._normalize_result(result, expert_name)

        reference = dict(state.get("reference_analysis", {}))
        experts: Dict = dict(reference.get("experts", {}))
        experts[expert_name] = result
        reference["experts"] = experts
        reference["expected_state_summary"] = self._summarize_expected(experts)
        reference["negative_constraints"] = self._collect_negative_constraints(experts)
        state["reference_analysis"] = reference

        pending = list(state.get("pending_reference_experts", []))
        if pending and pending[0] == expert_name:
            pending.pop(0)
        elif expert_name in pending:
            pending.remove(expert_name)
        state["pending_reference_experts"] = pending  # type: ignore[typeddict-item]
        state["active_reference_expert"] = None
        self.checkpoint(f"reference_{expert_name}.json", result)
        return state

    def run(self, state: Gen2AnnoState) -> Gen2AnnoState:
        expert_name = state.get("active_reference_expert")
        if not expert_name:
            return state
        return self.run_expert(state, expert_name)

    @staticmethod
    def _review_context(state: Gen2AnnoState, target_agent: str, expert_name: str) -> Dict:
        requests = []
        for request in state.get("judge_review_requests", []):
            if (
                request.get("target_agent") == target_agent
                and request.get("expert_name") == expert_name
            ):
                requests.append(request)
        return {
            "verification_round": state.get("verification_round", 0),
            "requests": requests,
            "instruction": (
                "If requests are present, revise or supplement your previous expert output "
                "to answer the Chief Judge clarification directly while preserving the same JSON schema."
            ),
        }

    @staticmethod
    def _normalize_result(result: Dict, expert_name: str) -> Dict:
        observations = result.get("observations")
        if observations is None and (result.get("claim") or result.get("spatial_description")):
            observations = [
                {
                    "timestamp": result.get("timestamp", "unknown"),
                    "spatial_description": result.get("spatial_description", ""),
                    "claim": result.get("claim", ""),
                    "evidence_source": result.get("evidence_source", "source_video|driving_asset"),
                }
            ]
        observations = observations or []

        source_state = result.get("source_preservation_state", "")
        intent_state = result.get("generation_intent_state", "")
        transition_state = result.get("transition_expectation", "")
        observation_summary = "; ".join(
            obs.get("claim", "")
            for obs in observations
            if isinstance(obs, dict) and obs.get("claim")
        )
        expected_state = result.get("expected_state") or "; ".join(
            item for item in [source_state, intent_state, transition_state, observation_summary] if item
        )

        return {
            **result,
            "expert_name": expert_name,
            "status": "completed",
            "source_preservation_state": source_state,
            "generation_intent_state": intent_state,
            "transition_expectation": transition_state,
            "expected_state": expected_state,
            "observations": observations,
            "negative_constraints": result.get("negative_constraints", []),
            "confidence": result.get("confidence", 0.0),
        }

    @staticmethod
    def _summarize_expected(experts: Dict) -> str:
        parts = []
        for expert_name, result in experts.items():
            fields = []
            if result.get("source_preservation_state"):
                fields.append(f"source={result['source_preservation_state']}")
            if result.get("generation_intent_state"):
                fields.append(f"intent={result['generation_intent_state']}")
            if result.get("transition_expectation"):
                fields.append(f"transition={result['transition_expectation']}")
            if result.get("expected_state"):
                fields.append(f"expected={result['expected_state']}")
            if fields:
                parts.append(f"{expert_name}: " + "; ".join(fields))
        return "\n".join(parts)

    @staticmethod
    def _collect_negative_constraints(experts: Dict) -> list:
        constraints = []
        for result in experts.values():
            constraints.extend(result.get("negative_constraints", []))
        return constraints

