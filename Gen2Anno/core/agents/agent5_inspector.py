"""Agent 5: Forgery Inspector MoE."""

from __future__ import annotations

import json
from typing import Dict

from Gen2Anno.core.agents.base import BaseAgent
from Gen2Anno.core.state import Gen2AnnoState
from Gen2Anno.prompts.inspector_prompts import build_inspector_system_prompt


class ForgeryInspectorAgent(BaseAgent):
    """Run one selected Forgery Inspector branch."""

    node_name = "agent5_inspector"

    def run_expert(self, state: Gen2AnnoState, expert_name: str) -> Gen2AnnoState:
        self.node_name = f"agent5_{expert_name}"
        payload = {
            "director_plan": state.get("director_plan", {}),
            "fake_video_path": state.get("fake_video_path", ""),
            "forged_video_metadata": state.get("forged_video_metadata", {}),
            "judge_review_context": self._review_context(state, "inspector", expert_name),
        }
        result = self.context.mllm.invoke_multimodal_json(
            build_inspector_system_prompt(expert_name, state.get("human_memory", "")),
            json.dumps(payload, ensure_ascii=False, indent=2),
            media_paths=[state.get("fake_video_path", "")],
        )
        result = self._normalize_result(result, expert_name)

        inspection = dict(state.get("forgery_inspection", {}))
        experts: Dict = dict(inspection.get("experts", {}))
        experts[expert_name] = result
        inspection["experts"] = experts
        inspection["actual_state_summary"] = self._summarize_actual(experts)
        inspection["anomaly_candidates"] = self._collect_anomalies(experts)
        state["forgery_inspection"] = inspection

        pending = list(state.get("pending_inspector_experts", []))
        if pending and pending[0] == expert_name:
            pending.pop(0)
        elif expert_name in pending:
            pending.remove(expert_name)
        state["pending_inspector_experts"] = pending  # type: ignore[typeddict-item]
        state["active_inspector_expert"] = None
        self.checkpoint(f"inspection_{expert_name}.json", result)
        return state

    def run(self, state: Gen2AnnoState) -> Gen2AnnoState:
        expert_name = state.get("active_inspector_expert")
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
        if observations is None and (result.get("claim") or result.get("artifact_category")):
            observations = [
                {
                    "timestamp": result.get("timestamp", "unknown"),
                    "spatial_description": result.get("spatial_description", ""),
                    "claim": result.get("claim", ""),
                    "artifact_category": result.get("artifact_category", ""),
                    "severity": result.get("severity", "medium"),
                }
            ]
        observations = observations or []
        actual_state = result.get("actual_state") or "; ".join(
            obs.get("claim", "") for obs in observations if isinstance(obs, dict) and obs.get("claim")
        )
        anomaly_candidates = result.get("anomaly_candidates") or [
            obs for obs in observations if isinstance(obs, dict) and (obs.get("claim") or obs.get("artifact_category"))
        ]
        return {
            **result,
            "expert_name": expert_name,
            "status": "completed",
            "actual_state": actual_state,
            "observations": observations,
            "anomaly_candidates": anomaly_candidates,
            "confidence": result.get("confidence", 0.0),
        }

    @staticmethod
    def _summarize_actual(experts: Dict) -> str:
        parts = []
        for expert_name, result in experts.items():
            actual = result.get("actual_state", "")
            if actual:
                parts.append(f"{expert_name}: {actual}")
        return "\n".join(parts)

    @staticmethod
    def _collect_anomalies(experts: Dict) -> list:
        anomalies = []
        for result in experts.values():
            anomalies.extend(result.get("anomaly_candidates", []))
            for observation in result.get("observations", []):
                if observation.get("artifact_category") or observation.get("claim"):
                    anomalies.append(observation)
        return anomalies

