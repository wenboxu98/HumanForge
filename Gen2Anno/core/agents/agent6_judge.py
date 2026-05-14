"""Agent 6: Chief Judge cross-verification."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from Gen2Anno.core.agents.base import BaseAgent
from Gen2Anno.core.state import Gen2AnnoState
from Gen2Anno.prompts.judge_prompts import build_judge_system_prompt


class ChiefJudgeAgent(BaseAgent):
    """Convert expert outputs into the strict omni_annotation.json schema."""

    node_name = "agent6_chief_judge"

    def run(self, state: Gen2AnnoState) -> Gen2AnnoState:
        verification_round = int(state.get("verification_round", 0) or 0)
        max_rounds = int(state.get("max_verification_rounds", 1) or 0)
        if verification_round < max_rounds:
            review_requests = self._build_review_requests(state)
            if review_requests:
                next_round = verification_round + 1
                state["judge_review_requests"] = review_requests
                state["verification_round"] = next_round
                state["pending_reference_experts"] = list(
                    dict.fromkeys(
                        request["expert_name"]
                        for request in review_requests
                        if request.get("target_agent") == "reference"
                    )
                )
                state["pending_inspector_experts"] = list(
                    dict.fromkeys(
                        request["expert_name"]
                        for request in review_requests
                        if request.get("target_agent") == "inspector"
                    )
                )
                state["active_reference_expert"] = None
                state["active_inspector_expert"] = None
                history = list(state.get("review_history", []))
                history.append({"round": next_round, "requests": review_requests})
                state["review_history"] = history
                self.checkpoint(
                    f"judge_review_requests_round_{next_round}.json",
                    {"round": next_round, "requests": review_requests},
                )
                return state

        state["judge_review_requests"] = []
        payload = {
            "video_id": state.get("video_id", state.get("run_id", "")),
            "director_plan": state.get("director_plan", {}),
            "reference_analysis_agent4": state.get("reference_analysis", {}),
            "forgery_inspection_agent5": state.get("forgery_inspection", {}),
            "provenance": state.get("provenance", {}),
            "review_history": state.get("review_history", []),
            "metadata": {
                "source_video": state.get("real_video_path")
                or state.get("provenance", {}).get("source_video", ""),
                "forged_video": state.get("fake_video_path")
                or state.get("provenance", {}).get("forged_video", ""),
                "driving_files": [
                    asset.get("path", "") for asset in state.get("driving_assets", [])
                ],
            },
        }
        annotation = self.context.llm.invoke_json(
            build_judge_system_prompt(state.get("human_memory", "")),
            json.dumps(payload, ensure_ascii=False, indent=2),
        )
        annotation = self._normalize_annotation(annotation, state)
        state["omni_annotation"] = annotation
        state["judge_findings"] = self._extract_findings(annotation)
        self.checkpoint("omni_annotation.json", annotation)
        return state

    @staticmethod
    def _build_review_requests(state: Gen2AnnoState) -> List[Dict[str, str]]:
        director = state.get("director_plan", {})
        reference = state.get("reference_analysis", {})
        inspection = state.get("forgery_inspection", {})
        scenario = director.get("scenario_category") or state.get("scenario_hint")
        reference_experts = list(director.get("reference_experts", []))
        inspector_experts = list(director.get("inspector_experts", []))
        requests: List[Dict[str, str]] = []

        for expert_name in reference_experts:
            result = reference.get("experts", {}).get(expert_name, {})
            if not result:
                requests.append(
                    ChiefJudgeAgent._review_request(
                        "reference",
                        expert_name,
                        "missing_reference_expert_output",
                        "Provide the expected-state constraints for this expert branch using source_preservation_state, generation_intent_state, and transition_expectation where applicable.",
                        "high",
                    )
                )
            elif ChiefJudgeAgent._reference_needs_clarification(result, str(scenario), str(expert_name)):
                requests.append(
                    ChiefJudgeAgent._review_request(
                        "reference",
                        expert_name,
                        "insufficient_expected_state_detail",
                        "Clarify which facts are source-preservation constraints, which are intended generation changes, and which transition constraints should be used to verify Agent 5 claims.",
                        "high",
                    )
                )

        for expert_name in inspector_experts:
            result = inspection.get("experts", {}).get(expert_name, {})
            if not result:
                requests.append(
                    ChiefJudgeAgent._review_request(
                        "inspector",
                        expert_name,
                        "missing_inspector_expert_output",
                        "Inspect the generated video for your branch and return concrete observations or explicitly state that no reliable anomaly candidate is visible.",
                        "high",
                    )
                )
            elif ChiefJudgeAgent._inspection_needs_clarification(result):
                requests.append(
                    ChiefJudgeAgent._review_request(
                        "inspector",
                        expert_name,
                        "insufficient_actual_state_detail",
                        "Add timestamped, spatially grounded observations for any anomaly candidate, or state why no anomaly candidate is reliable for this branch.",
                        "medium",
                    )
                )

        if scenario == "interaction":
            entity_result = reference.get("experts", {}).get("entity_intent", {})
            if entity_result and (
                not entity_result.get("generation_intent_state")
                or not entity_result.get("transition_expectation")
            ):
                requests.append(
                    ChiefJudgeAgent._review_request(
                        "reference",
                        "entity_intent",
                        "missing_interaction_intent_or_transition",
                        "For the person-object interaction, separate the source object's initial presence or absence from the intended target interaction and the expected physical transition.",
                        "high",
                    )
                )

            anomalies = ChiefJudgeAgent._inspection_observations(inspection)
            if not anomalies:
                for expert_name in ["physics_inspector", "spatiotemporal_inspector"]:
                    if expert_name in inspector_experts:
                        requests.append(
                            ChiefJudgeAgent._review_request(
                                "inspector",
                                expert_name,
                                "interaction_anomaly_evidence_missing",
                                "Re-check whether the target object introduction, hand contact, support, scale, or temporal continuity shows a reliable artifact. Return evidence if present; otherwise state no reliable anomaly candidate.",
                                "medium",
                            )
                        )

        return ChiefJudgeAgent._dedupe_review_requests(requests)

    @staticmethod
    def _review_request(
        target_agent: str, expert_name: str, reason: str, question: str, priority: str
    ) -> Dict[str, str]:
        return {
            "target_agent": target_agent,
            "expert_name": expert_name,
            "reason": reason,
            "question": question,
            "priority": priority,
        }

    @staticmethod
    def _dedupe_review_requests(requests: List[Dict[str, str]]) -> List[Dict[str, str]]:
        deduped: List[Dict[str, str]] = []
        seen = set()
        for request in requests:
            key = (request.get("target_agent"), request.get("expert_name"), request.get("reason"))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(request)
        return deduped

    @staticmethod
    def _reference_needs_clarification(result: Dict[str, Any], scenario: str, expert_name: str) -> bool:
        observations = result.get("observations", [])
        has_expected = bool(result.get("expected_state"))
        if not has_expected and not observations:
            return True
        if scenario == "interaction" and expert_name == "entity_intent":
            return not (
                result.get("source_preservation_state")
                and result.get("generation_intent_state")
                and result.get("transition_expectation")
            )
        return False

    @staticmethod
    def _inspection_needs_clarification(result: Dict[str, Any]) -> bool:
        observations = result.get("observations", [])
        anomalies = result.get("anomaly_candidates", [])
        actual_state = result.get("actual_state", "")
        return not actual_state and not observations and not anomalies

    @staticmethod
    def _inspection_observations(inspection: Dict[str, Any]) -> List[Dict[str, Any]]:
        observations: List[Dict[str, Any]] = []
        for item in inspection.get("anomaly_candidates", []):
            if isinstance(item, dict):
                observations.append(item)
        for result in inspection.get("experts", {}).values():
            for item in result.get("anomaly_candidates", []):
                if isinstance(item, dict):
                    observations.append(item)
            for item in result.get("observations", []):
                if isinstance(item, dict) and (item.get("claim") or item.get("artifact_category")):
                    observations.append(item)
        return observations

    def _normalize_annotation(self, annotation: Dict[str, Any], state: Gen2AnnoState) -> Dict[str, Any]:
        director = state.get("director_plan", {})
        provenance = state.get("provenance", {})
        scenario = annotation.get("scenario_category") or director.get(
            "scenario_category", "global_synthesis"
        )
        driving_files = [
            asset.get("path", "") for asset in state.get("driving_assets", [])
        ] or [asset.get("path", "") for asset in provenance.get("driving_assets", [])]

        normalized = {
            "video_id": annotation.get("video_id")
            or provenance.get("generation_id")
            or state.get("video_id")
            or state.get("run_id", ""),
            "scenario_category": scenario,
            "metadata": {
                "source_video": annotation.get("metadata", {}).get("source_video")
                or state.get("real_video_path")
                or provenance.get("source_video", ""),
                "forged_video": annotation.get("metadata", {}).get("forged_video")
                or state.get("fake_video_path")
                or provenance.get("forged_video", ""),
                "driving_files": annotation.get("metadata", {}).get("driving_files")
                or driving_files,
            },
            "downstream_tasks": annotation.get("downstream_tasks", {}),
        }
        downstream = normalized["downstream_tasks"]
        downstream.setdefault("binary_classification", {"authenticity": "Fake"})
        downstream.setdefault(
            "multi_class_detection",
            {
                "manipulation_granularity": director.get(
                    "manipulation_granularity", "unknown"
                ),
                "artifact_types": self._artifact_types(downstream),
            },
        )
        downstream.setdefault("temporal_spatial_grounding", [])
        downstream.setdefault(
            "explainable_reasoning",
            {"contrastive_reasoning_chain": [], "global_summary": ""},
        )
        downstream["binary_classification"]["authenticity"] = "Fake"

        if not downstream["multi_class_detection"].get("manipulation_granularity"):
            downstream["multi_class_detection"]["manipulation_granularity"] = director.get(
                "manipulation_granularity", "unknown"
            )

        reasoning = downstream["explainable_reasoning"]
        if not reasoning.get("contrastive_reasoning_chain"):
            fallback_chain = self._build_fallback_chain(state)
            reasoning["contrastive_reasoning_chain"] = fallback_chain
            downstream["temporal_spatial_grounding"] = self._build_fallback_grounding(fallback_chain)
            if fallback_chain:
                reasoning["global_summary"] = (
                    "Chief Judge model returned an incomplete reasoning chain, so Gen2Anno "
                    "constructed contrastive findings from Agent 4 expected states and Agent 5 "
                    "inspector observations. Review confidence should be treated as provisional."
                )
            elif not reasoning.get("global_summary"):
                reasoning["global_summary"] = (
                    "No cross-verified artifacts were produced from the available expert outputs."
                )

        if not downstream["multi_class_detection"].get("artifact_types"):
            downstream["multi_class_detection"]["artifact_types"] = self._artifact_types(downstream)
        return normalized


    @staticmethod
    def _build_fallback_chain(state: Gen2AnnoState) -> List[Dict[str, str]]:
        reference = state.get("reference_analysis", {})
        inspection = state.get("forgery_inspection", {})
        director = state.get("director_plan", {})
        expected_summary = ChiefJudgeAgent._fallback_expected_summary(reference, director)

        observations: List[Dict[str, Any]] = []
        for result in inspection.get("experts", {}).values():
            for item in result.get("anomaly_candidates", []):
                if isinstance(item, dict):
                    observations.append(item)
            for item in result.get("observations", []):
                if isinstance(item, dict) and item not in observations:
                    observations.append(item)

        chain: List[Dict[str, str]] = []
        for observation in observations:
            actual = observation.get("claim") or observation.get("actual_state") or ""
            if not actual:
                continue
            category = ChiefJudgeAgent._infer_artifact_category(
                actual, observation.get("artifact_category", "")
            )
            chain.append(
                {
                    "artifact_category": category,
                    "reference_expected_state": expected_summary,
                    "generated_actual_state": str(actual),
                    "logical_deduction": (
                        "Agent 5 reported this actual-state anomaly in the forged video. "
                        "The source state, generation intent, and transition expectation are "
                        "considered together: an intended object or motion is not an artifact by "
                        "itself, but an implausible transition, broken contact, wrong scale, "
                        "deformation, or temporal discontinuity is retained as a provisional "
                        "contrastive finding for review."
                    ),
                }
            )
        return chain

    @staticmethod
    def _fallback_expected_summary(reference: Dict[str, Any], director: Dict[str, Any]) -> str:
        parts: List[str] = []
        for expert_name, result in reference.get("experts", {}).items():
            source = result.get("source_preservation_state", "")
            intent = result.get("generation_intent_state", "")
            transition = result.get("transition_expectation", "")
            expected = result.get("expected_state", "")
            fields = []
            if source:
                fields.append(f"source={source}")
            if intent:
                fields.append(f"intent={intent}")
            if transition:
                fields.append(f"transition={transition}")
            if expected and expected not in {source, intent, transition}:
                fields.append(f"expected={expected}")
            if fields:
                parts.append(f"{expert_name}: " + "; ".join(fields))
        if director.get("what_should_change"):
            parts.append("generation_should_change=" + "; ".join(director.get("what_should_change", [])))
        if director.get("what_must_remain"):
            parts.append("must_remain=" + "; ".join(director.get("what_must_remain", [])))
        if not parts and reference.get("expected_state_summary"):
            parts.append(reference["expected_state_summary"])
        return "\n".join(parts) or (
            "Expected state is defined by the source description, driving assets, "
            "generation intent, and natural transition constraints."
        )

    @staticmethod
    def _infer_artifact_category(claim: str, model_category: str = "") -> str:
        text = f"{claim} {model_category}".lower()
        if any(word in text for word in ["appear", "abrupt", "pop", "popping", "sudden"]):
            return "temporal_object_popping"
        if any(word in text for word in ["contact", "floating", "float", "penetration", "shadow"]):
            return "physical_contact_error"
        if any(word in text for word in ["finger", "hand", "joint", "limb", "arm"]):
            return "hand_object_geometry_error"
        if any(word in text for word in ["background", "flicker", "melting"]):
            return "spatiotemporal_inconsistency"
        return str(model_category or "visual_physical_anomaly")

    @staticmethod
    def _build_fallback_grounding(chain: List[Dict[str, str]]) -> List[Dict[str, str]]:
        grounding = []
        for item in chain:
            actual = item.get("generated_actual_state", "")
            grounding.append(
                {
                    "timestamp": "unknown",
                    "spatial_description": actual or item.get("artifact_category", "unknown"),
                }
            )
        return grounding

    @staticmethod
    def _artifact_types(downstream: Dict[str, Any]) -> List[str]:
        reasoning = downstream.get("explainable_reasoning", {})
        chain = reasoning.get("contrastive_reasoning_chain", [])
        artifact_types = []
        for item in chain:
            category = item.get("artifact_category")
            if category and category not in artifact_types:
                artifact_types.append(category)
        return artifact_types

    @staticmethod
    def _extract_findings(annotation: Dict[str, Any]) -> List[Dict[str, Any]]:
        downstream = annotation.get("downstream_tasks", {})
        grounding = downstream.get("temporal_spatial_grounding", [])
        chain = downstream.get("explainable_reasoning", {}).get(
            "contrastive_reasoning_chain", []
        )
        findings = []
        for index, item in enumerate(chain):
            ground = grounding[index] if index < len(grounding) else {}
            findings.append(
                {
                    "artifact_category": item.get("artifact_category", ""),
                    "reference_expected_state": item.get("reference_expected_state", ""),
                    "generated_actual_state": item.get("generated_actual_state", ""),
                    "logical_deduction": item.get("logical_deduction", ""),
                    "timestamp": ground.get("timestamp", "unknown"),
                    "spatial_description": ground.get("spatial_description", "unknown"),
                }
            )
        return findings

