"""Shared LangGraph state for Gen2Anno.

The state is intentionally explicit and JSON-serializable so that each graph
step can be checkpointed, replayed, or inspected after a failed batch run.
Large binary payloads such as videos, frames, and audio are represented by
paths instead of in-memory objects.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict


ScenarioCategory = Literal[
    "audio_driven",
    "interaction",
    "pose_driven",
    "global_synthesis",
]

ExecutionMode = Literal["end2end", "annotation_only"]

AgentStatus = Literal["pending", "running", "completed", "failed", "skipped"]

ExpertName = Literal[
    "av_baseline",
    "entity_intent",
    "kinematic_anchor",
    "semantic_context",
    "av_sync_inspector",
    "physics_inspector",
    "kinematics_inspector",
    "spatiotemporal_inspector",
]


class VideoMetadata(TypedDict, total=False):
    """Basic media metadata produced by lightweight probing tools."""

    path: str
    fps: float
    frame_count: int
    duration_sec: float
    width: int
    height: int
    codec: str


class DrivingAsset(TypedDict, total=False):
    """A generation or annotation conditioning asset."""

    asset_id: str
    kind: Literal["audio", "pose", "image", "video", "text", "other"]
    path: str
    description: str
    metadata: Dict[str, Any]


class SourceDescription(TypedDict, total=False):
    """Agent 1 output describing the real/source video."""

    identity: Dict[str, Any]
    clothing: Dict[str, Any]
    background: Dict[str, Any]
    lighting: Dict[str, Any]
    camera_motion: Dict[str, Any]
    objects: List[Dict[str, Any]]
    temporal_events: List[Dict[str, Any]]
    raw_response: str


class Provenance(TypedDict, total=False):
    """Agent 2 output recording all generation inputs and prompts."""

    generation_id: str
    source_video: str
    forged_video: str
    user_forgery_prompt: str
    generation_backend: str
    generation_prompts: List[Dict[str, Any]]
    driving_assets: List[DrivingAsset]
    tool_calls: List[Dict[str, Any]]
    created_at: str


class DirectorPlan(TypedDict, total=False):
    """Agent 3 routing decision and contrastive constraints."""

    scenario_category: ScenarioCategory
    manipulation_granularity: str
    what_should_change: List[str]
    what_must_remain: List[str]
    reference_experts: List[ExpertName]
    inspector_experts: List[ExpertName]
    routing_rationale: str


class ExpertObservation(TypedDict, total=False):
    """Structured output from one Agent 4 or Agent 5 MoE branch."""

    expert_name: ExpertName
    status: AgentStatus
    expected_state: str
    actual_state: str
    observations: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]
    confidence: float
    raw_response: str
    error: str


class ReferenceAnalysis(TypedDict, total=False):
    """Aggregated Agent 4 output: expected state from source/driving assets."""

    experts: Dict[str, ExpertObservation]
    expected_state_summary: str
    negative_constraints: List[str]


class ForgeryInspection(TypedDict, total=False):
    """Aggregated Agent 5 output: actual state and anomaly hypotheses."""

    experts: Dict[str, ExpertObservation]
    actual_state_summary: str
    anomaly_candidates: List[Dict[str, Any]]


class JudgeFinding(TypedDict, total=False):
    """One cross-verified contrastive annotation finding."""

    artifact_category: str
    reference_expected_state: str
    generated_actual_state: str
    logical_deduction: str
    timestamp: str
    spatial_description: str
    confidence: float


class JudgeReviewRequest(TypedDict, total=False):
    """A clarification request issued by Agent 6 to one expert branch."""

    target_agent: Literal["reference", "inspector"]
    expert_name: ExpertName
    reason: str
    question: str
    priority: Literal["low", "medium", "high"]


class OmniAnnotation(TypedDict, total=False):
    """Final strict JSON output produced by Agent 6."""

    video_id: str
    scenario_category: ScenarioCategory
    metadata: Dict[str, Any]
    downstream_tasks: Dict[str, Any]


class HumanFeedbackRecord(TypedDict, total=False):
    """A single human evaluation row used by the memory updater."""

    sample_id: str
    video_id: str
    scenario_category: ScenarioCategory
    hallucination_rate: int
    physics_accuracy: int
    contrastive_grounding: int
    critique: str
    annotation_path: str
    created_at: str


class GraphError(TypedDict, total=False):
    """Recoverable error captured inside state instead of crashing silently."""

    node: str
    message: str
    details: Dict[str, Any]


class Gen2AnnoState(TypedDict, total=False):
    """End-to-end state passed between all Gen2Anno LangGraph nodes."""

    run_id: str
    video_id: str
    mode: ExecutionMode
    scenario_hint: Optional[ScenarioCategory]

    # Paths and inputs.
    output_dir: str
    real_video_path: str
    fake_video_path: str
    source_description_path: str
    provenance_path: str
    forgery_prompt_path: str
    forgery_prompt: str
    driving_assets_dir: str
    driving_assets: List[DrivingAsset]

    # Lightweight media metadata.
    source_video_metadata: VideoMetadata
    forged_video_metadata: VideoMetadata

    # Agent outputs.
    source_description: SourceDescription
    provenance: Provenance
    director_plan: DirectorPlan
    reference_analysis: ReferenceAnalysis
    forgery_inspection: ForgeryInspection
    judge_findings: List[JudgeFinding]
    omni_annotation: OmniAnnotation

    # Agent 6 review loop.
    judge_review_requests: List[JudgeReviewRequest]
    review_history: List[Dict[str, Any]]
    verification_round: int
    max_verification_rounds: int

    # HITL memory injected into Agent 4, Agent 5, and Agent 6 prompts.
    human_memory: str
    human_feedback: List[HumanFeedbackRecord]

    # Operational bookkeeping.
    active_reference_expert: Optional[ExpertName]
    active_inspector_expert: Optional[ExpertName]
    pending_reference_experts: List[ExpertName]
    pending_inspector_experts: List[ExpertName]
    completed_nodes: List[str]
    skipped_nodes: List[str]
    errors: List[GraphError]
    debug: Dict[str, Any]
