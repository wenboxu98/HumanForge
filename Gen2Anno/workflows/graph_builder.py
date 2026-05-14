"""LangGraph construction for the Gen2Anno 6-agent pipeline."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Callable, Dict, Literal

from langgraph.graph import END, START, StateGraph

from Gen2Anno.configs.settings import RuntimeConfig
from Gen2Anno.core.agents import (
    ChiefJudgeAgent,
    DirectorAgent,
    ForgeryExecutorAgent,
    ForgeryInspectorAgent,
    ReferenceAnalystAgent,
    SourceProfilerAgent,
)
from Gen2Anno.core.agents.base import AgentContext
from Gen2Anno.core.llm import LocalChatModel, LocalVisionChatModel
from Gen2Anno.core.state import Gen2AnnoState
from Gen2Anno.core.tools.io import ensure_dir, read_json, read_text_if_exists
from Gen2Anno.core.tools.media import discover_driving_assets, safe_video_metadata


REFERENCE_NODE_MAP: Dict[str, str] = {
    "av_baseline": "reference_av_baseline",
    "entity_intent": "reference_entity_intent",
    "kinematic_anchor": "reference_kinematic_anchor",
    "semantic_context": "reference_semantic_context",
}

INSPECTOR_NODE_MAP: Dict[str, str] = {
    "av_sync_inspector": "inspector_av_sync",
    "physics_inspector": "inspector_physics",
    "kinematics_inspector": "inspector_kinematics",
    "spatiotemporal_inspector": "inspector_spatiotemporal",
}


def build_gen2anno_graph(config: RuntimeConfig):
    """Build a compiled LangGraph for either supported entry mode.

    Entry modes:
    - end2end: prepare -> Agent 1 -> Agent 2 -> Agent 3 -> Agent 4/5 MoE -> Agent 6
    - annotation_only: prepare -> Agent 3 -> Agent 4/5 MoE -> Agent 6
    """

    context = AgentContext(
        llm=LocalChatModel(config.llm),
        mllm=LocalVisionChatModel(config.mllm),
        output_dir=ensure_dir(config.output_dir),
    )
    source_profiler = SourceProfilerAgent(context)
    forgery_executor = ForgeryExecutorAgent(
        context,
        generation_backend=config.generation_backend,
        tool_config=config.generation_tool_config,
    )
    director = DirectorAgent(context)
    reference = ReferenceAnalystAgent(context)
    inspector = ForgeryInspectorAgent(context)
    judge = ChiefJudgeAgent(context)

    graph = StateGraph(Gen2AnnoState)
    graph.add_node("prepare_inputs", lambda state: _prepare_inputs(state, config))
    graph.add_node("agent1_source_profiler", source_profiler.safe_run)
    graph.add_node("agent2_forgery_executor", forgery_executor.safe_run)
    graph.add_node("agent3_director", director.safe_run)
    graph.add_node("route_reference", _route_reference_node)
    graph.add_node("reference_done", _pass_through)
    graph.add_node("route_inspector", _route_inspector_node)
    graph.add_node("inspector_done", _pass_through)
    graph.add_node("agent6_chief_judge", judge.safe_run)

    for expert_name, node_name in REFERENCE_NODE_MAP.items():
        graph.add_node(node_name, _make_reference_node(reference, expert_name))
    for expert_name, node_name in INSPECTOR_NODE_MAP.items():
        graph.add_node(node_name, _make_inspector_node(inspector, expert_name))

    graph.add_edge(START, "prepare_inputs")
    graph.add_conditional_edges(
        "prepare_inputs",
        _select_entry_after_prepare,
        {
            "end2end": "agent1_source_profiler",
            "annotation_only": "agent3_director",
        },
    )
    graph.add_edge("agent1_source_profiler", "agent2_forgery_executor")
    graph.add_edge("agent2_forgery_executor", "agent3_director")
    graph.add_edge("agent3_director", "route_reference")

    graph.add_conditional_edges(
        "route_reference",
        _select_reference_branch,
        {
            **{expert: node for expert, node in REFERENCE_NODE_MAP.items()},
            "done": "reference_done",
        },
    )
    for node_name in REFERENCE_NODE_MAP.values():
        graph.add_edge(node_name, "route_reference")

    graph.add_edge("reference_done", "route_inspector")
    graph.add_conditional_edges(
        "route_inspector",
        _select_inspector_branch,
        {
            **{expert: node for expert, node in INSPECTOR_NODE_MAP.items()},
            "done": "inspector_done",
        },
    )
    for node_name in INSPECTOR_NODE_MAP.values():
        graph.add_edge(node_name, "route_inspector")

    graph.add_edge("inspector_done", "agent6_chief_judge")
    graph.add_conditional_edges(
        "agent6_chief_judge",
        _select_after_judge,
        {
            "review_reference": "route_reference",
            "review_inspector": "route_inspector",
            "done": END,
        },
    )
    return graph.compile()


def run_gen2anno(config: RuntimeConfig) -> Gen2AnnoState:
    """Execute the graph and return final state."""

    graph = build_gen2anno_graph(config)
    initial_state: Gen2AnnoState = {
        "run_id": str(uuid.uuid4()),
        "mode": config.mode,
        "output_dir": str(config.output_dir),
        "scenario_hint": config.scenario,
        "completed_nodes": [],
        "skipped_nodes": [],
        "errors": [],
        "debug": {},
        "judge_review_requests": [],
        "review_history": [],
        "verification_round": 0,
        "max_verification_rounds": config.max_verification_rounds,
    }
    return graph.invoke(initial_state)


def _prepare_inputs(state: Gen2AnnoState, config: RuntimeConfig) -> Gen2AnnoState:
    output_dir = ensure_dir(config.output_dir)
    state["mode"] = config.mode
    state["output_dir"] = str(output_dir)
    state["scenario_hint"] = config.scenario
    state["human_memory"] = read_text_if_exists(config.human_memory)

    if config.mode == "end2end":
        real_video = str(config.real_video)
        state["real_video_path"] = real_video
        state["video_id"] = Path(real_video).stem
        state["forgery_prompt_path"] = str(config.forgery_prompt)
        state["forgery_prompt"] = read_text_if_exists(config.forgery_prompt)
        state["driving_assets_dir"] = str(config.driving_assets)
        state["driving_assets"] = discover_driving_assets(config.driving_assets)
        state["fake_video_path"] = str(output_dir / "fake_video.mp4")
        state["source_video_metadata"] = safe_video_metadata(real_video)
        state["forged_video_metadata"] = safe_video_metadata(state["fake_video_path"])
        return state

    pregenerated = Path(config.pregenerated_dir)
    source_description_path = pregenerated / "source_description.json"
    provenance_path = pregenerated / "provenance.json"
    fake_video_path = pregenerated / "fake_video.mp4"

    source_description = read_json(source_description_path)
    provenance = read_json(provenance_path)
    real_video = provenance.get("source_video", "")
    forged_video = provenance.get("forged_video") or str(fake_video_path)
    driving_assets = provenance.get("driving_assets") or discover_driving_assets(
        provenance.get("driving_assets_dir")
    )

    state["source_description_path"] = str(source_description_path)
    state["provenance_path"] = str(provenance_path)
    state["source_description"] = source_description
    state["provenance"] = provenance
    state["real_video_path"] = real_video
    state["fake_video_path"] = forged_video
    state["video_id"] = Path(forged_video).stem
    state["driving_assets"] = driving_assets
    state["source_video_metadata"] = safe_video_metadata(real_video)
    state["forged_video_metadata"] = safe_video_metadata(forged_video)
    return state


def _select_entry_after_prepare(state: Gen2AnnoState) -> Literal["end2end", "annotation_only"]:
    return state.get("mode", "annotation_only")  # type: ignore[return-value]


def _route_reference_node(state: Gen2AnnoState) -> Gen2AnnoState:
    if "pending_reference_experts" in state:
        pending = list(state.get("pending_reference_experts", []))
    else:
        pending = list(state.get("director_plan", {}).get("reference_experts", []))
    state["pending_reference_experts"] = pending  # type: ignore[typeddict-item]
    state["active_reference_expert"] = pending[0] if pending else None
    return state


def _select_reference_branch(state: Gen2AnnoState) -> str:
    active = state.get("active_reference_expert")
    if not active:
        return "done"
    return active


def _route_inspector_node(state: Gen2AnnoState) -> Gen2AnnoState:
    if "pending_inspector_experts" in state:
        pending = list(state.get("pending_inspector_experts", []))
    else:
        pending = list(state.get("director_plan", {}).get("inspector_experts", []))
    state["pending_inspector_experts"] = pending  # type: ignore[typeddict-item]
    state["active_inspector_expert"] = pending[0] if pending else None
    return state


def _select_inspector_branch(state: Gen2AnnoState) -> str:
    active = state.get("active_inspector_expert")
    if not active:
        return "done"
    return active


def _select_after_judge(state: Gen2AnnoState) -> Literal["review_reference", "review_inspector", "done"]:
    requests = state.get("judge_review_requests", [])
    if not requests:
        return "done"
    if state.get("pending_reference_experts"):
        return "review_reference"
    if state.get("pending_inspector_experts"):
        return "review_inspector"
    return "done"


def _make_reference_node(
    agent: ReferenceAnalystAgent, expert_name: str
) -> Callable[[Gen2AnnoState], Gen2AnnoState]:
    def run(state: Gen2AnnoState) -> Gen2AnnoState:
        state["active_reference_expert"] = expert_name  # type: ignore[typeddict-item]
        return agent.safe_run(state)

    return run


def _make_inspector_node(
    agent: ForgeryInspectorAgent, expert_name: str
) -> Callable[[Gen2AnnoState], Gen2AnnoState]:
    def run(state: Gen2AnnoState) -> Gen2AnnoState:
        state["active_inspector_expert"] = expert_name  # type: ignore[typeddict-item]
        return agent.safe_run(state)

    return run


def _pass_through(state: Gen2AnnoState) -> Gen2AnnoState:
    return state

