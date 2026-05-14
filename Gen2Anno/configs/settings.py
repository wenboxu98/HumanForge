"""CLI and runtime settings for Gen2Anno."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional

try:
    import yaml
except ImportError:  # pragma: no cover - optional until requirements are installed
    yaml = None


Mode = Literal["end2end", "annotation_only"]
Scenario = Literal["audio_driven", "interaction", "pose_driven", "global_synthesis"]


@dataclass
class ModelEndpoint:
    """OpenAI-compatible endpoint, intended for local vLLM deployments."""

    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    model: str = "Qwen2.5-72B-Instruct"
    temperature: float = 0.1
    max_tokens: int = 4096


@dataclass
class RuntimeConfig:
    """Full runtime configuration consumed by the graph builder."""

    mode: Mode
    output_dir: Path
    real_video: Optional[Path] = None
    forgery_prompt: Optional[Path] = None
    driving_assets: Optional[Path] = None
    pregenerated_dir: Optional[Path] = None
    scenario: Optional[Scenario] = None
    human_memory: Path = Path("human_memory.txt")
    llm: ModelEndpoint = field(default_factory=ModelEndpoint)
    mllm: ModelEndpoint = field(
        default_factory=lambda: ModelEndpoint(model="Qwen2.5-VL-72B-Instruct")
    )
    enabled_reference_experts: List[str] = field(default_factory=list)
    enabled_inspector_experts: List[str] = field(default_factory=list)
    max_verification_rounds: int = 1
    generation_backend: str = "dry_run"
    generation_tool_config: Dict[str, str] = field(default_factory=dict)


def _load_yaml_config(path: Optional[Path]) -> Dict:
    if path is None:
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML is required to load YAML config files.")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a mapping: {path}")
    return data


def _endpoint_from_mapping(default: ModelEndpoint, data: Dict) -> ModelEndpoint:
    merged = default.__dict__.copy()
    merged.update(data or {})
    return ModelEndpoint(**merged)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Gen2Anno graph.")
    parser.add_argument("--config", type=Path, help="Optional YAML config file.")
    parser.add_argument(
        "--mode",
        choices=["end2end", "annotation_only"],
        required=True,
        help="Run generation + annotation or annotation only.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--real-video", type=Path, help="Raw real/source video path.")
    parser.add_argument("--forgery-prompt", type=Path, help="Text prompt for generation.")
    parser.add_argument("--driving-assets", type=Path, help="Directory of audio/pose/image assets.")
    parser.add_argument(
        "--pregenerated-dir",
        type=Path,
        help="Directory containing fake_video.mp4, source_description.json, provenance.json.",
    )
    parser.add_argument(
        "--scenario",
        choices=["audio_driven", "interaction", "pose_driven", "global_synthesis"],
        help="Optional scenario hint. Director still validates routing.",
    )
    parser.add_argument(
        "--human-memory",
        type=Path,
        default=Path("human_memory.txt"),
        help="Path to iterative HITL memory file.",
    )
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--mllm-base-url", default=None)
    parser.add_argument("--mllm-model", default=None)
    parser.add_argument(
        "--generation-backend",
        default=None,
        help="External generation backend name or dry_run for annotation-only development.",
    )
    return parser


def load_runtime_config(argv: Optional[List[str]] = None) -> RuntimeConfig:
    args = build_arg_parser().parse_args(argv)
    file_cfg = _load_yaml_config(args.config)

    llm_cfg = _endpoint_from_mapping(ModelEndpoint(), file_cfg.get("llm", {}))
    mllm_cfg = _endpoint_from_mapping(
        ModelEndpoint(model="Qwen2.5-VL-72B-Instruct"), file_cfg.get("mllm", {})
    )
    if args.llm_base_url:
        llm_cfg.base_url = args.llm_base_url
    if args.llm_model:
        llm_cfg.model = args.llm_model
    if args.mllm_base_url:
        mllm_cfg.base_url = args.mllm_base_url
    if args.mllm_model:
        mllm_cfg.model = args.mllm_model

    runtime = file_cfg.get("runtime", {})
    return RuntimeConfig(
        mode=args.mode,
        output_dir=args.output_dir,
        real_video=args.real_video,
        forgery_prompt=args.forgery_prompt,
        driving_assets=args.driving_assets,
        pregenerated_dir=args.pregenerated_dir,
        scenario=args.scenario,
        human_memory=args.human_memory,
        llm=llm_cfg,
        mllm=mllm_cfg,
        enabled_reference_experts=runtime.get("enabled_reference_experts", []),
        enabled_inspector_experts=runtime.get("enabled_inspector_experts", []),
        max_verification_rounds=int(runtime.get("max_verification_rounds", 1)),
        generation_backend=args.generation_backend
        or runtime.get("generation_backend", "dry_run"),
        generation_tool_config=runtime.get("generation_tool_config", {}),
    )


def validate_runtime_config(config: RuntimeConfig) -> None:
    """Fail early for missing mode-specific inputs."""

    if config.mode == "end2end":
        missing = [
            name
            for name, value in {
                "real_video": config.real_video,
                "forgery_prompt": config.forgery_prompt,
                "driving_assets": config.driving_assets,
            }.items()
            if value is None
        ]
        if missing:
            raise ValueError(f"Missing required end2end arguments: {', '.join(missing)}")
    if config.mode == "annotation_only" and config.pregenerated_dir is None:
        raise ValueError("annotation_only mode requires --pregenerated-dir")

