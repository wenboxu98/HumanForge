"""Command-line entry point for Gen2Anno."""

from __future__ import annotations

import json
from pathlib import Path

from Gen2Anno.configs.settings import load_runtime_config, validate_runtime_config
from Gen2Anno.workflows.graph_builder import run_gen2anno


def main() -> None:
    config = load_runtime_config()
    validate_runtime_config(config)
    final_state = run_gen2anno(config)
    annotation_path = Path(config.output_dir) / "omni_annotation.json"
    print(
        json.dumps(
            {
                "run_id": final_state.get("run_id"),
                "video_id": final_state.get("video_id"),
                "mode": final_state.get("mode"),
                "scenario_category": final_state.get("omni_annotation", {}).get(
                    "scenario_category"
                ),
                "annotation_path": str(annotation_path),
                "errors": final_state.get("errors", []),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

