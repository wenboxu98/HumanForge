"""Sample generated annotations for human evaluation."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

from Gen2Anno.core.tools.io import read_json, write_json


def iter_annotation_files(batch_dir: Path) -> Iterable[Path]:
    yield from batch_dir.rglob("omni_annotation.json")


def build_sample_manifest(batch_dir: Path, output_path: Path, per_scenario: int, seed: int) -> List[Dict]:
    """Randomly sample N annotations per scenario and write a manifest."""

    random.seed(seed)
    by_scenario: Dict[str, List[Dict]] = defaultdict(list)
    for annotation_path in iter_annotation_files(batch_dir):
        annotation = read_json(annotation_path)
        scenario = annotation.get("scenario_category", "unknown")
        metadata = annotation.get("metadata", {})
        by_scenario[scenario].append(
            {
                "sample_id": annotation_path.parent.name,
                "scenario_category": scenario,
                "annotation_path": str(annotation_path),
                "source_video": metadata.get("source_video", ""),
                "forged_video": metadata.get("forged_video", ""),
                "driving_files": metadata.get("driving_files", []),
            }
        )

    manifest: List[Dict] = []
    for scenario, items in sorted(by_scenario.items()):
        chosen = random.sample(items, min(per_scenario, len(items)))
        manifest.extend(chosen)

    write_json(output_path, {"samples": manifest})
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample Gen2Anno annotations for HITL review.")
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-scenario", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = build_sample_manifest(args.batch_dir, args.output, args.per_scenario, args.seed)
    print(json.dumps({"sample_count": len(manifest), "manifest": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

