"""Lightweight media discovery helpers.

The analysis agents operate on paths and can be backed by richer frame/audio
extractors later. These helpers keep path classification deterministic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from Gen2Anno.core.state import DrivingAsset


AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
POSE_EXTS = {".json", ".bvh", ".npy", ".npz", ".pkl"}
TEXT_EXTS = {".txt", ".md", ".jsonl"}


def classify_asset(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in AUDIO_EXTS:
        return "audio"
    if suffix in IMAGE_EXTS:
        return "image"
    if suffix in VIDEO_EXTS:
        return "video"
    if suffix in POSE_EXTS:
        return "pose"
    if suffix in TEXT_EXTS:
        return "text"
    return "other"


def discover_driving_assets(asset_dir: str | Path | None) -> List[DrivingAsset]:
    if asset_dir is None:
        return []
    root = Path(asset_dir)
    if not root.exists():
        return []
    assets: List[DrivingAsset] = []
    for index, path in enumerate(sorted(item for item in root.rglob("*") if item.is_file())):
        assets.append(
            {
                "asset_id": f"asset_{index:04d}",
                "kind": classify_asset(path),  # type: ignore[typeddict-item]
                "path": str(path),
                "description": "",
                "metadata": {},
            }
        )
    return assets


def safe_video_metadata(path: str | Path | None) -> Dict:
    """Return minimal metadata without requiring OpenCV at import time."""

    if path is None:
        return {}
    resolved = Path(path)
    return {
        "path": str(resolved),
        "exists": resolved.exists(),
        "suffix": resolved.suffix.lower(),
    }

