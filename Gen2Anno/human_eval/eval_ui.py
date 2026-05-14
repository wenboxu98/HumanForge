"""Streamlit UI for human evaluation of Gen2Anno annotations."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import streamlit as st

from Gen2Anno.core.tools.io import read_json


def _append_jsonl(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_samples(manifest_path: Path) -> List[Dict]:
    data = read_json(manifest_path)
    return list(data.get("samples", []))


def _show_asset(path: str) -> None:
    suffix = Path(path).suffix.lower()
    st.caption(path)
    if suffix in {".mp4", ".mov", ".webm", ".avi", ".mkv"}:
        st.video(path)
    elif suffix in {".wav", ".mp3", ".flac", ".m4a", ".ogg"}:
        st.audio(path)
    elif suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        st.image(path)
    else:
        st.code(path)


def main() -> None:
    st.set_page_config(page_title="Gen2Anno Human Evaluation", layout="wide")
    st.title("Gen2Anno Human Evaluation")

    manifest = Path(st.sidebar.text_input("Sample manifest", "human_eval_manifest.json"))
    feedback_path = Path(st.sidebar.text_input("Feedback JSONL", "human_feedback.jsonl"))
    if not manifest.exists():
        st.warning("Sample manifest not found.")
        return

    samples = _load_samples(manifest)
    if not samples:
        st.warning("Manifest contains no samples.")
        return

    index = st.sidebar.number_input("Sample index", min_value=0, max_value=len(samples) - 1, value=0)
    sample = samples[int(index)]
    annotation = read_json(sample["annotation_path"])
    chain = (
        annotation.get("downstream_tasks", {})
        .get("explainable_reasoning", {})
        .get("contrastive_reasoning_chain", [])
    )

    st.subheader(f"{sample.get('sample_id')} / {sample.get('scenario_category')}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Real Video**")
        if sample.get("source_video"):
            st.video(sample["source_video"])
    with right:
        st.markdown("**Fake Video**")
        if sample.get("forged_video"):
            st.video(sample["forged_video"])

    with st.expander("Driving Assets", expanded=False):
        for asset in sample.get("driving_files", []):
            _show_asset(asset)

    st.markdown("**Contrastive Reasoning Chain**")
    st.json(chain)

    st.markdown("**Human Scores**")
    c1, c2, c3 = st.columns(3)
    with c1:
        hallucination_rate = st.slider("Hallucination_Rate", 1, 5, 3)
    with c2:
        physics_accuracy = st.slider("Physics_Accuracy", 1, 5, 3)
    with c3:
        contrastive_grounding = st.slider("Contrastive_Grounding", 1, 5, 3)

    critique = st.text_area(
        "Textual Critique",
        placeholder="Example: The agent confused perspective scaling with anatomical distortion.",
        height=140,
    )

    if st.button("Submit Evaluation", type="primary"):
        row = {
            "sample_id": sample.get("sample_id", ""),
            "video_id": annotation.get("video_id", ""),
            "scenario_category": annotation.get("scenario_category", sample.get("scenario_category", "")),
            "hallucination_rate": hallucination_rate,
            "physics_accuracy": physics_accuracy,
            "contrastive_grounding": contrastive_grounding,
            "critique": critique,
            "annotation_path": sample.get("annotation_path", ""),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _append_jsonl(feedback_path, row)
        st.success(f"Saved to {feedback_path}")


if __name__ == "__main__":
    main()

