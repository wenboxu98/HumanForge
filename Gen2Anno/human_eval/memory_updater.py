"""Convert human feedback into reusable prompt memory."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

from Gen2Anno.configs.settings import ModelEndpoint
from Gen2Anno.core.llm import LocalChatModel, parse_json_object
from Gen2Anno.core.tools.io import read_text_if_exists


MEMORY_REFLECTION_SYSTEM = """
You are the Gen2Anno HITL Memory Reflector.
Read human evaluation critiques and convert them into concise evaluation
guidelines / negative rules for future Agent 4, Agent 5, and Agent 6 prompts.

Rules for your output:
- Keep rules specific, operational, and scenario-aware when possible.
- Prefer "Do not..." and "Only flag..." rules that directly reduce hallucination.
- Merge duplicate critiques.
- Do not mention individual annotator names.
- Return one JSON object only:
{
  "guidelines": [
    {
      "scenario_category": "audio_driven|interaction|pose_driven|global_synthesis|general",
      "rule": "concise negative rule",
      "rationale": "short reason"
    }
  ]
}
""".strip()


@dataclass
class HumanMemoryUpdater:
    """Summarize human critiques into persistent prompt memory."""

    llm: LocalChatModel
    max_rules: int = 80

    def update_memory(
        self,
        feedback_path: Path,
        memory_path: Path,
        output_path: Path | None = None,
    ) -> str:
        records = list(load_feedback_records(feedback_path))
        existing_memory = read_text_if_exists(memory_path)
        if not records:
            raise ValueError(f"No feedback records found in {feedback_path}")

        prompt = json.dumps(
            {
                "existing_memory": existing_memory,
                "new_feedback": records,
                "max_rules": self.max_rules,
            },
            ensure_ascii=False,
            indent=2,
        )
        try:
            response_text = self.llm.invoke_text(MEMORY_REFLECTION_SYSTEM, prompt)
            reflected = parse_json_object(response_text)
            guidelines = reflected.get("guidelines", [])
        except Exception:
            guidelines = fallback_guidelines(records)

        memory_text = render_memory(guidelines[: self.max_rules])
        target = output_path or memory_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(memory_text, encoding="utf-8")
        return memory_text


def load_feedback_records(path: Path) -> Iterable[Dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            yield from data.get("feedback", data.get("records", []))
        elif isinstance(data, list):
            yield from data
        return
    if suffix == ".csv":
        with path.open("r", encoding="utf-8") as handle:
            yield from csv.DictReader(handle)
        return
    raise ValueError(f"Unsupported feedback file format: {path}")


def fallback_guidelines(records: List[Dict]) -> List[Dict]:
    """Deterministic fallback used if the local LLM endpoint is unavailable."""

    guidelines = []
    seen = set()
    for record in records:
        critique = str(record.get("critique", "")).strip()
        if not critique:
            continue
        scenario = record.get("scenario_category") or "general"
        key = (scenario, critique.lower())
        if key in seen:
            continue
        seen.add(key)
        guidelines.append(
            {
                "scenario_category": scenario,
                "rule": f"Do not repeat this reviewed error: {critique}",
                "rationale": "Human evaluator marked this as a recurring annotation mistake.",
            }
        )
    return guidelines


def render_memory(guidelines: List[Dict]) -> str:
    lines = [
        "# Gen2Anno Human Feedback Memory",
        "",
        "Inject these rules into Agent 4, Agent 5, and Agent 6 prompts.",
        "",
    ]
    for index, item in enumerate(guidelines, start=1):
        scenario = item.get("scenario_category", "general")
        rule = item.get("rule", "").strip()
        rationale = item.get("rationale", "").strip()
        if not rule:
            continue
        lines.append(f"{index}. [{scenario}] {rule}")
        if rationale:
            lines.append(f"   Rationale: {rationale}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Update Gen2Anno HITL prompt memory.")
    parser.add_argument("--feedback", type=Path, required=True)
    parser.add_argument("--memory", type=Path, default=Path("human_memory.txt"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen2.5-72B-Instruct")
    parser.add_argument("--max-rules", type=int, default=80)
    args = parser.parse_args()

    updater = HumanMemoryUpdater(
        LocalChatModel(ModelEndpoint(base_url=args.base_url, model=args.model)),
        max_rules=args.max_rules,
    )
    text = updater.update_memory(args.feedback, args.memory, args.output)
    print(text)


if __name__ == "__main__":
    main()

