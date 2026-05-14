"""Prompt helpers shared by agents."""

from __future__ import annotations


STRICT_JSON_INSTRUCTION = """
Return one valid JSON object only. Do not include markdown fences, comments, or
extra explanatory text outside the JSON.
""".strip()


def human_memory_section(human_memory: str | None) -> str:
    if not human_memory:
        return "No human feedback memory is available yet."
    return (
        "Human feedback memory from previous review rounds:\n"
        f"{human_memory.strip()}\n"
        "Apply these negative rules conservatively. They reduce repeated false positives."
    )

