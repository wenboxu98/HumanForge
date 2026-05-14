"""Shared agent utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from Gen2Anno.core.llm import LocalChatModel, LocalVisionChatModel
from Gen2Anno.core.state import Gen2AnnoState
from Gen2Anno.core.tools.io import ensure_dir, write_json


@dataclass
class AgentContext:
    """Runtime services shared by all graph agents."""

    llm: LocalChatModel
    mllm: LocalVisionChatModel
    output_dir: Path


class BaseAgent:
    """Base class with checkpoint and status helpers."""

    node_name = "base_agent"

    def __init__(self, context: AgentContext) -> None:
        self.context = context

    @property
    def output_dir(self) -> Path:
        return ensure_dir(self.context.output_dir)

    def mark_completed(self, state: Gen2AnnoState) -> None:
        completed = list(state.get("completed_nodes", []))
        completed.append(self.node_name)
        state["completed_nodes"] = completed

    def mark_error(self, state: Gen2AnnoState, exc: Exception) -> None:
        errors = list(state.get("errors", []))
        errors.append({"node": self.node_name, "message": str(exc), "details": {}})
        state["errors"] = errors

    def checkpoint(self, filename: str, data: Dict[str, Any]) -> Path:
        return write_json(self.output_dir / filename, data)

    def safe_run(self, state: Gen2AnnoState) -> Gen2AnnoState:
        try:
            updated = self.run(state)
            self.mark_completed(updated)
            return updated
        except Exception as exc:
            self.mark_error(state, exc)
            raise

    def run(self, state: Gen2AnnoState) -> Gen2AnnoState:
        raise NotImplementedError

