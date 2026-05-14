"""Agent 2: Forgery Executor."""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from Gen2Anno.core.agents.base import AgentContext, BaseAgent
from Gen2Anno.core.state import Gen2AnnoState
from Gen2Anno.prompts.generation_prompts import FORGERY_EXECUTOR_SYSTEM


class ForgeryExecutorAgent(BaseAgent):
    """Plan and optionally execute local video generation backends."""

    node_name = "agent2_forgery_executor"

    def __init__(
        self,
        context: AgentContext,
        generation_backend: str = "dry_run",
        tool_config: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(context)
        self.generation_backend = generation_backend
        self.tool_config = tool_config or {}

    def run(self, state: Gen2AnnoState) -> Gen2AnnoState:
        generation_id = state.get("run_id") or str(uuid.uuid4())
        requested_fake = Path(state.get("fake_video_path") or self.output_dir / "fake_video.mp4")
        prompt_payload = {
            "source_description": state.get("source_description", {}),
            "user_forgery_prompt": state.get("forgery_prompt", ""),
            "driving_assets": state.get("driving_assets", []),
            "generation_backend": self.generation_backend,
            "expected_output": str(requested_fake),
        }
        plan = self.context.llm.invoke_json(
            FORGERY_EXECUTOR_SYSTEM,
            json.dumps(prompt_payload, ensure_ascii=False, indent=2),
        )

        tool_calls = list(plan.get("tool_calls", []))
        if self.generation_backend != "dry_run":
            tool_calls.append(self._run_local_backend(prompt_payload, requested_fake))
        else:
            tool_calls.append(
                {
                    "tool": "dry_run",
                    "args": {"expected_output": str(requested_fake)},
                    "status": "skipped",
                    "note": "No fake video generated. Configure a local backend for end2end generation.",
                }
            )

        provenance = {
            "generation_id": generation_id,
            "source_video": state.get("real_video_path", ""),
            "forged_video": str(requested_fake),
            "user_forgery_prompt": state.get("forgery_prompt", ""),
            "generation_backend": self.generation_backend,
            "generation_prompts": plan.get("generation_prompts", []),
            "driving_assets": state.get("driving_assets", []),
            "tool_calls": tool_calls,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        state["fake_video_path"] = str(requested_fake)
        state["provenance"] = provenance
        path = self.checkpoint("provenance.json", provenance)
        state["provenance_path"] = str(path)
        return state

    def _run_local_backend(self, payload: Dict, output_path: Path) -> Dict:
        """Execute a configured local generation script.

        The script contract is intentionally simple:
        `python script.py --request generation_request.json --output fake_video.mp4`.
        This lets Diff2Lip, LTX-Video, or another local system be wrapped
        without changing the Gen2Anno graph.
        """

        script = self.tool_config.get("script")
        if not script:
            return {
                "tool": self.generation_backend,
                "args": {},
                "status": "failed",
                "error": "generation_backend is not dry_run but no script is configured.",
            }
        request_path = self.checkpoint("generation_request.json", payload)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            "python",
            script,
            "--request",
            str(request_path),
            "--output",
            str(output_path),
        ]
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        return {
            "tool": self.generation_backend,
            "args": {"command": command},
            "status": "completed" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "stdout": completed.stdout[-4000:],
            "stderr": completed.stderr[-4000:],
        }

