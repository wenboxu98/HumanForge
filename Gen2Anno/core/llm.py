"""Local OpenAI-compatible LLM/MLLM clients.

The default deployment target is vLLM serving local open-source models, for
example:

    vllm serve Qwen/Qwen2.5-72B-Instruct --tensor-parallel-size 4 --port 8000
    vllm serve Qwen/Qwen2.5-VL-72B-Instruct --tensor-parallel-size 4 --port 8001

No commercial API is required. The client only assumes the server exposes the
OpenAI chat-completions protocol.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from langchain_openai import ChatOpenAI
from openai import OpenAI

from Gen2Anno.configs.settings import ModelEndpoint


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
REPAIR_MAX_TOKENS = 1024
REPAIR_ORIGINAL_PROMPT_CHARS = 2500
REPAIR_RAW_OUTPUT_CHARS = 5000
REPAIR_ERROR_CHARS = 1000
JSON_FORMATTER_SYSTEM_PROMPT = """
You are a strict JSON formatter.
Your only task is to convert a previous model response into exactly one valid JSON object.
Do not solve the original task again.
Do not analyze images, videos, or prompts.
Do not include markdown fences, comments, explanations, or chain-of-thought.
Preserve claims, timestamps, uncertainty, caveats, and field names from the raw response when possible.
If information is missing, use empty strings, empty arrays, or "unknown".
Return only JSON.
""".strip()


def build_json_repair_prompt(original_prompt: str, raw_output: str, error: str) -> str:
    compact_original = _compact_for_repair(original_prompt, REPAIR_ORIGINAL_PROMPT_CHARS)
    compact_output = _compact_for_repair(THINK_RE.sub("", raw_output), REPAIR_RAW_OUTPUT_CHARS)
    compact_error = _compact_for_repair(error, REPAIR_ERROR_CHARS)
    return f"""The previous response could not be parsed as one valid JSON object.

Parse error:
{compact_error}

Original task input excerpt:
{compact_original}

Previous model output excerpt:
{compact_output}

Return only one corrected JSON object. The first character must be {{ and the last character must be }}.
Do not include markdown fences, explanations, comments, or chain-of-thought.
""".strip()


def _compact_for_repair(text: str, max_chars: int) -> str:
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    head_chars = max_chars // 2
    tail_chars = max_chars - head_chars
    return (
        text[:head_chars].rstrip()
        + "\n... [truncated for JSON repair] ...\n"
        + text[-tail_chars:].lstrip()
    )


def _repair_max_tokens(configured_max_tokens: int | None) -> int:
    if configured_max_tokens is None or configured_max_tokens <= 0:
        return REPAIR_MAX_TOKENS
    return max(128, min(configured_max_tokens, REPAIR_MAX_TOKENS))


def _fallback_json_from_raw(
    raw_output: str, initial_error: Exception | str, repaired_output: str = "", repair_error: Exception | str = ""
) -> Dict[str, Any]:
    """Return a conservative JSON object when formatter repair still fails.

    This is intentionally domain-agnostic. It preserves the unstructured model
    response without inferring artifact categories or sample-specific claims.
    Downstream agents can treat this as low-confidence evidence or request review.
    """

    raw = _compact_for_repair(THINK_RE.sub("", raw_output), REPAIR_RAW_OUTPUT_CHARS)
    repaired = _compact_for_repair(
        THINK_RE.sub("", repaired_output), REPAIR_RAW_OUTPUT_CHARS
    )
    errors = [f"initial_parse_error: {initial_error}"]
    if repair_error:
        errors.append(f"repair_parse_error: {repair_error}")
    return {
        "status": "format_error",
        "raw_response": raw,
        "repaired_response": repaired,
        "parse_error": _compact_for_repair("; ".join(errors), REPAIR_ERROR_CHARS),
        "observations": [
            {
                "timestamp": "unknown",
                "spatial_description": "unknown",
                "claim": "",
                "evidence_source": "model_raw_response",
                "note": (
                    "The model returned non-JSON text. The unstructured output is "
                    "preserved in raw_response for low-confidence review."
                ),
            }
        ],
        "anomaly_candidates": [],
        "negative_constraints": [],
        "confidence": 0.0,
    }


@dataclass
class LocalChatModel:
    """Thin wrapper around a local OpenAI-compatible chat endpoint."""

    endpoint: ModelEndpoint

    def as_langchain(
        self, max_tokens: int | None = None, temperature: float | None = None
    ) -> ChatOpenAI:
        return ChatOpenAI(
            base_url=self.endpoint.base_url,
            api_key=self.endpoint.api_key,
            model=self.endpoint.model,
            temperature=temperature if temperature is not None else self.endpoint.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.endpoint.max_tokens,
        )

    def invoke_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        messages = [
            ("system", system_prompt),
            ("human", user_prompt),
        ]
        response = self.as_langchain(max_tokens=max_tokens, temperature=temperature).invoke(messages)
        content = getattr(response, "content", response)
        if isinstance(content, list):
            return "\n".join(str(item) for item in content)
        return str(content)

    def invoke_json(
        self, system_prompt: str, user_prompt: str, repair_attempts: int = 1
    ) -> Dict[str, Any]:
        text = self.invoke_text(system_prompt, user_prompt)
        try:
            return parse_json_object(text)
        except Exception as first_error:
            if repair_attempts <= 0:
                raise
            repair_prompt = build_json_repair_prompt(user_prompt, text, str(first_error))
            repaired = self.invoke_text(
                JSON_FORMATTER_SYSTEM_PROMPT,
                repair_prompt,
                max_tokens=_repair_max_tokens(self.endpoint.max_tokens),
                temperature=0,
            )
            try:
                return parse_json_object(repaired)
            except Exception as repair_error:
                return _fallback_json_from_raw(text, first_error, repaired, repair_error)


@dataclass
class LocalVisionChatModel(LocalChatModel):
    """OpenAI-compatible MLLM wrapper with optional local file references.

    Many local vLLM MLLM deployments accept image/video references through
    model-specific message schemas. To keep this framework backend-agnostic,
    the default implementation passes media paths in text. Replace this class
    or override `invoke_multimodal_json` when your vLLM server supports direct
    video/image payloads.
    """

    def invoke_multimodal_json(
        self,
        system_prompt: str,
        user_prompt: str,
        media_paths: Optional[Iterable[str | Path]] = None,
    ) -> Dict[str, Any]:
        content: List[Dict[str, Any]] = []
        for path in media_paths or []:
            item = _media_content_item(path)
            if item is not None:
                content.append(item)
        content.append({"type": "text", "text": user_prompt})

        client = OpenAI(api_key=self.endpoint.api_key, base_url=self.endpoint.base_url)
        response = client.chat.completions.create(
            model=self.endpoint.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            temperature=self.endpoint.temperature,
            max_tokens=self.endpoint.max_tokens,
            extra_body={"mm_processor_kwargs": {"fps": 1, "do_sample_frames": True}},
        )
        text = response.choices[0].message.content or ""
        try:
            return parse_json_object(text)
        except Exception as first_error:
            repair_prompt = build_json_repair_prompt(user_prompt, text, str(first_error))
            repaired = client.chat.completions.create(
                model=self.endpoint.model,
                messages=[
                    {"role": "system", "content": JSON_FORMATTER_SYSTEM_PROMPT},
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=0,
                max_tokens=_repair_max_tokens(self.endpoint.max_tokens),
            )
            repaired_text = repaired.choices[0].message.content or ""
            try:
                return parse_json_object(repaired_text)
            except Exception as repair_error:
                return _fallback_json_from_raw(text, first_error, repaired_text, repair_error)


def _media_content_item(path: str | Path) -> Optional[Dict[str, Any]]:
    raw = str(path)
    if not raw:
        return None
    suffix = Path(raw).suffix.lower()
    if raw.startswith(("http://", "https://", "file://")):
        url = raw
    else:
        url = Path(raw).resolve().as_uri()
    if suffix in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        return {"type": "video_url", "video_url": {"url": url}}
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        return {"type": "image_url", "image_url": {"url": url}}
    return None


def parse_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from an LLM response with markdown fences tolerated."""

    stripped = THINK_RE.sub("", text).strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        value = _decode_json_object_from_text(stripped)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from LLM response.")
    return value


def _decode_json_object_from_text(text: str) -> Dict[str, Any]:
    """Decode the most plausible JSON object embedded in text.

    Thinking models often emit prose, schema examples, and then a final answer.
    Collect all complete JSON objects and prefer the last one, because the final
    answer usually appears after analysis or schema restatement.
    """

    decoder = json.JSONDecoder()
    candidates = []
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            candidates.append((start, end, value))
    if candidates:
        return candidates[-1][2]
    raise ValueError(f"LLM response did not contain a valid JSON object: {text[:500]}")

