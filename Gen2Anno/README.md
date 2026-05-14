# Gen2Anno

Gen2Anno is a LangGraph/LangChain multi-agent framework for Generation-to-Annotation: it can optionally generate a forged video from a real source video, then produce contrastive structured annotations by comparing expected state against actual forged-video artifacts.

The implementation is designed for local open-source models served by vLLM. No commercial API is required.

## Directory Layout

```text
Gen2Anno/
├── configs/
├── core/
│   ├── state.py
│   ├── agents/
│   └── tools/
├── prompts/
├── workflows/
├── human_eval/
├── main.py
└── requirements.txt
```

## Local Model Setup

For a 4-card A5880 environment, start separate local endpoints for LLM and MLLM if memory allows:

```bash
vllm serve Qwen/Qwen2.5-72B-Instruct \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 \
  --port 8000

vllm serve Qwen/Qwen2.5-VL-72B-Instruct \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 \
  --port 8001
```

If the two 72B services cannot fit at the same time, run the same OpenAI-compatible endpoint sequentially or swap `configs/a5880_local.yaml` to smaller local models, such as a 32B/14B instruction model for LLM routing and a smaller VL model for video/image analysis.

## Install

Run from `/data2/xuwb/HumanForge`:

```bash
python -m venv .venv-gen2anno
source .venv-gen2anno/bin/activate
pip install -r Gen2Anno/requirements.txt
```

## Mode B: Annotation Only

Expected input directory:

```text
pregenerated_case/
├── fake_video.mp4
├── source_description.json
└── provenance.json
```

`provenance.json` should include at least:

```json
{
  "source_video": "/path/to/real_video.mp4",
  "forged_video": "/path/to/fake_video.mp4",
  "driving_assets": [{"kind": "audio", "path": "/path/to/driving.wav"}]
}
```

Run:

```bash
python -m Gen2Anno.main \
  --config Gen2Anno/configs/a5880_local.yaml \
  --mode annotation_only \
  --pregenerated-dir /path/to/pregenerated_case \
  --output-dir outputs/case_001 \
  --scenario audio_driven \
  --human-memory human_memory.txt
```

Output:

```text
outputs/case_001/
├── director_plan.json
├── reference_*.json
├── inspection_*.json
└── omni_annotation.json
```

## Mode A: End-to-End

Run:

```bash
python -m Gen2Anno.main \
  --config Gen2Anno/configs/a5880_local.yaml \
  --mode end2end \
  --real-video /path/to/real_video.mp4 \
  --forgery-prompt /path/to/forgery_prompt.txt \
  --driving-assets /path/to/driving_assets \
  --output-dir outputs/case_001 \
  --scenario interaction
```

By default, `generation_backend: dry_run` writes `source_description.json` and `provenance.json` but does not create `fake_video.mp4`. To enable real generation, wrap your local Diff2Lip/LTX-Video script with this contract:

```bash
python your_backend.py --request generation_request.json --output fake_video.mp4
```

Then set in YAML:

```yaml
runtime:
  generation_backend: "diff2lip"
  generation_tool_config:
    script: "/path/to/your_backend.py"
```

## HITL Iteration

Sample N annotations per scenario:

```bash
python -m Gen2Anno.human_eval.sampler \
  --batch-dir outputs/batch_001 \
  --output human_eval_manifest.json \
  --per-scenario 10
```

Launch UI:

```bash
streamlit run Gen2Anno/human_eval/eval_ui.py
```

Update memory:

```bash
python -m Gen2Anno.human_eval.memory_updater \
  --feedback human_feedback.jsonl \
  --memory human_memory.txt \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen2.5-72B-Instruct
```

The next graph run reads `human_memory.txt` and injects it into Agent 4, Agent 5, and Agent 6.

## Extension Points

- Replace base models by editing `configs/a5880_local.yaml`.
- Add a new scenario by extending `ScenarioCategory`, Director prompt values, and route maps in `workflows/graph_builder.py`.
- Add a new Agent 4/5 expert by adding a prompt builder, agent node mapping, and Director routing name.
- Replace `LocalVisionChatModel.invoke_multimodal_json()` if your vLLM MLLM endpoint accepts direct video/image message payloads instead of path-based prompts.

## Remaining Work

- Implement robust frame/audio extraction tools for MLLM evidence windows.
- Add schema validation with Pydantic or JSON Schema before saving `omni_annotation.json`.
- Connect real generation backends and enforce produced-video existence before Agent 5.
- Add batch runner and retry/checkpoint recovery for large-scale runs.
- Add unit tests with mocked local LLM responses and integration tests against one small vLLM model.

