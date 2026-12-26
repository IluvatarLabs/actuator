# Python SDK, HTTP API & Automation

Every capability in the CLI and Desktop App is available through the Python SDK, the local FastAPI + SSE server, and JSON CLI outputs for CI pipelines and coding agents.

## 1. Python SDK (`actuator.train`, `actuator.run`, ...)

Install `actuator-train` (with `[cuda]` or `[mlx]`) and import `actuator`. The SDK invokes the same recipe builder, training loop, and Verdict pipeline as the CLI:

```python
import actuator

# Train from local data or a Hugging Face dataset
run = actuator.train(
    data="my-data.jsonl",
    model="Qwen/Qwen3-4B",
    preset="balanced",        # "fast" | "balanced" | "best" | "low-memory"
    eval_mode="fast",         # "fast" | "strict" | "judge:<model>" | "none"
    # engine="unsloth",       # optional; defaults to actuator on CUDA, mlx on Mac
    # preserve_kl=0.05,       # optional KL anchor (NVIDIA GPU; unsupported on mlx)
    # agem=True,              # opt-in A-GEM projection (single-GPU CUDA; needs preserve_kl or adaptive_kl)
    out="runs/support-bot",
    overwrite=True,
)

# Read the structured Before/After Verdict
print(run.verdict.status)     # "improved" | "held" | "inconclusive" | "regressed" | "generation_warning" | "not_evaluated"
print(run.verdict.summary)
print(run.verdict.samples)    # held-out prompts, base/trained replies, and references

# Chat programmatically
reply = run.chat("What is your return policy?")
print(reply)

# Export to GGUF (and optionally Ollama)
export = run.export(
    gguf="q4_k_m",
    imatrix=True,
    # ollama="support-bot",
    out="runs/support-bot-gguf",
)
print(export.files)
```

### Recipes, Evaluation, Merge & Abliterate

```python
import actuator

# Run any catalog or custom YAML recipe
run = actuator.run("recipes/catalog/sft/qwen3-4b-qlora.yaml")

# Evaluate a run folder, LoRA adapter, or merged checkpoint against a base model
verdict = actuator.evaluate(
    model="runs/support-bot",
    against="Qwen/Qwen3-4B",
    data="heldout.jsonl",
)

# Merge ([merge] extra) or remove refusals (--with-heretic for heretic engine)
merged = actuator.merge("examples/merge/merge-slerp-qwen3-8b.yaml", out="runs/merged")
ablit = actuator.abliterate("Qwen/Qwen3-8B", out="runs/abliterated")
```

### Compression & Multi-Stage Pipelines

Compression exports, 16-bit transforms, and linear pipelines are exported directly from `actuator` with zero `torch` import at load time:

```python
import actuator

# Dynamic GGUF sized to an 8 GB VRAM + 8192-token q8_0 KV budget
gguf = actuator.export(
    "Qwen/Qwen3-8B",
    out="runs/qwen3-8b-8gb",
    gguf=True,
    target_vram="8GB",
    context=8192,
    kv_quant="q8_0",
    imatrix=True,
    calibration_mode="assistant-dense",
    calibration_data="cal.jsonl",
    eval_data="eval.jsonl",
)

# vLLM compressed-tensors (AutoRound, GPTQ, AWQ, SpinQuant, SmoothQuant, QuIP)
vllm_out = actuator.export(
    "Qwen/Qwen3-8B",
    out="runs/qwen3-8b-vllm",
    vllm="W4A16",
    pre_transform="none",       # "none" | "spinquant" | "smoothquant" | "awq" | "quip"
    algorithm="autoround",      # "rtn" | "gptq" | "autoround"
    calibration_mode="assistant-dense",
    calibration_data="cal.jsonl",
)

# Apple Silicon MLX (convert, dynamic-quant, gptq, dwq, awq)
mlx_out = actuator.export(
    "Qwen/Qwen3-4B",
    out="runs/qwen3-4b-dwq",
    mlx=True,
    mlx_method="dwq",           # "convert" | "dynamic-quant" | "gptq" | "dwq" | "awq"
    q_bits=4,
    q_mode="affine",            # "affine" | "mxfp4" | "nvfp4" | "mxfp8"
    quant_predicate="mixed_4_6",
    dwq_cache_targets=True,
    calibration_data="cal.jsonl",
)

# 16-bit SpinQuant rotation and REAP MoE expert pruning
rotated = actuator.compress_rotate("Qwen/Qwen3-8B", out="runs/qwen3-8b-rot", rotations=("r1", "r2"))
pruned = actuator.compress_prune(
    "ibm-granite/granite-3.1-1b-a400m-instruct",
    out="runs/granite-pruned",
    method="reap",
    keep_ratio=0.75,
    calibration_data="cal.jsonl",
)

# Pure-GGUF structural compression (zero PyTorch; mandatory KLD gate on prune/slice)
pruned_gguf = actuator.compress(
    "runs/moe-f16.gguf",
    out="runs/moe-pruned",
    prune_experts=28,           # or slice_mlp=2944, or trim_vocab=32768 (on quantized GGUF)
    imatrix="runs/imatrix.gguf",
    max_kld=0.05,
)  # alias: actuator.compress_gguf(...)

# Training-free EoRA recovery on a dense compressed-tensors checkpoint
recovered = actuator.compress_recover(
    "runs/qwen3-8b-vllm",
    against="Qwen/Qwen3-8B",
    out="runs/qwen3-8b-eora",
    rank=64,
    calibration_data="cal.jsonl",
)

# Dense-to-hybrid Gated DeltaNet conversion (4x smaller KV cache)
plan = actuator.convert(
    "Qwen/Qwen3-1.7B",
    out="runs/qwen3-1.7b-hybrid",
    preset="standard",          # "standard" | "thorough"
    full_attn_ratio=0.25,       # or explicit full_attn_layers=(3, 7, 11, 15, 19, 23, 27)
    dry_run=True,
)
converted = actuator.convert(
    "Qwen/Qwen3-1.7B",
    out="runs/qwen3-1.7b-hybrid",
    preset="standard",
    eval_data="eval.jsonl",
)

# Pre-load compatibility check (zero-torch, before downloads)
# (a catalog id, a recipe path or dict, a list of block names, or format="gguf" with its options)
compat = actuator.check_compatibility("compress/local-agent-8gb")
for finding in compat.findings:
    print(finding.state, finding.message, finding.remedy)

# Run, dry-run, or resume a linear PipelineRecipe
result = actuator.run_pipeline(
    "compress/local-agent-8gb",
    out="runs/qwen3-8b-pipeline",
    model="Qwen/Qwen3-8B",
    calibration_data="cal.jsonl",
    eval_data="eval.jsonl",
    dry_run=False,
    resume=False,
)
```

`actuator.export(...)` and `RunResult.export(...)` also accept `max_kld`, `alloc_mode`, `allocation`, `cpu_moe`, `calibration_mix`, `prune_experts`, `trim_vocab`, `allow_unverified`, `allow_custom_runtime`, `no_nextn`, `mtp`, `block_size`, `q_group_size`, and `target_bpw`. See [Modular Compression & Quantization](compress.md) for flag details.

### Agent Harnesses from Python

Pass `harness`, `harness_opt`, and `coopt` to `actuator.train()`, or run a catalog recipe with `actuator.run()`. Containerized agent runs require **Linux with Docker Engine 28.0 or newer**. They are refused cleanly on macOS and Windows, while regular `actuator.train()` and Mac MLX are unaffected:

```python
import actuator

run = actuator.train(
    data="harbor:harness-hub/termgrade-train-harbor",
    model="Qwen/Qwen3-4B",
    harness="pi",                          # "pi" | "opencode" | "hermes" | "codex"
    harness_opt="gepa",                    # "gepa" | "skillopt"
    reflection_model="claude-sonnet-5-5",
    # coopt="alternating",                 # optimize both with matched-budget comparison arm
    out="runs/pi-harness",
)
print(run.verdict.summary)

run = actuator.run("harness/harness-only-skillopt")
run.export(bundle=True, out="shipped")     # adapter + harness patch + verdict + checksums

# Evaluate a run folder, bundle, adapter, or harness patch in a harness
verdict = actuator.evaluate(
    "runs/pi-harness",
    data="harbor:harness-hub/termgrade-train-harbor",
    harness="pi",
    against="Qwen/Qwen3-4B",
    out="runs/judged",
    # reasoning_effort="off",              # default: recorded trained_reasoning
    # effort_frontier="full",              # optional low/high effort comparison
)
print(verdict.status, verdict.summary)

# Combine adapters trained in different harnesses
actuator.merge(
    mode="super_adapter",
    adapters=["runs/pi/export-adapter", "runs/opencode/export-adapter"],
    out="runs/both",
)

# Offline traces, single-turn trace repair, SkillOpt-Sleep, and group judging
from actuator.harness.skillopt_sleep import SkillOptSleepConfig
from actuator.harness.trace_repair import TraceRepairConfig

traces = actuator.load_traces("runs/proxy/traces.sqlite")
repaired = actuator.repair_traces(
    traces,
    "runs/repaired.jsonl",
    config=TraceRepairConfig(require_weight_eligible=True),
)
sleep_out = actuator.run_skillopt_sleep(
    traces=traces,
    surface=surface,
    split=split,
    out_dir="runs/sleep",
    config=SkillOptSleepConfig(proposal_only=True),
)
group_reward = actuator.group_judge_reward("judge:group:claude-sonnet-5-5")
```

`actuator.evaluate(..., harness=NAME)` runs the same `judge_in_harness` path as `actuator eval --harness`:
- Resolves run folders, delivery bundles (`bundle_manifest.json`), adapters, and harness patches.
- Starts vLLM with the adapter on Linux + NVIDIA, or connects to an existing `llm_url`.
- Supports `k_attempts` (default `3`), `reasoning_effort` (`off`, `on`, `low`, `medium`, `high`, `xhigh`), `effort_frontier="full"`, `harness_patch`, `strict_gate=True`, and clean `SIGTERM` cancellation.
- Pass `base_rollouts` and `candidate_rollouts` (plus optional `effort_frontier_arms`) to score pre-collected rollouts without starting containers.

See the [Agent Harnesses guide](harness.md) for full details.

## 2. Local FastAPI + SSE Server (`actuator serve`)

Drive Actuator from any language over HTTP and Server-Sent Events:

```bash
actuator serve --host 127.0.0.1 --port 8765
```

Key endpoints (OpenAPI schema in [docs/api/job-api-v0.yaml](api/job-api-v0.yaml)):

- `POST /v0/train/preview`: Recipe, memory-fit, and compatibility preview without training.
- `POST /v0/validate`: Validate a recipe or multi-stage pipeline in-process.
- `POST /v0/uploads`: Multipart file upload (JSONL, CSV, Parquet, PDF, DOCX).
- `POST /v0/jobs`: Launch an isolated training, pipeline (`pipeline`), transform (`compress-rotate`, `compress-prune`, `compress-recover`), export, or eval job.
- `GET /v0/events` & `GET /v0/jobs/{id}/stream`: Live SSE stream of metrics, logs, and status.
- `GET /v0/jobs/{id}/documents` & `GET /v0/jobs/{id}/explain`: Digest-verified receipts (`quantized.json`, pipeline receipts) and Verdict JSON.
- `GET /v0/jobs/{id}/quality`: Digest-verified GGUF comparison metrics (`kld_mean`, `delta_ppl`, `top_token_agreement`, `fit`, `vocab_trimmed`, `long_context_recall`, `agent_verdict`).
- `GET /v0/jobs/{id}/artifact`: Download a finished export as a single GGUF file or a streamed `.zip` (no `Range` requests).
- `POST /v0/jobs/{id}/artifact/ticket`: Single-use 60-second download link so browser downloads never put the bearer key in a URL.
- `GET /v0/settings` & `POST /v0/settings`: Read or update server settings (`offline`, `models_folder`, `runs_folder`, `allow_abliteration`, `allow_vocab_trim`).
- `POST /v0/chat/stream` & `POST /v0/chat/compare/stream`: Streaming SSE chat and side-by-side Compare Chat.
- `POST /v0/addons/{name}/install`: Install add-ons (Training Engine, Model Merging, Refusal Removal, vLLM Quantization, vLLM, ...) with SSE progress.
- `GET /v0/doctor`: Hardware, VRAM, and installed extras report.

## 3. Scripts, CI Gates & Exit Codes

`actuator explain`, `doctor`, `chat`, `eval`, `validate`, `recipes list`, and `train --dry-run` support `--json`. `explain --json` includes `export`, pairwise `judge`, and optional control records (`control_summary`, `interventions`). `validate --json` returns `ok`, `valid`, `errors`, `warnings`, `summary`, and `refused` (matching `POST /v0/validate`).

| Exit code | Meaning |
| --- | --- |
| `0` | Success (with `--strict-gate`, Verdict passed) |
| `2` | Pre-run refusal (invalid recipe or inputs) or `--strict-gate` block (regression or failed generation checks) |
| `3` | Unexpected runtime crash (traceback printed) |
| `4` | `actuator search` finished with an indeterminate result |

Example CI check:

```bash
actuator train data/support.jsonl \
  --model Qwen/Qwen3-4B \
  --eval strict \
  --strict-gate \
  --out runs/ci-candidate

actuator explain runs/ci-candidate --json > verdict.json
```

## 4. Machine-Readable Reference (`actuator agent-docs`)

Print a compact reference of Actuator commands, recipe fields, and SDK calls for Claude Code, Codex, Cursor, or other coding agents:

```bash
actuator agent-docs
```

Agents that load skills can start from [SKILL.md](../SKILL.md) at the repository root, which covers install, preflight, training, verdicts, resume, and export with JSON schemas and exit codes.

## 5. Compressed KV Cache (`CompressedKVCache`, `--kv-cache`)

For long local generations, Actuator provides an opt-in compressed KV cache (`int4` or `int3`, off by default with zero overhead).

How it works:
- Keeps the first 4 sink tokens and newest 64 tail tokens in native precision.
- Centers and diagonally whitens full-attention keys and values per channel, rotates them with a per-layer Walsh-Hadamard transform, and bit-packs them per token.
- Leaves sliding-window and linear-attention layers in native caches on hybrid or multimodal decoders (encoder-decoder and cross-attention models are refused cleanly).
- Uses fused Triton Split-K kernels for single-token decode on CUDA; falls back cleanly to PyTorch dequantization on CPU, Apple Silicon MPS, masked/batched passes, non-power-of-two head dimensions, or layers with sliding-window, logit-softcap, learned-sink, or position-bias modifiers.

| Mode | Full-Attention KV Memory | Trade-off |
| --- | --- | --- |
| Unset *(default)* | `1.0x` (BF16/FP16) | Fastest decode and exact precision; highest memory use on long contexts |
| `int4` | `~3.8x` smaller | Near-lossless long-context recall across dense GQA models; modest decode overhead on CUDA |
| `int3` | `~5.0x` smaller | Maximum context length (3-bit packing with Gaussian RMS clipping); slightly higher noise and unpack cost |

```bash
# CLI chat with compressed KV cache
actuator chat runs/support-bot --kv-cache int4
actuator chat runs/support-bot --compare --kv-cache int3
```

```python
import actuator

# RunResult.chat(...)
reply = run.chat("Summarize the attached report.", kv_cache="int4")

# Direct Hugging Face Transformers usage (zero-torch until instantiated)
from actuator import CompressedKVCache

cache = CompressedKVCache.for_model(model, "int4")  # or "int3"
output_ids = model.generate(
    input_ids,
    cache=cache,  # use past_key_values=cache on transformers < 5.24
    cache_implementation=None,
    use_cache=True,
    max_new_tokens=256,
)
print(f"Resident KV: {cache.resident_kv_mib():.1f} MiB ({cache.compression_ratio():.2f}x)")
```
