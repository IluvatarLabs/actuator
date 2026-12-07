# Python SDK, HTTP API & Automation

Every capability in the Desktop App and CLI is also available as a clean Python SDK, a typed FastAPI + SSE HTTP server, and structured CLI JSON output for CI pipelines and coding agents.

---

## 1. Python SDK (`actuator.train`, `actuator.run`, ...)

Install the `actuator-train` distribution (with `[cuda]` or `[mlx]`) and import `actuator` directly. The Python SDK invokes the exact same recipe builder and single-process training + Verdict pipeline as the CLI:

```python
import actuator

# Train directly from local data or a Hugging Face dataset
run = actuator.train(
    data="my-data.jsonl",
    model="Qwen/Qwen3-4B",
    preset="balanced",        # "fast" | "balanced" | "best" | "low-memory"
    eval_mode="fast",         # "fast" | "strict" | "judge:<model>" | "none"
    # engine="unsloth",      # optional; by default the one for this computer (actuator on NVIDIA, mlx on a Mac)
    # preserve_kl=0.05,      # optional KL anchor to the original model (NVIDIA GPU; not applied on a Mac yet)
    out="runs/support-bot",
    overwrite=True,
)

# Read the structured Before/After Verdict
print(run.verdict.status)     # "improved" | "held" | "inconclusive" | "regressed" | "generation_warning" | "not_evaluated"
print(run.verdict.summary)
print(run.verdict.samples)    # held-out examples: prompt, original and trained greedy replies, reference

# Chat programmatically
reply = run.chat("What is your return policy?")
print(reply)

# Export to auto-judged GGUF + Ollama
export = run.export(
    gguf="q4_k_m",
    imatrix=True,
    # ollama="support-bot",  # with Ollama installed, also add the model to it
    out="runs/support-bot-gguf",
)
print(export.files)
```

### Running a YAML Recipe or Transform from Python

```python
import actuator

# Run any catalog or custom YAML recipe
run = actuator.run("recipes/catalog/sft/qwen3-4b-qlora.yaml")

# Evaluate any trained LoRA adapter or merged checkpoint against its base model
verdict = actuator.evaluate(
    model="runs/support-bot",  # the run's folder, or any saved model or LoRA adapter folder
    against="Qwen/Qwen3-4B",
    data="heldout.jsonl",
)

# Merge or remove refusals with automatic Verdict (merge needs the [merge] extra and the models
# its YAML names; abliterate needs heretic's environment: sh scripts/install.sh --source . --with-heretic)
merged = actuator.merge("recipes/catalog/transform/merge-slerp-qwen3-8b.yaml", out="runs/merged")
ablit = actuator.abliterate("Qwen/Qwen3-8B", out="runs/abliterated")
```

---

## 2. Local FastAPI + SSE Server (`actuator serve`)

Drive Actuator from any language (TypeScript, Go, Rust, Python, curl) over its local HTTP API:

```bash
actuator serve --host 127.0.0.1 --port 8765
```

Key endpoints (full OpenAPI specification in [docs/api/job-api-v0.yaml](api/job-api-v0.yaml)):

- `POST /v0/train/preview` — In-process recipe & memory-fit preview, without training
- `POST /v0/uploads` — Binary `multipart/form-data` file upload (JSONL, CSV, Parquet, PDF, DOCX)
- `POST /v0/jobs` — Start an isolated GPU training, export, or strict-eval job
- `GET /v0/events` & `GET /v0/jobs/{id}/stream` — Real-time SSE stream of metrics, logs, and status
- `GET /v0/jobs/{id}/explain` — Structured Verdict and receipt JSON
- `POST /v0/chat/stream` and `POST /v0/chat/compare/stream` — Streaming SSE chat, and Compare Chat (trained beside original)
- `POST /v0/addons/{name}/install` — Install an add-on (the Training Engine, Model Merging, Refusal Removal, vLLM Quantization, ...) with live SSE progress
- `GET /v0/doctor` — Hardware, VRAM, and installed extras report

---

## 3. Scripts, CI Gates & Exit Codes

`actuator explain`, `doctor`, `chat`, `eval`, `recipes list` and `train --dry-run` print JSON with `--json`, and every command exits with one of these codes:

| Exit code | Meaning |
| --- | --- |
| `0` | Success (training completed; with `--strict-gate`, Verdict passed) |
| `2` | Refused (invalid recipe/inputs), or blocked by `--strict-gate` (a significant regression, or greedy replies that failed the loop and clean-ending checks) |
| `3` | Unexpected runtime crash (traceback printed so tool errors are never disguised as policy refusals) |
| `4` | `actuator search` finished, but its result is indeterminate |

Example CI check that trains, enforces a strict export gate, and writes machine-readable Verdict JSON:

```bash
actuator train data/support.jsonl \
  --model Qwen/Qwen3-4B \
  --eval strict \
  --strict-gate \
  --out runs/ci-candidate

actuator explain runs/ci-candidate --json > verdict.json
```

---

## 4. Machine-Readable Reference for Coding Agents (`actuator agent-docs`)

Working with Claude Code, Codex, Cursor, or another coding agent? Print a compact, token-efficient reference of all Actuator commands, recipe fields, and SDK calls directly to stdout:

```bash
actuator agent-docs
```

---

## 5. Long-Context Inference, Sparse Attention & QSA Fastpath

Actuator includes zero-retraining sparse attention, an adaptive stdlib-only long-context client, and an exact memory-bounded QSA fastpath. Every utility offers named presets up front while exposing all underlying knobs for custom tuning.

### 5.1 Open-DBSA Sparse Attention (`OpenDBSAConfig`, `enable_open_dbsa`, `disable_open_dbsa`)

Attach block-sparse attention and optional CPU KV offloading to any Hugging Face dense or hybrid decoder model for **24 GB long-context inference and no-grad evaluation** without retraining (Open-DBSA's Triton FlashAttention kernel is forward-only and is not used for gradient-bearing training — use `engine_args.fast_qsa: true` for sparse long-context training):

```python
from transformers import AutoModelForCausalLM
from actuator import OpenDBSAConfig, disable_open_dbsa, enable_open_dbsa

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", torch_dtype="auto", device_map="auto")

# Start from a named preset and override any underlying parameter
cfg = OpenDBSAConfig.preset("balanced", min_sparse_len=4096)
report = enable_open_dbsa(model, cfg)
print(report["modules"], report["active"])

# Restore the model's original attention hooks cleanly when finished
disable_open_dbsa(model)
```

Available presets (`OpenDBSAConfig.preset_names()`):

| Preset | Key Settings | Best For |
| --- | --- | --- |
| `balanced` (alias `consumer_24gb`) | `block_n=64`, `top_k_blocks=118`, `bulk_block_n=64`, `bulk_top_k=118`, `sink_blocks=2`, `local_blocks=8`, `skip_first_n_attn_layers=2`, `top_p=0.98` | Balanced 128K accuracy and memory fit on 24 GB GPUs |
| `equal8k_fast` | `block_n=64`, `top_k_blocks=118`, `bulk_block_n=64`, `bulk_top_k=118`, `sink_blocks=2`, `local_blocks=8`, `skip_first_n_attn_layers=0`, `top_p=None` | Maximum attention speed with fixed top-k coarse-block routing |
| `recall_fine` | `block_n=8`, `top_k_blocks=512`, `bulk_block_n=64`, `bulk_top_k=32`, `sink_blocks=16`, `local_blocks=64`, `skip_first_n_attn_layers=0`, `top_p=None` | Fine-block retrieval and needle recall |
| `cpu_offload_1m` | Same routing as `balanced` plus `cpu_offload=True`, `gpu_index_max_len=262144` | 256K to 1M contexts with CPU-pinned KV storage |

Full `OpenDBSAConfig` parameters (every field can be passed directly or overridden on `.preset(...)`):

| Field | Default | Description |
| --- | --- | --- |
| `block_m` | `64` | Query tile size for bulk sparse prefill |
| `block_n` | `8` | Fine KV block size for tail and decode routing |
| `top_k_blocks` | `512` | Remote fine blocks selected per KV head |
| `bulk_block_n` | `64` | Coarse KV block size for bulk prefill |
| `bulk_top_k` | `32` | Remote coarse blocks selected per query block during bulk prefill |
| `sink_blocks` | `16` | Leading blocks (in units of `block_n`) always retained as attention sinks |
| `local_blocks` | `64` | Trailing blocks (in units of `block_n`) always retained as local window |
| `tail_tokens` | `128` | Final prompt query tokens routed with fine-block attention during prefill |
| `cpu_offload` | `False` | Store full KV tensors in pinned host RAM and gather only selected blocks to GPU |
| `gpu_index_max_len` | `262144` | Max sequence length keeping the int8 routing index on GPU before demoting to CPU |
| `min_sparse_len` | `4096` | Sequence length threshold at or below which exact dense attention runs directly |
| `skip_first_n_attn_layers` | `0` | Leading full-attention layers left as exact dense attention |
| `top_p` | `None` | Optional cumulative routing probability threshold in `(0.0, 1.0]` (`None` uses fixed top-k) |

### 5.2 Adaptive Long-Context Router (`LongContextConfig`, `LongContextClient`)

`LongContextClient` is a stdlib-only OpenAI-compatible client (works with vLLM, `llama-server`, Ollama, or hosted endpoints) supporting four execution modes (`mode="auto"`, `"direct"`, `"hybrid"`, and `"native_repl"`) and three named presets (`LongContextConfig.preset_names()`):

- `mode="auto"` *(default on `LongContextConfig`)*: routes automatically to `direct` when the estimated prompt fits inside `native_context_tokens` and switches to `hybrid` when it exceeds `native_context_tokens`.
- `mode="direct"`, `mode="native_repl"`, `mode="hybrid"`: explicitly force one execution strategy regardless of prompt length.

| Preset | Mode & Turn Limit | Description |
| --- | --- | --- |
| `direct` | `mode="direct"`, `max_turns=1` | Pure single-pass completion with zero tools |
| `native_repl` | `mode="native_repl"`, `max_turns=4` | Sends the full prompt natively on turn 1 with an optional sandboxed read-only Python REPL over `CONTEXT` |
| `hybrid` | `mode="hybrid"`, `max_turns=8` | Externalized `CONTEXT` with `<archive_search>` snippets and sandboxed read-only Python REPL for multi-million-token documents |

```python
from actuator import LongContextClient, LongContextConfig

# Full prompt natively + optional read-only Python calculator for tables, dates, and math
cfg = LongContextConfig.preset(
    "native_repl",
    base_url="http://127.0.0.1:8000",
    model="Qwen/Qwen3-32B",
    max_turns=6,  # override any config knob
)
client = LongContextClient(cfg)
result = client.ask(document_text, question="Compute the total year-over-year percentage change.")
print(result.answer, result.mode, result.python_calls)

# For multi-million-token archives, switch to the hybrid preset (or pass mode="auto" to route by native_context_tokens)
hybrid_client = LongContextClient(
    LongContextConfig.preset("hybrid", base_url="http://127.0.0.1:8000", model="Qwen/Qwen3-32B")
)
archive_result = hybrid_client.ask(very_long_archive, question="Find the final transfer reference code.")
```

### 5.3 QSA Fastpath (`engine_args.fast_qsa` & `patch_qwen4_qsa_fastpath`)

On models with QSA sparse-attention modules (such as Qwen4 architectures), `training.engine: actuator` enables `engine_args.fast_qsa: true` by default to replace quadratic indexer score materialization and dense 4D boolean masks with exact chunked indexing and indexed sparse attention. Non-QSA architectures report inactive cleanly with no overhead.

Disable it in YAML whenever you want stock Hugging Face attention behavior:

```yaml
training:
  engine: actuator
engine_args:
  fast_qsa: false
```

Or patch and restore any model directly from Python:

```python
from actuator import patch_qwen4_qsa_fastpath, unpatch_qwen4_qsa_fastpath

report = patch_qwen4_qsa_fastpath(model, q_chunk=1024)
print(report)  # {"active": True, "modules": ..., "why_not": None, "q_chunk": 1024}
unpatch_qwen4_qsa_fastpath(model)
```

For sparse MoE long-context training, you can also wrap sparse MoE MLP blocks with sequence chunking directly from Python (or via `training.moe_chunk_size` in YAML):

```python
from actuator import patch_chunked_moe_mlp, unpatch_chunked_moe_mlp

moe_report = patch_chunked_moe_mlp(model, chunk_size=16384)
unpatch_chunked_moe_mlp(model)
```

### 5.4 Deterministic Multi-Document Verifier (`score_multidoc_response`, `multidoc_reward_fn`)

Grade multi-document answers deterministically (stdlib-only, zero ML imports) in Python or pass `reward="verifier:multidoc"` to GRPO recipes:

```python
from actuator import multidoc_reward_fn, score_multidoc_response

res = score_multidoc_response(
    "<think>Revenue rose from 10M to 12.5M (+25%).</think>\n<answer>$12.5 million</answer>",
    {"scoring_mode": "numeric", "expected_value": 12_500_000, "expected_unit": "million", "require_unit": True},
)
print(res)  # {"reward": 1.0, "exact_match": True, "format_ok": True, "reason": "exact_numeric_match"}

rewards = multidoc_reward_fn(
    completions=["<answer>YES, by March 15, 1999 under Section 4.2</answer>"],
    metadata=[{"scoring_mode": "policy", "expected_polarity": "YES", "expected_date": "1999-03-15", "expected_rule_code": "Section 4.2"}],
)
```
