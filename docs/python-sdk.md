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
    # agem=True,             # opt-in A-GEM orthogonal gradient projection (single-GPU CUDA; requires preserve_kl or adaptive_kl)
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
merged = actuator.merge("examples/merge/merge-slerp-qwen3-8b.yaml", out="runs/merged")
ablit = actuator.abliterate("Qwen/Qwen3-8B", out="runs/abliterated")
```

### Modular Compression & Multi-Stage Pipelines from Python

All compression exports, standalone 16-bit transforms, and linear multi-stage pipelines are exported directly from `actuator` (lazy, zero-torch at import time):

```python
import actuator

# Open Dynamic GGUF sized to an 8 GB VRAM + 8192-token q8_0 KV budget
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

# Standalone 16-bit SpinQuant rotation and REAP MoE expert pruning
rotated = actuator.compress_rotate("Qwen/Qwen3-8B", out="runs/qwen3-8b-rot", rotations=("r1", "r2"))
pruned = actuator.compress_prune(
    "ibm-granite/granite-3.1-1b-a400m-instruct",
    out="runs/granite-pruned",
    method="reap",
    keep_ratio=0.75,
    calibration_data="cal.jsonl",
)

# Pure-GGUF structural compression (zero PyTorch; mandatory KLD quality gate on prune/slice)
pruned_gguf = actuator.compress(
    "runs/moe-f16.gguf",
    out="runs/moe-pruned",
    prune_experts=28,           # or slice_mlp=2944, or trim_vocab=32768 (on quantized GGUF)
    imatrix="runs/imatrix.gguf",
    max_kld=0.05,
)  # alias: actuator.compress_gguf(...)

# Training-free EoRA quality recovery on a dense compressed-tensors checkpoint
recovered = actuator.compress_recover(
    "runs/qwen3-8b-vllm",
    against="Qwen/Qwen3-8B",
    out="runs/qwen3-8b-eora",
    rank=64,
    calibration_data="cal.jsonl",
)

# SpecForge EAGLE-3 / MTP speculative draft head (isolated Linux CUDA `speculative` add-on)
draft = actuator.compress_draft_head(
    "Qwen/Qwen3-8B",
    out="runs/qwen3-8b-eagle3",
    data="train.jsonl",
    method="eagle3",            # "eagle3" | "mtp"
    steps=200,
)

# Autonomous Optuna Pareto search over dynamic GGUF + KV + CPU-MoE
best_quant = actuator.compress_search(
    "Qwen/Qwen3-8B",
    target_vram="12GB",
    out="runs/qwen3-8b-search",
    context=32768,
    data="cal.jsonl",
    eval_data="eval.jsonl",
    trials=8,
    max_kld=0.05,
)

# Dense-to-hybrid Gated DeltaNet conversion (4x smaller KV cache; set dry_run=True to plan only)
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

# Pre-load compatibility check (zero-torch, before downloading or loading weights)
compat = actuator.check_compatibility(
    "compress/local-agent-8gb",  # accepts block name list, pipeline/recipe dict, or format="gguf" kwargs
)

# Run (or dry-run / resume) a linear PipelineRecipe by path, catalog ID, or dict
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

`actuator.export(...)` and `RunResult.export(...)` also accept `max_kld`, `alloc_mode`, `allocation`, `cpu_moe`, `calibration_mix`, `prune_experts`, `trim_vocab`, `allow_unverified`, `allow_custom_runtime`, `no_nextn`, `mtp`, `block_size`, `q_group_size`, and `target_bpw`. See [Modular Compression & Quantization](compress.md) for the full flag guide.

### Agent Harnesses from Python

The same three choices as `actuator train --harness` (train the model, improve the harness, or both in turns with a matched-budget comparison arm) are keyword arguments of `actuator.train`; a catalog ID runs a ready-made pipeline. In this release, agent-task container runs require **Linux with Docker Engine 28.0 or newer** (cleanly refused on macOS and Windows before any download or compute; regular `actuator.train()` and Mac MLX are unchanged):

```python
import actuator

run = actuator.train(
    data="harbor:harness-hub/termgrade-train-harbor",
    model="Qwen/Qwen3-4B",
    harness="pi",                          # "pi" | "opencode" | "hermes" | "codex"
    harness_opt="gepa",                    # improve the harness: "gepa" | "skillopt"
    reflection_model="claude-sonnet-5-5",  # the model that proposes harness changes
    # coopt="alternating",                 # or both in turns (includes matched-budget comparison arm)
    out="runs/pi-harness",
)
print(run.verdict.summary)

run = actuator.run("harness/harness-only-skillopt")     # or a catalog recipe
run.export(bundle=True, out="shipped")                  # adapter + harness changes + verdict, with checksums

# Judge a run folder, delivery bundle, adapter, or harness patch in a harness
verdict = actuator.evaluate(
    "runs/pi-harness",
    data="harbor:harness-hub/termgrade-train-harbor",
    harness="pi",
    against="Qwen/Qwen3-4B",
    out="runs/judged",
    # reasoning_effort="off",              # default: recorded trained_reasoning; warns on mismatch
    # effort_frontier="full",              # optional low/high effort comparison
)
print(verdict.status, verdict.summary)

# Join two adapters trained in different harnesses into one
actuator.merge(mode="super_adapter", adapters=["runs/pi/export-adapter", "runs/opencode/export-adapter"], out="runs/both")

# Offline traces, localized single-turn repair, SkillOpt-Sleep, and relative group judging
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

`actuator.evaluate(..., harness=NAME)` runs the exact same `judge_in_harness` path as `actuator eval --harness`: it resolves run folders, exported delivery bundles (`bundle_manifest.json`), adapters, and harness patches; starts vLLM and loads the adapter automatically on Linux + NVIDIA (or connects to `llm_url`); runs pre-spend platform, harness-pin, and endpoint refusals; and supports clean `SIGTERM` cancellation, `k_attempts` (default `3`), `reasoning_effort` (`off`, `on`, `low`, `medium`, `high`, `xhigh`), `effort_frontier="full"`, `harness_patch`, and `strict_gate=True`. To score rollouts already collected without starting containers, pass `base_rollouts` and `candidate_rollouts` (with optional `effort_frontier_arms`). Everything else, including what each part of the Verdict means, is in the [Agent Harnesses guide](harness.md).

---

## 2. Local FastAPI + SSE Server (`actuator serve`)

Drive Actuator from any language (TypeScript, Go, Rust, Python, curl) over its local HTTP API:

```bash
actuator serve --host 127.0.0.1 --port 8765
```

Key endpoints (full OpenAPI specification in [docs/api/job-api-v0.yaml](api/job-api-v0.yaml)):

- `POST /v0/train/preview` — In-process recipe, memory-fit, and block-compatibility preview, without training
- `POST /v0/validate` — Validate a training recipe or multi-stage compression pipeline (compatibility, stage order, and hardware checks) in-process
- `POST /v0/uploads` — Binary `multipart/form-data` file upload (JSONL, CSV, Parquet, PDF, DOCX)
- `POST /v0/jobs` — Start an isolated GPU training, compression pipeline (`pipeline`), transform (`compress-rotate`, `compress-prune`, `compress-recover`, `compress-draft-head`, `compress-search`), export, or eval job
- `GET /v0/events` & `GET /v0/jobs/{id}/stream` — Real-time SSE stream of metrics, logs, and status
- `GET /v0/jobs/{id}/documents` & `GET /v0/jobs/{id}/explain` — Digest-verified receipts (`quantized.json`, pipeline receipts) and structured Verdict JSON
- `GET /v0/jobs/{id}/quality` — Digest-verified GGUF comparison metrics (`kld_mean`, `delta_ppl`, `top_token_agreement`, `fit`, `vocab_trimmed`, `long_context_recall`, `agent_verdict`) for any finished export or recipe GGUF
- `GET /v0/jobs/{id}/artifact` — Download a finished export: its one GGUF file as it is, or its folder as one `.zip` streamed as it is made; sent whole, with no `Range` requests
- `POST /v0/jobs/{id}/artifact/ticket` — A single-use link to that download, good for 60 seconds, for a browser that cannot send the server's key (the key never goes into an address)
- `GET /v0/settings` & `POST /v0/settings` — Read or update server settings (`offline`, `models_folder`, `runs_folder`, `allow_abliteration`, `allow_vocab_trim`)
- `POST /v0/chat/stream` and `POST /v0/chat/compare/stream` — Streaming SSE chat, and Compare Chat (trained beside original)
- `POST /v0/addons/{name}/install` — Install an add-on (the Training Engine, Model Merging, Refusal Removal, vLLM Quantization, Speculative Draft Head, vLLM, ...) with live SSE progress
- `GET /v0/doctor` — Hardware, VRAM, and installed extras report

---

## 3. Scripts, CI Gates & Exit Codes

`actuator explain`, `doctor`, `chat`, `eval`, `validate`, `recipes list` and `train --dry-run` print JSON with `--json`, and every command exits with one of these codes. `explain --json` adds the run's `export`, its pairwise LLM `judge`, and what the optional control did (`control_summary`, `interventions`) where the run has them; `validate --json` prints `ok`, `valid`, `errors`, `warnings`, `summary` and `refused`, the same fields as the server's `POST /v0/validate`, a refusal included (exit `2`).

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

Agents that load skills can start from [SKILL.md](../SKILL.md) at the repository's root: the install, the checks before a run, training, reading the Verdict, stopping, resuming and exporting, each with its JSON form and exit code, pointing to `actuator agent-docs` for everything else.

---

## 5. Adaptive Long-Context Router & Episodic Memory

`LongContextClient` is a stdlib-only OpenAI-compatible client (works with vLLM, `llama-server`, Ollama, or hosted endpoints) supporting five execution modes (`mode="auto"`, `"direct"`, `"hybrid"`, `"native_repl"`, and `"auto_retrieve"`) and four named presets (`LongContextConfig.preset_names()`):

- `mode="auto"` *(default on `LongContextConfig`)*: routes automatically to `direct` when the estimated prompt fits inside `native_context_tokens` and switches to `hybrid` when it exceeds `native_context_tokens`.
- `mode="direct"`, `mode="auto_retrieve"`, `mode="native_repl"`, `mode="hybrid"`: explicitly force one execution strategy regardless of prompt length.

**What the model's code can reach (`hybrid` and `native_repl`).** In `mode="hybrid"` and `mode="native_repl"`, and in `mode="auto"` whenever the input is estimated above `native_context_tokens` (where it switches to `hybrid`), the client runs Python that the model wrote, in a separate Python process on your computer, under your user account. Before it runs, the code is checked for blocked attribute names and for changes to Python's built-ins; the process starts without your environment variables, in a temporary folder that holds only the document, with limits on CPU time, open files and the size of files it writes (on macOS and Linux; on memory too, on Linux), and it is killed after `repl_timeout_sec`. These checks run inside Python, and the process is not an operating-system sandbox such as a container: code that gets past them can do anything your account can, including reading, changing or deleting your files and using the network. The document you pass in can steer what the model writes, so an untrusted document can lead it to write harmful code. Use `hybrid` and `native_repl` only with models and documents you trust; `mode="direct"` and `mode="auto_retrieve"` run **no model-generated code**.

| Preset | Mode & Turn Limit | Code Execution | Description & Trade-Offs |
| --- | --- | --- | --- |
| `direct` | `mode="direct"`, `max_turns=1` | None | Sends the full prompt in one pass. Sees the entire document at once (best for holistic synthesis within native context), but degrades or fails once prompts outgrow the model's effective context. |
| `auto_retrieve` | `mode="auto_retrieve"`, `max_turns=1` | None | Linear-time stdlib passage retriever with Okapi term-frequency / inverse-document-frequency ranking, harmonic submodular coverage, and optional associative expansion (`retrieve_max_chars=12000`, `retrieve_expand_hops=1`). Safe on untrusted documents and fast (one turn) even on multi-megabyte inputs, but sees only retrieved excerpts — holistic summarization, dense counting, exact table math, or zero-lexical-overlap queries can miss evidence unless `server_context_tokens` triggers native fallback. |
| `native_repl` | `mode="native_repl"`, `max_turns=4` | Isolated Python | Sends the full prompt natively on turn 1 with an optional read-only Python REPL over `CONTEXT` for exact arithmetic, date math, sorting, or table verification. Needs trusted inputs and room for the full prompt. |
| `hybrid` | `mode="hybrid"`, `max_turns=8` | Isolated Python | Externalizes `CONTEXT` behind `<archive_search>` and read-only Python for multi-million-token archives and programmatic aggregation. Higher latency (multi-turn) and requires trusted documents. |

```python
from actuator import LongContextClient, LongContextConfig

# Zero-code-execution retrieval for long or untrusted documents (single completion turn)
retrieve_cfg = LongContextConfig.preset(
    "auto_retrieve",
    base_url="http://127.0.0.1:8000",
    model="Qwen/Qwen3-32B",
    retrieve_max_chars=12_000,  # excerpt budget passed to the model
    retrieve_expand_hops=1,     # 1 associative bridge pass (set 0 to disable)
)
retrieve_client = LongContextClient(retrieve_cfg)
brief = retrieve_client.ask(untrusted_archive, question="Which office does the vault coordinator work from?")
print(brief.answer, brief.mode, brief.turns, brief.python_calls)  # mode='auto_retrieve', turns=1, python_calls=0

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

# For multi-million-token archives (trusted documents), switch to hybrid (or mode="auto")
hybrid_client = LongContextClient(
    LongContextConfig.preset("hybrid", base_url="http://127.0.0.1:8000", model="Qwen/Qwen3-32B")
)
archive_result = hybrid_client.ask(very_long_archive, question="Find the final transfer reference code.")
```

**When `hybrid` or `auto_retrieve` finds nothing, read the whole document once.** Set `server_context_tokens` to your server's real maximum context (for vLLM, its `--max-model-len`). It is separate from `native_context_tokens`, which is where reading the whole document is trusted, not what the server accepts. When a `hybrid` or `auto_retrieve` run ends without an answer (an empty reply, or one holding "not found", "unanswerable", "I don't know" or "I'm sorry I can't find"), the whole prompt plus `max_tokens` fits in `server_context_tokens`, and the document is given apart from the question (`ask(document, question=...)`, or `context_text=`), the client asks once more with the whole document and asks the model to quote the sentence that states the answer. That answer is used only if every quote is in the document (never the question) word for word (ignoring case, punctuation and the words "a", "an" and "the") and the answer sits inside a quote that says more than the answer itself; otherwise the "not found" stands. `result.native_fallback` says what happened: `None` (no second pass), `"accepted"`, `"rejected: ..."` or `"failed: ..."`. Left unset (the default), nothing changes. The second pass reads the whole document, so give `timeout` room for that.

```python
# Trust whole-document reading up to 32K tokens; the server was started with --max-model-len 131072
cfg = LongContextConfig(
    base_url="http://127.0.0.1:8000",
    model="Qwen/Qwen3-32B",
    native_context_tokens=32_768,
    server_context_tokens=131_072,
    timeout=1800,
)
```

### Episodic Memory (`EpisodicMemory`, `EpisodicChatSession`)

For long-running or resumed multi-turn chats, `EpisodicMemory` and `EpisodicChatSession` provide pure-stdlib, zero-torch, update-linked memory (strictly opt-in; omitted by default with zero overhead). Statements are timestamped and linked into explicit revision chains (`CURRENT` and `SUPERSEDED by Turn N`) rather than overwritten, so both current-state and historical ("what was it originally?") questions stay accurate while keeping the live prompt bounded to a sliding window of recent turns.

```python
from actuator import EpisodicChatSession, EpisodicMemory, LongContextClient, LongContextConfig

# Standalone update-linked memory with atomic JSONL persistence
mem = EpisodicMemory()
mem.ingest_turn("The launch budget is $50,000.")
mem.ingest_turn("Update: The launch budget is now $75,000.")
mem.save("runs/project-memory.jsonl")

reloaded = EpisodicMemory.load("runs/project-memory.jsonl")
hits = reloaded.recall("What is the current launch budget?")
print(reloaded.format_recalled(hits))

# Bounded-window chat session wrapping any callable(messages) -> str or LongContextClient
client = LongContextClient(
    LongContextConfig(base_url="http://127.0.0.1:8000", model="Qwen/Qwen3-32B")
)
session = EpisodicChatSession(
    client,
    memory=reloaded,
    system_prompt="Answer concisely.",
    window_turns=6,  # keep last 6 turns verbatim; recall older turns from memory
)
turn = session.send("What was the launch budget originally, and what is it now?")
print(turn.reply)
session.memory.save("runs/project-memory.jsonl")
```

Persistent episodic memory is also available on the local chat CLI (opt-in via `--memory` and `--memory-window`):

```bash
actuator chat runs/support-bot --memory runs/chat-memory.jsonl --memory-window 6
```

### Compressed KV Cache (`CompressedKVCache`, `--kv-cache`)

For long local generations where the KV cache would otherwise crowd GPU or system memory, Actuator provides an opt-in, model-agnostic compressed KV cache (`int4` or `int3`, off by default with zero overhead). Full-attention keys and values outside the native-precision attention sink (first 4 tokens) and recent tail (newest 64 tokens) are centered and diagonally whitened per channel, rotated with a deterministic per-layer orthogonal Walsh-Hadamard transform, and bit-packed per token. On hybrid or multimodal decoder models, sliding-window and linear-attention layers keep their native cache layers while full-attention decoder layers compress cleanly (encoder-decoder and cross-attention architectures are refused cleanly). On CUDA GPUs, single-token decode runs through fused zero-point-factored Triton Split-K kernels; on CPU, Apple Silicon MPS, masked/batched passes, non-power-of-two head dimensions, or layers with sliding-window / logit-softcap / learned-sink / position-bias modifiers, it falls back transparently to PyTorch dequantization with SDPA or exact eager attention (and exact unquantized storage for asymmetric K/V shapes).

| Mode | Full-Attention KV Memory | Pros | Cons |
| --- | --- | --- | --- |
| Unset *(default)* | `1.0x` (full BF16/FP16) | Fastest decode latency and exact native precision. | Highest KV memory footprint on long contexts. |
| `int4` | `~3.8x` smaller on long contexts | Near-lossless long-context recall and logits across dense GQA models; best default when VRAM is tight. | Modest prefill/decode compute overhead on CUDA vs. full-precision SDPA; slower on CPU/MPS fallback. |
| `int3` | `~5.0x` smaller on long contexts | Lowest KV memory footprint (3 bits/value bit-plane packing with Gaussian RMS clipping) for maximum context length. | Slightly higher quantization noise than `int4` and extra bit-plane unpack work on decode. |

```bash
# Local CLI chat with 4-bit (or 3-bit) compressed KV cache
actuator chat runs/support-bot --kv-cache int4
actuator chat runs/support-bot --compare --kv-cache int3
```

```python
import actuator

# RunResult.chat(...) opt-in flag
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
