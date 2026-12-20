# Actuator Documentation Hub

Actuator's documentation is organized into crisp, task-focused guides. Pick the guide for what you want to do, or use the command reference table below.

---

## Modular Guides

| Guide | Covers |
| --- | --- |
| **[Quickstart](quickstart.md)** | Install (`pip` / `uv` / script), data formats, first run, reading the Verdict, chat, and resume |
| **[Recipes & YAML Catalog](recipes.md)** | 89 YAML recipes across 10 categories (67 training, decision/router specialist, preference, RL/ES, embeddings/rerankers, safety, science & distillation + 11 compression/quantization + 11 agent-harness pipelines), presets, pre-run compatibility checks, engines (`actuator` \| `unsloth` \| `trl` \| `mlx`), FSDP2, multi-step pipelines, on-policy distillation (`SDFT` / `SDPO` / `MOPD` / `TRSD` / `SKALD` / `Uni-MOPD`), QAT/FP8 training, and ML-native control |
| **[Embeddings & Rerankers](embed.md)** | Bi-encoder embeddings (`--goal embed`, MNRL, GradCache, CoSENT, AnglE, Matryoshka dims) and cross-encoder rerankers (`--goal rerank`) with query-grouped MRR@10 / NDCG@10 Verdict (`actuator-train[embed]`) |
| **[Reinforcement Learning & Agents](rl.md)** | 1-GPU GRPO, multi-GPU Async RL, `--goal self-distill`, built-in environments, `openenv:` / `vf:` / `harbor:` / external agents, `env check`, `data filter`, veto rubrics, `--regrade`, and LLM-as-a-judge |
| **[Evolution Strategies](es.md)** | Backpropagation-free, inference-memory RLVR (`--goal es`) across vLLM, PyTorch, and Apple Silicon MLX |
| **[Agent Harnesses](harness.md)** | Train a model inside Pi, OpenCode, Hermes or Codex, improve the harness itself (GEPA, SkillOpt), or both in turns (Linux + Docker 28+); Stage-1 on-policy distillation (`sdft` + `SKALD`, `sdpo`, `mopd`, opt-in `TRSD` / `Uni-MOPD`); standalone 4-dialect `actuator proxy` capture, localized `trace_repair` + offline `skillopt_sleep`, Apple Silicon MLX harness GRPO, relative `judge:group:<model>`, opt-in co-opt blocks, combining adapters, and bundles |
| **[Two-Layer Company Brain](company-brain.md)** | Local ACL-pre-filtered SQLite retrieval store (`brightendata` safe split default + opt-in `vtr` write-cost accounting), Stage-0 `acl_filter` / `company_brain` blocks wired into Stage-1 `sdft` + `SKALD` (`$company_brain` + `$company_brain_skills`), and `revoke <doc_sha>` rebuild lifecycle |
| **[Modular Compression & Quantization](compress.md)** | Water-filling Dynamic GGUF, pure-GGUF `prune-gguf` / `slice-mlp` / `trim-vocab` + mandatory KLD gate, `rotate` / `prune` / `recover` (EoRA) / `draft-head` (SpecForge) / `search` (Optuna), QAT/FP8 training, compatibility checks, and 11 compression recipes |
| **[Export, Quantize & Transform](export.md)** | Open Dynamic GGUF/Ollama, vLLM `llm-compressor`, Apple Silicon MLX, `actuator compress`, Quantized Verdict (`quantized,long-context,agent-env`), `merge`, `abliterate`, `convert` for long context, and Hub push |
| **[Safety, Values & Preference Track](university/safety-and-preference/index.md)** | Actuator University: Arete values & propaganda resistance, fine-tune safety drift (`--preserve-safety`), surgical refusal control (`--mode overrefusal` / `--mode topic` / `--mode refusal`), company policy alignment, RL reward-cheating detection & GRAFT, and preference alignment (`DPO`, `KTO`, `ORPO`, `SimPO`) |
| **[Desktop App & Web UI](desktop.md)** | Cross-platform Tauri 2 Desktop App (Windows/macOS/Linux), Agent Tasks, Shrink a Model, compatibility checks, Verdict re-scoring, Compare Chat, PDF-to-model, remote GPU attach, and safe allowlisted MCP |
| **[Cloud GPUs & Docker](cloud.md)** | Docker image (`deploy/Dockerfile`), RunPod Hub pod manifest, Modal GPU runner, Hugging Face Jobs UV script, Colab Studio, and SSH GPU boxes |
| **[Python SDK & Automation](python-sdk.md)** | `actuator.train()`, `actuator.run_pipeline()`, `actuator.export()`, `actuator.compress*()`, `check_compatibility()`, FastAPI + SSE Job API, CI `--strict-gate` exit codes, and `actuator agent-docs` |

Also browse:
- **[12 Free 1-Click Colab Notebooks](../notebooks/README.md)** — run on a free 15 GB Colab GPU or Kaggle GPU
- **[89 Production YAML Recipes](../recipes/catalog/README.md)** — 67 training, decision/router specialist, preference, RL/ES, embeddings/rerankers, safety, science, and distillation configs (33M to 70B+ FSDP2 + single-GPU 8–16 GB packed-GGUF 3-tier streaming + Apple Silicon MLX), 11 compression & quantization recipes, and 11 agent-harness & Company Brain pipelines
- **[Catastrophic Forgetting Study](forgetting-study.md)** — 3-seed `Qwen2.5-7B-Instruct` `ifeval` preservation study
- **[Changelog](../CHANGELOG.md)** — release history (`v0.2.0` through `v0.3.7`) and verified benchmarks
- **[OpenAPI Job Contract](api/job-api-v0.yaml)** — HTTP + SSE schema for custom integrations
- **[SKILL.md](../SKILL.md)** — load it into Claude Code, Codex, Cursor or another coding agent to drive Actuator

---

## CLI Command Reference

### Core 10 Commands

| Command | Purpose |
| --- | --- |
| `actuator ui` | Open the local Web UI in your browser |
| `actuator train DATA [flags]` | Auto-fit hardware, train a model (`--qat-scheme`, `--qat-warmup-steps`, `--fp8-training`, `--distill-teacher self`), and compute its Before/After Verdict; with `--harness NAME` (and `--harness-opt gepa\|skillopt`, `--coopt alternating`, `--reflection-model`, `--guard`), train or improve an agent on a Harbor task set |
| `actuator run RECIPE.yaml [flags]` | Execute a training recipe, multi-stage linear pipeline (`stages:`), or multi-step harness pipeline (`steps:`) end-to-end (`--dry-run` for read-only preview; `--reflection-model` replaces a harness recipe's reflection model) |
| `actuator chat MODEL [--compare]` | Chat with a model, or put each message to it and the original side by side (`--image`, `--thinking`) |
| `actuator export MODEL --out DIR` | Export to `--gguf` (`--quant`, `--target-vram`, `--max-kld`, `--imatrix`, `--ollama`), `--vllm`, `--mlx`, `--torchao`, `--merged`, or `--adapter`; an agent-harness run to `--bundle` or `--harness-patch` (`--acl-scope`) |
| `actuator eval MODEL --eval SPEC` | Score a checkpoint, judge it `--against ORIGINAL`, `--regrade` saved held-out answers with no GPU, run `--eval safety` / `--redteam` / `--eval quantized,long-context,agent-env` (`--long-context-lengths`, `--agent-envs`), calibrate a custom rubric/pairwise judge (`--judge` supports local models, CLI subscriptions `cli:claude` / `cli:codex` / `cli:agy`, and BYO API keys), or with `--harness NAME --eval harbor:<owner/name>`, judge an agent on held-out tasks (`--k-attempts`, `--reasoning-effort`, `--effort-frontier`, `--llm-url`) |
| `actuator push MODEL --repo ID` | Upload a trained model + model card to Hugging Face Hub (private by default) |
| `actuator merge CONFIG.yml --out DIR` | Merge models via `mergekit` and judge against every parent model; or join LoRA adapters with `--super-adapter A B ...` or `--lora-soup A B ... [--weights ...] [--method cat\|svd]` |
| `actuator recipes [list \| fetch ID]` | Browse presets and fetch any of the 89 catalog YAML recipes across 10 categories (including `--category distill`, `--category embed`, `--category compress`, `--category safety`, `--category science`, `--category harness`) |
| `actuator doctor` | Inspect GPUs, VRAM, installed extras, and model fit on this machine |

### Secondary & Utility Commands

| Command | Purpose |
| --- | --- |
| `actuator abliterate MODEL --out DIR` | Native directional surgery (`--engine actuator` default; `--engine heretic` optional) supporting `--method orthogonal` (default closed-form orthogonalization + Optuna Pareto search + optional `--heal`) and `--method spellbreaker` (attention-only FP32 LoRA + benign null-space projection + Zero-SFT post-`</think>` Bounded-IPO + Forward-KL for reasoning models) across three modes: `--mode overrefusal`, `--mode topic --topic-pos FILE [--protect FILE]`, and `--mode refusal`, with a separated Performance (`--strict-gate`) vs. Behavioral (`--gate-behavior`) Verdict |
| `actuator steer MODEL --out DIR` | Extract portable bidirectional activation-steering vectors (`--pos`/`--neg` or presets) for live Compare Chat sliders or permanent baking (`--bake adapter\|merged`) |
| `actuator diff ARTIFACT [--against BASE]` | Inspect token KL, layer activation SVD drift, and contrastive concept projection shifts between a transformed model and its base |
| `actuator compress {rotate\|prune\|prune-gguf\|slice-mlp\|trim-vocab\|recover\|draft-head\|search} MODEL --out DIR` | 16-bit SpinQuant rotation (`rotate`), REAP MoE pruning (`prune`), zero-PyTorch pure-GGUF structural compression (`prune-gguf`, `slice-mlp`, `trim-vocab`) with mandatory KLD gate, clean-room EoRA recovery (`recover`), SpecForge EAGLE-3/MTP draft head (`draft-head`), and Optuna Pareto quant search (`search`) |
| `actuator company-brain {ingest\|query\|consolidate\|revoke\|status}` | Manage a local two-layer Company Brain store: ingest ACL-tagged docs, run SQL-level ACL-pre-filtered queries, consolidate cleared org-wide workflows/procedures (`brightendata` default or opt-in `vtr`), and revoke documents by SHA-256 |
| `actuator convert MODEL --out DIR` | Rebuild a dense model with linear-attention layers for a smaller memory footprint on long conversations, then check its chat, long-context recall and Verdict against the original (`--dry-run` for the plan) |
| `actuator corpus {vibe\|pull\|inspect}` | Draft or pull curated training datasets from local sources or pinned trace connectors (`sitrep`, `langfuse`, `langsmith`, `braintrust`, `posthog`) |
| `actuator data {validate\|split\|generate\|filter\|traces\|pull\|synth-tasks}` | Validate schemas/token masks, deduplicate/split, synthesize Q&A from PDFs, difficulty-band filter RL prompts (`--min-pass`, `--max-pass`, `--env`, `--use-vllm`), import or pull agent traces, or synthesize 4-control verified Harbor tasks (`synth-tasks`) |
| `actuator env check ENV [flags]` | Run pre-flight integrity checks on an RL environment (`--data`, `--eval-data`, `--probes`/`--no-probes`, `--max-tasks`, `--json`) |
| `actuator proxy {start\|status\|export\|inspect}` | Run a local loopback-only 4-dialect capture proxy (OpenAI Chat/Responses, Anthropic, Google) writing `0600` secret-redacted SQLite WAL traces with optional `--guard`, and export to JSONL or ATIF (`actuator-train[proxy]`) |
| `actuator serve [--host ... --port ...] [--mcp]` | Run the headless FastAPI + SSE server (opt in to loopback allowlisted MCP tools with `--mcp`) |
| `actuator mcp` | Restart-proof stdio MCP bridge connecting Claude Code or Codex to the running Actuator server (no port or key in client config) |
| `actuator explain TARGET [--plain\|--md\|--json]` | Print the Verdict and receipt of any completed training run, pipeline, search, or exported delivery bundle (`bundle_manifest.json`) (`--json` and `--md` include its export and LLM judge where it has them) |
| `actuator resume RUN [--out DIR] [--fsdp-offload]` | Continue training from the newest rolling checkpoint saved whole (skipping and naming any newer damaged one), or resume an interrupted pipeline |
| `actuator stop RUN` | Gracefully stop a running job at the end of the current step and keep its model |
| `actuator validate RECIPE.yaml [--json]` | Validate a training recipe or multi-stage pipeline (pre-load compatibility & stage order) without touching a GPU; `--json` for scripts and agents |
| `actuator search SPEC.yaml --out DIR` | Search training hyperparameters with Optuna and report the best candidate |
| `actuator agent-docs [--json]` | Emit a concise CLI/SDK/recipe reference for coding agents |
| `actuator --version` | Print the installed Actuator version (`actuator-train` distribution) |

### Behavioral Gates & Judge Backends

- **`--method spellbreaker` for reasoning models:** Standard linear weight orthogonalization works well on non-thinking models, while reasoning models with Thinking-ON can still trap prompts inside unclosed `<think>` blocks. Passing `actuator abliterate MODEL --method spellbreaker --out DIR` (or `method: spellbreaker` in a `surgery` pipeline stage) targets only floating-point decoder attention projections (leaving MLPs, MoE experts, and attention gates frozen), projects LoRA `A` orthogonally to the top-85% benign input activation subspace (`--var-keep 0.85`), optimizes symmetric post-`</think>` Zero-SFT Bounded-Margin IPO + DPOP anchored by full-vocabulary Forward-KL (`--lambda-kl 1.5`), and audits both Thinking-OFF and Thinking-ON unseen splits including unclosed `<think>` counts.
- **`--strict-gate` vs. `--gate-behavior` (strictly separate):** `--strict-gate` (exit `2` on regression) evaluates **General Performance** (`--data` held-out accuracy/NLL, `format-invariants`, canary, harmless KL, and EOS/loop sanity). Dropping refusals during `actuator abliterate` is never miscounted as a performance regression. Pass opt-in `--gate-behavior` when you also want to block export if a target behavioral topic fails to move in the requested direction or a protected boundary (`--protect`) drifts.
- **Judge & teacher backends (`--judge` / `--teacher`):** Actuator supports local open-weight models (`qwen3guard-4b`, `gpt-oss-safeguard-20b`, `vllm://...`, `ollama://...`), **local CLI subscriptions** (`cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode` — auto-detected and invoked headlessly in read-only mode with tools disabled, without reading credentials directly), and **BYO API keys** (`openai/...`, `anthropic/...`, or OpenAI-compatible endpoints). See the [Safety, Values & Preference Track](university/safety-and-preference/index.md) for worked examples and 25-row judge calibration.

---

## Key CLI Flags & Pre-Run Checks

### Self-Distillation, RL & Safety Flags (`actuator train`)

- **Embeddings & rerankers (`actuator-train[embed]`):** `--goal embed` trains bi-encoder embeddings on `retrieval-pairs` (`query` + `positive`, optional `negative`) or `scored-pairs` with `--embed-loss {auto,mnrl,cached_mnrl,cosent,angle,cosine,triplet,gist}`, `--matryoshka-dims 64,128,256`, `--embed-mini-batch`, `--query-prefix`, and `--document-prefix`; `--goal rerank` trains cross-encoder rerankers on `(query, document, label)` with `--embed-loss {auto,bce,cached_mnrl,mnrl,mse,margin_mse,lambda,listnet}`. Every run uses query-grouped splitting and reports paired MRR@10 / NDCG@10 / Recall@k (plus per-dimension Matryoshka scores).
- **On-policy self-distillation & multi-server distillation (`--goal self-distill|sdpo|mopd`):**
  - `--goal self-distill` (aliases `sdft`, `opsd`) learns from a `hint`, `reference`, `demonstration`, `solution` (or `completion`/`answer` / conversation answer) column on 1 GPU using TRL's `SDFTTrainer` with `--teacher-model-kind {ema,base,live}` (default `ema`).
  - `--goal sdpo` runs single-turn self-distilled policy optimization (`SDPOTrainer`) from verifiable rewards, environments, or feedback with `--teacher-model-kind {ema,base,live}` (default `ema`, isolated from exports and saved as `teacher_ema.safetensors` in checkpoints).
  - `--goal mopd` runs asynchronous multi-server on-policy distillation (`AsyncDistillationTrainer`) on 2+ NVIDIA CUDA GPUs with `--teacher MODEL` (or YAML `teacher_models` / `teacher_server_urls`), launching managed loopback student and teacher vLLM servers with automatic GPU partitioning and runtime LoRA hot-reload.
  - **YAML `transform` distillation options:** `teacher_models` (named `{teacher_id: model}` map matched to dataset `teacher_id`), `teacher_server_urls` (external MOPD vLLM endpoints), opt-in `TRSD` trust-region stabilization (`trsd_trust_region`, `trsd_epsilon`, `trsd_divergence: reverse_kl|forward_kl|hellinger`), opt-in `SKALD` abstract skill-card teacher views (`skald_enabled`, `skald_skill_cards_dir` / `$company_brain_skills`, `skald_max_chars`, `skald_tilt_init`, `skald_advantage_gate`), and training-free `Uni-MOPD` warm-start adapter merging (`uni_mopd_init_adapters`, `uni_mopd_merge_method: svd|cat`, `uni_mopd_target_rank`). See [Recipes & YAML Catalog](recipes.md#4-clean-yaml-recipe-anatomy) and [Agent Harnesses](harness.md#11-stage-1-on-policy-distillation-and-weight-memory-consolidation).
- **Teacher guidance on GRPO:** `--teacher MODEL --teacher-weight FLOAT` adds a frozen teacher's standardized log-probability guidance alongside GRPO's reward.
- **Veto rubrics & reward balancing:** `--rubric-mode {veto,score}` (`veto` lets an LLM rubric only subtract from a deterministic verifier, never add points) and `--reward-normalization {group,batch,none,per_reward}` (`per_reward` balances each reward on its own before summing).
- **Learning-rate safety override:** `--allow-high-lr` (also accepted on `actuator run`) explicitly overrides pre-run safety refusals for high effective learning rates on 4-bit GRPO or tiny Adam epsilons (`< 1e-10`) on 8-bit/4-bit optimizers.

### Pre-Flight Data, Environment & Regrade Commands

```bash
# Check an RL environment for oracle pass, empty/cheating zero-score, and train/eval leakage
actuator env check env:python-exec --data train.jsonl --eval-data eval.jsonl

# Keep prompts your base model solves 1 to 7 times out of 8 (writes kept.jsonl + kept.jsonl.filter.json)
actuator data filter prompts.jsonl --model Qwen/Qwen3-4B --reward env:math-verify \
  --samples 8 --min-pass 0.125 --max-pass 0.875 --out kept.jsonl

# Synthesize Harbor tasks from agent traces (default --verify-mode static: zero host code execution;
# pass --verify-mode docker on Linux+Docker 28+ for isolated 4-control+mutant verification, or
# --verify-mode local-python for unsandboxed local host execution on trusted traces only)
actuator data synth-tasks ./examples/traces --out runs/synth-tasks
actuator data synth-tasks ./examples/traces --out runs/synth-tasks --verify-mode docker
actuator data synth-tasks ./examples/traces --out runs/synth-tasks --verify-mode local-python

# Re-score a finished run's saved held-out answers with a new verifier (zero GPU, no model loaded)
actuator eval runs/my-rl-run --regrade --verifier env:math-verify --group-col eval_name
```

### Pre-Run Compatibility Checks & Auto-Fix Hints

`actuator validate`, `actuator train --dry-run`, and `actuator run --dry-run` check block combinations, optimizer numerics, engine limits, and canonical stage ordering before downloading weights. Blocking conflicts exit with code `2`, naming the conflicting settings and the concrete fix (for example switching to a safe learning rate, dropping 4-bit quantization for merge-aware BF16 LoRA, or removing `dr_grpo` alongside `per_reward` normalization). Non-blocking adjustments (such as auto-disabling `fused_lora` under `lora_merge_aware: bf16`) appear as plan notes.

### Isolated Unsloth Engine Environment

Because Unsloth caps `trl` and `transformers` below the versions Actuator's default engine uses, `--engine unsloth` runs inside its own isolated environment beside Actuator (x86_64 Linux with an NVIDIA GPU):

```bash
# From a clone of this repository:
sh scripts/install.sh --source . --with-unsloth

# Or install the Unsloth Engine add-on from inside Actuator Studio (Library > Add-ons).
```

### Safe Local AI-Assistant Integration (MCP)

Start the server with `actuator serve --mcp` (or turn on **Allow AI Coding Assistants on This Computer (MCP)** in Studio **Settings › For Experts**), then connect Claude Code or Codex once through the restart-proof `actuator mcp` stdio bridge:

```bash
claude mcp add --scope user actuator -- actuator mcp
codex mcp add actuator -- actuator mcp
```

`actuator mcp` discovers the running server's loopback port and bearer key automatically from its local runtime record, so nothing breaks when Actuator restarts. See [Desktop App & Web UI](desktop.md#6-settings-storage-and-ai-coding-assistants-mcp) for the exact allowlist of what assistants can and cannot do.

---

## Supported Hardware

- **NVIDIA CUDA (Linux & WSL2):** SM 7.5 (Turing / free Colab 15 GB GPU) through Blackwell, single card or multi-GPU DDP / FSDP2. `pip install` brings PyTorch's CUDA 13 build (a driver supporting CUDA 13, version 580 or newer); for a CUDA 12.x driver, `scripts/install.sh` installs PyTorch's CUDA 12.6 build, without vLLM (no vLLM release installs beside it, so GRPO generates its answers with transformers there).
- **Apple Silicon Macs (macOS 14 or newer):** Native `mlx` training and native `mlx_lm` held-out evaluation in unified memory.
- **`scripts/install.sh`** runs on Apple Silicon Macs (macOS 14 or newer) and on x86_64 and aarch64 Linux with glibc 2.28 or newer (Windows: in WSL 2); it refuses a Linux that uses musl (such as Alpine) or an older glibc before downloading anything, since PyTorch publishes no Linux packages for them.
- **AMD ROCm & CPU:** where `scripts/install.sh` finds ROCm (its driver's `/dev/kfd`, `rocm-smi` or `/opt/rocm`) on x86_64 Linux, it installs PyTorch's ROCm 7.2 build, which carries its own ROCm libraries and needs a GPU that build has kernels for (gfx900, gfx906, gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100 to gfx1103, gfx1150, gfx1151, gfx1200, gfx1201) and an amdgpu driver ROCm 7.2 supports; `UV_TORCH_BACKEND=rocm7.2` asks for it where the GPU is not present (a container build). Elsewhere it installs the CPU build (training on a CPU is slow). Not yet tested on an AMD GPU.
- **Agent-Task Containers (`--harness`, `recipes/catalog/harness/`):** Require **Linux with Docker Engine 28.0 or newer** (cleanly refused on macOS and Windows in this release; regular training, non-container SFT/DPO/GRPO, and Apple Silicon MLX are unchanged).
