# Actuator Documentation Hub

Pick a task guide below or jump to the CLI reference.

## Guides

| Guide | Covers |
| --- | --- |
| **[Quickstart](quickstart.md)** | Install (`pip` / `uv` / script), data formats, first run, Verdict, chat, and resume |
| **[Recipes & YAML Catalog](recipes.md)** | Catalog recipes, presets, pre-run compatibility checks, engines (`actuator` \| `unsloth` \| `trl` \| `mlx`), FSDP2, pipelines, distillation, QAT/FP8, and optional control |
| **[Embeddings & Rerankers](embed.md)** | Bi-encoder embeddings (`--goal embed`) and cross-encoder rerankers (`--goal rerank`) with MRR@10 / NDCG@10 Verdict (`actuator-train[embed]`) |
| **[Reinforcement Learning & Agents](rl.md)** | 1-GPU GRPO, async RL, `--goal self-distill`, environments (`env:` / `openenv:` / `vf:` / `harbor:`), `env check`, `data filter`, veto rubrics, and `--regrade` |
| **[Agent Harnesses](harness.md)** | Train models or optimize harnesses (Pi, OpenCode, Hermes, Codex; Linux + Docker 28+), Stage-1 distillation (`sdft` + `SKALD`, `sdpo`, `mopd`, `Uni-MOPD`), `actuator proxy`, trace repair, and MLX harness GRPO |
| **[Two-Layer Company Brain](company-brain.md)** | ACL-pre-filtered SQLite retrieval (`brightendata` default, opt-in `vtr`), Stage-0 to Stage-1 `sdft` + `SKALD` consolidation, and `revoke <doc_sha>` |
| **[Modular Compression & Quantization](compress.md)** | Dynamic GGUF, pure-GGUF structural transforms (`prune-gguf`, `slice-mlp`, `trim-vocab`), `rotate`, `prune`, EoRA `recover`, QAT/FP8, and compression recipes |
| **[Export, Quantize & Transform](export.md)** | GGUF/Ollama, vLLM `llm-compressor`, Apple Silicon MLX, Quantized Verdict, `merge`, `abliterate`, `convert`, and Hub push |
| **[Safety, Values & Preference Track](university/safety-and-preference/index.md)** | Arete values, fine-tune safety drift (`--preserve-safety`), surgical refusal control, RL reward-cheating detection, and preference alignment (`DPO`, `KTO`, `ORPO`, `SimPO`) |
| **[Desktop App & Web UI](desktop.md)** | Tauri 2 Desktop App (Windows/macOS/Linux), Agent Tasks, Shrink a Model, compatibility checks, Compare Chat, remote GPU attach, and MCP |
| **[Cloud GPUs & Docker](cloud.md)** | Docker (`deploy/Dockerfile`), RunPod, Modal, Hugging Face Jobs, Colab Studio, Vast.ai, and SSH GPU servers |
| **[Python SDK & Automation](python-sdk.md)** | `actuator.train()`, `actuator.run_pipeline()`, `actuator.export()`, `actuator.compress*()`, FastAPI + SSE Job API, CI exit codes, and `actuator agent-docs` |

Also browse:
- **[Colab Notebooks](../notebooks/README.md):** Free 15 GB Colab GPU and Kaggle walkthroughs.
- **[YAML Recipe Catalog](../recipes/catalog/README.md):** Ready-to-run configs from 33M to 70B+ FSDP2, packed-GGUF streaming, compression, harnesses, and Apple Silicon MLX.
- **[Catastrophic Forgetting Study](forgetting-study.md):** 3-seed `Qwen2.5-7B-Instruct` `ifeval` preservation study.
- **[Changelog](../CHANGELOG.md):** Release history and benchmark results.
- **[OpenAPI Job Contract](api/job-api-v0.yaml):** HTTP + SSE schema for custom integrations.
- **[SKILL.md](../SKILL.md):** Agent skill file for Claude Code, Codex, Cursor, and other coding agents.

## CLI Command Reference

### Core 10 Commands

| Command | Purpose |
| --- | --- |
| `actuator ui` | Open Actuator Studio in your browser ([Desktop & Web UI](desktop.md)) |
| `actuator train DATA [flags]` | Auto-fit hardware, train a model or agent harness (`--harness`), and run the Before/After Verdict ([Quickstart](quickstart.md), [RL](rl.md), [Harnesses](harness.md)) |
| `actuator run RECIPE.yaml [flags]` | Execute a single-stage recipe, linear `stages:` pipeline, or multi-step `steps:` pipeline (`--dry-run` to preview; [Recipes](recipes.md)) |
| `actuator chat MODEL [--compare]` | Chat with a model or compare side-by-side against the base model (`--image`, `--thinking`) |
| `actuator export MODEL --out DIR` | Export to `--gguf` / `--ollama`, `--vllm`, `--mlx`, `--torchao`, `--merged`, `--adapter`, or harness `--bundle` ([Export](export.md)) |
| `actuator eval MODEL --eval SPEC` | Evaluate a checkpoint (`--against`, `--regrade`, `safety`, `quantized,long-context,agent-env`, `--judge`, or `--harness`; [Export](export.md), [RL](rl.md)) |
| `actuator push MODEL --repo ID` | Upload a trained model and model card to Hugging Face Hub (private by default) |
| `actuator merge CONFIG.yml --out DIR` | Merge models via `mergekit` or combine LoRA adapters (`--super-adapter`, `--lora-soup`; [Export](export.md)) |
| `actuator recipes [list \| fetch ID]` | Browse and fetch YAML configs from the recipe catalog (`--category`; [Recipes](recipes.md)) |
| `actuator doctor` | Inspect GPUs, VRAM, installed extras, and model fit on this machine |

### Secondary & Utility Commands

| Command | Purpose |
| --- | --- |
| `actuator abliterate MODEL --out DIR` | Directional surgery (`--method orthogonal\|spellbreaker`, `--mode overrefusal\|topic\|refusal`, `--strict-gate`, `--gate-behavior`; [Safety Track](university/safety-and-preference/index.md)) |
| `actuator steer MODEL --out DIR` | Extract activation-steering vectors (`--pos`/`--neg`) for live Compare Chat sliders or baking (`--bake adapter\|merged`) |
| `actuator diff ARTIFACT [--against BASE]` | Measure token KL, layer SVD drift, and concept projection shifts against a base model |
| `actuator compress {rotate\|prune\|prune-gguf\|slice-mlp\|trim-vocab\|recover} MODEL --out DIR` | 16-bit rotation/pruning, pure-GGUF structural transforms with mandatory KLD gate, and EoRA recovery ([Compression](compress.md)) |
| `actuator company-brain {ingest\|query\|consolidate\|revoke\|status}` | Manage a local ACL-pre-filtered Company Brain store and consolidate cleared org workflows ([Company Brain](company-brain.md)) |
| `actuator convert MODEL --out DIR` | Convert dense attention layers to hybrid linear attention for smaller long-context memory (`--dry-run` to preview) |
| `actuator corpus {vibe\|pull\|inspect}` | Draft or pull curated datasets from local files or trace connectors (`sitrep`, `langfuse`, `langsmith`, `braintrust`, `posthog`) |
| `actuator data {validate\|split\|generate\|filter\|traces\|pull\|synth-tasks}` | Validate masks, split/dedup, generate Q&A from docs, filter RL prompts by pass rate, import traces, or synthesize Harbor tasks |
| `actuator env check ENV [flags]` | Run pre-flight oracle, empty, cheat-probe, and leakage checks on an RL environment ([RL](rl.md)) |
| `actuator proxy {start\|status\|export\|inspect}` | Run a local 4-dialect capture proxy writing secret-redacted SQLite traces and export to JSONL/ATIF (`actuator-train[proxy]`) |
| `actuator serve [--host ... --port ...] [--mcp]` | Start the headless FastAPI + SSE server (`--mcp` enables allowlisted local MCP tools; [Python SDK & API](python-sdk.md)) |
| `actuator mcp` | Restart-proof stdio MCP bridge connecting Claude Code or Codex to the running Actuator server |
| `actuator explain TARGET [--plain\|--md\|--json]` | Print the Verdict and receipt of any completed run, pipeline, search, or delivery bundle |
| `actuator resume RUN [--out DIR] [--fsdp-offload]` | Continue training from the newest intact checkpoint or resume an interrupted pipeline |
| `actuator stop RUN` | Gracefully stop an active job after the current step and keep its model |
| `actuator validate RECIPE.yaml [--json]` | Check recipe compatibility and stage order without touching a GPU |
| `actuator search SPEC.yaml --out DIR` | Run Optuna hyperparameter search and report the best candidate |
| `actuator agent-docs [--json]` | Print a compact CLI/SDK/recipe reference for coding agents |
| `actuator --version` | Print the installed `actuator-train` version |

### Behavioral Gates & Judge Backends

- **`--method spellbreaker` for reasoning models:** Linear orthogonalization works on non-thinking models, while reasoning models with Thinking-ON can get stuck in unclosed `<think>` blocks. `--method spellbreaker` adapts only floating-point attention projections, projects LoRA `A` orthogonally to the top-85% benign subspace (`--var-keep 0.85`), optimizes post-`</think>` Bounded-Margin IPO + DPOP anchored by Forward-KL (`--lambda-kl 1.5`), and audits both Thinking-OFF and Thinking-ON splits.
- **`--strict-gate` vs. `--gate-behavior`:** `--strict-gate` (exit `2` on regression) evaluates general performance (`--data` accuracy/NLL, `format-invariants`, canary, harmless KL, and EOS/loop sanity). Reduced refusals during `actuator abliterate` never count as performance regression. Pass `--gate-behavior` to also block export if target behavior fails to move or a protected topic (`--protect`) drifts.
- **Judge and teacher backends (`--judge` / `--teacher`):** Supports local open models (`qwen3guard-4b`, `gpt-oss-safeguard-20b`, `vllm://...`, `ollama://...`), local CLI subscriptions (`cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode`, run headlessly in read-only mode with tools disabled), and BYO API keys (`openai/...`, `anthropic/...`, or OpenAI-compatible endpoints). See the [Safety, Values & Preference Track](university/safety-and-preference/index.md).

## Key CLI Flags & Pre-Run Checks

### Self-Distillation, RL & Embeddings (`actuator train`)

- **Embeddings and rerankers (`actuator-train[embed]`):** `--goal embed` trains bi-encoders (`--embed-loss`, `--matryoshka-dims`, `--embed-mini-batch`, `--query-prefix`, `--document-prefix`); `--goal rerank` trains cross-encoders. Both use query-grouped splits and report paired MRR@10 / NDCG@10 / Recall@k.
- **On-policy distillation (`--goal self-distill|sdpo|mopd`):**
  - `--goal self-distill` (`sdft`, `opsd`): Learns from `hint`, `reference`, `demonstration`, or `solution` columns on 1 GPU via `SDFTTrainer` (`--teacher-model-kind {ema,base,live}`).
  - `--goal sdpo`: Single-turn self-distilled policy optimization (`SDPOTrainer`) from verifiable rewards or feedback with isolated `ema` teacher weights (`teacher_ema.safetensors`).
  - `--goal mopd`: Asynchronous multi-server distillation (`AsyncDistillationTrainer`) on 2+ NVIDIA GPUs with `--teacher MODEL` (or YAML `teacher_models` / `teacher_server_urls`), managed student/teacher vLLM servers, and LoRA hot-reload.
  - **YAML options:** `teacher_models`, `teacher_server_urls`, `SKALD` skill-card views (`skald_enabled`, `skald_skill_cards_dir` / `$company_brain_skills`, `skald_max_chars`, `skald_tilt_init`, `skald_advantage_gate`), and `Uni-MOPD` warm-start merges (`uni_mopd_init_adapters`, `uni_mopd_merge_method`, `uni_mopd_target_rank`). See [Recipes](recipes.md#4-clean-yaml-recipe-anatomy) and [Agent Harnesses](harness.md#11-stage-1-on-policy-distillation-and-weight-memory-consolidation).
- **GRPO controls:** `--teacher MODEL --teacher-weight FLOAT` adds frozen teacher guidance; `--rubric-mode {veto,score}` restricts an LLM rubric to subtracting from a deterministic verifier; `--reward-normalization {group,batch,none,per_reward}` normalizes rewards individually before summing; `--allow-high-lr` overrides high-LR or tiny-epsilon safety refusals.

### Pre-Flight Environment, Filtering & Regrade

```bash
# Check an RL environment for oracle pass, empty/cheat zero-score, and leakage
actuator env check env:python-exec --data train.jsonl --eval-data eval.jsonl

# Keep prompts solved 1..7 of 8 tries (writes kept.jsonl + kept.jsonl.filter.json)
actuator data filter prompts.jsonl --model Qwen/Qwen3-4B --reward env:math-verify \
  --samples 8 --min-pass 0.125 --max-pass 0.875 --out kept.jsonl

# Synthesize Harbor tasks from traces (default --verify-mode static: zero host execution;
# use --verify-mode docker on Linux+Docker 28+, or --verify-mode local-python on trusted traces only)
actuator data synth-tasks ./examples/traces --out runs/synth-tasks
actuator data synth-tasks ./examples/traces --out runs/synth-tasks --verify-mode docker
actuator data synth-tasks ./examples/traces --out runs/synth-tasks --verify-mode local-python

# Re-score saved held-out answers with a new verifier (zero GPU, no model loaded)
actuator eval runs/my-rl-run --regrade --verifier env:math-verify --group-col eval_name
```

### Pre-Run Compatibility Checks

`actuator validate`, `actuator train --dry-run`, and `actuator run --dry-run` verify block combinations, optimizer numerics, engine limits, and stage ordering before downloading weights. Blocking conflicts exit with code `2` and print the concrete fix. Automatic adjustments appear as plan notes.

### Isolated Unsloth Environment

Because Unsloth pins `trl` and `transformers` below Actuator's default engine, `--engine unsloth` runs in an isolated companion environment on x86_64 Linux NVIDIA GPUs:

```bash
# From a clone of this repository:
sh scripts/install.sh --source . --with-unsloth

# Or install the Unsloth Engine add-on in Actuator Studio (Library > Add-ons).
```

### Safe Local AI-Assistant Integration (MCP)

Enable MCP with `actuator serve --mcp` (or Studio **Settings › For Experts**), then register the restart-proof `actuator mcp` stdio bridge:

```bash
claude mcp add --scope user actuator -- actuator mcp
codex mcp add actuator -- actuator mcp
```

`actuator mcp` discovers the local server port and token automatically across restarts. See [Desktop App & Web UI](desktop.md#6-settings-storage-and-ai-coding-assistants-mcp) for the exact allowlist.

## Supported Hardware

- **NVIDIA CUDA (Linux and WSL2):** SM 7.5 (Turing / free Colab 15 GB GPU) through Blackwell, single-GPU or multi-GPU DDP / FSDP2. `pip install` pulls PyTorch's CUDA 13 build (requires driver 580+). On CUDA 12.x drivers, `scripts/install.sh` installs PyTorch's CUDA 12.6 build without vLLM (GRPO generates rollouts via `transformers`).
- **Apple Silicon Macs (macOS 14+):** Native `mlx` training and `mlx_lm` held-out evaluation in unified memory.
- **`scripts/install.sh`:** Supports Apple Silicon Macs (macOS 14+) and x86_64/aarch64 Linux with glibc 2.28+ (Windows via WSL2). Fails fast on musl/Alpine Linux or older glibc before downloading anything.
- **AMD ROCm & CPU:** On x86_64 Linux where ROCm is present (`/dev/kfd`, `rocm-smi`, or `/opt/rocm`), `scripts/install.sh` installs PyTorch's ROCm 7.2 build (supported gfx targets: gfx900, gfx906, gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100 to gfx1103, gfx1150, gfx1151, gfx1200, gfx1201; pass `UV_TORCH_BACKEND=rocm7.2` for headless container builds). Not yet tested on AMD hardware. Elsewhere, the script installs CPU PyTorch.
- **Agent-Task Containers (`--harness`, `recipes/catalog/harness/`):** Require **Linux with Docker Engine 28.0 or newer**. Refused cleanly on macOS and Windows; non-container training and Apple Silicon MLX are unaffected.
