# Changelog

Notable user-facing changes to Actuator (`actuator-train` and `actuator-studio`).

---

## v0.4.3

> **Please read this before continuing from v0.4.2 or earlier.**
>
> - **External agent runs (`transform.external_agent`):** In v0.4.2 and earlier, your agent program received your full environment variables (including API keys and tokens) and read access to files on your machine. If you ran an agent or task you do not fully trust, replace those keys.

- **Isolated external agent runs (`transform.external_agent`):**
  - Agent programs now start with a clean environment and no access to your home folder. Variables set in your shell are not passed on; list the ones your agent needs in `pass_env:`. Add any folders your agent needs to read under `folders:`; if a folder is missing, Actuator stops before training (in a recipe with several steps: before that step) and prints the exact `folders:` line to add.
  - Before training starts (in a recipe with several steps: before that step), Actuator starts your agent once against a closed local address (up to 15 seconds, plus process termination grace, with the variables in `pass_env`) to confirm it runs in the sandbox: exit `126` or `127` (such as a wrapper script or `pyenv` shim calling outside `folders:`) refuses before loading the model and shows the missing path; other non-zero exits print a warning and proceed.
  - Agents installed in editable mode (`pip install -e`) need both their virtual environment and their source folder listed in `folders:` (standard PEP 610 editable installs are detected automatically).
  - Tasks whose `environment/` links to files outside the task folder (or loops back to a containing folder) are now refused before the start; copy the file in instead.
  - **Network note:** Your agent still has internet access while it runs (the task verification script runs offline). Use container-based tasks (`harbor:`) if you need network isolation for the agent itself.
- **Scope of this security release:** Everything else is unchanged from v0.4.2. The fixes for Apple Silicon (MLX) multi-turn chat training (`messages`) and Studio **Use Template** are **not** in v0.4.3 and are scheduled for the next version.
- **Not opened by hand in this release:** Windows desktop installer GUI, Linux `.AppImage`/`.deb` desktop packages, and first-open on a Mac with Gatekeeper enabled (the desktop app code is unchanged from v0.4.2; the Mac app built by CI will be opened over an installed v0.4.2 app before release, and the Python wheel CLI and Studio startup are checked on Windows, macOS, and Linux runners).

---

## v0.4.2

> **If you trained with v0.4.1, please read this.** Some runs gave a damaged model without an error.
>
> **Train again:**
> - Quantization-aware training and FP8 training, on any NVIDIA card.
> - Any other training on an NVIDIA card with Actuator's own engine and gradient checkpointing (on by default). About 1 run in 3 took one corrupted step in our tests. If the loss or gradient size jumped suddenly, or you are not sure, train again.
> - Embedding models and rerankers trained without LoRA in the default 16-bit format (most weights never changed).
> - On-policy distillation with vLLM, if the teacher is a different kind of model than the student or prompts are longer than 512 tokens.
> - Gemma 4 E2B/E4B and Gemma 3n trained with `ple_cpu_offload`. Packed Gemma 2 and 3 27B may be affected too.
> - Reward heads trained on texts longer than `max_length`.
>
> **Export again (no training needed):** LoRA adapters saved as GGUF for Llama, Mistral, Granite, or SmolLM.
>
> **Check:** If the loss ever showed NaN, do not use that model.
>
> **Before you train again:** On a Mac (MLX), multi-turn chat training (`messages`) trains only the last answer (use single-turn rows or Linux NVIDIA until the next version), and **Use Template** in Studio loads only part of a recipe (use `actuator run <recipe>` instead).
>
> **API key notice:** Earlier versions could send `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` to OpenRouter or custom judge/reflection endpoints when no dedicated key was set. If you ran an OpenRouter or custom-URL judge or reflection model with only `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` set, consider rotating that key.

- **Windows & desktop startup:** Fixed Windows startup crashes and compression-tool path lookup; isolated the Linux AppImage Python environment, added ad-hoc macOS signing and macOS 14 minimum requirement, included real stderr output in Copy Diagnostics, documented Windows SmartScreen and macOS Gatekeeper steps, and added a 3-OS (`Windows`, `macOS`, `Linux`) wheel startup check before release.
- **Clean run shutdown:** Fixed Ctrl-C, Studio Cancel, and terminal hang-up so managed vLLM servers stop and release the GPU during both startup and training.
- **Training correctness:** Fixed the NVIDIA activation-checkpoint gradient race; fixed cross-family distillation teachers, Gemma 4 per-layer table offloading, full-weight embedding/reranker updates, packed Gemma 27B attention scaling, reward-head truncation on long texts, GGUF LoRA export for Llama/Mistral/Granite/SmolLM, long-prompt on-policy distillation, and serving joined LoRA adapters; stopped diverging runs from exporting broken weights across TRL, KTO, embedding, reranker, and MLX runs while letting single bad gradient steps neutralized by the safety guard be skipped; accepted `trainer_args.top_p` and refused `select_best` with `vllm_mode: async` up front.
- **Honest verdicts & Studio fixes:** Prevented multi-step pipelines from certifying a model whose training regressed; treated unreachable judges as unscored instead of `0`; removed the strict-mode shortcut that could score a different baseline model; clearly noted in CLI and Studio when general skills regressed or were not checked; fixed small-sample intervals, unclosed thinking-block canary scoring, generation-warning chain outcomes, and audit-only summaries; refused full fine-tuning with fast-mode paired safety audits before loading weights; fixed Studio **Make the Smaller Copy** for LoRA runs.
- **Privacy, access control & polish:** Fixed API key routing across evaluation judges, reward judges, harness reflection models, and `--vllm-url` data filtering so `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `OPENROUTER_API_KEY` are only sent to their own service or matching `*_BASE_URL` (explicit `api_key`, `?api_key_env=`, `ACTUATOR_JUDGE_API_KEY`, and `ACTUATOR_REFLECTION_API_KEY` continue to work, missing-key errors name the variable to set, and keyless reflection servers on another machine can set `ACTUATOR_REFLECTION_API_KEY=EMPTY`); kept `skillopt_sleep` skills inside their team's access scope; refused `allow_classifications` on `company_brain` instead of silently ignoring it; fixed soft-prompt merging, adapterless agent-harness runs, two-card GRPO port collisions, and text-tuned VLM GGUF export; added a one-time warning when sparse attention falls back to full attention; removed two unready recipes from the catalog (now 98 recipes).
- **Known limitations in v0.4.2 (scheduled for a future version):**
  - **Slower evaluation with managed vLLM:** Runs that launch their own vLLM server score the original baseline separately through Transformers to guarantee an uncontaminated baseline until a later version reuses the verified vLLM server.
  - **Mac multi-turn conversations (`messages`):** On Apple Silicon (MLX), multi-turn chat training masks earlier assistant turns and trains only the last assistant response. Train single-turn rows on Mac, or train multi-turn conversations on Linux NVIDIA, until the next version.
  - **Studio "Use Template":** Clicking **Use Template** on single-run catalog recipes loads only a subset of settings into the form. Run catalog recipes with `actuator run <recipe>` to apply every setting.
  - **Pipeline `quantize`, packed `export`, and `convert` step options:** Unused shared step keys (`dataset`, `eval_data`, `weight_eligible`, `*_acl_scope`) placed inside `config:` of these steps are not caught before training and raise a `TypeError` when that step runs. Keep `eval_data:` at the top level of the recipe for `convert` and omit unused shared keys from those steps' `config:`.
  - **Two-GPU async / sequential GRPO sampling overrides:** `vllm_mode: async` ignores `trainer_args.repetition_penalty` and fails after loading on `top_k` or `min_p`; `vllm_mode: sequential` ignores several sampling overrides. Use default sampling settings or `vllm_mode: colocate` until a later version.
  - **DPO with `control.adaptive_kl`:** Without `control.preserve`, adaptive KL on DPO changes `beta` without steering KL. Use a fixed `beta` on DPO or configure `control.preserve`.
  - **Compressed model verdicts without limits:** `eval_quantized` can mark a heavily degraded compressed model as passed when no quality threshold is set. Check the reported KL divergence and top-token agreement numbers before deploying a compressed model.

---

## v0.4.1

- **Modular single-path core:** Consolidated internal compatibility checks, single-step and multi-step `steps:` pipelines, vLLM and `llama.cpp` server launching, GRPO trainers, evaluation providers, and receipt summaries onto clean shared primitives while keeping all 97 catalog recipes, 45 Studio blocks, 16 Colab notebooks, 12 built-in RL environments, and full CLI, SDK, and Studio compatibility intact.
- **Multi-GPU & distributed reliability:** Fixed managed multi-teacher on-policy distillation (`mopd`) LoRA server configuration, `vllm_gpu_memory_utilization` partitioning, and child-process teacher-server checks; verified 2-GPU DDP SFT with fused step-mean KL, bit-exact `ActGRA` DDP checkpoint resume, `FSDP2` sharded checkpoints and resume (with single-GPU refusal), 2-GPU async GRPO, and `actuator stop` on multi-GPU runs.
- **Training, evaluation & compression fixes:** Fixed interrupted single-step and multi-step `actuator resume` (including runs started with `0.4.0`), Circuit Breaker layer-hook execution (`--goal circuit-breaker`), atomic `CompressedKVCache` cropping and eager attention fallback for `output_attentions` / `s_aux` / `softcap` / `sliding_window`, live CUDA kernel dispatch verification in `convert`, `ActGRA` seed persistence on resume, `GRAFT` fold memory cleanup, FlashInfer `MAX_JOBS` and CUDA toolkit header matching for vLLM startup, quantized evaluation KV-cache sizing (`--kv-cache-memory-bytes`), vLLM-backed held-out and behavioral evaluation with live progress, `Qwen3Guard` refusal classification, automatic oversized-image resizing and embedded-image Parquet support for vision fine-tuning, persistent `llama-server` batching for `vocab_trim`, faster spliced-probe dynamic GGUF calibration, VLM `--mmproj` GGUF export, Apache-2.0 pre-export GGUF size estimation, and periodic KL monitoring with keep-unhealed fallback for `abliterate --heal`.
- **Studio, Apple Silicon MLX & SDK:** Moved Studio job and chat persistence to CIFS-safe SQLite with automatic history migration, fixed zero-torch Apple Silicon MLX Studio chat (`/v0/chat`, cold backend reporting, and reopening saved MLX chat threads), native MLX `chat --compare`, and MLX kernel profiling, fixed NVIDIA model drafting across all 18 catalog models, migrated remaining Actuator University multi-step guides to `steps:` recipes, and kept top-level `actuator` and `actuator.control` SDK imports completely torch-free.

---

## v0.4.0

- **Unified `steps:` pipelines & modular architecture:** Consolidated onto a single `steps:` pipeline runtime with 46 lazily registered blocks (`qat`, `circuit_breaker`, `rotate`, `prune_moe`, `quantize`, `eval_safety`, `eval_quantized`, `merge_base`, `decision-triage`, `router-pareto`, and read-only loading for older `stages:` run directories), unified pre-load compatibility checks, unified proxy/provider/quantized-eval packages, and an Apache-2.0 Core pipeline planner driving Actuator Studio (`97` validated catalog recipes across `12` categories).
- **Studio pipeline builder parity:** Exposed all executable pipeline blocks dynamically in Actuator Studio with full-document YAML round-tripping (preserving `budget.max_cost_usd` across visual edits), typed editors for `decision` and `router` specialist parameters, and `cartridge`, `reward_head`, `kernel_opt`, `soft_prompt_compose`, and sequential vLLM mode.
- **Security, multi-GPU, & compression hardening:** Added `/v1/responses` guard inspection, unified PII and 7-class secret redaction, atomic `company-brain` revocation purging of consolidation rows, single-pass Zip64 streaming downloads, `install.sh --with-unsloth` and Modal `/workspace` fixes, multi-GPU source-binding handoff and `ActGRA` DDP parity fixes, honest unpruned reference evaluation after `REAP` pruning, and faster GPU-streaming `EoRA` recovery on 24 GB GPUs.
- **Apple Silicon MLX polish:** Defaulted 16-bit MLX LoRA exports to standard PEFT `export-adapter/` with base-header verification and sealed evaluation digests (preserving fused `export-native/` on 4-bit MLX bases). Added dynamic macOS memory sizing via `vm_stat`, prompt-mask parity, and multi-turn `mac-dpo` / `mac-orpo`.
- **Colab notebooks, Desktop & Ship-Gate:** Updated all 16 Colab notebooks to `uv pip install --system --torch-backend auto` for CUDA 12 and CUDA 13 compatibility, bumped the Desktop minimum server version to `0.4.0`, locked Desktop dependencies, and added an opt-in append-only Ship-Gate acceptance log (`ACTUATOR_ACCEPTANCE_LOG`).
- **Removed experimental/superseded paths:** Retired unverified or superseded experimental surfaces (`actuator swarm`, `actuator forge`, `actuator triaxis`, `actuator trainer-api`, `--goal es`, `compress draft-head`, `compress search`, and the custom C11 `.atok` tokenizer in favor of stock Hugging Face `tokenizers`).

---

## v0.3.9

- **Local multi-agent swarm training (`actuator swarm`, `--eval swarm`):** Added leaderless local multi-agent rollouts (OpenAI-compatible and batched local backends), own-turn loss-masked trace import, paired `Team@k` / `Solo` / silence / anchoring evaluation, non-Docker pipeline blocks (`swarm_rollout`, `swarm_filter`, `eval_swarm`), and a local swarm self-distillation recipe.
- **C11/SIMD tokenizer kernels & vocabulary tools:** Added the binary `.atok` tokenizer format, C11/SIMD reference tokenizer with Linux Docker CPU verification, opt-in `--fast-tokenizer` Arrow bypass, multi-format GGUF vocabulary trimming (BPE, Gemma 4, SentencePiece, and Unigram with `llama-tokenize` parity), and 1-GPU 16-bit domain vocabulary adaptation with bits-per-byte Verdict scoring.
- **PocketRL LoRA & multi-GPU ActGRA:** Extended zero-copy shared-weight colocated vLLM to BF16/FP16 LoRA adapters, added multi-GPU DDP synchronization and stochastic rounding to the `ActGRA` optimizer, and fixed DPO VRAM estimates when reference log-probs are precomputed.

---

## v0.3.8

- **Tri-Axis RSI & Kernel Optimization:** Added `actuator forge`, `actuator triaxis`, `actuator kernel-opt` (`env:kernel-bench` across 15 operator families), the local HTTP `actuator trainer-api`, shared-backbone MoE LoRA, `--plan` / `lr_mode: auto`, cost ledger tracking, standalone `cartridge` and `reward_head` workflows, and native Apple Silicon MLX kernel optimization and speculative decoding.
- **Shared-weight colocated vLLM & ActGRA optimizer:** Added zero-copy shared-weight colocated vLLM for single-GPU GRPO and a clean-room `ActGRA` optimizer with 4-bit/8-bit state compression.
- **Streamed packed-GGUF GRPO & sequential vLLM:** Added resident and streamed packed-GGUF GRPO (`35B+` MoE in under 16 GiB VRAM) via `llama-server` rollouts, partitioned int4 compressed KV cache for evaluation (`eval --kv-cache int4`), and `vllm_mode: sequential`.
- **Composable soft-prompt RL experts:** Added `compose-prompts` and `soft_prompt_compose` for training and concatenating 256-token soft-prompt RL experts without joint retraining.
- **Long-context RLVR & fastpath upgrades:** Added `verifier:long_context_rlvr`, two-phase `actuator data filter`, 256K-capable 3D attention support, activation CPU offloading, persistent `torch.compile` caching, Huber-clipped KL stabilization, and Spellbreaker Thinking-ON hardening.

---

## v0.3.7

- **Unified Corpus Builder & trace connectors (`actuator corpus`, `actuator data pull`):** Added SHA-256 verified corpus manifests, topic-to-corpus drafting, canonical dataset shaping (`sft`, `decision`, `router`, `tasks`), and five SSRF-hardened trace connectors (SITREP, Langfuse, LangSmith, Braintrust, PostHog) with default PII/secret redaction. Added the 3-tab Build Corpus modal in Studio.
- **Decision & Model-Router specialists (`--goal decision`, `--goal router`):** Added frozen-backbone calibrated classification heads (`noul`, `choice`, `score`) and intermediate-layer cost-quality model routers with Pareto sweep calibration, SHA-256 signed bundles, and local runtime handles (`actuator.decision()`, `actuator.router()`).
- **Studio Visual Pipeline Builder & attribution charts:** Added drag-and-drop pipeline authoring in Studio with topological ordering checks, one-click order fixing, live step streaming, SVG attribution charts, and SHA-256 verified bundle downloads.

---

## v0.3.6

- **Direct packed-GGUF LoRA training (`--gguf-file`):** Added clean-room Triton on-the-fly dequantization (`Q4_K`, `Q6_K`, `Q8_0`, `Q5_K`, `Q3_K`, `IQ4_XS`, `IQ2_XS`, `IQ1_M`, `MXFP4`) and chunked LM-head cross-entropy directly over packed GGUF tensors, including sharded GGUFs and MoE models.
- **3-tier layer streaming & SSD Engram offload:** Added `--offload-layers`, `--vram-limit-gb`, and `--engram-offload` to stream frozen layers across GPU VRAM, pinned host RAM, and NVMe SSD slabs with async double-buffering (zero overhead when disabled).
- **Direct GGUF LoRA export (`--export lora-gguf`):** Exports PEFT LoRA adapters directly to GGUF adapter format without base-weight merges or `llama.cpp` conversion scripts, verified against `llama-server --lora`.
- **Compressed KV cache compatibility:** Updated KV-cache evaluation and chat paths for `transformers 5.25+` cache keyword arguments and PEFT unwrapping.

---

## v0.3.5

- **On-policy distillation (`--goal sdpo`, `--goal mopd`):** Added single-GPU verifiable-reward SDPO, multi-GPU async MOPD with managed student/teacher vLLM servers and LoRA hot-reload, multi-teacher local distillation, and opt-in `SKALD`, `TRSD`, and `Uni-MOPD` warm-start options.
- **BYO-agent capture proxy & trace repair (`actuator proxy`):** Added a local 4-dialect capture proxy (OpenAI Chat, OpenAI Responses, Anthropic Messages, Google Gemini) with `0600` SQLite storage and unconditional secret redaction, 8-format trace import (`actuator.load_traces()`), localized single-turn trace repair, and offline `SkillOpt-Sleep` consolidation.
- **Apple Silicon MLX harness RL & group judging:** Added native MLX clipped GRPO for local environments and position-debiased circular-permutation group judging (`judge:group:<model>`).
- **Bi-encoder embeddings & cross-encoder rerankers (`--goal embed`, `--goal rerank`):** Added the optional `[embed]` extra (`sentence-transformers>=6.0`) with MNRL, GradCache, CoSENT, AnglE, GIST, Matryoshka losses, query-grouped zero-leakage splits, and paired `MRR@10` / `NDCG@10` / `Recall@k` Verdicts. See [docs/embed.md](docs/embed.md).
- **Two-layer Company Brain (`actuator company-brain`):** Added ACL-filtered SQLite retrieval with cleared workflow consolidation into skill cards and training rows, plus `revoke <doc_sha>` rebuilds. See [docs/company-brain.md](docs/company-brain.md).
- **Safety, kernels & quantized eval:** Added Spellbreaker reasoning-model surgery (`actuator abliterate --method spellbreaker`), Circuit Breaker obfuscation hardening, WRHT compressed KV cache, online EoRA evaluation on packed `compressed-tensors` checkpoints, and updated forgetting study results in [docs/forgetting-study.md](docs/forgetting-study.md).

---

## v0.3.4

- **Cloud & Docker Deploy Kit:** Added CUDA Docker image and entrypoint, RunPod Hub pod manifest, standalone Modal GPU runner, and Hugging Face Jobs `uv` script. See [docs/cloud.md](docs/cloud.md).
- **Composable long-context conversion (`actuator convert`, `actuator.convert`):** Promoted dense-to-hybrid conversion to a linear pipeline stage with native Apple Silicon MLX hybrid export and evaluation, receipt verification, and cross-architecture GGUF loader parity fixes.
- **Trace-to-task synthesizer (`actuator data synth-tasks`):** Converts agent execution traces (Claude Code, Codex, Pi, OpenCode, ATIF) into Harbor task bundles with static default checks and optional Linux Docker 28+ four-control verification.
- **University & data curation:** Expanded Actuator University with Compression and Life-Sciences tracks, encrypted reasoning-block stripping, `--group-by` stratified splits, and chat-template baking for system-prompt distillation.

---

## v0.3.3

- **Agent harnesses & alternating co-optimization:** Train a model inside an agent harness (`pi`, `opencode`, `hermes`, `codex`), optimize the harness itself (`--harness-opt gepa|skillopt`), or alternate both under a matched rollout budget (`--coopt alternating`) inside an isolated Linux Docker 28+ offline relay sandbox. Added `--lora-soup`, `--super-adapter`, delivery bundle export (`--bundle`, `--harness-patch`), and Studio Agent Tasks support. See [docs/harness.md](docs/harness.md).
- **RL, self-distillation & open environments:** Upgraded to TRL `1.19` and PEFT `0.22` with FSDP2 NF4 hardening, added single-GPU `--goal self-distill`, `OpenEnv` client, `verifiers` 0.5 support, External Agent token-in/token-out proxy, `actuator env check`, shortcut monitoring, and zero-GPU `actuator eval --regrade`.
- **Safe MCP server & bridge:** Added an allowlisted `POST /mcp` endpoint on Actuator Studio and the `actuator mcp` stdio bridge.
- **Data curation stack & Studio workflows:** Added grounding-verified document Q&A, broader document/URL ingestion, PII/secret scanning and MinHash deduplication (`actuator data validate`), concept-to-dataset planning (`actuator data plan|preview|build`), prompt distillation (`actuator data distill-prompt`), Studio recipe drafting, dataset row review, persistent multi-backend Chat, and Actuator University (`docs/university/`).

---

## v0.3.2

- **Native QAT & FP8 linear training:** Added `--qat-scheme nvfp4|mxfp4|mxfp8` with `--qat-warmup-steps` for Blackwell/Ada GPUs via `torchao`, `--fp8-training tensorwise|rowwise` on SM89+ GPUs, and clean-room sub-4-bit straight-through QAT (`ste-1.58`, `ste-2bit`) with `--distill-teacher self`.
- **Long-context & agent Quantized Verdict:** Extended `--eval quantized,long-context,agent-env` to benchmark GGUF, vLLM, MLX, and TorchAO exports sequentially with deployment-matched KV-cache precision, passkey recall, tool-call validity, and paired McNemar agent verdicts.
- **EoRA recovery, speculative draft heads & Pareto quant search:** Added `actuator compress recover --method eora`, `actuator compress draft-head` (EAGLE-3 / MTP via isolated `speculative` add-on), and `actuator compress search` (Optuna Pareto search over dynamic GGUF allocation, KV quantization, and CPU-MoE offload under a VRAM budget).

---

## v0.3.1

- **Evolution Strategies (`--goal es`):** Added backpropagation-free RLVR via Evolution Strategies across `vllm`, `torch`, and `mlx` backends, supporting full-parameter 7B to 8B training on 24 GB GPUs and 4-bit LoRA-ES on 8 to 16 GB GPUs or Apple Silicon with antithetic sampling and multi-GPU worker pools.
- **Topic surgery, separated gates & local CLI judges:** Added `--mode topic` and `--mode overrefusal` directional surgery with separated Performance (`--strict-gate`) and Behavioral (`--gate-behavior`) gates, auto-detection of local CLI subscriptions (`cli:claude`, `cli:codex`, `cli:gemini`, `cli:opencode`) and local guard models, hand-graded judge calibration, and blind order-swapped pairwise Verdicts.
- **Preference & RL hardening:** Added `SimPO`, 17 TRL DPO loss variants, Apple Silicon MLX `dpo`/`orpo`, hidden-test reward-cheating checks across code environments, and opt-in GRAFT gradient routing.

---

## v0.3.0

- **Modular compression & Dynamic GGUF:** Added water-filling VRAM-budgeted GGUF quantization (`actuator export --gguf --target-vram`), pure-GGUF MoE pruning (`prune-gguf`), MLP width slicing (`slice-mlp`), vocabulary trimming (`trim-vocab`), SpinQuant rotation, REAP pruning, Apple Silicon MLX compression (uniform/mixed, DWQ, AWQ, GPTQ), cross-runtime Quantized Verdict, linear multi-stage pipelines, and Studio **Shrink a Model**.
- **Directional surgery, steering & model diff:** Added `actuator abliterate` (closed-form reversible LoRA surgery with `--heal`), `actuator steer --bake adapter`, `actuator diff`, Safe-SFT (`--preserve-safety`), single-GPU LoRA Circuit Breakers (`--goal circuit-breaker`), `--redteam`, A-GEM continual-learning control, and chunked Triton Fused CE+KL.
- **Scientific AI verifiers:** Added the `[science]` extra with `env:sci-math`, `env:sci-chem`, `env:sci-code`, `env:sci-provenance`, `--canary science`, and `--eval epistemic`.
- **Long-context conversion (`actuator convert`):** Rebuilds dense Hugging Face transformers into hybrid linear-attention models with a 4x smaller KV cache, pause/resume checkpoints, and three gating checks (chat behavior, long-context passkey recall, and paired Verdict).
- **Studio downloads & resilient resume:** Added browser and remote-host export downloads (direct GGUF or streamed `.zip`), damaged-checkpoint skipping in `actuator resume`, `actuator validate --json`, SHA-256 verified `scripts/install.sh`, and [SKILL.md](SKILL.md) for coding agents.

---

## v0.2.5

- **Two-package PyPI launch:** Split the distribution into pure Apache-2.0 `actuator-train` and AGPL-3.0-only `actuator-studio` (installed via `actuator-train[app]` or `pip install actuator-studio`), with clean CLI install hints when Studio is absent.
- **Hardware detection & Studio safety:** Added AMD ROCm and Intel XPU detection so GPU-equipped APUs are not flagged as CPU-only, added native macOS menu-bar and Windows/Linux tray icons, and placed refusal removal behind an opt-in Studio setting.
- **Apple Silicon MLX checkpoints & faster eval:** Added atomic rolling checkpoints, exact resume, Stop-and-Keep, and batched generation evaluation for MLX (~3x faster end-of-run eval on Qwen3-4B).
- **Reliability & Windows:** Wired `--canary` regressions into Ship-Gate, defaulted `env:python-exec` to Docker when available (with fail-closed `ACTUATOR_PYTHON_EXEC_DOCKER=1`), and enabled Windows `bitsandbytes` and pinned `llama.cpp` GGUF tools.

---

## v0.2.4

- **Open-source dual license:** Relicensed core packages to Apache-2.0 (`LICENSE`) and Actuator Studio / Desktop to AGPL-3.0-only (`COPYING`). Prior to 0.2.4, Actuator used PolyForm Noncommercial 1.0.0.
- **PyTorch 2.15 & Transformers 5.26:** Added support for `torch>=2.13,<2.16` and `transformers>=5.15,<5.27`, keeping Hub kernels opt-in to preserve compiled-layer speed.
- **Studio UX & CPU defaults:** Reworked Held-Back Examples with collapsible side-by-side rows and Raw toggle, improved narrow-window Setup layout, defaulted CPU-only runs to `float32` with a clear speed note, and added `actuator.LongContextClient` and MoE memory levers (`experts_in_4bit`, `moe_chunk_size`).

---

## v0.2.3

- **Zero-prerequisite Desktop App:** Automatically bootstraps a checksum-verified `uv` binary, managed Python 3.12, and a unified **Training Engine** add-on (bundling `llama.cpp` on Linux and Apple Silicon) with in-place updates, crash-resilient run reattachment, and tray/menu-bar controls.
- **Chat-template framing & thinking-model scoring:** Framed `prompt`/`completion` rows through the model's chat template, disabled thinking during eval/chat when training answers contain no reasoning, and scored token-fit NLL strictly on answer tokens.
- **Hardened `env:python-exec`:** Moved model-generated code execution into a separate child process while keeping assertion evaluation in the parent process. Local mode runs with your user account permissions; use Docker isolation or `harbor:` for untrusted code (see [docs/rl.md](docs/rl.md)).
- **CLI & Job API:** Added direct catalog ID support in `actuator run`, `--count` for document Q&A generation, Ollama overwrite protection (`--replace`), and CLI-backed Job API option validation.

---

## v0.2.2

- **Self-contained extras & adapter-first CLI:** `actuator-train[cuda]` bundles the full CUDA training stack; `chat --compare`, `export`, `eval`, and `push` accept run folders and adapters directly with single-model LoRA toggling.
- **Automatic `llama.cpp` bootstrap & Hub dataset normalization:** First-time `--gguf` export downloads and SHA-256 verifies pinned `llama.cpp` binaries automatically; common Hugging Face dataset schemas (ShareGPT, Alpaca, Dolly, vision) normalize automatically.
- **Forgetting study & verification:** Published the catastrophic forgetting comparison in [docs/forgetting-study.md](docs/forgetting-study.md) and verified deterministic gradient equivalence for offloaded activation checkpointing.

> **Security correction (0.2.3):** The 0.2.2 release notes overstated local isolation in `env:python-exec`. Local mode runs with your account permissions and can access local files and the network; see 0.2.3 above and [docs/rl.md](docs/rl.md) for isolation options.

---

## v0.2.1

- **PyPI package rename:** Renamed the distribution to `actuator-train` while keeping `import actuator` and the `actuator` CLI unchanged; added `actuator --version`.
- **DPO & fast-eval speedups:** Added single-pass Triton token NLL for DPO reference passes and in-process evaluation, cached LoRA adapter toggling, deferred metric flushes, and batched greedy sanity decoding with OOM backoff.
- **Studio hardening:** Added receipt signature verification across server endpoints, XSS-safe Markdown chat rendering, persistent per-run chat threads, and clean SSE shutdown.

---

## v0.2.0

- **Single-process post-training:** Loads the model once in target precision, scores base vs. trained weights via LoRA toggling (`--eval fast`), runs native training with rolling checkpoints, and exports adapters immediately, with `--eval strict`, `--eval judge:<model>`, `--canary`, `--strict-gate`, and `--no-eval` all opt-in.
- **Model-agnostic engine & backends:** Trait-based architecture discovery across Hugging Face models, multi-GPU DDP/FSDP2 with Triton fused kernels, and swappable backends (`--engine actuator | unsloth | trl | mlx`).
- **Methods, Verdict & Studio:** Shipped SFT, Vision SFT, DPO/KTO/ORPO, GRPO with six built-in starter RL environments, distillation, paired McNemar/Wilcoxon Verdicts with greedy EOS/loop checks, optional KL/ZClip control hooks, the 10-verb CLI, Python SDK, Actuator Studio Web UI, and Desktop App.
