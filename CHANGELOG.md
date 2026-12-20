# Changelog

All notable changes to Actuator (`actuator-train` on PyPI; `import actuator`; `actuator` CLI) are documented here.

---

## v0.3.9

Actuator `0.3.9` expands the catalog to **104 production recipes across 12 categories**, introducing **Local Multi-Agent Swarm Training & Silence/Anchoring Diagnostics (`actuator swarm`, `--eval swarm`)**, **Model-Agnostic C11/SIMD Tokenizer Kernels, Multi-Format GGUF Vocab Trim & Domain Vocab Adaptation**, and **PocketRL Shared-Base LoRA Colocated vLLM & Multi-GPU DDP `ActGRA`**.

### Local Multi-Agent Swarm Training (`actuator swarm {rollout|filter|eval|train}`, `--eval swarm`)
- **Leaderless local swarm execution (`harness/swarm_board.py`):** Adds `SwarmMessageBoard` with SSRF-hardened `OpenAICompatSwarmBackend` and EOS-trimmed batched `LocalTransformersSwarmBackend` for multi-agent collaborative rollouts.
- **Own-turn loss-masked trace import & paired swarm Verdict (`data/traces.py`, `eval/swarm_eval.py`):** Imports collaborative multi-agent traces with strict own-turn loss masking and evaluates trained models with paired `Team@k`, `Solo`, silence, and anchoring diagnostics via `--eval swarm`.
- **Pipeline blocks, Studio wiring, recipe & guide (`cli/swarm_cli.py`, `harness/local-swarm-self-distill`):** Adds non-Docker `steps:` blocks (`swarm_rollout`, `swarm_filter`, `eval_swarm` with train/eval overlap refusal and parent `receipt.json` sealing), Studio pipeline integration, catalog recipe `harness/local-swarm-self-distill`, and Actuator University guide `g16-train-a-local-swarm.md`.

### Model-Agnostic C11/SIMD Tokenizer Kernels, Multi-Format GGUF Vocab Trim & Domain Vocab Adaptation
- **Binary `.atok` v1 format & C11/SIMD tokenizer kernels (`atok_reference.c`, `serving-kit/tokenizers/`):** Adds the binary `.atok` v1 tokenizer format, first-party C11/SIMD/PCRE2 reference tokenizer, Linux `docker_cpu` sandbox with Clang 19 ASan/UBSan/TSan and cgroup v2 CPU timing, first-party source `serving-kit/tokenizers/`, `triaxis` `cpu_c11` support, and opt-in `--fast-tokenizer` Arrow bypass.
- **Multi-format GGUF vocabulary trimming (`compress/vocab_trim.py`):** Supports GPT-2/BPE/Gemma-4, Llama SentencePiece, and T5 Unigram GGUF vocabulary pruning with a `--no-escape` `llama-tokenize` parity gate and atomic file swap.
- **Opt-in 1-GPU 16-bit domain vocabulary adaptation (`compress/vocab_adapt.py`):** Adds zero-ID-shift BPE merge expansion, AdaptiVocab embedding initialization, `modules_to_save` LoRA training, truncation-clean per-row bits-per-byte (BPB) Verdict scoring, and two new catalog recipes.

### PocketRL Shared-Base LoRA Colocated vLLM & Multi-GPU DDP `ActGRA`
- **Zero-copy shared-base LoRA colocated vLLM (`vllm_shared.py`):** Extends shared-weight colocated vLLM to BF16/FP16 LoRA (`enable_lora=True`) with in-memory GPU `LoRAModel.from_lora_tensors` synchronization and `_LoRAForwardingLLM`.
- **Multi-GPU DDP `ActGRA` & DPO memory estimation (`actgra.py`, `recipes/memory.py`):** Adds multi-GPU DDP synchronization and stateless SplitMix64 stochastic rounding to `ActGRAOptimizer`, plus accurate DPO VRAM estimation when `precompute_ref_log_probs` is enabled.

---

## v0.3.8

Actuator `0.3.8` expands the catalog to **101 production recipes across 12 categories**, introducing **Open Tri-Axis Recursive Self-Improvement (`actuator forge`, `actuator kernel-opt`, `actuator trainer-api`, `actuator triaxis`)**, **Apple Silicon MLX Kernel Optimization & Speculative Decoding**, **PocketRL Shared-Weight Colocated vLLM & Clean-Room `ActGRA`**, **Resident & Streamed Packed-GGUF GRPO (`35B+` MoE in `<16 GiB`)**, **Composable Soft-Prompt RL Experts (`compose-prompts`)**, **Long-Context RLVR & `Qwen4` 3D QSA**, and **Mega-Cache & Spellbreaker Thinking-ON Hardening**.

### Open Tri-Axis RSI, Kernel Optimization, Trainer API & MLX Acceleration
- **Open Tri-Axis RSI & `actuator forge` (`actuator forge`, `actuator triaxis`):** Adds modular recursive self-improvement blocks (`actuator/harness/blocks/*`), shared-backbone MoE LoRA with zero-merge `init_adapter_path`, `--plan` / `lr_mode: auto` adaptive scheduling, `SpendLedger` cost accounting, standalone `cartridge` and `reward_head` workflows, and opt-in training stabilization levers (`Antidoom`, `GracefulRL`, `Flint` LM-head, `RAL`, `BOOST`, `SSD`).
- **GPU Kernel Optimization (`actuator kernel-opt`, `--kernel-kit`, `env:kernel-bench`):** Adds automated kernel search and verification across 15 operator families with isolated benchmarking and pluggable kernel kits.
- **Interactive Apache-2.0 Trainer API (`actuator trainer-api`):** Exposes a local and token-authenticated HTTP trainer control plane (`TrainerApiServer` / `TrainerApiClient`) with strict loopback defaults, explicit host allowlisting, and request size guards.
- **Apple Silicon MLX Acceleration:** Brings native MLX `kernel-opt`, `SoloSpec` speculative decoding, and `Allotrope` optimization workflows to Apple Silicon Macs.

### PocketRL Shared-Weight Colocated vLLM & Clean-Room `ActGRA`
- **Zero-copy shared-weight colocated vLLM (`vllm_shared.py`):** Shares GPU model weights directly between training and colocated vLLM rollouts using `storage.resize_(0)` and vLLM sleep/wake transitions, dramatically cutting single-GPU GRPO VRAM overhead.
- **Clean-room `ActGRA` optimizer (`actgra.py` & `recipes/optimizers.py`):** Adds zero-torch optimizer registry wiring and memory-efficient `ActGRAOptimizer` with 4-bit and 8-bit `RoundingRemainder` state compression plus two new starter recipes.

### Resident & Streamed Packed-GGUF GRPO, Sequential vLLM & Composable Soft-Prompt Experts
- **Resident & streamed packed-GGUF GRPO (`35B+` MoE in `<16 GiB`):** Extends `SequentialGRPOTrainer` with `LayerStreamHandle.pause()/resume()/discard()`, `_ResidentPauseController`, and `LlamaServerRolloutBackend` (logical Hub shard resolution, joint per-layer KV/SSM/sliding-window budgeting, single-GPU UUID pinning, strict log-probability scoring, paused `llama-server` paired/canary/safety evaluation, persistent `stop_after_round`, and grouped-RMSNorm fixes), alongside resident packed-GGUF GRPO and partitioned `CompressedKVCache` (`eval --kv-cache int4`) plus unified `vllm_placement.py` and `vllm_mode: sequential`.
- **Composable Soft-Prompt RL Experts (`compose-prompts`, `soft_prompt_compose`):** Unifies RL-expert soft-prompt cartridges (`mode: rl_expert`, length-normalized NLL, 50% bidirectional prefix-response training, native `logits_to_keep`, pinned snapshots, and zero-race live model weight digest verification) with CLI and Stage-3 pipeline composition, upfront HF-only compatibility guards, and two new catalog recipes.

### Long-Context RLVR, `Qwen4` 3D QSA, Mega-Cache & Core Hardening
- **Long-Context RLVR & `Qwen4` 3D QSA:** Adds `verifier:long_context_rlvr` with `AnswerEquivalenceJudge`, two-phase `actuator data filter`, batch-safe 3D `qwen4_qsa.py` attention (`bmm`) scaling to `256K` context, and `cpu_offload_activations`.
- **Mega-Cache, Spellbreaker & Core Reliability:** Adds persistent `torch.compile` mega-cache and decoupled `OffloadedCheckpoint` fastpaths, Huber k3 KL stabilization (`_huber_k3_loss`) and capped importance sampling in `HarnessGRPOTrainer`, pure-stdlib JSONL ingestion (`data/jsonl.py`), `chat_template_kwargs`, `fused_recurrent_gated_delta_rule`, `actuator.run(**overrides)`, and Spellbreaker Thinking-ON hardening.

---

## v0.3.7

Actuator `0.3.7` expands the catalog to **89 production recipes across 10 categories**, adding **Unified Corpus Building & Studio Vibe-Corpus**, **Model-Agnostic Decision & Model-Router Specialist Workflows**, **5 Production Trace Connectors (SITREP, Langfuse, LangSmith, Braintrust, PostHog)**, and the **Studio Visual Lego Pipeline Builder, Native SVG Attribution Charts & Verified Coupled Bundle Download**.

### Unified Corpus Builder, Studio Vibe-Corpus & Production Trace Connectors
- **Unified Corpus CLI (`actuator corpus {vibe|pull|inspect}`, `actuator data pull`):** Pure-stdlib `actuator.corpus/v1` manifests with SHA-256 integrity verification (`inspect` checks both `corpus.json` and concept dataset `manifest.json` hash-before-decode), deterministic topic-to-corpus drafting (`vibe`), and canonical shaping into `sft`, `decision`, `router`, and `tasks` splits.
- **5 DNS-pinned, SSRF-hardened trace connectors:** Pull production traces and feedback directly from **SITREP** (native streaming export or raw NDJSON reconstruction), **Langfuse** (v2 observations + v3 scores), **LangSmith** (v2 runs query + v1 feedback), **Braintrust** (BTQL), and **PostHog** (HogQL `ai_events` + survey thumbs), with default PII/secret redaction, encrypted reasoning-block stripping, and explicit `--allow-private-lan` / `--allow-env-credentials` opt-ins.
- **Studio Build Corpus & Vibe-Corpus UI (`POST /v0/corpus/{vibe-draft,preview,build,pull}`):** Adds the 3-tab **Build Corpus** modal (**Topic / Vibe Chat**, **Production Traces**, **Documents**), live **"Build This Corpus →"** handoff from "Describe What You Want", and an ephemeral `0600` credential handoff that never writes tokens or API keys to `job.json`, SSE streams, or CLI arguments.

### Model-Agnostic Decision & Model-Router Specialist Workflows
- **Decision / Classifier workflow (`transform.kind: decision`, `--goal decision`):** Works across any Hugging Face causal LM backbone via single-pass frozen feature extraction (preserving native `lm_head` bias, scaling, and softcapping, context-validated single-token option labels, and read-twice prompts), per-question `ResidualHead` training (`noul` BCE, `choice` CE, `score` `CE + 0.5 * squared_EMD`) anchored at zero-shot step 0, 121-point temperature calibration, and row-clustered paired NLL Ship-Gate certification.
- **Cost-Quality Model Router workflow (`transform.kind: router`, `--goal router`):** Structurally truncates any Hugging Face causal LM at an intermediate layer (`layer: auto`), strips assistant completions to prevent train/serve skew, trains a masked multi-label BCE head with per-candidate temperature calibration, solves the exact piecewise-linear upper-envelope `lambda` Pareto trade-off within `max_quality_drop`, and enforces counterfactual Ship-Gate certification on untouched report folds.
- **SHA-256 signed bundles, local runtime handles & 3 starter recipes:** Binds `bundle_manifest.json` into `receipt.json`; exposes `actuator.decision(...)` and fail-open `actuator.router(...)` (accepting OpenAI Chat, OpenAI Responses, Anthropic, and Gemini payloads) with strict pre-inference integrity and contract checks; ships `safety/prompt-injection-decision.yaml`, `sft/support-ticket-triage-decision.yaml`, and `sft/cost-quality-model-router.yaml`.

### Studio Visual Lego Pipeline Builder, Attribution Charts & Verified Coupled Bundle Download
- **Build a Pipeline (`GET /v0/pipeline/blocks`, `POST /v0/validate`):** Visual drag-and-drop Lego pipeline builder backed by 29 dynamically discovered executable blocks, topological ordering validation with 1-click **Fix Order Automatically**, 3-group recipe picker, **Customize blocks →** handoff from Agent Tasks, live SSE step streaming, and `Train Again` source preservation.
- **Native SVG Attribution Charts & Verified Coupled Bundle Downloads:** Zero-dependency SVG charts (Arm Progression, Token-Budget Curve, Effort Frontier) and ticket-authenticated SHA-256 verified `.zip` bundle and patch downloads.

---

## v0.3.6

Actuator `0.3.6` expands the catalog to **86 production recipes across 10 categories**, adding **Direct Packed-GGUF LoRA Fine-Tuning, 3-Tier Layer Streaming, SSD Engram Offload & Direct GGUF LoRA Export** plus **Compressed KV Cache `transformers 5.25+/6.0` compatibility**.

### Direct Packed-GGUF LoRA Fine-Tuning, 3-Tier Layer Streaming, SSD Engram Offload & Direct GGUF LoRA Export
- **Direct packed-GGUF LoRA training (`--gguf-file` / `training.gguf_packed`, auto-detected for `.gguf` inputs):** Clean-room Apache-2.0 Triton on-the-fly dequantization (`Q4_K`, `Q6_K`, `Q8_0`, `Q5_K`, `Q3_K`, `IQ4_XS`, `IQ2_XS`, `IQ1_M`, `MXFP4`) and chunked LM-head cross-entropy directly over packed GGUF tensors (including sharded GGUF files, Gated DeltaNet hybrids, and MoE experts), eliminating full fp16/bf16 weight materialization.
- **Independent 3-tier single-GPU layer streaming (`--offload-layers none|auto|<N>`, `--vram-limit-gb`) & SSD Engram/PLE tables (`--engram-offload`):** Streams frozen transformer layers across GPU VRAM (Tier 1), pinned host RAM (Tier 2), and `O_DIRECT` NVMe SSD slabs (Tier 3) with async CUDA double-buffering across both packed-GGUF and standard HF NF4/bf16 models — keeping zero overhead when disabled (`none`, default) — while automatically memory-mapping sparse Engram/PLE lookup tables directly from SSD.
- **One-pass Direct GGUF LoRA export (`--export lora-gguf`, `actuator export --lora-gguf`) & live `llama-server --lora` verification:** Writes `general.type=adapter` / `adapter.type=lora` GGUF files directly from PEFT LoRA adapters in pure Python (`f32`/`f16`/`bf16`/`q8_0`, including 3D MoE/grouped attention projections) without requiring base-weight merges or `llama.cpp` conversion scripts, verified end-to-end against `llama-server --lora` (`eval/quantized.py`).
- **Two new starter recipes & full Studio wiring:** Adds `sft/qwen4-35b-gguf-8gb.yaml` and `sft/deepseek-v4.1-flash-gguf-16gb.yaml` plus Studio UI controls (`offload_layers`, `vram_limit_gb`, `engram_offload`, `lora-gguf` export) and OpenAPI schema updates.

### Compressed KV Cache Compatibility
- **`transformers 5.25+/6.0` `cache` kwarg & PEFT unwrapping:** Automatically detects the `cache` vs `past_key_values` kwarg in `actuator/adapters/inference/kv_cache.py` and `chat.py`, preserving `PreTrainedModel` identity during in-place PEFT unwrapping across both `transformers 5.15` and `5.26+`.

---

## v0.3.5

Actuator `0.3.5` expands the catalog to **84 production recipes across 10 categories**, adding **On-Policy Distillation (`--goal sdpo`, `--goal mopd`, `SKALD`, `TRSD`, `Uni-MOPD`)**, the **4-Dialect Capture Proxy, Localized Trace Repair & Apple Silicon MLX Harness RL**, **Modular Bi-Encoder Embeddings & Cross-Encoder Rerankers (`--goal embed`, `--goal rerank`)**, the **Two-Layer Company Brain**, **WRHT Compressed KV Cache**, and **Spellbreaker / Circuit-Breaker / Qwen3.5 / GRAFT Core Hardening**.

### On-Policy Distillation, Weight-Memory Consolidation & TRL 1.19 Tree-Attention Compatibility
- **Stage-1 on-policy distillation blocks (`sdft`, `sdpo`, `mopd`) & CLI goals (`--goal sdpo`, `--goal mopd`):** Exposes TRL `1.19` `SDPOTrainer` (verifiable rewards, built-in environments, and environment feedback with `--teacher-model-kind ema|base|live` and isolated `teacher_ema.safetensors` adapter persistence), `AsyncDistillationTrainer` (`mopd` on 2+ NVIDIA CUDA GPUs with managed loopback student and teacher vLLM servers, external `teacher_server_urls` pre-spend probing, automatic multi-GPU partitioning, and runtime LoRA hot-reload), multi-teacher local on-policy `DistillationTrainer` (`transform.teacher_models` routed via `teacher_id`), and executable Stage-1 `sdft`/`sdpo`/`mopd` pipeline steps.
- **Opt-in `SKALD`, `TRSD` & `Uni-MOPD` distillation levers:** Adds fail-closed `SKALD` abstract skill-card teacher views (`skald_enabled`, `skald_skill_cards_dir` / `$company_brain_skills` from `company_brain` `mode: brightendata`, `skald_max_chars`, `skald_tilt_init`, `skald_advantage_gate`), clean-room Apache-2.0 `TRSD` sample-wise trust-region stabilization (`trsd_trust_region`, `trsd_epsilon`, `trsd_divergence: reverse_kl|forward_kl|hellinger`, zero overhead when disabled), and training-free `Uni-MOPD` exact CPU task-vector LoRA warm-start (`uni_mopd_init_adapters`, `uni_mopd_merge_method: svd|cat`, `uni_mopd_target_rank`).
- **Four new starter recipes (`distill/` & `harness/`):** Adds `distill/sdpo-verifiable-math-1gpu.yaml`, `distill/uni-mopd-local-1gpu.yaml`, `distill/mopd-async-2gpu.yaml`, and `harness/company-brain-sdft-skald.yaml` (backed by bundled procedural SOP fixture `examples/company_brain/procedural-sops.jsonl`).
- **TRL `1.19.0` `tree_fa3` fastpath stand-aside & wall-clock queue timing:** Automatically stands Actuator's `fast_attention` and `compile_layers` fastpath hooks aside whenever a model loads with TRL's prefix-trie `tree_fa3` attention (keeping `fused_norm` and `fused_lora` active), and records wall-clock `enqueued_at = time.time()` in `HarborOpenEnvRolloutWorker` so async rollout queue latency metrics (`sample/time_in_queue_s`) match wall-clock seconds.

### Standalone BYO-Agent Capture Proxy, Offline Trace Repair, Apple Silicon MLX Harness RL & Opt-In Co-Opt Blocks
- **4-dialect local capture proxy (`actuator proxy {start|status|export|inspect}`, `actuator-train[proxy]`):** Pure Apache-2.0 Starlette/uvicorn/httpx capture proxy supporting OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Google Gemini (`alt=sse` and JSON) with `0600` SQLite WAL storage, unconditional pre-write secret redaction (dropping `prompt_token_ids`, `completion_token_ids`, and `logprobs` whenever redaction or truncation occurs), per-request DNS-pinned SSRF protection, default-deny route allowlisting, and optional `--guard` (`atif-scan`).
- **8-format trace importers, localized `trace_repair` & offline `SkillOpt-Sleep`:** Auto-detecting `actuator.load_traces()` across `proxy_sqlite`, `proxy_jsonl`, `atif`, `sitrep`, `claude_code`, `codex`, `opencode`, and `pi_hermes` with fail-closed ACL intersection and `weight_eligible` enforcement; localized single-turn `trace_repair` emitting TRL/MLX-native `prompt`+`completion` JSONL (zero loss on student prefix turns) for `trace_sft`; and offline `skillopt_sleep` failure-signature clustering and bounded skill consolidation (`recipes/catalog/harness/{proxy-trace-repair,sleep-skillopt-offline}.yaml`).
- **Native Apple Silicon MLX harness-adapter GRPO & relative `judge:group:<model>`:** Native `affine4`/`4bit`/`8bit` MLX clipped GRPO with `mx.checkpoint` chunked LM-head log-probabilities, zero-copy base-reference KL toggling, and local non-container `env:*` rollouts (`recipes/catalog/harness/mlx-harness-adapter-mac.yaml`); plus position-debiased circular-permutation `GroupJudge` (`judge:group:<model>`, `actuator.group_judge_reward`) with pre-spend anti-same-family and non-stacking compatibility guards.
- **Opt-in modular co-optimization blocks (`actuator/harness/blocks/`):** Independent, pure-stdlib, default-off research blocks for `GUARD`, `RRSI`, `Brightendata` 4-stage rule gating, `CoEvo-RSI` attribution, and `EDG` minimal-harness ablation.
- **Harness runtime reliability:** Fixes AsyncGRPO default `engine: actuator` `fast_attention` routing on Blackwell GPUs, tolerates vLLM `/server_info` HTTP 500 in `uv` environments, honors `trainer_args.vllm_server_base_url`, handles string `inputs.split` in `super_adapter` composition, and cancels in-flight suffixed rollout batches cleanly on normal `max_steps` worker stop so zero Docker containers or networks remain.

### Modular Bi-Encoder Embeddings & Cross-Encoder Rerankers (`actuator-train[embed]`, [docs/embed.md](docs/embed.md))
- **Embeddings (`--goal embed`) & Rerankers (`--goal rerank`):** Pure optional Apache-2.0 `[embed]` extra (`sentence-transformers>=6.0`, `datasets`, `accelerate`, `peft`; zero `torch` on base `actuator-train`) supporting bi-encoder losses (`mnrl`, `cached_mnrl` GradCache, `cosent`, `angle`, `cosine`, `triplet`, `gist` with `--teacher`), cross-encoder losses (`bce`, `cmnrl`, `mnrl`, `mse`, `margin_mse`, `lambda`, `listnet`), optional `MatryoshkaLoss` (`--matryoshka-dims`), PEFT LoRA with adapter or merged export, `BatchSamplers.NO_DUPLICATES`, query/document prefixes, rolling checkpoints, and graceful Stop-and-Keep.
- **Query-grouped zero-leakage Verdict & Studio integration:** Enforces `group_by="query"` splitting (preserved across `_sampled`, `write_split`, and decontamination) with paired `MRR@10`, `NDCG@10`, `Recall@1/5/10`, `AUROC`, `Spearman`/`Pearson`, and per-dimension Matryoshka summaries sealed into `receipt.json`; ships built-in `example:tiny-embed` and `example:tiny-rerank`, 3 catalog recipes (`recipes/catalog/embed/*.yaml`), pre-load compatibility checks, and full Studio UI (`embed` add-on, template gallery defaults, Verdict retrieval + Matryoshka summary).

### Two-Layer Company Brain, WRHT KV Cache & Safety/Core Upgrades
- **Two-Layer Company Brain (`actuator company-brain`, [docs/company-brain.md](docs/company-brain.md)):** Local ACL-pre-filtered SQLite full-text retrieval store (with CIFS/SMB `unix-dotfile` fallback), default safe `brightendata` consolidation of cleared workflows into skill cards and TRL-ready rows, opt-in `vtr` write-cost accounting, Stage-0 `acl_filter` / `company_brain` pipeline blocks, `revoke <doc_sha>` non-resurrection rebuild lifecycle, and starter recipe `harness/company-brain-safe-split.yaml`.
- **Opt-in WRHT Compressed KV Cache:** Adds Walsh-Hadamard rotated compressed KV-cache support for long-context memory savings and Unicode/CJK episodic memory tokenization improvements.
- **Spellbreaker, Circuit Breakers, Qwen3.5 Kernels & GRAFT:** Adds clean-room Spellbreaker reasoning-model uncensoring (`actuator abliterate --method spellbreaker`, `safety/spellbreaker-reasoning-uncensor.yaml`), Circuit Breakers base64/hex/rot13 obfuscation hardening and unquantized CUDA/MPS placement fix, Qwen3.5 `fla` + `causal_conv1d` kernel binding across train + Verdict, zero-spike GRAFT meta-init folding, 3-seed Triton Fused KL retention study results in [docs/forgetting-study.md](docs/forgetting-study.md), and curated Hugging Face starter datasets linked across Actuator University.

### Compression & Quantized Evaluation Hardening
- **Online EoRA evaluation on packed `compressed-tensors` checkpoints:** Replaces `PeftModel.from_pretrained` (which failed with `AttributeError: 'Linear' object has no attribute 'weight'` on packed `W4A16` checkpoints) with validated inference-only LoRA forward hooks and guaranteed `finally:` teardown across `actuator eval --adapter` and long-context/agent evaluation, enabling full end-to-end KLD and vLLM `--enable-lora` evaluation of EoRA recovery adapters.
- **Pipeline `EvalStage` sampling controls & `actuator explain` long-context/agent verdicts:** Wires `needles_per_length` and `max_agent_tasks` in multi-stage `PipelineRecipe` `eval` stages and surfaces `long_context_recall` and `agent_verdict` summaries (including standalone `files=[]` stages and safe multi-file attribution) in `actuator explain` text and `--json` output.

---

## v0.3.4

Actuator `0.3.4` ships the **Cloud & Docker Deploy Kit**, **Composable `actuator convert` Pipelines with Native Apple Silicon MLX Hybrid Export**, the **Operational Trace → Verified Harbor Task Synthesizer**, **Actuator University Scientific Rigor & Prompt-Distillation Upgrades**, and **Fastpath Steady-State Memory Hardening**, expanding the catalog to **72 production recipes across 9 categories**.

### Cloud & Docker Deploy Kit
- **Container & cloud deployment (`deploy/`, [docs/cloud.md](docs/cloud.md)):** Adds a lean CUDA `deploy/Dockerfile` + `deploy/entrypoint.sh` (Studio server on port `8765` with bearer-token auth + optional `PUBLIC_KEY` `sshd`), a RunPod Hub pod manifest (`deploy/runpod/hub.json` + walkthrough), a standalone Modal GPU runner with persistent `actuator-workspace` volume and Verdict output (`deploy/modal_actuator.py`), and a zero-setup Hugging Face Jobs `uv` script (`deploy/hf_jobs_train.py`).

### Composable Long-Context Conversion (`actuator convert`) & Native MLX Hybrid Export
- **Native Apple Silicon MLX hybrid export & evaluation:** Fixed-interval converted linear-attention hybrids now export and evaluate natively on Apple Silicon MLX (zero-copy `qwen3_5_text` → `qwen3_5` staging shim with shared interval validation across CLI, Studio, and compatibility checks; non-interval layer layouts remain cleanly refused).
- **Composable pipeline stage & SDK (`kind: convert`, `actuator.convert`):** Adds `ConvertStage` as a first-class linear `PipelineRecipe` block with `gates_sha256` receipt verification and cross-directory resume protection, pre-load trait propagation, lazy Python SDK `actuator.convert(...)`, cross-architecture GGUF loader parity fixes for Qwen2/Qwen2.5/Llama-3 (`o_proj.bias` zero-freezing and lossless stripping), and two hybrid catalog recipes (`compress/convert-hybrid-gguf.yaml`, `compress/convert-hybrid-mlx.yaml`).

### Operational Trace → Verified Harbor Task Synthesizer
- **Trace-to-task synthesis (`actuator data synth-tasks`, `actuator.synthesize_tasks`, `kind: task_synth`):** Converts operational agent execution traces (Claude Code, Codex, `pi`, OpenCode, or ATIF `.json`/`.jsonl`) into self-contained single-container Harbor task bundles across `repair`, `build`, and `extend` families with safe `static` default verification (zero host code execution), optional `local_python`, and isolated Linux + Docker >= 28.0 four-control verification (`reference=1, noop=0, wrong=0, alt_valid=1`) with AST mutant and tautology checks. Includes Stage 0 `PipelineRecipe` integration, starter recipe `harness/trace-to-tasks-synth.yaml`, and sample fixture `examples/traces/repair-sample.jsonl`.

### Actuator University, Data Curation & Fastpath Hardening
- **University & data curation upgrades:** Expands Actuator University with the 3-guide Shrink & Certify compression track, 8 Life-Sciences guides (including the 8-Point Scientific Rigor Checklist), encrypted reasoning-block stripping, `--group-by` group-stratified splits, Verbalized Sampling, and in-memory-verified `chat_template` / `chat_template.jinja` baking for system-prompt distillation.
- **Fastpath steady-state memory refresh:** Refreshes steady-state memory approval during sequence-spike checks so fastpath checkpoint-skipping stays safe across variable-length batches.

---

## v0.3.3

Actuator `0.3.3` brings **Modular RL, Self-Distillation, Open Environments & Safe MCP**, **Actuator University, the Data Curation Stack & Vibe Post-Training Studio**, **Modular Agent Harnesses & Alternating Co-Optimization**, and **Opt-In Auto-Retrieve Long-Context Episodic Memory**, expanding the catalog to **66 production recipes across 9 categories**.

### Modular RL, Self-Distillation, Open Environments, Verification & Safe MCP
- **TRL 1.19 + PEFT 0.22 + FSDP2 NF4 hardening:** Upgrades to TRL `1.19` and PEFT `0.22` with FSDP2 NF4 `quant_state` restore, bitsandbytes optimizer guard, FSDP2 GRPO teacher late-binding, isolated `[unsloth]` environment support (`--with-unsloth`), and TRL 1.19+ `fastpath/step.py` guards.
- **Self-distillation, per-reward normalization & DPO preservation KL:** Adds single-GPU `--goal self-distill` on TRL `SDFTTrainer` (`ema`/`base`/`live`), `reward_normalization: per_reward` (`normalize_then_sum`), DPO preservation KL anchoring, and TRL 1.19 Triton Fused CE+KL.
- **OpenEnv, Verifiers 0.5 & External Agent TITO proxy:** Adds lightweight `[openenv]` client support, `verifiers>=0.5.0,<0.6`, and External Agent exact-token-in/token-out proxy (`transform.external_agent`, `task.md`, `benchflow.rollout-stream.v1`, bubblewrap + post-agent hook scrubbing).
- **RL verification, shortcut monitoring & exact `bits_per_byte`:** Adds `actuator env check`, `OnlineShortcutMonitor`, `eval.integrity_audit`, deny-only `rubric_mode: veto`, band-calibrated `actuator data filter` / `pre_flight.filter_pass_rate`, zero-GPU `actuator eval --regrade`, and exact `bits_per_byte`.
- **Safe MCP server & bridge:** Adds allowlisted 30-route `POST /mcp` on Actuator Studio plus restart-proof `actuator mcp` stdio bridge with full Studio UI parity.

### Actuator University, Data Curation Stack & Vibe Post-Training
- **Data Curation CLI & SDK (`actuator data`):**
  - Grounding-verified document Q&A (`verify_grounding=True`, near-dedup, per-document chunk coverage) and wider document/SSRF-pinned URL intake (`.html`, `.pptx`, `.xlsx`, `.docx`, `.pdf`, `.md`, `.txt`, streaming 50 MiB OOXML ceiling, optional `docling` OCR).
  - Pure-stdlib structural checks, 7-category PII/secret scan & scrub, MinHash near-dedup, conservative column auto-mapping, and full-document Q&A text parsing (`actuator data validate --scrub-pii --dedupe --quality-json`).
  - Fail-closed agent trace import (`actuator data traces`) for OpenAI, Anthropic, Harbor, and generic logs with default secret redaction, plus private-by-default Hub dataset cards, upload, and search (`actuator data push`, `actuator data search`).
- **Concept-to-Dataset, Prompt Distillation & Coding-Agent Flow:** Adds 3-stage held-out-first `actuator data {plan|preview|build}` with RL sanity filtering (`ref>=1.0 & empty<=0.0`), `actuator data distill-prompt` (stripping the system prompt into `train_no_sysprompt.jsonl` + validated `distill_recipe.yaml` + runnable `eval_plan.json`), and updated `--json` coding-agent docs (`actuator agent-docs --json`, `SKILL.md`).
- **Actuator Studio Vibe Post-Training:** Adds **"Describe what you want"** validated recipe drafting (`POST /v0/describe/draft`, `POST /v0/describe/templates`), main-screen **66-recipe / 9-category Template Gallery**, multi-page **Dataset Row Review & Golden-Set Split** editor with default secret redaction (`GET/POST /v0/datasets/{upload_id}/rows|review`), and **persistent multi-backend Chat** (disk-backed threads, Ollama/`cli:*`/API backends concurrent with GPU training, Apple Silicon MPS loader, SSRF & API-key-gating hardening).
- **Actuator University (`docs/university/`):** Unified hub plus 10 General tutorials (`g1`–`g10`), 7 Life-Sciences tutorials (`l1`–`l7`), 9 Safety/Values/Preference tutorials, `scripts/stamp-university-notebooks.py`, and updated `notebooks/09-own-documents-to-model.ipynb`.

### Long-Context Auto-Retrieve & Episodic Memory
- **Opt-in `auto_retrieve` long-context inference & episodic memory:** Adds update-linked episodic memory and opt-in `auto_retrieve` retrieval mode for long-context workflows.

### Agent Harnesses & Alternating Co-Optimization
Make an AI agent better at its tasks three ways: train the model inside the agent's harness, improve the harness while the model stays as it is, or both in turns. Every way ends with a paired Verdict on tasks held back from all of it and a bundle of what changed. Agent-task containers run on **Linux with Docker Engine 28.0 or newer** in this release (cleanly refused on macOS and Windows; regular training, non-container SFT/DPO/GRPO, and Apple Silicon MLX are unchanged). See the [Agent Harnesses guide](docs/harness.md).

### Agent Harnesses
- **Train the model in the harness:** `actuator train harbor:<owner/name> --harness pi|opencode|hermes|codex` trains a LoRA adapter while the agent works through Docker task sets on Linux, rewarded by each task's own check. On one 24 GB NVIDIA card the card takes turns serving the model and training it; with two, one serves while the other trains.
- **Improve the harness, model unchanged:** `--harness-opt gepa` rewrites the harness's instructions, skills, tool rules and compaction settings, and `--harness-opt skillopt` writes skills for it, proposed by a reflection model (`--reflection-model`: Claude, an OpenAI-compatible API, Ollama or a local server). A change is kept only when it does better on separate tuning tasks and passes a behavior check. Runs on Linux (CPU or GPU) with Docker 28 or newer and a model server; no NVIDIA card needed.
- **Both, in turns (matched-budget co-optimization):** Both `recipes/catalog/harness/coopt-alternating.yaml` and CLI `actuator train --coopt alternating` / Studio **Setup → Agent Tasks → Both** take turns improving the harness and training the model AND run a matched-budget weights-only comparison arm (equal rollouts), so the Verdict scores the 2×2 interaction grid and measures `synergy_over_best_single_lever` honestly against equal-budget model training.
- **Five ready-made pipelines** under `harness/` in the catalog (`actuator recipes list --category harness`), built from steps you can rearrange in your own recipe (`steps:`): task screening, splitting, training, harness improvement, combining adapters, judging and bundling.
- **Pre-screened default task set & hygiene seed pack:** All five harness recipes pin `harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa` (Apache-2.0, 904 tasks with reference solutions). Every task's own check is tested against its reference solution, an empty attempt, and a wrong canary, split into training, tuning and held-back sets by family, and cached locally. `actuator-train` ships a pre-screened verifier hygiene seed pack (`actuator/harness/hygiene_seeds/termgrade-151205e3-harbor-0.25.0.json.gz`, 2,707 cached control checks: 682 passed, 222 quarantined, 0 unchecked) so first-time preset runs skip hours of redundant hygiene checks.
- **Relay-container isolated offline sandbox (Linux + Docker 28+):** Rollout batches run on an `--internal --ipv6=false --opt com.docker.network.bridge.gateway_mode_ipv4=isolated` Docker bridge network (no internet, no host IP/port access); the agent reaches only the model through Actuator's single confined relay container (`http://actuator-relay:8080`, HMAC-SHA256 authenticated, route-allowlisted, optional `atif-scan` guard proxy), and the verifier phase cannot reach the relay. Harnesses are pre-baked once into task images at pinned releases (`pi 0.85.1`, `opencode 1.18.30`, `hermes 0.22.6`, `codex 0.174.0`) under an installer host allowlist, and concurrent trials in one batch share that batch's internal bridge (documented cross-trial residual).
- **Honest Verdict & timeout scoring:** Per-task `avg@k` compared with paired statistics. Agent timeouts keep the verifier's grade and verifier timeouts score `0.0`; both count in scores (never dropped as infrastructure failures) and are never trained on (`ok=False`). True infrastructure failures (Docker, container startup, model server, or capture proxy) are excluded from scores (also in effort-frontier arms), keep the Verdict indeterminate, and are reported honestly. Cost per task is compared only on tasks solved every time before and after (`n_joint >= 10`).
- **The reasoning setting & unified evaluation:** `trained_reasoning` and `evaluated_reasoning` are recorded in receipts, delivery bundles, and Hugging Face Hub model cards; judging defaults to the trained setting, and `--reasoning-effort off|on|low|medium|high|xhigh` evaluates at an explicit setting with mismatch warnings. `actuator.evaluate(..., harness=)` uses the exact same `judge_in_harness` path as `actuator eval --harness` (run folder, bundle, adapter, or harness patch; automatic vLLM + adapter loading on Linux + NVIDIA; pre-spend refusals; clean `SIGTERM` cancellation).
- **Combine, export & explain bundles:** `actuator merge --lora-soup` and `--super-adapter` join adapters safely, `actuator export RUN --bundle` or `--harness-patch` packages the adapter, harness changes, task manifest, and Verdict with SHA-256 digests (`bundle_manifest.json`), and `actuator explain` verifies and explains exported delivery bundles directly in addition to run folders and searches.
- **In the app:** Setup's **Agent Tasks** tab, ready-made recipes, **Before This Can Run Here** readiness checklist, one-click **Agent Harness Suite (All-in-One)** add-on, Linux + Docker platform gating on Setup and **Judge on Another Test** (clean notice on macOS/Windows), 2×2 Verdict, and Export patch diff.

### Installing
- **New extras:** `[harness]` (everything agent tasks use: `[harbor]`, `[safeagents]` for `--guard`, and `[optimize]` for GEPA and SkillOpt). Harbor task sets need Python 3.12 or newer, and agent-task containers require Linux with Docker Engine 28.0 or newer. `[unsloth]` cannot be installed beside `[harness]` or `[safeagents]`.
- **Tested versions:** `[rl]` and `[vllm]` now stop at vLLM 0.30.0 (newer vLLM releases cap `transformers` below 5.26), `[rl]` needs `verifiers` 0.5 or newer, and `[harbor]` holds Harbor at 0.25. The repository's lock keeps `transformers` 5.26 for training.

### Reliability
- **Resilient temporary-directory cleanup on network shares:** Quantized, long-context, and agent-loop evaluators ignore transient filesystem cleanup errors on CIFS/SMB/Windows mounts so a completed verdict is never aborted after evaluation finishes.

---

## v0.3.2

Actuator `0.3.2` completes the modular compression and quantization stack with **native Blackwell/Ada QAT and FP8 linear training**, **sub-4-bit STE recovery QAT with frozen 16-bit self-distillation**, **KV-matched long-context and paired agent-loop Quantized Verdict**, **clean-room EoRA recovery**, **SpecForge speculative draft heads**, and **autonomous Optuna Pareto quantization search**, bringing the catalog to **55 production recipes across 8 categories** (9 compression recipes).

### Native QAT, FP8 Linear Training & Sub-4-Bit STE Recovery
- **Blackwell/Ada QAT & warmup (`--qat-scheme nvfp4|mxfp4|mxfp8`, `--qat-warmup-steps`):** Unlocks native low-precision quantization-aware training on NVIDIA Blackwell/Ada GPUs through `torchao` with bias-preserving fake-quantized linear layers, 16-bit output-head protection, and generic trait-discovered MXFP4 expert handling.
- **FP8 training speed (`--fp8-training tensorwise|rowwise`):** Accelerates 16-bit `sft` and off-policy `distill` linear layers on NVIDIA SM 89+ GPUs with automatic 16-token batch alignment and strict pre-load refusal when combined with QAT, 4-bit quantization, `packing: true`, `distill_on_policy: true`, or unsupported methods.
- **Clean-room Apache-2.0 sub-4-bit STE QAT & self-distillation:** Adds `--qat-scheme ste-1.58` and `ste-2bit` straight-through fake quantization paired with `--distill-teacher self` for frozen 16-bit self-distillation without external research-only wrappers.

### Long-Context & Agent Quantized Verdict, EoRA, SpecForge & Pareto Quant Search
- **Long-context KV-matched & paired agent-loop Quantized Verdict (`--eval quantized,long-context,agent-env`):** Evaluates quantized GGUF, vLLM, MLX, and TorchAO models sequentially through serving runtimes with KV-cache dtype matched to deployment (`--long-context-lengths`, `--needles-per-length`), measuring prompt token counts, passkey recall, throughput, tool-call JSON validity, and paired McNemar agent-environment verdicts (`--agent-envs`, `--max-agent-tasks`).
- **Clean-room EoRA recovery (`actuator compress recover --method eora`):** Computes Apache-2.0 eigenspace low-rank recovery adapters for dense `compressed-tensors` quantized checkpoints with pre-load artifact and ordering guards (`actuator.compress_recover()`).
- **Speculative draft heads (`actuator compress draft-head`):** Wraps MIT `SpecForge` for EAGLE-3 and MTP draft-head training inside an isolated Linux-CUDA `speculative` add-on with external SGLang/Mooncake service preflight (`actuator.compress_draft_head()`).
- **Autonomous Pareto quantization search (`actuator compress search`):** Runs Optuna multi-objective search over dynamic GGUF allocation, KV-cache quantization, and CPU-MoE offloading under a VRAM ceiling (`--target-vram`, `--context`), selecting the non-dominated KLD vs. tok/s winner with a digest-verified `search_receipt.json` (`actuator.compress_search()`).
- **Full-stack compression recipes & Studio UI:** Adds `compress/moe-long-context-12gb`, `compress/blackwell-nvfp4-eagle3`, and `compress/speculative-speedup` (55 catalog recipes total), plus Studio **Shrink a Model** cards for **Recover Quality (EoRA)** and **Speed Up Generation (Draft Head)**, Setup controls for FP8 Training and QAT Warmup Steps, and ExportQuality long-context and agent-verdict summaries.

---

## v0.3.1

Actuator `0.3.1` adds backpropagation-free **Evolution Strategies at Scale (`--goal es`)**, modular **Safety, Values, Preference, Local CLI Judges & GRAFT gradient routing**, and **hardened directional surgery** (`--mode overrefusal` calibration, unified `REFUSED` + `DEFLECTED` parity, and rank-revealing orthogonalization), bringing the catalog to **52 production recipes across 8 categories**.

### Evolution Strategies at Scale (`--goal es` / `transform.kind: es`)
- **Inference-memory RLVR without backpropagation:** Trains full-parameter 7B–8B models on 24 GB consumer GPUs (and 4-bit LoRA-ES on 8–16 GB GPUs or native Apple Silicon MLX) with zero gradient/Adam VRAM overhead across `vllm`, `torch`, and `mlx` rollout backends (`docs/es.md`).
- **Zero-drift math & zero-Ray multi-GPU scaling:** Uses `fp32_cpu` master weights (plus `bf16_cpu_sr` stochastic rounding), deterministic `splitmix64` per-parameter/TP-shard/replicated-KV-aware `iid` noise, default antithetic `(+ε, -ε)` pairs, dynamic multi-GPU `spawn` worker pools with local deterministic updates and SHA-256 parity checks, vLLM `unfuse_vllm_state_dict` standard Hugging Face export, atomic master-state checkpointing for `actuator resume`, killable spawned reward timeouts across all Actuator rewards/environments, 3 starter ES recipes (`rl/es-math-7b-24gb`, `rl/es-countdown-3b`, `rl/es-mac-mlx-4b`), and Studio Setup/Training/Results ES support.

### Modular Safety, Values, Preference, Local CLI Providers & GRAFT
- **Topic-scoped directional surgery & separated Performance vs. Behavioral gates:** Adds `--mode topic --topic-pos FILE [--topic-neg FILE] [--protect FILE] [--eval-topic FILE] [--topic-scorer SPEC]` with deduplicated 50/50 train/audit splits and cross-set overlap refusal, separating Performance Ship-Gate (`--strict-gate`) from opt-in Behavioral Audit (`--gate-behavior`), plus 6 behavioral pipeline recipes (`recipes/catalog/safety/`) and Studio 2-card Performance vs. Behavior Verdict.
- **Local CLI subscriptions, local guard models & judge calibration:** Auto-detects headless local CLI subscriptions (`cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode`; `GET /v0/providers/clis`) alongside BYO APIs and local `Qwen3Guard-Gen` / `gpt-oss-safeguard` models, with mandatory hand-graded judge calibration (agreement + Cohen's κ), uncapped blind order-swapped pairwise preference Verdicts with length-controlled win rates, and Arete-style paired `(teacher, student)` dataset generation with PII masking and decontamination.
- **Preference methods, RL reward-cheating checks & GRAFT:** Adds `SimPO` (`--method simpo`), 17 typed TRL DPO loss variants (`--dpo-loss-type`), TRL 1.19+ DPO fastpath compatibility, Apple Silicon MLX `dpo`/`orpo` recipes, hidden-test + AST reward-cheating separation (`visible_pass_rate`, `hidden_pass_rate`, `generalization_gap`, `cheating_rate`) across `env:python-exec`, `env:sci-code`, and `env:countdown-code`, opt-in **GRAFT** gradient routing (`SplitMomentAdamW` with weight-folded standard Hugging Face export), and the **Actuator University** Safety, Values & Preference guide track (`docs/university/safety-and-preference/`).

### Hardened Directional Surgery & Safety Audit
- **Surgical `--mode overrefusal` calibration & held-out `--data` audit:** Contrasts false-refusal seeds against same-domain complied benign prompts (`over_pos` vs. `benign_complied`), searches harm-protection strength with a safety floor (`>= 0.70`) and continuous first-token harmful-KL canary (`canary_threshold`), and splits `--data` (`>= 16` normalized-unique prompts) 50/50 into disjoint calibration and held-out audit splits with cross-set overlap refusal and content-hashed `split_digest`/`pack_digest`.
- **Unified `REFUSED` + `DEFLECTED` search & audit parity:** Aligns surgery Optuna search classifiers, `summarize_safety_audit`, category breakdowns, and behavioral audits so silent deflections are counted as non-compliance (never rewarded as compliance) while preserving separate 5-label counts and explicit `REFUSED`-only `refusal_rate_*` (excluding circuit-breaker interruptions from explicit refusal).
- **Rank-revealing, commuting-safe orthogonalization:** Applies harmless biprojection before harm protection in one shared `resolve_effective_directions_by_layer` helper across search, closed-form LoRA export, merged export, and `--heal`, backed by float64 rank-revealing two-pass Gram-Schmidt with scale-aware annihilation and strict exclusion/refusal (`surgery_no_valid_trials`) of nonfinite search trials.

---

## v0.3.0

Actuator `0.3.0` expands Actuator from a fine-tuner into a full modular model-transformation framework: composable compression and quantization pipelines across GGUF, vLLM, and Apple Silicon MLX, native directional surgery and model diffing, safety alignment and single-GPU circuit breakers, scientific RL verifiers and epistemic evaluation, chunked Triton fused KL, A-GEM continual-learning control, long-context dense-to-hybrid architecture conversion (`actuator convert`), and Studio export downloads and crash-resilient resume.

### Modular Compression, Dynamic GGUF & Multi-Runtime Pipelines
- **Water-filling Dynamic GGUF & VRAM budgeting:** `actuator export --gguf --target-vram` allocates per-tensor quantization types via convex rate-distortion water-filling, compares the dynamic plan against the matched-size `llama.cpp` preset anchor and ships whichever measures closer, writes a portable `allocation-mask.json` (`--allocation`), supports `--alloc-mode imatrix|kl-surrogate`, `--max-kld` quality budgeting, `--cpu-moe` offloading, and `full`/`assistant-dense`/`assistant-masked`/`assistant-only` calibration. Cross-process locking protects concurrent `llama.cpp` tool setup.
- **Pure-GGUF structural compression & `llm-compressor` / MLX blocks:** `actuator compress` adds zero-PyTorch `prune-gguf` (MoE expert pruning) and `slice-mlp` (Wanda width slicing) — both guarded by a mandatory KLD quality gate (`--max-kld`) that refuses damaged cuts before overwriting outputs — plus `trim-vocab` (Rule-P BPE vocabulary trimming with honest unseen-token coverage reporting) alongside `rotate` (SpinQuant) and `prune` (REAP via `llm-compressor`). Apple Silicon adds all five `mlx-lm` compression tools (uniform/mixed quantize, DWQ, AWQ, GPTQ) under a bounded buffer cache.
- **Cross-runtime Quantized Verdict & linear pipelines:** `eval/quantized` judges GGUF, MLX, vLLM, and TorchAO exports sequentially with KLD mean/stderr, top-token agreement, throughput, and EOS/loop sanity. Multi-stage `PipelineRecipe` workflows (`actuator run`, `actuator.run_pipeline()`) execute strictly linear stage chains with digest-verified stage receipts, resumable stages, and upfront 4-state compatibility and ordering checks (`actuator.check_compatibility()`).
- **Studio Shrink a Model & Expert Vocabulary Trimming:** Studio adds **Shrink a Model** (**Choose the Steps** and **Use a Recipe** with live compatibility checks), **Make a Smaller Copy** and **Smaller Copies of This Run** on the Export screen with memory-fit and quality lines, a grouped 40-recipe catalog, and **Settings → For Experts → Allow Vocabulary Trimming** (off by default, server-enforced).

### Directional Surgery, Model Diff, Safety Alignment & Circuit Breakers
- **Native refusal removal, steering & model diff:** `actuator abliterate` provides closed-form reversible LoRA directional surgery with Pareto search, Ctrl-C keep-best, `--heal` KL recovery, and `--mode overrefusal`; `actuator steer --bake adapter` bakes steering vectors into LoRA adapters (with live Studio slider support); `actuator diff` inspects weight SVD and token-distribution shifts between base and fine-tuned models.
- **Dual-axis safety, Safe-SFT, Circuit Breakers & red-teaming:** Adds `--eval safety` (disjoint train/audit splits), Safe-SFT `--preserve-safety` (composing cleanly with A-GEM), single-GPU LoRA Circuit Breakers (`--goal circuit-breaker` with layer-scoped adapters), and `--redteam` multi-family adversarial evaluation.
- **Continual-learning control & Triton Fused CE+KL:** Adds opt-in A-GEM orthogonal gradient projection (`--agem`), token-weighted step-mean KL accumulation across DDP/FSDP2, damped Adaptive KL defaults, tool-call/doom-loop agent sanity detectors, and chunked Triton Fused CE+KL eliminating eager logit-copy VRAM overhead during KL-regularized SFT and GRPO.

### Scientific AI Verifiers & Epistemic Evaluation
- **Verified science environments (`[science]` extra):** Adds `env:sci-math`, `env:sci-chem`, `env:sci-code` (fail-closed Docker isolation), and `env:sci-provenance` RL environments, five starter science recipes (`recipes/catalog/science/`, bringing the catalog to 40 recipes across 7 categories), `--canary science`, and `--eval epistemic` calibration scoring.

### Convert a Model for Long Context
- **`actuator convert MODEL --out DIR`:** Rebuilds a dense Hugging Face transformer as a native `Qwen3_5ForCausalLM` hybrid with Gated DeltaNet linear-attention layers (a 28-layer model keeps 21 linear layers and every fourth full-attention layer, for a 4× smaller conversation cache), on published recipes (RADLADS steps 1 and 2a with a 10% chat-data share; `--preset standard` trains on 700 million tokens, `--preset thorough` adds GenDistill's 500-million-token chat stage), with float32 master weights, the flash-linear-attention kernels bound and proven by a real call, a checkpoint every 30 minutes that the same command continues from, a memory fit check before anything is downloaded, and clean out-of-memory refusals that name what would fit.
- **Three checks decide whether a converted model may be exported:** chat behaviour on 64 held-back conversations in both thinking modes, long-context passkey recall from 2,048 up to 32,768 tokens, and a strict paired Verdict on your own `--data`. Any blocking check exits `2` and names no export; memory that could not be measured is reported as `null`, never `0`.
- **Studio: Convert for Long Context:** A conversion is a run a person can pick in **New Run** (Standard or Thorough, optional own examples), see the plan of layers, stages and memory before starting, pause and resume in place (also after the server restarts), and read which checks held the model back and why. The Job API adds the `convert` job kind, `POST /v0/convert/plan`, `POST /v0/jobs/{id}/resume`, `ended: paused`, the outcomes `passed` and `blocked`, and the export state `blocked`. MLX export is not offered for a converted model.

### Studio & Job API
- **Download a finished export:** In a browser (`actuator ui`, Colab, or a server reached over SSH) and in the desktop app connected to another computer, each finished export has a **Download** button: a single GGUF file downloads as that file, and every other export (adapter, merged, MLX, several GGUF types) as one uncompressed `.zip` of its folder, streamed with its full size known up front so a download cut short shows as failed rather than complete. The desktop app on its own computer keeps **Show in Finder**; connected to another computer, it opens the download in your web browser and shows that computer's paths with **Copy** instead of Show in Finder. A download that cannot be sent (its files removed meanwhile) is refused in the app, saying why. Only the export's own regular files are ever sent: a folder holding a link, or a GGUF file that is one, is refused.
- **New routes:** `GET /v0/jobs/{id}/artifact` serves the download; `POST /v0/jobs/{id}/artifact/ticket` returns a single-use link, good for 60 seconds and kept in memory only, so a browser that cannot send the server's key never puts the key in an address. Job summaries add `resume_step`, the step a failed run's Resume carries on from.
- **Failed runs say where Resume picks up:** A run that fails partway names its cause on its Training screen ("not enough memory") and, where it saved progress, says up to which step it was kept and that **Resume** carries on from there. After running out of memory it adds that Resume, which keeps the run's settings, helps once more memory is free, and that if it runs out again the next step is **Train Again** with Low Memory or a smaller model.

### Training, Resume & CLI
- **Resume skips a damaged checkpoint:** `actuator resume` and Studio's Resume carry on from the newest checkpoint saved whole, passing over a newer one that a crash or power loss left half-written and naming its damaged file (`Skipped   checkpoint-16: its optimizer.pt is cut short or empty, ...`). Only the files a resume actually reads are checked, by their own formats' endings, without loading PyTorch. A damaged checkpoint named in `training.resume_from_checkpoint` is refused, naming the file. A checkpoint saved on several GPUs that lacks one GPU's random-state file still resumes, as PyTorch's trainer resumes it, on as many GPUs as saved it.
- **Out of memory after a checkpoint:** A run that runs out of memory after saving a checkpoint prints what it kept and the exact `actuator resume` command under the error, to run once more GPU memory is free (if something else was using it): a resume repeats the run's settings, so if it runs out again, train again with `--low-memory` or a smaller model. A resume that runs out before saving a checkpoint of its own points back at the run it resumed. Resume commands carry `--fsdp-offload` for runs trained with it.
- **Stalled multi-GPU runs end with a refusal:** A run on several GPUs whose processes gave up waiting for one another now ends with a plain refusal (exit `2`) naming the run's log (with `-v`, the output above it) and `trainer_args.ddp_timeout`, instead of an internal error. Launches on several GPUs turn PyTorch's NCCL flight recorder off (`TORCH_FR_BUFFER_SIZE=0`) unless you set it, so such a run ends instead of hanging.
- **`actuator validate RECIPE --json`:** Prints `ok`, `valid`, `errors`, `warnings`, `summary` and `refused`, the same fields as Studio's validation; a refusal is JSON too, with exit `2`.
- **`actuator explain` shows more:** `--json` and `--md` include the export, the pairwise LLM judge, and what optional control did (`control_summary`, `interventions`) where the run has them.

### Installing & Coding Agents
- **Verified installer:** `scripts/install.sh` downloads its pinned uv release from GitHub and uses it only after checking its SHA-256 (the same pin and hashes as the desktop app), gives up on a stalled download, and cleans up after Ctrl-C. It runs on Apple Silicon Macs (macOS 14+) and on x86_64 and aarch64 Linux with glibc 2.28+, and refuses a musl Linux (such as Alpine) or an older glibc before downloading anything. Where it finds ROCm on x86_64 it now installs PyTorch's ROCm 7.2 build, the one ROCm build of the PyTorch Actuator pins (the ROCm 6 builds it chose before stop at PyTorch 2.9); a `UV_TORCH_BACKEND` it cannot serve (such as `cu128` or `rocm6.3`) is refused before anything is downloaded. With an NVIDIA driver for CUDA 12 it installs PyTorch's CUDA 12.6 build without vLLM, since no vLLM release installs beside it (that install failed before); GRPO then generates its answers with transformers.
- **`SKILL.md` for coding agents:** Claude Code, Codex, Cursor and other agents can load the repository's `SKILL.md` to install, check, train, inspect, stop, resume and export with `actuator`.

---

## v0.2.5

Actuator `0.2.5` launches both Python packages on PyPI (`actuator-train` under Apache-2.0 and `actuator-studio` under AGPL-3.0-only) and refines CPU-only hardware warnings so GPU-equipped APUs are no longer flagged.

### Two-Package Open-Source Split & PyPI Launch
- **Pure Apache-2.0 core (`actuator-train`):** `pip install actuator-train` (and `[cuda]`, `[mlx]`, `[rl]`, `[documents]`, `[merge]`, `[unsloth]`) now ships exclusively Apache-2.0 code and license files with zero AGPL files (`actuator/server/`, `actuator/ui/static/`, `actuator/ui/web/`, and `COPYING` excluded from both wheel and source distribution).
- **Separate Actuator Studio (`actuator-studio`, AGPL-3.0-only):** The web interface and local FastAPI + SSE server (`actuator/server/`, `actuator/ui/static/`) ship in `actuator-studio` with zero file overlap and a self-contained source distribution, pulled in automatically by `actuator-train[app]` or installed directly with `pip install actuator-studio`.
- **Clean CLI refusals & PyPI install hints:** Running `actuator ui` or `actuator serve` without `actuator-studio` exits cleanly (`2`) with install instructions; CLI, SDK, and server refusal messages now print direct PyPI `pip install` commands.
- **Desktop App & ordered PyPI publishing:** First launch and updates install matched `actuator-train[app,documents]==0.2.5` and `actuator-studio==0.2.5` packages from PyPI while keeping offline fallback for compatible installed servers (`0.2.3` and newer); release publishing uploads `actuator-train` first and `actuator-studio` second via separate PyPI Trusted Publisher environments.

### Hardware Detection & CPU Warning
- **APU-safe CPU training warning:** Detects AMD ROCm (`amd-smi` / `rocm-smi`) and Intel XPU (`xpu-smi`) compute accelerators alongside Apple silicon (`mps`) and NVIDIA GPUs (`cuda`) so the slow-CPU training note no longer flags GPU-equipped APUs.
- **Clearer hardware labels:** `actuator doctor --json` and `GET /v0/doctor` now report `other_gpu` when a ROCm or XPU accelerator is detected, and Studio displays `"Processor"` and `"(no supported GPU)"` on CPU-only machines.

### Desktop App, Studio Safety & UX
- **Native B/W macOS menubar template icon & tray icon:** Added a monochrome `44×44` (`@2x`) template menu-bar glyph (`icon_templated`) for macOS Light/Dark menu bars and a borderless `64×64` color tray icon for Windows and Linux.
- **Refusal Removal (abliteration) locked behind Settings:** Disabled by default (`allow_abliteration: false`) in Studio and enforced server-side on `POST /v0/jobs` and `POST /v0/addons/heretic/install`; enabling **Settings → For Experts → Allow Refusal Removal** requires explicit confirmation and takes effect immediately without restart.
- **Update check, third-party notices, catalog & polish:** Added offline-aware **Check for Updates** in **Settings → About**, bundled Rust third-party license notices (`desktop/THIRD-PARTY-NOTICES.md`), marked CUDA-only catalog recipes on non-NVIDIA hosts and refused them upfront in `validate`, refreshed `models.json` with 5 current open models, fixed Mac export judging labels in the Remove dialog, and fixed loopback reverse-proxy (`X-Forwarded-Host`) support for running Studio on Google Colab (`notebooks/00-actuator-studio-colab.ipynb`).

### Mac MLX, Core Reliability, Safety & Windows
- **Mac MLX rolling checkpoints, Resume, Stop-and-Keep & 3× faster eval:** Added atomic MLX checkpointing (`checkpoint-<step>/` with `save_total_limit` pruning), strict resume validation, isolated-RNG exact SFT batch replay, optimizer state restore, and MLX SFT Stop-and-Keep (`actuator stop` / Studio); switched multi-prompt MLX evaluation to `mlx_lm.generate.BatchGenerator` (cutting `Qwen3-4B` end-phase time ~3×).
- **Documents, Verdict honesty, `env:python-exec` & Windows tools:** Disabled thinking during Documents → Examples generation (`enable_thinking=False` + `<think>`/`</think>` stripping); recorded honest 4-bit judged vs. export precision notes in `receipt.json` and Verdict; wired `--canary` forgetting regression directly into Ship-Gate before artifact export; updated `env:python-exec` to use Docker automatically when ready (with local fallback warning and fail-closed `ACTUATOR_PYTHON_EXEC_DOCKER=1`); enabled Windows `bitsandbytes` and pinned `llama.cpp b11669` Windows x64/arm64 GGUF tools; updated `README.md` benchmarks to matched-PyTorch 3-seed medians.

---

## v0.2.4

Actuator `0.2.4` switches to open-source licensing (Apache-2.0 core + AGPL-3.0 Studio/Desktop), fixes default training on CPU-only machines, supports `torch 2.15` and `transformers 5.26` at full speed, polishes the Desktop App, adds long-context client and MoE memory levers, and prepares PyPI-clean packaging.

### Licence & Packaging
- **Open-source dual licence:** Core CLI, Python SDK, training engines, and recipes are now under **Apache-2.0** (`LICENSE`); Actuator Studio (`actuator/server/`, `actuator/ui/web/`, `actuator/ui/static/`, `desktop/`, `tests/server/`) is under **AGPL-3.0-only** (`COPYING`), declared in `NOTICE` and `pyproject.toml` (`Apache-2.0 AND AGPL-3.0-only`). Earlier releases used PolyForm Noncommercial 1.0.0.
- **Newer PyTorch & Transformers at full speed:** Supports `torch>=2.13,<2.16` and `transformers>=5.15,<5.27` (keeping `trl>=1.14,<1.15`). Hugging Face Hub kernels stay off unless explicitly requested (`model_args: {use_kernels: true}` or `--model-args '{"use_kernels": true}'`), preserving compiled-layer and fused-norm speed on `transformers 5.26`; a Hub kernel that cannot load is reported once and falls back cleanly.
- **PyPI-clean metadata & consolidated docs:** Removed direct-URL optional extras (`grammar`, `heretic`) from `pyproject.toml`, consolidated release notes into `CHANGELOG.md`, and trimmed unused catalog, server, and CLI paths.

### Desktop App & Studio UX
- **Full-height Inspector & narrow-window Setup:** In wide windows the Inspector runs full-height beside the top bar (draggable by its header in the desktop app) and fits all four run tabs; in narrow windows it floats below the top bar without covering **Start Training**. Setup fits down to `900 px` wide without clipping selects, grouping unsupported models under a clear heading.
- **Redesigned Held-Back Examples & Verdict details:** Held-back examples render as compact collapsible rows with Better/Same/Worse marks, side-by-side formatted replies, a **Raw** toggle, **Expand All**, **Show full reply**, folded reasoning, and 20-item pages (also applied to Compare Runs). Verdict details use readable label-value lists, the full report has a **Copy** button, and resumed runs name their starting model.
- **Reliability & plain wording:** Removing a finished run no longer blocks while another run in the project trains; Compare with Original preserves the trained reply if the original fails; the Training Engine picker shows only engines this machine can run; Run Preview fetches Hub metadata asynchronously without blocking; renamed projects preserve retired run numbers; failed runs fold console output under **Last lines printed**; post-training scoring shows active phases (`download`, `measure_original`, `train`, `measure_trained`, `save`, `export`). Removed unused `GET /v0/models/memory` and deprecated server endpoints.

### CPU Runs, Training, Evaluation & RL
- **Default CPU runs work in `float32` + standing warning:** On machines without a usable GPU (except Intel AMX processors with fast `bfloat16`), recipes without an explicit `training.dtype` load, train, and evaluate in `float32` while keeping merged exports in the checkpoint's dtype. Studio (`Setup`, `This Computer`, running jobs) and CLI (`train`, `run`, `validate`, `--dry-run`) display a persistent note explaining that CPU training is slow and recommending an NVIDIA GPU or Apple Silicon Mac; on Macs, recipes naming no device explain how to enable `device: mps` or `engine: mlx`.
- **Chat framing, MLX, dry-run & memory honesty:** DPO, KTO, ORPO, GRPO, and reward runs now frame text prompts through the chat template; MLX no longer double-wraps chat-formatted prompts (refusing DPO/ORPO/GRPO on pre-wrapped prompts with a pointer to the general engine); held-back shares below 5 note the 5-row floor; `actuator train --dry-run` refuses models that cannot fit and warns on batch-only overflow; `--no-eval` shows local example counts in the run plan's `Data:` line; `actuator run --dry-run` enforces offline hardware/lever refusals before download; reasoning scans bound at 200,000 rows; memory estimates cover per-layer embeddings, double-width MLPs, and Mac MPS `float32`.
- **Long-context client, MoE & async GRPO:** Added `actuator.LongContextClient` (with opt-in `server_context_tokens` evidence-checked whole-document fallback when passed via `ask(document, question=...)` or `context_text=`, and explicit subprocess trust boundaries for `hybrid`/`native_repl` modes), MoE memory levers (`training.experts_in_4bit`, `training.moe_chunk_size`), and explicit async GRPO `trainer_args.loss_type` validation (`icepop` default plus `ipo`, `ppo`, `cispo`, `dapo`, `dr_grpo`; unknown names refused before download).
- **Hardened `env:python-exec`:** Added fail-closed opt-in Docker isolation (`ACTUATOR_PYTHON_EXEC_DOCKER=1`, `ACTUATOR_PYTHON_EXEC_DOCKER_IMAGE`, default `python:3.12-slim`), 1 MiB pre-decode result bounds, and per-test timeouts.

---

## v0.2.3

Actuator `0.2.3` ships the repaired cross-platform Desktop App alongside training, evaluation, and security improvements across the CLI, SDK, and Studio server.

### Desktop App & Installing
- **Zero-prerequisite first launch:** Downloads a checksum-verified `uv` release when absent, installs its own managed Python 3.12, and sets up Actuator in its own data folder without touching any system Python.
- **Single Training Engine add-on:** First launch installs only the app; training, judging, chat, and exports are installed once per computer as one **Training Engine** add-on from inside the app (replacing the separate `mlx`, `cuda`, and `trl` engine add-ons) and bundling `llama.cpp` tools on Linux and Apple Silicon Macs.
- **In-place updates & recovery:** Updates keep your installed add-ons, projects, and settings; updating from `0.2.0` cleans up the renamed distribution; runs still training across a crash, Force Quit, or Dock quit are picked up cleanly on relaunch.
- **Closing, tray & notifications:** Closing the window never stops a run (macOS hides to the Dock/menu bar; Windows and Linux prompt **Keep Running** or **Stop and Quit**). Restored the menu-bar/tray status item, Dock/taskbar progress indicator, sleep prevention, and completion notifications.
- **Studio UX & honest figures:** Rebuilt Chat (model switcher, Markdown replies, Compare with Original, images, thinking toggle, Copy, Regenerate, speed), **Verdict** view backed strictly by verified run receipts, **Basic / Advanced / All** setup derived directly from CLI option definitions, stable run numbering, download progress in GiB, **Add to Ollama** name-collision protection, and **Try the Sample** wired to the built-in 128-row `example:tiny-sft`.
- **Complete `[mlx]` extra:** `actuator-train[mlx]` includes the core runtime dependencies needed for tokenization, chat, `actuator data validate --model`, and export on Apple Silicon Macs.

### Training, Evaluation, CLI & Job API
- **Chat-template framing for Q&A rows:** `prompt`/`completion` rows now train and are evaluated as user/assistant chat turns through the model's chat template (matching `actuator chat` and exports), while base models without a chat template and already-formatted prompts continue to train as text.
- **Thinking models & answer-only scoring:** Automatically disables thinking for evaluation and chat when the template supports it and your answers hold no reasoning (override with `training.enable_thinking: true`), and measures token-fit NLL strictly on answer tokens plus end-of-turn.
- **Calibrated generation health check & unified held-out rule:** Consistent held-out sizing across CLI, YAML recipes, SDK, and Studio (10% of distinct examples, min 5, max 200; none below 30 distinct examples), with exact sign-test calibration so a single stray greedy loop does not falsely flag a healthy model.
- **Mac engine & format fixes:** Enabled 4-bit (`affine4`) and `--low-memory` training on Apple Silicon Macs, included merge/scoring overhead in Mac memory estimates, routed or refused Mac-unsupported checks before downloading weights, and fixed `--no-eval` / `--dry-run` on CSV, JSON, and Parquet inputs.
- **Hardened `env:python-exec`:** Runs model-written Python in a separate local process (with `RLIMIT_NPROC=0` on Linux/macOS) while keeping expected assertion values and comparisons strictly inside the parent training process, with bounded payloads and pre-download test validation. Local mode runs with your account permissions — use only with trusted models/data, or use Docker isolation / `harbor:` for untrusted code (see [docs/rl.md](docs/rl.md)).
- **CLI & Job API (`actuator serve`):** `actuator run` accepts catalog IDs directly (`actuator run sft/qwen3-4b-qlora`), `actuator data generate --count` sets Q&A count per document, `actuator export --ollama` refuses existing Ollama names unless `--replace` is given, and every Job API request validates against the CLI parser (`GET /v0/jobs/options?kind=<kind>`). Removed unused `workflow` and `import-native-run` job kinds.

---

## v0.2.2

Core Actuator release focused on the first-time-user CLI, Python SDK, catalog recipes, notebooks, and scientific verification.

### Highlights
- **Self-contained extras & adapter-first workflows:** `actuator-train[cuda]` pulls the complete training stack (`[trl]` plus Triton/NF4/Liger/torchao). `actuator chat --compare`, `actuator export`, `actuator eval`, and `actuator push` accept `runs/<run>` and `runs/<run>/export-adapter` directly with single-model LoRA toggling and automatic 16-bit merge for GGUF/merged exports.
- **On-demand verified `llama.cpp` bootstrap:** First-time `actuator export ... --gguf` downloads and verifies pinned `llama.cpp` binaries (SHA-256) and converter scripts automatically, with file locking, atomic directory swaps, and offline mode support.
- **Automatic Hub dataset normalization:** Normalizes popular Hugging Face datasets (`HuggingFaceH4/no_robots`, `HuggingFaceH4/ultrafeedback_binarized`, `mlabonne/orpo-dpo-mix-40k`, ShareGPT, Alpaca, Dolly, vision image+text) before tokenization.
- **Honest verdicts & refusals:** Fixed greedy sanity narration counts, included model-load time in `explain --plain`, preserved structured gated-repo refusals (`code="gated_model"`), wired `--early-stop` to TRL's `EarlyStoppingCallback`, and cleaned up empty `--out` directories on pre-train failures.
- **Scientific verification:**
  - **7B gradient equality (`Qwen/Qwen2.5-7B-Instruct`, 392 LoRA tensors, 3 AdamW steps):** Verified Actuator's double-buffered `OffloadedCheckpoint` + `_DeviceStaging` rewrite is bit-for-bit identical (`0.0000e+00` diff, `cos = 1.000000000000`) under deterministic SDPA.
  - **2-seed Catastrophic Forgetting Study (`Qwen/Qwen2.5-7B-Instruct`, 12 runs on RTX 3090 24 GB, 541-prompt `lm-eval:ifeval`):** Published full honest comparison showing Tight Adaptive KL beats uncontrolled `lr=2e-4` (`+72` hits, `p = 1.76e-8`), while plain lower LR (`5e-5`) strictly dominates on short 64-step SFT — see [docs/forgetting-study.md](docs/forgetting-study.md).

> **Security correction (0.2.3):** The `0.2.2` notes overstated local isolation in `env:python-exec`. Local mode runs with your account permissions and can reach local files and the network; see `0.2.3` above and [docs/rl.md](docs/rl.md) for the exact boundaries and optional Docker isolation.

---

## v0.2.1

Introduced the `actuator-train` PyPI package name, closed the DPO and `--eval fast` performance gaps with model-agnostic Triton and PEFT optimizations, and hardened Studio and the desktop shell.

### Highlights
- **PyPI package rename (`actuator-train`):** Renamed the Python distribution to `actuator-train` while keeping `import actuator` and the `actuator` CLI unchanged. Added `actuator --version` / `-V` and tightened the source distribution (`sdist`) to ~1 MB.
- **DPO & `--eval fast` optimizations (model-agnostic):**
  - Single-pass no-grad Triton token NLL (`fused_token_nll`) skipping full-vocab backward/entropy work on DPO reference passes and in-process evaluation.
  - Zero-walk cached PEFT adapter toggling, deferred GPU scalar DPO metric flushes, 2-slot double-buffered CUDA activation staging, pre-computed right-padding hints for FlashAttention2 evaluation, and batched greedy sanity decoding with OOM backoff.
- **Measured impact on NVIDIA RTX 3090 (24 GB, 64 steps, matched against Unsloth `2026.11.9`):**
  - **`Qwen/Qwen2.5-7B-Instruct` DPO (196 layers, seed 0 / seed 1):**
    - Unsloth `2026.11.9` (`--no-eval`): `571.0 / 548.2 s` wall, `5.888 / 5.693 s` step, `16,406 / 16,402 MiB` VRAM.
    - Actuator `--no-eval`: **`516.5 / 515.4 s`** wall (`-9.5% / -6.0%`), **`5.872 / 5.672 s`** step (`-0.3% / -0.4%`), **`16,260 / 16,234 MiB`** VRAM (`-146 / -168 MiB`).
    - Actuator `--eval fast` (51-pair Verdict + 5 greedy EOS checks): **`549.9 / 547.3 s`** wall (faster than bare `--no-eval` Unsloth on both seeds; eval time cut **-43.2%**, `62.3s → 35.4s`), **`5.656 / 5.495 s`** step, `16,582 / 16,640 MiB` VRAM.
  - **`unsloth/Qwen3-4B-Base` QLoRA SFT (252 layers, seed 0):** `--eval fast` wall cut **-11.9%** (`202.2s → 178.2s`) and eval cut **-25.9%** (`53.0s → 39.2s`) with identical `187/200` improved Verdict.
- **Studio & Desktop hardening:** Verified receipt signatures across all server endpoints, added XSS-safe Markdown chat rendering, persistent per-run chat threads, schema-valid settings payloads, and graceful SSE stream shutdown.

---

## v0.2.0

Streamlined single-process post-training architecture across consumer GPUs, multi-GPU FSDP2 nodes, and Apple Silicon.

### Highlights
- **Single-process pipeline & opt-in rigor:** `--eval fast` loads the model once in target precision, scores original vs. trained weights via LoRA `disable_adapter()`, runs native training with rolling checkpoints (`save_total_limit: 2`), and saves adapters immediately — with `--eval strict`, `--eval judge:<model>`, `--canary`, `--strict-gate`, and `--no-eval` all opt-in.
- **Model-agnostic engine & pluggable backends:** Trait-based discovery of decoder layers, norms, and Gemma-style logit softcapping; generic `config.json` memory estimation; multi-GPU DDP and FSDP2 with Triton fused LoRA/norm/loss kernels kept active; one-flag engine swapping (`--engine actuator | unsloth | trl | mlx`).
- **Generation-aware Verdict:** Paired exact McNemar and Wilcoxon signed-rank tests with bootstrap 95% confidence intervals plus automatic greedy EOS and repetition-loop checks.
- **RL, alignment & distillation:** SFT, Vision SFT, DPO/KTO/ORPO, single-GPU QLoRA GRPO, experimental multi-GPU async GRPO, six built-in starter RL environments (`env:math-verify`, `env:python-exec`, `env:json-schema`, `env:tool-call`, `env:sql-exec`, `env:format-follow`), `vf:` verifiers, `harbor:` Docker sandboxes, LLM-as-a-judge rewards, and on/off-policy distillation.
- **Optional ML-native closed-loop control:** `SafetyGuard` (non-finite interlock, ZClip), `PreservationAnchor` (`--preserve-kl`, `--replay-mix`), and `AdaptiveKLController` (`--adaptive-kl`) with zero calibration passes.
- **Actuator Studio, CLI, SDK & Distribution Kit:** FastAPI + SSE server (`actuator serve` / `actuator ui`), React/TypeScript Web UI, Tauri 2 Desktop App, 0-second Compare Chat, 10-verb CLI, Python SDK, Colab notebooks, and production YAML recipes.
- **Verified RTX PRO 6000 (96 GB) baseline vs. Unsloth `2026.11.9` (64 steps, matched hyperparameters & layer counts):**
  - `unsloth/Qwen3-4B-Base` QLoRA (3 seeds, 252 layers): **`129.8s (-27.1%)`** wall, **`0.608s (-12.1%)`** step, **`3,944 MiB (-8.4%)`** VRAM (`--no-eval`).
  - `unsloth/Llama-3.1-8B` QLoRA (3 seeds, 224 layers): **`204.3s (-11.6%)`** wall, `0.703s` step (tie), **`7,146 MiB (-3.3%)`** VRAM (`--no-eval`).
  - `unsloth/Qwen3-4B-Base` LoRA (3 seeds, 252 layers): **`0.514s (-16.9%)`** step (`--no-eval`); **`169.1s (-6.4%)`** wall even with `--eval fast`.
  - `unsloth/gpt-oss-20b-BF16` LoRA (1 seed, 144 layers): **`511.7s (-4.0%)`** wall, **`1.090s (-30.5%)`** step (`--no-eval`); **`1.025s (-34.6%)`** step (`--eval fast`).
