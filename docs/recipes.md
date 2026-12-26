# Recipes, YAML Configs & Full Optionality

Start with one command (`actuator train`) or run a reproducible YAML config (`actuator run`). Both execute the same pipeline.

## 1. Using the Recipe Catalog

Actuator ships ready-to-run YAML recipes in [recipes/catalog/](../recipes/catalog/README.md) across `sft`, `vision`, `preference`, `rl`, `embed`, `safety`, `science`, `distill`, `specialist`, `rsi`, `kernels`, `compress`, and `harness`. Every file in the catalog runs directly with `actuator run`.

Merge configs for `actuator merge` live in [examples/merge/](../examples/README.md#merge-configurations-examplesmerge). Refusal removal (`actuator abliterate`) and quantized export (`actuator export`) take CLI flags directly.

```bash
# List catalog recipes or filter by category
actuator recipes list
actuator recipes list --category compress

# Copy a recipe into your project to edit and version-control
actuator recipes fetch sft/qwen3-4b-qlora --out my-sft.yaml

# Validate schema and compatibility checks without touching a GPU
actuator validate my-sft.yaml

# Dry-run preview (read-only) before starting GPU work
actuator run my-sft.yaml --dry-run

# Run end-to-end
actuator run my-sft.yaml
```

### Selected Catalog Recipes

Beyond standard SFT, Vision, Preference, and GRPO configs, the catalog includes pre-wired recipes for distillation, RL agents, Company Brain consolidation, and retrieval models:

| Recipe ID | Method | Min VRAM | Summary |
| --- | --- | ---: | --- |
| `sft/continued-pretraining` | `sft` | 16 GB | Packs raw domain text (`assistant_only_loss: false`) with NF4 LoRA, adapted `embed_tokens` + `lm_head`, Verdict, and canary |
| `distill/self-distill-1gpu` | `self_distill` | 24 GB | Single-GPU on-policy self-distillation (`SDFTTrainer`, `teacher_model_kind: ema`) with general-skills canary |
| `distill/sdpo-verifiable-math-1gpu` | `sdpo` | 24 GB | On-policy `SDPOTrainer` on `env:math-verify` with isolated `ema` teacher adapter and optional `TRSD` stabilization |
| `distill/uni-mopd-local-1gpu` | `distill` | 24 GB | Local on-policy `DistillationTrainer` (chunked reverse KL) with optional `teacher_models` routing and `Uni-MOPD` CPU SVD warm-start |
| `distill/mopd-async-2gpu` | `mopd` | 24 GB x 2+ | Asynchronous multi-server `AsyncDistillationTrainer` with loopback student + teacher vLLM servers and LoRA hot-reload |
| `harness/company-brain-sdft-skald` | `company_brain` -> `sdft` | 24 GB | Chains cleared `org:public` rows (`$company_brain`) and skill cards (`$company_brain_skills`) into `sdft` (`teacher_model_kind: base`) with `SKALD` |
| `rl/grpo-openenv-agent` | `grpo` | 24 GB | Native `openenv:` server client (HF Space, HTTP/WS, or `docker://`) with `pre_flight.check_env` and `eval.integrity_audit` |
| `rl/grpo-coding-judge-veto` | `grpo` | 16 GB | `env:python-exec` deterministic gate with `rubric_mode: veto` judge that can only lower passing scores |
| `rl/grpo-moe-stable` | `grpo` | 80 GB x 2 | MoE RL with `moe_router: freeze`, `lora_merge_aware: bf16`, async vLLM IS correction (includes 1-GPU 24 GB NF4 toggle) |
| `rl/grpo-external-agent-proxy` | `grpo` | 16 GB x 2 | Runs an external agent on `task.md` tasks in a bubblewrap sandbox via an exact-token proxy (`transform.external_agent`) |
| `embed/bge-small-mnrl` | `embed` | 4 GB | Bi-encoder retrieval (`MNRL` + `NO_DUPLICATES`), Matryoshka (`64,128,256,384`), and query-grouped MRR@10 / NDCG@10 Verdict |
| `embed/qwen3-embedding-matryoshka-lora` | `embed` | 8 GB | LoRA `Qwen3-Embedding-0.6B` with `CachedMultipleNegativesRankingLoss` (GradCache) and Matryoshka truncation (`128..1024`) |
| `embed/bge-reranker-cross-encoder` | `rerank` | 6 GB | Cross-encoder reranker (`BCE`) with query-grouped NDCG@10 / MRR@10 / AUROC Verdict |

## 2. Named Presets (`actuator train`)

Combine presets freely on the CLI. Later flags override earlier ones:

| Preset | Purpose |
| --- | --- |
| `--fast` | Quick 20-step sanity run to verify data, hardware, and pipeline end-to-end |
| `--balanced` *(default)* | 1-epoch SFT or safe 1-epoch DPO defaults |
| `--best` | Multi-epoch training with dev-set best-checkpoint selection |
| `--low-memory` | 4-bit NF4 QLoRA + paged 8-bit AdamW to fit 7B-32B models on smaller GPUs |

## 3. Training Defaults

YAML recipes that omit optional fields inherit the same hardware-aware defaults as `actuator train`:

- **Length:** `epochs: 1`; GRPO takes `epochs: 3` on rows with answers and `steps: 50` on tasks or environments.
- **SFT LoRA / QLoRA:** `r: 16`, `alpha: 16` (`alpha/r = 1.0`), `dropout: 0.0`, `targets: all-linear`, effective batch `8`, `learning_rate: 2e-4`, `lr_scheduler_type: cosine`, `weight_decay: 0.01`, `max_length: 2048`.
- **Full Fine-Tuning (`--full-finetuning`):** No `lora:` block, `learning_rate: 2e-5`, `weight_decay: 0.01`.
- **Preference Alignment (DPO / KTO / ORPO):** `learning_rate: 1e-5` for LoRA (`1e-6` full-parameter), `beta: 0.1`, effective batch `8`, `epochs: 1` (`2` with `--best`).
- **GRPO / RL:** `max_length: 2048` (completion tokens), `learning_rate: 5e-6`, `enable_thinking: false` on short math/tool tasks unless set explicitly.
- **Self-Distillation (`self_distill` / `sdft`):** `learning_rate: 1e-5` for LoRA (`1e-6` full-parameter), `max_length: 2048`, `teacher_model_kind: ema` (or `base` for zero extra VRAM, or `live`), one on-policy rollout per prompt via TRL's `SDFTTrainer`.
- **Self-Distilled Policy Optimization (`sdpo`):** `learning_rate: 5e-6` for LoRA (`1e-6` full-parameter), `max_length: 1024`, `teacher_model_kind: ema` (isolated from exports, saved as `teacher_ema.safetensors`), `num_generations: 4`, `distillation_weight: 1.0` via TRL's `SDPOTrainer`.
- **Async Multi-Server Distillation (`mopd`):** `learning_rate: 1e-6`, `max_length: 1024`, `use_vllm: true`, `vllm_mode: async`, 16-bit weights (`quantization` omitted) on 2+ NVIDIA CUDA GPUs via TRL's `AsyncDistillationTrainer`.
- **Rolling checkpoints:** Enabled by default (`save_total_limit: 2`) on NVIDIA GPUs and Apple Silicon MLX (`<run>/checkpoints/checkpoint-<step>/`). `actuator resume` skips any half-written newest checkpoint, logs the damaged file, and resumes from the prior intact save. MLX SFT checkpoints save adapter and optimizer state with exact batch-order continuation and Stop-and-Keep; MLX DPO, ORPO, and GRPO resume with exact learning-rate continuation while resetting optimizer moments.

## 4. Clean YAML Recipe Anatomy

```yaml
run:
  id: qwen3-8b-domain
  seed: 42

model: Qwen/Qwen3-8B
quantization: nf4            # omit for bf16 LoRA; use affine4 or affine8 on Apple Silicon MLX

lora:
  r: 16
  alpha: 16
  dropout: 0.0
  targets: all-linear        # or explicit list: [q_proj, k_proj, v_proj, o_proj]

transform:
  kind: sft                  # sft | dpo | kto | orpo | simpo | grpo | circuit_breaker | distill | self_distill | sdpo | mopd | embed | rerank | reward | decision | router
  dataset: my-data.jsonl     # local file or Hugging Face dataset ID
  # teacher_model: self               # distill: a model to learn from, or a frozen copy of the base model
  # Optional RL / on-policy distillation fields:
  # environment: openenv:https://...  # env:<name> | vf:<env> | harbor:<tasks> | openenv:<url>
  # external_agent: {tasks: example:agent-tasks, command: "python -m actuator.examples.simple_agent"}
  # teacher_model_kind: ema           # self_distill | sdpo: ema (default) | base | live
  # teacher_models: {general: Qwen/Qwen3-8B, reasoning: Qwen/Qwen3-14B}  # multi-teacher distill | mopd
  # teacher_server_urls: {default: "http://127.0.0.1:8010"}              # external mopd teachers
  # skald_enabled: false              # abstract skill-card teacher views (self_distill | sdpo)
  # skald_skill_cards_dir: "$company_brain_skills"  # local directory or $company_brain_skills
  # skald_max_chars: 2000             # max characters per injected skill card
  # skald_tilt_init: 0.0              # initial annealed tilt on teacher logits (needs topk_logits/full_logits)
  # skald_advantage_gate: false       # positive-advantage distillation mask on sdpo
  # uni_mopd_init_adapters: [runs/spec-a/adapter, runs/spec-b/adapter]   # >=2 same-base adapters for distill | mopd
  # uni_mopd_merge_method: svd        # svd (default) | cat (linear refused)
  # uni_mopd_target_rank: 16          # target rank for svd projection (defaults to lora.r)
  # teacher_weight: 0.1               # grpo with teacher_model: frozen teacher guidance weight
  # rubric_mode: veto                 # grpo: veto (deny-only) | score
  # reward_combinator: {mode: gate, primary: env:python-exec, veto_rubric: "judge:..."}
  # reward_normalization: per_reward  # grpo: group | batch | none | per_reward (alias: gdpo)

pre_flight:                  # optional pre-training checks and example selection
  check_env: false           # verify oracle=1, empty=0, cheat probes=0 before GPU spend
  filter_pass_rate: null     # e.g. [0.125, 0.875] to keep GRPO prompts solved 1..7 of 8 tries
  # filter_samples: 8         # answers to each prompt for that (grpo)
  allow_high_lr: false       # override 4-bit GRPO high-LR / 8-bit tiny-epsilon safety checks

budget:
  epochs: 1                  # or steps: 500

training:
  engine: actuator           # or unsloth | trl | mlx (drop padding_free below; mlx uses affine4)
  learning_rate: 2e-4
  lr_scheduler_type: cosine
  warmup_ratio: 0.05
  weight_decay: 0.01
  max_length: 2048
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 4
  optim: paged_adamw_8bit
  gradient_checkpointing: true
  padding_free: true
  save_steps: 100
  save_total_limit: 2
  # Optional QAT / FP8 speed (16-bit CUDA weights only):
  # qat_scheme: nvfp4        # int4 | int8 | fp8-fp8 | nvfp4 | mxfp4 | mxfp8 | ste-1.58 | ste-2bit
  # qat_warmup_steps: 20     # full-precision optimizer steps before fake quantization
  # fp8_training: tensorwise # tensorwise | rowwise (SM89+ training speed; distinct from QAT)
  # Optional RL-specific controls:
  # moe_router: freeze       # grpo on MoE: freeze (default) | train (no-op on dense)
  # lora_merge_aware: bf16   # grpo on 16-bit base: simulate merged BF16 LoRA forward
  # microbatch_tokens: 8192  # vllm_mode: async dynamic token-budget microbatching
  # vllm_sync: adapter       # vllm_mode: async: merged (default) | adapter (HTTP-LoRA sync)

eval:
  mode: fast                 # fast | strict | judge:<model> | none
  heldout_fraction: 0.1
  generation_samples: 8
  canary: false
  strict_gate: false
  integrity_audit: false     # post-eval trajectory hack audit sealed into receipt.json

export:
  format: adapter            # adapter (default) | merged (full 16-bit)

report: runs/qwen3-8b-domain/
```

### Direct Library Escape Hatches

Pass specialized Hugging Face, PEFT, TRL, or engine arguments directly without waiting for a wrapper flag:

```yaml
trainer_args:
  neftune_noise_alpha: 5.0
lora_args:
  use_rslora: true
  use_dora: false
model_args:
  rope_scaling:
    type: dynamic
    factor: 2.0
engine_args:
  fused_lora: true
  fast_attention: true
  fused_norm: true
  fused_loss: true
  compile_layers: true
```

`engine_args` applies to the `actuator` and `unsloth` engines only.

### Pre-Run Compatibility Checks & Stage Ordering

`actuator validate`, `--dry-run`, Studio Run Preview, and launch preflight check every recipe before weights download.

**Blocking conflicts (refused up front with concrete fixes):**
- `lora_merge_aware: bf16` with 4-bit quantization or `vllm_sync: adapter`.
- `rubric_mode: veto` without a deterministic verifier.
- `reward_normalization: per_reward` with `loss_type: dr_grpo` or `vllm_mode: async`.
- `adam_epsilon < 1e-10` on an 8-bit/4-bit optimizer, or high effective LR on 4-bit GRPO (unless `pre_flight.allow_high_lr: true`).
- `transform.external_agent` without 16-bit `vllm_mode: async`.
- `self_distill` with an external `teacher_model`, missing hint columns, or unsupported engines (`mlx`, `unsloth`, multi-GPU).
- `sdpo` with `--harness` or missing reward, environment, feedback, or SKALD inputs.
- `mopd` on fewer than 2 NVIDIA CUDA GPUs, with quantization, with `use_liger_kernel: true`, or without `use_vllm: true` + `vllm_mode: async`.
- `skald_tilt_init > 0` on `sampled_token`, or `$company_brain_skills` without a `company_brain` step before it.
- `training.padding_free: true` on a model whose layers are not all full attention, such as Qwen3.5.
- An adapter start that changes the original weights (`init_lora_weights: pissa`, `olora`, `loftq`, `corda`) with a method that asks the original model by switching the adapter off (`dpo`, `kto`, `kl_coef`), or with a vLLM that gets the adapter alone.
- `uni_mopd_init_adapters` with mismatched base models, revisions, or ACL scopes.
- `openenv:docker://` without a reachable Docker daemon.

**Automatic adjustments and warnings:**
- `lora_merge_aware: bf16` disables `fused_lora` on adapted layers and reflects the extra VRAM in the memory estimate.
- `moe_router: freeze` is a clean no-op on dense models.
- `mopd` with `beta: 1.0` and `teacher_top_k > 1` warns that TRL narrows support to the realized token.
- Datasets filtered with `actuator data filter` warn if `.filter.json` was calibrated on a different base model, `max_length`, or `enable_thinking` setting.

**Canonical stage order:** Pre-flight checks and filtering run first, then training, then post-training merges or quantization, and finally verification, integrity audit, and `--regrade`.

### Multi-Step Pipelines (`steps:`)

A recipe can define an ordered `steps:` list where each step consumes named artifacts from earlier steps. Browse them with `actuator recipes list --category harness`.

- **No-Docker pipelines:** `harness/trace-to-tasks-synth` (optional `verify_mode: docker` on Linux), `harness/company-brain-safe-split`, `harness/company-brain-sdft-skald`, `harness/proxy-trace-repair`, `harness/sleep-skillopt-offline`, and `harness/mlx-harness-adapter-mac` run without Docker.
- **Containerized Harbor pipelines:** Require **Linux with Docker Engine 28.0 or newer**. They are refused cleanly on macOS and Windows; standard single-stage recipes and Mac MLX are unaffected.

```yaml
run:
  id: my-agent
  seed: 42
model: Qwen/Qwen3-4B
harness: pi
harness_versions:            # exact harness releases installed in each task image (pi, opencode, hermes, codex)
  pi: "0.85.1"
acl_scope: org               # public | org | tenant:<id> | group:<id>, carried to the bundle

steps:
  - id: hygiene
    kind: verifier_hygiene   # test each task's own check before training
    config: {dataset: "harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa"}
  - id: qualify
    kind: qualify            # split into training, tuning, and held-out tasks
    inputs: {quarantine: {from_step: hygiene, artifact: quarantine_report}}
    config: {dataset: "harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa", harness: pi, k_attempts: 3}
  - id: refine_harness
    kind: harness_refine     # or harness_adapter (train model) or coopt (both, in turns)
    inputs: {split: {from_step: qualify, artifact: qualified_split}}
    config: {engine: gepa, harness: pi, reflection_model: claude-sonnet-5-5}
  - id: eval_harness
    kind: eval_harness       # Verdict on held-out tasks
    inputs:
      split: {from_step: qualify, artifact: qualified_split}
      harness_patch: {from_step: refine_harness, artifact: harness_patch}
    config: {harness: pi, k_attempts: 3}
  - id: bundle
    kind: bundle
    inputs:
      harness_patch: {from_step: refine_harness, artifact: harness_patch}
      verdict: {from_step: eval_harness, artifact: verdict}

deliver: bundle
report: runs/my-agent/
```

Training steps (`harness_adapter`, `sdft`, `sdpo`, `mopd`, `distill`, or the weight half of `coopt`) embed a standard single-stage recipe under `recipe:`. The pinned Harbor dataset ships with a pre-screened verifier-hygiene seed pack to skip redundant checks on unchanged tasks. Invalid step wiring, ordering, or OS requirements fail preflight in `actuator validate` and `--dry-run`. See the [Agent Harnesses guide](harness.md) for details.

## 5. Swapping Engines (`--engine`)

Every engine shares the same data pipeline, split, and held-out Verdict.

| Engine | Best for | Notes |
| --- | --- | --- |
| `actuator` *(default on CUDA)* | Single GPU and multi-GPU FSDP2 across HF architectures | Model-agnostic Triton fused LoRA, NF4 decode, RMSNorm, chunked cross-entropy with Gemma softcapping, and compiled layers |
| `unsloth` | Unsloth workflows or comparisons | Supports text (`FastLanguageModel`) and vision (`FastVisionModel`) on x86_64 Linux NVIDIA GPUs in an isolated env (Studio add-on or `scripts/install.sh --source . --with-unsloth`) |
| `trl` | Stock Hugging Face TRL baseline | Zero custom kernels; useful for numerical verification |
| `mlx` | Apple Silicon Macs (`Apple M1` to `Apple M4`) | Native `mlx-lm` / `mlx-lm-lora` training and held-out scoring |

Note on `mlx`: The `mlx` engine does not support the canary, closed-loop control, mid-training probe scoring, best-checkpoint selection, early stopping, or probe packs. Explicit `training.engine: mlx` recipes using those features fail validation; `actuator train` automatically falls back to the general PyTorch engine on Mac when those flags are requested.

Switch engines from the CLI:

```bash
actuator train my-data.jsonl --model Qwen/Qwen3-4B --engine unsloth
```

## 6. Multi-GPU Training (DDP & FSDP2)

Scale across multiple GPUs with `--gpus N`:

```bash
actuator train my-data.jsonl --model meta-llama/Llama-3.3-70B-Instruct --low-memory --gpus 4
```

Actuator selects DDP when the model fits on one GPU and FSDP2 when it must shard across GPUs, keeping Triton kernels (`FusedLoraLinear`, `fused_loss`, `fused_norm`, `fast_attention`) active under FSDP2. See [sft/llama3.3-70b-fsdp2-qlora.yaml](../recipes/catalog/sft/llama3.3-70b-fsdp2-qlora.yaml).

**Handling stalled ranks:** Ranks wait `ddp_timeout` seconds (default `1800`) at collective boundaries before aborting with exit code `2` and pointing to the failing log. For legitimately slow steps or checkpoints, raise the timeout via `--trainer-args '{"ddp_timeout": 3600}'` or `trainer_args.ddp_timeout`. Multi-GPU launches set `TORCH_FR_BUFFER_SIZE=0` by default (unless you set `TORCH_FR_BUFFER_SIZE` or `TORCH_NCCL_TRACE_BUFFER_SIZE`) so stalled runs terminate cleanly.

## 7. Optional ML-Native Closed-Loop Control

Closed-loop control is strictly optional (omit `control:` for plain training) and uses direct PyTorch/TRL hooks with zero calibration passes. It is unsupported on `mlx` (refused in YAML; falls back to the general engine in `actuator train` on Mac).

```yaml
control:
  safety:
    interlock: true          # detects NaN/Inf gradients before optimizer step
    zclip: true              # EMA z-score adaptive gradient clipping
    halt_on_rollback: true   # halts cleanly if loss spikes persist past backoff
  preserve:
    kl_coef: 0.05            # live-batch KL anchor via disable_adapter() (no separate ref model)
    every_n_steps: 4
    step_mean: true          # token-weighted step-mean KL accumulation (DDP/FSDP2 all-reduced)
    project_conflicts: false # opt-in A-GEM orthogonal gradient projection (--agem; single-GPU CUDA only)
    replay_ratio: 0.1        # optional general-instruct replay ratio
    replay_dataset: general.jsonl
  adaptive_kl:
    target: 0.06             # damped multiplicative dual update (PPO/TRL pattern)
    init_value: 0.05
    ema_alpha: 0.25
    factor: 1.15
    warmup_steps: 4
    min_value: 0.01
    max_value: 10.0

training:
  select_best: true          # evaluate rolling checkpoints on held-out dev split
  early_stopping_patience: 3 # stop early on dev-loss plateau (--early-stop)
```

- **Step-mean KL and Adaptive KL:** `step_mean: true` (default) accumulates token-weighted KL across microbatches and all-reduces across DDP/FSDP2 ranks before updating the dual controller (`ema_alpha: 0.25`, `factor: 1.15`, `warmup_steps: 4`). See the [Catastrophic Forgetting Study](forgetting-study.md) for benchmark comparisons on `Qwen2.5-7B-Instruct`.
- **A-GEM gradient projection (`--agem` / `project_conflicts: true`):** Requires `kl_coef > 0` or `adaptive_kl`. Runs two `.backward()` passes per microbatch (disabling `compile_layers` and `fused_lora`) and projects task gradients orthogonal to retain gradients when `dot(g_task, g_retain) < 0`. Single-GPU CUDA only; refused pre-load on MLX and multi-GPU DDP/FSDP/DeepSpeed.
- **Early stopping:** Enable with `training.select_best: true` and `training.early_stopping_patience: 3`, or pass `--early-stop`.

CLI shorthand:

```bash
actuator train domain-qa.jsonl --model Qwen/Qwen3-4B --preserve-kl 0.05 --agem --replay-mix general.jsonl:0.1 --canary
```

## 8. Multi-Stage Linear Pipelines (`stages:`) & Compression Recipes

Any YAML file with a top-level `stages:` list executes top-to-bottom through `actuator run`, composing `train`, `merge`, `surgery`, `convert`, `rotate`, `prune`, `export`, `recover`, and `eval` without conditionals or workflow boilerplate.

### Example Compression Pipeline

```yaml
name: local-agent-8gb
model: Qwen/Qwen3-8B          # local checkpoint, Actuator run dir, or HF Hub ID
calibration_data: null        # examples that show which weights matter: name a file here, or give --data FILE
eval_data: null               # other examples, which judge the result: name a file here, or give --eval-data FILE
stages:
  - kind: export
    runtime: gguf
    target_vram: 8GB
    context: 8192
    kv_quant: q8_0
    imatrix: true
    calibration_mode: assistant-dense
  - kind: eval
    eval: quantized
    runtime: gguf
    kv_quant: q8_0
    context: 8192
```

### Validate, Run, Resume & Explain

```bash
# Validate compatibility and stage ordering before loading weights
actuator validate my-pipeline.yaml
actuator run compress/local-agent-8gb --model Qwen/Qwen3-8B --data cal.jsonl --eval-data eval.jsonl --dry-run

# Run end-to-end (writes <out>/01-export/, <out>/02-eval/, and digest-sealed <out>/receipt.json)
actuator run compress/local-agent-8gb \
  --model Qwen/Qwen3-8B \
  --data cal.jsonl \
  --eval-data eval.jsonl \
  --out runs/qwen3-8b-8gb

# Resume an interrupted pipeline (skips stages whose stage_receipt.json verifies intact)
actuator resume runs/qwen3-8b-8gb

# Print the plain-English summary and quantized verdict metrics
actuator explain runs/qwen3-8b-8gb --plain
```

- **Pre-load validation:** Checks hardware support, KV-cache types, model architecture traits, calibration/eval disjointness, and stage ordering (such as merging LoRA before rotation or PTQ) before downloading weights.
- **Preserved 16-bit reference:** Tracks both the active stage output and the latest 16-bit reference checkpoint so final evaluation compares against the exact unquantized model without re-downloading.

### Compression Catalog (`recipes/catalog/compress/`)

List current compression recipes with `actuator recipes list --category compress` (full guide: [Modular Compression & Quantization](compress.md)):

- `compress/local-agent-8gb`: Dynamic GGUF targeting `8GB` VRAM + `8192`-token `q8_0` KV cache (`assistant-dense` imatrix) + Quantized Verdict.
- `compress/mac-apple-silicon-dwq`: Apple Silicon MLX `mixed_4_6` 4-bit DWQ with disk-cached teacher logits + MLX Verdict.
- `compress/vllm-autoround-fp8`: vLLM `AutoRound` `W4A16` `compressed-tensors` via `llm-compressor` + vLLM Verdict.
- `compress/moe-specialist-24gb`: `OLMoE-1B-7B` NF4 QLoRA + KL/A-GEM -> MoE pruning (`64->48`) -> 4 GB Dynamic GGUF.
- `compress/domain-specialist-tiny`: `Qwen3-4B` rank-32 rsLoRA + KL/A-GEM -> `kl-surrogate` 4 GB Dynamic GGUF + Rule-P BPE vocab trim (`auto`).
- `compress/long-context-12gb`: `Qwen3-8B` 8K NF4 QLoRA -> 12 GB Dynamic GGUF budgeted for `32,768`-token `q8_0` KV cache.
- `compress/moe-long-context-12gb`: `Qwen3-30B-A3B` REAP 25% pruning -> 12 GB Dynamic GGUF (`262K` ctx, `q4_0` KV, `cpu_moe: auto`) -> 32K Long-Context Verdict.
- `compress/blackwell-nvfp4-qat`: `Qwen3-8B` `NVFP4` QAT (`20`-step warmup) -> vLLM `NVFP4` (`fp8` KV) -> vLLM Verdict.
- `compress/convert-hybrid-gguf`: `Qwen3-1.7B` dense-to-hybrid Gated DeltaNet (`standard`, 4x smaller KV cache) -> Dynamic GGUF (`max_kld: 0.05`, `32K` ctx) -> Long-Context Verdict.
- `compress/convert-hybrid-mlx`: `Qwen3-1.7B` dense-to-hybrid Gated DeltaNet (`standard`) -> 4-bit affine MLX export -> MLX Verdict.
- `compress/vocab-trim-gemma4-gguf`: `google/gemma-4-E2B-it` quantized GGUF + zero-requantization multi-format vocab trim (`llama-tokenize` parity gate) -> trim-aware Verdict.
