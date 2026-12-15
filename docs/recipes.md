# Recipes, YAML Configs & Full Optionality

Start with one command (`actuator train`) or start directly from a reproducible YAML file (`actuator run`). Both execute the exact same pipeline.

---

## 1. Using the 72-Recipe Production Catalog

Actuator ships 72 ready-to-run YAML recipes across **9 categories — SFT, Vision, Preference (DPO/KTO/ORPO/SimPO), GRPO/ES/Agentic RL, Safety, Science, Distillation, Modular Compression, and Agent Harnesses** in [recipes/catalog/](../recipes/catalog/README.md) (55 training, preference, RL/ES, safety, science & distillation + 11 compression/quantization + 6 agent-harness pipelines) — every file in the catalog runs directly with `actuator run`. Ready-to-edit `mergekit` configs for `actuator merge` live in [examples/merge/](../examples/README.md#merge-configurations-examplesmerge), while refusal removal (`actuator abliterate`) and quantized export (`actuator export`) take CLI flags directly.

```bash
# List all catalog recipes (or filter by category: sft, vision, preference, rl, safety, science, distill, compress, harness)
actuator recipes list
actuator recipes list --category compress

# Copy any recipe into your project to edit and version-control
actuator recipes fetch sft/qwen3-4b-qlora --out my-sft.yaml

# Validate schema and pre-run compatibility checks without touching a GPU
actuator validate my-sft.yaml

# Dry-run validate (read-only) before starting GPU work
actuator run my-sft.yaml --dry-run

# Run end-to-end
actuator run my-sft.yaml
```

### Modular Building-Block Recipes

Beyond the core SFT, Vision, Preference, and standard GRPO/Distillation recipes, the catalog includes pre-wired compositions of Actuator's modular RL, self-distillation, verification, and domain-pretraining blocks:

| Recipe ID | Method | Min VRAM | What It Composes |
| --- | --- | ---: | --- |
| `sft/continued-pretraining` | `sft` | 16 GB | Packs raw domain text (`assistant_only_loss: false`) with 4-bit NF4 LoRA plus adapted `embed_tokens` + `lm_head`, held-out Verdict, and general-skills canary |
| `distill/self-distill-1gpu` | `self_distill` | 24 GB | Single-GPU on-policy self-distillation on TRL's `SDFTTrainer` (`teacher_model_kind: ema`, no second teacher model, no reward) + general-skills canary |
| `rl/grpo-openenv-agent` | `grpo` | 24 GB | Native `openenv:` server client (HF Space, local HTTP/WS, or `docker://`) + `pre_flight.check_env` + post-eval `eval.integrity_audit` |
| `rl/grpo-coding-judge-veto` | `grpo` | 16 GB | `env:python-exec` deterministic gate + `rubric_mode: veto` judge that can only lower or zero passing solutions + `pre_flight.check_env` + `eval.integrity_audit` |
| `rl/grpo-moe-stable` | `grpo` | 80 GB × 2 | MoE RL with `moe_router: freeze`, `lora_merge_aware: bf16`, async vLLM importance-sampling correction, and paired Verdict (documenting a 1-GPU 24 GB NF4 toggle) |
| `rl/grpo-external-agent-proxy` | `grpo` | 16 GB × 2 | Runs your own agent command on `task.md` tasks in a bubblewrap sandbox through an exact-token proxy (`transform.external_agent`) with `microbatch_tokens` dynamic batching |

---

## 2. Named Presets (`actuator train`)

When starting from the CLI, combine presets freely — later flags override earlier ones:

| Preset | Purpose |
| --- | --- |
| `--fast` | Quick sanity run (20 steps) to validate data, hardware, and pipeline end-to-end |
| `--balanced` *(default)* | Coherent 1-epoch SFT / safe 1-epoch DPO defaults for strong out-of-the-box quality |
| `--best` | Multi-epoch training with dev-set best-checkpoint selection |
| `--low-memory` | Enables 4-bit NF4 QLoRA + paged 8-bit AdamW so 7B–32B models fit smaller cards |

---

## 3. Coherent Training Defaults

Hand-written YAML recipes that omit optional training fields inherit the exact same hardware-aware defaults as `actuator train`:

- **SFT LoRA / QLoRA:** `r: 16`, `alpha: 16` (`alpha/r = 1.0`), `dropout: 0.0`, `targets: all-linear`, effective batch `8`, `learning_rate: 2e-4`, `lr_scheduler_type: cosine`, `weight_decay: 0.01`, `max_length: 2048`.
- **Full Fine-Tuning (`--full-finetuning`):** No `lora:` block, `learning_rate: 2e-5`, `weight_decay: 0.01`.
- **Preference Alignment (DPO / KTO / ORPO):** `learning_rate: 1e-5` for LoRA (`1e-6` full-parameter), `beta: 0.1`, effective batch `8`, `epochs: 1` (`2` with `--best`).
- **GRPO / RL:** `max_length: 2048` (completion tokens), `learning_rate: 5e-6`, `enable_thinking: false` on short math/tool tasks unless enabled explicitly.
- **Self-Distillation (`self_distill`):** `learning_rate: 1e-5` for LoRA (`1e-6` full-parameter), `max_length: 2048`, `teacher_model_kind: ema` (default), one on-policy rollout per prompt via TRL's `SDFTTrainer`.
- **Checkpointing:** Rolling checkpoints are **enabled by default** (`save_total_limit: 2`) on NVIDIA GPUs and on Apple Silicon MLX (`<run>/checkpoints/checkpoint-<step>/`), so a canceled run or a lost power supply never discards the training done (`actuator resume`, which skips a newest checkpoint that a crash left half-written, names its damaged file, and carries on from the one before it). On MLX SFT, checkpoints save adapter and optimizer state for exact batch-order and learning-rate continuation, and Stop-and-Keep stops cleanly on an optimizer-step boundary; MLX DPO, ORPO, and GRPO also save rolling checkpoints and resume with exact learning-rate continuation (restarting optimizer moments, without Stop-and-Keep).

---

## 4. Clean YAML Recipe Anatomy

```yaml
run:
  id: qwen3-8b-domain
  seed: 42

model: Qwen/Qwen3-8B
quantization: nf4            # omit for bf16 LoRA; use affine4 on Apple Silicon MLX

lora:
  r: 16
  alpha: 16
  dropout: 0.0
  targets: all-linear        # or explicit list: [q_proj, k_proj, v_proj, o_proj]

transform:
  kind: sft                  # sft | dpo | kto | orpo | simpo | grpo | es | circuit_breaker | distill | self_distill | reward
  dataset: my-data.jsonl     # local file or Hugging Face dataset ID
  # Optional RL / self-distillation blocks:
  # environment: openenv:https://...  # env:<name> | vf:<env> | harbor:<tasks> | openenv:<url>
  # external_agent: {tasks: example:agent-tasks, command: "python -m actuator.examples.simple_agent"}
  # teacher_model_kind: ema           # self_distill: ema (default) | base | live
  # teacher_weight: 0.1               # grpo with teacher_model: frozen teacher guidance weight
  # rubric_mode: veto                 # grpo: veto (deny-only) | score
  # reward_combinator: {mode: gate, primary: env:python-exec, veto_rubric: "judge:..."}
  # reward_normalization: per_reward  # grpo: group | batch | none | per_reward (alias: gdpo)

pre_flight:                  # optional pre-training checks & example selection
  check_env: false           # verify oracle=1, empty=0, cheat probes=0 before GPU spend
  filter_pass_rate: null     # e.g. [0.125, 0.875] to keep GRPO prompts solved 1..7 of 8 tries
  filter_samples: 8
  allow_high_lr: false       # override 4-bit GRPO high-LR / 8-bit tiny-epsilon safety checks

budget:
  epochs: 1                  # or steps: 500

training:
  engine: actuator           # or unsloth | trl | mlx (drop padding_free below; mlx also wants affine4)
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
  # Optional QAT / FP8 speed / self-distillation (16-bit CUDA weights only):
  # qat_scheme: nvfp4        # int4 | int8 | fp8-fp8 | nvfp4 | mxfp4 | mxfp8 | ste-1.58 | ste-2bit
  # qat_warmup_steps: 20     # full-precision optimizer steps before enabling fake quantization
  # fp8_training: tensorwise # tensorwise | rowwise (SM89+ training speed; distinct from QAT)
  # distill_teacher: self    # with transform.kind: distill, distill from the frozen base model
  # Optional RL-specific controls:
  # moe_router: freeze       # grpo on MoE: freeze (default) | train (auto no-op on dense)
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

Need a specialized Hugging Face, PEFT, TRL, or engine parameter? Pass it directly without waiting for a wrapper flag:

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

`engine_args` is read by the `actuator` and `unsloth` engines only.

### Pre-Run Compatibility Checks & Canonical Stage Ordering

Every recipe runs through Actuator's declarative compatibility checks (`actuator validate`, `--dry-run`, Studio Run Preview, and launch preflight) before any model weights download:

- **Blocking incompatibilities (refused up front with concrete fixes):** for example, `lora_merge_aware: bf16` paired with 4-bit quantization or `vllm_sync: adapter`; `rubric_mode: veto` without a deterministic verifier; `reward_normalization: per_reward` paired with `loss_type: dr_grpo` or `vllm_mode: async`; `adam_epsilon < 1e-10` on an 8-bit/4-bit optimizer or high effective learning rates on 4-bit GRPO (unless `pre_flight.allow_high_lr: true`); `transform.external_agent` without 16-bit `vllm_mode: async`; `self_distill` paired with an external `teacher_model`, missing hint columns, or unsupported engines (`mlx`/`unsloth`/multi-GPU); or `openenv:docker://` without a reachable Docker daemon.
- **Explicit caveats & automatic adjustments:** for example, `lora_merge_aware: bf16` automatically disables `fused_lora` on adapted layers (with extra VRAM reflected in the memory estimate), `moe_router: freeze` cleanly no-ops on dense models, and a dataset filtered with `actuator data filter` warns if its `.filter.json` metadata was calibrated on a different base model, `max_length`, or `enable_thinking` setting.
- **Canonical stage order:** pre-flight checks and filtering run before training; training runs before any post-training merge or quantization; verification, integrity audit, and `--regrade` run on the final outputs.

### Multi-Step Pipelines (`steps:`)

A recipe can also be a list of steps run in order, each feeding the next by name. The six agent-harness recipes (`actuator recipes list --category harness`) are written this way: `harness/trace-to-tasks-synth` runs out of the box on macOS, Linux, or Windows against `./examples/traces/repair-sample.jsonl` with the safe `verify_mode: static` default (static + AST anti-cheat checks with zero host code execution; switch to `verify_mode: docker` on Linux with Docker 28+ for isolated 4-control + mutant verification, or `verify_mode: local_python` for trusted traces only) and can hand off synthesized tasks to downstream steps via `dataset: "$task_synth"`, while the five container-based harness recipes run on **Linux with Docker 28 or newer** (cleanly refused on macOS and Windows in this release; regular single-stage recipes and Apple Silicon MLX are unchanged):

```yaml
run:
  id: my-agent
  seed: 42
model: Qwen/Qwen3-4B
harness: pi
harness_versions:            # exact harness releases installed into each task image (pi, opencode, hermes, codex)
  pi: "0.85.1"
acl_scope: org               # public | org | tenant:<id> | group:<id>, carried to the bundle

steps:
  - id: hygiene
    kind: verifier_hygiene   # test each task's own check before anything trains
    config: {dataset: "harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa", sandbox: docker}
  - id: qualify
    kind: qualify            # split into training, tuning and held-back tasks
    inputs: {quarantine: {from_step: hygiene, artifact: quarantine_report}}
    config: {dataset: "harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa", harness: pi, k_attempts: 3}
  - id: refine_harness
    kind: harness_refine     # or harness_adapter (train the model) or coopt (both, in turns)
    inputs: {split: {from_step: qualify, artifact: qualified_split}}
    config: {engine: gepa, harness: pi, reflection_model: claude-sonnet-5-5}
  - id: eval_harness
    kind: eval_harness       # the Verdict, on the held-back tasks
    inputs:
      split: {from_step: qualify, artifact: qualified_split}
      harness_patch: {from_step: refine_harness, artifact: harness_patch}
    config: {harness: pi, k_attempts: 3}
  - id: bundle
    kind: bundle
    inputs:
      harness_patch: {from_step: refine_harness, artifact: harness_patch}
      verdict: {from_step: eval_harness, artifact: verdict}
    config: {format: harness_patch}

deliver: bundle
report: runs/my-agent/
```

A training step (`harness_adapter`, or the weight half of `coopt`) carries its own single-stage recipe under `recipe:`, with the keys shown above. The pinned default task set above ships with a bundled verifier-hygiene seed pack so first runs reuse pre-screened control checks instead of spending hours re-checking unchanged tasks. Steps that do not fit together, are in the wrong order, or require Linux/Docker on an unsupported OS are refused by `actuator validate` and `--dry-run` before anything is downloaded, with the reason and the fix. See the [Agent Harnesses guide](harness.md) for every step and the five recipes.

---

## 5. Swapping Engines (`--engine`)

Every engine runs the same data pipeline, split, and held-out Verdict. The `mlx` engine cannot run the canary, closed-loop control, probe scoring during training, best-checkpoint selection, early stopping, or a probe pack in the default check: a recipe that names `training.engine: mlx` with one of them is refused before anything is downloaded, and `actuator train` picks the general engine for them on a Mac:

| Engine | Best for | Notes |
| --- | --- | --- |
| `actuator` *(default on CUDA)* | Single GPU and multi-GPU FSDP2 across any HF architecture | Model-agnostic Triton fused LoRA, NF4 decode, RMSNorm, chunked cross-entropy with Gemma logit softcapping, and compiled layers |
| `unsloth` | Drop-in comparison or Unsloth-specific workflows | Supports both text (`FastLanguageModel`) and vision (`FastVisionModel`) on x86_64 Linux NVIDIA GPUs; runs in an isolated environment beside Actuator because Unsloth caps `trl` and `transformers` below Actuator's default engine (install via Studio's Unsloth Engine add-on, or `sh scripts/install.sh --source . --with-unsloth` from a clone) |
| `trl` | Stock Hugging Face TRL reference baseline | Zero custom kernels; ideal for verifying numerical equivalence |
| `mlx` | Apple Silicon Macs (`Apple M1`–`Apple M4`) | Native `mlx-lm` / `mlx-lm-lora` training and native `mlx_lm` held-out scoring |

Switch engines from the CLI with one flag:

```bash
actuator train my-data.jsonl --model Qwen/Qwen3-4B --engine unsloth
```

---

## 6. Multi-GPU Training (DDP & FSDP2)

Scale any run across multiple GPUs with `--gpus N`:

```bash
actuator train my-data.jsonl --model meta-llama/Llama-3.3-70B-Instruct --low-memory --gpus 4
```

Actuator chooses DDP when the model fits on one GPU and FSDP2 sharding when it spans multiple GPUs, keeping per-module Triton kernels (`FusedLoraLinear`, `fused_loss`, `fused_norm`, `fast_attention`) active under FSDP2. See [sft/llama3.3-70b-fsdp2-qlora.yaml](../recipes/catalog/sft/llama3.3-70b-fsdp2-qlora.yaml).

**If one GPU's process stalls,** the others wait for it at the next step they take together, for `ddp_timeout` seconds (1800 by default), then give up; the run ends with a plain refusal (exit `2`) that names the run's log (with `-v`, the output above it, where the stalled process printed why) and how to let the processes wait longer when a step or a save is slow rather than stuck: `--trainer-args '{"ddp_timeout": 3600}'`, or `ddp_timeout` under `trainer_args` in the recipe. So that a stalled run does end, a launch on several GPUs turns off PyTorch's NCCL flight recorder (`TORCH_FR_BUFFER_SIZE=0`) unless you set `TORCH_FR_BUFFER_SIZE` or `TORCH_NCCL_TRACE_BUFFER_SIZE` yourself.

---

## 7. Optional ML-Native Closed-Loop Control

Closed-loop control is **strictly optional** (omit the `control:` block completely for plain training) and uses direct PyTorch/TRL hooks with **zero calibration passes**. The `mlx` engine cannot apply it or early stopping: a recipe naming `training.engine: mlx` with a `control:` block, `training.select_best` or `training.early_stopping_patience` is refused before anything is downloaded, and `actuator train` picks the general engine for them on a Mac:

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
    replay_ratio: 0.1        # optional general-instruct replay ratio to prevent forgetting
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

- **Token-weighted step-mean KL & damped Adaptive KL:** `step_mean: true` (default) accumulates token-weighted KL across gradient-accumulation microbatches and all-reduces across DDP/FSDP2 ranks before updating the multiplicative dual controller (`ema_alpha: 0.25`, `factor: 1.15`, `warmup_steps: 4`). *Honest note:* these damped Adaptive KL defaults have not yet been re-benchmarked head-to-head against the 2-seed `ifeval` plain-lower-LR baseline in [Catastrophic Forgetting Study](forgetting-study.md).
- **Opt-in A-GEM orthogonal gradient projection (`--agem` / `control.preserve.project_conflicts: true`):** Requires an active KL/retain anchor (`kl_coef > 0` or `adaptive_kl`). Runs two native `.backward()` passes per microbatch (cleanly standing `compile_layers` and `fused_lora` aside) to project task gradients orthogonal to conflicting retain gradients when `dot(g_task, g_retain) < 0`. Supported on single-GPU CUDA/PyTorch only — refused cleanly pre-load on Apple Silicon MLX and multi-GPU DDP/FSDP/DeepSpeed.
- **Early stopping:** Set `training.select_best: true` and `training.early_stopping_patience: 3` (or pass `--early-stop` to `actuator train`).

From the CLI, enable preservation with a single flag:

```bash
actuator train domain-qa.jsonl --model Qwen/Qwen3-4B --preserve-kl 0.05 --agem --replay-mix general.jsonl:0.1 --canary
```

---

## 8. Multi-Stage Linear Pipelines (`stages:`) & Compression Recipes

Any YAML file with a top-level `stages:` list runs as a **strictly linear pipeline** through `actuator run`, composing modular blocks (`train`, `merge`, `surgery`, `convert`, `rotate`, `prune`, `export`, `recover`, `draft_head`, `eval`) from top to bottom with zero conditionals or workflow boilerplate (`actuator compress search` is a standalone command, not a pipeline stage).

### Example Compression Pipeline

```yaml
name: local-agent-8gb
model: Qwen/Qwen3-8B          # local checkpoint, Actuator run dir, or Hugging Face Hub ID
calibration_data: null        # optional; override with --data FILE
eval_data: null               # strictly disjoint from calibration_data; override with --eval-data FILE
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

### Running, Validating, Resuming & Explaining Pipelines

```bash
# Validate compatibility and stage ordering before downloading or loading weights
actuator validate my-pipeline.yaml
actuator run compress/local-agent-8gb --model Qwen/Qwen3-8B --data cal.jsonl --eval-data eval.jsonl --dry-run

# Execute end-to-end (writes <out>/01-export/, <out>/02-eval/, and digest-sealed <out>/receipt.json)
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

- **Pre-load compatibility & ordering:** `actuator validate` and `actuator run` check hardware capabilities, runtime KV-cache types, model architecture traits, calibration/eval disjointness, and stage ordering (for example, merging a LoRA adapter before rotating or exporting, running 16-bit transforms before PTQ, and evaluating against the preserved 16-bit reference) before loading weights.
- **Preserved 16-bit reference:** The runner tracks both the current stage output and the latest 16-bit reference checkpoint across stages so the final `eval` stage compares the compressed copy against the exact 16-bit model without re-downloading.
- **Compression & quantization recipes in the catalog (`recipes/catalog/compress/` — 11 recipes; see [Modular Compression & Quantization](compress.md)):**
  - `compress/local-agent-8gb` — Open Dynamic GGUF targeting `8GB` VRAM + `8192`-token `q8_0` KV cache with `assistant-dense` imatrix calibration + Quantized Verdict.
  - `compress/mac-apple-silicon-dwq` — Apple Silicon MLX `mixed_4_6` 4-bit Distilled Weight Quantization (`dwq`) with disk-cached teacher logits + Native MLX Quantized Verdict.
  - `compress/vllm-autoround-fp8` — vLLM `AutoRound` `W4A16` `compressed-tensors` quantization via `llm-compressor` with `assistant-dense` calibration + vLLM Quantized Verdict.
  - `compress/moe-specialist-24gb` — `OLMoE-1B-7B` NF4 QLoRA + damped KL/A-GEM → uniform MoE expert pruning (`64→48`) → 4 GB Dynamic GGUF (`assistant-only` imatrix).
  - `compress/domain-specialist-tiny` — `Qwen3-4B` rank-32 rsLoRA + damped KL/A-GEM → `kl-surrogate` 4 GB Dynamic GGUF + Rule-P BPE vocabulary trimming (`auto`).
  - `compress/long-context-12gb` — `Qwen3-8B` 8K NF4 QLoRA → 12 GB Dynamic GGUF budgeted for `32,768`-token `q8_0` KV cache (`assistant-only` imatrix).
  - `compress/moe-long-context-12gb` — `Qwen3-30B-A3B` REAP 25% MoE pruning → 12 GB Dynamic GGUF (`262K` ctx, `q4_0` KV, `cpu_moe: auto`, `assistant-dense` imatrix) → Long-Context Verdict (`32K`).
  - `compress/blackwell-nvfp4-eagle3` — `Qwen3-8B` native `NVFP4` QAT (`20`-step warmup) → vLLM `NVFP4` (`fp8` KV) → SpecForge EAGLE-3 draft head → vLLM Verdict.
  - `compress/speculative-speedup` — `Qwen3-8B` zero-quantization SpecForge EAGLE-3 draft head + SGLang / vLLM / `llama-server` speculative launch commands.
  - `compress/convert-hybrid-gguf` — `Qwen3-1.7B` dense-to-hybrid Gated DeltaNet conversion (`standard`, 4× smaller KV cache) → dynamic GGUF (`max_kld: 0.05`, `32K` ctx, `q8_0` KV) → Long-Context Verdict.
  - `compress/convert-hybrid-mlx` — `Qwen3-1.7B` dense-to-hybrid Gated DeltaNet conversion (`standard`, fixed interval) → native 4-bit affine Apple Silicon MLX export → Native MLX Verdict.
