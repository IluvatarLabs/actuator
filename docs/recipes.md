# Recipes, YAML Configs & Full Optionality

Start with one command (`actuator train`) or start directly from a reproducible YAML file (`actuator run`). Both execute the exact same pipeline.

---

## 1. Using the 34-Recipe Production Catalog

Actuator ships 34 ready-to-run YAML files across **SFT, Vision, DPO/KTO/ORPO, GRPO/Agentic RL, Distillation, and Merging** (refusal removal and quantized export are the `actuator abliterate` and `actuator export` commands, which take no file) in [recipes/catalog/](../recipes/catalog/README.md).

```bash
# List all catalog recipes and minimum VRAM requirements
actuator recipes list

# Copy any recipe into your project to edit and version-control
actuator recipes fetch sft/qwen3-4b-qlora --out my-sft.yaml

# Dry-run validate (read-only) before starting GPU work
actuator run my-sft.yaml --dry-run

# Run end-to-end
actuator run my-sft.yaml
```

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
- **Checkpointing:** On an NVIDIA GPU, rolling checkpoints are **enabled by default** (`save_total_limit: 2`), so a canceled run or a lost power supply never discards the training done (`actuator resume`). On a Mac, mlx-lm's checkpoints are not kept after the run stops, so an interrupted run starts again.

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
  kind: sft                  # sft | dpo | kto | orpo | grpo | distill
  dataset: my-data.jsonl     # local file or Hugging Face dataset ID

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

eval:
  mode: fast                 # fast | strict | judge:<model> | none
  heldout_fraction: 0.1
  generation_samples: 8
  canary: false
  strict_gate: false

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
  fast_qsa: true
  fused_norm: true
  fused_loss: true
  compile_layers: true
```

`engine_args` is read by the `actuator` and `unsloth` engines only.

---

## 5. Long-Context & MoE Toggles (`fast_qsa`, `experts_in_4bit`, `moe_chunk_size`, `ple_cpu_offload`)

Actuator pairs sane defaults with full per-lever optionality for long-context training and inference:

### MoE Long-Context Memory & Speed Toggles (Training)

| Key | Type / Default | Purpose |
| --- | --- | --- |
| `engine_args.fast_qsa` | `bool` (`true` on `actuator`) | Exact chunked QSA indexer and indexed sparse attention on QSA architectures for sparse long-context training (gracefully inactive on non-QSA models) |
| `training.experts_in_4bit` | `bool \| null` (`null` = auto on `quantization: nf4`) | Hold frozen stacked 3D MoE routed expert weights in 4-bit NF4 while keeping adapted linear layers in their declared precision (e.g. BF16); incompatible with `training.use_vllm: true` |
| `training.moe_chunk_size` | `int \| null` (`null` / `0` = off) | Slice sparse MoE MLP forwards along sequence length (for example `16384`) to cap long-context backward activation spikes |
| `training.ple_cpu_offload` | `bool \| null` (`null` = off) | Keep frozen per-layer / n-gram embedding tables in host CPU RAM while active layers stay on CUDA |

### Open-DBSA Sparse Attention (Inference & No-Grad Evaluation Only)

Open-DBSA's Triton FlashAttention kernel is forward-only (no-grad inference and evaluation). Training recipes refuse `open_dbsa: {enabled: true}` rather than falling back to slow per-block PyTorch autograd gathers. Use `engine_args.fast_qsa: true` for sparse training, and enable Open-DBSA for 24 GB long-context inference and evaluation from the Python SDK (`OpenDBSAConfig.preset("balanced" | "equal8k_fast" | "recall_fine" | "cpu_offload_1m")` + `actuator.enable_open_dbsa(model, cfg)` — see [Python SDK](python-sdk.md#51-open-dbsa-sparse-attention-opendbsaconfig-enable_open_dbsa-disable_open_dbsa)).

---

## 6. Swapping Engines (`--engine`)

Every engine runs the same data pipeline, split, and held-out Verdict. The `mlx` engine cannot run the canary, closed-loop control, probe scoring during training, best-checkpoint selection, early stopping, or a probe pack in the default check: a recipe that names `training.engine: mlx` with one of them is refused before anything is downloaded, and `actuator train` picks the general engine for them on a Mac:

| Engine | Best for | Notes |
| --- | --- | --- |
| `actuator` *(default on CUDA)* | Single GPU and multi-GPU FSDP2 across any HF architecture | Model-agnostic Triton fused LoRA, NF4 decode, RMSNorm, chunked cross-entropy with Gemma logit softcapping, and compiled layers |
| `unsloth` | Drop-in comparison or Unsloth-specific workflows | Supports both text (`FastLanguageModel`) and vision (`FastVisionModel`); requires `pip install "actuator-train[unsloth] @ git+https://github.com/IluvatarLabs/actuator.git"` |
| `trl` | Stock Hugging Face TRL reference baseline | Zero custom kernels; ideal for verifying numerical equivalence |
| `mlx` | Apple Silicon Macs (`Apple M1`–`Apple M4`) | Native `mlx-lm` / `mlx-lm-lora` training and native `mlx_lm` held-out scoring |

Switch engines from the CLI with one flag:

```bash
actuator train my-data.jsonl --model Qwen/Qwen3-4B --engine unsloth
```

---

## 7. Multi-GPU Training (DDP & FSDP2)

Scale any run across multiple GPUs with `--gpus N`:

```bash
actuator train my-data.jsonl --model meta-llama/Llama-3.3-70B-Instruct --low-memory --gpus 4
```

Actuator chooses DDP when the model fits on one GPU and FSDP2 sharding when it spans multiple GPUs, keeping per-module Triton kernels (`FusedLoraLinear`, `fused_loss`, `fused_norm`, `fast_attention`) active under FSDP2. See [sft/llama3.3-70b-fsdp2-qlora.yaml](../recipes/catalog/sft/llama3.3-70b-fsdp2-qlora.yaml).

---

## 8. Optional ML-Native Closed-Loop Control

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
    replay_ratio: 0.1        # optional general-instruct replay ratio to prevent forgetting
    replay_dataset: general.jsonl
  adaptive_kl:
    target: 0.06             # multiplicative dual update (PPO/TRL pattern)
    init_value: 0.05
    factor: 1.5
    min_value: 0.01
    max_value: 10.0

training:
  select_best: true          # evaluate rolling checkpoints on held-out dev split
  early_stopping_patience: 3 # stop early on dev-loss plateau (--early-stop)
```

For early stopping on a development split, set `training.select_best: true` and `training.early_stopping_patience: 3` (or pass `--early-stop` to `actuator train`).

From the CLI, enable preservation with a single flag:

```bash
actuator train domain-qa.jsonl --model Qwen/Qwen3-4B --preserve-kl 0.05 --replay-mix general.jsonl:0.1 --canary
```
