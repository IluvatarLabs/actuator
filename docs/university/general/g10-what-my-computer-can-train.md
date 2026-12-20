# What My Computer Can Train

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/00-actuator-studio-colab.ipynb)

---

## Check Your Own Machine First

Never guess whether a model will fit before downloading gigabytes of weights. Run:

```bash
actuator doctor
# Machine-readable JSON for scripts and coding agents:
actuator doctor --json
```

`actuator doctor` inspects your GPUs, VRAM (or Apple Silicon unified memory), installed extras, and prints every recommended model with its exact fit status. Before launching any run, `actuator train <data> --dry-run` computes the exact memory-safe batch size, quantization, gradient checkpointing, and LoRA configuration without writing files or touching the GPU.

---

## Hardware Fit Guide (Catalog Recipes Across 6 Tiers)

All starter recipes below live in Actuator's 97-recipe catalog across 12 categories (`actuator recipes list`) and use Apache-2.0 or permissive default models unless marked as requiring a Hugging Face license acceptance (such as Llama).

### 1. 8 GB NVIDIA GPU (RTX 3060 8 GB, RTX 4060, laptop GPUs)

- **Sweet spot:** 2B–4B models with 4-bit NF4 QLoRA (`--low-memory`, `padding_free: true`, `paged_adamw_8bit`).
- **Starter recipes:**
  - `sft/qwen3-4b-qlora` (`Qwen/Qwen3-4B`, Apache-2.0)
  - `sft/gemma4-e2b-qlora` (`google/gemma-4-E2B-it`)
  - `sft/llama3.2-3b-qlora` (`meta-llama/Llama-3.2-3B-Instruct`)
  - `science/lit-qa-grounded-sft` (`Qwen/Qwen3-4B`)
  - `sft/qwen4-35b-gguf-8gb` (35B MoE Packed-GGUF LoRA with 3-tier VRAM/RAM/SSD streaming in 8 GB; see [Packed-GGUF LoRA Guide](../compression/c4-packed-gguf-lora-8gb.md))
  - `compress/local-agent-8gb` (export and run compact quantized agents in 8 GB)

### 2. 12 GB NVIDIA GPU (RTX 3060 12 GB, RTX 4070)

- **Sweet spot:** 4B–8B QLoRA SFT, 4B KTO/DPO preference tuning, 3B–4B GRPO & Evolution Strategies, and long-context compression.
- **Starter recipes:**
  - `sft/llama3.1-8b-qlora` (`meta-llama/Llama-3.1-8B-Instruct`)
  - `sft/qwen3.5-4b-qlora` (`Qwen/Qwen3.5-4B`, hybrid linear-attention)
  - `preference/kto-qwen3-4b-qlora` (`Qwen/Qwen3-4B` KTO)
  - `rl/es-countdown-3b` (`Qwen/Qwen2.5-3B-Instruct` full-parameter ES)
  - `science/sci-math-units-grpo`, `science/sci-chem-grpo`, `science/sci-code-grpo` (`Qwen/Qwen3-4B`)
  - `compress/long-context-12gb`, `compress/moe-long-context-12gb`

### 3. Free 15–16 GB GPU (Free Google Colab 15 GB GPU, RTX 4080 16 GB)

- **Sweet spot:** 4B–14B QLoRA SFT, 4B–8B DPO/ORPO/SimPO, 4B GRPO (`env:python-exec`, `math-verify`, `judge:`), Vision-Language QLoRA, Safe-SFT, and single-GPU Circuit Breakers.
- **Starter recipes:**
  - `sft/qwen3-14b-qlora` (`Qwen/Qwen3-14B` on 16 GB)
  - `sft/deepseek-v4.1-flash-gguf-16gb` (244 GiB MoE Packed-GGUF LoRA with 3-tier streaming & `--engram-offload` in 16 GB)
  - `vision/gemma4-e2b-vision-qlora`, `vision/qwen3.5-4b-vision-qlora`, `vision/qwen2.5-vl-7b-qlora`
  - `preference/dpo-qwen3-8b-qlora`, `preference/simpo-qwen3-8b-qlora`, `preference/orpo-mistral-7b-qlora`
  - `rl/grpo-qwen3-4b-math-1gpu`, `rl/grpo-python-code-exec`, `rl/grpo-llm-judge-rubric`
  - `safety/safe-domain-sft`, `safety/circuit-breaker-qwen3-8b`, `safety/arete-values-sft-vs-dpo`

### 4. 24 GB NVIDIA GPU (RTX 3090, RTX 4090, 24 GB L4)

- **Sweet spot:** Full bf16 LoRA up to 8B, 4-bit QLoRA up to 32B (with offload), 11B Vision QLoRA, full-parameter 7B Evolution Strategies (`vllm`), 16-bit directional surgery (`actuator abliterate --heal`), and 24 GB MoE specialist compression.
- **Starter recipes:**
  - `sft/qwen3-8b-lora` (bf16 LoRA), `sft/qwen3-32b-qlora` (32B QLoRA + offload)
  - `vision/llama3.2-11b-vision-qlora`
  - `preference/dpo-llama3.1-8b-lora` (bf16 DPO LoRA)
  - `rl/es-math-7b-24gb` (`Qwen/Qwen2.5-7B-Instruct` full-weight vLLM ES)
  - `safety/de-preachify-overrefusal`, `safety/topic-abliterate-protected`
  - `compress/moe-specialist-24gb`

### 5. Multi-GPU (2× 24 GB, 2×–4× 48 GB / 80 GB GPUs)

- **Sweet spot:** Full-parameter 7B–8B fine-tuning (`FSDP2`), 70B QLoRA (`FSDP2`), 2-GPU Async GRPO (dedicated vLLM rollout GPU + training GPU), and multi-GPU Evolution Strategies.
- **Starter recipes:**
  - `sft/mistral-7b-full-finetune` (48 GB single GPU or 2× 24 GB FSDP2)
  - `sft/llama3.3-70b-fsdp2-qlora` (2×–4× 48 GB FSDP2 QLoRA)
  - `rl/grpo-qwen3-8b-async-2gpu`, `rl/grpo-verifiers-env`, `rl/grpo-harbor-coding-agent` (2× 24 GB)

### 6. Apple Silicon Mac (Apple M1 / Apple M2 / Apple M3 / Apple M4, 16 GB+ Unified Memory)

- **Sweet spot:** Native `mlx` engine (`uv pip install "actuator-train[mlx]"`) for SFT, DPO, ORPO, Evolution Strategies, and DWQ compression — with native `mlx_lm` held-out Verdicts and zero CUDA dependency.
- **Starter recipes:**
  - `sft/apple-silicon-mlx-qwen3-4b` (16 GB+ unified memory)
  - `preference/mac-dpo-qwen3-4b`, `preference/mac-orpo-qwen3-4b` (16 GB+ unified memory)
  - `rl/es-mac-mlx-4b` (backpropagation-free MLX ES, 16 GB+ unified memory)
  - `compress/mac-apple-silicon-dwq` (4-bit MLX deployment)
- On 32 GB–64 GB+ unified memory Macs, 8B–14B MLX LoRA runs comfortably; pass `--model Qwen/Qwen3-8B` and check `actuator train --dry-run` first.

---

## Practical Memory Tips When a Run Is Tight

1. Always pass `--low-memory` (enables 4-bit NF4 + `paged_adamw_8bit` + gradient checkpointing + `padding_free`).
2. Keep `max_length` matched to your actual 95th percentile row length instead of blindly setting `8192`.
3. Use `actuator train ... --fast` for a 2-minute smoke test before committing to multi-epoch runs.
4. For Blackwell / Ada GPUs (`SM89`–`SM120`), Actuator also supports `--fp8-training tensorwise|rowwise` and `--qat-scheme nvfp4|mxfp4|mxfp8` (see the **[Modular Compression Guide](../../compress.md)**).

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and tell me the best model, method, and catalog recipe for this machine:
1. Run `actuator doctor --json` and inspect detected GPUs/unified memory and installed extras.
2. Run `actuator recipes list` and match my hardware tier (8 GB, 12 GB, 15 GB, 24 GB, multi-GPU, or Apple Silicon Mac) to the right SFT, preference, and RL starter recipes.
3. Run `actuator train example:tiny-sft --fast --dry-run --json` to verify the exact auto-fitted recipe before executing any smoke test.
```

---

## What to Check in Your Preflight & Smoke Verdict

Before launching a long job on any of the six hardware tiers above, run `actuator doctor --json` and a `--dry-run` / `--fast` smoke run (`actuator train example:tiny-sft --fast`) and confirm these signals in `receipt.json` and `actuator explain --plain`:

| Check | Command / File | What a Healthy Result Looks Like |
| --- | --- | --- |
| **Hardware & engine detection** | `actuator doctor --json` | Reports your exact GPUs (VRAM) or Apple Silicon unified memory and marks your target recipe and engine (`actuator` on NVIDIA CUDA or `mlx` on Apple Silicon) ready |
| **Auto-fit plan** | `actuator train ... --dry-run --json` | Chooses safe quantization (`nf4` / `bf16`), batch size, gradient accumulation, and checkpointing without touching the GPU or throwing an OOM refusal |
| **Peak memory & throughput** | `receipt.json` (after `--fast` smoke run) | Peak VRAM or unified memory stays comfortably below your hardware ceiling with steady step times and zero swap thrashing |
| **Smoke Verdict & sanity** | `actuator explain <run_dir> --plain` | Clean paired Base vs. Trained receipt, valid `format-invariants`, and clean EOS termination before scaling up to full epochs |

---

## Next Steps

- Ready to build your first domain specialist? Go back to **[Your Documents to a Private Expert](g1-documents-to-private-expert.md)**.
- Working on biology, chemistry, or scientific computing? Explore the **[Scientific AI & Life Sciences Track](../life-sciences/index.md)**.
