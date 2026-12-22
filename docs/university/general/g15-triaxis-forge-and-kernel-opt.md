# Custom GPU & Metal Kernel Optimization

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

---

## What You Will Build

Training better weights is only half of serving speed: real inference latency also depends on custom GPU and Metal kernels for bottleneck ops (`rmsnorm`, `silu_mul`, `softmax`, `gemv`, `dequantize_g64`). Actuator's Apache-2.0 **`actuator kernel-opt`** stack profiles your model's hotspots, verifies candidate Triton/CUDA and MLX/Metal kernels under a strict **5-stage parent-graded anti-cheat verifier**, and exports SHA-256-sealed serving kits (`--kernel-kit`) — paired with **`env:kernel-bench`** GRPO for training models to write faster verified kernels.

---

## Catalog Recipes & Commands

| Workflow | Command / Catalog Recipe | Hardware | What It Produces |
| --- | --- | --- | --- |
| **Custom Kernel Optimization** | `actuator kernel-opt` · `kernels/kernel-opt-triton` | NVIDIA CUDA (Triton) or Apple Silicon (`mlx`) | Parent-graded verified kernels + deterministic knob autotune + SHA-256 serving kit (`--kernel-kit`) |
| **Kernel Synthesis RL** | `kernels/kernel-bench-rl` (`env:kernel-bench`) | NVIDIA GPU (12–24 GB+) | GRPO training over 60 deterministic tasks across 15 LLM-inference kernel families |

---

## Workflow 1: Optimize & Certify Custom Kernels (`actuator kernel-opt`)

GPU and Metal kernel optimization is notoriously vulnerable to benchmarking illusions (caching outputs across repeats, reading pre-warmed L2 memory, or mutating inputs in place). Actuator's **`actuator kernel-opt`** runs every candidate through a **5-stage parent-graded anti-cheat verifier**:

1. **AST & restricted-builtins sandbox** (no sneaky host reads or timing overrides).
2. **Fresh randomized inputs per timing cycle** (zero cross-cycle input reuse) with C-level CUDA event brackets (`cuda.Event`) and L2 cache flushing on NVIDIA, or tightened SLC/HBM roofline brackets on Apple Silicon Metal (`mlx`).
3. **Post-candidate parent grading** (reference outputs are never pre-written where a candidate could read them).
4. **Physical bandwidth roofline verification** (rejects physically impossible timings exceeding hardware memory bandwidth).
5. **SHA-256 kernel-bound receipts & serving-kit export (`--kernel-kit`)** registering verified PyTorch custom ops / vLLM plugins only after full-model prompt parity passes.

```bash
# Inspect the built-in 15-family, 60-task kernel benchmark suite
actuator kernel-opt bench --help

# Run the 5-family kernel optimization pipeline (rmsnorm, silu_mul, softmax, gemv, dequantize_g64)
actuator run recipes/catalog/kernels/kernel-opt-triton.yaml --out runs/kernel-opt-triton

# Package a SHA-256-sealed serving kit after full-model prompt parity verification
actuator export runs/kernel-opt-triton/steps/kernel_opt \
  --kernel-kit \
  --parity-receipt parity.json \
  --out runs/kernel-opt-triton/export
```

*Reference measurements (shipped code):*
- **NVIDIA Blackwell RTX PRO 6000:** Fused `@triton.jit` `rmsnorm` (`4096×8192 bf16`) passed 5/5 anti-cheat stages at `87.42 µs` vs. `684.22 µs` (**`7.83×`** GPU speedup, `1,518.1 GB/s` = `85.7%` theoretical HBM bandwidth); packaged `torch.ops.actuator_kit.rmsnorm` measured **`16.94×` eager / `10.20×` `torch.compile(fullgraph=True)`**.
- **Apple Silicon (`mlx`):** `60/60` reference Metal kernels verified cleanly (`254 GB/s` live roofline) with `5/5` synthetic anti-cheat witnesses rejected.

---

## Workflow 2: Train a Kernel-Writing Model with GRPO (`env:kernel-bench`)

Use the built-in `env:kernel-bench` environment (60 deterministic LLM-inference kernel tasks across 15 bottleneck op families, graded by the same 5-stage anti-cheat verifier) to fine-tune a coding model directly with GRPO:

```bash
actuator run recipes/catalog/kernels/kernel-bench-rl.yaml --dry-run
actuator run recipes/catalog/kernels/kernel-bench-rl.yaml --out runs/kernel-bench-rl
actuator explain runs/kernel-bench-rl --plain
```

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and run a gated kernel optimization campaign:
1. Run `actuator doctor --json` and confirm GPU/Metal readiness.
2. Run `actuator run recipes/catalog/kernels/kernel-opt-triton.yaml --dry-run`, then execute and report per-family parity, physical roofline validity, and verified speedup.
3. Package the verified serving kit with `actuator export ... --kernel-kit` only after parity passes.
```

---

## What to Check in Your Verdict & Receipts

| Axis | Receipt / Command | What Must Pass Before Promotion |
| --- | --- | --- |
| **Kernels (`kernel-opt`)** | `receipt.json`, `verify_serving_kit()` | `5/5` anti-cheat stages pass, `fresh_inputs_per_cycle: true`, `physical_floor.valid: true`, non-baseline SHA-256, `>= 1.05×` speedup + full-model parity |
| **Kernel RL (`env:kernel-bench`)** | `actuator explain <run_dir> --plain` | Unseen kernel pass rate improves over base with zero anti-cheat rejections |
