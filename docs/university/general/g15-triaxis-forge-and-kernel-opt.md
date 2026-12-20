# Tri-Axis Self-Improvement: Weights, Harnesses & Custom Kernels

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

---

## What You Will Build

Most post-training pipelines optimize only one lever: model weights. Yet in real production systems, end-to-end capability and speed depend on **three coupled axes**:

1. **Weights (`actuator forge`):** Generational SFT → DPO / GRPO improvement using zero-merge adapter chaining (`init_adapter_path`), `shared-backbone` MoE LoRA, cumulative family-stratified replay, disjoint confirmation slices, and automatic rollback whenever a new generation does not statistically beat the reigning champion.
2. **Harnesses (`actuator harness` / `gepa` / `skillopt`):** Refining instructions, skills, tool rules, and compaction settings guarded by a Semantic Floor so behavioral changes cannot silently break existing tasks.
3. **Custom GPU & Metal Kernels (`actuator kernel-opt`):** Optimizing LLM inference hotspots (Triton/CUDA on NVIDIA GPUs and MLX/Metal on Apple Silicon) under a strict 5-stage anti-cheat verifier with physical HBM/SLC roofline checks and SHA-256-sealed serving-kit export (`--kernel-kit`).

Actuator unifies all three inside an Apache-2.0 composable stack: run any single axis standalone, mine verified recovery pairs straight from your Git/PR history (`actuator forge mine`), drive custom interactive training loops through the two-lane **`actuator trainer-api`**, or coordinate all three axes under one sealed split and spend cap with **`actuator triaxis`**.

---

## Catalog Recipes & Commands

| Workflow | Command / Catalog Recipe | Hardware | What It Produces |
| --- | --- | --- | --- |
| **Git / PR Recovery RSI** | `actuator forge mine` · `rsi/pr-feedback-rsi` | NVIDIA GPU or Apple Silicon Mac | PII-scrubbed, SHA-256-stamped SFT + DPO pairs mined from bug-fix commits & PR reviews → gated Forge loop |
| **Harness + Weight Forge** | `rsi/harness-weight-forge` | Linux NVIDIA GPU + Docker 28+ | Alternates Semantic-Floor harness refinement with generational weight updates under disjoint confirmation slices |
| **Custom Kernel Optimization** | `actuator kernel-opt` · `kernels/kernel-opt-triton` | NVIDIA CUDA (Triton) or Apple Silicon (`mlx`) | Parent-graded verified kernels + deterministic knob autotune + SHA-256 serving kit (`--kernel-kit`) |
| **Kernel Synthesis RL** | `kernels/kernel-bench-rl` (`env:kernel-bench`) | NVIDIA GPU (12–24 GB+) | GRPO training over 60 deterministic tasks across 15 LLM-inference kernel families |
| **Generational Kernel RSI** | `rsi/selfforge-kernel-rsi` | NVIDIA GPU | Envelope-matched SFT → Execution-Outcome DPO with family-stratified replay & rollback |
| **Tri-Axis Co-Optimization** | `actuator triaxis` · `rsi/triaxis-coopt` | NVIDIA GPU (+ optional Docker for harness leg) | Sealed 3-way split, unified spend cap (`SpendLedger`), kernel ↔ weight (and opt-in harness) co-opt + attribution |
| **Interactive Trainer API** | `actuator trainer-api serve` | NVIDIA GPU | Local bearer-authenticated HTTP API for custom loss steps, forward/backward microbatching, sampling, and adapter export |

---

## Workflow 1: Mine Your Own Git & PR History Into a Gated Forge Loop

Every merged bug-fix commit or pull-request review cycle in your repository is a natural preference pair (the failing or changes-requested diff vs. the passing merged fix). `actuator forge mine` extracts those recoveries with automatic PII scrubbing and SHA-256 provenance, then feeds them into a generational Forge campaign that promotes a new checkpoint **only** when it beats the prior champion on a fresh disjoint confirmation slice:

```bash
# Step 1: Mine verified recovery pairs from a local Git repo (or --pr-export pr_export.json)
actuator forge mine \
  --repo /path/to/your/repo \
  --out runs/pr-feedback-rsi/mined

# Step 2: Dry-run and launch the generational Forge recipe
actuator run recipes/catalog/rsi/pr-feedback-rsi.yaml --dry-run
actuator run recipes/catalog/rsi/pr-feedback-rsi.yaml --out runs/pr-feedback-rsi

# Step 3: Inspect champion lineage, rollbacks, and confirmation slice receipts
actuator forge status --output-dir runs/pr-feedback-rsi/
```

**Why disjoint confirmation slices matter:** If you evaluate 5 consecutive generations on the same validation set, you overfit the validation set. Forge draws a fresh sealed confirmation slice per generation, enforces per-family non-regression floors, refuses cleanly with `pool_exhausted` once the confirmation pool is spent, and rolls back rejected generations while recording diagnostics in rejection memory for the next generation's curriculum.

---

## Workflow 2: Optimize & Certify Custom Kernels (`actuator kernel-opt`)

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
actuator export runs/kernel-opt-triton/01-kernel_opt \
  --kernel-kit \
  --parity-receipt parity.json \
  --out runs/kernel-opt-triton/export
```

*Reference measurements (shipped code):*
- **NVIDIA Blackwell RTX PRO 6000:** Fused `@triton.jit` `rmsnorm` (`4096×8192 bf16`) passed 5/5 anti-cheat stages at `87.42 µs` vs. `684.22 µs` (**`7.83×`** GPU speedup, `1,518.1 GB/s` = `85.7%` theoretical HBM bandwidth); packaged `torch.ops.actuator_kit.rmsnorm` measured **`16.94×` eager / `10.20×` `torch.compile(fullgraph=True)`**.
- **Apple Silicon (`mlx`):** `60/60` reference Metal kernels verified cleanly (`254 GB/s` live roofline) with `5/5` synthetic anti-cheat witnesses rejected.

---

## Workflow 3: Coordinate Weights, Kernels & Harnesses (`actuator triaxis`)

When you want kernel wins to feed directly into weight training (and optionally pair both with Semantic-Floor harness refinement), run **`rsi/triaxis-coopt`**:

```bash
actuator run recipes/catalog/rsi/triaxis-coopt.yaml --dry-run
actuator run recipes/catalog/rsi/triaxis-coopt.yaml --out runs/triaxis-coopt

# Inspect completed attribution and certification status
actuator triaxis status --output-dir runs/triaxis-coopt/
```

For researchers building custom RL loops or custom loss functions without fighting monolithic trainers, Actuator also ships a local Apache-2.0 **Interactive Trainer API** (`actuator trainer-api serve`) with 13 built-in losses plus client-side custom loss steps, 256-bit bearer auth, and exact microbatch gradient parity (`max diff 5.96e-8` across 392 LoRA tensors verified on `Qwen/Qwen3-0.6B`).

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and run a gated kernel optimization or Git/PR Forge campaign:
1. Run `actuator doctor --json` and confirm GPU/Metal readiness.
2. For kernel optimization: run `actuator run recipes/catalog/kernels/kernel-opt-triton.yaml --dry-run`, then execute and report per-family parity, physical roofline validity, and verified speedup.
3. For Git/PR RSI: run `actuator forge mine --repo . --out runs/pr-rsi/mined`, validate `recipes/catalog/rsi/pr-feedback-rsi.yaml`, run with `--max-cost-usd`, and inspect `actuator forge status --output-dir runs/pr-rsi/`.
```

---

## What to Check in Your Verdict & Receipts

| Axis | Receipt / Command | What Must Pass Before Promotion |
| --- | --- | --- |
| **Weights (`forge`)** | `decision.tsv`, `forge_state.json`, `actuator forge status` | Statistically significant gain on a **fresh disjoint confirmation slice**, zero per-family non-regression breaches, canary clean |
| **Kernels (`kernel-opt`)** | `receipt.json`, `verify_serving_kit()` | `5/5` anti-cheat stages pass, `fresh_inputs_per_cycle: true`, `physical_floor.valid: true`, non-baseline SHA-256, `>= 1.05×` speedup + full-model parity |
| **Tri-Axis (`triaxis`)** | `actuator triaxis status` | Unified spend cap respected, untouched-test attribution computed cleanly, rejected legs rolled back cleanly |
