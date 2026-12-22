# Composable Lego Pipelines in YAML and Actuator Studio

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/00-actuator-studio-colab.ipynb)

---

## Why Order Matters When Chaining Model Transformations

Real post-training rarely stops at one `sft` call. A production model often moves through several distinct transformations:

- Data filtering / trace import → SFT → DPO or GRPO → safety or epistemic audit → Dynamic GGUF / MLX / vLLM quantization → Quantized Verdict
- Or for agent systems: Verifier hygiene → Task qualification → Harness refinement (`gepa` / `skillopt`) ↔ Weight updates (`coopt`) → Held-out Attribution Verdict → Verified `.zip` bundle

The catch is that **order matters**, and some combinations are incompatible (for example, running quantization before LoRA training without a packed-GGUF backend, evaluating a quantized model before it is exported, or mixing CUDA-only blocks with an Apple Silicon MLX run).

Actuator treats every capability as a **composable Lego block** with declared input/output artifact contracts and ordering constraints. Whether you compose blocks visually in **Actuator Studio → Build a Pipeline** or directly in YAML (`actuator validate` / `actuator run`), invalid combinations and out-of-order steps fail loudly *before* downloading weights or spending GPU time.

---

## Understanding Actuator's Three Recipe Shapes

Actuator's 97-recipe catalog across 12 categories (`actuator recipes list`) uses three clean YAML shapes — all executed by the same `actuator run RECIPE.yaml` command:

| Recipe Shape | Top-Level Key | When to Use It | Examples in Catalog |
| --- | --- | --- | --- |
| **Single-Stage Recipe** | `transform:` | One training, preference, RL, distillation, or specialist stage + automatic Before/After Verdict | `sft/qwen3-4b-qlora`, `distill/self-distill-1gpu`, `rl/grpo-qwen3-4b-math-1gpu` |
| **Linear Multi-Stage Pipeline** | `stages:` | Sequential model transformations where each stage feeds its output artifact into the next (train → prune/rotate → quantize → quantized eval; or kernel-opt) | `compress/local-agent-8gb`, `compress/moe-long-context-12gb`, `science/biomed-decision-sft`, `kernels/kernel-opt-triton` |
| **DAG / Multi-Step Pipeline** | `steps:` | Named steps with explicit `inputs:` wiring (`from_step` / `artifact`), harness qualification, alternating co-optimization, specialist bundling, or multi-lever attribution | `harness/coopt-alternating`, `harness/company-brain-sdft-skald`, `specialist/decision-triage-pipeline`, `distill/cspd-compose-qwen3-4b` |

---

## Workflow 1: Build, Validate & Auto-Order Visually in Actuator Studio

Launch Actuator Studio locally (or open the Actuator Desktop app):

```bash
actuator ui
```

1. Open **Build a Pipeline** from the left sidebar (or command palette).
2. Choose **Visual Blocks** to add blocks from the live executable palette (`GET /v0/pipeline/blocks` — every block shown is live and executable on your installed Actuator build), or load any existing starter from the 3-group catalog picker (**Single-Stage**, **Linear `stages:`**, and **Multi-Step `steps:`**).
3. Click **Validate**: Studio calls `POST /v0/validate` to run Actuator's topological dependency and compatibility checker.
   - If two blocks are out of order, Studio surfaces a one-click **Fix Order** button that reorders steps into a valid topological sequence automatically.
   - Expert-locked operations (such as refusal surgery or vocabulary trimming) stay locked unless explicitly enabled under **Settings → For Experts**.
4. Switch between **Visual Blocks** and **YAML** at any time — the YAML stays deterministically synchronized with the visual graph, and finished pipeline runs support one-click **Train Again** while preserving your exact `source.yaml`.
5. Click **Start Pipeline** to monitor step-by-step live SSE progress (`pipeline_steps`).

---

## Workflow 2: Inspect Attribution Charts & Download Verified Bundles

When a multi-lever pipeline (such as alternating harness + weight co-optimization or a multi-step agent run) finishes, open the **Results** and **Export** tabs in Studio — or inspect from the CLI:

```bash
# Plain-English Verdict, step receipts, and attribution summary
actuator explain runs/my-pipeline --plain

# Machine-readable JSON receipt for CI/CD and coding agents
actuator explain runs/my-pipeline --json
```

In Actuator Studio:
- **Attribution Charts (native SVG):** View the **Arm Progression** bar chart (Baseline vs. Harness-Only vs. Weights-Only vs. Co-Optimized with 95% CI and synergy readout), **Token-Budget Efficiency Curve**, and **Effort Frontier** directly inside **Results**.
- **Cryptographically Sealed Bundle Downloads:** On the **Export** tab, Studio verifies every file's SHA-256 digest in `manifest.json` against `receipt.json` before enabling `.zip` download. If a bundle or harness patch has been tampered with on disk, Studio keeps the Export tab reachable with a red **Integrity check failed** banner listing the exact SHA-256 mismatch and refuses download cleanly.

---

## Workflow 3: Compose and Validate Pipelines from the CLI

Every visual pipeline is just a readable YAML file you can check into Git and validate in CI with zero GPU hardware:

```bash
# Fetch a multi-stage compression pipeline or multi-step harness pipeline
actuator recipes fetch compress/local-agent-8gb --out my-pipeline.yaml

# Validate schema, block ordering, and hardware compatibility with zero downloads
actuator validate my-pipeline.yaml --json

# Dry-run the full execution plan before committing GPU time
actuator run my-pipeline.yaml --dry-run

# Run end-to-end
actuator run my-pipeline.yaml --out runs/my-pipeline
```

You can also inspect pairwise block compatibility directly from Python:

```python
import actuator

report = actuator.check_compatibility(
    model="Qwen/Qwen3-8B",
    method="sft",
    quantization="nf4",
    export_format="gguf",
)
print(report)
```

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and compose a validated multi-stage Actuator pipeline for my goal:
1. Run `actuator doctor --json` and `actuator recipes list` to find the closest starter (`stages:` or `steps:`).
2. Fetch the starter with `actuator recipes fetch <id> --out pipeline.yaml`, customize only the model/data/export parameters I specified, and validate with `actuator validate pipeline.yaml --json`.
3. Preview with `actuator run pipeline.yaml --dry-run` before running.
4. After execution, run `actuator explain <run_dir> --json` and verify every stage receipt and bundle SHA-256 digest.
```

---

## What to Check Before Running a Multi-Step Pipeline

| Check | Command / Studio Control | What a Healthy Result Looks Like |
| --- | --- | --- |
| **Ordering & contract validation** | `actuator validate pipeline.yaml --json` / Studio **Validate** | `valid: true`, `0` compatibility conflicts, valid topological step order |
| **Hardware fit across all stages** | `actuator run pipeline.yaml --dry-run` | Every stage fits your GPU / Apple Silicon budget (e.g., training VRAM + export/merge RAM + KV cache) |
| **Per-stage receipts** | `actuator explain <run_dir> --plain` | Every stage has its own receipt, timing, and paired Verdict |
| **Bundle integrity** | Studio **Export** tab / `actuator explain` | `verified: true` with matching SHA-256 file digests in `manifest.json` |
