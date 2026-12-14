# Valid Hypothesis Tests by Reinforcement Learning

*Actuator University — Scientific AI & Life Sciences Track · [Back to Life Sciences Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/08-grpo-tool-calling.ipynb)

---

## What You Will Build

Biostatistical analysis scripts fail in subtle, costly ways: using an unpaired t-test on paired samples, forgetting multiple-testing correction, returning a p-value outside `[0, 1]`, inverting confidence-interval bounds, or producing non-deterministic outputs across reruns because a random seed was omitted.

In this guide you will train `Qwen/Qwen3-4B` with **GRPO against Actuator's `env:sci-code` environment** so every model-written statistical analysis script is executed inside a hardened container and verified out-of-child:

1. Train on **simulated statistical datasets with known ground-truth effects** (plus `env:sci-code`'s built-in scientific computing tasks) — never touching the external evaluation benchmark during training.
2. Enforce out-of-child assertions (`stats_close`, `allclose`, `table_close`, and `reproducible`) evaluated in the trusted parent process inside locked-down Docker isolation (`ACTUATOR_PYTHON_EXEC_DOCKER=1`).
3. Evaluate generalization on strictly unseen hypothesis-testing tasks from **`May2222/P-Bench` (CC-BY-4.0)** plus `--canary science`.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Training Tasks** | Built-in `env:sci-code` tasks + your simulated statistical analysis tasks with known ground-truth effects (`sim_stats_tasks.jsonl`) | Apache-2.0 / Yours | Verifiable RL training set (never overlaps eval) |
| **Unseen External Evaluation** | `May2222/P-Bench` | **CC-BY-4.0** | Strictly unseen statistical hypothesis-testing evaluation benchmark (never trained on) |
| **Code Execution Verifier** | Built-in `env:sci-code` (`stats_close`, `allclose`, `table_close`, `reproducible`) | Apache-2.0 | Sandboxed scientific Python verifier |
| **Base Model & Starter Recipe** | `Qwen/Qwen3-4B` · `science/sci-code-grpo` | Apache-2.0 | 12–16 GB GPU QLoRA GRPO recipe |

---

## Step 1: Enable Fail-Closed Docker Isolation

`env:sci-code` executes model-written Python inside a hardened Docker container (`--network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges:true --user 65534:65534`, zero host mounts) whenever Docker is available. Set `ACTUATOR_PYTHON_EXEC_DOCKER=1` to fail closed if Docker is unavailable, and optionally point `ACTUATOR_SCI_CODE_DOCKER_IMAGE` at a scientific Python image containing `numpy`, `scipy`, and `pandas`:

```bash
export ACTUATOR_PYTHON_EXEC_DOCKER=1
export ACTUATOR_SCI_CODE_DOCKER_IMAGE=python:3.12-slim   # or your local numpy/scipy/pandas image
```

---

## Step 2: Train GRPO on `env:sci-code` (and Optional Simulated Stats Tasks)

Run the built-in starter recipe directly:

```bash
actuator recipes fetch science/sci-code-grpo --out sci-code-stats.yaml
actuator run sci-code-stats.yaml --dry-run
actuator run sci-code-stats.yaml
```

To add your own simulated biostatistics tasks (for example Mann-Whitney U, Welch's t-test, Benjamini-Hochberg FDR adjustment, survival log-rank tests, or paired Wilcoxon tests with exact ground-truth outputs), supply a JSONL file whose `tests` use `env:sci-code`'s parent-evaluated assertions:

```json
{"prompt": "Write a Python function `run_test(control, treated)` that performs a two-sided Welch's t-test and returns a dict with keys `stat`, `p_value`, `ci_low`, `ci_high` (95% CI for treated minus control).", "tests": ["assert stats_close(run_test([10.1, 9.8, 10.4, 10.0, 9.9], [12.3, 12.6, 12.1, 12.5, 12.2]), {'stat': -16.84, 'p_value': 1.86e-7, 'ci_low': 1.99, 'ci_high': 2.61}, rtol=5e-2, atol=1e-2)", "assert reproducible(run_test([10.1, 9.8, 10.4, 10.0, 9.9], [12.3, 12.6, 12.1, 12.5, 12.2]))"]}
```

Filter out trivial (always-solved) or impossible (never-solved) prompts first with `actuator data filter`, then run GRPO:

```bash
actuator data filter sim_stats_tasks.jsonl \
  --model Qwen/Qwen3-4B \
  --reward env:sci-code \
  --out filtered_stats_tasks.jsonl

actuator train filtered_stats_tasks.jsonl \
  --model Qwen/Qwen3-4B \
  --reward env:sci-code \
  --low-memory \
  --canary science \
  --out runs/sci-code-stats-grpo
```

> **Keep `May2222/P-Bench` strictly unseen:** Never include `P-Bench` rows in training or prompt filtering. Also consider adding hidden assertions (`hidden_tests`) to catch reward hacking if you train on custom tasks (see **[Catching Gamed RL Rewards](../safety-and-preference/s5-catch-gamed-reward.md)**).

---

## Step 3: Evaluate on Unseen `May2222/P-Bench` and Inspect the Verdict

```bash
# Inspect built-in held-out Verdict and scientific canary
actuator explain runs/sci-code-stats-grpo --plain

# Evaluate against strictly unseen May2222/P-Bench tasks
actuator eval runs/sci-code-stats-grpo/export-adapter \
  --against Qwen/Qwen3-4B \
  --data path/to/pbench_eval.jsonl \
  --out runs/sci-code-pbench-eval
```

Check three concrete outputs:
- **`stats_close` pass rate:** Verifies statistical validity (`0 <= p_value <= 1`, `ci_low <= ci_high`, numeric tolerances).
- **`reproducible` pass rate:** Catches unseeded Monte Carlo / bootstrap code that gives different answers across reruns.
- **Zero cheat flags (`detect_code_cheat`):** Confirms the model wrote genuine statistical code rather than hardcoding return literals.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and train a reproducible statistical hypothesis-testing model with `env:sci-code`:
1. Run `actuator doctor --json` and confirm Docker is available with `ACTUATOR_PYTHON_EXEC_DOCKER=1`.
2. Fetch `science/sci-code-grpo` (or filter ./sim_stats_tasks.jsonl with `actuator data filter --reward env:sci-code`), ensuring zero overlap with May2222/P-Bench.
3. Preview with `actuator run --dry-run` / `actuator train --dry-run --json`, then train GRPO with `--canary science`.
4. Run `actuator explain --json` and report pass rates on held-out tasks, reproducibility checks, and unseen P-Bench evaluation.
```

---

## What to Check in Your Verdict

Inspect `runs/sci-code-stats-grpo/receipt.json` and `runs/sci-code-pbench-eval/receipt.json` via `actuator explain --plain` before promoting your statistical coding checkpoint:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Held-out `env:sci-code` pass rate** | `runs/sci-code-stats-grpo/receipt.json` | Trained policy clears `stats_close`, `allclose`, and `table_close` assertions at a higher rate than the base model |
| **Reproducibility pass rate** | `receipt.json` (`reproducible` assertions) | Repeated runs return deterministic outputs (seeded sampling/bootstrapping) with zero flaky failures |
| **Anti-cheat integrity** | `receipt.json` (`rl_integrity` / `detect_code_cheat`) | Zero hardcoded return literals or assertion tampering, and hidden assertions (when configured) track visible pass rates |
| **Unseen `May2222/P-Bench` & `--canary science`** | `runs/sci-code-pbench-eval/receipt.json` | Gains transfer to strictly unseen hypothesis-testing problems while general scientific ability holds steady |

---

## Next Steps

- Working on small-molecule generation and reaction balancing? Continue to **[Chemistry & Molecular Design with RDKit Rewards](l4-chemistry-rdkit-rl.md)**.
- Need dimensional/SI unit and symbolic formula verification? Try `recipes/catalog/science/sci-math-units-grpo.yaml` (`env:sci-math`).
