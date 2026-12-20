# Post-Training Failure Modes & GPU-Cluster Reliability

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/00-actuator-studio-colab.ipynb)

---

## Why Most Post-Training Runs Fail Quietly

Published training reports usually show smooth loss curves and clean benchmark tables. Real post-training and cluster runs rarely fail that politely. As Hugging Face's open practitioner textbook *The Smol Training Playbook* (*The Secrets to Building World-Class LLMs*, CC-BY-4.0, covering *Training Compass*, *Infrastructure Setup*, *Handling Loss Spikes*, *Midtraining & Domain Adaptation*, and *Post-Training*) emphasizes, most wasted GPU hours come not from exotic architecture bugs, but from quiet engineering failures: corrupted token masks, cross-split leakage, loss spikes that poison later checkpoints, catastrophic forgetting disguised by falling training loss, and hardware or multi-node interruptions without resumable state.

The antidote is simple: **treat small-scale runs as a failure-mode laboratory first, and make every failure loud before scaling compute.** This guide maps the concrete failure modes that break post-training and multi-GPU clusters directly to the Actuator checks, guards, and recovery commands that catch them automatically.

---

## The Seven Failure Modes & How Actuator Catches Each One

| # | Failure Mode | What Breaks Silently Without Checks | Actuator Guard & Exact Command |
| --- | --- | --- | --- |
| 1 | **Bad tokenization, empty assistant spans, or wrong chat template** | Model trains on prompt tokens or trains on zero non-masked tokens; loss looks flat or suspiciously low while answers degrade | `actuator data validate data.jsonl --method sft --model <model>` inspects exact trained-token masks, empty turns, and chat-template framing before touching a GPU |
| 2 | **Cross-split leakage & near-duplicate memorization** | Held-out metrics look artificially strong while real-world accuracy stalls because copies of the same document, patient, or repository appear in both train and eval | `actuator data split data.jsonl --group-by <col> --near-duplicates --out splits/` enforces group-stratified disjoint splits, MinHash near-dedup, and 8-gram eval contamination checks |
| 3 | **Loss spikes, gradient explosions & NaN drift** | A handful of corrupted rows or a learning-rate spike blows up weights mid-run; without clipping and guards, hours of training diverge | Built-in `actuator/control/safety` (gradient clipping, NaN/Inf detection, ZClip spike protection) plus rolling checkpoints enabled by default |
| 4 | **Catastrophic forgetting & over-confident calibration drift** | Training loss drops steadily while general reasoning, safety boundaries, or probability calibration quietly collapse | Default paired Before/After Verdict (`actuator explain --plain`) + `--canary` / `--canary science` + `--eval epistemic` / `--eval safety` + `--preserve-kl` / `--preserve-safety` |
| 5 | **Reward hacking & broken verifiers in RL** | In GRPO, the policy exploits a leaky checker, always-1 reward, or empty-answer loophole; reward climbs to `1.0` while true task quality collapses | `actuator env check <env>` pre-flight integrity checks (`reference >= 1.0`, `empty <= 0.0`, `known_wrong <= 0.0`), `OnlineShortcutMonitor`, hidden-test cheating rate, and opt-in `GRAFT` |
| 6 | **VRAM cliffs, hardware mismatches & multi-GPU OOM** | A run downloads 15–70 GB of weights and crashes 20 minutes later on activation memory, KV cache, or an unsupported dtype/device | `actuator doctor --json`, `actuator train ... --plan --json`, and `actuator validate recipe.yaml` check VRAM/KV fit, FSDP2 placement, and hardware contracts pre-load with zero GPU spend |
| 7 | **Node drops, spot preemptions & unresumable runs** | A 12-hour single-GPU or multi-GPU cluster job hits a preemption, thermal throttle, or SSH drop and loses all progress | Rolling checkpoints on by default + atomic cursor state + `actuator resume <run_dir>` + `--max-cost-usd` hard spend ceiling |

---

## Step 1: Run the "Smol" Preflight Protocol Before Scaling Compute

Following the small-scale ablation principle from *The Smol Training Playbook* (*Training Compass: Why → What → How*), never launch an expensive multi-hour or multi-node job before proving the full pipeline on a fast small-model pass:

```bash
# 1. Inspect GPUs, VRAM, installed extras, and FSDP2/MLX readiness
actuator doctor --json

# 2. Validate token masks, PII, near-duplicates, and group-disjoint splits
actuator data validate raw_data.jsonl \
  --method sft \
  --model Qwen/Qwen3-4B \
  --scrub-pii \
  --dedupe \
  --quality-json quality_report.json

actuator data split raw_data.jsonl \
  --group-by doc_id \
  --near-duplicates \
  --out splits/

# 3. Preview exact VRAM fit, step budget, and estimated cost with zero GPU spend
actuator train splits/train.jsonl \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --plan \
  --max-cost-usd 25.0 \
  --json
```

If anything is misconfigured — wrong column names, empty masked completions, a recipe requiring CUDA on a Mac, or an OOM batch size — Actuator refuses upfront (`exit 2`) with a concrete remedy before downloading weights or burning cluster time.

---

## Step 2: Catch Silent Quality Drift & Forgetting Early

A falling training loss proves only that the optimizer minimized loss on training tokens. On multi-step runs, two real failure patterns recur:

1. **General-capability forgetting (SFT at aggressive LR):** In Actuator's 3-seed `Qwen2.5-7B-Instruct` preservation study ([Catastrophic Forgetting Study](../../forgetting-study.md)), uncontrolled LoRA SFT at `lr=2e-4` improved held-out domain NLL cleanly (`1.2424 -> 1.0602`) while dropping 541-prompt `ifeval` instruction following by **-12.63 percentage points** (`71.72% -> 59.09%`, `p = 1.98e-30`). Switching to static Triton Fused KL (`--preserve-kl 2.0`) held `ifeval` at **`71.41%`** (`p = 0.756` vs. untouched base) with **`+0.0 MiB`** peak VRAM overhead.
2. **Confidence-calibration collapse:** Fine-tuning on multiple-choice or classification tasks frequently improves NLL while making the model wildly overconfident on wrong answers (higher Brier score and ECE). Adding `--eval epistemic` catches calibration regression automatically in the Verdict.

Run a fast smoke test with forgetting and calibration guards enabled before scaling up:

```bash
actuator train splits/train.jsonl \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --fast \
  --preserve-kl 2.0 \
  --canary \
  --eval epistemic \
  --out runs/smoke-checked

actuator explain runs/smoke-checked --plain
```

Check three lines in `actuator explain --plain` before launching the full run:
- **Held-out Verdict:** statistically significant improvement on strictly unseen rows (`p < 0.05`), with zero greedy repetition loops or broken EOS endings.
- **Canary retention:** general skills did not drop while learning the new task.
- **Peak VRAM & step time:** steady step cadence with comfortable VRAM headroom below your GPU ceiling.

---

## Step 3: Multi-GPU & Cluster Reliability Hygiene

When moving from a single 8–24 GB card to 2×–8× GPUs with FSDP2 (`recipes/catalog/sft/llama3.3-70b-fsdp2-qlora.yaml` or `actuator train ... --gpus 2`), cluster reliability depends on four mechanical habits (*The Smol Training Playbook*, *Infrastructure Setup* & *Handling Loss Spikes*):

1. **Always check multi-GPU placement and offload pre-flight:**
   ```bash
   actuator run recipes/catalog/sft/llama3.3-70b-fsdp2-qlora.yaml --dry-run
   # Or add CPU parameter offload when VRAM is tight on 2+ GPUs:
   actuator train splits/train.jsonl --model Qwen/Qwen3-32B --gpus 2 --fsdp-offload --plan
   ```
2. **Keep checkpoints rolling and resume cleanly after any interruption:**
   Actuator enables rolling checkpoints by default and writes atomic resume state. If a spot node preempts, a cluster job times out, or you stop a run manually (`actuator stop <run_dir>`), resume from the exact checkpoint without re-running completed steps:
   ```bash
   actuator resume runs/cluster-run
   ```
3. **Never tie long remote GPU jobs to an interactive terminal:**
   Run multi-hour training jobs detached (e.g., via `tmux`, `systemd-run`, or a batch scheduler) with logs redirected to persistent storage, and set `--max-cost-usd` so runaway retries cannot blow through a budget.
4. **Verify serialized exports before shipping (`--verify-export`):**
   Fast in-process Verdicts (`--eval fast`, default) save hours during iteration. Before promoting a final production checkpoint, run `--verify-export` (or `actuator eval <export_dir> --against <base_model>`) to prove the exact saved bytes on disk reproduce the Verdict.

---

## Step 4: Pre-Flight RL Environments Before Burning Rollout Compute

In reinforcement learning (`grpo`, `sdpo`, `es`), silent verifier bugs waste far more compute than SFT bugs. Always run Actuator's environment integrity check before starting RL:

```bash
actuator env check env:python-exec --data rl_prompts.jsonl --json
```

Confirm that:
- Reference solutions score `1.0`, empty replies score `0.0`, and known-wrong replies score `0.0`.
- When filtering prompts for learnable difficulty (`actuator data filter`), you drop both trivial `100%`-pass prompts and impossible `0%`-pass prompts so every rollout batch carries real gradient signal.
- Use `--strict-gate` in automated CI/CD training pipelines so any significant regression or sanity failure blocks export with exit code `2`.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and run a failure-mode-safe preflight and smoke test before full training on ./raw_data.jsonl:
1. Run `actuator doctor --json` and report exact GPU count, VRAM, and ready extras.
2. Run `actuator data validate ./raw_data.jsonl --method sft --model Qwen/Qwen3-4B --scrub-pii --dedupe --quality-json quality.json` and `actuator data split ./raw_data.jsonl --group-by <group_col> --near-duplicates --out splits/`.
3. Run `actuator train splits/train.jsonl --model Qwen/Qwen3-4B --low-memory --preserve-kl 2.0 --canary --plan --max-cost-usd 25 --json` and confirm zero refusals and comfortable VRAM headroom.
4. Run a `--fast` smoke training pass, then `actuator explain <run_dir> --json`. Only scale to full epochs if held-out Verdict, greedy EOS/loop sanity, and canary retention are all clean.
```

---

## What to Check in Your Reliability Receipt

| Signal | Where to Look | Healthy Threshold |
| --- | --- | --- |
| **Token mask & contamination** | `quality_report.json`, `splits/split.json` | `0` empty assistant masks, `0` cross-split group leaks, `0` eval 8-gram collisions |
| **Pre-flight VRAM & cost plan** | `actuator train --plan --json` | Fits target GPU tier with headroom; `--max-cost-usd` cap recorded |
| **Training stability** | `receipt.json` / training logs | `0` NaN/Inf steps, bounded gradient norms, rolling checkpoints present |
| **Forgetting & sanity** | `actuator explain --plain` | Held-out paired improvement (`p < 0.05`), `sanity.passed == true`, canary non-regressed |
| **Resumability** | `actuator resume <run_dir>` | Resumes cleanly from latest checkpoint without restarting from step 0 |

---

## Further Reading

- *The Smol Training Playbook: The Secrets to Building World-Class LLMs* (HuggingFaceTB, CC-BY-4.0) — open engineering reference on pre-training, post-training, loss spikes, and GPU-cluster reliability.
- [Catastrophic Forgetting Study](../../forgetting-study.md) — Actuator's 3-seed paired preservation measurements for Static Triton Fused KL vs. plain SFT.
- [Catching Gamed RL Rewards](../safety-and-preference/s5-catch-gamed-reward.md) — hidden-test cheating detection and GRAFT gradient routing.
