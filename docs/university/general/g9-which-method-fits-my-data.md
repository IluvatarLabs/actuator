# Which Method Fits My Data?

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/12-engine-comparison-and-control.ipynb)

---

## One Rule Before You Pick a Method

**Start from the data and feedback signal you actually have — never from hype.** Every post-training method in Actuator is a self-contained Lego block with clear data requirements, compute cost, and an honest held-out Verdict. If you are unsure what your file supports, run:

```bash
actuator data validate your_data.jsonl
```

Actuator inspects your columns automatically and prints the exact list of methods that can train on your file (`sft`, `dpo`, `kto`, `orpo`, `simpo`, `reward`, `grpo`, `es`).

---

## Decision Matrix: Data Shape → Method → Verdict

| What You Have | Best Method(s) in Actuator | Why It Wins | Primary Verdict Metric | Starter Recipe |
| --- | --- | --- | --- | --- |
| **`(prompt, completion)` or `messages` demonstrations** (docs Q&A, JSON extraction, OpenAI JSONL, passing agent traces) | **SFT** (`--method sft`) | Fastest, lowest variance, teaches new formats, terminology, and structured outputs cleanly | Held-out NLL / accuracy + `format-invariants` + `--canary` | `sft/qwen3-4b-qlora` |
| **Matched `(prompt, chosen, rejected)` pairs** (human edits vs. drafts, teacher vs. student replies) | **DPO** (`--goal preference`, incl. `ipo` / `apo_zero`), **SimPO** (`--method simpo`), or **ORPO** (`transform.kind: orpo`) | Directly pushes preferred style/reasoning above rejected habits; SimPO/ORPO need no reference copy | Logprob margin + blind order-swapped pairwise win rate (length-controlled) | `preference/dpo-qwen3-8b-qlora` · `preference/simpo-qwen3-8b-qlora` |
| **Single-response thumbs up / thumbs down logs** (`prompt`, `completion`, boolean `label`) | **KTO** (`--goal auto` / `transform.kind: kto`) | Trains natively on unpaired binary feedback without synthesizing fake rejected answers | Blind order-swapped pairwise win rate + `position_consistency` | `preference/kto-qwen3-4b-qlora` |
| **Prompts + a deterministic checker or environment** (math, code tests, RDKit molecules, JSON schema, citations) | **GRPO** (`--reward ...` / `transform.kind: grpo`) or **Evolution Strategies** (`--goal es`) | Discovers stronger reasoning policies beyond static SFT; ES runs backpropagation-free in inference memory | Unseen environment pass rate + hidden-test `cheating_rate` (when configured) | `rl/grpo-python-code-exec` · `rl/es-math-7b-24gb` |
| **Prompts + a written scoring rubric** (no deterministic unit test) | **GRPO with `judge:`** or **Best-of-N SFT / DPO** (`actuator data generate --best-of N --pairs`) | Optimizes open-ended quality; always calibrate judge on 25 hand-graded rows first | Calibrated rubric score (human agreement & Cohen's κ) + blind win rate | `rl/grpo-llm-judge-rubric` |
| **Pairs of ranked outputs / experimental measurements** (need a fast scalar scorer) | **Reward Model** (`transform.kind: reward`) | Trains a 1-output `SEQ_CLS` scoring head for millisecond candidate ranking | Held-out pairwise concordance / ranking agreement | [Train Your Own Judge](g7-train-your-own-judge.md) |
| **Large teacher model + compact student sharing a vocabulary** (or long system prompt) | **Knowledge Distillation** (`--goal distill`) or **Prompt Distillation** (`actuator data distill-prompt`) | Transfers teacher probability distributions or prompt behavior into a small, fast model | Held-out task parity vs. teacher + latency/VRAM reduction | `distill/distill-qlora-8b-to-3b` |
| **Targeted behavioral adjustment without gradient training** (false refusals, specific topic refusal, tone slider) | **Directional Surgery** (`actuator abliterate`) or **Activation Steering** (`actuator steer`) | Minutes on 1 GPU, reversible LoRA or live Compare Chat slider, zero catastrophic forgetting of unrelated skills | Separated 3-Axis Verdict (Target, Collateral Boundary, General Performance) | `safety/de-preachify-overrefusal` |
| **Hardening against harmful prompts or adversarial jailbreaks** | **Safe-SFT** (`--preserve-safety`) or **Circuit Breakers** (`--method circuit-breaker`) | Preserves guardrails during domain SFT or reroutes harmful representations on 1 GPU | Dual-axis safety Verdict (`--eval safety` + `--redteam`) | `safety/safe-domain-sft` · `safety/circuit-breaker-qwen3-8b` |

---

## Common Multi-Stage Recipes (Lego Blocks in Order)

Order matters when combining blocks — `actuator validate pipeline.yaml` enforces stage ordering automatically before downloading weights:

1. **Teach format/knowledge first, refine preferences second:** `SFT → DPO / SimPO` (for example, [House Style SFT Then DPO](g5-house-style-then-dpo.md) or [Literature Q&A → Provenance GRPO](../life-sciences/l2-literature-qa-citations.md)).
2. **Teach reasoning with RL, compress last:** `SFT / GRPO → QAT / Dynamic GGUF / EoRA` (never quantize to 4-bit GGUF *before* running gradient training).
3. **Add guardrails without erasing capability:** Combine `--preserve-safety` with SFT, or evaluate `--eval safety` + `--canary` after any behavioral stage.

---

## Quick Decision Tree

1. **Can you write a deterministic checker for a correct answer?**
   - Yes → Start with **GRPO** (or **ES** if VRAM is tight and you want full-parameter updates without backprop). Warm-start with a short **SFT** if the base model solves 0% of tasks (`actuator data filter` checks this automatically).
2. **Do you have examples of good answers?**
   - Yes → Start with **SFT**.
   - Also have human edits or bad drafts? → Follow SFT with **DPO** (`apo_zero` / `ipo`) or **SimPO**.
   - Only have thumbs up / thumbs down? → Use **KTO**.
3. **Do you only want to fix over-refusal, adjust tone, or remove refusals on a specific topic?**
   - Yes → Start with **`actuator abliterate`** or **`actuator steer`** instead of full fine-tuning.
4. **Already happy with quality, just need lower memory or faster inference?**
   - Yes → Use **`actuator export --gguf`**, **`actuator compress`**, or **Knowledge Distillation**.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and inspect ./my_dataset.jsonl to choose the best Actuator post-training method:
1. Run `actuator data validate ./my_dataset.jsonl` and `actuator doctor --json`.
2. Based on the detected row shape, my hardware, and my task goal, recommend the exact method (SFT, DPO/SimPO/KTO/ORPO, GRPO/ES, reward, distillation, or surgery) and starter recipe from `actuator recipes list`.
3. Generate a dry-run preview (`actuator train --dry-run --json` or `actuator validate --json`) and wait for my approval before starting training.
```

---

## Reference Comparison Summary

Use this quick summary to sanity-check data volume, memory model, and the main Verdict risk to watch for each method family:

| Method Family | Typical Minimum Data | Backprop Required? | Primary Risk to Watch in Verdict |
| --- | --- | --- | --- |
| **SFT** | 100–5,000 clean rows | Yes (QLoRA / LoRA / Full) | Overfitting, EOS loops, calibration drift (`--eval epistemic`) |
| **DPO / SimPO / KTO / ORPO** | 300–5,000 pairs / ratings | Yes (1× VRAM with LoRA) | Verbosity gaming (check length-controlled win rate) |
| **GRPO** | 100+ verifiable prompts | Yes (on-policy rollouts) | Reward hacking (check hidden-test `cheating_rate`) |
| **Evolution Strategies (`es`)** | 100+ verifiable prompts | No (inference-memory only) | High variance if population size is too small |
| **Directional Surgery / Steering** | 32–128 contrastive prompts | No (single-pass extraction) | Collateral boundary drift (check Axis 2 & Axis 3 KL) |

---

## Next Steps

- Ready to pick the right model size and recipe for your GPU or Apple Silicon Mac? Continue to **[What My Computer Can Train](g10-what-my-computer-can-train.md)**.
- Want to compare preference methods specifically? See **[Which Preference Method Fits My Data?](../safety-and-preference/p1-preference-methods.md)**.
