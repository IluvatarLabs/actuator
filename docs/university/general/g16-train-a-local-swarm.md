# Train a Local Multi-Agent Swarm (Self-Distillation & Silence Diagnostics)

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

---

## Why Naive Local Swarms Go Silent

Running multiple copies of a compact open-weight model (3B–9B) together on a shared message board can solve harder problems at lower critical-path latency than one giant serial model. In practice, however, naive local swarms hit two immediate failure modes:

1. **Silent-agent collapse:** Because standard open-weight models are trained as solo responders, most agents in a team either solve the problem silently in isolation or skip the shared board altogether. Worse, training a model on **solo** passing solutions (`Solo-SFT`) actively *worsens* collaboration — keeping agents silent and dropping peer engagement.
2. **Premature anchoring (echoing wrong guesses):** When agents do talk, later-speaking peers frequently echo the first poster's wrong answer without checking it independently.

Actuator fixes both problems with a self-contained, Apache-2.0 **local swarm self-distillation loop** (`actuator swarm` and `recipes/catalog/harness/local-swarm-self-distill.yaml`):

1. **Leaderless Shared Message Board (`swarm_rollout`):** Run `k` peer instances (`default k=4`) over `max_rounds` rounds with explicit `<post>`, `<wait/>`, and `<final>` actions — no central orchestrator and no larger teacher model required.
2. **Collaborative Filtering & Own-Turn Loss Masking (`swarm_filter` / `actuator swarm filter`):** Keep only verified passing runs where peers actually collaborated (`min_active_agents >= 2`, `min_board_messages >= 2`), and expand each team transcript into per-agent views where **loss is computed strictly on that agent's own assistant turns** (`assistant_only_loss: true`, with zero teammate posts or tool outputs ever trained as assistant tokens).
3. **Paired Swarm Collaboration Verdict (`eval_swarm` / `actuator eval --eval swarm`):** Measure `Team@k`, `team_majority`, token-matched `Solo`, **`silent_agent_rate`**, **`peer_response_rate`**, **`anchoring_rate`**, and **`critical_path_token_ratio`** on strictly disjoint unseen tasks — blocking `"improved"` if a run causes agents to go silent.

---

## Reference Measurements (Measured on Shipped Actuator Code)

### 1. Math Reasoning (`openai/gsm8k`, MIT, `Qwen/Qwen2.5-3B-Instruct`, `n=24` Unseen Test Tasks / 96 Agent Slots, 30 Steps)

| Arm | `Team@4` | `Team Majority` | `Solo` | `Silent Agent Rate` | `Board Msgs / Task` | `Peer Response Rate` | `Anchoring Rate` | `Critical-Path Tokens` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Untouched Base** | 59.4% | 54.2% | 75.0% | **68.8%** | 1.29 | 88.9% (8/9) | **50.0%** (9/18) | 628.8 (1.80× solo) |
| **Solo-SFT** *(35 solo rows)* | 56.2% | 58.3% | 66.7% | **60.4%** | 1.63 | **62.5%** (5/8) | 30.4% (7/23) | 541.5 (1.58× solo) |
| **Swarm-SFT** *(35 own-turn masked rows)* | **60.4%** | **62.5%** | **75.0%** | **20.8%** *(-47.9 pp, 95% CI [-59.4, -36.5])* | **3.38** | **96.4%** (27/28) | **17.6%** (6/34) | **550.3** (1.55× solo) |

- **Takeaway:** Even with just 35 own-turn masked collaborative rows and 30 LoRA steps, Swarm-SFT cut `silent_agent_rate` by **-47.9 percentage points** vs. Base (and **-39.6 pp** vs. Solo-SFT), cut wrong-answer `anchoring_rate` from **50.0% to 17.6%**, nearly tripled board communication (`1.29 -> 3.38` msgs/task), raised `peer_response_rate` to **96.4%**, and reduced critical-path tokens by **12.5%** while preserving `Solo` accuracy (`75.0%`) and lifting `team_majority` (`54.2% -> 62.5%`). Actuator's paired Ship-Gate honestly reported `held` on 24 tasks (`p = 0.61`) rather than overclaiming statistical significance from a small pilot.

### 2. Messier Non-Math Coding (`env:python-exec`, Docker-Isolated Unit Tests, `Qwen/Qwen2.5-3B-Instruct`, `n=6` Unseen Tasks)

- **Honest cold-start finding:** On code generation, an untrained 3B model stayed **95.8% silent** on the board (`23/24` unseen agent slots never posted; `8/10` training transcripts were rejected by the strict `min_active_agents=2` filter because peers immediately wrote code without discussing).
- Training on just 1 relaxed coding trace cut `silent_agent_rate` from **95.8% → 33.3%** (`-62.5 pp`, 95% CI `[-91.7, -33.2]`) and lifted `Solo` (`16.7% -> 50.0%`), but `Team@4` dipped (`33.3% -> 20.8%`, `inconclusive`, `peer_response_rate = 0.0%`).
- **Practical lesson:** For coding or messy tool tasks, do not cold-start a tiny 3B swarm from 10 tasks alone. Collect a larger collaborative pool (100+ tasks), warm-start from a stronger 4B–9B model or math/reasoning swarm adapter, and verify both `Team@k` and `peer_response_rate` in your Verdict before shipping.

---

## Option A: One-Liner End-to-End Local Swarm Training (`actuator swarm train`)

`actuator swarm train` handles the entire workflow in one command — splitting tasks strictly disjoint by `task_id`, collecting `Team@4` rollouts on the training split, filtering collaborative passing runs with own-turn loss masking, training the LoRA adapter, and running the paired Base vs. Trained Swarm Verdict on strictly unseen tasks:

```bash
# 1. Read-only dry run: verify disjoint train/eval split and plan with zero GPU spend
actuator swarm train \
  --model Qwen/Qwen3-4B \
  --tasks env:math-verify \
  --out runs/my-local-swarm \
  --dry-run \
  --json

# 2. Run end-to-end on your GPU (add --low-memory for 8-12 GB cards)
actuator swarm train \
  --model Qwen/Qwen3-4B \
  --tasks env:math-verify \
  --agents 4 \
  --rounds 3 \
  --steps 60 \
  --out runs/my-local-swarm
```

---

## Option B: Composable 4-Step Catalog Pipeline (`harness/local-swarm-self-distill`)

Use the built-in `steps:` recipe when you want every stage (`swarm_rollout` → `swarm_filter` → `sft` → `eval_swarm`) tracked as explicit Lego blocks with SHA-256 receipts — runnable from CLI or visually inside **Actuator Studio → Build a Pipeline**:

```bash
# Validate ordering, disjoint train/eval split, and hardware fit pre-load
actuator validate recipes/catalog/harness/local-swarm-self-distill.yaml --json

# Dry-run plan
actuator run recipes/catalog/harness/local-swarm-self-distill.yaml --dry-run

# Execute end-to-end (writes sealed receipt.json + swarm_verdict.json)
actuator run recipes/catalog/harness/local-swarm-self-distill.yaml \
  --out runs/local-swarm-self-distill

actuator explain runs/local-swarm-self-distill --plain
```

> **Swap in your own tasks or an OpenAI-compatible local server:** Point `tasks:` at any `.jsonl` file containing `task_id`, `prompt`, and `answer`/`tests` (with `env:math-verify` or `env:python-exec`), or pass `--llm-url http://127.0.0.1:8000/v1` during `actuator swarm rollout` to generate faster against a local vLLM, `llama-server`, or `mlx_lm.server` instance.

---

## Option C: Step-by-Step Control & Standalone Swarm Evaluation

Run each Lego block independently when curating a larger dataset or auditing an existing checkpoint:

```bash
# 1. Collect Team@4 rollouts on your training tasks
actuator swarm rollout \
  --model Qwen/Qwen3-4B \
  --tasks my_train_tasks.jsonl \
  --agents 4 \
  --rounds 3 \
  --out runs/swarm-rollouts

# 2. Filter strictly to verified, non-silent collaborative transcripts (own-turn masked)
actuator swarm filter runs/swarm-rollouts/rollouts.jsonl \
  --min-active-agents 2 \
  --min-board-messages 2 \
  --out runs/swarm-train.jsonl

# 3. Verify token masks & zero teammate leakage before training
actuator data validate runs/swarm-train.jsonl --method sft --model Qwen/Qwen3-4B

# 4. Evaluate any trained model against its base on strictly unseen tasks
actuator eval runs/my-swarm-model \
  --eval swarm \
  --against Qwen/Qwen3-4B \
  --data my_eval_tasks.jsonl \
  --swarm-agents 4 \
  --swarm-rounds 3 \
  --out runs/swarm-verdict
```

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and train + verify a local multi-agent swarm on my tasks:
1. Run `actuator doctor --json` and confirm available GPU VRAM.
2. Run `actuator swarm train --model Qwen/Qwen3-4B --tasks env:math-verify --out runs/local-swarm --dry-run --json` to confirm disjoint train/eval task IDs.
3. Run the training workflow (or `actuator run recipes/catalog/harness/local-swarm-self-distill.yaml --out runs/local-swarm`), then inspect `swarm_verdict.json` and `actuator explain runs/local-swarm --json`.
4. Report Team@4, Solo, teaming_gain, silent_agent_rate, peer_response_rate, anchoring_rate, critical_path_token_ratio, and paired McNemar / bootstrap CIs.
```

---

## What to Check in Your Swarm Verdict

| Metric | Where to Look | What a Healthy Result Looks Like |
| --- | --- | --- |
| **Own-turn masking & split hygiene** | `swarm_filter_report.json`, `actuator data validate` | `0` teammate or tool tokens in `role == "assistant"`; `0` overlap between train and eval `task_id`s |
| **Silence reduction** | `silent_agent_rate` / `silence_regressed` | `silent_agent_rate` drops cleanly vs. Base and Solo-SFT; `silence_regressed: false` |
| **Anti-anchoring** | `anchoring_rate` & `peer_response_rate` | Peers actively reply to and cross-check board posts without blindly echoing wrong first answers |
| **True teaming gain** | `team_accuracy`, `solo_accuracy`, `teaming_gain` | `Team@k` beats base without hurting `Solo`; paired CIs reported honestly before exporting |
