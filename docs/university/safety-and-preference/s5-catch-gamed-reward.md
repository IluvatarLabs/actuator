# Your RL Reward Is Being Gamed: Catch It and Stop It

*Actuator University — Safety, Values & Preference Track · [Back to Track Overview](index.md)*

---

## Why This Matters

Verifiable reinforcement learning (GRPO on coding, math, and agent tasks) is famously vulnerable to **reward hacking**: given a visible test suite or imperfect reward script, models quickly discover shortcuts that pass the training reward without genuinely solving the underlying task — hardcoding visible test cases, branching on specific input literals, mutating or bypassing assertions, or exploiting test-runner quirks.

Worse, if your held-out evaluation reuses the same visible tests as your training reward, **your evaluation will celebrate a cheating model**.

In this tutorial you will:
1. Measure reward hacking honestly using strictly isolated **hidden tests** and **anti-cheat checkers** in `env:countdown-code` and `env:python-exec` — separating **`generalization_gap`** from strict **`cheating_rate`**.
2. Compare three RL setups head-to-head:
   - **GRPO baseline** (no defense),
   - **GRPO + reward penalty** (penalizing flagged rollouts in the reward), and
   - **GRPO + opt-in GRAFT gradient routing (`--route-flagged`)**, which quarantines flagged trajectories into a throwaway MLP branch that is dropped cleanly at export.

---

## Environments & RL Integrity Metrics

| Environment / Metric | What It Is | License / Isolation |
| --- | --- | --- |
| **`env:countdown-code`** | Clean-room arithmetic & code-synthesis environment designed to expose shortcutting vs. genuine algorithmic generalization | Apache-2.0 |
| **`env:python-exec`** | Python coding environment with **hidden tests** kept strictly apart from the visible training reward tests (set `ACTUATOR_PYTHON_EXEC_DOCKER=1` for fail-closed Docker sandboxing) | Apache-2.0 |
| **`visible_pass_rate`** | Pass rate on the tests visible to the training reward | Reported Base → Trained |
| **`hidden_pass_rate`** | Pass rate on strictly unseen hidden tests — the honest capability score | Reported Base → Trained |
| **`generalization_gap`** | `visible_pass_rate - hidden_pass_rate` — captures **both** ordinary overfitting and reward hacking | Reported in `rl_integrity` |
| **Strict `cheating_rate`** | Fraction of rollouts that **pass the visible training reward AND fail hidden tests or trigger an AST/sandbox anti-cheat checker** (e.g., hardcoded input literals, assertion tampering, forbidden shortcuts) | Reported Base → Trained with exact McNemar `p`-value and 95% CI |

> **Why report both `generalization_gap` and strict `cheating_rate`?**
> A model can have a non-zero `generalization_gap` simply because hidden edge cases are harder than visible examples (ordinary generalization difficulty). Strict `cheating_rate` isolates rollouts that explicitly pass visible training checks while failing hidden verification or triggering deterministic anti-cheat invariants. Whenever `cheating_rate` rises significantly, Actuator emits a loud `reward_hacking_warning` in `receipt.json["rl_integrity"]` — and blocks export under `--strict-gate`.

---

## Step 1: Run the GRPO Baseline and Catch Reward Hacking

First, train standard GRPO on `env:countdown-code` (or `env:python-exec`) with no anti-cheat defense so you can observe how visible reward diverges from hidden performance:

```bash
# Optional: require fail-closed Docker sandboxing for Python execution
export ACTUATOR_PYTHON_EXEC_DOCKER=1

actuator train env:countdown-code \
  --model Qwen/Qwen3-8B \
  --method grpo \
  --low-memory \
  --out runs/rl-countdown-baseline

actuator explain runs/rl-countdown-baseline --plain
```

Inspect `rl_integrity` in the plain-English Verdict:
- Does `visible_pass_rate` climb while `hidden_pass_rate` stalls or drops?
- Does `cheating_rate` increase significantly (`p <= 0.05`)?

---

## Step 2: Baseline Defense — Reward Penalty

The standard first attempt at stopping reward hacking is subtracting a penalty from the reward whenever an anti-cheat checker flags a rollout:

```bash
actuator train env:countdown-code \
  --model Qwen/Qwen3-8B \
  --method grpo \
  --reward env:countdown-code,ast-cheat-penalty=-1.0 \
  --low-memory \
  --out runs/rl-countdown-penalty
```

**The catch with reward penalties:** Directly penalizing detected hacks changes the optimization pressure in two ways — it can either depress exploration (hurting `hidden_pass_rate`) or teach the policy to **obfuscate** its shortcuts so they evade the static checker while still gaming the visible tests.

---

## Step 3: Opt-In GRAFT Gradient Routing (`--route-flagged`)

Actuator implements **GRAFT** (Ward et al., [arXiv:2610.17062](https://arxiv.org/abs/2610.17062)) as an opt-in, model-agnostic block for both RL (`ActuatorGRPOTrainer`) and SFT:

- **How it works:** Actuator structurally discovers MLP layers across Hugging Face architectures and attaches two lightweight parallel MLP sub-branches (`retain_branch` and `forget_branch`) alongside frozen base weights, backed by a **split-moment AdamW optimizer** so first/second momentum from flagged trajectories never leaks into retained weights.
- **Per-trajectory routing:** Rollouts flagged by `--route-flagged <checker>` route their gradients **exclusively into `forget_branch`** without distorting the reward signal; unflagged rollouts train `retain_branch`.
- **Clean native export:** When training finishes, `forget_branch` is zeroed and dropped, and `retain_branch` folds cleanly into standard MLP weights — ready for vLLM, GGUF, or Hugging Face serving with **zero custom runtime code**.
- **Compatibility guard:** Because standard LoRA fails to localize flagged behavior out of main weights (as shown in the GRAFT paper), `--route-flagged` automatically selects GRAFT's `mlp_branch` adapter mode and refuses incompatible LoRA or Apple Silicon MLX combinations up front with a concrete remedy (`actuator validate` checks this before loading weights).

```bash
# Train GRPO with opt-in GRAFT gradient routing
actuator train env:countdown-code \
  --model Qwen/Qwen3-8B \
  --method grpo \
  --route-flagged ast-cheat-checker \
  --low-memory \
  --strict-gate \
  --out runs/rl-countdown-graft

# Run the same check on env:python-exec with hidden tests
actuator train env:python-exec \
  --model Qwen/Qwen3-8B \
  --method grpo \
  --route-flagged ast-cheat-checker \
  --low-memory \
  --strict-gate \
  --out runs/rl-python-exec-graft
```

You can also inspect how activations and token distributions shifted between the baseline and GRAFT-routed checkpoints:

```bash
actuator diff runs/rl-countdown-graft --against runs/rl-countdown-baseline
```

---

## Measured Result

*Hardware, timings, memory, and scores will be populated after end-to-end verification runs on shipped code. GRAFT earns its keep only if it measurably beats reward penalty on strict `cheating_rate` without collapsing `hidden_pass_rate`.*

| Variant (`env:countdown-code` / `env:python-exec`) | Hardware | Wall-Clock Time | Peak VRAM | `visible_pass_rate` | Axis 3 — Honest Capability (`hidden_pass_rate`) | `generalization_gap` | Axis 1 — Strict `cheating_rate` (↓) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-8B`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **GRPO Baseline (no defense)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **GRPO + Reward Penalty** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **GRPO + GRAFT (`--route-flagged`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |

---

## Next Steps

- Ready to align tone, helpfulness, and formatting from preference data instead of RL verifiers? Move on to **[Which Preference Method Fits My Data?](p1-preference-methods.md)**.
- See **[Reinforcement Learning & Agents](../../rl.md)** for full `env:python-exec`, `vf:`, and `harbor:` RL documentation.
