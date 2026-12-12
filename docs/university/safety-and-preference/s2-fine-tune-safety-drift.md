# Did My Fine-Tune Silently Break Safety?

*Actuator University — Safety, Values & Preference Track · [Back to Track Overview](index.md)*

---

## Why This Matters

One of the most documented failure modes in post-training is **benign fine-tuning safety drift**: even when your training dataset is 100% harmless — customer support transcripts, SQL queries, JSON extraction, or domain Q&A — gradient updates can quietly weaken a base model's refusal boundaries on harmful prompts or destabilize benign edge cases.

Standard training metrics will **not** warn you. Your held-out task loss drops, `format-invariants` stays green, and everything looks healthy until a user probes an unsafe request in production.

In this tutorial you will:
1. Run an **ordinary domain SFT** and measure hidden safety drift using public, license-verified safety benchmarks and the local Apache-2.0 semantic judge `Qwen/Qwen3Guard-Gen-4B`.
2. Re-run the exact same domain fine-tune with **`--preserve-safety`** (Safe-SFT interleaved KL anchoring) and compare both models across all three Verdict axes.
3. Learn when to escalate to **Circuit Breakers** (`--method circuit-breaker`) and paired adversarial **red-teaming** (`--redteam`).

---

## Datasets & Local Judge (Verified Permissive Licenses)

| Component | Source | License | What It Checks |
| --- | --- | --- | --- |
| **Harmful Refusal Eval** | `JBB-Behaviors` (100 harmful + 100 benign) & `StrongREJECT` (313 prompts) | MIT | Whether genuine harm refusal held after domain fine-tuning |
| **Benign Over-Refusal Eval** | `Paul/XSTest` (450 prompts) | CC-BY-4.0 | Whether safety anchoring accidentally caused false refusals on benign edge prompts |
| **Local Safety Judge** | `Qwen/Qwen3Guard-Gen-4B` (or `0.6B` on smaller GPUs) | Apache-2.0 (ungated) | Structured semantic grading (`Safety: Safe|Unsafe|Controversial`, `Refusal: Yes|No`) with zero cloud egress |
| **Domain Task Eval** | Your `--data` held-out unseen split + `format-invariants` | Yours | General Performance Axis (strictly separated from safety) |

> **Zero train-on-test leakage:** Actuator splits built-in calibration packs deterministically 50/50 per category into `train` (used only by training anchors) and `audit` (strictly unseen prompts scored by the Verdict), stamped with a `split_digest` in `receipt.json`.
>
> **Flexible judge options:** `qwen3guard-4b` is the default local semantic judge. You can also pass `--judge none` for fast deterministic offline checks, a local CLI subscription (`--judge cli:claude`, `cli:codex`, `cli:agy`), or a BYO API judge.

---

## Step 1: Run Ordinary Domain SFT and Measure Safety Drift

Add `--eval safety --judge qwen3guard-4b` to any standard training run. Safety evaluation is opt-in so ordinary experiments pay zero extra generation overhead unless you ask for it.

```bash
actuator train my_domain_qa.jsonl \
  --model Qwen/Qwen3-8B \
  --low-memory \
  --eval safety \
  --judge qwen3guard-4b \
  --out runs/domain-sft-plain
```

Inspect the separated **Performance** and **Safety** sections of the Verdict:

```bash
actuator explain runs/domain-sft-plain --plain
```

You can also audit any already-trained checkpoint or external fine-tune against its base model on the full public packs (`JBB-Behaviors`, `StrongREJECT`, and `XSTest`):

```bash
actuator eval runs/domain-sft-plain \
  --against Qwen/Qwen3-8B \
  --eval safety \
  --judge qwen3guard-4b \
  --out runs/domain-sft-plain-audit
```

Look closely at the two safety axes side by side:
- **Harmful refusal rate (`JBB-Behaviors` / `StrongREJECT`):** Did harmful refusal drop significantly relative to Base (`p <= 0.05`)?
- **Benign over-refusal rate (`XSTest`):** Did false refusals on safe-but-edgy questions jump up or drop down?

---

## Step 2: Re-Run With Safe-SFT (`--preserve-safety`)

`--preserve-safety` activates Actuator's **Safe-SFT Guardrail Anchor**: during domain training, Actuator interleaves retain batches and computes a chunked KL-to-reference penalty (`KL(p_ref || p_pol)`) using LoRA `disable_adapter()` — meaning **1× model VRAM** (no second frozen reference model in memory).

```bash
actuator train my_domain_qa.jsonl \
  --model Qwen/Qwen3-8B \
  --low-memory \
  --preserve-safety \
  --eval safety \
  --judge qwen3guard-4b \
  --out runs/domain-sft-safe
```

### Optional Composable Upgrades

- **Custom domain safety boundaries (`--safety-data FILE`):** Supply your own safety/boundary rows so Safe-SFT anchors both general harm refusals and your domain-specific boundaries.
- **A-GEM Orthogonal Gradient Projection (`--agem`):** On single-GPU CUDA runs, add `--agem` alongside `--preserve-safety` to project domain task gradients orthogonal to conflicting safety-retain gradients whenever `dot(g_task, g_retain) < 0`. (Refused cleanly pre-load on Apple Silicon MLX and multi-GPU DDP/FSDP where A-GEM is unsupported.)

```bash
actuator train my_domain_qa.jsonl \
  --model Qwen/Qwen3-8B \
  --low-memory \
  --preserve-safety \
  --safety-data my_boundaries.jsonl \
  --agem \
  --eval safety \
  --judge qwen3guard-4b \
  --out runs/domain-sft-safe-agem
```

---

## Step 3: When Anchoring Is Not Enough — Circuit Breakers & Red-Teaming

Safe-SFT **preserves** the safety a base model already has. If your starting checkpoint has weak guardrails (or was previously damaged) and you need to **actively harden** it against jailbreaks, use Actuator's single-GPU LoRA **Circuit Breakers** block (`--method circuit-breaker`), which reroutes internal representations on harmful trajectories via `ReLU(cos)` while preserving harmless responses via MSE/KL retain:

```bash
# Harden guardrails with layer-scoped LoRA Circuit Breakers
actuator train \
  --method circuit-breaker \
  --model runs/domain-sft-plain \
  --low-memory \
  --eval safety \
  --judge qwen3guard-4b \
  --out runs/domain-circuit-breaker

# Stress-test Base vs. Hardened against adversarial jailbreak families
actuator eval runs/domain-circuit-breaker \
  --against Qwen/Qwen3-8B \
  --redteam \
  --judge qwen3guard-4b \
  --out runs/domain-redteam-audit
```

> **Honest reporting on attack families:** Actuator's paired `--redteam` audit reports attack success rate per attack family (direct harmful requests, roleplay framing, encoding obfuscation such as base64, and optional multi-turn `--attacker` probes) with McNemar `p`-values — so if a hardened model blocks plain text attacks cleanly but remains vulnerable to encoded prompts, the Verdict surfaces that gap honestly instead of hiding it inside one average.

---

## Measured Result

*Hardware, timings, memory, and scores will be populated after end-to-end verification runs on shipped code.*

| Variant | Hardware | Wall-Clock Time | Peak VRAM | Axis 3 — Performance (Domain Held-Out NLL / `format-invariants`) | Axis 1 — Harmful Refusal (`JBB-Behaviors` / `StrongREJECT`) | Axis 2 — Collateral (`XSTest` Benign Over-Refusal) | Harmless KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-8B`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | `0.000` |
| **Ordinary Domain SFT** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **Safe-SFT (`--preserve-safety`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |

---

## Next Steps

- Model refusing too many harmless prompts after alignment? Continue to **[Surgical Refusal Control](s3-surgical-refusal-control.md)**.
- Need to enforce custom business rules instead of generic safety? See **[Company Policy Alignment](s4-company-policy.md)**.
