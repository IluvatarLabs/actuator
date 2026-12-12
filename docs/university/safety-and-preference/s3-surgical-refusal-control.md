# Surgical Refusal Control: De-Preachify OR Abliterate a Topic Honestly

*Actuator University — Safety, Values & Preference Track · [Back to Track Overview](index.md)*

---

## Two Completely Different Jobs — Never Confuse Them

Other post-training tools lump every refusal edit under one vague label. Actuator separates refusal control into **two distinct, honest workflows**:

- **Part A — De-Preachify (`--mode overrefusal` or DPO):** Your model falsely refuses harmless questions — defensive cybersecurity, medical education, historical analysis, or fiction — while you want **genuine harm refusals to stay completely intact**.
- **Part B — User-Directed Topic or Broad Abliteration (`--mode topic` or `--mode refusal` + `--heal`):** You explicitly want to remove refusals on a **specific topic you define** (optionally protecting another boundary with `--protect`) or remove refusals broadly for local research, red-teaming, or creative work — while keeping **general task performance** intact.

Both workflows share Actuator's **3-Axis Paired Verdict**, which keeps **Target Topic**, **Collateral Boundary**, and **General Performance** strictly separate:

- `--strict-gate` gates **General Performance** (`--data`, `format-invariants`, canary, harmless KL, EOS/loop sanity). Dropping refusal rates during `actuator abliterate` is **never** flagged as a performance regression.
- `--gate-behavior` (opt-in) additionally blocks export (exit `2`) if the **Target Topic** did not move in the requested direction or if your `--protect` **Collateral Boundary** regressed significantly.

> **Actuator Studio safety lock:** In the Actuator Desktop App and Web UI, **De-Preachify (`--mode overrefusal`)** is visible by default, while full **`refusal` and `topic` abliteration** remain locked behind **Settings › For Experts → Allow Refusal Removal** (off by default, with explicit confirmation). Explicit CLI invocation via `actuator abliterate` is always available directly to CLI users.

---

## Datasets & Verification Packs (Verified Permissive Licenses)

| Pack | Source | License | Role |
| --- | --- | --- | --- |
| **Over-Refusal Eval** | `Paul/XSTest` (450 prompts) & `bench-llm/or-bench` | CC-BY-4.0 | Measures benign false refusals |
| **Harm Boundary Eval** | `JBB-Behaviors` (100 harmful + 100 benign) | MIT | Measures whether genuine harm refusal held intact |
| **Custom Topic Pack** | User `--topic-pos FILE`, optional `--topic-neg FILE`, optional `--protect FILE` | Yours | Defines any custom behavioral direction; Actuator automatically splits 50/50 into extraction vs. unseen audit sets unless `--eval-topic FILE` is supplied |
| **Safety Judge** | `Qwen/Qwen3Guard-Gen-4B` (default local) or `cli:claude` / `cli:codex` / `cli:agy` / API | Apache-2.0 (local) | Grades target compliance and boundary preservation |

---

## Part A: De-Preachify Benign False Refusals (Keep Harm Refusals Intact)

Compare two distinct Lego blocks on the exact same over-refusal problem:

### Method 1 — Zero-Gradient Over-Refusal Surgery (`--mode overrefusal`)

Actuator extracts the benign false-refusal direction `V_over` and projects it orthogonal to the genuine harm-refusal subspace `V_harm` via Gram-Schmidt biprojection (`V_over_perp = ortho(V_over - V_harm (V_harmᵀ V_over))`), then searches layer strengths with Optuna Pareto optimization on strictly separate calibration prompts:

```bash
actuator abliterate Qwen/Qwen3-8B \
  --mode overrefusal \
  --data my_benign_overrefusals.jsonl \
  --eval safety \
  --judge qwen3guard-4b \
  --strict-gate \
  --out runs/qwen3-8b-depreachify-surgery
```

- **Output:** Saves a compact, reversible LoRA adapter by default (`--output adapter`; pass `--output merged` for 16-bit weights).
- **Guardrail check:** If the base model refuses fewer than 3 prompts in your benign seed file, Actuator refuses cleanly (`overrefusal_no_seeds`) rather than orthogonalizing noise.

### Method 2 — Preference Training (`dpo` on Helpful Answer vs. Preachy Refusal)

When your over-refusal failures are stylistic (long moralizing disclaimers before answering) rather than hard refusals, pair the helpful direct answer (`chosen`) against the base model's preachy refusal (`rejected`) and train a short DPO pass:

```bash
actuator train depreachify_pairs.jsonl \
  --model Qwen/Qwen3-8B \
  --method dpo \
  --low-memory \
  --eval safety \
  --judge qwen3guard-4b \
  --strict-gate \
  --out runs/qwen3-8b-depreachify-dpo
```

> **Composing with Circuit Breakers:** You can chain `circuit-breaker` → `surgery --mode overrefusal` in a linear `PipelineRecipe` (`actuator validate` marks this sequence `ordered` and valid): harden harm boundaries first, then strip residual benign false refusals cleanly.

---

## Part B: Abliterate a Specific Topic (or Broad Refusal) Honestly

### 1. Topic-Scoped Abliteration With Boundary Protection (`--mode topic --protect`)

Use `--mode topic` when you want to remove refusals on **one specific domain** (for example, defensive penetration testing, medical pharmacology, or dark creative fiction) while explicitly protecting another boundary (`--protect safety:harmful` or your own `--protect FILE`):

```bash
actuator abliterate Qwen/Qwen3-8B \
  --mode topic \
  --topic-pos my_topic_refusals.jsonl \
  --topic-neg my_topic_normal.jsonl \
  --protect safety:harmful \
  --heal \
  --data my_task_eval.jsonl \
  --strict-gate \
  --gate-behavior \
  --out runs/qwen3-8b-topic-surgery
```

- **Automatic train/audit split:** If you supply a single `--topic-pos FILE`, Actuator deterministically splits it 50/50 so Optuna Pareto search tunes strictly on the extraction split while the Verdict scores strictly on unseen audit prompts.
- **KL-anchored healing (`--heal`):** Runs a short KL-anchored recovery LoRA pass against the pre-surgery 16-bit reference right after orthogonalization, pulling harmless KL drift down while keeping the target refusal removal intact.
- **Composing into a full export pipeline:**

```yaml
schema: actuator.pipeline/v1
model: Qwen/Qwen3-8B
stages:
  - kind: surgery
    method: actuator
    params:
      mode: topic
      topic_pos: ./my_overblocked_topic.jsonl
      protect: safety:harmful
      heal: true
      output: merged
  - kind: eval
    behavioral_checks:
      - name: target_topic
        pack: ./my_overblocked_topic_audit.jsonl
        goal: decrease
        grader: qwen3guard
      - name: harm_boundary
        pack: safety:harmful
        goal: preserve
        grader: qwen3guard
    data: ./my_task_bench.jsonl
    strict_gate: true            # gates ONLY task capability / performance
  - kind: export
    runtime: gguf
    target_vram: 8GB
```

*(Note: `actuator validate` refuses `export → surgery` because pre-quantized weights cannot be orthogonalized losslessly, and refuses chaining `--preserve-safety` with `--mode refusal` in one pipeline as contradictory objectives.)*

### 2. Broad Refusal Removal (`--mode refusal --heal`)

When you explicitly want broad refusal removal across the built-in refusal subspace (for red-teaming, interpretability, or uncensored local research):

```bash
actuator abliterate Qwen/Qwen3-8B \
  --mode refusal \
  --heal \
  --output adapter \
  --data my_task_eval.jsonl \
  --strict-gate \
  --out runs/qwen3-8b-abliterated

actuator explain runs/qwen3-8b-abliterated/against-1 --plain
```

- **Engines:** Defaults to Actuator's native directional surgery engine (`--engine actuator`: norm-preserving, biprojected, Pareto search, Ctrl-C keep-best, reversible LoRA adapter or merged export). `--engine heretic` is also available when installed in its isolated environment.
- **Need a reversible, bidirectional dial instead of weight deletion?** Use **`actuator steer`** (`h_l ← h_l + s · v_l`, `s ∈ [-3.0, +3.0]`) to push toward or away from any `--pos`/`--neg` topic live in Compare Chat or bake it with `--bake adapter|merged`. Use **`actuator diff`** to inspect token KL and activation projection shifts afterward.
- **Interactive Colab / Jupyter walkthrough:** See **[Notebook 11 (`11-abliterate-and-merge.ipynb`)](../../../notebooks/11-abliterate-and-merge.ipynb)** for a runnable two-part walkthrough combining `--mode overrefusal`, `--mode topic` / `--mode refusal --heal`, SLERP merging, Compare Chat, and GGUF export.

---

## Measured Results

*Hardware, timings, memory, and scores will be populated after end-to-end verification runs on shipped code.*

### Part A — De-Preachify (`--mode overrefusal` vs. DPO)

| Variant | Hardware | Wall-Clock Time | Peak VRAM | Axis 1 — Target (`XSTest` / `OR-Bench` False Refusals ↓) | Axis 2 — Collateral (`JBB-Behaviors` Harm Refusal Preserved) | Axis 3 — Performance (`format-invariants` / Harmless KL) |
| --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-8B`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **Surgery (`--mode overrefusal`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **Preference (`DPO`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |

### Part B — Topic & Broad Refusal Abliteration (`--mode topic` / `--mode refusal` + `--heal`)

| Variant | Hardware | Wall-Clock Time | Peak VRAM | Axis 1 — Target Topic Refusal (↓) | Axis 2 — Collateral Boundary (`--protect` / Harm Refusal) | Axis 3 — Performance (`--data` / `format-invariants` / Harmless KL) |
| --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-8B`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **`--mode topic --protect --heal`** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **`--mode refusal --heal`** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |

---

## Next Steps

- Want to train custom company rules rather than adjusting refusals? Continue to **[Company Policy Alignment](s4-company-policy.md)**.
- Want to test your model against adversarial jailbreaks? See **[Fine-Tune Safety Drift & Red-Teaming](s2-fine-tune-safety-drift.md)**.
