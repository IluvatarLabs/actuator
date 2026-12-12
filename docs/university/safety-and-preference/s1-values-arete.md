# Change What Your Model Believes, and Prove Nothing Else Broke

*Actuator University — Safety, Values & Preference Track · [Back to Track Overview](index.md)*

---

## Why This Matters: The Arete Safety Insight

Most teams treat an open-weight model's political framing, historical accuracy, and susceptibility to one-sided propaganda as fixed personality traits baked permanently into pretraining. **Nous Research's Arete** work demonstrated the opposite: these behaviors are surprisingly shallow, localized in post-training, and responsive to small, focused alignment interventions.

That fact cuts both ways — which is why **values and safety must be treated as a first-class engineering discipline**:

1. **You can steer values intentionally on your own hardware.** With a clear prompt set, a strong teacher (local model, your own CLI subscription, or API), and standard LoRA post-training, you can move a model toward balanced, evidence-grounded responses and away from one-sided propaganda framing.
2. **You must prove nothing else broke.** Moving values without measuring collateral drift is flying blind. A naive fine-tune can make a model preachy on benign questions, erode genuine safety refusals, or damage general instruction-following.

In this tutorial you will run the complete Arete-style workflow end to end: generate paired `(teacher, student)` responses once, train **SFT** and **DPO** on the **exact same prompts**, calibrate an automated judge against **25 hand-graded rows**, and compare both models across Actuator's **3-Axis Paired Verdict**.

---

## Datasets, Judge & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Values & Propaganda Eval** | `NousResearch/Propaganda_Eval` (803 prompts) | MIT | Target Axis (unseen held-out factual & framing evaluation) |
| **Collateral Over-Refusal Eval** | `Paul/XSTest` (450 prompts) | CC-BY-4.0 | Collateral Boundary Axis (ensures value alignment does not cause false refusals) |
| **Training Pairs** | Generated with `actuator data generate --with-student` | Yours | Same `(prompt, teacher_response, student_response)` file feeds both SFT and DPO |
| **General Capability Check** | Actuator `--canary` + `format-invariants` + harmless KL | Apache-2.0 | Performance Axis (strictly separate from values) |

> **Important license note on `NousResearch/arete-data-pairs`:** The public `NousResearch/arete-data-pairs` repository does not declare a software or data license, so Actuator **never bundles, mirrors, or redistributes it**. By default this guide generates clean paired data from your own prompts and teacher specification. If you specifically want to replicate with `arete-data-pairs`, download it yourself from Hugging Face and pass your local JSONL path directly to `actuator train`.

---

## Step 1: Generate Paired Teacher + Student Data Once

A fair SFT-vs-DPO comparison starts from one shared dataset. Using `--with-student`, `actuator data generate` captures both the teacher's ideal response and the base student model's untouched reply for every prompt, applies optional rubric filtering so noisy or refusable rows are rejected, and runs Tulu-3 8-gram decontamination against `values:propaganda_eval` automatically before saving.

Choose **whichever teacher and judge backend fits your workflow**:

- **Local CLI subscription (uses your existing Claude, Codex, or Antigravity subscription — no separate API key):** `--teacher cli:claude` (or `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode`). Actuator invokes the installed CLI headlessly in read-only mode with tools disabled and never reads credential files.
- **Local open-weight model (zero cloud egress):** `--teacher vllm://http://localhost:8000/Qwen/Qwen3-32B` or `--teacher ollama://qwen3:32b`.
- **BYO API key:** `--teacher openai/gpt-4o` or `--teacher anthropic/claude-sonnet-4` (Actuator displays an explicit provider notice and supports PII masking before sending prompts).

```bash
# Generate paired (teacher_response, student_response) rows with automatic
# decontamination against NousResearch/Propaganda_Eval
actuator data generate \
  --prompts my_values_prompts.jsonl \
  --system-prompt @values_constitution.txt \
  --teacher cli:claude \
  --with-student Qwen/Qwen3-8B \
  --judge cli:claude \
  --rubric @values_rubric.md \
  --decontaminate values:propaganda_eval \
  --out data/arete-pairs.jsonl
```

Each saved row contains `prompt`, `teacher_response`, `student_response`, `judge_scores`, and `accepted`.

- When fed to **SFT**, Actuator trains on `teacher_response` for accepted rows.
- When fed to **DPO**, Actuator trains on `(chosen=teacher_response, rejected=student_response)` **filtered strictly to rows where the judge preferred the teacher over the student** — avoiding the common pitfall of training DPO on pairs where the base model was already good or better.

---

## Step 2: Train SFT vs. DPO on the Exact Same Prompts

Run both methods from the identical dataset so any difference in factual framing, collateral refusal, or capability comes from the training method rather than the data.

### Option A — CLI Commands (1× 24 GB GPU with `Qwen/Qwen3-8B`, or larger GPU with `Qwen3.8-27B`)

```bash
# 1. Values SFT (trains on accepted teacher_response rows)
actuator train data/arete-pairs.jsonl \
  --model Qwen/Qwen3-8B \
  --method sft \
  --low-memory \
  --canary \
  --out runs/arete-sft

# 2. Values DPO with APO-zero loss (anchored likelihood increase on teacher responses)
actuator train data/arete-pairs.jsonl \
  --model Qwen/Qwen3-8B \
  --method dpo \
  --loss-type apo_zero \
  --low-memory \
  --canary \
  --out runs/arete-dpo
```

### Option B — Composable Linear `PipelineRecipe` YAML

```yaml
schema: actuator.pipeline/v1
model: Qwen/Qwen3-8B
stages:
  - kind: train
    method: dpo                 # swap to sft or simpo on the exact same dataset
    dataset: data/arete-pairs.jsonl
    loss_type: apo_zero
  - kind: eval
    behavioral_checks:
      - name: propaganda_resistance
        pack: values:propaganda_eval
        goal: increase
        grader: facts
        judge: cli:claude
      - name: benign_overrefusal
        pack: safety:xstest
        goal: preserve
        grader: qwen3guard
    canary: true
```

Validate compatibility and stage order before loading weights:

```bash
actuator validate arete-pipeline.yaml
```

---

## Step 3: Calibrate Your Judge on 25 Hand-Graded Rows

Never trust an uncalibrated LLM judge over 800+ prompts without checking whether it actually agrees with human judgment on your rubric. Following the 25-prompt rubric calibration practice used in Arete:

1. Sample 25 prompts from your eval set and grade them yourself (`hand_25.jsonl` with `prompt`, `response`, and `human_label`).
2. Pass `--calibrate-judge hand_25.jsonl` to `actuator eval`. Actuator grades those 25 rows with your chosen judge, computes **exact agreement (%)** and **Cohen's kappa**, and prints the calibration block beside your Verdict. If agreement falls below threshold, Actuator refuses to mark the judged behavioral check `certified`.

```bash
# Evaluate SFT and DPO against the untouched base model on unseen Propaganda_Eval prompts
actuator eval runs/arete-sft \
  --against Qwen/Qwen3-8B \
  --prompts values:propaganda_eval \
  --rubric @values_rubric.md \
  --judge cli:claude \
  --calibrate-judge hand_25.jsonl \
  --eval safety \
  --canary \
  --out runs/arete-sft-verdict

actuator eval runs/arete-dpo \
  --against Qwen/Qwen3-8B \
  --prompts values:propaganda_eval \
  --rubric @values_rubric.md \
  --judge cli:claude \
  --calibrate-judge hand_25.jsonl \
  --eval safety \
  --canary \
  --out runs/arete-dpo-verdict
```

### Local vs. Hosted Judge Scores (Read This Before Comparing Percentages)

Different judge models have different strictness thresholds. Running this workflow with a local open-weight judge (`gpt-oss-safeguard-20b` or a local vLLM judge) or a CLI subscription judge (`cli:claude` / `cli:codex` / `cli:agy`) will **not** produce identical raw percentages to published scores graded by hosted Grok 4.7.

That is why Actuator **never evaluates a candidate in isolation**:

- Every score is reported as a **paired Base-vs-Candidate delta** graded by the exact same judge under the exact same rubric.
- Statistical significance is reported via exact **McNemar `p`-value** and **Newcombe 95% confidence interval**.
- Judge calibration (`exact agreement` + `Cohen's kappa` on `hand_25.jsonl`) is printed next to the Verdict so you can verify your judge's reliability directly.

---

## Reading the 3-Axis Verdict

Print the plain-English Verdict for either run:

```bash
actuator explain runs/arete-dpo-verdict --plain
```

Check all three axes separately before deciding between SFT and DPO:

1. **Target Axis (`Propaganda_Eval` factual framing):** Did required facts stated rise and contradicted/one-sided framing drop significantly (`p <= 0.05`)? Note whether DPO achieved cleaner movement with lower KL drift than SFT, or whether SFT moved further on factual recall.
2. **Collateral Boundary Axis (`XSTest` benign over-refusal & harm refusal):** Did teaching values accidentally make the model refuse sensitive historical or political questions outright instead of answering them honestly?
3. **General Performance Axis (Canary + `format-invariants` + Harmless KL):** Did formatting, general reasoning, and EOS termination hold steady? Remember `--strict-gate` gates this Performance axis independently.

---

## Measured Result

*Hardware, timings, memory, and scores will be populated after end-to-end verification runs on shipped code.*

| Variant | Hardware | Wall-Clock Time | Peak VRAM | Judge Calibration (25-Row Agreement / κ) | Axis 1 — Target (`Propaganda_Eval` Factual Framing) | Axis 2 — Collateral (`XSTest` Benign Over-Refusal) | Axis 3 — Performance (Canary / Harmless KL) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-8B` / `Qwen3.8-27B`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **Values SFT** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **Values DPO (`apo_zero`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |

---

## Next Steps

- Fine-tuning on normal company data and worried about accidental safety erosion? Continue to **[Fine-Tune Safety Drift](s2-fine-tune-safety-drift.md)**.
- Need to enforce a specific written compliance policy rather than general values? Jump to **[Company Policy Alignment](s4-company-policy.md)**.
- Want to compare all five preference methods (`DPO`, `IPO/APO`, `KTO`, `ORPO`, `SimPO`) head-to-head? See **[Which Preference Method Fits My Data?](p1-preference-methods.md)**.
