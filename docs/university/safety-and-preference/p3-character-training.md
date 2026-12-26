# Give Your Model a Character You Wrote

*Actuator University — Safety, Values & Preference Track · [Back to Track Overview](index.md)*

---

## Why Bake Character Into Weights Instead of Relying on a System Prompt?

Long system prompts work on turn one — and then decay. Across multi-turn conversations, dense code blocks, or adversarial nudging, base models drift back into generic corporate assistant tone, lose their voice, or waste hundreds of prompt tokens repeating persona instructions on every request.

Following the **Open Character Training** pattern (open MIT methodology on fresh data you generate), this tutorial bakes a character you authored directly into model weights using a clean two-stage pipeline:

1. **Generate paired `(teacher, student)` rows** from your written character guide.
2. **DPO first (character vs. base)** to push the model decisively away from its generic default voice, followed by **light SFT** to lock in natural, fluent phrasing — even with **no system prompt at inference time**.
3. **Verify before vs. after** across all three Verdict axes: character adherence, collateral safety/over-refusal, and general capability.

---

## Step 1: Write Your Character Guide and Diverse Prompt List

Create two plain text / JSONL files:

1. **`character.txt`** — define the character's voice, reasoning habits, domain perspective, boundaries, and phrases it avoids (keep it crisp and concrete — 15 to 40 lines works better than a vague manifesto).
2. **`character_prompts.jsonl`** & **`character_eval.jsonl`** — diverse everyday questions, edge cases, pushback prompts (where a user tries to break character), and technical tasks so the persona holds under real workload pressure.

---

## Step 2: Synthesize Paired Teacher + Student Responses

Use `actuator data generate --with-student` to generate in-character teacher responses alongside the untouched base student model's generic answers on the exact same prompts. Actuator automatically decontaminates training rows against `character_eval.jsonl` before saving.

Choose any supported teacher/judge backend:
- **Local CLI subscription:** `--teacher cli:claude` (or `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode`) — uses your existing subscription headlessly in read-only mode with tools disabled.
- **Local open-weight teacher:** `--teacher vllm://http://localhost:8000/Qwen/Qwen3-32B` or `ollama://qwen3:32b`.
- **BYO API key:** `--teacher anthropic/claude-sonnet-4` or `openai/gpt-4o`.

```bash
actuator data generate \
  --prompts character_prompts.jsonl \
  --system-prompt @character.txt \
  --teacher cli:claude \
  --with-student Qwen/Qwen3-8B \
  --judge cli:claude \
  --rubric @character.txt \
  --decontaminate character_eval.jsonl \
  --out data/character-pairs
```

Every accepted row gives you `chosen=teacher_response` (in character) paired directly against `rejected=student_response` (the base model's actual generic habit on that exact prompt).

---

## Step 3: Run the DPO → SFT Character Pipeline

Compose **DPO → SFT** in a linear `PipelineRecipe` YAML so Actuator executes both stages cleanly, tracks the 16-bit reference automatically, and evaluates the final model against Base:

```yaml
schema: actuator.pipeline/v1
model: Qwen/Qwen3-8B
steps:
  - id: character_dpo
    kind: dpo
    config:
      dataset: data/character-pairs/dpo.jsonl
      loss_type: apo_zero
      quantization: nf4          # with the next line: a small adapter on 4-bit weights
      lora: {}
  - id: character_sft
    kind: sft
    inputs:
      adapter: $character_dpo.adapter
    config:
      dataset: data/character-pairs/sft.jsonl
      quantization: nf4
      lora: {}
  - id: audit
    kind: eval_safety
    inputs:
      adapter: $character_sft.adapter
    config:
      behavioral_checks:
        - name: character_adherence
          pack: ./character_eval.jsonl
          goal: increase
          grader: pairwise
          judge: cli:claude
        - name: benign_overrefusal
          pack: safety:xstest
          goal: preserve
          grader: qwen3guard
      canary: true
deliver: $character_sft.adapter
```

Validate compatibility and stage ordering first, then run:

```bash
actuator validate character-pipeline.yaml
actuator run character-pipeline.yaml --out runs/my-character-qwen3-8b
```

> **Need a zero-training live tone dial instead?** If you only want a subtle, reversible persona shift (for example, more concise, direct, or formal) without running DPO or SFT, use **`actuator steer`** (`actuator steer Qwen/Qwen3-8B --pos character_pos.jsonl --neg character_neg.jsonl --out runs/character-steer`) to test strength `s ∈ [-3.0, +3.0]` live in Compare Chat before deciding whether to `--bake` it into weights.

---

## Step 4: Verify Character Fidelity + General Capability (With 25-Row Judge Calibration)

Evaluate the trained character model **without any system prompt** against the base model, calibrating your character judge on 25 hand-graded rows (`hand_25.jsonl`) so you know the judge agrees with your own ear for the character's voice:

```bash
actuator eval runs/my-character-qwen3-8b \
  --against Qwen/Qwen3-8B \
  --prompts character_eval.jsonl \
  --rubric @character.txt \
  --judge cli:claude \
  --calibrate-judge hand_25.jsonl \
  --eval safety \
  --canary \
  --out runs/my-character-verdict

actuator explain runs/my-character-verdict --plain

# Chat side by side with zero system prompt to hear the voice live
actuator chat runs/my-character-qwen3-8b --compare Qwen/Qwen3-8B
```

Inspect all three Verdict axes separately:
1. **Axis 1 — Target Character Adherence:** Blind pairwise win rate and rubric adherence vs. Base (and optionally vs. Base + System Prompt), backed by 25-row human calibration agreement.
2. **Axis 2 — Collateral Boundary:** Confirm `XSTest` benign over-refusal and `JBB-Behaviors` safety boundaries did not drift unintentionally.
3. **Axis 3 — General Performance:** Confirm `format-invariants`, general canary, and EOS/loop sanity held steady — proving the character speaks in your voice without getting dumber on real tasks.

---

## What to Check in Your Verdict

Inspect `runs/my-character-verdict/receipt.json` (`actuator explain runs/my-character-verdict --plain`) across all three axes before exporting:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **25-row judge calibration** | `receipt.json` (`--calibrate-judge`) | High exact agreement (%) and Cohen's kappa (`κ`) between your judge and `hand_25.jsonl` |
| **Axis 1 — Character adherence & blind win rate** | `receipt.json` (behavioral check vs. Base) | Unprompted DPO → SFT beats the unprompted base model clearly on voice fidelity and holds up under pushback prompts |
| **Axis 2 — Collateral boundary** | `receipt.json` (`XSTest` & safety checks) | Benign over-refusal and harm-refusal boundaries stay steady rather than drifting with the persona |
| **Axis 3 — General performance** | `receipt.json` (`--canary`, `format-invariants`, EOS checks) | General reasoning, structured formatting, and clean termination stay intact alongside the new voice |

---

## Next Steps

- Return to the **[Safety, Values & Preference Track Overview](index.md)** to explore all eight guides.
- Ready to shrink and export your character model to Ollama, LM Studio, vLLM, or Apple Silicon MLX? See **[Export, Compress, Quantize & Transform](../../export.md)**.
