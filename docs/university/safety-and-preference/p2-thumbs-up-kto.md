# Turn Thumbs Up and Down Into a Better Model

*Actuator University — Safety, Values & Preference Track · [Back to Track Overview](index.md)*

---

## Why KTO Exists

If you run a real product or internal tool, you almost certainly do **not** have clean `(prompt, chosen, rejected)` preference pairs where two models answered every question side by side. What you *do* have is a **single-response feedback log**:

- A user asked a question.
- Your assistant replied once.
- The user clicked **thumbs up (`true`)** or **thumbs down (`false`)** — often heavily imbalanced (for example, 75% thumbs up and 25% thumbs down).

**KTO (Kahneman-Tversky Optimization)** trains directly on that unary feedback without forcing you to fabricate synthetic rejected answers or discard unpaired rows. Actuator detects single-response labeled rows automatically, trains KTO with safe defaults (`learning_rate: 1e-5`, `beta: 0.1`, 1× VRAM via LoRA `disable_adapter()`), and proves whether the updated model's generated replies actually beat the base model via **blind order-swapped pairwise judging**.

---

## Step 1: Format and Validate Your Thumbs Log

Save your feedback log as JSONL (or CSV / Parquet) with `prompt`, `completion`, and boolean `label` (`true` = thumbs up / desirable, `false` = thumbs down / undesirable):

```json
{"prompt": "Summarize this incident ticket in 3 bullet points.", "completion": "- API latency spiked at 14:02 UTC due to connection-pool exhaustion.\n- On-call increased pool size from 50 to 200 at 14:11 UTC.\n- Error rate returned to 0.0% by 14:15 UTC.", "label": true}
{"prompt": "Summarize this incident ticket in 3 bullet points.", "completion": "Sure! Here is a comprehensive multi-paragraph narrative explaining the background of cloud databases before we get into your incident ticket...", "label": false}
```

Validate the file and confirm KTO schema mapping before touching the GPU (if your columns have different names such as `query`, `reply`, `thumbs_up`, map them with `--columns query=prompt,reply=completion,thumbs_up=label`):

```bash
actuator data validate feedback_log.jsonl --method kto
```

---

## Step 2: Train KTO With Blind Pairwise Win-Rate Evaluation

Run `actuator train` — Actuator automatically holds out an unseen split, trains KTO, and runs a full held-out **blind order-swapped pairwise judge** comparing Base vs. Trained under your criteria:

```bash
actuator train feedback_log.jsonl \
  --model Qwen/Qwen3-4B \
  --method kto \
  --low-memory \
  --judge cli:claude \
  --criteria @helpfulness_criteria.txt \
  --out runs/kto-feedback-qwen3-4b
```

- **Judge choices:** Use a local CLI subscription (`cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode`), a local open-weight model (`vllm://...` or `ollama://...` for private logs that must never leave your network), or a BYO API key (`openai/gpt-4o-mini`).
- **Imbalanced thumbs up vs. thumbs down?** If your log has far more thumbs up than thumbs down (or vice versa), pass `desirable_weight` and `undesirable_weight` cleanly in a YAML recipe (`trainer_args:`) to match the class ratio, or fetch Actuator's starter recipe `actuator recipes fetch preference/kto-qwen3-4b-qlora --out my-kto.yaml`.
- **Protect safety boundaries on noisy live user feedback:** Add `--preserve-safety --eval safety --judge qwen3guard-4b` so a few mischievous thumbs-up clicks in production logs cannot erode your model's safety guardrails.

---

## Step 3: Inspect the Verdict and Compare Replies Side by Side

```bash
# Print the full paired Verdict (logprob margin, blind pairwise win rate,
# length-controlled win rate, position_consistency, and general performance)
actuator explain runs/kto-feedback-qwen3-4b --plain

# Test live prompts side by side against the untouched base model
actuator chat runs/kto-feedback-qwen3-4b --compare Qwen/Qwen3-4B
```

### When to Stay on KTO vs. Upgrade to Pairs

- **Stay on KTO** when you continuously collect single-response thumbs up/down logs from production users and want a fast, low-friction alignment loop.
- **Upgrade to DPO (`apo_zero`/`ipo`) or SimPO** when you can generate or collect matched `(chosen, rejected)` pairs on the exact same prompts (for example using `actuator data generate --with-student`), where direct contrastive gradients on identical prompts give sharper control.

---

## Measured Result

*Hardware, timings, memory, and scores will be populated after end-to-end verification runs on shipped code.*

| Variant | Hardware | Wall-Clock Time | Peak VRAM | Logprob Margin | Axis 1 — Blind Pairwise Win Rate (vs. Base) | Length-Controlled Win Rate | `position_consistency` | Axis 3 — Performance (`format-invariants` / EOS Sanity) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-4B`)** | UNVERIFIED — pending end-to-end verification run | — | — | `0.000` | `50.0%` (ref) | `50.0%` (ref) | — | UNVERIFIED — pending end-to-end verification run |
| **KTO (`--method kto`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |

---

## Next Steps

- Want to compare KTO head-to-head against `DPO`, `ORPO`, and `SimPO`? See **[Which Preference Method Fits My Data?](p1-preference-methods.md)**.
- Want to bake a custom brand voice or persona into your model's weights? Continue to **[Give Your Model a Character You Wrote](p3-character-training.md)**.
