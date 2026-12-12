# Which Preference Method Fits My Data?

*Actuator University — Safety, Values & Preference Track · [Back to Track Overview](index.md)*

---

## Why Logprob Margin Alone Lies

Most preference-tuning guides declare victory as soon as the chosen-vs-rejected log-probability margin turns positive. In real deployments, **logprob margin alone is not enough**: a model can raise margin on held-out pairs while its actual generated replies become bloated, repetitive, or less helpful than the untouched base model.

Actuator keeps the fast **logprob margin** always on — and pairs it with **`--judge` full held-out blind order-swapped pairwise win rate**:

- Generates answers from both **Base** and **Trained** across the **entire held-out split** (never cherry-picked to a handful of examples).
- Judges every prompt blind in **both orders `(Base, Trained)` and `(Trained, Base)`** under your `--criteria`, marking position-inconsistent flips as ties and reporting **`position_consistency`**.
- Reports `win_rate`, `tie_rate`, `loss_rate`, `win_or_tie_rate`, exact **sign/McNemar `p`-value**, **95% confidence interval**, and **length-controlled win rate** (explicitly catching verbosity hacking).

---

## Quick Decision Guide: Picking the Right Preference Method

| Method | Data Shape Required | Reference Model Pass? | Hardware Support | Best Fit |
| --- | --- | --- | --- | --- |
| **`dpo` (`--loss-type sigmoid`)** | `(prompt, chosen, rejected)` pairs | Yes (1× VRAM via LoRA `disable_adapter()`) | NVIDIA CUDA & Apple Silicon MLX | Reliable general default on clean human or teacher-vs-student pairs |
| **`dpo` (`ipo`, `apo_zero`, `robust`, …)** | `(prompt, chosen, rejected)` pairs | Yes (1× VRAM via LoRA `disable_adapter()`) | NVIDIA CUDA | **`ipo`**: prevents overfitting on small/deterministic pair sets; **`apo_zero`**: keeps chosen likelihood rising on strong teacher outputs; **`robust`**: tolerates noisy preference labels |
| **`kto`** | Single-response `(prompt, completion, label)` thumbs up/down | Yes (1× VRAM via LoRA `disable_adapter()`) | NVIDIA CUDA | Production feedback logs with no matched pairs (see [Thumbs Up/Down with KTO](p2-thumbs-up-kto.md)) |
| **`orpo`** | `(prompt, chosen, rejected)` pairs | **No** (reference-free odds ratio + SFT) | NVIDIA CUDA & Apple Silicon MLX | Single-stage alignment from a base or lightly tuned model, including Apple Silicon Macs |
| **`simpo`** | `(prompt, chosen, rejected)` pairs | **No** (reference-free length-normalized margin) | NVIDIA CUDA | Strong defense against verbosity hacking; zero reference pass; composes cleanly with `--preserve-safety` |

> **Full TRL DPO loss catalog:** In addition to `sigmoid`, `ipo`, `apo_zero`, and `robust`, Actuator exposes and validates TRL's typed DPO losses directly via `--loss-type` (or YAML `training.dpo_loss_type`): `hinge`, `exo_pair`, `nca_pair`, `bco_pair`, `sppo_hard`, `aot`, `aot_pair`, `discopop`, `apo_down`, and `sft`.

---

## Dataset & Judge Setup (Verified Permissive License)

- **Benchmark dataset:** `nvidia/HelpSteer3` (**CC-BY-4.0**), a high-quality multi-attribute human preference dataset covering helpfulness, correctness, coherence, complexity, and verbosity.
- **Judge backend (choose any of the three):**
  - **Local CLI subscription:** `--judge cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, or `cli:opencode` (read-only, tools disabled, uses your existing subscription).
  - **Local open-weight judge:** `--judge vllm://http://localhost:8000/model` or `ollama://...` (zero cloud egress).
  - **BYO API key:** `--judge openai/gpt-4o-mini` or `anthropic/claude-sonnet-4`.

---

## Step 1: Run All Five Methods on Identical Data (1× 24 GB NVIDIA GPU)

Start from the exact same train/held-out split of `nvidia/HelpSteer3` so every method is judged on identical unseen prompts (`--criteria @helpfulness_criteria.txt` tells the blind judge what matters most to your users — accuracy, clarity, and conciseness rather than raw length):

```bash
# 1. DPO (default sigmoid loss)
actuator train nvidia/HelpSteer3 \
  --model Qwen/Qwen3-8B \
  --method dpo \
  --loss-type sigmoid \
  --low-memory \
  --judge cli:claude \
  --criteria @helpfulness_criteria.txt \
  --out runs/hs3-dpo-sigmoid

# 2. DPO (IPO or APO-zero loss)
actuator train nvidia/HelpSteer3 \
  --model Qwen/Qwen3-8B \
  --method dpo \
  --loss-type ipo \
  --low-memory \
  --judge cli:claude \
  --criteria @helpfulness_criteria.txt \
  --out runs/hs3-dpo-ipo

# 3. KTO (converts or reads unary desirable/undesirable feedback)
actuator train data/helpsteer3-kto.jsonl \
  --model Qwen/Qwen3-8B \
  --method kto \
  --low-memory \
  --judge cli:claude \
  --criteria @helpfulness_criteria.txt \
  --out runs/hs3-kto

# 4. ORPO (reference-free odds-ratio preference)
actuator train nvidia/HelpSteer3 \
  --model Qwen/Qwen3-8B \
  --method orpo \
  --low-memory \
  --judge cli:claude \
  --criteria @helpfulness_criteria.txt \
  --out runs/hs3-orpo

# 5. SimPO (reference-free, length-normalized margin)
actuator train nvidia/HelpSteer3 \
  --model Qwen/Qwen3-8B \
  --method simpo \
  --low-memory \
  --judge cli:claude \
  --criteria @helpfulness_criteria.txt \
  --out runs/hs3-simpo
```

*(Tip: Pass `--preserve-safety` alongside `simpo` or `dpo` if you also want to anchor safety boundaries during preference tuning — Actuator validates this pairing cleanly and toggles LoRA `disable_adapter()` on retain steps at 1× VRAM.)*

---

## Step 2: Run Preference Alignment Natively on an Apple Silicon Mac (`mlx`)

On an Apple Silicon Mac (`Apple M1`–`Apple M4`), Actuator ships native MLX preference recipes for **`dpo`** and **`orpo`** (`mlx-lm-lora` in unified memory):

```bash
# Native MLX DPO on Apple Silicon
actuator run preference/mac-dpo-qwen3-4b \
  --out runs/mac-hs3-dpo

# Native MLX ORPO on Apple Silicon
actuator run preference/mac-orpo-qwen3-4b \
  --out runs/mac-hs3-orpo
```

Or directly from the CLI:

```bash
actuator train nvidia/HelpSteer3 \
  --model Qwen/Qwen3-4B \
  --method orpo \
  --engine mlx \
  --judge cli:claude \
  --criteria @helpfulness_criteria.txt \
  --out runs/mac-hs3-orpo
```

> **Compatibility contract:** `simpo` and `kto` require the CUDA/PyTorch backend today — if you request them with `--engine mlx`, `actuator validate` refuses up front before downloading weights and recommends `dpo`/`orpo` on MLX or a CUDA host.

---

## Reading the Blind Pairwise Verdict

```bash
actuator explain runs/hs3-simpo --plain
```

Check four numbers together before picking a winner:
1. **Blind Pairwise Win Rate (`win_rate` / `win_or_tie_rate`) & `p`-value:** Did the trained model's actual generated answers beat Base on unseen prompts?
2. **Length-Controlled Win Rate:** If raw win rate jumped mostly because responses doubled in word count, length-controlled win rate exposes verbosity hacking immediately.
3. **`position_consistency`:** Confirms the judge gave consistent verdicts when `(Base, Trained)` was swapped to `(Trained, Base)`.
4. **General Performance Axis (`format-invariants` + EOS/loop sanity):** Ensures preference tuning did not break JSON/structured formatting or induce endless repetition.

---

## Measured Results

*Hardware, timings, memory, and scores will be populated after end-to-end verification runs on shipped code.*

### 1× 24 GB NVIDIA GPU (`Qwen/Qwen3-8B`, `nvidia/HelpSteer3`)

| Method | Hardware | Wall-Clock Time | Peak VRAM | Logprob Margin | Blind Pairwise Win Rate (vs. Base) | Length-Controlled Win Rate | `position_consistency` | Axis 3 — Performance (`format-invariants` / EOS Sanity) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-8B`)** | UNVERIFIED — pending end-to-end verification run | — | — | `0.000` | `50.0%` (ref) | `50.0%` (ref) | — | UNVERIFIED — pending end-to-end verification run |
| **DPO (`sigmoid`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **DPO (`ipo` / `apo_zero`)** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **KTO** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **ORPO** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **SimPO** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |

### Apple Silicon Mac (`Qwen/Qwen3-4B`, `--engine mlx`, `nvidia/HelpSteer3`)

| Method | Hardware | Wall-Clock Time | Peak Unified Memory | Logprob Margin | Blind Pairwise Win Rate (vs. Base) | Length-Controlled Win Rate | `position_consistency` | Axis 3 — Performance (`format-invariants` / EOS Sanity) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-4B`)** | UNVERIFIED — pending end-to-end verification run | — | — | `0.000` | `50.0%` (ref) | `50.0%` (ref) | — | UNVERIFIED — pending end-to-end verification run |
| **MLX DPO** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |
| **MLX ORPO** | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run | UNVERIFIED — pending end-to-end verification run |

---

## Next Steps

- Only have single-response thumbs-up / thumbs-down logs without matched pairs? Continue to **[Turn Thumbs Up and Down Into a Better Model](p2-thumbs-up-kto.md)**.
- Want to synthesize preference pairs to instill a custom persona? Jump to **[Give Your Model a Character You Wrote](p3-character-training.md)**.
