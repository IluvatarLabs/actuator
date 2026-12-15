# Shrink Without Breaking Tool Calling (Dynamic GGUF + Quantized Verdict)

*Actuator University — Shrink & Certify · [Back to Track Overview](index.md) · [University Hub](../index.md)*

---

## 1. The Outcome

Compress an 8B chat or tool-calling model to fit inside an **8 GB or 12 GB VRAM + KV-cache budget** without silently breaking JSON tool calls, closing braces, or non-thinking replies — and let **Optuna Pareto search (`actuator compress search`)** find the best quality-vs-speed frontier automatically.

### Why Top-1 Accuracy Lies on Aggressive Quantization

Teams often look at a 1-bit or 2-bit quant's next-token Top-1 agreement (~72–77%) and assume the model barely degraded. In multi-step generation, that metric is dangerously misleading:

- Small per-token probability errors compound exponentially over 32+ tokens (`divergence_at_32` can collapse below 10% even when single-step Top-1 looks acceptable), breaking tool-call schemas, JSON closures, and non-thinking chat mode.
- Calibrating an importance matrix (`imatrix`) solely on Wikipedia prose overfits base-text statistics while starving chat templates, system prompts, and tool-call syntax of precision.

Actuator solves both sides: **convex rate-distortion Dynamic GGUF** with `assistant-dense` / `assistant-only` chat calibration (protecting embeddings, output heads, norms, attention projections, and edge layers) paired with **`--eval quantized,long-context,agent-env`** so broken tool calls fail loudly.

### Reference Measurements

*Measured across Actuator's Dynamic GGUF and Optuna Pareto search pipelines (see [Modular Compression](../../compress.md)):*

| Model & Method | Hardware | Mean KLD vs. 16-Bit | Preset Anchor KLD | Top-1 / Rollout / Speed Notes |
| --- | --- | ---: | ---: | --- |
| **`Qwen/Qwen3-0.6B` Dynamic GGUF (`q3_k_m` matched)** | RTX 3090 24 GB | **0.0745** | 0.1810 | 85% vs. 76% Top-1 (`13/13` windows) |
| **`Qwen/Qwen3-4B` Dynamic GGUF (`q3_k_m` matched)** | RTX 3090 24 GB | **0.066** | 0.083 | Improved on `11/11` windows |
| **`Qwen/Qwen3-4B` Dynamic GGUF (`q4_k_m` matched)** | RTX 3090 24 GB | **0.022** | 0.026 | Improved on `11/11` windows |
| **`meta-llama/Llama-3.1-8B-Instruct` Dynamic GGUF (`q3_k_m` matched)** | RTX PRO 6000 96 GB | **0.04692** | 0.05102 | `11/11` windows (`p = 7.45e-7`); `--allocation` reapply byte-exact (`SHA256` identical) |
| **`Qwen/Qwen3-0.6B` `compress search` (`1.5GB`, `2048` ctx, 2 trials)** | RTX 3090 24 GB | **0.001991** (`kv=f16`) vs. 1.790231 (`kv=q4_0`) | — | Winner `43.18 gen tok/s`, `936.35 prompt tok/s`, `417.7 s` total, 0 orphan servers |
| **`Qwen/Qwen3-0.6B` `--eval quantized,long-context,agent-env`** | RTX 3090 24 GB | — | — | `4/4` passkey recall at `2048/4096` (`q8_0` KV), paired McNemar `agent_verdict` |

---

## 2. Quick Start

### Option A — One-Command Pipeline Recipe (`compress/local-agent-8gb`)

```bash
# Dry-run compatibility & VRAM/KV budget check before downloading weights
actuator run compress/local-agent-8gb \
  --model Qwen/Qwen3-8B \
  --data cal_chat.jsonl \
  --eval-data eval_chat.jsonl \
  --dry-run

# Run Dynamic GGUF export (8 GB VRAM + 8192 q8_0 KV + assistant-dense imatrix) -> Quantized Verdict
actuator run compress/local-agent-8gb \
  --model Qwen/Qwen3-8B \
  --data cal_chat.jsonl \
  --eval-data eval_chat.jsonl \
  --out runs/qwen3-8b-8gb

actuator explain runs/qwen3-8b-8gb --plain
```

### Option B — Autonomous Optuna Pareto Search (`actuator compress search`)

Let Optuna sweep dynamic GGUF tiers, KV-cache quantization, and CPU-MoE offload inside your exact VRAM and context ceiling, then verify the winning artifact on long-context recall and paired agent tasks:

```bash
actuator compress search Qwen/Qwen3-8B \
  --target-vram 12GB \
  --context 32768 \
  --data cal_chat.jsonl \
  --eval-data eval_chat.jsonl \
  --trials 8 \
  --max-kld 0.05 \
  --out runs/qwen3-8b-pareto

# Verify KV-matched long-context passkey recall + paired tool/schema accuracy on the winner
actuator eval runs/qwen3-8b-pareto/best/model.gguf \
  --against Qwen/Qwen3-8B \
  --eval quantized,long-context,agent-env \
  --data eval_chat.jsonl \
  --calibration-data cal_chat.jsonl \
  --kv-quant q8_0 \
  --context 32768 \
  --long-context-lengths 4096,8192,16384,32768 \
  --agent-envs json-schema,format-follow \
  --out runs/qwen3-8b-pareto-verdict
```

---

## 3. Recipe & Data (With Licence)

| Component | Source | Licence | Notes |
| --- | --- | --- | --- |
| **Catalog Recipes** | `compress/local-agent-8gb`, `compress/long-context-12gb` | Apache-2.0 | Strictly linear 2-stage and 3-stage `PipelineRecipe` YAMLs |
| **Calibration Data (`--data`)** | 64–256 representative chat + tool-call rows | Yours (or permissive MIT/Apache-2.0 chat rows) | Use `--calibration-mode assistant-dense` (compacts verbose tool dumps and blends general anchors) |
| **Eval Data (`--eval-data`)** | Strictly disjoint held-out rows | Yours | Actuator enforces calibration/eval disjointness pre-load so KLD is never measured on calibration rows |

---

## 4. Eval & Verdict

Inspect `runs/qwen3-8b-8gb/02-eval/quantized.json` (or run `actuator explain --plain`):

- **Anchor comparison:** Actuator automatically compares its water-filled plan against the matched-size `llama.cpp` preset anchor and ships whichever measures closer to 16-bit.
- **Portable allocation masks:** Every Dynamic GGUF export saves `allocation-mask.json` beside the output; reapply the exact same per-tensor map to a later fine-tune of the same architecture with `--allocation allocation-mask.json`.
- **Quantized agent & long-context gates:** Watch `divergence_at_32`, `sanity.passed`, `long_context_recall`, and paired McNemar `agent_verdict` — especially when comparing `q4_0` vs. `q8_0` vs. `f16` KV cache. As the measured Optuna search above showed, dropping KV cache to `q4_0` barely increased speed (`43.80` vs. `43.18 tok/s`) while spiking KLD by orders of magnitude (`1.79` vs. `0.002`).

---

## 5. Where It Loses

- **The 2-bit cliff:** Pushing an 8B model below ~3 bits per weight (`<3.5 GB`) degrades reasoning and tool-calling sharply regardless of imatrix tuning. Whenever `--max-kld 0.05` cannot fit inside your VRAM budget, prefer a well-quantized 4B model at 4–6 bits over a broken 2-bit 8B model.
- **Non-disjoint calibration/eval files:** Passing the same file to `--data` and `--eval-data` is refused pre-load (`compat_conflict`). Always hold out a clean evaluation slice first.
- **Vocabulary trimming (`trim-vocab`) on general-purpose assistants:** Rule-P vocabulary trimming is byte-exact on kept tokens, but dropped tokens cannot be emitted as single tokens on off-domain text. Reserve `--trim-vocab` strictly for closed-domain specialists.

---

## 6. Reproduce

- **Catalog Recipes:** `compress/local-agent-8gb`, `compress/long-context-12gb`
- **Reference Docs:** [Modular Compression & Quantization](../../compress.md)

### Coding-Agent Runbook Prompt

```text
Task: Compress Qwen/Qwen3-8B to fit 8 GB VRAM + 8192 q8_0 KV cache without breaking tool calls.
1. Split ./chat_tool_data.jsonl into strictly disjoint calibration (cal.jsonl) and evaluation (eval.jsonl) files with `actuator data split`.
2. Run `actuator run compress/local-agent-8gb --model Qwen/Qwen3-8B --data cal.jsonl --eval-data eval.jsonl --dry-run` and confirm compatibility before executing.
3. Run the pipeline and then evaluate `model.gguf` with `--eval quantized,agent-env --agent-envs json-schema,format-follow --strict-gate`.
4. Print `kld_mean`, `top_token_agreement`, `divergence_at_32`, `sanity.passed`, and paired `agent_verdict`; refuse to ship if any tool-call sanity check fails.
```
