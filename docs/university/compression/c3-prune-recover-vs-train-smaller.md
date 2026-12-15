# Prune + Recover vs. Train Smaller (`PipelineRecipe`)

*Actuator University — Shrink & Certify · [Back to Track Overview](index.md) · [University Hub](../index.md)*

---

## 1. The Outcome

Decide rationally between **pruning + recovering a larger model** vs. **starting from a smaller base model**, and execute complete multi-stage compression pipelines cleanly in Actuator:

- **REAP / pure-GGUF MoE expert pruning** (`actuator compress prune` / `prune-gguf`) → **Dynamic GGUF** or **vLLM quantization**,
- **Training-free EoRA recovery (`actuator compress recover`)** on dense `compressed-tensors` (`--vllm`) checkpoints,
- **Native Blackwell `NVFP4` QAT & SM89+ `--fp8-training`** when you have modern NVIDIA hardware.

### When Pruning + Recovery Beats Training Smaller (and When It Doesn't)

Controlled scaling studies comparing pruning + recovery against training a smaller model from scratch establish a clean, practical rule:

- **Under moderate pruning ratios (keeping ~75–85% of parameters/experts) and limited recovery compute,** pruning a stronger parent model and running short recovery (EoRA or LoRA) consistently beats training a smaller architecture from scratch — especially for sparse MoE models where domain tasks activate only a subset of routed experts.
- **Past aggressive pruning (~20–30%+ removed on dense models or >30–40% experts on general MoEs),** quality falls off a cliff and recovery cost rises steeply. Always enforce Actuator's mandatory **KLD quality gate (`--max-kld 0.05`)** rather than guessing how much to cut. *(Honest note: the original dense scaling study evaluated Llama-3.1-8B; always benchmark your pruned model against a smaller native base model of matched serving size on your own held-out set.)*

### Reference Measurements

*Measured across Actuator's pruning, EoRA recovery, and Blackwell QAT/FP8 blocks (see [Modular Compression](../../compress.md)):*

| Block / Check | Hardware | Observed Result |
| --- | --- | --- |
| **Pure-GGUF MoE Pruning (`gpt-oss-20b`, `32→24` no imatrix)** | RTX 3090 24 GB | `KLD = 0.869` (`wrecked`, 34.4% Top-1) → **refused (`exit 2`)** by mandatory KLD gate |
| **Pure-GGUF MoE Pruning (`gpt-oss-20b`, `32→28` with imatrix)** | RTX 3090 24 GB | `KLD = 0.03945` (`ok`, 89.7% Top-1) → **promoted (`exit 0`)** |
| **Pure-GGUF Wanda MLP Slicing (`Qwen3-0.6B`)** | RTX 3090 24 GB | Width `2560`: `KLD = 0.314` (`damaged`, refused `exit 2`); Width `2944`: `KLD = 0.0466` (`ok`, promoted `exit 0`) |
| **Clean-Room EoRA Recovery (`Qwen3-0.6B` `W4A16`, rank 16)** | RTX PRO 6000 96 GB | `196` layers recovered; mean Frobenius error **`10.8972 → 5.3267` (`-44.77%`)**, `verify_eora_binding == (True, "ok")` |
| **Blackwell `nvfp4` QAT (`--qat-warmup-steps 2`, `Qwen3-0.6B`)** | RTX PRO 6000 96 GB (SM120) | `rc=0`, `train_loss=3.0742`, peak **`1.44 GiB`**, `qat_prepared=True` |
| **Blackwell `--fp8-training` (`tensorwise` / `rowwise`, `Qwen3-0.6B`)** | RTX PRO 6000 96 GB (SM120) | `tensorwise` `loss=2.9568`, `rowwise` `loss=2.9892`, peak **`1.40 GiB`**; SM86 RTX 3090 refused pre-load (`exit 2`) |

---

## 2. Quick Start

### Workflow A — Prune a Sparse MoE → 12 GB Long-Context Dynamic GGUF (`PipelineRecipe`)

```bash
# Validate compatibility and stage ordering pre-load (requires vllm-export add-on for REAP)
actuator validate recipes/catalog/compress/moe-long-context-12gb.yaml

# Run REAP 25% MoE pruning -> 12 GB Dynamic GGUF (262K ctx, q4_0 KV, cpu_moe: auto) -> Long-Context Verdict
actuator run compress/moe-long-context-12gb \
  --model Qwen/Qwen3-30B-A3B \
  --data cal_domain.jsonl \
  --eval-data eval_domain.jsonl \
  --out runs/qwen3-30b-pruned-12gb

actuator explain runs/qwen3-30b-pruned-12gb --plain
```

### Workflow B — Dense vLLM `W4A16` Quantization → Training-Free EoRA Quality Recovery

```bash
# 1. Quantize dense 8B checkpoint to W4A16 compressed-tensors
actuator export Qwen/Qwen3-8B \
  --vllm W4A16 \
  --calibration-data cal_domain.jsonl \
  --out runs/qwen3-8b-w4a16

# 2. Fit training-free EoRA recovery adapter against the 16-bit reference (zero gradient steps!)
actuator compress recover runs/qwen3-8b-w4a16 \
  --against Qwen/Qwen3-8B \
  --method eora \
  --rank 64 \
  --tikhonov 1e-4 \
  --calibration-data cal_domain.jsonl \
  --out runs/qwen3-8b-eora

# 3. Verify quantized + EoRA checkpoint against the 16-bit reference
actuator eval runs/qwen3-8b-w4a16 \
  --against Qwen/Qwen3-8B \
  --adapter runs/qwen3-8b-eora \
  --eval quantized \
  --data eval_domain.jsonl \
  --calibration-data cal_domain.jsonl \
  --out runs/qwen3-8b-eora-verdict
```

### Workflow C — Blackwell `NVFP4` QAT & SM89+ FP8 Training Speed

On NVIDIA Ada/Hopper (SM89+) or Blackwell (SM100+/SM120) GPUs:

- **Native QAT for low-precision deployment:** `--qat-scheme nvfp4` (or `mxfp4`, `mxfp8`, `ste-1.58`, `ste-2bit`) with `--qat-warmup-steps 20` trains 16-bit weights with fake quantization for target low-precision grids (pairs cleanly with `--goal distill --distill-teacher self`).
- **Faster 16-bit training compute:** `--fp8-training tensorwise` (or `rowwise`) accelerates linear matmuls on SM89+ GPUs without changing the output grid. Actuator keeps `--fp8-training`, `--qat-scheme`, and 4-bit QLoRA strictly separated and refuses invalid combinations pre-load.

---

## 3. Recipe & Data (With Licence)

| Component | Source | Licence | Notes |
| --- | --- | --- | --- |
| **MoE Prune + Long-Context Recipe** | `compress/moe-long-context-12gb` | Apache-2.0 | REAP 25% MoE prune → 12 GB GGUF (`cpu_moe: auto`) → Long-Context Verdict |
| **MoE Domain Specialist Recipe** | `compress/moe-specialist-24gb` | Apache-2.0 | `OLMoE-1B-7B` QLoRA + KL/A-GEM → pure-GGUF uniform pruning (`64→48`) → 4 GB GGUF |
| **Blackwell QAT + EAGLE-3 Recipe** | `compress/blackwell-nvfp4-eagle3` | Apache-2.0 | Native `NVFP4` QAT → vLLM `NVFP4` → SpecForge EAGLE-3 draft head |
| **EoRA Recovery (`compress/eora.py`)** | Built-in clean-room implementation | Apache-2.0 | Strictly gated to dense `compressed-tensors` checkpoints paired with 16-bit reference |

---

## 4. Eval & Verdict

Never judge a pruned model in isolation — run the exact same held-out evaluation against **both**:

1. The untouched 16-bit parent model (`kld_mean`, `top_token_agreement`, `divergence_at_32`, `sanity`), AND
2. A smaller native base model that fits the same VRAM budget (for example, comparing pruned `OLMoE-1B-7B` at 4 GB against native `Qwen/Qwen3-4B` at 4 GB on your actual task). Ship the pruned model only if it beats the smaller native model on your real held-out metric.

---

## 5. Where It Loses

- **EoRA on GGUF or MoE checkpoints:** `actuator compress recover` is strictly for dense `compressed-tensors` (`--vllm`) checkpoints and refuses GGUF or MoE inputs pre-load (`artifact_kind_mismatch`). For pruned GGUF models, run short LoRA recovery in 16-bit *before* final GGUF quantization (as shown in `compress/moe-specialist-24gb`).
- **Pruning without an importance matrix:** Weight-magnitude pruning alone destroys active experts and sensitive MLP channels — Actuator blocks `slice-mlp` without `--imatrix` and blocks promoted cuts exceeding `--max-kld 0.05` (`exit 2`).
- **Stage ordering mistakes:** Rotating or quantizing before merging a LoRA adapter, or mutating weights after `recover` or `draft_head`, invalidates the transform. Run `actuator validate` before executing — it catches every ordering error pre-load.

---

## 6. Reproduce

- **Catalog Recipes:** `compress/moe-specialist-24gb`, `compress/moe-long-context-12gb`, `compress/blackwell-nvfp4-eagle3`, `compress/speculative-speedup`
- **Reference Docs:** [Modular Compression & Quantization](../../compress.md)

### Coding-Agent Runbook Prompt

```text
Task: Benchmark pruning + recovery against a smaller native base model for our 12 GB VRAM serving budget.
1. Run `actuator doctor` to check GPU compute capability (SM86 vs. SM89+ vs. SM100+) and installed add-ons (`vllm-export`, `speculative`).
2. Validate `recipes/catalog/compress/moe-long-context-12gb.yaml` (or `compress/moe-specialist-24gb.yaml`) with `actuator validate --json`.
3. Preview the pipeline with `--dry-run` using strictly disjoint ./cal.jsonl and ./eval.jsonl and wait for approval.
4. Compare the pruned+compressed model's Quantized Verdict and held-out task score against a native smaller model fitting the same VRAM budget, and recommend the winner with exact numbers.
```
