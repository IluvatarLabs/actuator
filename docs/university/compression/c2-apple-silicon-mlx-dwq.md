# Apple Silicon MLX DWQ & Mac Memory Diagnostics

*Actuator University — Shrink & Certify · [Back to Track Overview](index.md) · [University Hub](../index.md)*

---

## 1. The Outcome

Compress a 4B–8B model natively on an **Apple Silicon Mac (Apple M1 / Apple M2 / Apple M3 / Apple M4, 16 GB+ unified memory)** using **4/6-bit Mixed Distilled Weight Quantization (`dwq` + `mixed_4_6`)** with disk-cached teacher logits — so the 16-bit teacher and quantized student **never coexist in unified RAM** — followed by Actuator's Native MLX Quantized Verdict and practical diagnostics for the **macOS wired-memory throughput cliff**.

### Reference Measurements

*Zero-PyTorch Apple Silicon MLX measurements (`Qwen/Qwen3-0.6B`, `mlx-lm 0.32.2`):*

| Variant (`Qwen/Qwen3-0.6B`, Apple Silicon MLX) | Bits / Weight | Size | Mean KLD | ΔPPL | Top-1 Agreement | Throughput | Sanity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **MLX `convert` `q4` (affine)** | 4.5013 | 335.4 MB | 0.2585 | +1.449 | 75.8% | 1,829.5 tok/s | `passed` |
| **MLX `convert` `mixed_4_6`** | 4.6983 | 350.1 MB | **0.2016** | **+0.052** | **77.3%** | 1,766.8 tok/s | `passed` |
| **MLX `convert` `mxfp4`** | 4.2513 | 316.7 MB | 0.3597 | +3.160 | 72.2% | 1,657.8 tok/s | `passed` |
| **MLX Cached 2-Step `dwq` (`dwq_cache_targets=True`)** | 4.5013 | 335.4 MB | 0.2585 | +1.382 | 75.9% | 1,787.7 tok/s | `passed` |
| **MLX `dynamic-quant` (`--target-bpw 4.5`)** | 4.5030 | 335.5 MB | 0.2615 | — | 76.8% | 1,825.4 tok/s | `passed` |

*Note on Metal buffer memory:* Actuator caps MLX's Metal buffer cache at `1 GiB` and releases buffers between rows inside `_mlx_compress` and MLX evaluation — keeping `Qwen3-0.6B` DWQ around `10 GiB` (vs. uncapped spikes past `24 GiB`) and MLX evaluation around `3–4 GiB`.

---

## 2. Quick Start

```bash
# 1. Install Actuator with native Apple Silicon MLX support (zero PyTorch required)
pip install "actuator-train[mlx]"

# 2. Validate pipeline compatibility and disk headroom before running
actuator run compress/mac-apple-silicon-dwq \
  --model Qwen/Qwen3-4B \
  --data cal_chat.jsonl \
  --eval-data eval_chat.jsonl \
  --dry-run

# 3. Run 2-stage MLX DWQ pipeline (disk-cached teacher logits -> student DWQ -> Native MLX Verdict)
actuator run compress/mac-apple-silicon-dwq \
  --model Qwen/Qwen3-4B \
  --data cal_chat.jsonl \
  --eval-data eval_chat.jsonl \
  --out runs/mac-qwen3-4b-dwq

# 4. Read the digest-sealed plain-English Verdict
actuator explain runs/mac-qwen3-4b-dwq --plain
```

Want a quick non-DWQ mixed-precision conversion (`mixed_4_6`) or exact bit-rate targeting (`dynamic-quant`)?

```bash
# Fast mixed 4/6-bit conversion (protects sensitive layers at 6-bit, bulk MLP at 4-bit)
actuator export Qwen/Qwen3-4B \
  --mlx --mlx-method convert --quant-predicate mixed_4_6 \
  --out runs/mac-qwen3-4b-mixed46

# Or hit an exact average bits-per-weight target
actuator export Qwen/Qwen3-4B \
  --mlx --mlx-method dynamic-quant --target-bpw 4.5 \
  --out runs/mac-qwen3-4b-bpw45
```

---

## 3. Recipe & Data (With Licence)

| Component | Source | Licence | Notes |
| --- | --- | --- | --- |
| **Catalog Recipe** | `compress/mac-apple-silicon-dwq` (`recipes/catalog/compress/mac-apple-silicon-dwq.yaml`) | Apache-2.0 | Uses `mlx_method: dwq`, `q_bits: 4`, `quant_predicate: mixed_4_6`, `dwq_cache_targets: true` |
| **Calibration & Eval Data** | Disjoint `cal_chat.jsonl` & `eval_chat.jsonl` | Yours | Local JSONL files bridged cleanly offline into `mlx-lm` |

### Diagnosing the macOS Wired-Memory Throughput Cliff

When serving larger quantized models (14B–32B) or long prompts (>1K–4K tokens) on a 16–32 GB Apple Silicon Mac, users frequently observe generation speed collapsing abruptly (for example, dropping by 4–5× mid-generation) even though Activity Monitor shows free memory.

**Root cause:** macOS caps how much unified RAM Metal can wire simultaneously (`iogpu.wired_limit_mb`). Once model weights + KV cache + Metal scratch buffers cross that cap, the OS repeatedly un-wires and re-wires memory pages on every token step.

**How to diagnose and mitigate cleanly:**

1. **Check `memory_pressure` and Metal wired allocations** while running `actuator eval --eval quantized --runtime mlx` — watch `measured_on` and generation `tok/s` at `context=2048` vs. `4096`.
2. **Budget KV cache explicitly:** Use quantized MLX KV cache (`--kv-quant 8` or `--kv-quant 4`) and verify quality holds under the exact KV setting in `actuator eval`.
3. **Prefer `mixed_4_6` or `dynamic-quant` over forcing an oversized 14B model into tight RAM:** Leaving 25–30% unified RAM headroom for macOS + KV cache avoids page-rewiring thrash far better than squeezing weights to the very last gigabyte.
4. **Memory-mapped loading (`mmap`):** Keep checkpoints on local APFS SSD (never over network mounts) so Metal memory-mapped weights avoid paging stalls. *(Note: Changing system `sysctl` wired limits requires administrator tuning outside Actuator and varies by macOS release; always re-measure throughput on your own Mac before relying on anecdotal tuning numbers.)*

---

## 4. Eval & Verdict

`compress/mac-apple-silicon-dwq` automatically runs stage 2 (`eval: quantized`, `runtime: mlx`):

- Pass 1 runs the 16-bit reference model, computes exact float32 reference NLL, caches shift-normalized float16 logits to disk, and releases Metal memory completely.
- Pass 2 loads only the quantized MLX artifact, computes `kld_mean ± kld_stderr`, `ΔPPL`, `top_token_agreement`, `divergence_at_32`, EOS/loop `sanity`, and native Apple Silicon `tok/s`, and seals `quantized.json` with a `.sha256` digest.

---

## 5. Where It Loses

- **Tight SSD free space during `dwq_cache_targets: true`:** Disk-cached teacher logits protect unified RAM from OOM, at the cost of temporary disk space on `/tmp` or `--out` (Actuator runs a disk-space preflight and refuses cleanly with `disk_full` if space is insufficient).
- **Infeasible `--target-bpw` requests:** Asking `dynamic-quant` for `--target-bpw 2.0 --q-group-size 64` is mathematically impossible once quantization scales/biases are counted; Actuator computes exact feasibility bounds and refuses pre-load (`exit 2`, `budget_infeasible`, e.g., `[2.50, 8.50]`).
- **MLX is Apple Silicon only:** Recipes naming `runtime: mlx` refuse cleanly pre-load on Linux/Windows CUDA hosts so mixed teams get clear feedback.

---

## 6. Reproduce

- **Catalog Recipe:** `actuator recipes fetch compress/mac-apple-silicon-dwq --out my-mac-dwq.yaml`
- **Documentation:** [Modular Compression](../../compress.md) and [Export & Transform](../../export.md)

### Coding-Agent Runbook Prompt

```text
Task: Compress Qwen/Qwen3-4B for Apple Silicon MLX using mixed_4_6 DWQ and certify quality.
1. Run `actuator doctor` to confirm Apple Silicon unified RAM, `mlx-lm` installation, and local disk free space.
2. Verify ./cal.jsonl and ./eval.jsonl are strictly disjoint.
3. Run `actuator run compress/mac-apple-silicon-dwq --model Qwen/Qwen3-4B --data ./cal.jsonl --eval-data ./eval.jsonl --dry-run` and wait for approval.
4. After completion, print `actuator explain <run> --plain`, report measured BPW, KLD, Top-1 agreement, sanity, and tok/s, and flag any throughput cliff at 2048+ context.
```
