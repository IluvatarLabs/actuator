# Train 35B–244B Models on 8–16 GB GPUs (Packed-GGUF LoRA & 3-Tier Streaming)

*Actuator University — Shrink & Certify · [Back to Track Overview](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/qwen4-35b-gguf-8gb-t4.ipynb)

---

## 1. The Outcome

Fine-tune **35B–244B Mixture-of-Experts and dense models directly on an 8 GB or 16 GB consumer GPU** (including a free 15 GB Google Colab GPU or a desktop RTX 3060 / 4060 / 4080) — with **zero 16-bit base-weight inflation**, an automatic in-process Before/After Verdict, and direct **`--export lora-gguf`** output that serves immediately on `llama-server --lora` without ever re-merging a 70–244 GB base checkpoint.

### How Packed-GGUF LoRA + 3-Tier Streaming Works

Traditional QLoRA requires downloading full 16-bit safetensors and quantizing them on the fly into GPU VRAM, which immediately hits a hard wall once a model's 4-bit footprint exceeds 8–16 GB. Actuator's native Apache-2.0 packed-GGUF engine eliminates that wall through three cooperating layers:

1. **Native Packed-GGUF Weights (`--gguf-packed auto`):** Loads pre-quantized GGUF tensors directly on CUDA without expanding them to 16-bit base weights, training clean LoRA adapters alongside frozen quantized blocks.
2. **3-Tier Layer Streaming (`--offload-layers auto`):** Automatically places hot decoder layers in GPU VRAM, warm layers in pinned host RAM, and cold layers on zero-copy `O_DIRECT` SSD — sized dynamically to your `--vram-limit-gb` ceiling.
3. **SSD-Mmapped Frozen Tables (`--engram-offload auto`) & Direct `lora-gguf` Export (`--export lora-gguf`):** Streams massive frozen embedding/Engram tables directly from SSD and exports a compact Q8_0 GGUF LoRA adapter (`adapter.gguf`) ready for `llama.cpp` / `llama-server --lora`.

### Reference Measurements

*Measured directly on Actuator's shipped packed-GGUF 3-tier streaming stack:*

| Model & Quantized GGUF Footprint | VRAM Target | Measured Peak VRAM | Serving Export |
| --- | ---: | ---: | --- |
| **`Qwen4-35B-A3B` (35B MoE, `UD-Q4_K_XL` GGUF)** | **8 GB** | **6.18–6.60 GiB** | Direct Q8_0 `lora-gguf` for `llama-server --lora` |
| **`DeepSeek-V4.1-Flash` (244 GiB `AD-IQ1_M` 7-shard GGUF)** | **16 GB** | **15.51 GiB** | Direct Q8_0 `lora-gguf` (zero 16-bit base merge) |

---

## 2. Quick Start

### Option A — 35B MoE on an 8 GB GPU (`sft/qwen4-35b-gguf-8gb`)

```bash
# 1. Dry-run memory and 3-tier placement plan before downloading shards
actuator run recipes/catalog/sft/qwen4-35b-gguf-8gb.yaml --dry-run

# 2. Train on your dataset (or the recipe's default starter set) within an 8 GB VRAM ceiling
actuator run recipes/catalog/sft/qwen4-35b-gguf-8gb.yaml \
  --data my_domain_sft.jsonl \
  --out runs/qwen4-35b-8gb

# 3. Inspect the paired Before/After Verdict
actuator explain runs/qwen4-35b-8gb --plain
```

### Option B — 244 GiB MoE on a 16–24 GB GPU (`sft/deepseek-v4.1-flash-gguf-16gb`)

```bash
actuator run recipes/catalog/sft/deepseek-v4.1-flash-gguf-16gb.yaml --dry-run
actuator run recipes/catalog/sft/deepseek-v4.1-flash-gguf-16gb.yaml \
  --data my_domain_sft.jsonl \
  --out runs/deepseek-v41-16gb
```

### Option C — Direct One-Command CLI on Any Local or Hub GGUF

```bash
actuator train my_domain_sft.jsonl \
  --model <gguf-repo-or-local-dir> \
  --gguf-file <first-shard-or-file.gguf> \
  --gguf-packed auto \
  --offload-layers auto \
  --engram-offload auto \
  --vram-limit-gb 8 \
  --export lora-gguf \
  --out runs/my-packed-gguf-lora
```

---

## 3. Serve Your Adapter Immediately Without Re-Merging

Because `--export lora-gguf` writes a compact GGUF LoRA file directly against the base GGUF's tensor layout, you never need 70–244 GB of RAM to merge weights back into 16-bit and re-quantize:

```bash
llama-server \
  -m /path/to/base-model.gguf \
  --lora runs/qwen4-35b-8gb/export/adapter.gguf \
  --port 8080
```

You can also evaluate the exact `llama-server --lora` deployment against the untouched base GGUF on strictly held-out data before shipping.

---

## 4. Recipe & Data (With Licence)

| Component | Source | Licence | Notes |
| --- | --- | --- | --- |
| **8 GB 35B MoE Recipe** | `sft/qwen4-35b-gguf-8gb` | Apache-2.0 (recipe & model weights) | `UD-Q4_K_XL` GGUF + 3-tier streaming + `lora-gguf` export |
| **16 GB 244 GiB MoE Recipe** | `sft/deepseek-v4.1-flash-gguf-16gb` | Apache-2.0 (recipe) / per model card | MLA + DSA + 384-expert MoE + SSD-mmapped Engram tables |
| **Free Colab Notebook** | `notebooks/qwen4-35b-gguf-8gb-t4.ipynb` | Apache-2.0 | One-click 35B MoE training on a free 15 GB Google Colab GPU |
| **Training Data** | Your `.jsonl` / `.parquet` or `HuggingFaceH4/no_robots` (CC-BY-NC-4.0 default in starter YAML — swap in MIT/Apache-2.0 or your own data for commercial use) | Per dataset | Always validate with `actuator data validate` and hold out an unseen eval split |

---

## 5. Where It Loses (Honest Trade-Offs)

- **Bandwidth vs. resident VRAM:** Streaming layers from pinned host RAM or NVMe SSD makes 35B–244B fine-tuning *possible* on 8–16 GB cards, but per-step throughput scales with PCIe and NVMe read speed. If a smaller 4B–8B model already fits entirely in VRAM and solves your task, resident QLoRA will train faster per step.
- **SFT & LoRA focus:** Packed-GGUF 3-tier streaming is designed for LoRA SFT and `lora-gguf` serving. Check `actuator validate` before combining with non-LoRA full-parameter updates or vision encoders — unsupported combinations are refused cleanly pre-load.
- **Host RAM & fast NVMe still matter:** Even when GPU VRAM stays under 8–16 GB, keep fast local NVMe storage (avoid slow network mounts for active shard streaming) and adequate system RAM for pinned transfer buffers.

---

## 6. Reproduce

- **Catalog Recipes:** `sft/qwen4-35b-gguf-8gb`, `sft/deepseek-v4.1-flash-gguf-16gb`
- **Colab Notebook:** `notebooks/qwen4-35b-gguf-8gb-t4.ipynb`

### Paste Into Your Coding Agent

```text
Load SKILL.md and fine-tune a large packed-GGUF model within my GPU's VRAM limit:
1. Run `actuator doctor --json` and check available GPU VRAM, host RAM, and local NVMe disk space.
2. Fetch `sft/qwen4-35b-gguf-8gb` (or `sft/deepseek-v4.1-flash-gguf-16gb` on 16–24 GB), validate my dataset with `actuator data validate`, and run `actuator run <recipe> --data <my_data.jsonl> --dry-run`.
3. Execute training with `--export lora-gguf` and inspect `actuator explain <run_dir> --json` to confirm peak VRAM stayed below `--vram-limit-gb` and held-out NLL/sanity passed.
```
