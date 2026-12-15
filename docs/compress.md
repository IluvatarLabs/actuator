# Modular Compression & Quantization

Actuator treats model compression as composable building blocks you can snap together on the command line, in Python, in YAML pipelines, or in Actuator Studio — or run from preconfigured recipes in [recipes/catalog/compress/](../recipes/catalog/README.md#modular-compression--quantization-compress).

Every compression command and pipeline validates hardware, runtime KV-cache support, architecture traits, and stage ordering **before downloading or loading weights**, and checks compressed outputs against their 16-bit reference so quality loss is never hidden.

---

## 1. Upgraded Dynamic Mixed-Precision GGUF

`actuator export --gguf` combines **convex rate-distortion water-filling** (`n_weights * 4^-bpw`) with `llama.cpp` preset anchor comparison to allocate per-tensor quantization types inside an exact memory or divergence budget:

- **Water-filling + anchor comparison:** For a given `--target-vram` (including `--context` and `--kv-quant` KV-cache memory plus runtime scratch), Actuator solves a per-tensor water-filling allocation weighted by importance statistics (`--alloc-mode imatrix` or `--alloc-mode kl-surrogate`), compares the resulting plan against the matched-size `llama.cpp` preset anchor on calibration text, and ships whichever measures closer to 16-bit.
- **Role protection & exact `ggml` alignment:** Sensitive tensors (embeddings, output head, norms, MoE routers, shared experts, attention projections, edge layers) stay protected above bulk MLP/routed-expert projections, every override respects `ggml` block-width divisibility, and overrides are passed cleanly via `--tensor-type-file`.
- **Portable allocation masks (`--allocation`):** Dynamic GGUF exports write `allocation-mask.json` beside the output so you can reapply an identical per-tensor plan to another fine-tune of the same architecture (`--allocation allocation-mask.json`) without re-running importance allocation.
- **Hybrid MoE RAM offload (`--cpu-moe`):** Offload routed MoE expert layers to host RAM (`--cpu-moe auto` computes the minimum layers needed for `--target-vram`, or pass an explicit integer `N`).
- **Calibration modes (`--calibration-mode`):** `full` *(default)*, `assistant-dense` (compacts verbose tool outputs and blends general anchors), `assistant-masked` (PyTorch forward hooks strictly over assistant tokens), and `assistant-only` (assistant turns blended with general anchors via `--calibration-mix`, default `0.3`). Imatrix chunking is bounded (`--chunks 32`) and cross-process tool installs serialize safely via OS file locks.

```bash
# Fit model weights + 32K q8_0 KV cache into 12 GB VRAM with assistant-only imatrix
actuator export Qwen/Qwen3-8B \
  --gguf \
  --imatrix \
  --target-vram 12GB \
  --context 32768 \
  --kv-quant q8_0 \
  --alloc-mode imatrix \
  --calibration-mode assistant-only \
  --calibration-data cal.jsonl \
  --eval-data eval.jsonl \
  --out runs/qwen3-8b-12gb

# Reapply a saved allocation-mask.json directly
actuator export runs/my-other-run \
  --gguf \
  --allocation runs/qwen3-8b-12gb/allocation-mask.json \
  --out runs/my-other-run-12gb

# Or bracket-search for the smallest dynamic GGUF achieving mean KLD <= 0.05
actuator export runs/my-run \
  --gguf \
  --max-kld 0.05 \
  --imatrix \
  --out runs/my-run-kld05
```

### Measured Matched-Size KLD Improvements

On matched file sizes where the water-filled plan shipped (not anchor fallback), per-tensor rate-distortion allocation reduced mean KL divergence from the 16-bit reference across every measured model and window:

| Model | Matched Tier | Water-Filled KLD | Matched Preset KLD | Notes |
| --- | --- | ---: | ---: | --- |
| `Qwen/Qwen3-0.6B` | `q3_k_m` | **0.0745** | 0.1810 | 85% vs. 76% top-1 agreement (`13/13` windows) |
| `Qwen/Qwen3-4B` | `q3_k_m` | **0.066** | 0.083 | Improved on `11/11` windows |
| `Qwen/Qwen3-4B` | `q4_k_m` | **0.022** | 0.026 | Improved on `11/11` windows |
| `meta-llama/Llama-3.1-8B-Instruct` | `q3_k_m` | **0.04692** | 0.05102 | `11/11` windows (`t = -10.856`, `p = 7.45e-7`); `192 B` size-estimate error; `+13.9 s` (`+2.0%`) host overhead |

On `Llama-3.1-8B-Instruct`, `--allocation` reapply matched the original GGUF byte-for-byte (`SHA256` and KLD identical), and `--max-kld 0.05` found a `4.575 GiB` model measuring `0.01474` mean KLD.

---

## 2. Pure-GGUF Structural Compression (`actuator compress`)

Three structural transforms operate directly on GGUF files using pure binary streaming with **zero PyTorch and zero `llm-compressor` requirement**:

### Uniform MoE Expert Pruning (`prune-gguf`)

Physically removes the lowest-importance routed experts uniformly across layers on an unquantized 16-bit MoE GGUF so stock `llama.cpp` and Ollama load the smaller model unchanged, and automatically subsets any companion `--imatrix` file for aligned downstream quantization:

```bash
actuator compress prune-gguf model-f16.gguf \
  --experts 28 \
  --imatrix imatrix.gguf \
  --max-kld 0.05 \
  --out runs/moe-pruned
```

You can also run MoE pruning directly inside `actuator export --gguf --prune-experts K`.

### Wanda MLP Width Slicing (`slice-mlp`)

Prunes low-importance MLP hidden neurons on an unquantized 16-bit dense GGUF using Wanda activation-weighted ranking:

```bash
actuator compress slice-mlp model-f16.gguf \
  --width 2944 \
  --imatrix imatrix.gguf \
  --max-kld 0.05 \
  --out runs/dense-sliced
```

- **Importance matrix required by default:** `--imatrix` is required unless you explicitly pass `--allow-unverified` (weight-magnitude slicing alone can wreck a model).
- **Stock-safe architecture guard:** Non-uniform per-layer widths are allowed directly on stock array-FFN architectures (`llama`, `llama4`, `deci`, `gemma3n`, `hunyuan_dense`); architectures that need a patched runtime are refused unless `--allow-custom-runtime` is set.

### Rule-P BPE Vocabulary Trimming (`trim-vocab`)

Shrinks embedding and output tables on an **already-quantized GGUF** by retaining protected special/chat/tool/reasoning/byte tokens plus top frequency-ranked BPE merges (closed under merge parents) and copying kept quantized weight rows **byte-for-byte with zero requantization**:

```bash
actuator compress trim-vocab model-q4.gguf \
  --vocab 32768 \
  --data domain-corpus.jsonl \
  --out runs/domain-trimmed
```

> **Important honesty note — vocabulary trimming is NOT lossless:** Copying kept weight rows is byte-exact for kept tokens, **but dropped tokens are permanently removed from the vocabulary and cannot be generated as single tokens on off-domain text** (unseen prompts fall back to subwords or bytes). When judging a vocabulary-trimmed export, `quantized.json` records `vocab_trim` dropped token counts, unseen token coverage and token inflation measured via `llama-tokenize`, and tags `kld_scope: "reduced_vocabulary_only"` so reduced-vocabulary KLD is never mistaken for full-vocabulary fidelity. In Actuator Studio, vocabulary trimming is locked off by default behind **Settings › For Experts → Allow Vocabulary Trimming**.

### Mandatory Structural KLD Quality Gate

A pruned or sliced GGUF file is always syntactically valid even if the cut destroyed the model. By default, `prune-gguf` and `slice-mlp` automatically score the cut file against the unpruned 16-bit source with `llama-perplexity` on held-out text (`--judge-data FILE`, or Actuator's built-in general text):

- **`kld_mean <= --max-kld` (default `0.05`):** Classified `ok` and promoted (`exit 0`).
- **`--max-kld < kld_mean <= 0.5`:** Classified `damaged` and **refused** (`exit 2`, nothing promoted).
- **`kld_mean > 0.5`:** Classified `wrecked` and **refused** (`exit 2`, nothing promoted).
- Pass `--allow-unverified` only if you intentionally want to bypass the post-cut KLD gate.

On live GPU validation:
- `Qwen3-0.6B` `--slice-mlp` without `--imatrix` was refused (`exit 2`); slicing to width `2560` measured `KLD = 0.314` (`damaged`) and was refused (`exit 2`); slicing to width `2944` measured `KLD = 0.0466` (`ok`) and promoted (`exit 0`).
- `gpt-oss-20b` MoE pruning `32 → 24` without an imatrix measured `KLD = 0.869` (`wrecked`, `34.4%` top-1) and was refused (`exit 2`); `32 → 28` with an imatrix measured `KLD = 0.03945` (`ok`, `89.7%` top-1) and promoted cleanly (`exit 0`).
- `Llama-3.1-8B-Instruct` `--trim-vocab 32768` transparently logged `95,488 / 128,256` dropped tokens and `93.78%` unseen-corpus token coverage.

---

## 3. 16-Bit Pre-Quantization Transforms (`rotate` & `prune`)

For Hugging Face 16-bit checkpoints feeding vLLM, MLX, or GGUF, `actuator compress` also wraps `llm-compressor` transforms (requires the **vLLM Quantization** add-on or `--with-llmcompressor`):

```bash
# Offline SpinQuant orthogonal weight rotation (R1/R2) -> clean 16-bit HF checkpoint
actuator compress rotate Qwen/Qwen3-8B --rotations r1,r2 --out runs/qwen3-8b-rot

# One-shot REAP MoE expert pruning -> repacked native fused 16-bit MoE checkpoint
actuator compress prune ibm-granite/granite-3.1-1b-a400m-instruct \
  --method reap \
  --keep-ratio 0.75 \
  --calibration-data cal.jsonl \
  --calibration-mode assistant-dense \
  --out runs/granite-pruned
```

See [Export, Compress, Quantize & Transform](export.md) for full `--vllm` (`FP8_DYNAMIC`, `FP8_BLOCK`, `W4A16`, `NVFP4`, `MXFP4` with `AutoRound`, `GPTQ`, `AWQ`, `SpinQuant`, `SmoothQuant`, `QuIP`), `--mlx` (all 5 `mlx-lm` tools: `convert`, `dynamic-quant`, `gptq`, `dwq` with disk-cached teacher logits, `awq`), and `--torchao` options.

---

## 4. Recovery, Speculative Draft Heads, Quantization Search & QAT

### Training-Free EoRA Quality Recovery (`actuator compress recover`)

Fits a low-rank PEFT recovery adapter on a dense `compressed-tensors` (`--vllm`) checkpoint against its 16-bit reference using activation-weighted eigenspace projection — with no gradient training:

```bash
actuator compress recover runs/qwen3-8b-w4a16 \
  --against Qwen/Qwen3-8B \
  --method eora \
  --rank 64 \
  --tikhonov 1e-4 \
  --calibration-data cal.jsonl \
  --out runs/qwen3-8b-eora
```

Optional `--max-samples` (default `64`) and `--max-seq-len` (default `1024`) bound calibration passes. Strictly gated to dense `compressed-tensors` checkpoints paired with a 16-bit reference (refused pre-load on GGUF or MoE checkpoints).

### Speculative Draft-Head Training (`actuator compress draft-head`)

Trains an EAGLE-3 or MTP speculative decoding draft head against your final 16-bit target model using SpecForge in the isolated Linux CUDA `speculative` add-on environment:

```bash
actuator compress draft-head Qwen/Qwen3-8B \
  --method eagle3 \
  --data train.jsonl \
  --steps 200 \
  --out runs/qwen3-8b-eagle3
```

Pass `--method mtp` for multi-token prediction heads, `--epochs N` instead of `--steps N`, or `--gguf-out DIR` to convert supported EAGLE-3 architectures for `llama.cpp`. Always place `draft_head` after all weight-mutating stages (only `eval` may follow).

### Autonomous Quantization Search (`actuator compress search`)

Runs a multi-objective Optuna Pareto search over dynamic GGUF tiers, KV-cache quantization, and CPU-MoE offload under a strict VRAM and context budget, scoring candidates on disjoint `--eval-data`:

```bash
actuator compress search Qwen/Qwen3-8B \
  --target-vram 12GB \
  --context 32768 \
  --data cal.jsonl \
  --eval-data eval.jsonl \
  --trials 8 \
  --max-kld 0.05 \
  --out runs/qwen3-8b-search
```

### Native QAT, FP8 Training Speed & Self-Distillation (`actuator train`)

- **Quantization-Aware Training (`--qat-scheme` + `--qat-warmup-steps`):** Train 16-bit weights with fake quantization for `nvfp4`, `mxfp4`, `mxfp8` (Blackwell SM100+ microscaling), `ste-1.58`, `ste-2bit` (straight-through low-precision recovery QAT), or `int4` / `int8` / `fp8-fp8`. Pass `--qat-warmup-steps N` to run `N` full-precision optimizer steps before enabling fake quantization.
- **FP8 Training Speed (`--fp8-training tensorwise|rowwise`):** Accelerates linear layers on NVIDIA SM89+ GPUs using `torchao` FP8 compute (`tensorwise` for fastest throughput, `rowwise` for higher accuracy). Distinct from QAT and requires 16-bit base weights (cannot combine with `--qat-scheme` or 4-bit quantization).
- **Self-Distillation (`--goal distill --distill-teacher self`):** Distills from a frozen 16-bit copy of the base model itself, pairing cleanly with recovery QAT (`--qat-scheme ste-1.58` / `ste-2bit` / `nvfp4`).

### Composable Architecture Conversion (`kind: convert`)

Dense-to-hybrid Gated DeltaNet conversion (`actuator convert`) snaps directly into any linear `stages:` pipeline as `kind: convert` (emitting a 16-bit `Qwen3_5ForCausalLM` checkpoint with `model_type: qwen3_5_text` and running all three conversion checks before handing off downstream):

```yaml
name: convert-hybrid-gguf
model: Qwen/Qwen3-1.7B
stages:
  - kind: convert
    preset: standard
    full_attn_ratio: 0.25
  - kind: export
    runtime: gguf
    max_kld: 0.05
    context: 32768
    kv_quant: q8_0
    imatrix: true
    calibration_mode: assistant-dense
  - kind: eval
    eval: quantized,long-context
    runtime: gguf
    kv_quant: q8_0
    context: 32768
```

- **Pre-load input checks:** `convert` requires an unquantized 16-bit dense SwiGLU/SiLU Hugging Face transformer. Pre-quantized checkpoints, GGUF/MLX/vLLM/TorchAO artifacts, unmerged LoRA adapters (unless preceded by `merge`), MoE models, already-hybrid/SSM models, and non-SwiGLU activations are refused before any GPU spend.
- **Stage ordering:** `merge` and `surgery` may precede `convert`; `convert` must precede `rotate`, `prune`, `export`, `recover`, `draft_head`, `eval`, and `quant_search`. CUDA `train` (SFT/LoRA/DPO) may follow `convert`; Mac MLX training (`engine: mlx`) is refused on `qwen3_5_text`.
- **Apple Silicon MLX export compatibility:** Downstream `export` with `runtime: mlx` is compatible when `convert` produces a fixed full-attention interval (`full_attn_ratio: 0.25` or evenly spaced `full_attn_layers`), and is refused up front with a clear remedy when `full_attn_layers` is non-interval.
- **Checkpoints & resume:** If `convert` is interrupted mid-stage, `actuator resume` continues from the saved conversion checkpoint automatically; if conversion checks hold the model back, downstream export stages are blocked unless `--export-anyway` is passed.

---

## 5. Pre-Load Compatibility Checks & Catalog Recipes

Validate any standalone recipe, linear `stages:` pipeline, or transform chain before downloading or loading weights:

```bash
actuator validate my-pipeline.yaml --json
actuator run compress/local-agent-8gb --model Qwen/Qwen3-8B --data cal.jsonl --eval-data eval.jsonl --dry-run
```

In Python, call `actuator.check_compatibility(...)` on a list of block names, a recipe/pipeline dict, or `format="gguf"` export kwargs.

Eleven preconfigured compression recipes ship in `recipes/catalog/compress/` (part of the 77-recipe catalog across 10 categories; see also the [Two-Layer Company Brain guide](company-brain.md) for ACL-filtered workflow training):

| Recipe | Target | Summary |
| --- | --- | --- |
| `compress/local-agent-8gb` | 8 GB GPU / Mac / CPU | Dynamic GGUF (`8GB`, `8192` ctx, `q8_0` KV, `assistant-dense` imatrix) → Quantized Verdict |
| `compress/mac-apple-silicon-dwq` | Apple Silicon Mac | MLX `mixed_4_6` 4-bit DWQ (disk-cached teacher logits) → Native MLX Verdict |
| `compress/vllm-autoround-fp8` | 16–24 GB+ CUDA GPU | `llm-compressor` AutoRound `W4A16` (`assistant-dense`) → vLLM Verdict |
| `compress/moe-specialist-24gb` | 24 GB train → 4 GB serve | `OLMoE-1B-7B` QLoRA + KL/A-GEM → MoE pruning (`64→48`) → 4 GB Dynamic GGUF |
| `compress/domain-specialist-tiny` | 12–16 GB train → 4 GB serve | `Qwen3-4B` rsLoRA + KL/A-GEM → `kl-surrogate` 4 GB GGUF + Rule-P Vocab Trim |
| `compress/long-context-12gb` | 16–24 GB train → 12 GB serve | `Qwen3-8B` 8K QLoRA → 12 GB Dynamic GGUF budgeted for `32,768` ctx + `q8_0` KV |
| `compress/moe-long-context-12gb` | 24 GB+ prune → 12 GB serve | `Qwen3-30B-A3B` REAP 25% MoE prune → 12 GB Dynamic GGUF (`262K` ctx, `q4_0` KV, `cpu_moe: auto`) → Long-Context Verdict (`32K`) |
| `compress/blackwell-nvfp4-eagle3` | 24 GB+ Blackwell Linux CUDA | `Qwen3-8B` `NVFP4` QAT (`20`-step warmup) → vLLM `NVFP4` (`fp8` KV) → SpecForge EAGLE-3 Draft Head → vLLM Verdict |
| `compress/speculative-speedup` | 24 GB+ Linux CUDA | `Qwen3-8B` zero-quantization SpecForge EAGLE-3 Draft Head + SGLang/vLLM/`llama-server` launch commands |
| `compress/convert-hybrid-gguf` | 24 GB+ CUDA convert → 8 GB serve | `Qwen3-1.7B` Dense→Hybrid (`standard`, 4× smaller KV) → Dynamic GGUF (`max_kld: 0.05`, `32K` ctx, `q8_0` KV) → Long-Context Verdict |
| `compress/convert-hybrid-mlx` | Apple Silicon Mac (CUDA convert recommended) | `Qwen3-1.7B` Dense→Hybrid (`standard`, fixed interval) → Native 4-Bit Affine MLX → Native MLX Verdict |

---

## 6. Cross-Runtime Quantized Verdict

Score **any** quantized GGUF, vLLM (`compressed-tensors`), MLX, or `torchao` artifact against its 16-bit reference sequentially (the two models never coexist in VRAM or unified RAM). Combine `quantized` with `long-context` and/or `agent-env` to also measure KV-matched long-context passkey recall and paired agent-loop task accuracy:

```bash
actuator eval runs/qwen3-8b-12gb/model.gguf \
  --against Qwen/Qwen3-8B \
  --eval quantized,long-context,agent-env \
  --data eval.jsonl \
  --calibration-data cal.jsonl \
  --kv-quant q8_0 \
  --context 32768 \
  --long-context-lengths 4096,8192,16384,32768 \
  --agent-envs json-schema,format-follow \
  --out runs/qwen3-8b-12gb-verdict
```

The digest-sealed `quantized.json` reports `kld_mean` ± `kld_stderr`, `top_token_agreement`, greedy `divergence_at_32`, EOS/loop/tool-leak `sanity`, prompt/generation `tok/s`, `measured_on` hardware provenance, optional `long_context_recall` (up to `262144` tokens when `--context` allows, `--needles-per-length` default `3`), and optional `agent_verdict` (`--agent-envs`, `--max-agent-tasks`) — plus `vocab_trim` and `kld_scope` whenever vocabulary trimming was applied. See [Export, Compress, Quantize & Transform](export.md) and [Desktop App & Web UI](desktop.md#shrink-a-model) for CLI and Studio workflows.
