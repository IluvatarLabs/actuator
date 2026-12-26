# Modular Compression & Quantization

Actuator exposes model compression as independent blocks you can run from the CLI, Python SDK, YAML pipelines, or Actuator Studio. Ready-to-run starter recipes live in [recipes/catalog/compress/](../recipes/catalog/README.md#modular-compression--quantization-compress).

Every compression command validates hardware, KV-cache support, architecture traits, and stage ordering before downloading or loading weights. Compressed outputs are scored against their 16-bit reference so quality loss stays visible.

## 1. Dynamic Mixed-Precision GGUF

`actuator export --gguf` combines convex rate-distortion water-filling (`n_weights * 4^-bpw`) with `llama.cpp` preset anchor comparison. It allocates per-tensor quantization types to fit a target memory or divergence budget.

- **Water-filling and anchor comparison:** Given `--target-vram` (accounting for `--context`, `--kv-quant` KV-cache memory, and runtime scratch), Actuator solves an importance-weighted per-tensor allocation (`--alloc-mode imatrix` or `--alloc-mode kl-surrogate`). It compares that plan against the matched-size `llama.cpp` preset anchor on calibration text and exports whichever scores closer to 16-bit.
- **Role protection and `ggml` alignment:** Sensitive tensors (embeddings, output head, norms, MoE routers, shared experts, attention projections, and edge layers) stay at higher precision than bulk MLP or routed-expert projections. Every override respects `ggml` block-width divisibility and passes through `--tensor-type-file`.
- **Portable allocation masks (`--allocation`):** Dynamic GGUF exports write `allocation-mask.json` beside the output. Pass `--allocation allocation-mask.json` to reapply the exact per-tensor plan to another fine-tune of the same architecture without re-running importance allocation.
- **Hybrid MoE RAM offload (`--cpu-moe`):** Offload routed MoE expert layers to host RAM. Use `--cpu-moe auto` to compute the minimum layers needed for `--target-vram`, or pass an integer `N`.
- **Calibration modes (`--calibration-mode`):** `full` *(default)*, `assistant-dense` (compacts long tool outputs and blends general anchors), `assistant-masked` (PyTorch forward hooks over assistant tokens only), and `assistant-only` (assistant turns blended with general anchors via `--calibration-mix`, default `0.3`). Imatrix chunking is bounded (`--chunks 32`), and parallel tool installs serialize via OS file locks.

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

# Bracket-search for the smallest dynamic GGUF achieving mean KLD <= 0.05
actuator export runs/my-run \
  --gguf \
  --max-kld 0.05 \
  --imatrix \
  --out runs/my-run-kld05
```

## 2. Pure-GGUF Structural Compression (`actuator compress`)

Three structural transforms operate directly on GGUF files using binary streaming. They require no PyTorch and no `llm-compressor`.

### Uniform MoE Expert Pruning (`prune-gguf`)

Removes the lowest-importance routed experts uniformly across layers on an unquantized 16-bit MoE GGUF. Stock `llama.cpp` and Ollama load the pruned file unchanged, and any companion `--imatrix` file is subsetted automatically for downstream quantization.

```bash
actuator compress prune-gguf model-f16.gguf \
  --experts 28 \
  --imatrix imatrix.gguf \
  --max-kld 0.05 \
  --out runs/moe-pruned
```

You can also run MoE pruning directly during export with `actuator export --gguf --prune-experts K`.

### Wanda MLP Width Slicing (`slice-mlp`)

Prunes low-importance MLP hidden neurons on an unquantized 16-bit dense GGUF using Wanda activation-weighted ranking:

```bash
actuator compress slice-mlp model-f16.gguf \
  --width 2944 \
  --imatrix imatrix.gguf \
  --max-kld 0.05 \
  --out runs/dense-sliced
```

- **Importance matrix required by default:** `--imatrix` is required unless you pass `--allow-unverified`, since weight-magnitude slicing alone can severely degrade a model.
- **Stock-safe architecture guard:** Non-uniform per-layer widths are allowed on stock array-FFN architectures (`llama`, `llama4`, `deci`, `gemma3n`, `hunyuan_dense`). Architectures requiring a patched runtime are refused unless `--allow-custom-runtime` is set.

### Rule-P BPE Vocabulary Trimming (`trim-vocab`)

Shrinks embedding and output tables on an already-quantized GGUF. It keeps protected special, chat, tool, reasoning, and byte tokens plus top frequency-ranked BPE merges (closed under merge parents), copying kept quantized weight rows byte-for-byte with zero requantization:

```bash
actuator compress trim-vocab model-q4.gguf \
  --vocab 32768 \
  --data domain-corpus.jsonl \
  --out runs/domain-trimmed
```

> **Vocabulary trimming is not lossless:** Kept weight rows are byte-exact, but dropped tokens are permanently removed and cannot be generated as single tokens on off-domain text (unseen prompts fall back to subwords or bytes). When judging a trimmed export, `quantized.json` records `vocab_trim` dropped token counts, unseen token coverage and token inflation via `llama-tokenize`, and `kld_scope: "reduced_vocabulary_only"`. In Actuator Studio, vocabulary trimming is off by default under **Settings > For Experts -> Allow Vocabulary Trimming**.

### Mandatory Structural KLD Quality Gate

A pruned or sliced GGUF is always syntactically valid even when the cut destroys model quality. By default, `prune-gguf` and `slice-mlp` score the cut file against the unpruned 16-bit source with `llama-perplexity` on held-out text (`--judge-data FILE`, or built-in general text):

- **`kld_mean <= --max-kld` (default `0.05`):** Classified `ok` and promoted (`exit 0`).
- **`--max-kld < kld_mean <= 0.5`:** Classified `damaged` and refused (`exit 2`, nothing promoted).
- **`kld_mean > 0.5`:** Classified `wrecked` and refused (`exit 2`, nothing promoted).
- Pass `--allow-unverified` only to bypass the post-cut KLD gate intentionally.

## 3. 16-Bit Pre-Quantization Transforms (`rotate` & `prune`)

For Hugging Face 16-bit checkpoints feeding vLLM, MLX, or GGUF, `actuator compress` wraps `llm-compressor` transforms. These require the **vLLM Quantization** add-on or `--with-llmcompressor`.

```bash
# Offline SpinQuant orthogonal weight rotation (R1/R2) -> 16-bit HF checkpoint
actuator compress rotate Qwen/Qwen3-8B --rotations r1,r2 --out runs/qwen3-8b-rot

# One-shot REAP MoE expert pruning -> repacked native fused 16-bit MoE checkpoint
actuator compress prune ibm-granite/granite-3.1-1b-a400m-instruct \
  --method reap \
  --keep-ratio 0.75 \
  --calibration-data cal.jsonl \
  --calibration-mode assistant-dense \
  --out runs/granite-pruned
```

See [Export, Compress, Quantize & Transform](export.md) for full `--vllm` (`FP8_DYNAMIC`, `FP8_BLOCK`, `W4A16`, `NVFP4`, `MXFP4` with `AutoRound`, `GPTQ`, `AWQ`, `SpinQuant`, `SmoothQuant`, `QuIP`), `--mlx` (`convert`, `dynamic-quant`, `gptq`, `dwq`, `awq`), and `--torchao` options.

## 4. Recovery, QAT, FP8 Training & Architecture Conversion

### Training-Free EoRA Recovery (`actuator compress recover`)

Fits a low-rank PEFT recovery adapter on a dense `compressed-tensors` (`--vllm`) checkpoint against its 16-bit reference using activation-weighted eigenspace projection, without gradient training:

```bash
actuator compress recover runs/qwen3-8b-w4a16 \
  --against Qwen/Qwen3-8B \
  --method eora \
  --rank 64 \
  --tikhonov 1e-4 \
  --calibration-data cal.jsonl \
  --out runs/qwen3-8b-eora
```

Optional `--max-samples` (default `64`) and `--max-seq-len` (default `1024`) bound calibration passes. EoRA supports dense `compressed-tensors` checkpoints paired with a 16-bit reference and refuses GGUF or MoE checkpoints before loading weights.

### Native QAT, FP8 Training & Self-Distillation (`actuator train`)

- **Quantization-Aware Training (`--qat-scheme` + `--qat-warmup-steps`):** Train 16-bit weights with fake quantization for `nvfp4`, `mxfp4`, `mxfp8` (Blackwell SM100+ microscaling), `ste-1.58`, `ste-2bit`, `int4`, `int8`, or `fp8-fp8`. Pass `--qat-warmup-steps N` to run `N` full-precision steps before enabling fake quantization.
- **FP8 Training (`--fp8-training tensorwise|rowwise`):** Accelerates linear layers on NVIDIA SM89+ GPUs using `torchao` FP8 compute (`tensorwise` for throughput, `rowwise` for accuracy). Requires 16-bit base weights and cannot combine with `--qat-scheme` or 4-bit quantization.
- **Self-Distillation (`--goal distill --distill-teacher self`):** Distills from a frozen 16-bit copy of the base model itself, pairing well with recovery QAT (`--qat-scheme ste-1.58`, `ste-2bit`, or `nvfp4`).

### Composable Architecture Conversion (`kind: convert`)

Dense-to-hybrid Gated DeltaNet conversion (`actuator convert`) plugs into any linear `stages:` pipeline as `kind: convert`. It emits a 16-bit `Qwen3_5ForCausalLM` checkpoint (`model_type: qwen3_5_text`) and runs all three conversion checks before passing downstream:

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

`calibration_mode: assistant-dense` reads examples to see which weights matter, and the last step judges the result on others, so give both files:

```bash
actuator run convert-hybrid-gguf.yaml --data cal.jsonl --eval-data eval.jsonl --out runs/hybrid-gguf
```

- **Pre-load input checks:** `convert` requires an unquantized 16-bit dense SwiGLU/SiLU Hugging Face transformer. Pre-quantized checkpoints, GGUF/MLX/vLLM/TorchAO artifacts, unmerged LoRA adapters (unless preceded by `merge`), MoE models, existing hybrid/SSM models, and non-SwiGLU activations are refused before any GPU spend.
- **Stage ordering:** `merge` and `surgery` may precede `convert`. `convert` must precede `rotate`, `prune`, `export`, `recover`, and `eval`. CUDA `train` (SFT/LoRA/DPO) may follow `convert`; Mac MLX training (`engine: mlx`) is refused on `qwen3_5_text`.
- **Apple Silicon MLX export:** Downstream `export` with `runtime: mlx` works when `convert` uses a fixed full-attention interval (`full_attn_ratio: 0.25` or evenly spaced `full_attn_layers`). Non-interval `full_attn_layers` layouts are refused up front.
- **Checkpoints and resume:** If interrupted mid-stage, `actuator resume` continues from the saved checkpoint. If conversion checks hold the model back, downstream export stages stop unless `--export-anyway` is passed.

## 5. Pre-Load Compatibility Checks & Catalog Recipes

Validate any standalone recipe, linear `stages:` pipeline, or transform chain before downloading or loading weights:

```bash
actuator validate my-pipeline.yaml --json
actuator run compress/local-agent-8gb --model Qwen/Qwen3-8B --data cal.jsonl --eval-data eval.jsonl --dry-run
```

In Python, call `actuator.check_compatibility(...)` on a list of block names, a recipe/pipeline dict, or `format="gguf"` export kwargs.

Preconfigured compression recipes in `recipes/catalog/compress/` (see also the [Two-Layer Company Brain guide](company-brain.md) for ACL-filtered workflow training):

| Recipe | Target | Summary |
| --- | --- | --- |
| `compress/local-agent-8gb` | 8 GB GPU / Mac / CPU | Dynamic GGUF (`8GB`, `8192` ctx, `q8_0` KV, `assistant-dense` imatrix) -> Quantized Verdict |
| `compress/mac-apple-silicon-dwq` | Apple Silicon Mac | MLX `mixed_4_6` 4-bit DWQ (disk-cached teacher logits) -> Native MLX Verdict |
| `compress/vllm-autoround-fp8` | 16-24 GB+ CUDA GPU | `llm-compressor` AutoRound `W4A16` (`assistant-dense`) -> vLLM Verdict |
| `compress/moe-specialist-24gb` | 24 GB train -> 4 GB serve | `OLMoE-1B-7B` QLoRA + KL/A-GEM -> MoE pruning (`64->48`) -> 4 GB Dynamic GGUF |
| `compress/domain-specialist-tiny` | 12-16 GB train -> 4 GB serve | `Qwen3-4B` rsLoRA + KL/A-GEM -> `kl-surrogate` 4 GB GGUF + Rule-P Vocab Trim |
| `compress/long-context-12gb` | 16-24 GB train -> 12 GB serve | `Qwen3-8B` 8K QLoRA -> 12 GB Dynamic GGUF budgeted for `32,768` ctx + `q8_0` KV |
| `compress/moe-long-context-12gb` | 24 GB+ prune -> 12 GB serve | `Qwen3-30B-A3B` REAP 25% MoE prune -> 12 GB Dynamic GGUF (`262K` ctx, `q4_0` KV, `cpu_moe: auto`) -> Long-Context Verdict (`32K`) |
| `compress/blackwell-nvfp4-qat` | 24 GB+ Blackwell Linux CUDA | `Qwen3-8B` `NVFP4` QAT (`20`-step warmup) -> vLLM `NVFP4` (`fp8` KV) -> vLLM Verdict |
| `compress/convert-hybrid-gguf` | 24 GB+ CUDA convert -> 8 GB serve | `Qwen3-1.7B` Dense->Hybrid (`standard`, 4x smaller KV) -> Dynamic GGUF (`max_kld: 0.05`, `32K` ctx, `q8_0` KV) -> Long-Context Verdict |
| `compress/convert-hybrid-mlx` | Apple Silicon Mac (CUDA convert recommended) | `Qwen3-1.7B` Dense->Hybrid (`standard`, fixed interval) -> Native 4-Bit Affine MLX -> Native MLX Verdict |
| `compress/vocab-trim-gemma4-gguf` | 8 GB GPU / Mac / CPU | `google/gemma-4-E2B-it` quantized GGUF + zero-requantization multi-format vocab trim (Rule-P/L/U + `llama-tokenize` parity) -> Quantized Verdict |

## 6. Cross-Runtime Quantized Verdict

Score any quantized GGUF, vLLM (`compressed-tensors`), MLX, or `torchao` artifact against its 16-bit reference sequentially. The two models never coexist in VRAM or unified RAM. Combine `quantized` with `long-context` or `agent-env` to measure KV-matched long-context passkey recall and paired agent-loop accuracy:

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

The digest-sealed `quantized.json` reports:

- `kld_mean` +/- `kld_stderr`, `top_token_agreement`, greedy `divergence_at_32`, and EOS/loop/tool-leak `sanity`.
- Prompt and generation `tok/s` with `measured_on` hardware provenance.
- Optional `long_context_recall` (up to `262144` tokens when `--context` allows; `--needles-per-length` defaults to `3`).
- Optional `agent_verdict` (`--agent-envs`, `--max-agent-tasks`).
- `vocab_trim` and `kld_scope` when vocabulary trimming was applied.

See [Export, Compress, Quantize & Transform](export.md) and [Desktop App & Web UI](desktop.md#shrink-a-model) for CLI and Studio workflows.
