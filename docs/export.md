# Export, Compress, Quantize & Transform

Shrink, rotate, prune, merge, or export any trained run, local checkpoint, or Hugging Face model to **Ollama, LM Studio, llama.cpp, vLLM, Apple Silicon MLX, `torchao`, or Hugging Face Hub**. Pre-load compatibility checks run before downloading weights, and a **Cross-Runtime Quantized Verdict** scores compressed outputs against their 16-bit reference.

## 1. Open Dynamic GGUF & Ollama Export

`actuator export --gguf` supports explicit uniform quantization (`--quant`) and **Open Dynamic GGUF** allocation (`--target-vram` or `--max-kld`). Dynamic allocation combines convex rate-distortion water-filling (`n_weights * 4^-bpw`) with `llama.cpp` preset anchor comparison, shipping whichever scores closer to 16-bit on calibration text. Sensitive tensors (embeddings, output head, norms, MoE routers, shared experts, attention projections, and edge layers) stay protected above bulk projections. See [Modular Compression & Quantization](compress.md) for pure-GGUF structural transforms.

### Uniform GGUF & Ollama

```bash
actuator export runs/my-run \
  --gguf \
  --quant q8_0,q5_k_m,q4_k_m \
  --imatrix \
  --ollama my-model \
  --out runs/my-run-gguf

ollama run my-model:q4_k_m
```

### Dynamic GGUF Sized to VRAM, KV Cache, or Max KLD

```bash
# Fit model weights + 8192-token q8_0 KV cache into 8 GB VRAM
actuator export Qwen/Qwen3-8B \
  --gguf \
  --target-vram 8GB \
  --context 8192 \
  --kv-quant q8_0 \
  --imatrix \
  --calibration-mode assistant-dense \
  --calibration-data cal.jsonl \
  --eval-data eval.jsonl \
  --out runs/qwen3-8b-8gb

# Bracket-search dynamic tiers for the smallest model achieving mean KLD <= 0.05
actuator export runs/my-run \
  --gguf \
  --max-kld 0.05 \
  --imatrix \
  --out runs/my-run-kld05
```

- **Model sources:** Pass an Actuator run directory (LoRA runs merge `export-adapter` onto the base first), a local Hugging Face checkpoint or adapter folder, or a Hub ID (`owner/repo[@rev]`).
- **Dynamic GGUF flags (`--gguf`):**
  - `--target-vram SIZE` (e.g., `8GB`, `12GiB`): Solves water-filling allocation, compares against the matched-size `llama.cpp` preset anchor, and verifies with `llama-quantize --dry-run` that weights, KV cache, and runtime scratch fit. Cannot combine with `--quant`.
  - `--max-kld FLOAT`: Bracket-searches dynamic tiers in a few judge passes to pick the smallest tier meeting `kld_mean <= FLOAT`. Cannot combine with `--no-judge` or `--quant`.
  - `--alloc-mode {imatrix,kl-surrogate}`: Importance weighting via `llama-imatrix` (`imatrix`, default, capped at 32 chunks) or empirical KL-surrogate weighting (`kl-surrogate`).
  - `--allocation MASK.json`: Reapply a saved `allocation-mask.json` directly across fine-tunes of the same architecture.
  - `--context TOKENS` (default `4096`): Target context length for KV-cache budgeting and judging.
  - `--kv-quant DTYPE`: KV-cache quantization for `llama.cpp` (`f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`).
  - `--cpu-moe auto|N`: Offload routed MoE expert layers to host RAM (`auto` computes the minimum needed for `--target-vram`, or pass an integer `N`).
  - `--prune-experts INT`: Prune routed MoE experts uniformly to `INT` per layer before quantization, subsetting any companion imatrix and running the structural KLD gate (`--allow-unverified` bypasses the gate).
  - `--trim-vocab VAL`: Rule-P BPE vocabulary trimming (`auto` or integer) after quantization. Kept quantized rows are copied byte-for-byte with zero requantization, but dropped tokens cannot be generated on off-domain text. `quantized.json` records `vocab_trim` dropped counts, unseen token coverage and inflation via `llama-tokenize`, and `kld_scope: "reduced_vocabulary_only"`. In Actuator Studio, vocabulary trimming is off by default under **Settings > For Experts -> Allow Vocabulary Trimming**.
  - `--allow-custom-runtime`: Opt into structural transforms requiring a patched runtime.
  - `--no-nextn` / `--mtp`: Omit or include NextN/MTP layers where supported (`--mtp` passes `--nextn` to `llama-imatrix`).
- **Calibration modes (`--calibration-mode`):**
  - `full` *(default)*: Renders conversation, prompt-completion, preference, or text rows intact.
  - `assistant-dense`: Keeps multi-turn conversation structure while compacting long tool outputs and blending general anchors (`--calibration-mix`, default `0.3`).
  - `assistant-masked` (`--gguf` only): Collects importance statistics strictly over assistant tokens via PyTorch forward hooks and writes a standard `imatrix.gguf`.
  - `assistant-only` (`--gguf` only): Calibrates on assistant turns blended with general anchors (`--calibration-mix`, default `0.3`).
  - Pass `--calibration-data FILE` (JSONL, JSON, CSV, Parquet, or TXT) to calibrate an external model or override a run's training rows. Pass a disjoint `--eval-data FILE` for external-model judging or `--max-kld`.
- **Auto-judging and Modelfiles:** Exporting an Actuator run scores each GGUF against 16-bit by default and writes `quantized.json` (`--no-judge` skips scoring). A `Modelfile` is written beside every `.gguf`, and existing `--ollama` names are refused unless `--replace` is passed.
- **Tool downloads:** Pinned `llama.cpp` binaries download and verify automatically on Linux (x86_64 / arm64), Apple Silicon Macs, and Windows (x64 / arm64), serialized with OS file locks across parallel exports.

## 2. GPU Serving: vLLM (`llm-compressor`) & `torchao`

### vLLM (`--vllm SCHEME`)

`--vllm` runs `llm-compressor` (`0.15.x`, including `auto-round`) in an isolated environment beside Actuator. Install **vLLM Quantization** in Actuator Studio, or create an environment with `--with-llmcompressor`:

```bash
git clone https://github.com/IluvatarLabs/actuator && cd actuator && sh scripts/install.sh --source . --with-llmcompressor
source actuator-env/bin/activate

# FP8 dynamic quantization (Ada / Hopper / Blackwell GPUs)
actuator export runs/my-run --vllm FP8_DYNAMIC --out runs/my-run-fp8

# AutoRound 4-bit W4A16 with assistant-dense calibration
actuator export Qwen/Qwen3-8B \
  --vllm W4A16 \
  --algorithm autoround \
  --calibration-mode assistant-dense \
  --calibration-data cal.jsonl \
  --out runs/qwen3-8b-w4a16

# QuIP online Hadamard rotation + GPTQ W4A16 (default block size 128)
actuator export Qwen/Qwen3-8B \
  --vllm W4A16 \
  --pre-transform quip \
  --algorithm gptq \
  --calibration-data cal.jsonl \
  --out runs/qwen3-8b-quip-gptq

# FP8 block quantization with FP8 KV cache
actuator export runs/my-run --vllm FP8_BLOCK --kv-quant fp8 --out runs/my-run-fp8-kv
```

- **Supported schemes:** `FP8_DYNAMIC`, `FP8_BLOCK`, `FP8`, `W4A16`, `W4A16_ASYM`, `W4A16_SYM`, `W8A8`, `W4A4`, `NVFP4`, `MXFP4`, and other `llm-compressor` presets.
- **Verified modifier chains:** Combine `--pre-transform {none,spinquant,smoothquant,awq,quip}` with `--algorithm {rtn,gptq,autoround}`:
  - `none` + `rtn`, `gptq`, or `autoround`
  - `spinquant` + `rtn` (optional `--block-size INT`)
  - `smoothquant` + `rtn` (`W8A8`, `FP8`, `FP8_DYNAMIC`, `FP8_BLOCK`, `mxfp8`)
  - `awq` + `rtn` or `gptq`
  - `quip` + `gptq` (deterministic Hadamard rotation, default `--block-size 128`)
- **KV cache and MoE protection:** `--kv-quant fp8` is checked pre-load for separate `k_proj`/`v_proj` projections. MoE routers, gates, and `lm_head` stay protected.
- Serve directly with `vllm serve runs/my-run-fp8`.

### `torchao` (QAT & Weight-Only Quantization)

On Linux with an NVIDIA GPU:

```bash
actuator export runs/my-run --torchao int4 --out runs/my-run-torchao
```

Supported schemes: `int4`, `int8`, `fp8-fp8`, `nvfp4`, `mxfp4`, `mxfp8`, `cactus`. During training, `actuator train` supports `--qat-scheme nvfp4|mxfp4|mxfp8|ste-1.58|ste-2bit|int4|int8|fp8-fp8` with `--qat-warmup-steps N`, `--fp8-training tensorwise|rowwise` (SM89+ linear training-speed compute, distinct from QAT), and `--goal distill --distill-teacher self`. If a run trained with `training.qat_scheme`, `--torchao` reuses that scheme when omitted.

## 3. Apple Silicon MLX & LoRA Adapters

### MLX Compression (`mlx-lm`)

On Apple Silicon Macs, `--mlx` exposes all five `mlx-lm` compression tools with a 1 GiB Metal buffer cache cap:

```bash
# Mixed 4/6-bit affine conversion
actuator export runs/my-run --mlx --q-bits 4 --quant-predicate mixed_4_6 --out runs/my-run-mlx

# Microscaling mxfp4 (group size 32, 4-bit)
actuator export Qwen/Qwen3-4B --mlx --q-mode mxfp4 --out runs/qwen3-4b-mxfp4

# Sensitivity-guided dynamic quantization targeting 4.5 bits per weight
actuator export Qwen/Qwen3-4B --mlx --mlx-method dynamic-quant --target-bpw 4.5 --out runs/qwen3-4b-dq

# Distilled Weight Quantization (DWQ) with disk-cached teacher logits (enabled by default)
actuator export Qwen/Qwen3-4B \
  --mlx \
  --mlx-method dwq \
  --q-bits 4 \
  --quant-predicate mixed_4_6 \
  --calibration-data cal.jsonl \
  --out runs/qwen3-4b-dwq

# Hessian-aware GPTQ (2, 4, or 8-bit affine) or AWQ
actuator export Qwen/Qwen3-4B --mlx --mlx-method gptq --q-bits 4 --out runs/qwen3-4b-gptq
actuator export Qwen/Qwen3-4B --mlx --mlx-method awq --q-bits 4 --out runs/qwen3-4b-awq
```

- `--mlx-method`: `convert` *(default)*, `dynamic-quant`, `gptq`, `dwq`, `awq`.
- `--q-mode`: `affine` *(default; `--q-bits 2|3|4|5|6|8`)*, `mxfp4` *(group 32, 4-bit)*, `nvfp4` *(group 16, 4-bit)*, `mxfp8` *(group 32, 8-bit)*.
- `--quant-predicate` (`affine` mode): `mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6`.
- `--dwq-cache-targets` *(default on; `--no-dwq-cache-targets` to disable)*: Caches teacher logits to disk first, then distills a pre-quantized student so both models never coexist in RAM.
- **Converted hybrid models (`qwen3_5_text`):** `--mlx` exports fixed-interval converted hybrids (such as `--full-attn-ratio 0.25`, where every `k`-th layer keeps full attention). Custom non-interval `--full-attn-layers` layouts are refused up front because `mlx-lm` uses `full_attention_interval`; export those with `--gguf` or `--vllm`.

### LoRA Adapters & Merged 16-Bit Checkpoints

On NVIDIA GPUs, Actuator saves the compact LoRA adapter at the end of training. On Macs, the MLX engine merges its adapter into the saved checkpoint. Export either form anytime:

```bash
# Export standalone PEFT adapter or merged 16-bit weights
actuator export runs/my-run --adapter --out runs/my-run-adapter
actuator export runs/my-run --merged --out runs/my-run-merged

# Or save merged 16-bit weights directly at training time
actuator train my-data.jsonl --model Qwen/Qwen3-4B --export merged
```

## 4. Standalone Structural & Pre-Quantization Transforms (`actuator compress`)

`actuator compress` exposes 16-bit Hugging Face transforms (`rotate`, `prune`, requiring `--with-llmcompressor`), zero-PyTorch pure-GGUF structural transforms (`prune-gguf`, `slice-mlp`, `trim-vocab`), training-free EoRA recovery (`recover`), SpecForge speculative draft-head training (`draft-head`), and Optuna Pareto quantization search (`search`). See [Modular Compression & Quantization](compress.md) for full details.

### Offline Weight Rotation (`rotate`)

Applies orthogonal SpinQuant `R1`/`R2` rotations to a 16-bit Hugging Face model and writes a 16-bit checkpoint ready for PTQ:

```bash
actuator compress rotate Qwen/Qwen3-8B \
  --rotations r1,r2 \
  --out runs/qwen3-8b-rotated
```

Optional `--block-size INT` sets the Hadamard block size (default `auto`). Rotation unties tied word embeddings and invalidates unmerged LoRA adapters, so merge adapters before rotating and rotate before PTQ.

### Structural MoE Expert Pruning (`prune`)

Applies one-shot REAP expert pruning to a 16-bit MoE checkpoint and repacks experts into the model's native fused layout for `transformers` and `vLLM`:

```bash
actuator compress prune ibm-granite/granite-3.1-1b-a400m-instruct \
  --method reap \
  --keep-ratio 0.75 \
  --calibration-data cal.jsonl \
  --calibration-mode assistant-dense \
  --out runs/granite-pruned
```

### Pure-GGUF Structural Transforms (`prune-gguf`, `slice-mlp`, `trim-vocab`)

Run directly on GGUF files with no PyTorch or `llm-compressor`. `prune-gguf` and `slice-mlp` run a mandatory post-cut KLD gate (`--max-kld 0.05`, wreck threshold `0.5`, `--judge-data FILE`, exit `2` on failure; `--allow-unverified` bypasses the gate):

```bash
# Uniform MoE expert pruning on a 16-bit GGUF (+ imatrix subsetting)
actuator compress prune-gguf model-f16.gguf --experts 28 --imatrix imatrix.gguf --out runs/moe-pruned

# Wanda MLP width slicing on a 16-bit dense GGUF (requires --imatrix unless --allow-unverified)
actuator compress slice-mlp model-f16.gguf --width 2944 --imatrix imatrix.gguf --out runs/dense-sliced

# Rule-P BPE vocabulary trimming on a quantized GGUF (dropped tokens are not lossless)
actuator compress trim-vocab model-q4.gguf --vocab 32768 --data domain.jsonl --out runs/domain-trimmed
```

### EoRA Recovery (`recover`)

```bash
# Training-free EoRA recovery LoRA adapter on a dense vLLM compressed-tensors checkpoint
actuator compress recover runs/qwen3-8b-w4a16 --against Qwen/Qwen3-8B --rank 64 --calibration-data cal.jsonl --out runs/qwen3-8b-eora
```

## 5. Cross-Runtime Quantized Verdict (`actuator eval --eval quantized`)

Compare any quantized artifact (`.gguf`, MLX folder, vLLM `compressed-tensors` checkpoint, or `torchao` checkpoint) against its 16-bit reference, including external models Actuator did not train:

```bash
actuator eval runs/qwen3-8b-8gb/model.gguf \
  --against Qwen/Qwen3-8B \
  --eval quantized,long-context,agent-env \
  --data eval.jsonl \
  --calibration-data cal.jsonl \
  --kv-quant q8_0 \
  --context 32768 \
  --long-context-lengths 4096,8192,16384,32768 \
  --agent-envs json-schema,format-follow \
  --out runs/qwen3-8b-8gb-verdict
```

- **Auto-detects runtime (`--runtime auto|gguf|vllm|torchao|mlx`):** Evaluates 16-bit reference and quantized weights sequentially so they never coexist in memory, writing digest-sealed `quantized.json`.
- **Metrics reported:**
  - Short-window mean KL divergence (`kld_mean` +/- `kld_stderr`, capped at `2048` tokens) and next-token agreement (`top_token_agreement`).
  - Greedy rollout agreement (`divergence_at_32` over `--rollout-tokens 32`, `--max-rollout-prompts 16`) and EOS/loop/tool-leak `sanity`.
  - Prompt and generation throughput (`tok/s`) with `measured_on` hardware provenance.
  - With `long-context`: KV-matched passkey recall across `--long-context-lengths` (default `4096,8192,16384,32768`, up to `262144` when `--context` allows; `--needles-per-length`, default `3`).
  - With `agent-env`: Paired verifier-environment accuracy across `--agent-envs` (default `json-schema,format-follow`, plus `python-exec`; optional `--max-agent-tasks`).
  - On vocabulary-trimmed GGUFs: `vocab_trim` dropped counts, unseen token coverage and inflation via `llama-tokenize`, and `kld_scope: "reduced_vocabulary_only"`.
- **Separation and gates:** Passing `--calibration-data` refuses any overlap with `--data`. Pass `--strict-gate` to exit `2` on rollout sanity failures, or `--json` for machine output. If `--against` points to a LoRA run directory, Actuator merges its adapter into a temporary folder automatically.

### Pre-Load Compatibility Checks

`actuator export`, `actuator compress`, `actuator eval --eval quantized`, `actuator validate`, and `actuator run --dry-run` check hardware, runtime KV-cache support, architecture traits, and stage ordering before downloading weights. Unsupported pairings fail up front with a concrete fix; hardware caveats (such as serving `NVFP4` below `SM100`) print pre-run warnings.

## 6. Push to Hugging Face Hub

Log in once with `hf auth login`, then upload your model (private by default) with a generated model card containing your recipe and Verdict summary:

```bash
actuator push runs/my-run --repo your-username/my-model
# Add --public to publish publicly
```

## 7. Model Merging (`actuator merge`)

Actuator runs your `mergekit` YAML unchanged, writes the merged checkpoint to `DIR/model`, and scores the merge against every input parent model (on `format-invariants` by default, or on `--data`):

```bash
pip install "actuator-train[merge]"

# Export a trained LoRA run to merged weights first; edit YAML paths to match yours
actuator export runs/qwen3-8b-lora --merged --out runs/qwen3-8b-lora/merged

actuator merge examples/merge/merge-slerp-qwen3-8b.yaml \
  --out runs/my-slerp-merge \
  --data my-eval.jsonl

actuator explain runs/my-slerp-merge/against-1 --plain
```

Starter SLERP and TIES configs live in [examples/merge/](../examples/README.md#merge-configurations-examplesmerge).

## 8. Remove Refusals (`actuator abliterate`)

Remove over-refusals with `heretic` and get a side-by-side Verdict showing refusal-rate drop, KL divergence from the original model, and whether format-following or `--data` task accuracy degraded.

`actuator abliterate` runs `heretic` in a separate environment beside Actuator. In Actuator Studio, Refusal Removal is locked off by default under **Settings > For Experts -> Allow Refusal Removal** (CLI invocation stays directly available):

```bash
git clone https://github.com/IluvatarLabs/actuator && cd actuator && sh scripts/install.sh --source . --with-heretic
source actuator-env/bin/activate

actuator abliterate Qwen/Qwen3-8B --out runs/qwen3-8b-abliterated --data my-eval.jsonl
actuator explain runs/qwen3-8b-abliterated/against-1 --plain
```

## 9. Convert a Model for Long Context (`actuator convert`)

Dense transformers grow their KV cache linearly with conversation length. `actuator convert` replaces most attention layers with fixed-state linear-attention layers, cutting KV-cache memory roughly 4x under the default 3:1 layout (keeping every fourth layer as full attention). The output is a standard `Qwen3_5ForCausalLM` checkpoint loadable by `transformers`, `vLLM`, `llama.cpp`, and (for fixed-interval layouts) Apple Silicon `mlx-lm`.

Conversion follows published methods: attention alignment and distillation with 10% chat data from [RADLADS](https://arxiv.org/abs/2505.03005), frozen attention layers and embeddings from [GenDistill](https://arxiv.org/abs/2603.26556) and ["Stuck on A"](https://arxiv.org/abs/2608.02689), plus GenDistill's closing chat stage on `--preset thorough`.

Two token budgets are built in:

- **`--preset standard` *(default)*:** 700M tokens in two stages (100M at 512 tokens, then 600M at 4,096 tokens).
- **`--preset thorough`:** Same two stages, plus 500M tokens of chat practice (1.2B total).

### Requirements

- **Linux with an NVIDIA GPU** and `pip install "actuator-train[cuda]"`. CPU or Mac runs fall back to plain PyTorch and are far too slow for full budgets (suitable only for small tests).
- **VRAM for two models plus optimizer state:** Actuator checks free VRAM before downloading weights and refuses if the plan will not fit. As a rough guide, `Qwen3-0.6B` fits on a 24 GB card (~18 GiB), while `Qwen3-1.7B` needs ~42 GiB free under default settings.
- **Unquantized dense weights (16-bit or 32-bit):** Quantized checkpoints, MoE models, and existing hybrid/SSM models are refused up front.

### Three Export Checks

Before anything is exported, Actuator checks the converted model against its original:

1. **Chat parity:** 64 held-back conversations across each chat template thinking mode. Held back if half or more first reply tokens differ in any mode, or if repetition, empty output, or runaway generation worsens.
2. **Long-context passkey recall:** Hidden numbers at every doubling from 2,048 tokens up to context (max 32,768), five needles per length across three depths. Held back if recall drops more than 15% below the original, if a length cannot be measured, or if neither model finds any needle.
3. **Paired Verdict:** Judges the converted model against its original (plus `--data` if provided) and holds back regressions.

If any check fails, the command exits with code `2`, keeps the checkpoint in `DIR/model` and reports in `DIR`, and exports nothing. Unmeasured memory fields report `null`, never `0`.

### Pause, Resume & Run

Conversion checkpoints every 30 minutes and after each stage. Press `Ctrl-C` once to finish the current step, save, and exit; re-run the same command (or pass `--resume` to require an existing checkpoint) to continue. **Pause** and **Resume** in Studio work the same way.

```bash
# Inspect plan and VRAM fit without loading weights
actuator convert Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-long --dry-run

# Convert and run all three export checks
actuator convert Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-long

# Include your own examples in the Verdict
actuator convert Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-long --data my-eval.jsonl

# Chat with the converted model
actuator chat runs/qwen3-1.7b-long/model
```

### Exporting & Composing Converted Models

Once checks pass, train (on CUDA via `engine: actuator` or `trl`), quantize, or export the converted checkpoint:

```bash
# Export to GGUF (add --ollama <name> to register in Ollama)
actuator export runs/qwen3-1.7b-long/model --gguf --out runs/qwen3-1.7b-long/gguf

# Export a fixed-interval hybrid to Apple Silicon 4-bit MLX
actuator export runs/qwen3-1.7b-long/model --mlx --q-bits 4 --out runs/qwen3-1.7b-long/mlx
```

- **Apple Silicon MLX:** `--mlx` requires full-attention layers on a fixed interval (`(layer + 1) % k == 0`, including default `--full-attn-ratio 0.25`). Non-interval `--full-attn-layers` layouts must export via `--gguf` or `--vllm`. Mac MLX training (`--engine mlx`) does not yet support `qwen3_5_text` hybrids; run post-conversion training on CUDA.
- **Pipelines and Python SDK:** Use `kind: convert` in linear `stages:` pipelines (see `compress/convert-hybrid-gguf` and `compress/convert-hybrid-mlx` in [Modular Compression & Quantization](compress.md)) or call `actuator.convert(...)` in Python (see [Python SDK](python-sdk.md)).

### Optional `causal-conv1d` Kernel

Actuator bundles linear-attention kernels with `[cuda]`. Installing the optional `causal-conv1d` package accelerates the convolution step (~11-17% faster long-context reads and ~12-14% faster training steps), though it builds from source and needs a CUDA toolchain:

```bash
pip install causal-conv1d
```

## 10. Exporting After a Strict-Gate Block

Actuator's Ship-Gate is advisory by default (your model is always saved). If a `--strict-gate` run blocked export and you still want to inspect or ship the artifact, pass `--export-anyway`. Actuator writes `blocked-export.json` beside the exported files for provenance:

```bash
actuator export runs/my-run --export-anyway --gguf --out runs/debug-gguf
```
