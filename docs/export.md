# Export, Compress, Quantize & Transform

Shrink, rotate, prune, merge, or export any trained run, local checkpoint, or Hugging Face Hub model to **Ollama, LM Studio, llama.cpp, vLLM, Apple Silicon MLX, `torchao`, or Hugging Face Hub** — with automatic pre-load compatibility checks and a **Cross-Runtime Quantized Verdict** showing how close the compressed model stays to 16-bit.

---

## 1. Open Dynamic GGUF & Ollama Export

`actuator export --gguf` supports both explicit uniform quantization (`--quant`) and **Open Dynamic GGUF** allocation (`--target-vram` or `--max-kld`), which combines convex rate-distortion water-filling (`n_weights * 4^-bpw`) with `llama.cpp` preset anchor comparison — shipping whichever measures closer on calibration text — while protecting sensitive layers (embeddings, output head, norms, MoE routers, shared experts, attention projections, edge layers) above bulk projections. See [Modular Compression & Quantization](compress.md) for measured matched-size KLD comparisons and pure-GGUF structural transforms.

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

# Or bracket-search dynamic tiers for the smallest model achieving mean KLD <= 0.05
actuator export runs/my-run \
  --gguf \
  --max-kld 0.05 \
  --imatrix \
  --out runs/my-run-kld05
```

- **Any model source:** Pass an Actuator run directory (Actuator automatically merges a LoRA run's `export-adapter` onto its base first), a local Hugging Face checkpoint or adapter folder, or a Hugging Face Hub ID (`owner/repo[@rev]`).
- **Dynamic GGUF flags (`--gguf`):**
  - `--target-vram SIZE` (for example `8GB` or `12GiB`): solves a rate-distortion water-filling allocation and compares it against the matched-size `llama.cpp` preset anchor (shipping whichever measures closer), verified with `llama-quantize --dry-run` to fit GPU weights + KV cache + runtime buffer reserve. Cannot be combined with `--quant`.
  - `--max-kld FLOAT`: bracket-searches dynamic tiers in a few judge passes to pick the smallest tier meeting `kld_mean <= FLOAT`. Requires KLD judging (cannot be combined with `--no-judge` or `--quant`).
  - `--alloc-mode {imatrix,kl-surrogate}`: importance-weighted allocation using `llama-imatrix` (`imatrix`, default, capped at 32 chunks) or empirical KL-surrogate weighting (`kl-surrogate`).
  - `--allocation MASK.json`: reapply a previously saved portable `allocation-mask.json` directly (byte-exact plan reuse across fine-tunes of the same architecture).
  - `--context TOKENS` (default `4096`): target context length used for KV-cache budgeting and judging.
  - `--kv-quant DTYPE`: KV-cache quantization budgeted for `llama.cpp` (`f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`).
  - `--cpu-moe auto|N`: offload routed MoE expert layers to host RAM (`auto` computes the minimum layers needed to fit `--target-vram`, or pass a non-negative integer `N`).
  - `--prune-experts INT`: physically prune routed MoE experts uniformly to `INT` per layer before quantization, automatically subsetting the companion imatrix and gating the cut with the mandatory structural KLD judge (`--allow-unverified` skips the gate).
  - `--trim-vocab VAL`: Rule-P BPE vocabulary trimming (`auto` or positive integer) after quantization. Copies kept quantized rows byte-for-byte with zero requantization, **but dropped tokens cannot be generated on off-domain text** (not lossless); `quantized.json` records `vocab_trim` dropped counts, unseen token coverage/inflation via `llama-tokenize`, and `kld_scope: "reduced_vocabulary_only"`. In Actuator Studio, vocabulary trimming is locked off by default behind **Settings › For Experts → Allow Vocabulary Trimming**.
  - `--allow-custom-runtime`: opt into structural transforms requiring a non-stock runtime.
  - `--no-nextn` / `--mtp`: omit or include built-in NextN/MTP layers where supported by the converter (`--mtp` passes `--nextn` to `llama-imatrix`).
- **Calibration modes (`--calibration-mode`):**
  - `full` *(default)*: renders conversation, prompt-completion, preference, or text rows intact.
  - `assistant-dense`: keeps full multi-turn conversation structure intact while compacting long tool/function outputs and blending general-domain anchors (`--calibration-mix`, default `0.3`).
  - `assistant-masked` (`--gguf` only): accumulates importance statistics strictly over assistant response tokens via PyTorch forward hooks and writes a standard `imatrix.gguf`.
  - `assistant-only` (`--gguf` only): calibrates on assistant turns blended with general-domain anchors (`--calibration-mix`, default `0.3`).
  - Pass `--calibration-data FILE` (JSONL, JSON, CSV, Parquet, or TXT) when calibrating an external model or overriding a run's training rows; pass a strictly disjoint `--eval-data FILE` for external-model judging or `--max-kld`.
- **Auto-judged by default & Modelfiles included:** Exporting from an Actuator run automatically scores each GGUF against the 16-bit model and writes `quantized.json` beside the files (`--no-judge` skips scoring). Actuator writes a ready-to-use `Modelfile` beside every `.gguf` file and refuses an existing `--ollama` name unless `--replace` is given.
- **Tool downloads:** Actuator fetches and verifies pinned `llama.cpp` tools automatically on Linux (x86_64 / arm64), Apple Silicon Macs, and Windows (x64 / arm64), using cross-process OS file locks so parallel exports never race.

---

## 2. Production GPU Serving: vLLM (`llm-compressor`) & `torchao`

### vLLM (`--vllm SCHEME`)

`--vllm` runs `llm-compressor` (`0.15.x`, including `auto-round`) in an isolated environment beside Actuator so its pinned dependencies stay separate. Install **vLLM Quantization** from Actuator Studio, or create an environment with `--with-llmcompressor`:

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

# QuIP online Hadamard rotation + GPTQ W4A16 (default deterministic block size 128)
actuator export Qwen/Qwen3-8B \
  --vllm W4A16 \
  --pre-transform quip \
  --algorithm gptq \
  --calibration-data cal.jsonl \
  --out runs/qwen3-8b-quip-gptq

# FP8 block quantization with FP8 KV cache
actuator export runs/my-run --vllm FP8_BLOCK --kv-quant fp8 --out runs/my-run-fp8-kv
```

- **Supported schemes:** `FP8_DYNAMIC`, `FP8_BLOCK`, `FP8`, `W4A16`, `W4A16_ASYM`, `W4A16_SYM`, `W8A8`, `W4A4` (integer), `NVFP4`, `MXFP4`, and other `llm-compressor` presets.
- **Verified modifier chains:** Combine `--pre-transform {none,spinquant,smoothquant,awq,quip}` with `--algorithm {rtn,gptq,autoround}`:
  - `none` + `rtn`, `gptq`, or `autoround`
  - `spinquant` + `rtn` (optional `--block-size INT`)
  - `smoothquant` + `rtn` (`W8A8`, `FP8`, `FP8_DYNAMIC`, `FP8_BLOCK`, `mxfp8`)
  - `awq` + `rtn` or `gptq`
  - `quip` + `gptq` (deterministic Hadamard rotation, default `--block-size 128`)
- **KV cache & MoE protection:** `--kv-quant fp8` is validated pre-load for architectures with separate `k_proj`/`v_proj` projections, and MoE routers/gates plus `lm_head` are protected automatically.
- Serve immediately with `vllm serve runs/my-run-fp8`.

### `torchao` (QAT & Weight-Only Quantization)

On Linux with an NVIDIA GPU:

```bash
actuator export runs/my-run --torchao int4 --out runs/my-run-torchao
```

Supported schemes: `int4`, `int8`, `fp8-fp8`, `nvfp4`, `mxfp4`, `mxfp8`, `cactus`. During training, `actuator train` supports `--qat-scheme nvfp4|mxfp4|mxfp8|ste-1.58|ste-2bit` (plus `int4`, `int8`, `fp8-fp8`) with `--qat-warmup-steps N`, `--fp8-training tensorwise|rowwise` (SM89+ linear training-speed compute, distinct from QAT), and `--goal distill --distill-teacher self` for frozen 16-bit self-distillation. If a run trained with quantization-aware training (`training.qat_scheme`), `--torchao` reuses that scheme automatically when no scheme is named.

---

## 3. Apple Silicon MLX & LoRA Adapters

### MLX Compression (All 5 `mlx-lm` Tools)

On an Apple Silicon Mac, `--mlx` exposes all five `mlx-lm` compression tools with a bounded 1 GiB Metal buffer cache so large exports stay predictable in unified memory:

```bash
# Mixed 4/6-bit affine conversion
actuator export runs/my-run --mlx --q-bits 4 --quant-predicate mixed_4_6 --out runs/my-run-mlx

# Microscaling mxfp4 (fixed group size 32, 4-bit)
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

# Hessian-aware GPTQ (2, 4, or 8-bit affine) or AWQ (supported architectures)
actuator export Qwen/Qwen3-4B --mlx --mlx-method gptq --q-bits 4 --out runs/qwen3-4b-gptq
actuator export Qwen/Qwen3-4B --mlx --mlx-method awq --q-bits 4 --out runs/qwen3-4b-awq
```

- `--mlx-method`: `convert` *(default)*, `dynamic-quant`, `gptq`, `dwq`, `awq`.
- `--q-mode`: `affine` *(default; `--q-bits 2|3|4|5|6|8`)*, `mxfp4` *(group 32, 4-bit)*, `nvfp4` *(group 16, 4-bit)*, `mxfp8` *(group 32, 8-bit)*.
- `--quant-predicate` (`affine` mode): `mixed_2_6`, `mixed_3_4`, `mixed_3_6`, `mixed_4_6`.
- `--dwq-cache-targets` *(default on; `--no-dwq-cache-targets` to disable)*: caches teacher logits to disk in Pass 1 and distills a pre-quantized student in Pass 2 so the 16-bit teacher and student never coexist in RAM.
- **Converted hybrid models (`qwen3_5_text`):** `--mlx` natively exports fixed-interval converted hybrids (such as the default `--full-attn-ratio 0.25` 3:1 layout where every `k`-th layer keeps full attention). Custom non-interval `--full-attn-layers` layouts are refused up front because `mlx-lm` places full-attention layers strictly by `full_attention_interval`; export non-interval hybrids with `--gguf` or `--vllm` instead.

### Unmerged LoRA Adapter & Merged 16-Bit Checkpoint

On an NVIDIA GPU, Actuator saves the compact LoRA adapter at the end of training. (On a Mac, the MLX engine merges its adapter into the model it saves.) Export the standalone adapter or merge it into 16-bit weights anytime:

```bash
# Copy clean standalone PEFT adapter (or pass --merged for full 16-bit weights)
actuator export runs/my-run --adapter --out runs/my-run-adapter
actuator export runs/my-run --merged --out runs/my-run-merged

# Or save merged 16-bit weights directly at training time
actuator train my-data.jsonl --model Qwen/Qwen3-4B --export merged
```

---

## 4. Standalone Structural & Pre-Quantization Transforms (`actuator compress`)

`actuator compress` provides 16-bit Hugging Face transforms (`rotate`, `prune`, requiring the `vllm-export` / `--with-llmcompressor` environment), zero-PyTorch pure-GGUF binary structural transforms (`prune-gguf`, `slice-mlp`, `trim-vocab`), training-free EoRA quality recovery (`recover`), SpecForge speculative draft-head training (`draft-head`), and Optuna Pareto quantization search (`search`). See [Modular Compression & Quantization](compress.md) for full details and measured results.

### Offline Weight Rotation (`actuator compress rotate`)

Applies orthogonal SpinQuant `R1`/`R2` weight rotations to a 16-bit Hugging Face model and writes a clean 16-bit checkpoint ready for downstream quantization:

```bash
actuator compress rotate Qwen/Qwen3-8B \
  --rotations r1,r2 \
  --out runs/qwen3-8b-rotated
```

Optional `--block-size INT` sets the Hadamard block size (default `auto`). Rotation unties tied word embeddings and invalidates unmerged LoRA adapters, so always merge LoRA adapters first and run rotation before PTQ.

### Structural MoE Expert Pruning (`actuator compress prune`)

Applies one-shot REAP expert pruning to a 16-bit MoE checkpoint and repacks experts back into the model's native fused layout so both `transformers` and `vLLM` load it cleanly:

```bash
actuator compress prune ibm-granite/granite-3.1-1b-a400m-instruct \
  --method reap \
  --keep-ratio 0.75 \
  --calibration-data cal.jsonl \
  --calibration-mode assistant-dense \
  --out runs/granite-pruned
```

### Pure-GGUF Structural Transforms (`prune-gguf`, `slice-mlp`, `trim-vocab`)

Operate directly on GGUF files with zero PyTorch / `llm-compressor` dependency, protected by a mandatory post-cut KLD structural quality gate (`--max-kld 0.05`, wreck threshold `0.5`, `--judge-data FILE`, exit `2` with nothing promoted if damaged/wrecked; `--allow-unverified` bypasses the gate):

```bash
# Uniform MoE expert pruning on a 16-bit GGUF (+ automatic imatrix subsetting)
actuator compress prune-gguf model-f16.gguf --experts 28 --imatrix imatrix.gguf --out runs/moe-pruned

# Wanda MLP width slicing on a 16-bit dense GGUF (requires --imatrix unless --allow-unverified;
# stock-safe on array-FFN architectures unless --allow-custom-runtime)
actuator compress slice-mlp model-f16.gguf --width 2944 --imatrix imatrix.gguf --out runs/dense-sliced

# Rule-P BPE vocabulary trimming on a quantized GGUF (byte-exact kept rows;
# dropped tokens cannot be generated on off-domain text — never lossless)
actuator compress trim-vocab model-q4.gguf --vocab 32768 --data domain.jsonl --out runs/domain-trimmed
```

### EoRA Recovery, Speculative Draft Heads & Quantization Search (`recover`, `draft-head`, `search`)

```bash
# Training-free EoRA recovery LoRA adapter on a dense vLLM compressed-tensors checkpoint
actuator compress recover runs/qwen3-8b-w4a16 --against Qwen/Qwen3-8B --rank 64 --calibration-data cal.jsonl --out runs/qwen3-8b-eora

# SpecForge EAGLE-3 or MTP speculative draft head (isolated Linux CUDA `speculative` add-on)
actuator compress draft-head Qwen/Qwen3-8B --method eagle3 --data train.jsonl --out runs/qwen3-8b-eagle3

# Multi-objective Optuna Pareto search over dynamic GGUF + KV + CPU-MoE under target VRAM
actuator compress search Qwen/Qwen3-8B --target-vram 12GB --context 32768 --data cal.jsonl --eval-data eval.jsonl --trials 8 --out runs/qwen3-8b-search
```

---

## 5. Cross-Runtime Quantized Verdict (`actuator eval --eval quantized`)

Compare **any** quantized artifact (a `.gguf` file, an MLX folder, a vLLM `compressed-tensors` checkpoint, or a `torchao` checkpoint) against its 16-bit reference — including models Actuator never trained:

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

- **Auto-detects runtime (`--runtime auto|gguf|vllm|torchao|mlx`):** Evaluates 16-bit reference and quantized weights strictly sequentially (never coexisting in VRAM or unified RAM) and writes digest-sealed `quantized.json` beside the output.
- **What it measures:**
  - Short-window mean KL divergence (`kld_mean` ± `kld_stderr`, capped at `2048` tokens) and next-token agreement (`top_token_agreement`).
  - Greedy rollout agreement (`divergence_at_32` over `--rollout-tokens 32`, `--max-rollout-prompts 16`) and EOS/repetition-loop/tool-leak `sanity`.
  - Prompt and generation throughput (`tok/s`) tagged with the measured hardware backend (`measured_on`).
  - With `long-context` (`--eval quantized,long-context`): KV-matched passkey recall across `--long-context-lengths` (default `4096,8192,16384,32768`, up to `262144` when `--context` allows; `--needles-per-length`, default `3`).
  - With `agent-env` (`--eval quantized,agent-env`): paired verifier-environment task accuracy across `--agent-envs` (default `json-schema,format-follow`, plus `python-exec`; optional `--max-agent-tasks`).
  - For vocabulary-trimmed GGUF exports, `vocab_trim` dropped token counts, unseen token coverage and inflation via `llama-tokenize`, and `kld_scope: "reduced_vocabulary_only"` so the reduced-vocabulary measurement scope is explicit.
- **Strict calibration/eval separation & gates:** Passing `--calibration-data` refuses any overlap with `--data`. Add `--strict-gate` to exit `2` if greedy rollout sanity checks fail, or `--json` for machine-readable output. If `--against` points to a LoRA run directory, Actuator merges its adapter into a temporary folder for the comparison automatically.

### Automatic Pre-Load Compatibility Checks

Every `actuator export`, `actuator compress`, `actuator eval --eval quantized`, `actuator validate`, and `actuator run --dry-run` call validates hardware, runtime KV-cache support, architecture traits, and stage ordering **before downloading or loading weights**. Unsupported pairings or out-of-order stages are refused up front with a concrete remedy; conditional caveats (such as serving an `NVFP4` checkpoint on a GPU below `SM100`) are printed as clear pre-run warnings.

---

## 6. Push to Hugging Face Hub

Log in once with `hf auth login`, then upload your model (private by default) along with an auto-generated model card containing your training recipe and Verdict summary:

```bash
actuator push runs/my-run --repo your-username/my-model
# Add --public to publish publicly
```

---

## 7. Model Merging (`actuator merge`)

Actuator runs your `mergekit` YAML unchanged, writes the merged checkpoint to `DIR/model`, and automatically judges the merge against **every input parent model** (on `format-invariants` by default, or on your own `--data` rows):

```bash
pip install "actuator-train[merge]"

# The recipe's second model is a trained run exported whole; edit its model paths to your own
actuator export runs/qwen3-8b-lora --merged --out runs/qwen3-8b-lora/merged

actuator merge examples/merge/merge-slerp-qwen3-8b.yaml \
  --out runs/my-slerp-merge \
  --data my-eval.jsonl

actuator explain runs/my-slerp-merge/against-1 --plain
```

Ready-to-edit SLERP and TIES configs ship in [examples/merge/](../examples/README.md#merge-configurations-examplesmerge).

---

## 8. Remove Refusals (`actuator abliterate`)

Remove over-refusals with `heretic` and get an honest side-by-side Verdict showing refusal-rate drop, KL divergence from the original model, and whether format-following or your `--data` task accuracy degraded:

`actuator abliterate` runs heretic from an environment of its own beside Actuator. In Actuator Studio / the desktop app, Refusal Removal and its add-on are locked by default behind **Settings › For Experts → Allow Refusal Removal** (explicit CLI invocation via `actuator abliterate` remains available directly to CLI users). Enable it in Studio Settings to install the add-on there, or make an Actuator environment that has it with the installer and run that environment's `actuator`:

```bash
git clone https://github.com/IluvatarLabs/actuator && cd actuator && sh scripts/install.sh --source . --with-heretic
source actuator-env/bin/activate

actuator abliterate Qwen/Qwen3-8B --out runs/qwen3-8b-abliterated --data my-eval.jsonl
actuator explain runs/qwen3-8b-abliterated/against-1 --plain
```

---

## 9. Convert a Model for Long Context (`actuator convert`)

A dense transformer keeps a growing memory of everything it has read in a conversation, so a long one costs more and more memory. `actuator convert` rebuilds such a model with linear-attention layers whose memory stays one fixed size however long the conversation grows. For a 28-layer model such as Qwen3-1.7B, the default layout rebuilds 21 layers and keeps every fourth as it was, so its conversation cache is about 4× smaller. The result is a standard `Qwen3_5ForCausalLM` checkpoint that transformers, vLLM, llama.cpp, and (for fixed-interval layouts) Apple Silicon `mlx-lm` load without extra code.

The conversion follows published recipes rather than a method of our own: the attention-alignment and distillation steps of [RADLADS](https://arxiv.org/abs/2505.03005) with its 10% share of chat data, the frozen attention layers and embeddings that [GenDistill](https://arxiv.org/abs/2603.26556) and ["Stuck on A"](https://arxiv.org/abs/2608.02689) use, and for the larger budget GenDistill's closing chat stage. Two token budgets are built in:

- **`--preset standard` (the default):** 700 million tokens in two stages, 100 million at 512 tokens, then 600 million at 4,096. This is the token budget of published conversions.
- **`--preset thorough`:** the same, then 500 million tokens of practice on chat replies (1.2 billion in all).

### What it needs

- **An NVIDIA GPU on Linux**, with the training stack that brings the linear-attention kernels Actuator binds (`pip install "actuator-train[cuda]"`). On a Mac or a processor the same steps run on plain PyTorch, several times slower, so the standard budget would take days rather than hours there: a Mac is fine for trying the steps on a tiny budget, not for a real conversion.
- **Memory for two models and the training state.** Measured with Qwen3 models: on an NVIDIA RTX PRO 6000 (96 GB), the plan for Qwen3-1.7B asks for about 42 GiB free (its estimate with a tenth besides; the long run on that card measured 35.4 GiB at its peak); on an NVIDIA RTX 3090 (24 GB), Qwen3-0.6B fits at about 18 GiB while Qwen3-1.7B does not fit at the default settings. Nothing is downloaded before the plan is weighed against the memory that is free on your card; if it does not fit, Actuator refuses and names what would.
- **An unquantized model** (16-bit or 32-bit weights). A 4-bit or 8-bit checkpoint, a Mixture-of-Experts model or one that already mixes attention kinds is refused with the reason.

### How long it takes

Measured on one NVIDIA RTX PRO 6000 (96 GB), Qwen3-1.7B trains at about 5,000 to 6,500 tokens a second (`standard`, 700 million tokens, completed in 37.2 hours at 35.4 GiB peak memory). A smaller card trains more slowly and the same budget takes longer on it; Actuator measures its own speed once a run has started and shows how long is left. After training, the three checks below took 12 to 15 minutes (chat), 4 to 6 minutes (long context), and about 2 minutes (paired verdict) for models from 0.6B to 1.7B.

### Measured result (`Qwen/Qwen3-1.7B`, `--preset standard`)

On one NVIDIA RTX PRO 6000 (96 GB), converting `Qwen/Qwen3-1.7B` with default settings (`21` Gated DeltaNet + `7` full-attention layers, 100M + 600M tokens) reached held-out perplexity `15.78` against the original's `16.40` (KL `0.168` nats/token) and cleared all three export checks:

- **Chat check (`64` held-out conversations × 2 thinking modes):** thinking-off matched the original's first reply token on `45/64` prompts (KL `0.129` nats/token, `0` new generation-sanity failures); thinking-on matched on `64/64` prompts (KL `0.174` nats/token).
- **Long-context passkey (`75` needles, `2,048` to `32,768` tokens):** `15/15` (100%) at every length from `2,048` through `16,384` tokens and `7/15` at `32,768` (`67/75` overall against `75/75` for the original), while cutting cache memory `3.9×` at `32,768` tokens (`3,585 → 918 MiB`, peak VRAM `8.4 → 6.5 GiB`).
- **Strict paired Verdict (`format-invariants`):** `13/64` vs `13/64` (exact tie), followed by clean `q4_k_m` GGUF export (`1.2 GB`).

### Three checks decide whether the model may be exported

The converted model is checked against its original before anything is exported:

1. **It still chats like the original.** 64 held-back conversations are put to both models in each thinking mode the template has (thinking on and thinking off for Qwen3). The converted model is held back if half or more of its first reply tokens differ from the original's in a mode, or if its replies repeat, come out empty or unreadable, or never stop more often than the original's.
2. **It remembers long texts.** A number is hidden in long texts at every doubling from 2,048 tokens up to the model's declared context (at most 32,768), five needles at each length and at each of three depths. The model is held back if its recall falls more than 15% below the original's, if a length could not be measured on this card, or if neither model found any needle.
3. **It answers as the original does.** The paired Verdict judges the converted model against its original, and with `--data` on your own examples too. A model that did measurably worse is held back.

If any check fails, the command exits with code `2` and names no export: the model is kept in `DIR/model` and its reports in `DIR`, and nothing is exported. A held-back result is still worth a look: chat with it to see the difference, or start another conversion with a larger token budget. Memory that could not be measured is reported as `null`, never as `0`.

### Pause and continue

A conversion saves its place every 30 minutes and at the end of each stage. Press Ctrl-C once and it finishes its step, saves and stops; run the same command again and it continues from where it saved. `--resume` insists that a saved place is there. In the desktop and web app, **Pause** and **Resume** do the same.

```bash
# See what a conversion would do on this computer (reads the model's configuration and loads no weights)
actuator convert Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-long --dry-run

# Convert, then run the three checks
actuator convert Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-long

# The same conversion, also judged on your own examples (add --data to the line above)
actuator convert Qwen/Qwen3-1.7B --out runs/qwen3-1.7b-long-on-my-examples --data my-eval.jsonl

# Chat with the converted model
actuator chat runs/qwen3-1.7b-long/model
```

### Exporting & Composing a Converted Model

A converted model is a composable block you can train (on CUDA with `engine: actuator` or `trl`), quantize, and export like any other. Once every check passes, export it to GGUF, vLLM, TorchAO, or Apple Silicon MLX (for fixed-interval layouts):

```bash
# Export to GGUF (add --ollama <name> to add it to Ollama at the same time)
actuator export runs/qwen3-1.7b-long/model --gguf --out runs/qwen3-1.7b-long/gguf

# Export a fixed-interval converted hybrid to Apple Silicon 4-bit MLX
actuator export runs/qwen3-1.7b-long/model --mlx --q-bits 4 --out runs/qwen3-1.7b-long/mlx
```

- **Apple Silicon MLX compatibility:** `--mlx` supports converted hybrids whose full-attention layers sit on a fixed interval (`(layer + 1) % k == 0`, including the default `--full-attn-ratio 0.25`). Non-interval custom `--full-attn-layers` layouts are refused cleanly with a remedy to use a fixed interval or export via `--gguf` / `--vllm`. Mac MLX training (`--engine mlx`) does not train `qwen3_5_text` hybrids yet; run post-conversion SFT/LoRA/DPO on CUDA.
- **Composable pipelines & Python SDK:** Use `kind: convert` inside any linear `stages:` pipeline (see ready-to-run catalog recipes `compress/convert-hybrid-gguf` and `compress/convert-hybrid-mlx` in [Modular Compression & Quantization](compress.md)) or call `actuator.convert(...)` in Python (see [Python SDK](python-sdk.md)).

### An optional faster kernel

Actuator's linear-attention kernels come with the training stack. A second one, `causal-conv1d`, is optional and speeds up the conversion's convolution. Without it, reading a long text is 11 to 17% slower and a training step 14% slower; with it, the second stage of Qwen3-0.6B ran 12% faster (4,437 against 4,969 tokens a second) to the same held-out result, on one NVIDIA RTX 3090 (24 GB). It stays optional because its package is published as source and needs a CUDA build toolchain to install. A run without it says so; to install it:

```bash
pip install causal-conv1d
```

---

## 10. Exporting After a Strict-Gate Block

By default, Actuator's Ship-Gate is advisory (your model is always saved). If you ran with `--strict-gate` and want to inspect or export a blocked model anyway, pass `--export-anyway` on the scored artifact — Actuator records `blocked-export.json` beside the exported files for provenance:

```bash
actuator export runs/my-run --export-anyway --gguf --out runs/debug-gguf
```
