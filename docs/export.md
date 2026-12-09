# Export, Quantize, Merge & Transform

Ship trained models to **Ollama, LM Studio, llama.cpp, vLLM, Apple Silicon MLX, or Hugging Face Hub** — and verify that quantization, merging, or refusal removal did not silently degrade quality.

---

## 1. Auto-Judged GGUF & Ollama Export

Convert a trained model to GGUF, optionally calibrate with an **importance matrix (`--imatrix`)** built from your training rows, and register directly in Ollama:

```bash
actuator export runs/my-run \
  --gguf \
  --quant q8_0,q5_k_m,q4_k_m \
  --imatrix \
  --ollama my-model \
  --out runs/my-run-gguf

ollama run my-model:q4_k_m
```

- **Give it the run's folder:** Actuator finds the model the run saved there (`export-adapter`, a LoRA adapter it merges onto its original model first, on an NVIDIA GPU; `export-native`, the whole model, on a Mac or with `--export merged`). Any saved model or LoRA adapter folder works too.
- **Linux or a Mac today:** making the GGUF file, and adding it to Ollama, need Linux (x86_64 or arm64) or an Apple Silicon Mac, where Actuator fetches llama.cpp's tools (and checks every file). On Windows, do both in WSL: Actuator does not fetch these tools on Windows yet.
- **Auto-judged by default:** When exporting from an Actuator run directory, Actuator automatically scores each quantized GGUF file against the 16-bit model on your held-out rows and writes `quantized.json` beside the files. Pass `--no-judge` to skip scoring.
- **Common `--quant` values:** `q4_k_m` (default, strong size/quality balance), `q5_k_m`, `q6_k`, `q8_0`, `q4_k_s`, `q3_k_m`, `iq4_xs`, `f16`, `bf16`.
- **Modelfiles included:** Even without Ollama installed on the training server, Actuator writes a ready-to-use `Modelfile` (with your run's chat template and system prompt) next to every `.gguf` file.
- **Your Ollama models are kept:** `ollama create` replaces a model of the same name without asking, so `--ollama` refuses a name Ollama already has (checked before converting and again just before adding it). Add `--replace` to replace that model on purpose.

---

## 2. Production GPU Serving: vLLM & torchao

### vLLM (`llm-compressor`)

`--vllm` runs llm-compressor in an environment of its own beside Actuator (its pinned packages cannot share Actuator's). Install vLLM Quantization from the desktop app, or make an Actuator environment that has it with the installer and export with that environment's `actuator`:

```bash
git clone https://github.com/IluvatarLabs/actuator && cd actuator && sh scripts/install.sh --source . --with-llmcompressor
source actuator-env/bin/activate

# FP8 dynamic quantization (Ada / Hopper / Blackwell GPUs)
actuator export runs/my-run --vllm FP8_DYNAMIC --out runs/my-run-fp8

# W4A16 weight quantization (RTX 3090 / 24 GB L4 / Turing and newer)
actuator export runs/my-run --vllm W4A16 --out runs/my-run-w4a16
```

Serve immediately with `vllm serve runs/my-run-fp8`.

### torchao (QAT & Weight-Only Quantization)

On Linux with an NVIDIA GPU:

```bash
actuator export runs/my-run --torchao int4 --out runs/my-run-torchao
```

Supported schemes: `int4`, `int8`, `fp8-fp8`, `nvfp4`, `mxfp8`, `cactus`. If the run trained with quantization-aware training (`training.qat_scheme`), `--torchao` uses that scheme automatically.

---

## 3. Apple Silicon MLX & LoRA Adapters

### MLX Export (Mac / LM Studio)

On an Apple Silicon Mac:

```bash
actuator export runs/my-run --mlx --q-bits 4 --out runs/my-run-mlx
```

### Unmerged LoRA Adapter Only

On an NVIDIA GPU, Actuator saves the compact LoRA adapter at the end of training. (On a Mac, the MLX engine merges its adapter into the model it saves, so there is no adapter to export alone.) To export just the adapter cleanly or merge it into the full weights:

```bash
# Copy clean standalone PEFT adapter (or pass --merged for the full merged weights)
actuator export runs/my-run --adapter --out runs/my-run-adapter

# Or save merged 16-bit weights directly at training time
actuator train my-data.jsonl --model Qwen/Qwen3-4B --export merged
```

---

## 4. Push to Hugging Face Hub

Log in once with `hf auth login`, then upload your model (private by default) along with an auto-generated model card containing your training recipe and Verdict summary:

```bash
actuator push runs/my-run --repo your-username/my-model
# Add --public to publish publicly
```

---

## 5. Model Merging (`actuator merge`)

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

## 6. Remove Refusals (`actuator abliterate`)

Remove over-refusals with `heretic` and get an honest side-by-side Verdict showing refusal-rate drop, KL divergence from the original model, and whether format-following or your `--data` task accuracy degraded:

`actuator abliterate` runs heretic from an environment of its own beside Actuator. In Actuator Studio / the desktop app, Refusal Removal and its add-on are locked by default behind **Settings › For Experts → Allow Refusal Removal** (explicit CLI invocation via `actuator abliterate` remains available directly to CLI users). Enable it in Studio Settings to install the add-on there, or make an Actuator environment that has it with the installer and run that environment's `actuator`:

```bash
git clone https://github.com/IluvatarLabs/actuator && cd actuator && sh scripts/install.sh --source . --with-heretic
source actuator-env/bin/activate

actuator abliterate Qwen/Qwen3-8B --out runs/qwen3-8b-abliterated --data my-eval.jsonl
actuator explain runs/qwen3-8b-abliterated/against-1 --plain
```

---

## 7. Exporting After a Strict-Gate Block

By default, Actuator's Ship-Gate is advisory (your model is always saved). If you ran with `--strict-gate` and want to inspect or export a blocked model anyway, pass `--export-anyway` on the scored artifact — Actuator records `blocked-export.json` beside the exported files for provenance:

```bash
actuator export runs/my-run --export-anyway --gguf --out runs/debug-gguf
```
