# Actuator Documentation Hub

Actuator's documentation is organized into crisp, task-focused guides. Pick the guide for what you want to do, or use the command reference table below.

---

## Modular Guides

| Guide | Covers |
| --- | --- |
| **[Quickstart](quickstart.md)** | Install (`pip` / `uv` / script), data formats, first run, reading the Verdict, chat, and resume |
| **[Recipes & YAML Catalog](recipes.md)** | 40 YAML recipes (34 training & science + 6 compression/quantization), presets, engines (`actuator` \| `unsloth` \| `trl` \| `mlx`), FSDP2, and ML-native control |
| **[Reinforcement Learning & Agents](rl.md)** | 1-GPU GRPO, multi-GPU Async RL, built-in environments, `vf:` verifiers, Harbor containers, and LLM-as-a-judge |
| **[Modular Compression & Quantization](compress.md)** | Water-filling Dynamic GGUF, pure-GGUF `prune-gguf` / `slice-mlp` / `trim-vocab` + mandatory KLD gate, `rotate` / `prune`, compatibility checks, and 6 compression recipes |
| **[Export, Quantize & Transform](export.md)** | Open Dynamic GGUF/Ollama, vLLM `llm-compressor`, Apple Silicon MLX, `actuator compress`, Quantized Verdict, `merge`, `abliterate`, `convert` for long context, and Hub push |
| **[Desktop App & Web UI](desktop.md)** | Cross-platform Tauri 2 Desktop App (Windows/macOS/Linux), Shrink a Model, Compare Chat, PDF-to-model, and remote GPU attach |
| **[Python SDK & Automation](python-sdk.md)** | `actuator.train()`, `actuator.run_pipeline()`, `actuator.export()`, `actuator.compress()`, `check_compatibility()`, FastAPI + SSE API, and `actuator agent-docs` |

Also browse:
- **[12 Free 1-Click Colab Notebooks](../notebooks/README.md)** — run on a free 15 GB Colab GPU or Kaggle GPU
- **[40 Production YAML Recipes](../recipes/catalog/README.md)** — 34 training & science configs (3B to 70B FSDP2) plus 6 compression & quantization recipes
- **[Catastrophic Forgetting Study](forgetting-study.md)** — 2-seed `Qwen2.5-7B-Instruct` `ifeval` preservation study
- **[Changelog](../CHANGELOG.md)** — release history (`v0.2.0` through `v0.3.0`) and verified benchmarks
- **[OpenAPI Job Contract](api/job-api-v0.yaml)** — HTTP + SSE schema for custom integrations
- **[SKILL.md](../SKILL.md)** — load it into Claude Code, Codex, Cursor or another coding agent to drive Actuator

---

## CLI Command Reference

### Core 10 Commands

| Command | Purpose |
| --- | --- |
| `actuator ui` | Open the local Web UI in your browser |
| `actuator train DATA [flags]` | Auto-fit hardware, train a model, and compute its Before/After Verdict |
| `actuator run RECIPE.yaml [flags]` | Execute a training recipe or multi-stage linear pipeline (`stages:`) end-to-end (`--dry-run` for read-only preview) |
| `actuator chat MODEL [--compare]` | Chat with a model, or put each message to it and the original side by side (`--image`, `--thinking`) |
| `actuator export MODEL --out DIR` | Export to `--gguf` (`--quant`, `--target-vram`, `--max-kld`, `--imatrix`, `--ollama`), `--vllm`, `--mlx`, `--torchao`, `--merged`, or `--adapter` |
| `actuator eval MODEL --eval SPEC` | Score a checkpoint, judge it `--against ORIGINAL`, or run `--eval quantized` across GGUF, vLLM, MLX, and `torchao` |
| `actuator push MODEL --repo ID` | Upload a trained model + model card to Hugging Face Hub (private by default) |
| `actuator merge CONFIG.yml --out DIR` | Merge models via `mergekit` and judge against every parent model |
| `actuator recipes [list \| fetch ID]` | Browse presets and fetch any of the 40 catalog YAML recipes (including `--category compress`, `--category science`) |
| `actuator doctor` | Inspect GPUs, VRAM, installed extras, and model fit on this machine |

### Secondary & Utility Commands

| Command | Purpose |
| --- | --- |
| `actuator abliterate MODEL --out DIR` | Remove over-refusals via `heretic` with refusal-rate & KL Verdict |
| `actuator compress {rotate\|prune\|prune-gguf\|slice-mlp\|trim-vocab} MODEL --out DIR` | 16-bit SpinQuant rotation (`rotate`), REAP MoE pruning (`prune`), or zero-PyTorch pure-GGUF structural compression (`prune-gguf`, `slice-mlp`, `trim-vocab`) with mandatory KLD gate |
| `actuator convert MODEL --out DIR` | Rebuild a dense model with linear-attention layers for a smaller memory footprint on long conversations, then check its chat, long-context recall and Verdict against the original (`--dry-run` for the plan) |
| `actuator data {validate\|split\|generate\|filter}` | Validate schemas/token masks, deduplicate/split, synthesize Q&A from PDFs, or filter RL prompts |
| `actuator explain RUN [--plain\|--md\|--json]` | Print the Verdict and receipt of any completed training run, pipeline, or search (`--json` and `--md` include its export and LLM judge where it has them) |
| `actuator validate RECIPE.yaml [--json]` | Validate a training recipe or multi-stage pipeline (compatibility & stage order) without loading weights; `--json` for scripts and agents |
| `actuator resume RUN [--out DIR] [--fsdp-offload]` | Continue training from the newest rolling checkpoint saved whole (skipping and naming any newer damaged one), or resume an interrupted pipeline |
| `actuator stop RUN` | Gracefully stop a running job at the end of the current step and keep its model |
| `actuator serve [--host ... --port ...]` | Run the headless FastAPI + SSE server (for remote Desktop attach or scripts) |
| `actuator agent-docs` | Emit a concise CLI/SDK/recipe reference for coding agents |
| `actuator --version` | Print the installed Actuator version (`actuator-train` distribution) |

---

## Supported Hardware

- **NVIDIA CUDA (Linux & WSL2):** SM 7.5 (Turing / free Colab 15 GB GPU) through Blackwell, single card or multi-GPU DDP / FSDP2. `pip install` brings PyTorch's CUDA 13 build (a driver supporting CUDA 13, version 580 or newer); for a CUDA 12.x driver, `scripts/install.sh` installs PyTorch's CUDA 12.6 build, without vLLM (no vLLM release installs beside it, so GRPO generates its answers with transformers there).
- **Apple Silicon Macs (macOS 14 or newer):** Native `mlx` training and native `mlx_lm` held-out evaluation in unified memory.
- **`scripts/install.sh`** runs on Apple Silicon Macs (macOS 14 or newer) and on x86_64 and aarch64 Linux with glibc 2.28 or newer (Windows: in WSL 2); it refuses a Linux that uses musl (such as Alpine) or an older glibc before downloading anything, since PyTorch publishes no Linux packages for them.
- **AMD ROCm & CPU:** where `scripts/install.sh` finds ROCm (its driver's `/dev/kfd`, `rocm-smi` or `/opt/rocm`) on x86_64 Linux, it installs PyTorch's ROCm 7.2 build, which carries its own ROCm libraries and needs a GPU that build has kernels for (gfx900, gfx906, gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1100 to gfx1103, gfx1150, gfx1151, gfx1200, gfx1201) and an amdgpu driver ROCm 7.2 supports; `UV_TORCH_BACKEND=rocm7.2` asks for it where the GPU is not present (a container build). Elsewhere it installs the CPU build (training on a CPU is slow). Not yet tested on an AMD GPU.
