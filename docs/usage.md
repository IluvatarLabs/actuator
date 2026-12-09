# Actuator Documentation Hub

Actuator's documentation is organized into crisp, task-focused guides. Pick the guide for what you want to do, or use the command reference table below.

---

## Modular Guides

| Guide | Covers |
| --- | --- |
| **[Quickstart](quickstart.md)** | Install (`pip` / `uv` / script), data formats, first run, reading the Verdict, chat, and resume |
| **[Recipes & YAML Catalog](recipes.md)** | 29 production YAML recipes, presets, engines (`actuator` \| `unsloth` \| `trl` \| `mlx`), FSDP2, and ML-native control |
| **[Reinforcement Learning & Agents](rl.md)** | 1-GPU GRPO, multi-GPU Async RL, built-in environments, `vf:` verifiers, Harbor containers, and LLM-as-a-judge |
| **[Export, Quantize & Transform](export.md)** | Auto-judged GGUF/Ollama, vLLM FP8/W4A16, MLX, `torchao`, `merge`, `abliterate`, and Hugging Face Hub push |
| **[Desktop App & Web UI](desktop.md)** | Cross-platform Tauri 2 Desktop App (Windows/macOS/Linux), Compare Chat, PDF-to-model, and remote GPU attach |
| **[Python SDK & Automation](python-sdk.md)** | `actuator.train()`, FastAPI + SSE Job API, CI `--strict-gate` exit codes, and `actuator agent-docs` |

Also browse:
- **[11 Free 1-Click Colab Notebooks](../notebooks/README.md)** — run on a free 15 GB Colab GPU or Kaggle GPU
- **[29 Production YAML Recipes](../recipes/catalog/README.md)** — ready-to-run training configs from 3B to 70B FSDP2
- **[Catastrophic Forgetting Study](forgetting-study.md)** — 2-seed `Qwen2.5-7B-Instruct` `ifeval` preservation study
- **[Changelog](../CHANGELOG.md)** — release history (`v0.2.0` through `v0.2.5`) and verified benchmarks
- **[OpenAPI Job Contract](api/job-api-v0.yaml)** — HTTP + SSE schema for custom integrations

---

## CLI Command Reference

### Core 10 Commands

| Command | Purpose |
| --- | --- |
| `actuator ui` | Open the local Web UI in your browser |
| `actuator train DATA [flags]` | Auto-fit hardware, train a model, and compute its Before/After Verdict |
| `actuator run RECIPE.yaml [flags]` | Execute a YAML recipe end-to-end (`--dry-run` for read-only preview) |
| `actuator chat MODEL [--compare]` | Chat with a model, or put each message to it and the original side by side (`--image`, `--thinking`) |
| `actuator export MODEL --out DIR` | Export to `--gguf` (`--quant`, `--imatrix`, `--ollama`), `--vllm`, `--mlx`, `--torchao`, or `--adapter` |
| `actuator eval MODEL --eval SPEC` | Score any saved checkpoint or judge it `--against ORIGINAL` |
| `actuator push MODEL --repo ID` | Upload a trained model + model card to Hugging Face Hub (private by default) |
| `actuator merge CONFIG.yml --out DIR` | Merge models via `mergekit` and judge against every parent model |
| `actuator recipes [list \| fetch ID]` | Browse presets and fetch any of the 29 catalog YAML recipes |
| `actuator doctor` | Inspect GPUs, VRAM, installed extras, and model fit on this machine |

### Secondary & Utility Commands

| Command | Purpose |
| --- | --- |
| `actuator abliterate MODEL --out DIR` | Remove over-refusals via `heretic` with refusal-rate & KL Verdict |
| `actuator data {validate\|split\|generate\|filter}` | Validate schemas/token masks, deduplicate/split, synthesize Q&A from PDFs, or filter RL prompts |
| `actuator explain RUN [--plain\|--md\|--json]` | Print the Verdict and receipt of any completed run |
| `actuator resume RUN [--out DIR]` | Continue training from the latest rolling checkpoint |
| `actuator stop RUN` | Gracefully stop a running job at the end of the current step and keep its model |
| `actuator serve [--host ... --port ...]` | Run the headless FastAPI + SSE server (for remote Desktop attach or scripts) |
| `actuator agent-docs` | Emit a concise CLI/SDK/recipe reference for coding agents |
| `actuator --version` | Print the installed Actuator version (`actuator-train` distribution) |

---

## Supported Hardware

- **NVIDIA CUDA (Linux & WSL2):** SM 7.5 (Turing / free Colab 15 GB GPU) through Blackwell, single card or multi-GPU DDP / FSDP2. `pip install` brings PyTorch's CUDA 13 build (a driver supporting CUDA 13, version 580 or newer); for a CUDA 12.x driver, `scripts/install.sh` installs PyTorch's CUDA 12.6 build.
- **Apple Silicon Macs (macOS 14 or newer):** Native `mlx` training and native `mlx_lm` held-out evaluation in unified memory.
- **AMD ROCm & CPU:** `scripts/install.sh` installs PyTorch's ROCm build where it finds ROCm, else the CPU build (training on a CPU is slow).
