# Changelog

All notable changes to Actuator (`actuator-train` on PyPI; `import actuator`; `actuator` CLI) are documented here.

---

## v0.2.5

Actuator `0.2.5` launches both Python packages on PyPI (`actuator-train` under Apache-2.0 and `actuator-studio` under AGPL-3.0-only) and refines CPU-only hardware warnings so GPU-equipped APUs are no longer flagged.

### Two-Package Open-Source Split & PyPI Launch
- **Pure Apache-2.0 core (`actuator-train`):** `pip install actuator-train` (and `[cuda]`, `[mlx]`, `[rl]`, `[documents]`, `[merge]`, `[unsloth]`) now ships exclusively Apache-2.0 code and license files with zero AGPL files (`actuator/server/`, `actuator/ui/static/`, `actuator/ui/web/`, and `COPYING` excluded from both wheel and source distribution).
- **Separate Actuator Studio (`actuator-studio`, AGPL-3.0-only):** The web interface and local FastAPI + SSE server (`actuator/server/`, `actuator/ui/static/`) ship in `actuator-studio` with zero file overlap and a self-contained source distribution, pulled in automatically by `actuator-train[app]` or installed directly with `pip install actuator-studio`.
- **Clean CLI refusals & PyPI install hints:** Running `actuator ui` or `actuator serve` without `actuator-studio` exits cleanly (`2`) with install instructions; CLI, SDK, and server refusal messages now print direct PyPI `pip install` commands.
- **Desktop App & ordered PyPI publishing:** First launch and updates install matched `actuator-train[app,documents]==0.2.5` and `actuator-studio==0.2.5` packages from PyPI while keeping offline fallback for compatible installed servers (`0.2.3` and newer); release publishing uploads `actuator-train` first and `actuator-studio` second via separate PyPI Trusted Publisher environments.

### Hardware Detection & CPU Warning
- **APU-safe CPU training warning:** Detects AMD ROCm (`amd-smi` / `rocm-smi`) and Intel XPU (`xpu-smi`) compute accelerators alongside Apple silicon (`mps`) and NVIDIA GPUs (`cuda`) so the slow-CPU training note no longer flags GPU-equipped APUs.
- **Clearer hardware labels:** `actuator doctor --json` and `GET /v0/doctor` now report `other_gpu` when a ROCm or XPU accelerator is detected, and Studio displays `"Processor"` and `"(no supported GPU)"` on CPU-only machines.

### Desktop App, Studio Safety & UX
- **Native B/W macOS menubar template icon & tray icon:** Added a monochrome `44×44` (`@2x`) template menu-bar glyph (`icon_templated`) for macOS Light/Dark menu bars and a borderless `64×64` color tray icon for Windows and Linux.
- **Refusal Removal (abliteration) locked behind Settings:** Disabled by default (`allow_abliteration: false`) in Studio and enforced server-side on `POST /v0/jobs` and `POST /v0/addons/heretic/install`; enabling **Settings → For Experts → Allow Refusal Removal** requires explicit confirmation and takes effect immediately without restart.
- **Update check, third-party notices, catalog & polish:** Added offline-aware **Check for Updates** in **Settings → About**, bundled Rust third-party license notices (`desktop/THIRD-PARTY-NOTICES.md`), marked CUDA-only catalog recipes on non-NVIDIA hosts and refused them upfront in `validate`, refreshed `models.json` with 5 current open models, fixed Mac export judging labels in the Remove dialog, and fixed loopback reverse-proxy (`X-Forwarded-Host`) support for running Studio on Google Colab (`notebooks/00-actuator-studio-colab.ipynb`).

### Mac MLX, Core Reliability, Safety & Windows
- **Mac MLX rolling checkpoints, Resume, Stop-and-Keep & 3× faster eval:** Added atomic MLX checkpointing (`checkpoint-<step>/` with `save_total_limit` pruning), strict resume validation, isolated-RNG exact SFT batch replay, optimizer state restore, and MLX SFT Stop-and-Keep (`actuator stop` / Studio); switched multi-prompt MLX evaluation to `mlx_lm.generate.BatchGenerator` (cutting `Qwen3-4B` end-phase time ~3×).
- **Documents, Verdict honesty, `env:python-exec` & Windows tools:** Disabled thinking during Documents → Examples generation (`enable_thinking=False` + `<think>`/`</think>` stripping); recorded honest 4-bit judged vs. export precision notes in `receipt.json` and Verdict; wired `--canary` forgetting regression directly into Ship-Gate before artifact export; updated `env:python-exec` to use Docker automatically when ready (with local fallback warning and fail-closed `ACTUATOR_PYTHON_EXEC_DOCKER=1`); enabled Windows `bitsandbytes` and pinned `llama.cpp b11669` Windows x64/arm64 GGUF tools; updated `README.md` benchmarks to matched-PyTorch 3-seed medians.

---

## v0.2.4

Actuator `0.2.4` switches to open-source licensing (Apache-2.0 core + AGPL-3.0 Studio/Desktop), fixes default training on CPU-only machines, supports `torch 2.15` and `transformers 5.26` at full speed, polishes the Desktop App, adds long-context client and MoE memory levers, and prepares PyPI-clean packaging.

### Licence & Packaging
- **Open-source dual licence:** Core CLI, Python SDK, training engines, and recipes are now under **Apache-2.0** (`LICENSE`); Actuator Studio (`actuator/server/`, `actuator/ui/web/`, `actuator/ui/static/`, `desktop/`, `tests/server/`) is under **AGPL-3.0-only** (`COPYING`), declared in `NOTICE` and `pyproject.toml` (`Apache-2.0 AND AGPL-3.0-only`). Earlier releases used PolyForm Noncommercial 1.0.0.
- **Newer PyTorch & Transformers at full speed:** Supports `torch>=2.13,<2.16` and `transformers>=5.15,<5.27` (keeping `trl>=1.14,<1.15`). Hugging Face Hub kernels stay off unless explicitly requested (`model_args: {use_kernels: true}` or `--model-args '{"use_kernels": true}'`), preserving compiled-layer and fused-norm speed on `transformers 5.26`; a Hub kernel that cannot load is reported once and falls back cleanly.
- **PyPI-clean metadata & consolidated docs:** Removed direct-URL optional extras (`grammar`, `heretic`) from `pyproject.toml`, consolidated release notes into `CHANGELOG.md`, and trimmed unused catalog, server, and CLI paths.

### Desktop App & Studio UX
- **Full-height Inspector & narrow-window Setup:** In wide windows the Inspector runs full-height beside the top bar (draggable by its header in the desktop app) and fits all four run tabs; in narrow windows it floats below the top bar without covering **Start Training**. Setup fits down to `900 px` wide without clipping selects, grouping unsupported models under a clear heading.
- **Redesigned Held-Back Examples & Verdict details:** Held-back examples render as compact collapsible rows with Better/Same/Worse marks, side-by-side formatted replies, a **Raw** toggle, **Expand All**, **Show full reply**, folded reasoning, and 20-item pages (also applied to Compare Runs). Verdict details use readable label-value lists, the full report has a **Copy** button, and resumed runs name their starting model.
- **Reliability & plain wording:** Removing a finished run no longer blocks while another run in the project trains; Compare with Original preserves the trained reply if the original fails; the Training Engine picker shows only engines this machine can run; Run Preview fetches Hub metadata asynchronously without blocking; renamed projects preserve retired run numbers; failed runs fold console output under **Last lines printed**; post-training scoring shows active phases (`download`, `measure_original`, `train`, `measure_trained`, `save`, `export`). Removed unused `GET /v0/models/memory` and deprecated server endpoints.

### CPU Runs, Training, Evaluation & RL
- **Default CPU runs work in `float32` + standing warning:** On machines without a usable GPU (except Intel AMX processors with fast `bfloat16`), recipes without an explicit `training.dtype` load, train, and evaluate in `float32` while keeping merged exports in the checkpoint's dtype. Studio (`Setup`, `This Computer`, running jobs) and CLI (`train`, `run`, `validate`, `--dry-run`) display a persistent note explaining that CPU training is slow and recommending an NVIDIA GPU or Apple Silicon Mac; on Macs, recipes naming no device explain how to enable `device: mps` or `engine: mlx`.
- **Chat framing, MLX, dry-run & memory honesty:** DPO, KTO, ORPO, GRPO, and reward runs now frame text prompts through the chat template; MLX no longer double-wraps chat-formatted prompts (refusing DPO/ORPO/GRPO on pre-wrapped prompts with a pointer to the general engine); held-back shares below 5 note the 5-row floor; `actuator train --dry-run` refuses models that cannot fit and warns on batch-only overflow; `--no-eval` shows local example counts in the run plan's `Data:` line; `actuator run --dry-run` enforces offline hardware/lever refusals before download; reasoning scans bound at 200,000 rows; memory estimates cover per-layer embeddings, double-width MLPs, and Mac MPS `float32`.
- **Long-context client, MoE & async GRPO:** Added `actuator.LongContextClient` (with opt-in `server_context_tokens` evidence-checked whole-document fallback when passed via `ask(document, question=...)` or `context_text=`, and explicit subprocess trust boundaries for `hybrid`/`native_repl` modes), MoE memory levers (`training.experts_in_4bit`, `training.moe_chunk_size`), and explicit async GRPO `trainer_args.loss_type` validation (`icepop` default plus `ipo`, `ppo`, `cispo`, `dapo`, `dr_grpo`; unknown names refused before download).
- **Hardened `env:python-exec`:** Added fail-closed opt-in Docker isolation (`ACTUATOR_PYTHON_EXEC_DOCKER=1`, `ACTUATOR_PYTHON_EXEC_DOCKER_IMAGE`, default `python:3.12-slim`), 1 MiB pre-decode result bounds, and per-test timeouts.

---

## v0.2.3

Actuator `0.2.3` ships the repaired cross-platform Desktop App alongside training, evaluation, and security improvements across the CLI, SDK, and Studio server.

### Desktop App & Installing
- **Zero-prerequisite first launch:** Downloads a checksum-verified `uv` release when absent, installs its own managed Python 3.12, and sets up Actuator in its own data folder without touching any system Python.
- **Single Training Engine add-on:** First launch installs only the app; training, judging, chat, and exports are installed once per computer as one **Training Engine** add-on from inside the app (replacing the separate `mlx`, `cuda`, and `trl` engine add-ons) and bundling `llama.cpp` tools on Linux and Apple Silicon Macs.
- **In-place updates & recovery:** Updates keep your installed add-ons, projects, and settings; updating from `0.2.0` cleans up the renamed distribution; runs still training across a crash, Force Quit, or Dock quit are picked up cleanly on relaunch.
- **Closing, tray & notifications:** Closing the window never stops a run (macOS hides to the Dock/menu bar; Windows and Linux prompt **Keep Running** or **Stop and Quit**). Restored the menu-bar/tray status item, Dock/taskbar progress indicator, sleep prevention, and completion notifications.
- **Studio UX & honest figures:** Rebuilt Chat (model switcher, Markdown replies, Compare with Original, images, thinking toggle, Copy, Regenerate, speed), **Verdict** view backed strictly by verified run receipts, **Basic / Advanced / All** setup derived directly from CLI option definitions, stable run numbering, download progress in GiB, **Add to Ollama** name-collision protection, and **Try the Sample** wired to the built-in 128-row `example:tiny-sft`.
- **Complete `[mlx]` extra:** `actuator-train[mlx]` includes the core runtime dependencies needed for tokenization, chat, `actuator data validate --model`, and export on Apple Silicon Macs.

### Training, Evaluation, CLI & Job API
- **Chat-template framing for Q&A rows:** `prompt`/`completion` rows now train and are evaluated as user/assistant chat turns through the model's chat template (matching `actuator chat` and exports), while base models without a chat template and already-formatted prompts continue to train as text.
- **Thinking models & answer-only scoring:** Automatically disables thinking for evaluation and chat when the template supports it and your answers hold no reasoning (override with `training.enable_thinking: true`), and measures token-fit NLL strictly on answer tokens plus end-of-turn.
- **Calibrated generation health check & unified held-out rule:** Consistent held-out sizing across CLI, YAML recipes, SDK, and Studio (10% of distinct examples, min 5, max 200; none below 30 distinct examples), with exact sign-test calibration so a single stray greedy loop does not falsely flag a healthy model.
- **Mac engine & format fixes:** Enabled 4-bit (`affine4`) and `--low-memory` training on Apple Silicon Macs, included merge/scoring overhead in Mac memory estimates, routed or refused Mac-unsupported checks before downloading weights, and fixed `--no-eval` / `--dry-run` on CSV, JSON, and Parquet inputs.
- **Hardened `env:python-exec`:** Runs model-written Python in a separate local process (with `RLIMIT_NPROC=0` on Linux/macOS) while keeping expected assertion values and comparisons strictly inside the parent training process, with bounded payloads and pre-download test validation. Local mode runs with your account permissions — use only with trusted models/data, or use Docker isolation / `harbor:` for untrusted code (see [docs/rl.md](docs/rl.md)).
- **CLI & Job API (`actuator serve`):** `actuator run` accepts catalog IDs directly (`actuator run sft/qwen3-4b-qlora`), `actuator data generate --count` sets Q&A count per document, `actuator export --ollama` refuses existing Ollama names unless `--replace` is given, and every Job API request validates against the CLI parser (`GET /v0/jobs/options?kind=<kind>`). Removed unused `workflow` and `import-native-run` job kinds.

---

## v0.2.2

Core Actuator release focused on the first-time-user CLI, Python SDK, catalog recipes, notebooks, and scientific verification.

### Highlights
- **Self-contained extras & adapter-first workflows:** `actuator-train[cuda]` pulls the complete training stack (`[trl]` plus Triton/NF4/Liger/torchao). `actuator chat --compare`, `actuator export`, `actuator eval`, and `actuator push` accept `runs/<run>` and `runs/<run>/export-adapter` directly with single-model LoRA toggling and automatic 16-bit merge for GGUF/merged exports.
- **On-demand verified `llama.cpp` bootstrap:** First-time `actuator export ... --gguf` downloads and verifies pinned `llama.cpp` binaries (SHA-256) and converter scripts automatically, with file locking, atomic directory swaps, and offline mode support.
- **Automatic Hub dataset normalization:** Normalizes popular Hugging Face datasets (`HuggingFaceH4/no_robots`, `HuggingFaceH4/ultrafeedback_binarized`, `mlabonne/orpo-dpo-mix-40k`, ShareGPT, Alpaca, Dolly, vision image+text) before tokenization.
- **Honest verdicts & refusals:** Fixed greedy sanity narration counts, included model-load time in `explain --plain`, preserved structured gated-repo refusals (`code="gated_model"`), wired `--early-stop` to TRL's `EarlyStoppingCallback`, and cleaned up empty `--out` directories on pre-train failures.
- **Scientific verification:**
  - **7B gradient equality (`Qwen/Qwen2.5-7B-Instruct`, 392 LoRA tensors, 3 AdamW steps):** Verified Actuator's double-buffered `OffloadedCheckpoint` + `_DeviceStaging` rewrite is bit-for-bit identical (`0.0000e+00` diff, `cos = 1.000000000000`) under deterministic SDPA.
  - **2-seed Catastrophic Forgetting Study (`Qwen/Qwen2.5-7B-Instruct`, 12 runs on RTX 3090 24 GB, 541-prompt `lm-eval:ifeval`):** Published full honest comparison showing Tight Adaptive KL beats uncontrolled `lr=2e-4` (`+72` hits, `p = 1.76e-8`), while plain lower LR (`5e-5`) strictly dominates on short 64-step SFT — see [docs/forgetting-study.md](docs/forgetting-study.md).

> **Security correction (0.2.3):** The `0.2.2` notes overstated local isolation in `env:python-exec`. Local mode runs with your account permissions and can reach local files and the network; see `0.2.3` above and [docs/rl.md](docs/rl.md) for the exact boundaries and optional Docker isolation.

---

## v0.2.1

Introduced the `actuator-train` PyPI package name, closed the DPO and `--eval fast` performance gaps with model-agnostic Triton and PEFT optimizations, and hardened Studio and the desktop shell.

### Highlights
- **PyPI package rename (`actuator-train`):** Renamed the Python distribution to `actuator-train` while keeping `import actuator` and the `actuator` CLI unchanged. Added `actuator --version` / `-V` and tightened the source distribution (`sdist`) to ~1 MB.
- **DPO & `--eval fast` optimizations (model-agnostic):**
  - Single-pass no-grad Triton token NLL (`fused_token_nll`) skipping full-vocab backward/entropy work on DPO reference passes and in-process evaluation.
  - Zero-walk cached PEFT adapter toggling, deferred GPU scalar DPO metric flushes, 2-slot double-buffered CUDA activation staging, pre-computed right-padding hints for FlashAttention2 evaluation, and batched greedy sanity decoding with OOM backoff.
- **Measured impact on NVIDIA RTX 3090 (24 GB, 64 steps, matched against Unsloth `2026.11.9`):**
  - **`Qwen/Qwen2.5-7B-Instruct` DPO (196 layers, seed 0 / seed 1):**
    - Unsloth `2026.11.9` (`--no-eval`): `571.0 / 548.2 s` wall, `5.888 / 5.693 s` step, `16,406 / 16,402 MiB` VRAM.
    - Actuator `--no-eval`: **`516.5 / 515.4 s`** wall (`-9.5% / -6.0%`), **`5.872 / 5.672 s`** step (`-0.3% / -0.4%`), **`16,260 / 16,234 MiB`** VRAM (`-146 / -168 MiB`).
    - Actuator `--eval fast` (51-pair Verdict + 5 greedy EOS checks): **`549.9 / 547.3 s`** wall (faster than bare `--no-eval` Unsloth on both seeds; eval time cut **-43.2%**, `62.3s → 35.4s`), **`5.656 / 5.495 s`** step, `16,582 / 16,640 MiB` VRAM.
  - **`unsloth/Qwen3-4B-Base` QLoRA SFT (252 layers, seed 0):** `--eval fast` wall cut **-11.9%** (`202.2s → 178.2s`) and eval cut **-25.9%** (`53.0s → 39.2s`) with identical `187/200` improved Verdict.
- **Studio & Desktop hardening:** Verified receipt signatures across all server endpoints, added XSS-safe Markdown chat rendering, persistent per-run chat threads, schema-valid settings payloads, and graceful SSE stream shutdown.

---

## v0.2.0

Streamlined single-process post-training architecture across consumer GPUs, multi-GPU FSDP2 nodes, and Apple Silicon.

### Highlights
- **Single-process pipeline & opt-in rigor:** `--eval fast` loads the model once in target precision, scores original vs. trained weights via LoRA `disable_adapter()`, runs native training with rolling checkpoints (`save_total_limit: 2`), and saves adapters immediately — with `--eval strict`, `--eval judge:<model>`, `--canary`, `--strict-gate`, and `--no-eval` all opt-in.
- **Model-agnostic engine & pluggable backends:** Trait-based discovery of decoder layers, norms, and Gemma-style logit softcapping; generic `config.json` memory estimation; multi-GPU DDP and FSDP2 with Triton fused LoRA/norm/loss kernels kept active; one-flag engine swapping (`--engine actuator | unsloth | trl | mlx`).
- **Generation-aware Verdict:** Paired exact McNemar and Wilcoxon signed-rank tests with bootstrap 95% confidence intervals plus automatic greedy EOS and repetition-loop checks.
- **RL, alignment & distillation:** SFT, Vision SFT, DPO/KTO/ORPO, single-GPU QLoRA GRPO, experimental multi-GPU async GRPO, six built-in starter RL environments (`env:math-verify`, `env:python-exec`, `env:json-schema`, `env:tool-call`, `env:sql-exec`, `env:format-follow`), `vf:` verifiers, `harbor:` Docker sandboxes, LLM-as-a-judge rewards, and on/off-policy distillation.
- **Optional ML-native closed-loop control:** `SafetyGuard` (non-finite interlock, ZClip), `PreservationAnchor` (`--preserve-kl`, `--replay-mix`), and `AdaptiveKLController` (`--adaptive-kl`) with zero calibration passes.
- **Actuator Studio, CLI, SDK & Distribution Kit:** FastAPI + SSE server (`actuator serve` / `actuator ui`), React/TypeScript Web UI, Tauri 2 Desktop App, 0-second Compare Chat, 10-verb CLI, Python SDK, Colab notebooks, and production YAML recipes.
- **Verified RTX PRO 6000 (96 GB) baseline vs. Unsloth `2026.11.9` (64 steps, matched hyperparameters & layer counts):**
  - `unsloth/Qwen3-4B-Base` QLoRA (3 seeds, 252 layers): **`129.8s (-27.1%)`** wall, **`0.608s (-12.1%)`** step, **`3,944 MiB (-8.4%)`** VRAM (`--no-eval`).
  - `unsloth/Llama-3.1-8B` QLoRA (3 seeds, 224 layers): **`204.3s (-11.6%)`** wall, `0.703s` step (tie), **`7,146 MiB (-3.3%)`** VRAM (`--no-eval`).
  - `unsloth/Qwen3-4B-Base` LoRA (3 seeds, 252 layers): **`0.514s (-16.9%)`** step (`--no-eval`); **`169.1s (-6.4%)`** wall even with `--eval fast`.
  - `unsloth/gpt-oss-20b-BF16` LoRA (1 seed, 144 layers): **`511.7s (-4.0%)`** wall, **`1.090s (-30.5%)`** step (`--no-eval`); **`1.025s (-34.6%)`** step (`--eval fast`).
