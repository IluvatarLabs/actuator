# Desktop App & Web UI

Train a model on your own data without opening a terminal, verify whether it improved, chat with it, and export it. Run locally or attach to a remote GPU machine.

## 1. Install the Desktop App

Download the installer from [GitHub Releases](https://github.com/IluvatarLabs/actuator/releases/latest):

- **macOS (Apple Silicon, macOS 14+):** `.dmg` — drag **Actuator** to **Applications**. Because public builds are ad-hoc signed rather than notarized with an Apple Developer ID, macOS blocks the first open: try to open **Actuator** once, then go to **System Settings › Privacy & Security**, scroll to **Security**, and click **Open Anyway** (or run `xattr -dr com.apple.quarantine /Applications/Actuator.app` in Terminal).
- **Windows:** `.exe` — because the Windows installer is unsigned, Windows SmartScreen displays **"Windows protected your PC"** the first time you run it. Click **More info** and then **Run anyway** to install Actuator.
- **Linux:** `.deb` or `.AppImage`

### First Launch

First launch requires internet access. Actuator creates an isolated Python environment and installs `actuator-train` and `actuator-studio` into its own data folder without touching any existing Python installation. A status strip at the top shows live progress.

If setup fails, the strip prints the cause (no internet, unpublished version, low disk space, or the last installer error line) with **Try Again** and **Copy Diagnostics**. Opening Actuator again focuses the existing window.

### Install the Training Engine (Once per Machine)

On a fresh machine, **New Training Run** prompts you to install the Training Engine and shows the download size. It provides everything required to train, evaluate, chat, and export.

1. Click **Install the Training Engine**, then **Install**.
2. Click **Show Log** to inspect live output. You can close the dialog while the install continues.
3. Click **Continue** when installation finishes.

You can also manage add-ons anytime under **Library › Add-ons**, or click **Train on Another Computer...** to use a remote GPU (section 5).

## 2. Train Your First Model

1. Click **New Training Run** in the sidebar (⌘N on macOS, Ctrl+N on Windows/Linux).
2. Click **Try the Sample** to load 128 built-in Q&A examples.
3. Review **Run Preview**, which shows the selected engine, planned duration, held-out count, and memory estimate.
4. Click **Start Training** (⌘↵ on macOS, Ctrl+Enter on Windows/Linux).

The **Training** view displays live progress, loss curves (**Smooth** and **Heavy** toggle smoothing), and recent rollout answers with scores for RL runs. External-agent runs display the loopback proxy address (`Your agent talks to:`) with a **Copy** button.

- **Stop and Keep:** Stops after the current step, evaluates the model saved so far, and records the stop step.
- **Cancel Training:** Stops immediately without producing a final model. Saved rolling checkpoints remain on disk for **Resume**.

### Loading Your Own Data

Drop a file anywhere on the window or open the **Choose...** menu on Setup:

- **Choose File...**: JSONL, JSON, CSV, Parquet, or plain text.
- **Type Examples**: Enter prompt/answer pairs one at a time.
- **Paste a File's Text**: Paste JSONL, CSV, or plain text directly.
- **From Hugging Face...**: Enter a Hugging Face dataset ID, a Verifiers (`vf:`) or Harbor (`harbor:`) spec, or load a catalog recipe.
- **From an Environment...**: Pick a built-in RL environment or **Your own environment server** (`openenv:`) via HF Space URL, local address (`http://127.0.0.1:8000`), or Docker image (`docker://image`). Click **Check Environment** to test oracle, empty, and cheat probes before training (**Passed**, **Partly checked**, **Can be gamed**, or **Broken**).
- **Write Examples from Documents...**: Generate Q&A rows from PDF, Word, Markdown, or text files using a local model (Ollama or downloaded Hugging Face model).
- **Agent Tasks...**: Train or optimize agents such as Pi or OpenCode (see below).

Runs are grouped into projects named after their dataset in the sidebar.

### What It Learns & Compatibility Checks

Under **What It Learns**, leave **Chosen from your examples (default)** for automatic detection, or select a goal directly, including **Learning from hints in your examples** (`--goal self-distill`).

As you change settings, **Run Preview** validates compatibility before any downloads start:

- Automatic adjustments (such as freezing MoE routers or disabling fused LoRA for merge-aware training) appear as plan notes.
- Risky settings appear as warning cards with one-click fixes.
- Hard conflicts (such as 4-bit weights with merge-aware training, or a veto rubric without a deterministic checker) mark the run **Won't start** and provide one-click fixes in place.

### Agent Tasks

Switch to the **Agent Tasks** tab beside **Examples & Files** on Setup.

> **Linux + Docker 28+ required for agent-task containers:** Containerized agent runs (task screening, rollouts, harness refinement, co-optimization, and evaluation) run only on **Linux with Docker Engine 28.0 or newer**. On macOS and Windows, **Start** stays disabled with a notice; regular training and Mac MLX are unaffected, and you can attach to a Linux host via **Train on Another Computer** (section 5).

- **Start from a recipe:** Lists ready-made harness recipes and local compatibility. Click **Use** to populate the form or **Open Recipe...** for YAML editing.
- **Tasks:** Select a Harbor dataset or click **Choose Folder...** for local tasks.
- **Agent harness:** Choose Pi, OpenCode, Hermes, or Codex (with pinned versions).
- **What to improve:** **The Model** (LoRA adapter; requires NVIDIA GPU), **The Harness** (**Rewrite Instructions** or **Teach Skills**; CPU/Linux OK), or **Both** (alternates and compares against equal-budget model-only training).
- **Reflection model:** Model and optional endpoint URL that proposes harness edits.

**Before This Can Run Here** lists missing prerequisites (add-ons, Docker, API keys, or model servers) with fix actions such as **Install All Agent Add-ons...**. Tasks run in offline Docker containers with no internet or host access, reaching only the model through Actuator's relay.

The Verdict reports before/after success rate, cost per task, behavior checks, and (for **Both**) each component's contribution. **Export** provides the adapter, harness diff (**Copy Changes**), or a combined bundle. See the [Agent Harnesses guide](harness.md).

### More Settings

- **Basic** shows core options.
- **Advanced** exposes **Protect what it knew** (`--agem`, disabled on MLX), **FP8 Training** (`tensorwise` / `rowwise`), **Quantization-Aware Training**, and **QAT Warmup Steps** (NVIDIA CUDA).
- **All** opens the Inspector with every `actuator train` option.

In **Settings › For Experts**:
- **Show Every Setting:** Displays CLI flags, exact commands under action buttons, and detailed GGUF metrics (KLD, perplexity delta, timing).
- **Allow Refusal Removal (Abliteration):** Locked off by default; requires confirmation to unlock in Studio (CLI `actuator abliterate` remains available directly).
- **Allow Vocabulary Trimming:** Locked off by default and enforced server-side across all job types because removed tokens cannot be generated on other topics; takes effect immediately once confirmed.
- **Allow AI Coding Assistants on This Computer (MCP):** Off by default (see section 6).

## 3. Read the Verdict

After training completes, **Verdict** compares your trained model against the base model on held-out examples. Both models also answer sample prompts greedily to catch blank output, repetition loops, unreadable text, leaked tool-call tags, or missing EOS tokens. Failing that check flags the run and prevents a "better" verdict.

- **Held-Back Examples:** Inspect expected answers and side-by-side replies (**Raw** shows exact text), filtered by Better, Same, or Worse.
- **Ask Both in Chat:** Opens Compare Chat with the base and trained models.
- **The numbers behind it:** Displays mean delta, p-value, **Bits per byte (lower is better)**, **Shortcut check** results (when integrity audit runs), and **By group** breakdowns (`eval_name`).
- **Re-score with Another Checker...:** On reward-scored runs, re-grades saved held-out answers with another verifier (`env:math-verify`, `judge:<model>`, or `file.py:function`) with no GPU or model load.

Automatic held-out splits activate at 30+ distinct examples (10%, min 5, max 200). If a receipt's file digests fail verification, the Verdict displays *Record does not verify* and withholds metrics.

### Compare and Iterate

- **Train Again:** Clones the run's data and settings into a new run.
- **Compare Runs** (⌘D on macOS, Ctrl+D on Windows/Linux): Diffs settings, training curves, and per-example outcomes.
- A project's **New Run** menu also provides **Search**, **Judge on Another Test**, **Merge Models**, **Build a Pipeline** (catalog browser, visual block editor for `steps:` pipelines, YAML editor for `stages:` and single-stage recipes), and **Remove Refusals** (once unlocked).

## 4. Chat and Export

### Chat

The **Chat** view talks directly to the run's saved model (requires the Training Engine). Enable **Compare with Original** for side-by-side replies. Use **Copy**, **Regenerate**, **New Chat**, system prompts, and image uploads for vision models.

### Export

The **Export** view lists supported export targets and estimated sizes:

- **Make a Smaller Copy:** Launches a multi-stage compression run (GGUF sized to VRAM, Apple Silicon MLX, or vLLM) that merges LoRA, quantizes weights, and checks quality on held-out examples.
- **Add to Ollama:** Registers the GGUF in [Ollama](https://ollama.com) (prompts before overwriting an existing name) and displays the `ollama run` command.
- **Save the File / More Formats / Push to Hugging Face:** Direct file export or Hub upload (sign in under **Settings** first).

**Smaller Copies of This Run** and **Exports of This Run** list finished artifacts with verdict summaries, sizes, and **Show in Finder** (or file manager / path **Copy**). Finished GGUFs show top-token agreement, memory fit, optional long-context/agent metrics, and (with **Show Every Setting**) KLD, perplexity delta, and timing. Vocabulary-trimmed exports display a warning noting that agreement covers kept tokens only.

In browser mode (`actuator ui`, Colab, SSH) or when connected to a remote machine, click **Download** beside any finished export. Single GGUF files download directly; folders (adapters, merged weights, MLX, multi-GGUF) download as a `.zip`.

### Shrink a Model

Open **Shrink a Model** from the sidebar (or **New Run**) to compress any trained run, local folder, or Hugging Face model, or to audit an existing quantized file:

- **Make a Smaller Copy:** Choose a model plus optional calibration (**Tune it on**) and evaluation (**Check it on**) data. Pick **Use a Recipe** (with **Change These Steps** to customize) or **Choose the Steps** to compose rotation, MoE pruning, GGUF/MLX/vLLM export, **Recover Quality (EoRA)**, and quantized evaluation. Live compatibility checks validate the pipeline before downloading.
- **Check One You Have:** Compare any `.gguf`, folder, or HF model against its 16-bit base to get next-token agreement, first-32-token match, KLD, sanity checks, size, speed, and optional long-context or agent scores.
- **Resume and add-ons:** Interrupted multi-stage pipelines resume from the last completed stage. Studio detects missing add-ons such as **vLLM Quantization** or **vLLM** and offers one-click install.

## 5. Train on Another Computer

Run the app on your laptop while a remote GPU machine handles training.

### On the GPU Computer

```bash
pip install actuator-studio
actuator serve
```

Copy the printed URL and bearer key (`token=...`). Keep the key private.

### Connect from Your Laptop

Forward port `8765` over SSH:

```bash
ssh -L 8765:127.0.0.1:8765 you@your-gpu-server
```

Then either:
- In the Desktop App, go to **Library › This Computer › Train on Another Computer**, enter `http://127.0.0.1:8765` and the token, and click **Connect**. Use **Use This Computer** to switch back.
- Or open the printed `actuator serve` URL directly in your browser.

Exports stay on the remote machine; use **Download** in the **Export** view to copy them to your laptop.

## 6. Settings, Storage, and AI Coding Assistants (MCP)

Open **Settings** from the sidebar (⌘, on macOS, Ctrl+, on Windows/Linux):

- **Hugging Face:** Sign in with an access token for gated models and Hub pushes.
- **Offline:** Disables network downloads; uses only local models and datasets.
- **Storage:** Configure folders for downloaded models (default `~/.cache/huggingface/hub`) and projects/runs (default `~/Actuator`). Changing a folder does not move existing files; click **Restart Now** when idle to apply.
- **For Experts:**
  - **Show Every Setting:** Shows CLI flags and commands across the UI.
  - **Allow Refusal Removal (Abliteration):** Locked off by default; requires confirmation.
  - **Allow Vocabulary Trimming:** Locked off by default; enforced server-side.
  - **Allow AI Coding Assistants on This Computer (MCP):** Off by default (or enable per-session via `actuator serve --mcp`). Displays `claude mcp add` and `codex mcp add` commands for the `actuator mcp` stdio bridge, which auto-discovers the server after restarts without storing ports or tokens.
    - **Allowed:** Inspect hardware, models, recipes, and options; validate recipes and preview runs; check RL environments (`POST /v0/env/check`); start, stop, or cancel jobs; read logs, metrics, verdicts, and receipts; re-score saved answers; install the Training Engine.
    - **Blocked:** Changing settings, Hugging Face login/logout, deleting runs or models, renaming projects, and opening Chat. All routes outside the allowlist are refused.
- **About:** Displays versions and **Check for Updates**.

App-managed Python and logs live in:
- **macOS:** `~/Library/Application Support/ai.iluvatarlabs.actuator`
- **Windows:** `%APPDATA%\ai.iluvatarlabs.actuator`
- **Linux:** `~/.local/share/ai.iluvatarlabs.actuator`

`uv` stores its download cache in `~/.cache/uv` on macOS and Linux.

### Updating

Install the new release over the existing app. On first launch, it updates its internal Actuator environment (keeping add-ons, projects, and settings). If a run is active during an update, Actuator asks whether to wait for it to finish or cancel it (keeping checkpoints for **Resume**).

## 7. Closing and Quitting

Closing the window never stops an active run.

- **macOS:** Closing hides the window; click the Dock icon or **Show Actuator** in the menu bar to reopen.
- **Windows and Linux:** Closing quits when idle. While a run is active, Actuator prompts to **Keep Running** (hides to tray or minimizes) or **Stop and Quit**.
- **Quitting during a run:** ⌘Q, Ctrl+Q, or **Quit Actuator** asks before cancelling active runs (checkpoints remain for **Resume**). Force-quit or macOS Dock Quit leaves active runs running; Actuator reconnects on next launch.

Actuator prevents automatic system sleep while a run is active, shows progress on the Dock/taskbar icon, and sends a notification when a background run completes.

## 8. Troubleshooting

- **First launch or update failed:** Fix the reported issue (internet or disk space) and click **Try Again**.
- **Server failed to start:** Click **Try Again**, or click **Copy Diagnostics** (keys stripped) to attach logs to a [GitHub issue](https://github.com/IluvatarLabs/actuator/issues).
- **Server unresponsive:** The app retries automatically while active runs continue.
- **Run failed or hit OOM:** Check the Verdict or run screen for the error and last saved checkpoint step. Click **Resume** once memory is free, or **Train Again** with **Low memory** enabled or a smaller model. Damaged newest checkpoints are skipped automatically.
- **Missing add-on:** Actuator names the add-on and offers one-click installation.

## 9. Use in a Browser (`actuator ui`)

Run Actuator Studio directly in a browser without the desktop installer:

```bash
pip install actuator-studio
actuator ui
```

The server binds to localhost and requires its generated bearer key on every request. After changing storage folders in browser mode, stop (`Ctrl-C`) and restart `actuator ui`.
