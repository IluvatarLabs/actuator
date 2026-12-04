# Desktop App & Web UI

Train models on your own files, PDFs, or datasets without opening a terminal — or connect the same interface to a remote Linux GPU workstation.

---

## 1. Actuator Desktop App (Windows, macOS, Linux)

Actuator Desktop is a lightweight native **Tauri 2** application bundling the complete React + TypeScript interface and first-launch PDF/DOCX document extraction out of the box (download from [GitHub Releases](https://github.com/IluvatarLabs/actuator/releases/latest)):

- **Windows:** `.exe` NSIS installer (~1.8 MB; uses local NVIDIA GPU / WSL2 or connects to a remote GPU server)
- **macOS (Apple Silicon):** `.dmg` installer (~4.0 MB; native Apple Silicon MLX training + remote GPU attach)
- **Linux:** `.deb` (~3.2 MB) and portable `.AppImage` packages

### Native Desktop Features

- **Keep training on window close:** Closing the window minimizes to your system tray / Dock while training finishes cleanly in the background.
- **Sleep prevention:** Prevents your laptop or desktop from sleeping during active runs.
- **Zero broken buttons:** Document extraction (`markitdown`) is bundled by default, and heavy optional add-ons (`mergekit`, `heretic`, `llm-compressor`, `unsloth`, `harbor`) install with **one click** directly inside the app with live progress — no `pip install` or `git clone` prompts.

---

## 2. Launching the Browser Web UI (`actuator ui`)

Prefer running from an existing Python install or on a headless GPU box?

```bash
pip install "actuator-train[app] @ git+https://github.com/IluvatarLabs/actuator.git"
actuator ui
```

Actuator starts its local **FastAPI + Server-Sent Events (SSE)** server and opens the exact same interface in your browser. Everything stays local on your machine; nothing is sent to third-party servers.

---

## 3. Guided Workflow: Setup → Training → Results → Chat → Export

The workspace organizes your work cleanly under **Projects → Runs + Examples**, following five linear stages:

1. **Setup:**
   - Upload local `.jsonl`, `.json`, `.csv`, `.parquet`, `.txt`, `.pdf`, or `.docx` files directly (streamed via binary `multipart/form-data` upload — Parquet and large files work without memory bloat).
   - Or paste Q&A pairs interactively with the built-in **Q&A Pair Editor**, or enter a Hugging Face dataset ID.
   - Or drop PDFs / Markdown company docs — Actuator auto-detects your installed Ollama or local model to synthesize Q&A training rows.
   - Pick from curated open-weight models (Qwen3, Llama 3.1/3.2, Gemma 4, Qwen3.5, Mistral, Vision models) or type any Hugging Face model ID.
   - Power users can expand the collapsible **Inspector** to tune any preset, engine (`actuator`, `unsloth`, `trl`, `mlx`), LoRA rank, learning rate, or preservation control toggle — or copy the exact generated YAML recipe.
2. **Training:**
   - Live SSE-streamed loss curves, step timing, GPU VRAM usage, and incremental logs.
   - Stop cleanly at any step without losing weights (rolling checkpoints remain resumable).
   - If a hardware or config issue arises, clickable **Remedy buttons** apply the fix in one click (e.g., switching to 4-bit QLoRA or lowering batch size).
3. **Results (The Verdict):**
   - Plain-English Before/After Verdict banner (green improved / yellow inconclusive / red regressed), paired statistics, EOS/repetition health check, and side-by-side held-out replies.
   - **Multi-Run Compare:** Compare loss curves, peak VRAM, and Verdicts across multiple runs in the same project.
4. **Instant Compare Chat:**
   - Streams tokens live via SSE.
   - Keeps **one base model warm in memory** and toggles the LoRA adapter (`disable_adapter()` / `enable_adapter()`) for **0-second side-by-side Compare Chat** in 1× VRAM.
   - Works even on regressed or inconclusive runs so you can inspect directly what changed.
5. **Export:**
   - One-click export to **GGUF + Ollama**, **vLLM (FP8 / W4A16)**, **MLX**, **LoRA Adapter**, or **Hugging Face Hub**.

---

## 4. Connecting to a Remote GPU Server

Run Actuator Desktop on your Mac or Windows laptop while executing GPU training on a remote Linux server (home workstation, university cluster, or cloud VM):

### On the GPU Machine

```bash
actuator serve --host 127.0.0.1 --port 8765
```

Note the startup URL and access token printed in the terminal.

### Forward the Port via SSH (Recommended)

```bash
ssh -L 8765:127.0.0.1:8765 you@your-gpu-server
```

Then either:
- Open **Hardware & Remote** in the sidebar of **Actuator Desktop** and enter `http://127.0.0.1:8765` + your server token, **or**
- Paste the URL directly into your local browser.
