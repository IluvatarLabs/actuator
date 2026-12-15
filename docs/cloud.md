# Cloud & Docker Deployment

Run Actuator on a free Google Colab GPU, in a Docker container, on RunPod, Modal, Hugging Face Jobs, Vast.ai, or any rented Linux NVIDIA server (Nebius, Shadeform, Fluid, or your own GPU workstation) — with the same paired Before/After Verdict, Compare Chat, and one-click export downloads.

Ready-to-run manifests and scripts live in [deploy/](../deploy/README.md).

---

## 1. Google Colab (Free 15 GB GPU)

Zero setup required. Open the Studio notebook in Google Colab and click **Runtime → Run all**:

- **[Launch Actuator Studio on a Free Colab GPU](../notebooks/00-actuator-studio-colab.ipynb)** — installs `actuator-train[cuda,app,documents]`, verifies the GPU, starts `actuator serve` behind a per-session secret token, and opens the full Actuator Studio UI via Colab's built-in port proxy.
- **Need a scripted walkthrough?** Browse all 12 notebooks in [notebooks/](../notebooks/README.md) covering QLoRA SFT, Gemma 4 Vision, DPO, GRPO math/tool-calling RL, PDF-to-model, abliteration, and engine swaps.
- **Save your model before closing the tab:** Colab disks reset when idle. Open your run's **Export** stage in Actuator Studio and click **Download** beside each finished export (a single `.gguf` file downloads directly; adapters and merged folders download as a `.zip`), or click **Push to Hugging Face**.

---

## 2. Docker (Any NVIDIA GPU Server)

Build the lean GPU image from the repository root with [deploy/Dockerfile](../deploy/Dockerfile) and [deploy/entrypoint.sh](../deploy/entrypoint.sh):

```bash
# Default: PyTorch CUDA 13.0 build (NVIDIA driver R580 or newer, including Blackwell)
docker build -f deploy/Dockerfile -t actuator-studio:latest .

# For hosts with a CUDA 12 NVIDIA driver:
docker build -f deploy/Dockerfile --build-arg UV_TORCH_BACKEND=cu126 -t actuator-studio:cu126 .
```

### Launch Actuator Studio

```bash
docker run --rm --gpus all \
  -p 8765:8765 \
  -v "$PWD/workspace:/workspace" \
  -e ACTUATOR_SERVER_TOKEN="replace-with-a-strong-token" \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  actuator-studio:latest
```

Then open `http://<server-host>:8765/?token=replace-with-a-strong-token` in your browser (or leave `ACTUATOR_SERVER_TOKEN` unset so `actuator serve` generates a random bearer token and prints the URL on startup).

### Run a One-Off CLI Command

Any arguments passed after the image name bypass `actuator serve` and run directly inside the container:

```bash
docker run --rm --gpus all \
  -v "$PWD/workspace:/workspace" \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  actuator-studio:latest \
  actuator train example:tiny-sft --model Qwen/Qwen3-4B --out /workspace/runs/tiny-sft
```

### Environment Variables & Storage

| Variable | Default in Container | Purpose |
| --- | --- | --- |
| `HF_HOME` | `/workspace/.cache/huggingface` | Persistent cache for downloaded base models and datasets |
| `ACTUATOR_HOME` | `/workspace/runs` | Default root directory for Studio projects, runs, and exports |
| `ACTUATOR_ROOT` | *(falls back to `ACTUATOR_HOME`)* | Explicit `--root` passed to `actuator serve` |
| `PORT` | `8765` | HTTP port bound by `actuator serve` |
| `ACTUATOR_SERVER_TOKEN` | *(auto-generated if empty)* | Bearer token required to open Actuator Studio or call the Job API |
| `HF_TOKEN` | *(optional)* | Needed only for gated models or pushing to Hugging Face Hub |

---

## 3. RunPod

Actuator includes a RunPod Hub pod manifest at [deploy/runpod/hub.json](../deploy/runpod/hub.json) and a full walkthrough in [deploy/runpod/README.md](../deploy/runpod/README.md):

1. Deploy using the container image with HTTP port `8765`, TCP port `22`, and a persistent volume mounted at `/workspace`.
2. Optionally set `ACTUATOR_SERVER_TOKEN` and `HF_TOKEN` in the pod's environment variables.
3. Open RunPod's port `8765` HTTP link with `/?token=<your-token>` (if you left `ACTUATOR_SERVER_TOKEN` blank, copy the generated `token=...` value from the Pod Logs).
4. After training and exporting, click **Download** beside any finished export in Studio's **Export** stage — no SFTP required.

---

## 4. Modal (Serverless Per-Second GPUs)

Run one-shot Actuator jobs on Modal with [deploy/modal_actuator.py](../deploy/modal_actuator.py). It builds a `uv`-cached CUDA image, mounts a persistent `actuator-workspace` Modal Volume at `/workspace` (caching Hugging Face weights, rolling checkpoints, and run artifacts across runs), runs `actuator train`, and prints the plain-English Verdict:

```bash
pip install modal
modal setup

# Run on a 24 GB A10G (pass --gpu L40S or any Modal GPU string to scale up)
modal run deploy/modal_actuator.py \
  --data example:tiny-sft \
  --model Qwen/Qwen3-4B \
  --gpu A10G
```

Useful options:

- `--goal sft|preference|distill|es|circuit-breaker` and `--steps <N>`
- `--extra-args "--fast --strict-gate"` to forward any `actuator train` flags
- `--hf-secret huggingface-secret` to attach a Modal secret containing `HF_TOKEN`
- `--push-repo owner/model` (and optional `--push-public`) to push the trained model straight to Hugging Face Hub

---

## 5. Hugging Face Jobs

[deploy/hf_jobs_train.py](../deploy/hf_jobs_train.py) is a standalone inline-dependency `uv` script (`# /// script`) runnable directly on managed Hugging Face Jobs GPUs:

```bash
# Log in once so --secrets HF_TOKEN forwards your token
hf auth login

# Train and print the plain-English Verdict
hf jobs uv run --flavor a10g-small --secrets HF_TOKEN -- \
  deploy/hf_jobs_train.py \
  example:tiny-sft --model Qwen/Qwen3-4B --fast

# Train and push the finished model directly to a private Hub repository
hf jobs uv run --flavor a10g-small --secrets HF_TOKEN -- \
  deploy/hf_jobs_train.py \
  --push-repo your-user/qwen3-4b-tuned \
  example:tiny-sft --model Qwen/Qwen3-4B
```

Every argument after the script path (other than `--push-repo` and `--push-public`) is forwarded verbatim to `actuator train`. Because Hugging Face Jobs disks are ephemeral, pass `--push-repo` whenever you want to keep the trained model.

---

## 6. Vast.ai

You can run Actuator on Vast.ai either with the Docker image above or inside any `vastai/pytorch` GPU instance:

1. **Docker template:** set the image to your built `deploy/Dockerfile` image, expose HTTP port `8765`, mount persistent storage at `/workspace`, and set `ACTUATOR_SERVER_TOKEN` (optional).
2. **Existing `vastai/pytorch` instance:** SSH in and install Actuator directly:
   ```bash
   pip install "actuator-train[cuda,app,documents]"
   actuator serve --host 127.0.0.1 --port 8765 --root /workspace/runs
   ```
   *(If the host driver is CUDA 12 rather than R580+, clone the repo and run `sh scripts/install.sh --source .` so it selects the matching `cu126` PyTorch build automatically.)*
3. Forward port `8765` over SSH (`ssh -L 8765:127.0.0.1:8765 -p <port> root@<host>`) and open the URL printed by `actuator serve` in your local browser or Actuator Desktop.

---

## 7. Nebius, Shadeform, Fluid, and Any Linux GPU Server

On any Ubuntu/Debian GPU VM from Nebius, Shadeform, Fluid, Lambda, or your own workstation:

### Install

```bash
# Drivers supporting CUDA 13 (R580 or newer)
python3 -m venv ~/actuator-venv && source ~/actuator-venv/bin/activate
pip install "actuator-train[cuda,app,documents]"

# Or auto-detect any CUDA 12 / CUDA 13 driver and pre-install llama.cpp GGUF tools
git clone https://github.com/IluvatarLabs/actuator.git
cd actuator
sh scripts/install.sh --source .
```

### Connect From Your Laptop (Recommended: SSH Tunnel)

Keep `actuator serve` bound to loopback on the GPU server and forward port `8765` over SSH:

```bash
# On the GPU server
actuator serve

# On your laptop
ssh -L 8765:127.0.0.1:8765 you@your-gpu-server
```

Then either paste the authenticated URL printed by `actuator serve` into your laptop's browser, or attach **Actuator Desktop** via **Library › This Computer › Train on Another Computer** (see [Desktop App & Web UI — Train on Another Computer](desktop.md#5-train-on-another-computer)).

### Direct Remote Access (When Behind a Provider Proxy or Private VPC)

If your cloud provider exposes an authenticated HTTPS proxy for port `8765` (such as RunPod or a private Tailscale/VPN network), opt in explicitly with `--allow-remote`:

```bash
ACTUATOR_SERVER_TOKEN="replace-with-a-strong-token" \
  actuator serve --host 0.0.0.0 --port 8765 --root /workspace/runs --allow-remote
```

Every completed export (GGUF, LoRA adapter, merged model, or MLX) can be downloaded straight to your laptop from Studio's **Export → Download** button without leaving the browser or desktop app.
