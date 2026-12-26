# Cloud & Docker Deployment

Run Actuator on Google Colab, Docker, RunPod, Modal, Hugging Face Jobs, Vast.ai, or any Linux NVIDIA server (Nebius, Shadeform, Fluid, or your own GPU box). Every deployment produces the same paired Before/After Verdict, Compare Chat, and export downloads.

## Deploy Kit Files

| File | Purpose |
| --- | --- |
| [`deploy/Dockerfile`](../deploy/Dockerfile) | Lean Python 3.12 NVIDIA GPU container installing `actuator-train[cuda,app,documents]` via pinned `uv` |
| [`deploy/entrypoint.sh`](../deploy/entrypoint.sh) | Starts `actuator serve` on `0.0.0.0:8765` with `--allow-remote` (plus optional `PUBLIC_KEY` `sshd`), or execs custom CLI args |
| [`deploy/runpod/hub.json`](../deploy/runpod/hub.json) | RunPod Hub pod manifest (`8765/http`, `22/tcp`, persistent `/workspace`, `HF_TOKEN` & `ACTUATOR_SERVER_TOKEN`) |
| [`deploy/modal_actuator.py`](../deploy/modal_actuator.py) | Standalone Modal GPU app with persistent `actuator-workspace` volume and Verdict output |
| [`deploy/hf_jobs_train.py`](../deploy/hf_jobs_train.py) | Zero-setup inline-dependency UV script (`# /// script`) for `hf jobs uv run` with optional Hub push |

## 1. Google Colab (Free 15 GB GPU)

Open the Studio notebook in Google Colab and run **Runtime → Run all**:

- **[Launch Actuator Studio on a Free Colab GPU](../notebooks/00-actuator-studio-colab.ipynb):** Installs `actuator-train[cuda,app,documents]`, verifies the GPU, starts `actuator serve` with a per-session token, and opens Actuator Studio via Colab's port proxy.
- **Scripted walkthroughs:** Browse the [notebooks/](../notebooks/README.md) directory for QLoRA SFT, Gemma 4 Vision, DPO, GRPO math and tool-calling RL, PDF-to-model, abliteration and Spellbreaker safety, packed-GGUF 8 GB streaming, specialists, on-policy distillation, and engine swaps.
- **Keep your model:** Colab disks reset when idle. Click **Download** beside a finished export in Studio's **Export** view (single `.gguf` files download directly; folders download as `.zip`), or click **Push to Hugging Face**.

## 2. Docker (Any NVIDIA GPU Server)

Build the GPU image from the repo root using [deploy/Dockerfile](../deploy/Dockerfile) and [deploy/entrypoint.sh](../deploy/entrypoint.sh):

```bash
# Default: PyTorch CUDA 12.6 build (runs on CUDA 12 and CUDA 13 drivers)
docker build -f deploy/Dockerfile -t actuator-studio:latest .

# For Blackwell GPUs (NVIDIA driver R580 or newer) or vLLM:
docker build -f deploy/Dockerfile --build-arg UV_TORCH_BACKEND=cu130 -t actuator-studio:cu130 .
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

Open `http://<server-host>:8765/?token=replace-with-a-strong-token` in your browser. If `ACTUATOR_SERVER_TOKEN` is unset, `actuator serve` generates a random token and prints the URL on startup.

### Run a One-Off CLI Command

Arguments passed after the image name bypass `actuator serve` and execute directly:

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
| `HF_HOME` | `/workspace/.cache/huggingface` | Persistent cache for downloaded models and datasets |
| `ACTUATOR_HOME` | `/workspace/runs` | Root directory for Studio projects, runs, and exports |
| `PORT` | `8765` | HTTP port bound by `actuator serve` |
| `ACTUATOR_SERVER_TOKEN` | *(auto-generated if empty)* | Bearer token for Studio and the Job API |
| `HF_TOKEN` | *(optional)* | Required only for gated models or Hub pushes |

## 3. RunPod

### Deploy a Pod

- **RunPod Hub Template:** [deploy/runpod/hub.json](../deploy/runpod/hub.json) follows RunPod Hub's `.runpod/hub.json` manifest format (`type: "pod"`, `category: "training"`, HTTP `8765`, SSH `22`, persistent `/workspace`). To publish on RunPod Hub, place it at `.runpod/hub.json` alongside `deploy/Dockerfile` and `deploy/entrypoint.sh`, link the repo in **RunPod Console → Hub**, and create a GitHub Release.
- **Custom Pod Template:** Push your built image (`docker build -f deploy/Dockerfile -t <your-registry>/actuator-studio:latest . && docker push <your-registry>/actuator-studio:latest`; default `cu126` runs on CUDA 12 and CUDA 13 drivers; add `--build-arg UV_TORCH_BACKEND=cu130` for Blackwell/R580+), then configure in **RunPod Console → Templates → New Template**:
  - **Container Disk:** `30 GB` · **Volume Disk:** `50 GB` (or larger for 14B–70B models) · **Volume Mount Path:** `/workspace`
  - **Ports:** HTTP `8765`, TCP `22`
  - **Environment:** `HF_HOME=/workspace/.cache/huggingface`, `ACTUATOR_HOME=/workspace/runs`, optional `HF_TOKEN`, optional `ACTUATOR_SERVER_TOKEN` (leave blank to auto-generate).

### Connect, Persist & Download Exports

When the pod boots, `deploy/entrypoint.sh` starts `actuator serve --host 0.0.0.0 --port 8765 --root /workspace/runs --allow-remote` (and `sshd` with `/workspace` env inheritance when RunPod injects `PUBLIC_KEY`):

- **Browser Studio:** Open RunPod's port `8765` HTTP Service URL with `/?token=<your-token>` (or copy the generated `token=...` from **Pod Logs** if unset). Keep the token URL private: anyone with it can submit jobs and download files.
- **Actuator Desktop over SSH:** Forward port `8765` (`ssh -L 8765:127.0.0.1:8765 root@<pod-ssh-host> -p <ssh-port>`) and connect via **Library › This Computer › Train on Another Computer** using `http://127.0.0.1:8765` and your bearer token.
- **Persistent `/workspace`:** Model caches, training runs, rolling checkpoints (`actuator resume`), receipts, and exports persist across pod restarts and on RunPod Network Volumes.
- **Retrieve models without SFTP:** Click **Download** beside any finished export in Studio's **Export** stage (single `.gguf` files download directly; adapters and merged models download as `.zip`), or click **Push to Hugging Face** / run `actuator push /workspace/runs/<run> --repo owner/model` over SSH.

## 4. Modal (Serverless Per-Second GPUs)

Run one-shot jobs on Modal with [deploy/modal_actuator.py](../deploy/modal_actuator.py). It builds a `uv`-cached CUDA 12.6 image (set `UV_TORCH_BACKEND=cu130` for Blackwell), mounts a persistent `actuator-workspace` Volume at `/workspace` (keep `--out` inside `/workspace`), runs `actuator train`, and prints the Verdict:

```bash
pip install modal
modal setup

# Run on a 24 GB A10G (pass --gpu L40S or any Modal GPU string to scale up)
modal run deploy/modal_actuator.py \
  --data example:tiny-sft \
  --model Qwen/Qwen3-4B \
  --gpu A10G
```

Useful flags:
- `--goal sft|preference|distill|es|circuit-breaker` and `--steps <N>`
- `--extra-args "--fast --strict-gate"` to forward any `actuator train` flags
- `--hf-secret huggingface-secret` to attach a Modal secret with `HF_TOKEN`
- `--push-repo owner/model` (and optional `--push-public`) to push directly to Hugging Face Hub

## 5. Hugging Face Jobs

[deploy/hf_jobs_train.py](../deploy/hf_jobs_train.py) is a standalone inline-dependency `uv` script (`# /// script`, pinned to PyTorch's CUDA 12.6 index so CUDA 12 and CUDA 13 flavors work out of the box):

```bash
# Log in once so --secrets HF_TOKEN forwards your token
hf auth login

# Train and print the plain-English Verdict
hf jobs uv run --flavor a10g-small --secrets HF_TOKEN -- \
  deploy/hf_jobs_train.py \
  example:tiny-sft --model Qwen/Qwen3-4B --fast

# Train and push directly to a private Hub repository
hf jobs uv run --flavor a10g-small --secrets HF_TOKEN -- \
  deploy/hf_jobs_train.py \
  --push-repo your-user/qwen3-4b-tuned \
  example:tiny-sft --model Qwen/Qwen3-4B
```

Arguments after the script path (besides `--push-repo` and `--push-public`) forward verbatim to `actuator train`. Because HF Jobs disks are ephemeral, pass `--push-repo` to save the trained model.

## 6. Vast.ai

Run Actuator on Vast.ai using either the Docker image above or an existing `vastai/pytorch` instance:

1. **Docker template:** Use your built `deploy/Dockerfile` image, expose HTTP port `8765`, mount persistent storage at `/workspace`, and optionally set `ACTUATOR_SERVER_TOKEN`.
2. **Existing `vastai/pytorch` instance:** SSH in and install Actuator (`--torch-backend=auto` selects `cu126` on CUDA 12 drivers and `cu130` on `R580+` CUDA 13 drivers):
   ```bash
   pip install -q uv
   uv pip install --system --torch-backend=auto "actuator-train[cuda,app,documents]"
   actuator serve --host 127.0.0.1 --port 8765 --root /workspace/runs
   ```
   For a locked environment with pre-fetched `llama.cpp` GGUF tools, clone the repo and run `sh scripts/install.sh --source .`.
3. Forward port `8765` over SSH (`ssh -L 8765:127.0.0.1:8765 -p <port> root@<host>`) and open the URL printed by `actuator serve` in your browser or Actuator Desktop.

## 7. Nebius, Shadeform, Fluid & Any Linux GPU Server

### Install

```bash
# Auto-detect the matching PyTorch CUDA build (cu126 on CUDA 12, cu130 on R580+ CUDA 13)
uv venv --python 3.12 ~/actuator-venv && source ~/actuator-venv/bin/activate
uv pip install --torch-backend=auto "actuator-train[cuda,app,documents]"

# Or install the locked environment with pre-fetched llama.cpp GGUF tools
git clone https://github.com/IluvatarLabs/actuator.git
cd actuator
sh scripts/install.sh --source .
```

### Connect via SSH Tunnel (Recommended)

Keep `actuator serve` bound to loopback on the server and forward port `8765`:

```bash
# On the GPU server
actuator serve

# On your laptop
ssh -L 8765:127.0.0.1:8765 you@your-gpu-server
```

Paste the printed URL into your browser, or connect **Actuator Desktop** via **Library › This Computer › Train on Another Computer** (see [Train on Another Computer](desktop.md#5-train-on-another-computer)).

### Direct Remote Access (Provider Proxy or Private VPC)

When behind an authenticated HTTPS proxy (such as RunPod) or a private VPN/Tailscale network, opt in with `--allow-remote`:

```bash
ACTUATOR_SERVER_TOKEN="replace-with-a-strong-token" \
  actuator serve --host 0.0.0.0 --port 8765 --root /workspace/runs --allow-remote
```

Download finished exports (GGUF, LoRA adapter, merged model, or MLX) directly from Studio's **Export → Download** button.
