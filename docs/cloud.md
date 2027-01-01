# Cloud & Docker Deployment

Run Actuator on Google Colab, Docker, Runpod, Modal, Hugging Face Jobs, Vast.ai, or any Linux NVIDIA server (Nebius, Shadeform, Fluid, or your own GPU box). Every deployment produces the same paired Before/After Verdict, Compare Chat, and export downloads.

## Deploy Kit Files

| File | Purpose |
| --- | --- |
| [`deploy/Dockerfile`](../deploy/Dockerfile) | Lean Python 3.12 NVIDIA GPU container installing this checkout's `actuator-train` and `actuator-studio` (or a PyPI release via `--build-arg ACTUATOR_SPEC=actuator-train`), `g++`, and pre-fetched `llama.cpp` GGUF tools via pinned `uv`, with a serve-mode `/v0/health` `HEALTHCHECK` |
| [`deploy/entrypoint.sh`](../deploy/entrypoint.sh) | Initializes persistent `/workspace/.cache` dirs, caps `MAX_JOBS` from container RAM, wires `ACTUATOR_PUBLIC_HOST` on Runpod, starts hardened key-only `sshd` when `PUBLIC_KEY`/`SSH_KEY` is set, and runs `actuator serve` (or execs custom CLI args) |
| [`deploy/runpod/pod-template-cu126.json`](../deploy/runpod/pod-template-cu126.json) | Runpod REST API v2 GPU Pod template (`POST /v2/templates`) for CUDA 12.6–12.9 GPUs (`8765/http`, `22/tcp`, persistent `/workspace`) |
| [`deploy/runpod/pod-template-cu130.json`](../deploy/runpod/pod-template-cu130.json) | Runpod REST API v2 GPU Pod template (`POST /v2/templates`) for CUDA 13.0 Blackwell GPUs and vLLM |
| [`deploy/modal_actuator.py`](../deploy/modal_actuator.py) | Standalone Modal GPU app with persistent `actuator-workspace` volume, `g++`, `/workspace/.cache`, pre-flight guards, and Verdict output |
| [`deploy/hf_jobs_train.py`](../deploy/hf_jobs_train.py) | Zero-setup inline-dependency UV script (`# /// script`) for `hf jobs uv run` with Xet acceleration and optional Hub push |

## 1. Google Colab (Free 15 GB GPU)

Open the Studio notebook in Google Colab and run **Runtime → Run all**:

- **[Launch Actuator Studio on a Free Colab GPU](../notebooks/00-actuator-studio-colab.ipynb):** Installs `actuator-train[cuda,app,documents]`, verifies the GPU, starts `actuator serve` with a per-session token, and opens Actuator Studio via Colab's port proxy.
- **Scripted walkthroughs:** Browse the [notebooks/](../notebooks/README.md) directory for QLoRA SFT, Gemma 4 Vision, DPO, GRPO math and tool-calling RL, PDF-to-model, abliteration and Spellbreaker safety, packed-GGUF 8 GB streaming, specialists, on-policy distillation, and engine swaps.
- **Keep your model:** Colab disks reset when idle. Click **Download** beside a finished export in Studio's **Export** view (single `.gguf` files download directly; folders download as `.zip`), or click **Push to Hugging Face**.

## 2. Docker (Any NVIDIA GPU Server)

Build the GPU image from the repo root using [deploy/Dockerfile](../deploy/Dockerfile) and [deploy/entrypoint.sh](../deploy/entrypoint.sh) (builds from the current checkout by default; pass `--build-arg ACTUATOR_SPEC=actuator-train` to install the latest PyPI release instead):

```bash
# Default: PyTorch CUDA 12.6 build (for CUDA 12.6-12.9 hosts and non-Blackwell GPUs)
docker build -f deploy/Dockerfile -t actuator-studio:cu126 .

# For Blackwell GPUs (NVIDIA driver R580 or newer) or vLLM:
docker build -f deploy/Dockerfile \
  --build-arg UV_TORCH_BACKEND=cu130 \
  --build-arg ACTUATOR_EXTRAS="cuda,app,documents,vllm" \
  -t actuator-studio:cu130 .
```

### Launch Actuator Studio

```bash
docker run --rm --gpus all \
  -p 8765:8765 \
  -v "$PWD/workspace:/workspace" \
  -e ACTUATOR_SERVER_TOKEN="replace-with-a-strong-token" \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  actuator-studio:cu126
```

Open `http://<server-host>:8765/?token=replace-with-a-strong-token` in your browser. If `ACTUATOR_SERVER_TOKEN` is unset or blank, `actuator serve` generates a random token and prints the URL on startup. When behind an HTTPS reverse proxy (Nginx, Caddy, Vast.ai, or Runpod), pass `-e ACTUATOR_PUBLIC_HOST=studio.example.com` (HTTPS origins only) so browser Studio requests validate cleanly and set `Secure` cookies.

### Run a One-Off CLI Command

Arguments passed after the image name bypass `actuator serve` and execute directly (without activating the serve-mode `/v0/health` check):

```bash
docker run --rm --gpus all \
  -v "$PWD/workspace:/workspace" \
  -e HF_TOKEN="${HF_TOKEN:-}" \
  actuator-studio:cu126 \
  actuator train example:tiny-sft --model Qwen/Qwen3-4B --out /workspace/runs/tiny-sft
```

### Environment Variables & Storage

| Variable | Default in Container | Purpose |
| --- | --- | --- |
| `HF_HOME` | `/workspace/.cache/huggingface` | Persistent cache for downloaded models and datasets |
| `XDG_CACHE_HOME` | `/workspace/.cache` | Persistent cache root (`uv`, Triton, TorchInductor, FlashInfer also persist under `/workspace/.cache/*`) |
| `HF_XET_HIGH_PERFORMANCE` | `1` | High-throughput Rust Xet downloads for Hugging Face Hub checkpoints |
| `ACTUATOR_HOME` | `/workspace/runs` | Root directory for Studio projects, runs, and exports |
| `PORT` | `8765` | HTTP port bound by `actuator serve` (with unauthenticated `GET /v0/health` for container probes) |
| `ACTUATOR_PUBLIC_HOST` | *(auto-set on Runpod)* | Comma-separated HTTPS proxy hostname(s) trusted for browser Studio origin checks (`--public-host`, active only with `--allow-remote`) |
| `ACTUATOR_SERVER_TOKEN` | *(auto-generated if empty)* | Bearer token for Studio and the Job API |
| `MAX_JOBS` | *(auto-capped `1..4` by RAM)* | Parallel JIT compilation cap preventing FlashInfer out-of-memory kills on high-vCPU pods |
| `HF_TOKEN` | *(optional)* | Required only for gated models or Hub pushes |

`XDG_DATA_HOME` and `/tmp` intentionally stay on container-local disk so private `0600` server runtime files and Unix domain sockets work reliably on NFS/FUSE persistent volumes. To persist Studio settings toggles across pod recreates, pass `ACTUATOR_ALLOW_*` environment variables (for example `ACTUATOR_ALLOW_ABLITERATION=1`).

## 3. Runpod (GPU Pods)

Use **Runpod GPU Pods** (not Serverless Load Balancers, which cap request durations and payload sizes below training SSE and GGUF export downloads). Choose the template that matches your host CUDA driver so PyTorch kernels match the GPU:

- **CUDA 12.6–12.9 GPUs:** [deploy/runpod/pod-template-cu126.json](../deploy/runpod/pod-template-cu126.json) (`allowedCudaVersions: ["12.9", "12.8", "12.7", "12.6"]`)
- **CUDA 13.0 Blackwell GPUs & vLLM:** [deploy/runpod/pod-template-cu130.json](../deploy/runpod/pod-template-cu130.json) (`allowedCudaVersions: ["13.0"]`)

### Deploy a Pod Template

Push your built image to a container registry, set `"image"` in the matching template JSON, and create it via the Runpod REST API v2 (`POST /v2/templates`) or **Runpod Console → Templates → New Template**:

```bash
# Build and push the matching CUDA tag (cu126 or cu130)
docker build -f deploy/Dockerfile -t <your-registry>/actuator-studio:cu126 .
docker push <your-registry>/actuator-studio:cu126

# Register the template with Runpod API v2 after replacing <your-registry> in the JSON
curl -fsS -X POST https://api.runpod.io/v2/templates \
  -H "Authorization: Bearer ${RUNPOD_API_KEY}" \
  -H "Content-Type: application/json" \
  -d @deploy/runpod/pod-template-cu126.json
```

Both templates allocate `30 GB` container disk, `50 GB` persistent volume mounted at `/workspace` (scale up for 14B–70B models), ports `8765/http` and `22/tcp`, `startSsh: true`, and `startJupyter: false`.

### Connect, Persist & Download Exports

When the pod boots, `deploy/entrypoint.sh` auto-exports `ACTUATOR_PUBLIC_HOST="${RUNPOD_POD_ID}-${PORT:-8765}.proxy.runpod.net"`, starts `actuator serve --host 0.0.0.0 --port 8765 --root /workspace/runs --allow-remote` (with 15-second SSE keepalives so Cloudflare's 100-second idle timeout never drops live job or chat streams), and starts hardened key-only `sshd` when Runpod injects `PUBLIC_KEY`:

- **Browser Studio:** Copy the clickable `https://<pod-id>-8765.proxy.runpod.net/?token=<token>` link printed in **Pod Logs** (or append `/?token=<your-token>` if you set `ACTUATOR_SERVER_TOKEN`). Keep the token URL private: anyone with it can submit jobs and download files.
- **Actuator Desktop (direct HTTPS — no SSH tunnel required):** Open **Library › This Computer › Train on Another Computer**, enter `https://<pod-id>-8765.proxy.runpod.net` as the address and your bearer token as the key, and connect directly over TLS.
- **Actuator Desktop or CLI over SSH:** Forward port `8765` (`ssh -L 8765:127.0.0.1:8765 root@<pod-ssh-host> -p <ssh-port>`) and connect to `http://127.0.0.1:8765` if you prefer SSH transport.
- **Persistent `/workspace`:** Model caches, Triton/TorchInductor/FlashInfer caches, training runs, rolling checkpoints (`actuator resume`), receipts, and exports persist across pod restarts and on Runpod Network Volumes.
- **Retrieve models without SFTP:** Click **Download** beside any finished export in Studio's **Export** stage (single `.gguf` files download directly; adapters and merged models download as `.zip`), or click **Push to Hugging Face** / run `actuator push /workspace/runs/<run> --repo owner/model` over SSH.

## 4. Modal (Serverless Per-Second GPUs)

Run one-shot jobs on Modal with [deploy/modal_actuator.py](../deploy/modal_actuator.py). It builds a `uv`-cached CUDA 12.6 image with `g++` and `actuator-train[cuda,documents]` (override with `ACTUATOR_EXTRAS=...` and `UV_TORCH_BACKEND=cu130` for Blackwell GPUs), mounts a persistent `actuator-workspace` Volume at `/workspace` (keep `--out` inside `/workspace`), runs `actuator train`, and prints the Verdict:

```bash
pip install modal
modal setup

# Run on a 24 GB A10G (pass --gpu L40S or any Modal GPU string to scale up)
modal run deploy/modal_actuator.py \
  --data example:tiny-sft \
  --model Qwen/Qwen3-4B \
  --gpu A10G

# Upload a local dataset to the persistent volume before launching
modal volume put actuator-workspace ./train.jsonl /data/train.jsonl
modal run deploy/modal_actuator.py \
  --data /workspace/data/train.jsonl \
  --model Qwen/Qwen3-4B \
  --gpu A10G
```

Useful flags:
- `--goal sft|preference|distill|grpo|circuit-breaker` and `--steps <N>`
- `--extra-args "--fast --strict-gate"` to forward any `actuator train` flags
- `--hf-secret huggingface-secret` to attach a Modal secret with `HF_TOKEN`
- `--push-repo owner/model` (and optional `--push-public`) to push directly to Hugging Face Hub
- `UV_TORCH_BACKEND=cu130` when targeting Blackwell GPUs (the launcher fails fast before booting a container if `cu126` is paired with a Blackwell GPU or an un-uploaded local `--data` file)

## 5. Hugging Face Jobs

[deploy/hf_jobs_train.py](../deploy/hf_jobs_train.py) is a standalone inline-dependency `uv` script (`# /// script`, pinned to PyTorch's CUDA 12.6 index with `HF_XET_HIGH_PERFORMANCE=1` enabled automatically). Pass `--timeout` (the default 30-minute limit stops longer training runs), mount local data with `-v`, and save runs to an HF Storage Bucket or push directly to Hub:

```bash
# Log in once so --secrets HF_TOKEN forwards your token
hf auth login

# Train and print the plain-English Verdict
hf jobs uv run --flavor a10g-small --timeout 2h --secrets HF_TOKEN -- \
  deploy/hf_jobs_train.py \
  example:tiny-sft --model Qwen/Qwen3-4B --fast

# Mount a local dataset folder and persist outputs to a Hugging Face Storage Bucket
hf jobs uv run --flavor a10g-small --timeout 2h --secrets HF_TOKEN \
  -v ./data:/data -v hf://buckets/your-user/actuator-runs:/runs -- \
  deploy/hf_jobs_train.py --out /runs/qwen3-4b-sft \
  /data/train.jsonl --model Qwen/Qwen3-4B

# Train and push directly to a private Hub repository
hf jobs uv run --flavor a10g-small --timeout 2h --secrets HF_TOKEN -- \
  deploy/hf_jobs_train.py \
  --push-repo your-user/qwen3-4b-tuned \
  example:tiny-sft --model Qwen/Qwen3-4B

# Or run a prebuilt Docker image directly via hf jobs run
hf jobs run --flavor a10g-small --timeout 2h --secrets HF_TOKEN \
  <your-registry>/actuator-studio:cu126 \
  actuator train example:tiny-sft --model Qwen/Qwen3-4B --out /workspace/runs/tiny-sft
```

Arguments after the script path (besides `--push-repo`, `--push-public`, and `--out`) forward verbatim to `actuator train`. Because HF Jobs container disks are ephemeral, pass `--push-repo` or mount an HF Storage Bucket with `-v hf://buckets/...:/runs --out /runs/<run>`.

## 6. Vast.ai

Run Actuator on Vast.ai using either the Docker image above or an existing `vastai/pytorch` instance:

1. **Docker template:** Use your built `deploy/Dockerfile` image, expose HTTP port `8765`, mount persistent storage at `/workspace`, and optionally set `ACTUATOR_SERVER_TOKEN` (and `ACTUATOR_PUBLIC_HOST` if fronting Studio with an HTTPS proxy).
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

When behind an authenticated HTTPS proxy (such as Runpod, Nginx, or Caddy) or a private VPN/Tailscale network, opt in with `--allow-remote` and pass `--public-host` (or `ACTUATOR_PUBLIC_HOST`) for browser Studio access over HTTPS:

```bash
ACTUATOR_SERVER_TOKEN="replace-with-a-strong-token" \
  ACTUATOR_PUBLIC_HOST="studio.example.com" \
  actuator serve --host 0.0.0.0 --port 8765 --root /workspace/runs --allow-remote
```

Download finished exports (GGUF, LoRA adapter, merged model, or MLX) directly from Studio's **Export → Download** button.
