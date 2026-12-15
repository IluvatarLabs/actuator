# Actuator Cloud & Container Deploy Kit

Ready-to-run container, serverless, and cloud GPU definitions for Actuator Studio and the `actuator` CLI. For the full user guide (including Google Colab, Vast.ai, Nebius, Shadeform, Fluid, and remote Desktop attach), see [docs/cloud.md](../docs/cloud.md).

## Files

| Path | Purpose |
| --- | --- |
| [`Dockerfile`](Dockerfile) | Lean Python 3.12 NVIDIA GPU container installing `actuator-train[cuda,app,documents]` via pinned `uv` |
| [`entrypoint.sh`](entrypoint.sh) | Launches `actuator serve` on `0.0.0.0:8765` with `--allow-remote`, or execs any custom CLI command |
| [`runpod/hub.json`](runpod/hub.json) | RunPod Hub pod manifest (`8765/http`, `22/tcp`, persistent `/workspace`, `HF_TOKEN` & `ACTUATOR_SERVER_TOKEN`) |
| [`runpod/README.md`](runpod/README.md) | Step-by-step RunPod pod setup, Studio access, and export downloads |
| [`modal_actuator.py`](modal_actuator.py) | Standalone Modal GPU app with persistent `actuator-workspace` volume and Verdict output |
| [`hf_jobs_train.py`](hf_jobs_train.py) | Zero-setup UV script (`# /// script`) for `hf jobs uv run` with optional Hub push |

## Quick Commands

### Docker (Studio or CLI)

```bash
# Build from the repository root (pass --build-arg UV_TORCH_BACKEND=cu126 for CUDA 12 drivers)
docker build -f deploy/Dockerfile -t actuator-studio:latest .

# Start Actuator Studio on port 8765 with a persistent volume
docker run --rm --gpus all -p 8765:8765 \
  -v "$PWD/workspace:/workspace" \
  -e ACTUATOR_SERVER_TOKEN="choose-a-strong-token" \
  actuator-studio:latest

# Or run a single CLI training job
docker run --rm --gpus all \
  -v "$PWD/workspace:/workspace" \
  actuator-studio:latest \
  actuator train example:tiny-sft --model Qwen/Qwen3-4B --out /workspace/runs/sample
```

### Modal

```bash
modal run deploy/modal_actuator.py \
  --data example:tiny-sft \
  --model Qwen/Qwen3-4B \
  --gpu A10G
```

### Hugging Face Jobs

```bash
hf jobs uv run --flavor a10g-small --secrets HF_TOKEN -- \
  deploy/hf_jobs_train.py \
  example:tiny-sft --model Qwen/Qwen3-4B --fast
```
