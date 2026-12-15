# Actuator Studio on RunPod

Run **Actuator Studio** (Web UI + FastAPI/SSE Job API) and the full `actuator` CLI on any RunPod NVIDIA GPU pod with persistent `/workspace` storage.

## 1. Deploy a Pod

### Option A: RunPod Hub Template

`hub.json` in this directory follows RunPod Hub's `.runpod/hub.json` manifest format (`type: "pod"`, `category: "training"`, HTTP port `8765`, SSH port `22`, persistent volume at `/workspace`).

To publish a template repository on RunPod Hub, place `hub.json` at `.runpod/hub.json` alongside `deploy/Dockerfile` and `deploy/entrypoint.sh`, link the repository in **RunPod Console → Hub**, and create a GitHub Release.

### Option B: Custom Pod Template

1. Build and push the container image from the Actuator repository root:
   ```bash
   docker build -f deploy/Dockerfile -t <your-registry>/actuator-studio:latest .
   docker push <your-registry>/actuator-studio:latest
   ```
   *(If your target RunPod host runs a CUDA 12 driver older than version 580, build with `--build-arg UV_TORCH_BACKEND=cu126`.)*
2. In **RunPod Console → Templates → New Template**, configure:
   - **Container Image:** `<your-registry>/actuator-studio:latest`
   - **Container Disk:** `30 GB`
   - **Volume Disk:** `50 GB` (or larger for 14B–70B models)
   - **Volume Mount Path:** `/workspace`
   - **Expose HTTP Ports:** `8765`
   - **Expose TCP Ports:** `22`
   - **Environment Variables:**
     - `HF_HOME=/workspace/.cache/huggingface`
     - `ACTUATOR_HOME=/workspace/runs`
     - `HF_TOKEN` *(optional — only needed for gated models or Hub pushes)*
     - `ACTUATOR_SERVER_TOKEN` *(optional — set your own secret token, or leave blank to auto-generate one)*

## 2. Open Actuator Studio (Port 8765)

When the pod boots, the entrypoint starts:

```sh
actuator serve --host 0.0.0.0 --port 8765 --root /workspace/runs --allow-remote
```

- **If you set `ACTUATOR_SERVER_TOKEN`:** open RunPod's HTTP Service link for port `8765` and append `/?token=<your-token>`.
- **If you left `ACTUATOR_SERVER_TOKEN` blank:** open **Pod Logs** in the RunPod Console and copy the `token=...` query string printed by `actuator serve`, then append it to the pod's port `8765` URL.
- **Keep your token private:** anyone with the URL containing `token=` can submit jobs and download files from the pod.
- **Prefer Actuator Desktop on your laptop?** Forward port `8765` over RunPod SSH (`ssh -L 8765:127.0.0.1:8765 root@<pod-ssh-host> -p <ssh-port>`) and connect from **Library › This Computer › Train on Another Computer** using `http://127.0.0.1:8765` and your bearer token.

## 3. Persistent `/workspace` Storage

Both `HF_HOME` (`/workspace/.cache/huggingface`) and `ACTUATOR_HOME` (`/workspace/runs`) point inside `/workspace`:

- Downloaded base models and datasets stay cached across pod restarts.
- Training runs, rolling checkpoints (`actuator resume`), receipts, and exports persist on your pod volume or RunPod Network Volume.

## 4. Download Exports or Push to Hugging Face

You do not need SCP or SFTP to retrieve finished models:

- Open your run's **Export** stage in Actuator Studio and click **Download** beside any finished export under **Exports of This Run** (single `.gguf` files download directly; LoRA adapters, merged models, and multi-file exports download as a single `.zip`).
- Or click **Push to Hugging Face** in the same stage (or run `actuator push /workspace/runs/<run> --repo owner/model` over SSH) using your `HF_TOKEN`.
