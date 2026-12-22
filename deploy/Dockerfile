# Lean NVIDIA GPU image for Actuator Studio and the `actuator` CLI.
#
# Build from the repository root (default cu126 runs on both CUDA 12 and CUDA 13 drivers):
#   docker build -f deploy/Dockerfile -t actuator:latest .
#
# For Blackwell GPUs (NVIDIA driver R580 or newer) or vLLM, override the PyTorch backend:
#   docker build -f deploy/Dockerfile --build-arg UV_TORCH_BACKEND=cu130 -t actuator:cu130 .

FROM python:3.12-slim

ARG ACTUATOR_SPEC="actuator-train"
ARG ACTUATOR_EXTRAS="cuda,app,documents"
ARG UV_TORCH_BACKEND="cu126"

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HOME=/workspace/.cache/huggingface \
    ACTUATOR_HOME=/workspace/runs \
    PORT=8765 \
    PYTHONUNBUFFERED=1

# gcc + libc6-dev compile Triton kernel launchers; libgomp1 runs llama-quantize;
# openssh-server supports direct SSH / port-forwarding on GPU pods when PUBLIC_KEY is set;
# curl, ca-certificates, and git support model/dataset/tool fetches.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gcc \
    git \
    libc6-dev \
    libgomp1 \
    openssh-server \
    && mkdir -p /run/sshd \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /usr/local/bin/

RUN uv pip install --system --no-cache \
    --torch-backend="${UV_TORCH_BACKEND}" \
    "${ACTUATOR_SPEC}[${ACTUATOR_EXTRAS}]"

COPY deploy/entrypoint.sh /usr/local/bin/actuator-entrypoint.sh
RUN chmod +x /usr/local/bin/actuator-entrypoint.sh

WORKDIR /workspace
VOLUME ["/workspace"]
EXPOSE 8765 22

ENTRYPOINT ["/usr/local/bin/actuator-entrypoint.sh"]
