# Lean NVIDIA GPU image for Actuator Studio and the `actuator` CLI.
#
# Build from the repository root (installs this checkout with PyTorch CUDA 12.6):
#   docker build -f deploy/Dockerfile -t actuator:cu126 .
#
# For Blackwell GPUs (NVIDIA driver R580 or newer) or vLLM, override the PyTorch backend:
#   docker build -f deploy/Dockerfile \
#     --build-arg UV_TORCH_BACKEND=cu130 \
#     --build-arg ACTUATOR_EXTRAS="cuda,app,documents,vllm" \
#     -t actuator:cu130 .
#
# To install a released PyPI build instead of the local checkout:
#   docker build -f deploy/Dockerfile --build-arg ACTUATOR_SPEC="actuator-train" -t actuator:cu126 .

FROM python:3.12-slim

ARG ACTUATOR_SPEC="."
ARG ACTUATOR_EXTRAS="cuda,app,documents"
ARG UV_TORCH_BACKEND="cu126"

# Keep XDG_DATA_HOME and /tmp on container-local disk so 0o600 runtime files and Unix sockets
# stay reliable on NFS/FUSE persistent volumes mounted at /workspace.
ENV DEBIAN_FRONTEND=noninteractive \
    DO_NOT_TRACK=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HOME=/workspace/.cache/huggingface \
    HF_XET_HIGH_PERFORMANCE=1 \
    XDG_CACHE_HOME=/workspace/.cache \
    UV_CACHE_DIR=/workspace/.cache/uv \
    TRITON_CACHE_DIR=/workspace/.cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor \
    FLASHINFER_WORKSPACE_DIR=/workspace/.cache/flashinfer \
    ACTUATOR_HOME=/workspace/runs \
    PORT=8765 \
    PYTHONUNBUFFERED=1

# gcc + g++ + libc6-dev compile Triton, TorchInductor, and FlashInfer JIT kernels;
# libgomp1 runs llama-quantize; openssh-server supports SSH when PUBLIC_KEY or SSH_KEY is set;
# curl, ca-certificates, and git support model/dataset/tool fetches and health checks.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    g++ \
    gcc \
    git \
    libc6-dev \
    libgomp1 \
    openssh-server \
    && mkdir -p /run/sshd \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /usr/local/bin/

COPY pyproject.toml README.md LICENSE COPYING NOTICE THIRD-PARTY-NOTICES.md /tmp/actuator-src/
COPY actuator /tmp/actuator-src/actuator
COPY recipes/catalog /tmp/actuator-src/recipes/catalog
COPY studio /tmp/actuator-src/studio

RUN set -eu; \
    EXTRAS_CLEAN="$(printf '%s' "${ACTUATOR_EXTRAS}" | tr -d '[:space:]')"; \
    case "${ACTUATOR_SPEC}" in \
      .|./) \
        HAS_APP=0; \
        case ",${EXTRAS_CLEAN}," in *,app,*) HAS_APP=1 ;; esac; \
        EXTRAS_NO_APP="$(printf '%s' ",${EXTRAS_CLEAN}," | sed 's/,app,/,/g; s/,app,/,/g; s/^,//; s/,$//')"; \
        TRAIN_SPEC="/tmp/actuator-src"; \
        if [ -n "${EXTRAS_NO_APP}" ]; then \
          TRAIN_SPEC="/tmp/actuator-src[${EXTRAS_NO_APP}]"; \
        fi; \
        if [ "${HAS_APP}" -eq 1 ]; then \
          uv pip install --system --no-cache --no-sources --torch-backend="${UV_TORCH_BACKEND}" \
            "${TRAIN_SPEC}" "/tmp/actuator-src/studio"; \
        else \
          uv pip install --system --no-cache --no-sources --torch-backend="${UV_TORCH_BACKEND}" \
            "${TRAIN_SPEC}"; \
        fi ;; \
      *) \
        case "${ACTUATOR_SPEC}" in \
          *"["*) PKG_SPEC="${ACTUATOR_SPEC}" ;; \
          *) \
            if [ -n "${EXTRAS_CLEAN}" ]; then \
              PKG_NAME="$(printf '%s' "${ACTUATOR_SPEC}" | sed 's/[<>=!~@].*$//')"; \
              PKG_REST="${ACTUATOR_SPEC#"${PKG_NAME}"}"; \
              PKG_SPEC="${PKG_NAME}[${EXTRAS_CLEAN}]${PKG_REST}"; \
            else \
              PKG_SPEC="${ACTUATOR_SPEC}"; \
            fi ;; \
        esac; \
        uv pip install --system --no-cache --torch-backend="${UV_TORCH_BACKEND}" "${PKG_SPEC}" ;; \
    esac; \
    rm -rf /tmp/actuator-src; \
    python3 -m actuator.actuators._gguf_tools

COPY deploy/entrypoint.sh /usr/local/bin/actuator-entrypoint.sh
RUN chmod +x /usr/local/bin/actuator-entrypoint.sh

WORKDIR /workspace
VOLUME ["/workspace"]
EXPOSE 8765 22

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD test ! -f /tmp/.actuator-serving || curl -fsS "http://127.0.0.1:${PORT:-8765}/v0/health" || exit 1

ENTRYPOINT ["/usr/local/bin/actuator-entrypoint.sh"]
