# syntax=docker/dockerfile:1
# Actuator in a container, installed by its own installer (scripts/install.sh) run inside the
# image, on the installer's CUDA 13.0 route: torch's CUDA 13.0 build with the CUDA levers and
# vLLM, on a CUDA 13.0 base image. An image is built without its GPUs, so the route is named
# (UV_TORCH_BACKEND) rather than detected; the machine that runs it needs an NVIDIA driver for
# CUDA 13 (R580 or newer) and the NVIDIA Container Toolkit.
#
#   docker build -t actuator .
#   docker run --gpus all --ipc=host --rm -it \
#     -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
#     -v "$HOME/Actuator:/root/Actuator" \
#     -v "$PWD:/workspace" \
#     actuator train my-data.jsonl
#
# --ipc=host gives the data loader's worker processes the shared memory PyTorch passes batches
# through. The Hugging Face cache is mounted so a model downloads once; Actuator's own folder so
# the original model's scores are kept between runs; the working folder so the data is read from
# it and each run's folder (runs/ under it) stays on this computer. A gated model also needs the
# token: add -e HF_TOKEN.
ARG CUDA_IMAGE=nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

# curl fetches the installer's uv; gcc and the C library's headers build the small launcher
# Triton compiles for each kernel when it first runs.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# What the installer reads of a checkout: the package, its pinned versions (uv.lock) and its
# metadata.
COPY pyproject.toml uv.lock LICENSE COPYING NOTICE THIRD-PARTY-NOTICES.md /opt/actuator-src/
COPY actuator /opt/actuator-src/actuator
COPY recipes/catalog /opt/actuator-src/recipes/catalog
COPY scripts/install.sh /opt/actuator-src/scripts/install.sh

# uv's download cache goes once the environment is made: nothing reads it afterwards.
RUN UV_TORCH_BACKEND=cu130 sh /opt/actuator-src/scripts/install.sh \
        --source /opt/actuator-src --dir /opt/actuator \
    && rm -rf /root/.cache/uv

ENV PATH=/opt/actuator/bin:$PATH
WORKDIR /workspace
ENTRYPOINT ["actuator"]
CMD ["--help"]
