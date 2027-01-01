#!/bin/sh
# Container entrypoint: execs CLI args, or starts Actuator Studio on 0.0.0.0:${PORT:-8765}.
set -eu

RUNS_ROOT="${ACTUATOR_HOME:-/workspace/runs}"
mkdir -p \
  "$RUNS_ROOT" \
  "${HF_HOME:-/workspace/.cache/huggingface}" \
  "${XDG_CACHE_HOME:-/workspace/.cache}" \
  "${UV_CACHE_DIR:-/workspace/.cache/uv}" \
  "${TRITON_CACHE_DIR:-/workspace/.cache/triton}" \
  "${TORCHINDUCTOR_CACHE_DIR:-/workspace/.cache/torchinductor}" \
  "${FLASHINFER_WORKSPACE_DIR:-/workspace/.cache/flashinfer}" \
  2>/dev/null || true

# Cap parallel JIT compile jobs (e.g. FlashInfer ~6 GiB/job) to 1..4 based on container RAM.
if [ -z "${MAX_JOBS:-}" ]; then
  cpus="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
  mem_kb="$(awk '/^MemAvailable:/ {a=$2} /^MemTotal:/ {t=$2} END {print (a ? a : t) + 0}' /proc/meminfo 2>/dev/null || echo 0)"
  cg_bytes=""
  if [ -r /sys/fs/cgroup/memory.max ]; then
    cg_bytes="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || true)"
  elif [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
    cg_bytes="$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || true)"
  fi
  MAX_JOBS="$(awk -v c="$cpus" -v mk="$mem_kb" -v cg="$cg_bytes" 'BEGIN {
    ram_gb = (mk + 0 > 0) ? int(mk / 1048576) : 0
    if (cg ~ /^[0-9]+$/ && cg + 0 > 0 && cg + 0 < 1e15) {
      cg_gb = int((cg + 0) / 1073741824)
      if (ram_gb == 0 || cg_gb < ram_gb) ram_gb = cg_gb
    }
    j = (c + 0 > 0) ? int(c) : 1
    if (j > 4) j = 4
    if (ram_gb > 0) {
      by_ram = int(ram_gb / 6)
      if (by_ram < j) j = by_ram
    }
    if (j < 1) j = 1
    print j
  }')"
  export MAX_JOBS
fi

# Auto-wire Runpod HTTPS proxy hostname so Studio browser auth and pod-log URLs work out of the box.
if [ -n "${RUNPOD_POD_ID:-}" ] && [ -z "${ACTUATOR_PUBLIC_HOST:-}" ]; then
  ACTUATOR_PUBLIC_HOST="${RUNPOD_POD_ID}-${PORT:-8765}.proxy.runpod.net"
  export ACTUATOR_PUBLIC_HOST
fi

# Enable hardened key-only root SSH when a cloud pod (e.g. Runpod) injects PUBLIC_KEY or SSH_KEY.
if [ -n "${PUBLIC_KEY:-}${SSH_KEY:-}" ]; then
  mkdir -p /root/.ssh /run/sshd
  chmod 700 /root/.ssh
  (
    umask 077
    touch /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    printf '%s\n%s\n' "${PUBLIC_KEY:-}" "${SSH_KEY:-}" | while IFS= read -r key; do
      [ -n "$key" ] || continue
      grep -qxF -- "$key" /root/.ssh/authorized_keys 2>/dev/null \
        || printf '%s\n' "$key" >> /root/.ssh/authorized_keys
    done
    # Pass filtered ML/Actuator/cloud env vars (mode 0600) so SSH sessions inherit /workspace & tokens.
    awk 'BEGIN {
      for (k in ENVIRON) {
        if (k ~ /^(ACTUATOR_|HF_|HUGGING_FACE_|CUDA_|NVIDIA_|NCCL_|TORCH_|TORCHINDUCTOR_|TRITON_|FLASHINFER_|UV_|RUNPOD_|VLLM_|OPENAI_|ANTHROPIC_|OPENROUTER_|WANDB_)/ || k == "XDG_CACHE_HOME" || k == "LD_LIBRARY_PATH" || k == "MAX_JOBS" || k == "DO_NOT_TRACK" || k == "PORT" || k == "PYTHONUNBUFFERED") {
          v = ENVIRON[k]
          if (index(v, "\n") == 0 && index(v, "\r") == 0) printf "%s=%s\n", k, v
        }
      }
    }' > /root/.ssh/environment
  )
  if [ -d /etc/ssh/sshd_config.d ]; then
    cat > /etc/ssh/sshd_config.d/actuator-env.conf <<'EOF'
PermitRootLogin prohibit-password
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitUserEnvironment yes
EOF
  fi
  if [ -x /usr/sbin/sshd ]; then
    ssh-keygen -A >/dev/null 2>&1 || true
    /usr/sbin/sshd || true
  fi
fi

rm -f /tmp/.actuator-serving
if [ "$#" -gt 0 ]; then
  exec "$@"
fi
: > /tmp/.actuator-serving
exec actuator serve --host 0.0.0.0 --port "${PORT:-8765}" --root "$RUNS_ROOT" --allow-remote
