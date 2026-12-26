#!/bin/sh
# Container entrypoint: execs CLI args, or starts Actuator Studio on 0.0.0.0:${PORT:-8765}.
set -eu

RUNS_ROOT="${ACTUATOR_HOME:-/workspace/runs}"
mkdir -p "$RUNS_ROOT" "${HF_HOME:-/workspace/.cache/huggingface}" 2>/dev/null || true

# Enable root SSH when a cloud pod (e.g. RunPod) injects PUBLIC_KEY.
if [ -n "${PUBLIC_KEY:-}" ]; then
  mkdir -p /root/.ssh /run/sshd
  chmod 700 /root/.ssh
  (
    umask 077
    touch /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    printf '%s\n' "$PUBLIC_KEY" | while IFS= read -r key; do
      [ -n "$key" ] || continue
      grep -qxF -- "$key" /root/.ssh/authorized_keys 2>/dev/null \
        || printf '%s\n' "$key" >> /root/.ssh/authorized_keys
    done
    # Pass filtered ML/Actuator/cloud env vars (mode 0600) so SSH sessions inherit /workspace & tokens.
    awk 'BEGIN {
      for (k in ENVIRON) {
        if (k ~ /^(ACTUATOR_|HF_|HUGGING_FACE_|CUDA_|NVIDIA_|NCCL_|TORCH_|UV_|RUNPOD_|VLLM_|OPENAI_|ANTHROPIC_|OPENROUTER_|WANDB_)/ || k == "PORT" || k == "PYTHONUNBUFFERED") {
          v = ENVIRON[k]
          if (index(v, "\n") == 0 && index(v, "\r") == 0) printf "%s=%s\n", k, v
        }
      }
    }' > /root/.ssh/environment
  )
  [ -d /etc/ssh/sshd_config.d ] \
    && printf 'PermitUserEnvironment yes\n' > /etc/ssh/sshd_config.d/actuator-env.conf
  if [ -x /usr/sbin/sshd ]; then
    ssh-keygen -A >/dev/null 2>&1 || true
    /usr/sbin/sshd || true
  fi
fi

[ "$#" -gt 0 ] && exec "$@"
exec actuator serve --host 0.0.0.0 --port "${PORT:-8765}" --root "$RUNS_ROOT" --allow-remote
