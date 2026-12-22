#!/bin/sh
# Container entrypoint for Actuator Studio and the `actuator` CLI.
#
# - With arguments (e.g. `docker run ... actuator train ...`), execs them directly.
# - With no arguments, starts `actuator serve` on 0.0.0.0:${PORT:-8765} with
#   `--allow-remote`, storing runs under ${ACTUATOR_HOME:-/workspace/runs}.
#   Set ACTUATOR_SERVER_TOKEN to choose a fixed bearer token, or leave it unset
#   so `actuator serve` generates a random token and prints the authenticated URL.
set -eu

RUNS_ROOT="${ACTUATOR_HOME:-/workspace/runs}"
CACHE_DIR="${HF_HOME:-/workspace/.cache/huggingface}"

mkdir -p "$RUNS_ROOT" "$CACHE_DIR" 2>/dev/null || true

# Configure root SSH access and preserve container environment variables (mode 0600,
# never world-readable) when a cloud pod (e.g. RunPod) injects PUBLIC_KEY.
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

    # Export ML/Actuator/cloud env vars to root-only files so interactive login shells
    # and non-interactive SSH commands both see HF_HOME, HF_TOKEN, ACTUATOR_HOME, etc.
    rm -f /root/.actuator_env /root/.ssh/environment
    awk -v sshenv=/root/.ssh/environment 'BEGIN {
      for (k in ENVIRON) {
        if (k ~ /^(ACTUATOR_|HF_|HUGGING_FACE_|CUDA_|NVIDIA_|NCCL_|TORCH_|UV_|RUNPOD_|VLLM_|OPENAI_|ANTHROPIC_|OPENROUTER_|WANDB_)/ || k == "PORT" || k == "PYTHONUNBUFFERED") {
          v = ENVIRON[k]
          if (index(v, "\n") == 0 && index(v, "\r") == 0) {
            printf "%s=%s\n", k, v > sshenv
          }
          gsub(/\047/, "\047\\\047\047", v)
          printf "export %s=\047%s\047\n", k, v
        }
      }
    }' > /root/.actuator_env
  )
  ENV_HOOK='[ -f /root/.actuator_env ] && . /root/.actuator_env'
  for rc in /root/.profile /root/.bashrc; do
    touch "$rc"
    grep -qxF -- "$ENV_HOOK" "$rc" 2>/dev/null || printf '\n%s\n' "$ENV_HOOK" >> "$rc"
  done
  if [ -f /root/.bash_profile ]; then
    grep -qxF -- "$ENV_HOOK" /root/.bash_profile 2>/dev/null \
      || printf '\n%s\n' "$ENV_HOOK" >> /root/.bash_profile
  fi
  if [ -d /etc/ssh/sshd_config.d ]; then
    printf 'PermitUserEnvironment yes\n' > /etc/ssh/sshd_config.d/actuator-env.conf
  fi
  if [ -x /usr/sbin/sshd ]; then
    ssh-keygen -A >/dev/null 2>&1 || true
    /usr/sbin/sshd || true
  fi
fi

if [ "$#" -gt 0 ]; then
  exec "$@"
fi

exec actuator serve \
  --host 0.0.0.0 \
  --port "${PORT:-8765}" \
  --root "$RUNS_ROOT" \
  --allow-remote
