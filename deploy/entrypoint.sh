#!/bin/sh
# Container entrypoint for Actuator Studio and the `actuator` CLI.
#
# - With arguments (e.g. `docker run ... actuator train ...`), execs them directly.
# - With no arguments, starts `actuator serve` on 0.0.0.0:${PORT:-8765} with
#   `--allow-remote`, storing runs under ${ACTUATOR_ROOT:-${ACTUATOR_HOME:-/workspace/runs}}.
#   Set ACTUATOR_SERVER_TOKEN to choose a fixed bearer token, or leave it unset
#   so `actuator serve` generates a random token and prints the authenticated URL.
set -eu

RUNS_ROOT="${ACTUATOR_ROOT:-${ACTUATOR_HOME:-/workspace/runs}}"
CACHE_DIR="${HF_HOME:-/workspace/.cache/huggingface}"

mkdir -p "$RUNS_ROOT" "$CACHE_DIR" 2>/dev/null || true

# Start sshd when a cloud pod (e.g. RunPod) injects PUBLIC_KEY for direct SSH / port forwarding.
if [ -n "${PUBLIC_KEY:-}" ] && [ -x /usr/sbin/sshd ]; then
  mkdir -p /root/.ssh /run/sshd
  chmod 700 /root/.ssh
  printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1 || true
  /usr/sbin/sshd || true
fi

if [ "$#" -gt 0 ]; then
  exec "$@"
fi

exec actuator serve \
  --host 0.0.0.0 \
  --port "${PORT:-8765}" \
  --root "$RUNS_ROOT" \
  --allow-remote
