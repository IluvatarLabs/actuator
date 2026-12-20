"""Hardened local-Docker bridge between Actuator and OpenEnv + Harbor external harnesses.

Activated strictly under opt-in ``--harness`` / ``transform.harness`` runs; existing
native ``harbor:`` bash-agent runs stay on their own code path untouched.

Upstream interfaces consumed lazily at runtime (never imported at module load time):
- ``openenv.core.harness.capture.CaptureServer`` (in-process capture ASGI app + registry)
- ``openenv.harbor.rollout.run_rollout`` (single Harbor trial execution over local Docker)

Security posture enforced by this module:
- Pure stdlib at import time (zero ``torch``, ``openenv``, ``harbor``, or ``yaml`` imports).
- Task containers drop raw-packet and other unneeded capabilities (:data:`TASK_CAP_DROP`),
  cannot gain privileges, and run with pids and memory limits.
- Task containers run only on Linux with Docker 28 or newer
  (:func:`actuator.harness.contracts.container_runs_refusal`, asked again here before any
  batch network or relay is made).
- The boundary is the network's shape. Every trial of a batch shares one Docker network
  (:func:`create_run_network`): ``--internal`` (no route off it) in gateway mode ``isolated``,
  so this computer has no address on it either, and IPv6 is off. Nothing on this computer and
  nothing beyond it can be reached from it. The one way to the model is the batch's relay
  container (:func:`start_capture_relay`) on that network, which forwards one port to the
  capture proxy's ``0600`` Unix socket on this computer. The capture proxy otherwise listens
  only on ``127.0.0.1``, which no task container can route to.
- Harbor's own egress control stays on every trial as a second layer, forced whatever the
  task declares (:func:`isolated_task_config`, :func:`stage_isolated_task`): the container
  starts and is verified with no network (``no-network``), and during the agent phase it may
  reach the relay and nothing else (``allowlist`` of that one host name, added as the trial's
  ``agent.extra_allowed_hosts``). :func:`verify_trial_network_policy` reads the plan Harbor
  itself will apply and refuses any trial whose plan is not exactly that. Verifier hygiene
  runs its controls under the same policy (agent phase: no network at all). What is left: a
  container can reach another attempt's container of the same batch, and only by naming the
  relay in an HTTP ``Host`` or TLS SNI while dialling that container.
- Strict upstream path allowlist blocking every vLLM control/dev endpoint and path tricks.
- Per-run 256-bit CSPRNG secret with per-trajectory HMAC-SHA256 bearer tokens verified
  in constant time via ``hmac.compare_digest``.
- Static pre-start security audit of task ``docker-compose`` and ``task.toml`` files
  refusing extra services, networks and network modes, published ports, host mounts (so no
  mount of the task's ``solution/`` or ``tests/``), image or build overrides,
  privileged/host escapes and any ``security_opt`` but ``no-new-privileges``, host env values
  passed in by name or interpolation, links inside ``environment/``, and oversized labels.
- Minimal container environment allowlist, header stripping, secret redaction before any
  trace write, and ``0700``/``0600`` filesystem permissions on trace artifacts.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import copy
import hashlib
import hmac
import json
import math
import os
import posixpath
import random
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import (
    HarnessTarget,
    RolloutRequest,
    RolloutResult,
    RolloutTurn,
)

__all__ = [
    "ALLOWED_PATCH_FILES",
    "ALLOWED_UPSTREAM_PATHS",
    "DENIED_CONTROL_PATHS",
    "ISOLATION_POLICY",
    "MAX_IMAGE_LABEL_LEN",
    "MINIMAL_CONTAINER_ENV_KEYS",
    "RELAY_IMAGE",
    "RESERVED_PATCH_ENV_KEYS",
    "RESERVED_PROXY_ENV_KEYS",
    "SENSITIVE_HEADERS",
    "TASK_CAP_DROP",
    "HarborOpenEnvBridge",
    "HarborPolicyUnavailable",
    "SandboxSecurityError",
    "TrajectoryAuthManager",
    "VerifiedTrajectoryToken",
    "assert_task_sandbox_safe",
    "build_container_env",
    "build_guarded_capture_asgi",
    "build_hardened_compose_overlay",
    "build_request_sampling_overrides",
    "cleanup_run_containers",
    "create_run_network",
    "discover_harbor_tasks",
    "ensure_secure_dir",
    "environment_links",
    "extract_bearer_token",
    "is_allowed_upstream_path",
    "isolated_task_config",
    "load_harness_patch_overlay",
    "normalize_openenv_llm_url",
    "sanitize_compose_and_task",
    "sanitize_headers_and_secrets",
    "stage_isolated_task",
    "stage_trials_dir",
    "start_capture_relay",
    "stop_capture_relay",
    "validate_harness_patch_dir",
    "verify_trial_network_policy",
    "write_sanitized_trace",
    "write_secure_json",
    "write_secure_text",
]

ALLOWED_UPSTREAM_PATHS: frozenset[str] = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/models",
    }
)
"""Exact inference paths a sandboxed harness container is allowed to call."""

DENIED_CONTROL_PATHS: frozenset[str] = frozenset(
    {
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
        "/sleep",
        "/wake_up",
        "/pause",
        "/resume",
        "/collective_rpc",
        "/init_communicator",
        "/is_sleeping",
        "/reset_prefix_cache",
        "/sessions",
        "/metrics",
    }
)
"""Explicitly documented vLLM control/dev and proxy-admin paths (blocked by default-deny)."""

SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "cookie",
        "set-cookie",
        "proxy-authorization",
        "x-auth-token",
        "x-forwarded-authorization",
    }
)
"""Headers stripped unconditionally before any trace or diagnostic persistence."""

MINIMAL_CONTAINER_ENV_KEYS: tuple[str, ...] = ("PATH", "HOME", "LANG", "TERM")
"""Base safe container environment keys passed to every sandbox."""

RESERVED_PROXY_ENV_KEYS: frozenset[str] = frozenset(
    {
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
    }
)
"""Proxy endpoint and trajectory-token env vars managed exclusively by Actuator."""

RESERVED_PATCH_ENV_KEYS: frozenset[str] = frozenset(
    {
        "ACTUATOR_HARNESS_PATCH_DIR",
        "ACTUATOR_SYSTEM_PROMPT_FILE",
        "ACTUATOR_SKILLS_DIR",
        "ACTUATOR_TOOL_RULES_FILE",
        "ACTUATOR_COMPACTION_CONFIG_FILE",
    }
)
"""Container environment keys reserved for read-only harness patch mounts."""

ALLOWED_PATCH_FILES: tuple[str, ...] = (
    "system_prompt.md",
    "skills",
    "tool_rules.yaml",
    "compaction_config.json",
)
"""Allowlisted files/directories accepted inside ``RolloutRequest.harness_patch_dir``."""

_CONTAINER_PATCH_MOUNT = "/actuator/harness_patch"
_VALID_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"off", "none", "on", "low", "medium", "high", "xhigh"}
)
_ANTHROPIC_THINKING_BUDGETS: dict[str, int] = {
    "low": 1024,
    "medium": 4096,
    "high": 16384,
    "xhigh": 32768,
}
_OPENENV_LEAF_SUFFIXES: tuple[str, ...] = (
    "/chat/completions",
    "/completions",
    "/responses",
    "/messages",
)

_DEFAULT_CONTAINER_ENV: dict[str, str] = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "TERM": "xterm-256color",
}

MAX_IMAGE_LABEL_LEN: int = 100
"""Maximum permitted length for container image references (excluding digest) and labels."""

ISOLATION_POLICY = "actuator.task-isolation/2"
"""Names the conditions every Harbor trial runs under: Harbor's egress control forced to
``no-network`` for the container's start, setup and verifier, the agent phase limited to the
batch's relay to the model (rollouts) or to nothing (verifier hygiene), and the container
hardening of :func:`build_hardened_compose_overlay`. Verifier-hygiene results are cached under
it (:func:`actuator.harness.hygiene_cache.control_key`), so a change to what a control can
reach or how its container is confined must change this name, and results judged under other
conditions are never reused. (The batch network's move to gateway mode ``isolated`` changed
nothing a hygiene control can reach: it reached nothing in any phase before and after, seen on
a live trial, so the name stayed.)"""

TASK_CAP_DROP: tuple[str, ...] = ("MKNOD", "NET_RAW", "SETPCAP", "SYS_CHROOT")
"""Capabilities taken from every task container, beyond what Docker's defaults already withhold
(``SYS_ADMIN``, ``NET_ADMIN``, ``SYS_PTRACE``, ...): raw packets (``NET_RAW``: ARP spoofing of
the other trials on the batch's shared network), device nodes, capability changes and
``chroot``. Not ``ALL``: Harbor copies a task's ``solution/`` and ``tests/`` in owned by the
host user and then runs ``chmod +x`` on them as the container's root, which needs ``FOWNER``;
with every capability dropped each reference script and verifier fails "Permission denied".
The rest of Docker's default set (``CHOWN``, ``DAC_OVERRIDE``, ``FOWNER``, ``SETUID``, ...) is
what tasks' setup and verifiers are written against; ``no-new-privileges`` stops any of it
being gained through a setuid program."""

RELAY_IMAGE = (
    "gogost/gost:3.2.7-nightly.20260602"
    "@sha256:afc0137758ab4ce399d47a299f9abbacbf522b52a17e59cbb4b4e7a1a66e9196"
)
"""The relay container's image (:func:`start_capture_relay`): gost, pinned by digest, the image
Harbor 0.25's own egress-control container is built from. Pulled once (about 50 MB); offline
after that."""

_RELAY_ALIAS = "actuator-relay"
_RELAY_PORT = 8080
_RELAY_SOCKET = "capture.sock"
_MIN_DOCKER = (28, 0)
"""Docker Engine 28.0 added gateway mode ``isolated`` for internal bridge networks (moby#49262):
the network gets no address on this computer."""
_ISOLATED_GATEWAY_OPTION = "com.docker.network.bridge.gateway_mode_ipv4"

_NO_NETWORK = "no-network"
_NETWORK_POLICY_KEYS: tuple[str, ...] = ("network_mode", "allowed_hosts", "allow_internet")
_POOL_EXHAUSTED_MARKERS: tuple[str, ...] = (
    "all predefined address pools have been fully subnetted",
    "could not find an available, non-overlapping",
)
_POOL_RETRY_S = 1800.0
_MAX_DISCOVERY_DEPTH = 4
_TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"
_INTERNAL_HEALTH_HEADER = "x-actuator-internal-health"

_ENV_INTERPOLATION_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?:[:?+-][^}]*)?\}")
_SIMPLE_ENV_VAR_RE = re.compile(r"(?<!\$)\$([A-Za-z_][A-Za-z0-9_]*)")
_DIGEST_SUFFIX_RE = re.compile(r"@sha256:[0-9a-f]{64}\Z")
_SAFE_TOKEN_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SAFE_TRAJ_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_DOCKER_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [0-9A-Z ]*PRIVATE KEY-----.*?-----END [0-9A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED_PEM_KEY]",
    ),
    (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
        "Bearer [REDACTED]",
    ),
    (
        re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{12,}\b"),
        "[REDACTED]",
    ),
    (
        re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
        "[REDACTED]",
    ),
    (
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        "[REDACTED]",
    ),
    (
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED]",
    ),
)

_FORBIDDEN_HOST_MOUNT_EXACT: frozenset[str] = frozenset(
    {
        "/",
        "/etc",
        "/proc",
        "/sys",
        "/dev",
        "/root",
        "/var",
        "/var/run",
        "/var/run/docker.sock",
        "/run/docker.sock",
        "/home",
        "/Users",
    }
)

_FORBIDDEN_HOST_MOUNT_SEGMENTS: tuple[str, ...] = (
    "docker.sock",
    "podman.sock",
    ".ssh",
    ".aws",
    ".kube",
    ".gnupg",
    ".docker",
)

_ALLOWED_SECURITY_OPTS: frozenset[str] = frozenset(
    {"no-new-privileges", "no-new-privileges:true", "no-new-privileges=true"}
)
"""The only ``security_opt`` a task's own Compose file may set (Actuator sets it anyway). Every
other value changes the container's confinement: ``seccomp:<file>``, ``apparmor:<profile>``,
``label:<...>``, ``systempaths=unconfined``."""


class SandboxSecurityError(ActuatorRefusal):
    """Raised when a task sandbox, compose file, proxy setting, or env fails security checks."""

    def __init__(
        self,
        message: str,
        *,
        violations: Sequence[str] = (),
        task_dir: Path | None = None,
    ) -> None:
        self.violations = tuple(violations)
        self.task_dir = task_dir
        facts: dict[str, Any] = {"violations": list(self.violations)}
        if task_dir is not None:
            facts["task_dir"] = str(task_dir)
        super().__init__(message, code="refused", facts=facts)


class HarborPolicyUnavailable(ActuatorRefusal):
    """This computer's Harbor cannot apply Actuator's network policy (no network plan to check,
    or its egress control inactive): no task can run here, so the whole batch stops. A task
    whose own settings defeat the policy raises :class:`SandboxSecurityError` instead."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="harbor_network_policy_unavailable")


def discover_harbor_tasks(dataset_dir: Path) -> list[Path]:
    """Discover Harbor task directories containing ``task.toml`` using pure stdlib.

    Searches ``dataset_dir/tasks/*/task.toml`` first when a ``tasks/`` directory
    exists, otherwise ``dataset_dir/*/task.toml`` (falling back to nested directories
    up to 4 levels deep if no immediate child holds ``task.toml``). Symlinks that
    escape ``dataset_dir`` and hidden directories are skipped. Results are sorted
    deterministically by task directory name.
    """
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Harbor dataset directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Harbor dataset path is not a directory: {root}")

    resolved_root = root.resolve()
    search_base = root / "tasks" if (root / "tasks").is_dir() and not (root / "tasks").is_symlink() else root

    def _safe_dir(path: Path) -> bool:
        if path.name.startswith(".") or path.is_symlink() or not path.is_dir():
            return False
        try:
            return path.resolve().is_relative_to(resolved_root)
        except OSError:
            return False

    direct = [
        child
        for child in sorted(search_base.iterdir(), key=lambda p: p.name)
        if _safe_dir(child) and (child / "task.toml").is_file() and not (child / "task.toml").is_symlink()
    ]
    if direct:
        return sorted(direct, key=lambda p: (p.name, p.relative_to(root).as_posix()))

    if search_base == root and (root / "task.toml").is_file() and not (root / "task.toml").is_symlink():
        return [root]

    found: list[Path] = []

    def _walk(folder: Path, depth: int) -> None:
        for child in sorted(folder.iterdir(), key=lambda p: p.name):
            if not _safe_dir(child):
                continue
            toml_file = child / "task.toml"
            if toml_file.is_file() and not toml_file.is_symlink():
                found.append(child)
            elif depth < _MAX_DISCOVERY_DEPTH:
                _walk(child, depth + 1)

    _walk(search_base, 1)
    return sorted(found, key=lambda p: (p.name, p.relative_to(root).as_posix()))


def is_allowed_upstream_path(path: str) -> bool:
    """Return ``True`` strictly for allowlisted inference paths; deny all control/dev routes.

    Rejects query strings, fragments, percent-encoding, backslashes, matrix parameters,
    path traversal (``..``), double slashes, non-canonical paths, absolute URLs, and all
    vLLM control/dev endpoints (``/v1/load_lora_adapter``, ``/sleep``, ``/pause``, etc.).
    """
    if not isinstance(path, str) or not path or not path.startswith("/"):
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch in "?#\\% ;" for ch in path):
        return False
    if ".." in path or "//" in path or "/./" in path or path.endswith("/."):
        return False
    parsed = urllib.parse.urlsplit(path)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        return False
    if posixpath.normpath(path) != path:
        return False
    if path in DENIED_CONTROL_PATHS:
        return False
    return path in ALLOWED_UPSTREAM_PATHS


@dataclass(frozen=True)
class VerifiedTrajectoryToken:
    """Identity extracted from a verified HMAC-SHA256 trajectory token."""

    run_id: str
    group_id: str
    traj_id: str


class TrajectoryAuthManager:
    """Per-run CSPRNG secret and HMAC-SHA256 bearer token issuer/verifier."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        run_secret: str | None = None,
    ) -> None:
        resolved_run_id = run_id if run_id is not None else f"run-{secrets.token_hex(8)}"
        if not isinstance(resolved_run_id, str) or not _SAFE_TOKEN_PART_RE.fullmatch(
            resolved_run_id
        ):
            raise ValueError(
                f"invalid run_id {resolved_run_id!r}; expected 1-64 [A-Za-z0-9_-] characters without dots"
            )
        resolved_secret = run_secret if run_secret is not None else secrets.token_urlsafe(32)
        if not isinstance(resolved_secret, str) or not resolved_secret:
            raise ValueError("run_secret must be a non-empty string")
        self.run_id = resolved_run_id
        self._run_secret = resolved_secret
        self._secret_bytes = resolved_secret.encode("utf-8")

    @property
    def run_secret(self) -> str:
        """Per-run 256-bit secret used as the HMAC signing key."""
        return self._run_secret

    def __repr__(self) -> str:
        return f"TrajectoryAuthManager(run_id={self.run_id!r}, run_secret='<redacted>')"

    def _sign(self, run_id: str, group_id: str, traj_id: str) -> str:
        payload = f"{run_id}\x00{group_id}\x00{traj_id}".encode()
        return hmac.new(self._secret_bytes, payload, hashlib.sha256).hexdigest()

    def issue_token(self, group_id: str, traj_id: str) -> str:
        """Mint ``f"{run_id}.{group_id}.{traj_id}.{sig}"`` signed with HMAC-SHA256."""
        if not isinstance(group_id, str) or not _SAFE_TOKEN_PART_RE.fullmatch(group_id):
            raise ValueError(
                f"invalid group_id {group_id!r}; expected 1-64 [A-Za-z0-9_-] characters without dots"
            )
        if not isinstance(traj_id, str) or not _SAFE_TRAJ_PART_RE.fullmatch(traj_id):
            raise ValueError(
                f"invalid traj_id {traj_id!r}; expected 1-128 [A-Za-z0-9._-] characters"
            )
        sig = self._sign(self.run_id, group_id, traj_id)
        return f"{self.run_id}.{group_id}.{traj_id}.{sig}"

    def authenticate(
        self,
        token: str | None,
        *,
        expected_group_id: str | None = None,
        expected_traj_id: str | None = None,
    ) -> VerifiedTrajectoryToken | None:
        """Verify ``token`` in constant time and return parsed identity or ``None``."""
        if not isinstance(token, str) or not token or any(ch.isspace() for ch in token):
            return None
        payload, sep, offered_sig = token.rpartition(".")
        if sep != "." or len(offered_sig) != 64:
            return None
        parts = payload.split(".", 2)
        if len(parts) != 3:
            return None
        tok_run_id, tok_group_id, tok_traj_id = parts
        if not tok_run_id or not tok_group_id or not tok_traj_id:
            return None
        if not _SAFE_TOKEN_PART_RE.fullmatch(tok_run_id):
            return None
        if not _SAFE_TOKEN_PART_RE.fullmatch(tok_group_id):
            return None
        if not _SAFE_TRAJ_PART_RE.fullmatch(tok_traj_id):
            return None

        expected_sig = self._sign(tok_run_id, tok_group_id, tok_traj_id)
        sig_ok = hmac.compare_digest(offered_sig, expected_sig)
        run_ok = hmac.compare_digest(tok_run_id, self.run_id)
        if not (sig_ok and run_ok):
            return None
        if expected_group_id is not None and not hmac.compare_digest(
            tok_group_id, expected_group_id
        ):
            return None
        if expected_traj_id is not None and not hmac.compare_digest(
            tok_traj_id, expected_traj_id
        ):
            return None
        return VerifiedTrajectoryToken(
            run_id=tok_run_id,
            group_id=tok_group_id,
            traj_id=tok_traj_id,
        )

    def verify_token(
        self,
        token: str | None,
        *,
        expected_group_id: str | None = None,
        expected_traj_id: str | None = None,
    ) -> bool:
        """Return ``True`` iff ``token`` is validly HMAC-signed for this run."""
        return (
            self.authenticate(
                token,
                expected_group_id=expected_group_id,
                expected_traj_id=expected_traj_id,
            )
            is not None
        )


def extract_bearer_token(headers: Mapping[str, str]) -> str | None:
    """Extract trajectory bearer/API token from standard OpenAI/Anthropic/Google headers."""
    lowered = {str(k).lower(): str(v) for k, v in headers.items()}
    auth = lowered.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        return tok or None
    for key in ("x-api-key", "x-goog-api-key"):
        val = lowered.get(key, "").strip()
        if val:
            return val
    return None


def _redact_text(text: str, *, extra_secrets: Sequence[str] = ()) -> str:
    cleaned = text
    for secret in extra_secrets:
        if secret and len(secret) >= 8:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def sanitize_headers_and_secrets(
    headers: Mapping[str, str] | None,
    body_text: str | None = None,
    *,
    extra_secrets: Sequence[str] = (),
) -> tuple[dict[str, str], str]:
    """Strip sensitive auth/cookie headers and redact credentials before any trace write."""
    clean_headers: dict[str, str] = {}
    for key, value in (headers or {}).items():
        if str(key).lower() in SENSITIVE_HEADERS:
            continue
        clean_headers[str(key)] = _redact_text(str(value), extra_secrets=extra_secrets)
    clean_body = _redact_text(body_text or "", extra_secrets=extra_secrets)
    return clean_headers, clean_body


def ensure_secure_dir(path: Path) -> Path:
    """Create ``path`` if absent and enforce ``0700`` owner-only directory permissions."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(target, 0o700)
    return target


def write_secure_text(path: Path, text: str) -> Path:
    """Write ``text`` atomically with ``0700`` parent directory and ``0600`` file mode."""
    target = Path(path)
    ensure_secure_dir(target.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return target


def write_secure_json(path: Path, payload: Any) -> Path:
    """Serialize JSON atomically with ``0700`` parent directory and ``0600`` file mode."""
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    return write_secure_text(path, text)


def write_sanitized_trace(
    trace_path: Path,
    *,
    headers: Mapping[str, str] | None,
    body_text: str | None,
    metadata: Mapping[str, Any] | None = None,
    extra_secrets: Sequence[str] = (),
) -> Path:
    """Sanitize headers and body BEFORE persisting a ``0600`` trace file in a ``0700`` dir."""
    clean_headers, clean_body = sanitize_headers_and_secrets(
        headers, body_text, extra_secrets=extra_secrets
    )
    record: dict[str, Any] = {
        "headers": clean_headers,
        "body": clean_body,
    }
    if metadata is not None:
        raw_meta = json.dumps(dict(metadata), sort_keys=True, default=str)
        record["metadata"] = json.loads(_redact_text(raw_meta, extra_secrets=extra_secrets))
    return write_secure_json(trace_path, record)


def normalize_openenv_llm_url(url: str) -> str:
    """Normalize an inference base URL to OpenEnv 0.16's canonical ``InferenceClient`` convention.

    OpenEnv 0.16's ``openai_api_base`` appends ``/v1`` when the URL has no path component and
    preserves non-empty API roots (such as ``/v1`` or ``/v1beta/openai``), while
    ``Upstream.cache_key`` keys strictly on ``llm_url.rstrip("/")``. Normalizing every caller
    to the canonical API root (stripping accidental leaf routes like ``/chat/completions`` and
    ensuring bare ``http://host:port`` becomes ``http://host:port/v1``) guarantees consistent
    upstream routing and probe cache reuse across training, pipeline, and eval paths.
    """
    raw = str(url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid OpenEnv llm_url {url!r}; expected http:// or https:// URL")
    path = parsed.path.rstrip("/")
    for suffix in _OPENENV_LEAF_SUFFIXES:
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    if not path:
        path = "/v1"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _collect_allowlisted_patch_files(patch_root: Path) -> dict[str, Any]:
    """Locate and validate readable allowlisted harness files inside ``patch_root``."""
    resolved_root = patch_root.resolve()
    found: dict[str, Any] = {
        "system_prompt": None,
        "skills": [],
        "tool_rules": None,
        "compaction_config": None,
    }

    def _safe_file(candidate: Path) -> Path:
        if candidate.is_symlink():
            try:
                resolved = candidate.resolve()
            except OSError as exc:
                raise ActuatorRefusal(
                    f"Harness patch contains unreadable symlink: {candidate}",
                    code="refused",
                    facts={"harness_patch_dir": str(patch_root)},
                ) from exc
            if not resolved.is_relative_to(resolved_root):
                raise ActuatorRefusal(
                    f"Harness patch symlink escapes patch directory: {candidate}",
                    code="refused",
                    facts={"harness_patch_dir": str(patch_root)},
                )
        return candidate

    sys_file = patch_root / "system_prompt.md"
    if sys_file.exists():
        if not sys_file.is_file():
            raise ActuatorRefusal(
                f"Harness patch 'system_prompt.md' is not a regular file: {sys_file}",
                code="refused",
                facts={"harness_patch_dir": str(patch_root)},
            )
        found["system_prompt"] = _safe_file(sys_file)

    skills_dir = patch_root / "skills"
    if skills_dir.exists():
        if skills_dir.is_symlink():
            try:
                if not skills_dir.resolve().is_relative_to(resolved_root):
                    raise ActuatorRefusal(
                        f"Harness patch 'skills' symlink escapes patch directory: {skills_dir}",
                        code="refused",
                        facts={"harness_patch_dir": str(patch_root)},
                    )
            except OSError as exc:
                raise ActuatorRefusal(
                    f"Harness patch 'skills' symlink is unreadable: {skills_dir}",
                    code="refused",
                    facts={"harness_patch_dir": str(patch_root)},
                ) from exc
        if not skills_dir.is_dir():
            raise ActuatorRefusal(
                f"Harness patch 'skills' must be a directory: {skills_dir}",
                code="refused",
                facts={"harness_patch_dir": str(patch_root)},
            )
        skill_files: list[Path] = []
        for item in sorted(skills_dir.rglob("*.md")):
            if item.is_file():
                skill_files.append(_safe_file(item))
        found["skills"] = skill_files

    rules_file = patch_root / "tool_rules.yaml"
    if rules_file.exists():
        if not rules_file.is_file():
            raise ActuatorRefusal(
                f"Harness patch 'tool_rules.yaml' is not a regular file: {rules_file}",
                code="refused",
                facts={"harness_patch_dir": str(patch_root)},
            )
        found["tool_rules"] = _safe_file(rules_file)

    compaction_file = patch_root / "compaction_config.json"
    if compaction_file.exists():
        if not compaction_file.is_file():
            raise ActuatorRefusal(
                f"Harness patch 'compaction_config.json' is not a regular file: {compaction_file}",
                code="refused",
                facts={"harness_patch_dir": str(patch_root)},
            )
        found["compaction_config"] = _safe_file(compaction_file)

    return found


def validate_harness_patch_dir(patch_dir: Path | str) -> Path:
    """Validate that ``patch_dir`` exists and contains readable allowlisted harness files.

    Raises :class:`~actuator.errors.ActuatorRefusal` if the directory is missing, unreadable,
    contains escaping symlinks, has invalid ``compaction_config.json``, or contains none of
    ``system_prompt.md``, ``skills/*.md``, ``tool_rules.yaml``, or ``compaction_config.json``.
    """
    target = Path(patch_dir)
    if not target.exists():
        raise ActuatorRefusal(
            f"Harness patch directory does not exist: {target}",
            code="refused",
            facts={"harness_patch_dir": str(target)},
        )
    if not target.is_dir():
        raise ActuatorRefusal(
            f"Harness patch path is not a directory: {target}",
            code="refused",
            facts={"harness_patch_dir": str(target)},
        )

    found = _collect_allowlisted_patch_files(target)
    all_files: list[Path] = []
    if found["system_prompt"] is not None:
        all_files.append(found["system_prompt"])
    all_files.extend(found["skills"])
    if found["tool_rules"] is not None:
        all_files.append(found["tool_rules"])
    if found["compaction_config"] is not None:
        all_files.append(found["compaction_config"])

    if not all_files:
        raise ActuatorRefusal(
            f"Harness patch directory {target} contains no allowlisted harness files "
            f"(expected at least one of system_prompt.md, skills/*.md, tool_rules.yaml, "
            f"or compaction_config.json).",
            code="refused",
            facts={"harness_patch_dir": str(target), "allowlist": list(ALLOWED_PATCH_FILES)},
        )

    for file_path in all_files:
        try:
            content = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ActuatorRefusal(
                f"Harness patch file is unreadable ({file_path}): {exc}",
                code="refused",
                facts={"harness_patch_dir": str(target), "file": str(file_path)},
            ) from exc
        if file_path.name == "compaction_config.json":
            try:
                parsed = json.loads(content)
            except ValueError as exc:
                raise ActuatorRefusal(
                    f"Harness patch compaction_config.json is not valid JSON ({file_path}): {exc}",
                    code="refused",
                    facts={"harness_patch_dir": str(target), "file": str(file_path)},
                ) from exc
            if not isinstance(parsed, dict):
                raise ActuatorRefusal(
                    f"Harness patch compaction_config.json must be a JSON object ({file_path}).",
                    code="refused",
                    facts={"harness_patch_dir": str(target), "file": str(file_path)},
                )

    return target.resolve()


def load_harness_patch_overlay(patch_dir: Path | str) -> str:
    """Load ``system_prompt.md``, ``skills/*.md``, and ``tool_rules.yaml`` into one overlay block."""
    resolved = validate_harness_patch_dir(patch_dir)
    found = _collect_allowlisted_patch_files(resolved)
    sections: list[str] = []

    if found["system_prompt"] is not None:
        text = found["system_prompt"].read_text(encoding="utf-8").strip()
        if text:
            sections.append(text)

    for skill_path in found["skills"]:
        skill_text = skill_path.read_text(encoding="utf-8").strip()
        if skill_text:
            rel = skill_path.relative_to(resolved).as_posix()
            sections.append(f"## Skill ({rel})\n{skill_text}")

    if found["tool_rules"] is not None:
        rules_text = found["tool_rules"].read_text(encoding="utf-8").strip()
        if rules_text:
            sections.append(f"## Tool Rules\n{rules_text}")

    return "\n\n".join(sections)


def build_request_sampling_overrides(
    *,
    seed: int | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build per-trajectory request overrides for ``seed`` and ``reasoning_effort``.

    Maps ``"off"`` / ``"none"`` to ``chat_template_kwargs: {"enable_thinking": False}``, ``"on"``
    to ``chat_template_kwargs: {"enable_thinking": True}``, and
    ``"low"`` / ``"medium"`` / ``"high"`` / ``"xhigh"`` to ``reasoning_effort: <val>``.
    """
    overrides: dict[str, Any] = {}
    if seed is not None:
        overrides["seed"] = int(seed)
    if reasoning_effort is not None and str(reasoning_effort).strip():
        eff = str(reasoning_effort).strip().lower()
        if eff not in _VALID_REASONING_EFFORTS:
            raise ActuatorRefusal(
                f"Unsupported reasoning_effort {reasoning_effort!r}; expected one of "
                f"{', '.join(sorted(_VALID_REASONING_EFFORTS))}.",
                code="refused",
                facts={"reasoning_effort": reasoning_effort},
            )
        if eff in ("off", "none"):
            overrides["chat_template_kwargs"] = {"enable_thinking": False}
        elif eff == "on":
            overrides["chat_template_kwargs"] = {"enable_thinking": True}
        else:
            overrides["reasoning_effort"] = eff
    return overrides


def _refuse_container_runs() -> None:
    """Refuse here, before any batch network, relay or bake, where agent-task containers cannot
    run (:func:`actuator.harness.contracts.container_runs_refusal`, the one platform rule)."""
    from actuator.harness.contracts import container_runs_refusal

    refusal = container_runs_refusal()
    if refusal is not None:
        raise ActuatorRefusal(refusal + " Nothing was run.", code="container_runs_unsupported")


def _docker_server_version(docker: str) -> tuple[int, int] | None:
    """``(major, minor)`` of the Docker Engine this computer talks to, or ``None`` if unknown."""
    try:
        proc = subprocess.run(
            [docker, "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.match(r"\s*(\d+)\.(\d+)", proc.stdout or "")
    if proc.returncode != 0 or found is None:
        return None
    return int(found.group(1)), int(found.group(2))


def _network_is_isolated(docker: str, name: str) -> tuple[bool, str]:
    """Whether Docker made ``name`` internal, in gateway mode ``isolated``, with no gateway
    address on this computer and no IPv6; and what it reports otherwise."""
    try:
        proc = subprocess.run(
            [docker, "network", "inspect", name, "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        info = json.loads(proc.stdout) if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        info = None
    if not isinstance(info, Mapping):
        return False, "Docker did not describe the network"
    options = info.get("Options") if isinstance(info.get("Options"), Mapping) else {}
    ipam = info.get("IPAM") if isinstance(info.get("IPAM"), Mapping) else {}
    gateways = [
        str(cfg.get("Gateway") or "")
        for cfg in (ipam.get("Config") or [])
        if isinstance(cfg, Mapping) and str(cfg.get("Gateway") or "").strip()
    ]
    seen = (
        f"internal={info.get('Internal')}, gateway mode={options.get(_ISOLATED_GATEWAY_OPTION)!r}, "
        f"gateway addresses={gateways}, IPv6={info.get('EnableIPv6')}"
    )
    ok = (
        info.get("Internal") is True
        and options.get(_ISOLATED_GATEWAY_OPTION) == "isolated"
        and not gateways
        and not info.get("EnableIPv6")
    )
    return ok, seen


def create_run_network(run_id: str, *, wait_s: float = _POOL_RETRY_S) -> str:
    """Create the one Docker network a batch of trials shares; return its name.

    Every trial of the batch joins it through :func:`build_hardened_compose_overlay`
    (``networks.default`` external), so a batch takes one of Docker's ~31 address ranges
    instead of one per trial. It is ``--internal`` (no route off it) in gateway mode
    ``isolated`` (Docker 28 or newer), so this computer has no address on it, and IPv6 is off:
    a container on it reaches nothing on this computer or beyond, whatever host name it sends
    (Harbor's egress control judges by the HTTP ``Host`` or TLS SNI a client sends, then
    connects where the client dialled, so it cannot be the boundary). The batch's relay
    container (:func:`start_capture_relay`) is the one way to the model. Docker's own report
    of the network is checked after it is made, and anything else is refused. The network is
    labelled ``actuator.run_id=<run_id>`` so :func:`cleanup_run_containers` removes it. While
    Docker has no free address range it waits (up to ``wait_s``), then refuses: every trial
    needs the network, so nothing could run.
    """
    _refuse_container_runs()
    if not _SAFE_DOCKER_IDENT_RE.fullmatch(run_id):
        raise SandboxSecurityError(
            f"invalid run_id {run_id!r} for a Docker network label",
            violations=(f"unsafe run_id label: {run_id!r}",),
        )
    docker = shutil.which("docker")
    if docker is None:
        raise ActuatorRefusal(
            "Docker is not installed or not on PATH, so no task container can run. Nothing was run.",
            code="docker_unavailable",
        )
    version = _docker_server_version(docker)
    needed = ".".join(map(str, _MIN_DOCKER))
    if version is None or version < _MIN_DOCKER:
        found = "an unknown version (is Docker running?)" if version is None else ".".join(map(str, version))
        raise ActuatorRefusal(
            f"Agent tasks need Docker Engine {needed} or newer, which can give a task network no "
            f"address on this computer; this Docker is {found}. Update Docker, then run again. "
            "Nothing was run.",
            code="docker_too_old",
        )
    name = f"actuator-{run_id}"
    give_up_at = time.monotonic() + wait_s
    told = False
    while True:
        proc = subprocess.run(
            [docker, "network", "create", "--driver", "bridge", "--internal", "--ipv6=false",
             "--opt", f"{_ISOLATED_GATEWAY_OPTION}=isolated",
             "--label", f"actuator.run_id={run_id}", name],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode == 0:
            break
        said = " ".join((proc.stderr or proc.stdout or "").split())
        exhausted = any(marker in said for marker in _POOL_EXHAUSTED_MARKERS)
        if not exhausted or time.monotonic() >= give_up_at:
            raise ActuatorRefusal(
                f"Docker could not create the network this run's task containers share ({said[-300:]})."
                + (
                    " Docker has no free network address range: other projects' networks hold "
                    "them all. Remove networks nothing uses with `docker network prune`, then run "
                    "again."
                    if exhausted
                    else " Check that Docker is running, then run again."
                )
                + " Nothing was run.",
                code="docker_network_unavailable",
            )
        if not told:
            print(
                "actuator: Docker has no free network address range; waiting for one to free "
                f"up (up to {wait_s / 60:.0f} minutes) ...",
                file=sys.stderr,
                flush=True,
            )
            told = True
        time.sleep(random.uniform(5.0, 15.0))
    isolated, seen = _network_is_isolated(docker, name)
    if not isolated:
        subprocess.run([docker, "network", "rm", name], capture_output=True, timeout=30, check=False)
        raise ActuatorRefusal(
            f"Docker made the network {name} reachable from this computer ({seen}), so task "
            f"containers could reach it. Agent tasks need Docker Engine {needed} or newer with "
            "its bridge driver. Nothing was run.",
            code="docker_network_unavailable",
        )
    return name


def _ensure_relay_image(docker: str) -> None:
    """Make :data:`RELAY_IMAGE` present (pulled once), or refuse in plain words."""
    present = subprocess.run(
        [docker, "image", "inspect", RELAY_IMAGE], capture_output=True, timeout=60, check=False
    )
    if present.returncode == 0:
        return
    print(
        "actuator: downloading the relay that connects task containers to the model (one time, "
        "about 50 MB) ...",
        file=sys.stderr,
        flush=True,
    )
    pulled = subprocess.run(
        [docker, "pull", "--quiet", RELAY_IMAGE], capture_output=True, text=True, timeout=900, check=False
    )
    if pulled.returncode != 0:
        said = " ".join((pulled.stderr or pulled.stdout or "").split())[-300:]
        raise ActuatorRefusal(
            f"Could not download the relay image {RELAY_IMAGE} that connects task containers to "
            f"the model ({said}). Connect to the internet once to download it (about 50 MB); "
            "after that it works offline. Nothing was run.",
            code="relay_unavailable",
        )


def stop_capture_relay(run_id: str) -> None:
    """Remove the batch's relay container (:func:`start_capture_relay`), if it is there."""
    docker = shutil.which("docker")
    if docker is None or not _SAFE_DOCKER_IDENT_RE.fullmatch(run_id):
        return
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [docker, "rm", "--force", f"actuator-relay-{run_id}"],
            capture_output=True,
            timeout=60,
            check=False,
        )


def start_capture_relay(
    run_id: str, network: str, socket_path: Path, *, health_token: str
) -> str:
    """Start the batch's relay container and return the URL task containers use for the model.

    The relay (:data:`RELAY_IMAGE`) is the one container on the batch's network
    (:func:`create_run_network`) that leads anywhere: it forwards TCP port 8080, reached as
    ``actuator-relay``, to the capture proxy's ``0600`` Unix socket ``socket_path``, whose folder
    is mounted read-only. It runs as this computer's user (so it may open the socket), with a
    read-only root, every capability dropped, ``no-new-privileges``, and pids and memory limits,
    and it is labelled ``actuator.run_id=<run_id>`` so :func:`cleanup_run_containers` removes it
    with the batch. Before any trial starts, a throwaway container on the same network must get
    the proxy's health answer through the relay; otherwise the batch is refused.
    """
    _refuse_container_runs()
    if not _SAFE_DOCKER_IDENT_RE.fullmatch(run_id):
        raise SandboxSecurityError(
            f"invalid run_id {run_id!r} for a relay container",
            violations=(f"unsafe run_id label: {run_id!r}",),
        )
    if not _SAFE_DOCKER_IDENT_RE.fullmatch(network):
        raise SandboxSecurityError(
            f"invalid Docker network {network!r} for a relay container",
            violations=(f"unsafe network: {network!r}",),
        )
    docker = shutil.which("docker")
    if docker is None:
        raise ActuatorRefusal(
            "Docker is not installed or not on PATH, so no task container can run. Nothing was run.",
            code="docker_unavailable",
        )
    _ensure_relay_image(docker)
    user = f"{os.getuid()}:{os.getgid()}"
    confined = [
        "--label", f"actuator.run_id={run_id}",
        "--network", network,
        "--user", user,
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
    ]
    started = subprocess.run(
        [docker, "run", "--detach", "--name", f"actuator-relay-{run_id}", *confined,
         "--network-alias", _RELAY_ALIAS, "--pids-limit", "64", "--memory", "64m",
         "--memory-swap", "64m", "--volume", f"{socket_path.parent}:/relay:ro",
         RELAY_IMAGE, "-L", f"tcp://:{_RELAY_PORT}", "-F", f"unix:///relay/{socket_path.name}"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if started.returncode != 0:
        said = " ".join((started.stderr or started.stdout or "").split())[-300:]
        raise ActuatorRefusal(
            f"Docker could not start the relay that connects task containers to the model "
            f"({said}). Nothing was run.",
            code="relay_unavailable",
        )
    url = f"http://{_RELAY_ALIAS}:{_RELAY_PORT}"
    said = ""
    for _ in range(10):
        check = subprocess.run(
            [docker, "run", "--rm", *confined, "--pids-limit", "16", "--memory", "32m",
             "--entrypoint", "wget", RELAY_IMAGE, "-q", "-O", "/dev/null", "-T", "5",
             "--header", f"{_INTERNAL_HEALTH_HEADER}: {health_token}", f"{url}/health"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if check.returncode == 0:
            return url
        said = " ".join((check.stderr or check.stdout or "").split())[-300:]
        time.sleep(1.0)
    stop_capture_relay(run_id)
    raise ActuatorRefusal(
        f"Task containers could not reach the model through Actuator's relay ({said or 'no answer'}). "
        f"The relay opens this run's socket in {socket_path.parent}; Docker must be able to "
        "mount that folder into a container running as your user (a Docker installed as a snap, "
        "rootless Docker or SELinux labelling can prevent it). Nothing was run.",
        code="relay_unavailable",
    )


def build_hardened_compose_overlay(
    target: HarnessTarget,
    *,
    run_id: str,
    run_network: str,
    harness_patch_dir: Path | str | None = None,
) -> dict[str, Any]:
    """The Docker Compose overlay (Harbor ``extra_docker_compose``) every trial runs with.

    ``services.main``: ``cap_drop`` :data:`TASK_CAP_DROP`, ``no-new-privileges:true``, ``pids_limit``, equal
    memory and swap limits, the ``actuator.run_id`` label and, when ``harness_patch_dir`` is
    given, that folder mounted read-only at ``/actuator/harness_patch``. No ``/tmp`` tmpfs: it
    would hide what the image keeps in ``/tmp`` (Harbor runs hermes with ``HERMES_HOME=/tmp/hermes``,
    so a pre-installed hermes lives there, and task images may ship files there).
    It sets NO ``networks`` or ``network_mode`` on ``main``: Harbor routes a service through its
    egress-control container only when no Compose file names that service's networking, so
    ``main`` keeps sharing that container's network namespace and Harbor's policy applies on
    top of the network's own shape. Top level: the project's ``default`` network is the batch's
    shared ``run_network`` (:func:`create_run_network`: no route off it, no address of this
    computer on it), which leaves that routing intact.
    """
    net = str(run_network).strip()
    if not net or net.lower() in {"host", "none", "bridge"} or not _SAFE_DOCKER_IDENT_RE.fullmatch(net):
        raise SandboxSecurityError(
            f"invalid or unsafe Docker network {run_network!r} for task containers",
            violations=(f"unsafe network: {run_network!r}",),
        )
    if not isinstance(run_id, str) or not _SAFE_DOCKER_IDENT_RE.fullmatch(run_id):
        raise SandboxSecurityError(
            f"invalid run_id {run_id!r} for Docker container label",
            violations=(f"unsafe run_id label: {run_id!r}",),
        )
    if target.pids_limit < 1:
        raise ValueError(f"pids_limit must be >= 1, got {target.pids_limit}")
    if target.memory_mb < 64:
        raise ValueError(f"memory_mb must be >= 64, got {target.memory_mb}")
    mem_spec = f"{int(target.memory_mb)}m"
    main_svc: dict[str, Any] = {
        "cap_drop": list(TASK_CAP_DROP),
        "security_opt": ["no-new-privileges:true"],
        "pids_limit": int(target.pids_limit),
        "mem_limit": mem_spec,
        "memswap_limit": mem_spec,
        "labels": {"actuator.run_id": run_id},
    }
    if harness_patch_dir is not None:
        resolved_patch = validate_harness_patch_dir(harness_patch_dir)
        main_svc["volumes"] = [f"{resolved_patch}:{_CONTAINER_PATCH_MOUNT}:ro"]
    return {
        "services": {"main": main_svc},
        "networks": {"default": {"name": net, "external": True}},
    }


# ---------------------------------------------------------------------------
# Forced network policy (Harbor's own egress control on every trial)
# ---------------------------------------------------------------------------


def isolated_task_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """A parsed ``task.toml`` with every network setting replaced by Actuator's policy.

    Whatever the task declares (``public``, ``allowlist``, ``allow_internet``, or nothing,
    which Harbor treats as ``public``), the result asks Harbor for ``no-network`` in every
    place a policy can be set: ``[environment]`` (the container's start and setup), ``[agent]``,
    ``[verifier]``, a separate ``[verifier.environment]``, and the same tables of every
    ``[[steps]]`` entry (whose own settings are removed, so they inherit these). The agent
    phase of a harness rollout is widened to the batch's relay to the model alone by the
    trial's ``agent.extra_allowed_hosts``, never by the task. Everything else is kept as written.
    """
    out = copy.deepcopy(dict(cfg))

    def _clean(table: Any) -> dict[str, Any] | None:
        if not isinstance(table, dict):
            return None
        for key in _NETWORK_POLICY_KEYS:
            table.pop(key, None)
        return table

    for name in ("environment", "agent", "verifier"):
        section = out.get(name)
        if section is None:
            section = out[name] = {}
        if not isinstance(section, dict):
            raise SandboxSecurityError(
                f"task.toml [{name}] is not a table, so its network policy cannot be set",
                violations=(f"task.toml [{name}] is not a table",),
            )
        _clean(section)
        section["network_mode"] = _NO_NETWORK
    verifier_env = _clean(out["verifier"].get("environment"))
    if verifier_env is not None:
        verifier_env["network_mode"] = _NO_NETWORK
    steps = out.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            _clean(step.get("agent"))
            step_verifier = _clean(step.get("verifier"))
            if step_verifier is not None:
                step_env = _clean(step_verifier.get("environment"))
                if step_env is not None:
                    step_env["network_mode"] = _NO_NETWORK
    return out


def environment_links(task_dir: Path) -> list[str]:
    """Every link inside ``task_dir/environment`` (the task image's build folder), as paths
    relative to the task. None is allowed: a copy of the folder (:func:`stage_isolated_task`, a
    harness install) replaces a link by what it points to, so a link to ``../solution`` would
    put the reference solution into the agent's image, where ``docker build`` itself would
    have kept a dangling link."""
    root = Path(task_dir)
    env_dir = root / "environment"
    if not env_dir.is_dir() or env_dir.is_symlink():
        return ["environment"] if env_dir.is_symlink() else []
    return sorted(
        path.relative_to(root).as_posix() for path in env_dir.rglob("*") if path.is_symlink()
    )


def stage_isolated_task(
    task_dir: Path,
    dest: Path,
    *,
    docker_image: str | None = None,
) -> Path:
    """Copy ``task_dir`` to ``dest`` with :func:`isolated_task_config` written into its task.toml.

    ``docker_image`` (a pre-installed harness image) replaces ``[environment] docker_image``.
    ``dest`` keeps the task's folder name as its last part (Harbor names the task by it) and
    must not exist yet. The rewritten file is read back and compared with what was meant, so a
    task.toml that does not survive the rewrite is refused rather than run differently. A link
    inside ``environment/`` is refused: the copy would replace it by what it points to, which
    could put the task's ``solution/`` or ``tests/`` into the agent's image.
    """
    src = Path(task_dir)
    out = Path(dest)
    links = environment_links(src)
    if links:
        raise SandboxSecurityError(
            f"Task {src.name!r} has links inside environment/ ({', '.join(links[:3])}); copying "
            "the task would replace them by what they point to.",
            violations=tuple(f"environment/ link: {link}" for link in links),
            task_dir=src,
        )
    try:
        with (src / "task.toml").open("rb") as handle:
            cfg = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SandboxSecurityError(
            f"Cannot read {src / 'task.toml'}: {exc}",
            violations=(f"unreadable task.toml: {exc}",),
            task_dir=src,
        ) from None
    forced = isolated_task_config(cfg)
    if docker_image is not None:
        forced["environment"]["docker_image"] = docker_image

    import toml  # Harbor's own dependency; only reached on a machine that runs Harbor trials.

    text = toml.dumps(forced)
    expected = json.loads(json.dumps(forced, default=str, sort_keys=True))
    reparsed = json.loads(json.dumps(tomllib.loads(text), default=str, sort_keys=True))
    if reparsed != expected:
        raise SandboxSecurityError(
            f"Could not rewrite {src / 'task.toml'} with Actuator's network policy without "
            "changing its other settings.",
            violations=("task.toml does not survive the network-policy rewrite",),
            task_dir=src,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, out, symlinks=False)
    (out / "task.toml").write_text(text, encoding="utf-8")
    return out


def verify_trial_network_policy(trial: Any, *, agent_hosts: Sequence[str] = ()) -> None:
    """Refuse a Harbor trial unless the network plan Harbor will apply is exactly Actuator's.

    Reads the plan from Harbor itself (``Trial._network_plan``, what the trial applies at each
    phase, including any inference host Harbor would add on its own) for the task and each of
    its steps, and requires: the container's start and setup with no network, the agent phase
    with no network (``agent_hosts`` empty) or with exactly ``agent_hosts`` (the batch's relay
    to the model), the verifier phase and any separate verifier container with no network, and
    Harbor's egress control active on the task container. Raises
    :class:`HarborPolicyUnavailable` when this computer's Harbor cannot apply the policy at all
    (no plan to read, egress control inactive: nothing can run here), and
    :class:`SandboxSecurityError` naming every difference when this task's plan differs.
    """
    from harbor.models.task.config import NetworkMode

    plan_for = getattr(trial, "_network_plan", None)
    if not callable(plan_for):
        raise HarborPolicyUnavailable(
            "This Harbor release does not expose the network plan Actuator checks before a task "
            "container starts, so no task can run with Actuator's isolation. Install the Harbor "
            "release Actuator pins (0.25), for example pip install 'actuator-train[harbor]'. "
            "Nothing was run."
        )
    caps = trial.agent_environment.capabilities
    if not (caps.disable_internet and caps.network_allowlist and caps.dynamic_network_policy):
        raise HarborPolicyUnavailable(
            "Harbor's egress control is not active for task containers on this computer, so no "
            "task can run with Actuator's isolation. Check that Docker is running on Linux, "
            "then run again. Nothing was run."
        )
    wanted_hosts = sorted(str(h).strip().lower().rstrip(".") for h in agent_hosts if str(h).strip())
    problems: list[str] = []
    steps = list(getattr(trial.task.config, "steps", None) or ()) or [None]
    for step in steps:
        where = "the task" if step is None else f"step {step.name!r}"
        plan = plan_for(step)
        if plan.agent_env_baseline.network_mode != NetworkMode.NO_NETWORK:
            problems.append(f"{where}: the container starts with {plan.agent_env_baseline}")
        phase = plan.agent_phase
        if wanted_hosts:
            if phase.network_mode != NetworkMode.ALLOWLIST or sorted(phase.allowed_hosts) != wanted_hosts:
                problems.append(f"{where}: the agent phase allows {phase} instead of {wanted_hosts}")
        elif phase.network_mode != NetworkMode.NO_NETWORK:
            problems.append(f"{where}: the agent phase allows {phase} instead of no network")
        if plan.verifier_phase.network_mode != NetworkMode.NO_NETWORK:
            problems.append(f"{where}: the verifier phase allows {plan.verifier_phase}")
        separate = plan.verifier_env_baseline
        if separate is not None and separate.network_mode != NetworkMode.NO_NETWORK:
            problems.append(f"{where}: the separate verifier container starts with {separate}")
    if problems:
        raise SandboxSecurityError(
            "Refused to run a task container whose network is not cut off as Actuator requires: "
            + "; ".join(problems),
            violations=problems,
        )


def _extract_env_refs(value: str) -> set[str]:
    refs = set(_ENV_INTERPOLATION_RE.findall(value))
    refs.update(_SIMPLE_ENV_VAR_RE.findall(value))
    return refs


def build_container_env(
    target: HarnessTarget,
    *,
    proxy_url: str,
    traj_token: str,
    host_env: Mapping[str, str] | None = None,
    task_env: Mapping[str, str] | None = None,
    harness_patch_dir: Path | str | None = None,
) -> dict[str, str]:
    """Build the minimal container environment with scoped proxy URL + trajectory token.

    Strips the host environment completely and forwards ONLY:
    - ``PATH``, ``HOME``, ``LANG``, ``TERM`` (safe container defaults)
    - ``OPENAI_BASE_URL``, ``OPENAI_API_KEY``, ``ANTHROPIC_BASE_URL``, ``ANTHROPIC_API_KEY``
    - ``ACTUATOR_HARNESS_PATCH_DIR`` / ``ACTUATOR_SYSTEM_PROMPT_FILE`` /
      ``ACTUATOR_SKILLS_DIR`` / ``ACTUATOR_TOOL_RULES_FILE`` when ``harness_patch_dir`` is set
    - Explicit keys listed in ``target.allow_task_env``

    Refuses undeclared ``${VAR}`` interpolation leaks and attempts to override managed
    proxy credentials.
    """
    if not isinstance(proxy_url, str) or not proxy_url.startswith(("http://", "https://")):
        raise SandboxSecurityError(
            f"invalid proxy_url {proxy_url!r}; expected http:// or https:// URL",
            violations=(f"invalid proxy_url: {proxy_url!r}",),
        )
    if not isinstance(traj_token, str) or not traj_token or any(ch.isspace() for ch in traj_token):
        raise SandboxSecurityError(
            "traj_token must be a non-empty token without whitespace",
            violations=("missing or malformed traj_token",),
        )

    managed_keys = RESERVED_PROXY_ENV_KEYS | RESERVED_PATCH_ENV_KEYS
    allowed_extra = tuple(target.allow_task_env)
    allowed_set = set(allowed_extra)
    violations: list[str] = []

    for key in allowed_extra:
        if key in managed_keys:
            violations.append(
                f"allow_task_env cannot override managed proxy/patch key {key!r}"
            )
    for field_name, val in (("proxy_url", proxy_url), ("traj_token", traj_token)):
        refs = _extract_env_refs(val)
        if refs:
            violations.append(f"{field_name} contains unexpanded env reference(s): {sorted(refs)}")

    source_env: Mapping[str, str] = os.environ if host_env is None else host_env
    env: dict[str, str] = {
        **_DEFAULT_CONTAINER_ENV,
        "OPENAI_BASE_URL": proxy_url,
        "OPENAI_API_KEY": traj_token,
        "ANTHROPIC_BASE_URL": proxy_url,
        "ANTHROPIC_API_KEY": traj_token,
    }
    if harness_patch_dir is not None:
        resolved_patch = validate_harness_patch_dir(harness_patch_dir)
        env["ACTUATOR_HARNESS_PATCH_DIR"] = _CONTAINER_PATCH_MOUNT
        env["ACTUATOR_SYSTEM_PROMPT_FILE"] = f"{_CONTAINER_PATCH_MOUNT}/system_prompt.md"
        env["ACTUATOR_SKILLS_DIR"] = f"{_CONTAINER_PATCH_MOUNT}/skills"
        env["ACTUATOR_TOOL_RULES_FILE"] = f"{_CONTAINER_PATCH_MOUNT}/tool_rules.yaml"
        if (resolved_patch / "compaction_config.json").is_file():
            env["ACTUATOR_COMPACTION_CONFIG_FILE"] = (
                f"{_CONTAINER_PATCH_MOUNT}/compaction_config.json"
            )

    for key in allowed_extra:
        if key in managed_keys:
            continue
        if key in source_env:
            val = str(source_env[key])
            leaked = _extract_env_refs(val) - allowed_set - set(MINIMAL_CONTAINER_ENV_KEYS)
            if leaked:
                violations.append(
                    f"env var {key!r} contains undeclared interpolation {sorted(leaked)}"
                )
            else:
                env[key] = val

    if task_env:
        for key, raw_val in task_env.items():
            if key in managed_keys:
                violations.append(f"task env cannot override managed proxy/patch key {key!r}")
                continue
            text = str(raw_val)
            refs = _extract_env_refs(text)
            undeclared = sorted(refs - allowed_set - set(MINIMAL_CONTAINER_ENV_KEYS))
            if undeclared:
                violations.append(
                    f"task env {key!r} references undeclared host env var(s): {undeclared}"
                )
                continue
            if refs:
                expanded = text
                for ref in refs:
                    if ref in source_env:
                        expanded = re.sub(
                            rf"\$\{{{re.escape(ref)}(?:[:-][^}}]*)?\}}|\${re.escape(ref)}\b",
                            lambda _m, v=str(source_env[ref]): v,
                            expanded,
                        )
                    elif ref in _DEFAULT_CONTAINER_ENV:
                        expanded = re.sub(
                            rf"\$\{{{re.escape(ref)}(?:[:-][^}}]*)?\}}|\${re.escape(ref)}\b",
                            lambda _m, v=_DEFAULT_CONTAINER_ENV[ref]: v,
                            expanded,
                        )
                    else:
                        violations.append(
                            f"task env {key!r} references allowed var {ref!r} which is not set"
                        )
                if key in allowed_set:
                    env[key] = expanded
            elif key in allowed_set:
                env[key] = text
            else:
                violations.append(
                    f"task env key {key!r} is not in allow_task_env"
                )

    if violations:
        raise SandboxSecurityError(
            "Refused unsafe container environment: " + "; ".join(violations),
            violations=violations,
        )
    return env


def _is_truthy_compose_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _normalize_container_path(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    return posixpath.normpath(cleaned) if cleaned else ""


def _is_tests_mount(source: str, target: str, compose_dir: Path, task_root: Path) -> bool:
    norm_target = _normalize_container_path(target)
    if norm_target == "/tests" or norm_target.startswith("/tests/"):
        return True
    if source and not _extract_env_refs(source):
        src_clean = source.strip()
        if src_clean.startswith((".", "/")):
            candidate = (
                Path(src_clean).resolve()
                if src_clean.startswith("/")
                else (compose_dir / src_clean).resolve()
            )
            tests_dir = (task_root / "tests").resolve()
            if candidate == tests_dir or candidate.is_relative_to(tests_dir):
                return True
    return False


def _audit_volume_mount(
    entry: Any,
    *,
    rel_file: str,
    svc_name: str,
    compose_dir: Path,
    task_root: Path,
    named_volumes: set[str],
) -> list[str]:
    """Violations of one ``volumes`` entry: only project-scoped named volumes, anonymous volumes
    and tmpfs are allowed. Any host folder or file (a path, ``~``, ``$VAR``, a relative path
    inside the task, so also the task's ``solution/`` or ``tests/``) is refused: the agent must
    never see the reference solution or the verifier before it is graded."""
    violations: list[str] = []
    source = ""
    target = ""
    is_bind = False

    if isinstance(entry, str):
        parts = entry.split(":")
        if len(parts) == 1:
            target = parts[0].strip()
        else:
            source = parts[0].strip()
            target = parts[1].strip()
            is_bind = (
                source.startswith(("/", ".", "~", "$"))
                or "/" in source
                or "\\" in source
                or source not in named_volumes
            )
    elif isinstance(entry, Mapping):
        mount_type = str(entry.get("type") or "bind").strip().lower()
        source = str(entry.get("source") or "").strip()
        target = str(entry.get("target") or "").strip()
        if mount_type not in {"bind", "volume", "tmpfs"}:
            return [f"{rel_file}: service {svc_name!r} uses a {mount_type!r} mount, which is not allowed"]
        is_bind = mount_type == "bind" or (
            bool(source) and source not in named_volumes and mount_type != "tmpfs"
        )
    else:
        return [f"{rel_file}: service {svc_name!r} has unsupported volume entry {entry!r}"]

    if _is_tests_mount(source, target, compose_dir, task_root):
        violations.append(
            f"{rel_file}: service {svc_name!r} pre-mounts /tests ({source!r} -> {target!r}) during agent rollout"
        )

    if not is_bind or not source:
        return violations

    if _extract_env_refs(source):
        violations.append(
            f"{rel_file}: service {svc_name!r} uses host env interpolation in bind mount {source!r}"
        )
        return violations

    if "\\" in source:
        violations.append(
            f"{rel_file}: service {svc_name!r} uses non-POSIX host bind mount {source!r}"
        )
        return violations

    lowered = source.lower()
    norm_src = posixpath.normpath(source)
    if (
        source.startswith("~")
        or norm_src in _FORBIDDEN_HOST_MOUNT_EXACT
        or any(seg in lowered for seg in _FORBIDDEN_HOST_MOUNT_SEGMENTS)
    ):
        violations.append(
            f"{rel_file}: service {svc_name!r} bind-mounts forbidden host path {source!r}"
        )
        return violations

    resolved = (
        Path(source).expanduser().resolve()
        if source.startswith("/")
        else (compose_dir / source).resolve()
    )
    for part in ("solution", "tests"):
        guarded = (task_root / part).resolve()
        if resolved == guarded or resolved.is_relative_to(guarded) or guarded.is_relative_to(resolved):
            violations.append(
                f"{rel_file}: service {svc_name!r} bind-mounts {source!r}, which holds the task's "
                f"{part}/ folder, into the agent's container"
            )
            return violations
    violations.append(
        f"{rel_file}: service {svc_name!r} bind-mounts the host path {source!r}; task containers "
        "get no host folders"
    )
    return violations


def _check_image_and_label_lengths(
    *,
    location: str,
    image_ref: Any = None,
    labels: Any = None,
    container_name: Any = None,
) -> list[str]:
    violations: list[str] = []
    if image_ref is not None:
        img = str(image_ref).strip()
        img_without_digest = _DIGEST_SUFFIX_RE.sub("", img)
        if len(img_without_digest) > MAX_IMAGE_LABEL_LEN:
            violations.append(
                f"{location}: container image label length {len(img_without_digest)} exceeds {MAX_IMAGE_LABEL_LEN} chars"
            )
    if container_name is not None:
        cname = str(container_name).strip()
        if len(cname) > MAX_IMAGE_LABEL_LEN:
            violations.append(
                f"{location}: container_name length {len(cname)} exceeds {MAX_IMAGE_LABEL_LEN} chars"
            )
    if isinstance(labels, Mapping):
        for k, v in labels.items():
            entry = f"{k}={v}"
            if len(str(k)) > MAX_IMAGE_LABEL_LEN or len(entry) > MAX_IMAGE_LABEL_LEN:
                violations.append(
                    f"{location}: container label {str(k)!r} length exceeds {MAX_IMAGE_LABEL_LEN} chars"
                )
    elif isinstance(labels, list):
        for item in labels:
            text = str(item)
            if len(text) > MAX_IMAGE_LABEL_LEN:
                violations.append(
                    f"{location}: container label length {len(text)} exceeds {MAX_IMAGE_LABEL_LEN} chars"
                )
    return violations


_TASK_COMPOSE_NAMES: tuple[str, ...] = ("docker-compose.yaml", "docker-compose.yml")
"""The Compose files Harbor merges into a task's containers: ``environment/docker-compose.yaml``
(Harbor 0.25's ``DockerEnvironment._environment_docker_compose_path``; ``.yml`` is audited too in
case a release reads it). A Compose file anywhere else in the task is data Harbor never runs."""

_ALLOWED_COMPOSE_TOP_KEYS: frozenset[str] = frozenset({"services", "volumes", "version", "name"})
_ALLOWED_MAIN_SERVICE_KEYS: frozenset[str] = frozenset(
    {
        "command",
        "cpu_shares",
        "cpus",
        "cpuset",
        "entrypoint",
        "env_file",
        "environment",
        "expose",
        "healthcheck",
        "hostname",
        "init",
        "labels",
        "mem_limit",
        "mem_reservation",
        "memswap_limit",
        "oom_score_adj",
        "pids_limit",
        "platform",
        "read_only",
        "security_opt",
        "shm_size",
        "stdin_open",
        "stop_grace_period",
        "stop_signal",
        "tmpfs",
        "tty",
        "ulimits",
        "user",
        "volumes",
        "working_dir",
    }
)
"""What a task's own Compose file may set on ``main``. Everything else is refused, among it:
other services (their networking escapes Harbor's egress control), ``networks``,
``network_mode``, ``ports``, ``extra_hosts``, ``dns``, ``sysctls``, ``links``, ``extends``,
``image`` and ``build`` (the image comes from task.toml or environment/Dockerfile, which the
pre-installed harness image and the hygiene cache key rest on), ``privileged``, ``cap_add``,
``devices``, ``pid``/``ipc``/``uts``/``userns_mode``/``cgroup`` and ``volumes_from``."""


def _find_compose_files(task_root: Path) -> list[Path]:
    env_dir = task_root / "environment"
    return [
        env_dir / name
        for name in _TASK_COMPOSE_NAMES
        if (env_dir / name).is_file() or (env_dir / name).is_symlink()
    ]


def _compose_strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, Mapping):
        for key, value in node.items():
            yield str(key)
            yield from _compose_strings(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _compose_strings(item)


_RESERVED_ENV_KEYS: frozenset[str] = RESERVED_PROXY_ENV_KEYS | RESERVED_PATCH_ENV_KEYS


def _audit_compose_environment(rel: str, block: Any) -> list[str]:
    """Violations of ``main``'s ``environment``: every variable needs a value written in the
    file. A bare name (``- API_KEY`` or ``API_KEY:`` with no value) copies that variable's value
    from this computer into the container, so it is refused, as is a variable Actuator sets
    (the model endpoint, its key and the harness files)."""
    if block is None:
        return []
    items: list[tuple[str, bool]] = []
    if isinstance(block, Mapping):
        items = [(str(key).strip(), value is not None) for key, value in block.items()]
    elif isinstance(block, (list, tuple)):
        items = [(str(item).split("=", 1)[0].strip(), "=" in str(item)) for item in block]
    else:
        return [f"{rel}: service 'main' environment must be a mapping or a list"]
    violations: list[str] = []
    for key, has_value in items:
        if not has_value:
            violations.append(
                f"{rel}: service 'main' environment passes {key!r} in from this computer with no "
                "value of its own; write the value in the file"
            )
        elif key in _RESERVED_ENV_KEYS:
            violations.append(f"{rel}: service 'main' environment sets {key!r}, which Actuator sets")
    return violations


def _audit_env_file(
    rel: str, shown: str, path: Path, *, allowed_env: set[str] | None = None
) -> list[str]:
    """Violations of one ``env_file``: as :func:`_audit_compose_environment`, a line with a bare
    name (no ``=``) copies that variable from this computer and is refused, as is any host env
    interpolation (``$VAR`` / ``${VAR}``) or reserved Actuator variable."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{rel}: service 'main' env_file {shown!r} cannot be read ({exc})"]
    allowed = allowed_env if allowed_env is not None else set()
    violations: list[str] = []
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        text = re.sub(r"^export\s+", "", text)
        key = text.split("=", 1)[0].strip()
        if "=" not in text:
            violations.append(
                f"{rel}: env_file {shown!r} passes {key!r} in from this computer with no value "
                "of its own"
            )
        elif key in _RESERVED_ENV_KEYS:
            violations.append(f"{rel}: env_file {shown!r} sets {key!r}, which Actuator sets")
        else:
            undeclared = sorted(_extract_env_refs(text) - allowed)
            if undeclared:
                violations.append(
                    f"{rel}: env_file {shown!r} interpolates host env var(s) {undeclared} "
                    "into the task's container"
                )
    return violations


def _audit_task_compose(
    compose_path: Path,
    *,
    root: Path,
    task_root: Path,
    allowed_env: set[str],
) -> list[str]:
    """Violations of the task's own Compose file (see :data:`_ALLOWED_MAIN_SERVICE_KEYS`)."""
    import yaml  # Lazy import so module import stays pure stdlib.

    rel = compose_path.relative_to(root).as_posix()
    if compose_path.is_symlink() and not compose_path.resolve().is_relative_to(task_root):
        return [f"{rel}: links outside the task folder"]
    try:
        doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return [f"{rel}: failed to parse compose YAML ({exc})"]
    if doc is None:
        return []
    if not isinstance(doc, Mapping):
        return [f"{rel}: compose root must be a YAML mapping"]

    violations: list[str] = []
    for key in doc:
        key_s = str(key)
        if key_s not in _ALLOWED_COMPOSE_TOP_KEYS and not key_s.startswith("x-"):
            violations.append(
                f"{rel}: top-level {key_s!r} is not allowed (task containers get no networks, "
                "configs, secrets or included Compose files of their own)"
            )
    leaked = sorted(
        {ref for text in _compose_strings(doc) for ref in _extract_env_refs(text)} - allowed_env
    )
    if leaked:
        violations.append(f"{rel}: interpolates host env var(s) {leaked} into the task's containers")

    named_volumes: set[str] = set()
    top_volumes = doc.get("volumes")
    if isinstance(top_volumes, Mapping):
        for vol_name, vol_cfg in top_volumes.items():
            named_volumes.add(str(vol_name))
            if vol_cfg is None or (isinstance(vol_cfg, Mapping) and not vol_cfg):
                continue
            violations.append(
                f"{rel}: volume {str(vol_name)!r} sets {sorted(map(str, vol_cfg)) if isinstance(vol_cfg, Mapping) else vol_cfg!r}; "
                "only plain volumes of the task's own containers are allowed (no external, "
                "named-across-projects or host-backed volumes)"
            )
    elif top_volumes is not None:
        violations.append(f"{rel}: 'volumes' must be a YAML mapping")

    services = doc.get("services")
    if services is None:
        return violations
    if not isinstance(services, Mapping):
        return [*violations, f"{rel}: 'services' must be a YAML mapping"]

    for svc_name_raw, svc in services.items():
        svc_name = str(svc_name_raw)
        if svc_name != "main":
            violations.append(
                f"{rel}: adds service {svc_name!r}; Actuator runs only the task's main container"
            )
            continue
        if not isinstance(svc, Mapping):
            violations.append(f"{rel}: service 'main' must be a YAML mapping")
            continue
        for key in svc:
            key_s = str(key)
            if key_s in ("image", "build"):
                violations.append(
                    f"{rel}: service 'main' sets {key_s}: {svc.get(key)!r}; a task's image comes "
                    "only from its task.toml docker_image or its environment/Dockerfile"
                )
            elif key_s not in _ALLOWED_MAIN_SERVICE_KEYS and not key_s.startswith("x-"):
                violations.append(
                    f"{rel}: service 'main' sets {key_s}: {svc.get(key)!r}, which Actuator does "
                    "not allow in a task's container"
                )
        sec_opts = svc.get("security_opt")
        if sec_opts is not None and not isinstance(sec_opts, (list, tuple)):
            violations.append(f"{rel}: service 'main' security_opt must be a list")
        for opt in sec_opts if isinstance(sec_opts, (list, tuple)) else ():
            if "".join(str(opt).split()).lower() not in _ALLOWED_SECURITY_OPTS:
                violations.append(
                    f"{rel}: service 'main' sets security_opt {opt!r}; a task's container may "
                    "set only no-new-privileges (no seccomp, apparmor, label or systempaths "
                    "settings)"
                )
        violations.extend(_audit_compose_environment(rel, svc.get("environment")))
        volumes = svc.get("volumes")
        if isinstance(volumes, (list, tuple)):
            for vol in volumes:
                violations.extend(
                    _audit_volume_mount(
                        vol,
                        rel_file=rel,
                        svc_name="main",
                        compose_dir=compose_path.parent.resolve(),
                        task_root=task_root,
                        named_volumes=named_volumes,
                    )
                )
        env_file = svc.get("env_file")
        if env_file is not None:
            if isinstance(env_file, (str, Mapping)):
                env_files = [env_file]
            elif isinstance(env_file, (list, tuple)):
                env_files = list(env_file)
            else:
                violations.append(f"{rel}: service 'main' env_file must name a file or list of files")
                env_files = []
            for ef in env_files:
                if not isinstance(ef, (str, Mapping)):
                    violations.append(f"{rel}: service 'main' env_file entries must name files")
                    continue
                ef_path = ef.get("path") if isinstance(ef, Mapping) else ef
                if not ef_path:
                    continue
                resolved_ef = (compose_path.parent.resolve() / str(ef_path)).resolve()
                outside = not resolved_ef.is_relative_to(task_root)
                guarded = any(
                    resolved_ef.is_relative_to((task_root / part).resolve())
                    for part in ("solution", "tests")
                )
                if outside or guarded:
                    violations.append(
                        f"{rel}: service 'main' reads env_file {ef_path!r}, outside the task's "
                        "environment or inside its solution/ or tests/"
                    )
                    continue
                violations.extend(
                    _audit_env_file(rel, str(ef_path), resolved_ef, allowed_env=allowed_env)
                )
        violations.extend(
            _check_image_and_label_lengths(
                location=f"{rel}: service 'main'",
                image_ref=svc.get("image"),
                labels=svc.get("labels"),
                container_name=svc.get("container_name"),
            )
        )
    return violations


def sanitize_compose_and_task(
    task_dir: Path,
    *,
    allow_task_env: Sequence[str] = (),
) -> list[str]:
    """Static pre-start security audit of ``task.toml`` and the task's own Compose file.

    Runs before any container starts (verifier hygiene's static audit and every rollout batch).
    Returns a list of concrete security violation strings (empty when safe). The network
    settings a task.toml declares are not judged here: they are replaced on every trial
    (:func:`isolated_task_config`).
    """
    root = Path(task_dir)
    if not root.is_dir():
        return [f"task directory does not exist: {root}"]

    task_root = root.resolve()
    allowed_env = set(allow_task_env)
    violations: list[str] = []

    # Check symlink escapes anywhere in task_dir.
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            try:
                resolved_item = item.resolve()
            except OSError:
                violations.append(
                    f"{item.relative_to(root).as_posix()}: unreadable symlink inside task dir"
                )
                continue
            if not resolved_item.is_relative_to(task_root):
                violations.append(
                    f"{item.relative_to(root).as_posix()}: symlink escapes task directory ({resolved_item})"
                )

    violations.extend(
        f"{link}: a link inside environment/ (the task image's build folder); a copy of the task "
        "would replace it by what it points to"
        for link in environment_links(root)
    )

    # Audit task.toml.
    toml_path = root / "task.toml"
    if toml_path.is_file():
        try:
            with toml_path.open("rb") as handle:
                task_cfg = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            violations.append(f"task.toml: failed to parse TOML ({exc})")
            task_cfg = {}

        env_section = task_cfg.get("environment")
        if isinstance(env_section, Mapping):
            violations.extend(
                _check_image_and_label_lengths(
                    location="task.toml [environment]",
                    image_ref=env_section.get("docker_image"),
                    labels=env_section.get("labels"),
                )
            )

        verifier_section = task_cfg.get("verifier")
        separate = isinstance(verifier_section, Mapping) and verifier_section.get("environment") is not None
        steps = task_cfg.get("steps")
        if isinstance(steps, list):
            separate = separate or any(
                isinstance(step, Mapping)
                and isinstance(step.get("verifier"), Mapping)
                and step["verifier"].get("environment") is not None
                for step in steps
            )
        if separate:
            violations.append(
                "task.toml: the verifier runs in a separate container ([verifier.environment]); "
                "Actuator runs a task's verifier in the task's own hardened container"
            )

        def _audit_toml_env_map(location: str, env_map: Any) -> None:
            if not isinstance(env_map, Mapping):
                return
            for key, raw_val in env_map.items():
                if str(key) in _RESERVED_ENV_KEYS:
                    violations.append(
                        f"task.toml [{location}]: sets {str(key)!r}, which Actuator sets"
                    )
                refs = _extract_env_refs(str(raw_val))
                undeclared = sorted(refs - allowed_env)
                if undeclared:
                    violations.append(
                        f"task.toml [{location}]: {key!r} interpolates undeclared host env var(s) {undeclared}"
                    )

        for section_name in ("environment", "verifier", "agent"):
            section = task_cfg.get(section_name)
            if not isinstance(section, Mapping):
                continue
            _audit_toml_env_map(f"{section_name}.env", section.get("env"))
            nested_env = section.get("environment")
            if isinstance(nested_env, Mapping):
                violations.extend(
                    _check_image_and_label_lengths(
                        location=f"task.toml [{section_name}.environment]",
                        image_ref=nested_env.get("docker_image"),
                        labels=nested_env.get("labels"),
                    )
                )
                _audit_toml_env_map(f"{section_name}.environment.env", nested_env.get("env"))

        if isinstance(steps, list):
            for step_idx, step in enumerate(steps):
                if not isinstance(step, Mapping):
                    continue
                for section_name in ("environment", "verifier", "agent"):
                    section = step.get(section_name)
                    if isinstance(section, Mapping):
                        _audit_toml_env_map(f"steps[{step_idx}].{section_name}.env", section.get("env"))

    # Audit the task's own Compose file (the one Harbor merges into its containers).
    for compose_path in _find_compose_files(root):
        violations.extend(
            _audit_task_compose(
                compose_path, root=root, task_root=task_root, allowed_env=allowed_env
            )
        )

    return violations


def assert_task_sandbox_safe(
    task_dir: Path,
    *,
    allow_task_env: Sequence[str] = (),
) -> None:
    """Audit ``task_dir`` and raise :class:`SandboxSecurityError` on any violation."""
    violations = sanitize_compose_and_task(task_dir, allow_task_env=allow_task_env)
    if violations:
        raise SandboxSecurityError(
            f"Sandbox security audit rejected task {Path(task_dir).name!r} "
            f"({len(violations)} violation(s)): " + "; ".join(violations),
            violations=violations,
            task_dir=Path(task_dir),
        )


def ensure_network_isolation_probe(attempts: int = 3) -> None:
    """Make Harbor's Docker network-isolation check pass up front, or refuse in plain words.

    Every trial runs with Harbor's egress control (:func:`isolated_task_config`). Before a
    Docker environment can use it, Harbor checks, once per process and cached, that the Docker
    host can enforce it, by running a small container that must finish within 30 seconds. On a
    busy machine that container can start too slowly; Harbor then caches "unsupported" and every
    trial in the process fails. Running the check here, with retries, keeps one slow container
    start from failing a whole run, and a host that cannot enforce it is refused before anything
    runs. Does nothing when Harbor no longer has the check (each trial is still refused by
    :func:`verify_trial_network_policy` when egress control is not active).
    """
    try:
        from harbor.environments.docker.docker import DockerEnvironment

        probe = DockerEnvironment.__dict__["_egress_control_kernel_support"].__func__
        clear = probe.cache_clear
    except (ImportError, KeyError, AttributeError):
        return
    for _ in range(max(1, attempts)):
        if probe(DockerEnvironment):
            return
        clear()
    raise ActuatorRefusal(
        "Docker could not confirm it can cut task containers off from the network: Harbor's "
        "check (a small container that must finish within 30 seconds) failed "
        f"{max(1, attempts)} times. Task containers always run with no network except the model "
        "endpoint, so none can start until it passes. Check that Docker is running and not "
        "overloaded, then run again. Nothing was run.",
        code="docker_network_isolation_unavailable",
    )


_SHUTDOWN_ERROR_MARKERS: tuple[str, ...] = (
    "sandbox supervisor is shutting down",
    "supervisor is shutting down",
)
_MAX_USAGE_CAPTURE_BYTES = 4 * 1024 * 1024


def _is_supervisor_shutting_down() -> bool:
    """Whether OpenEnv's process-wide ``SandboxSupervisor`` is already closing after a signal."""
    sup_mod = sys.modules.get("openenv.harbor.supervisor")
    if sup_mod is None:
        return False
    sup = getattr(sup_mod, "_supervisor", None)
    if sup is None:
        return False
    return bool(getattr(sup, "_closing", False) or getattr(sup, "_handling", False))


def _is_supervisor_shutdown_error(exc_or_text: Any) -> bool:
    """Whether an exception or rollout error text came from OpenEnv's supervisor shutdown."""
    if exc_or_text is None:
        return False
    text = str(exc_or_text).lower()
    return any(marker in text for marker in _SHUTDOWN_ERROR_MARKERS)


def _chain_pending_supervisor_sigterm() -> None:
    """Propagate a signal trapped in OpenEnv's supervisor cleanup task (``_Stopped`` /
    ``KeyboardInterrupt``), or chain a still-pending ``SIGTERM`` on the main thread."""
    import signal

    sup_mod = sys.modules.get("openenv.harbor.supervisor")
    if sup_mod is None:
        return
    sup = getattr(sup_mod, "_supervisor", None)
    if sup is None:
        return
    cleanup = getattr(sup, "_cleanup", None)
    if cleanup is not None and cleanup.done() and not cleanup.cancelled():
        exc: BaseException | None = None
        with contextlib.suppress(asyncio.InvalidStateError, asyncio.CancelledError):
            exc = cleanup.exception()
        if isinstance(exc, BaseException):
            with contextlib.suppress(AttributeError, TypeError):
                sup._cleanup = None
            raise exc
    if (
        threading.current_thread() is not threading.main_thread()
        or not bool(getattr(sup, "_handling", False))
    ):
        return
    previous = getattr(sup, "_previous", None)
    chain = getattr(sup, "_chain", None)
    if isinstance(previous, dict) and signal.SIGTERM in previous and callable(chain):
        chain(signal.SIGTERM)


def _usage_tokens_from_obj(obj: Any) -> tuple[int, int]:
    """Extract ``(output_tokens, reasoning_tokens)`` from one OpenAI/Anthropic JSON payload."""
    if not isinstance(obj, Mapping):
        return 0, 0
    usage = obj.get("usage")
    if not isinstance(usage, Mapping):
        response = obj.get("response")
        if isinstance(response, Mapping):
            usage = response.get("usage")
    if not isinstance(usage, Mapping):
        return 0, 0
    out_tok = 0
    for key in ("completion_tokens", "output_tokens"):
        val = usage.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            out_tok = int(val)
            break
    reas_tok = 0
    for dkey in ("completion_tokens_details", "output_tokens_details"):
        details = usage.get(dkey)
        if isinstance(details, Mapping):
            val = details.get("reasoning_tokens")
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                reas_tok = int(val)
                break
    return out_tok, reas_tok


def _extract_usage_tokens(body: bytes, *, content_type: str = "") -> tuple[int, int]:
    """Extract ``(output_tokens, reasoning_tokens)`` from one HTTP JSON or SSE response body."""
    if not body or b'"usage"' not in body:
        return 0, 0
    ctype = content_type.lower()
    is_sse = "text/event-stream" in ctype or body.lstrip().startswith((b"data:", b"event:"))
    if is_sse:
        from actuator.data.jsonl import iter_jsonl_lines

        max_out = 0
        max_reas = 0
        text = body.decode("utf-8", errors="replace")
        for raw_line in iter_jsonl_lines(text):
            line = raw_line.strip()
            if not line.startswith("data:") or '"usage"' not in line:
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                parsed = json.loads(data_str)
            except ValueError:
                continue
            out_tok, reas_tok = _usage_tokens_from_obj(parsed)
            max_out = max(max_out, out_tok)
            max_reas = max(max_reas, reas_tok)
        return max_out, max_reas
    try:
        parsed = json.loads(body.decode("utf-8", errors="replace"))
    except ValueError:
        return 0, 0
    return _usage_tokens_from_obj(parsed)


@contextlib.contextmanager
def stop_cleanly_on_sigterm() -> Iterator[None]:
    """For the block, a SIGTERM (how Studio cancels a job) stops this process only after the
    block's ``finally`` cleanup has removed the containers and networks it started.

    Python's default SIGTERM ends the process at once, so task containers and their Docker
    networks would be left behind. Uses :func:`actuator.cli.launch.stops_on_sigterm` (the process
    still ends by SIGTERM, which the Job API reads as cancelled) when nothing else in this process
    handles SIGTERM and this is the main thread; otherwise that handler, which raises through this
    block, already runs the cleanup.
    """
    import signal

    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    ):
        yield
        return
    from actuator.cli.launch import stops_on_sigterm

    with stops_on_sigterm():
        yield


def stage_trials_dir(run_id: str, parent: Path | None = None) -> Path:
    """Create a ``0700`` trial staging dir under ``ACTUATOR_TASKS_PARENT`` or the temp folder.

    Every trial's Compose overlay is written here, so :func:`cleanup_run_containers` (and
    ``cli.launch.remove_task_containers`` after a killed run) finds each of its Compose projects
    by this folder, wherever Harbor writes its own temporary Compose files."""
    base = parent
    if base is None:
        env_parent = os.environ.get(_TASKS_PARENT_ENV)
        if env_parent:
            base = Path(env_parent)
            ensure_secure_dir(base)
    folder = Path(
        tempfile.mkdtemp(
            prefix=f"actuator-tasks-{run_id[:16]}-",
            dir=str(base) if base is not None else None,
        )
    )
    os.chmod(folder, 0o700)
    return folder


def cleanup_run_containers(
    run_id: str,
    trials_dir: Path | None = None,
    *,
    network_name: str | None = None,
    docker_bin: str = "docker",
) -> None:
    """Remove the Compose projects whose files lie in ``trials_dir``, then every container and
    network labelled ``actuator.run_id=<run_id>`` (the batch's shared network,
    :func:`create_run_network`)."""
    if trials_dir is not None:
        with contextlib.suppress(Exception):
            from actuator.cli.launch import remove_task_containers

            remove_task_containers(trials_dir, run_id=run_id)

    executable = shutil.which(docker_bin)
    if executable is None or not _SAFE_DOCKER_IDENT_RE.fullmatch(run_id):
        return
    try:
        listed = subprocess.run(
            [
                executable,
                "ps",
                "--all",
                "--quiet",
                "--filter",
                f"label=actuator.run_id={run_id}",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        cids = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
        if cids:
            subprocess.run(
                [executable, "rm", "--force", "--volumes", *cids],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

        # Remove per-run Docker network(s) created for this run.
        candidate_nets: list[str] = []
        net_list = subprocess.run(
            [
                executable,
                "network",
                "ls",
                "--quiet",
                "--filter",
                f"label=actuator.run_id={run_id}",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if net_list.returncode == 0:
            for line in net_list.stdout.splitlines():
                nid = line.strip()
                if nid and nid not in candidate_nets:
                    candidate_nets.append(nid)
        for named in (network_name, f"actuator-{run_id}"):
            if named and _SAFE_DOCKER_IDENT_RE.fullmatch(named) and named not in candidate_nets:
                candidate_nets.append(named)
        for net_ref in candidate_nets:
            subprocess.run(
                [executable, "network", "rm", net_ref],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
    except (OSError, subprocess.SubprocessError):
        return


_OVERLAY_INJECT_PATHS: frozenset[str] = frozenset(
    {
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
    }
)


def _apply_trajectory_request_overlay(
    path: str,
    body: dict[str, Any],
    *,
    overlay_text: str | None = None,
    sampling_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Inject candidate harness prompt/skills/tool rules and sampling overrides into a JSON body."""
    updated = dict(body)
    prompt_overlay = (overlay_text or "").strip()

    if prompt_overlay:
        if path == "/v1/chat/completions":
            raw_msgs = updated.get("messages")
            msgs: list[Any] = list(raw_msgs) if isinstance(raw_msgs, list) else []
            injected = False
            for idx, item in enumerate(msgs):
                if isinstance(item, dict) and item.get("role") in ("system", "developer"):
                    msg_copy = dict(item)
                    content = msg_copy.get("content")
                    if isinstance(content, str):
                        if prompt_overlay not in content:
                            msg_copy["content"] = (
                                f"{content}\n\n{prompt_overlay}" if content.strip() else prompt_overlay
                            )
                    elif isinstance(content, list):
                        existing_texts = [
                            str(p.get("text", ""))
                            for p in content
                            if isinstance(p, dict)
                        ]
                        if not any(prompt_overlay in t for t in existing_texts):
                            msg_copy["content"] = [
                                *content,
                                {"type": "text", "text": prompt_overlay},
                            ]
                    else:
                        msg_copy["content"] = prompt_overlay
                    msgs[idx] = msg_copy
                    injected = True
                    break
            if not injected:
                msgs.insert(0, {"role": "system", "content": prompt_overlay})
            updated["messages"] = msgs
        elif path == "/v1/responses":
            existing = updated.get("instructions")
            if isinstance(existing, str) and existing.strip():
                if prompt_overlay not in existing:
                    updated["instructions"] = f"{existing}\n\n{prompt_overlay}"
            else:
                updated["instructions"] = prompt_overlay
        elif path == "/v1/messages":
            existing = updated.get("system")
            if isinstance(existing, str) and existing.strip():
                if prompt_overlay not in existing:
                    updated["system"] = f"{existing}\n\n{prompt_overlay}"
            elif isinstance(existing, list):
                existing_texts = [
                    str(p.get("text", ""))
                    for p in existing
                    if isinstance(p, dict)
                ]
                if not any(prompt_overlay in t for t in existing_texts):
                    updated["system"] = [*existing, {"type": "text", "text": prompt_overlay}]
            else:
                updated["system"] = prompt_overlay

    if sampling_overrides:
        if "seed" in sampling_overrides and path in ("/v1/chat/completions", "/v1/completions"):
            updated["seed"] = int(sampling_overrides["seed"])
        if "chat_template_kwargs" in sampling_overrides:
            ctk = dict(sampling_overrides["chat_template_kwargs"])
            if path == "/v1/chat/completions":
                merged = dict(updated.get("chat_template_kwargs") or {})
                merged.update(ctk)
                updated["chat_template_kwargs"] = merged
            elif path == "/v1/responses" and ctk.get("enable_thinking") is False:
                updated["reasoning"] = {"effort": "none"}
            elif path == "/v1/messages" and ctk.get("enable_thinking") is False:
                updated.pop("thinking", None)
        if "reasoning_effort" in sampling_overrides:
            eff = str(sampling_overrides["reasoning_effort"]).strip().lower()
            if path == "/v1/chat/completions":
                updated["reasoning_effort"] = eff
            elif path == "/v1/responses":
                updated["reasoning"] = {"effort": eff}
            elif path == "/v1/messages":
                updated["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": _ANTHROPIC_THINKING_BUDGETS.get(eff, 4096),
                }

    return updated


async def _read_asgi_body(receive: Any) -> bytes:
    chunks: list[bytes] = []
    while True:
        message = await receive()
        msg_type = message.get("type")
        if msg_type == "http.disconnect":
            break
        chunk = message.get("body", b"")
        if chunk:
            chunks.append(bytes(chunk))
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _make_replay_receive(body: bytes, original_receive: Any) -> Callable[[], Any]:
    sent = False

    async def _receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await original_receive()

    return _receive


async def _send_json_response(
    send: Callable[[dict[str, Any]], Any],
    status: int,
    payload: Mapping[str, Any],
) -> None:
    body = json.dumps(payload).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"cache-control", b"no-store"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


def _probe_served_max_model_len(
    llm_url: str,
    *,
    model_name: str | None = None,
    api_key: str | None = None,
    timeout: float = 2.0,
) -> int | None:
    """Best-effort query of ``GET <base>/v1/models`` for the served model's ``max_model_len``."""
    try:
        base = normalize_openenv_llm_url(llm_url).rstrip("/")
    except ValueError:
        return None
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base}/models", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            if int(resp.status) < 200 or int(resp.status) >= 300:
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001 - best-effort probe for vLLM/OpenAI servers
        return None
    if not isinstance(payload, Mapping):
        return None
    data = payload.get("data")
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)) or not data:
        return None
    if model_name:
        for item in data:
            if isinstance(item, Mapping) and str(item.get("id") or "") == model_name:
                val = item.get("max_model_len")
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return int(val)
    for item in data:
        if isinstance(item, Mapping):
            val = item.get("max_model_len")
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return int(val)
    return None


def _estimate_messages_chars(body: Mapping[str, Any]) -> int:
    """Conservatively count character length of prompt-bearing fields (messages and tools)."""
    total = 0
    for key in ("messages", "tools"):
        value = body.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            total += len(value)
        else:
            try:
                total += len(json.dumps(value, separators=(",", ":"), ensure_ascii=False))
            except (TypeError, ValueError):
                total += len(str(value))
    return total


def _clamp_chat_max_tokens(
    body: Mapping[str, Any],
    *,
    served_max_model_len: int,
) -> tuple[dict[str, Any], bool]:
    """Clamp ``max_tokens`` / ``max_completion_tokens`` down to remaining context headroom.

    Never increases a requested token limit and leaves bodies without explicit limits unchanged.
    """
    if served_max_model_len <= 0:
        return dict(body), False
    has_limit = any(
        isinstance(body.get(key), int)
        and not isinstance(body.get(key), bool)
        and int(body[key]) > 0
        for key in ("max_tokens", "max_completion_tokens")
    )
    if not has_limit:
        return dict(body), False
    est_prompt_tokens = max(64, _estimate_messages_chars(body) // 3 + 256)
    headroom = max(64, served_max_model_len - est_prompt_tokens)
    updated = dict(body)
    changed = False
    for key in ("max_tokens", "max_completion_tokens"):
        raw = updated.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            clamped = min(raw, headroom)
            if clamped < raw:
                updated[key] = clamped
                changed = True
    return updated, changed


def build_guarded_capture_asgi(
    inner_app: Any,
    *,
    auth_manager: TrajectoryAuthManager,
    internal_health_token: str,
    allowed_paths: frozenset[str] = ALLOWED_UPSTREAM_PATHS,
    session_token_map: Mapping[str, str] | None = None,
    trajectory_overlays: Mapping[str, Mapping[str, Any]] | None = None,
    served_max_model_len: int | None = None,
    usage_totals: dict[str, dict[str, int]] | None = None,
) -> Callable[[dict[str, Any], Any, Any], Any]:
    """Wrap an ASGI capture app with strict route-allowlist, HMAC auth, and patch overlays.

    Blocks every non-allowlisted path (including vLLM control routes and capture admin
    ``/sessions`` routes) with HTTP 403 and every unauthenticated or tampered token with
    HTTP 401 before the request reaches ``inner_app``. When ``trajectory_overlays`` maps
    a verified trajectory token to a candidate harness prompt overlay and/or sampling
    overrides (``seed``, ``reasoning_effort``, ``chat_template_kwargs``), rewrites the
    incoming request body BEFORE ``inner_app`` sees it so both OpenEnv capture and the
    upstream inference server observe the exact injected prompt with zero token drift.
    """

    async def guarded_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await inner_app(scope, receive, send)
            return

        raw_headers = list(scope.get("headers") or [])
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in raw_headers
        }
        path = str(scope.get("path") or "")
        query_bytes = scope.get("query_string") or b""
        query_str = query_bytes.decode("latin-1") if isinstance(query_bytes, bytes) else str(query_bytes)
        full_path = f"{path}?{query_str}" if query_str else path

        # Allow loopback readiness probe only with the internal per-run health token.
        if path == "/health" and not query_str:
            offered_health = headers.get(_INTERNAL_HEALTH_HEADER, "")
            if offered_health and hmac.compare_digest(offered_health, internal_health_token):
                await inner_app(scope, receive, send)
                return
            await _send_json_response(
                send,
                403,
                {"error": {"message": "forbidden path", "type": "sandbox_policy_error"}},
            )
            return

        if not (is_allowed_upstream_path(full_path) and path in allowed_paths):
            await _send_json_response(
                send,
                403,
                {
                    "error": {
                        "message": f"upstream path {path!r} is not allowed",
                        "type": "sandbox_policy_error",
                    }
                },
            )
            return

        token = extract_bearer_token(headers)
        if not auth_manager.verify_token(token):
            await _send_json_response(
                send,
                401,
                {
                    "error": {
                        "message": "missing or invalid trajectory HMAC token",
                        "type": "authentication_error",
                    }
                },
            )
            return

        active_headers = raw_headers
        scope_changed = False
        if session_token_map is not None and token in session_token_map:
            mapped_sid = session_token_map[token]
            rewritten_headers: list[tuple[bytes, bytes]] = []
            for k_bytes, v_bytes in active_headers:
                k_low = k_bytes.decode("latin-1").lower()
                if k_low == "authorization":
                    rewritten_headers.append((k_bytes, f"Bearer {mapped_sid}".encode("latin-1")))
                elif k_low in ("x-api-key", "x-goog-api-key"):
                    rewritten_headers.append((k_bytes, mapped_sid.encode("latin-1")))
                else:
                    rewritten_headers.append((k_bytes, v_bytes))
            active_headers = rewritten_headers
            scope_changed = True

        active_receive = receive
        method = str(scope.get("method") or "POST").upper()
        overlay_entry = (
            trajectory_overlays.get(token)
            if trajectory_overlays is not None and token is not None
            else None
        )
        has_overlay = bool(
            overlay_entry is not None
            and (overlay_entry.get("overlay_text") or overlay_entry.get("sampling_overrides"))
            and path in (_OVERLAY_INJECT_PATHS | {"/v1/completions"})
        )
        should_clamp_max_tokens = bool(
            served_max_model_len is not None
            and served_max_model_len > 0
            and path == "/v1/chat/completions"
        )
        if method == "POST" and (has_overlay or should_clamp_max_tokens):
            raw_body = await _read_asgi_body(receive)
            new_body = raw_body
            if raw_body:
                try:
                    parsed_body = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    parsed_body = None
                if isinstance(parsed_body, dict):
                    patched = dict(parsed_body)
                    changed = False
                    if has_overlay and overlay_entry is not None:
                        overlay_text = overlay_entry.get("overlay_text")
                        sampling_overrides = overlay_entry.get("sampling_overrides")
                        patched = _apply_trajectory_request_overlay(
                            path,
                            patched,
                            overlay_text=str(overlay_text) if overlay_text else None,
                            sampling_overrides=(
                                sampling_overrides
                                if isinstance(sampling_overrides, Mapping)
                                else None
                            ),
                        )
                        changed = True
                    if should_clamp_max_tokens and served_max_model_len is not None:
                        clamped, did_clamp = _clamp_chat_max_tokens(
                            patched,
                            served_max_model_len=served_max_model_len,
                        )
                        if did_clamp:
                            patched = clamped
                            changed = True
                    if changed:
                        new_body = json.dumps(patched, separators=(",", ":")).encode("utf-8")
                        active_headers = [
                            (k_b, v_b)
                            for k_b, v_b in active_headers
                            if k_b.decode("latin-1").lower() != "content-length"
                        ]
                        active_headers.append(
                            (b"content-length", str(len(new_body)).encode("ascii"))
                        )
                        scope_changed = True
            active_receive = _make_replay_receive(new_body, receive)

        active_send = send
        if usage_totals is not None and token is not None and method == "POST":
            resp_chunks: list[bytes] = []
            resp_state: dict[str, Any] = {"content_type": "", "size": 0, "overflow": False}

            async def _capturing_send(message: dict[str, Any]) -> None:
                mtype = message.get("type")
                if mtype == "http.response.start":
                    for k_b, v_b in message.get("headers") or ():
                        if k_b.decode("latin-1").lower() == "content-type":
                            resp_state["content_type"] = v_b.decode("latin-1")
                            break
                elif mtype == "http.response.body":
                    chunk = message.get("body") or b""
                    if chunk and not resp_state["overflow"]:
                        if resp_state["size"] + len(chunk) <= _MAX_USAGE_CAPTURE_BYTES:
                            resp_chunks.append(bytes(chunk))
                            resp_state["size"] += len(chunk)
                        else:
                            resp_state["overflow"] = True
                            resp_chunks.clear()
                    if not message.get("more_body", False) and not resp_state["overflow"]:
                        out_tok, reas_tok = _extract_usage_tokens(
                            b"".join(resp_chunks),
                            content_type=str(resp_state["content_type"]),
                        )
                        if out_tok > 0 or reas_tok > 0:
                            entry = usage_totals.setdefault(
                                token, {"output_tokens": 0, "reasoning_tokens": 0}
                            )
                            entry["output_tokens"] += out_tok
                            entry["reasoning_tokens"] += reas_tok
                        resp_chunks.clear()
                await send(message)

            active_send = _capturing_send

        if scope_changed:
            scoped = dict(scope)
            scoped["headers"] = active_headers
            await inner_app(scoped, active_receive, active_send)
            return

        await inner_app(scope, active_receive, active_send)

    return guarded_app


def _sanitize_id_segment(raw: str, *, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", str(raw)).strip("_-")
    if not cleaned:
        cleaned = "item"
    return cleaned[:max_len]


class _MappedSessionRegistry:
    """Thin wrapper binding a rollout's HMAC token to OpenEnv's in-process SessionRegistry."""

    def __init__(self, inner: Any, token_map: dict[str, str], next_token: Callable[[], str]) -> None:
        self._inner = inner
        self._token_map = token_map
        self._next_token = next_token

    def create(self, session_id: str | None = None, **kwargs: Any) -> Any:
        session = self._inner.create(session_id=session_id, **kwargs)
        traj_token = self._next_token()
        self._token_map[traj_token] = str(session.session_id)
        return _TokenAliasedSession(session, traj_token)

    def delete(self, session_id: str) -> bool:
        mapped = self._token_map.pop(session_id, session_id)
        return bool(self._inner.delete(mapped))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _TokenAliasedSession:
    """Exposes the HMAC trajectory token as ``session_id`` while delegating state to OpenEnv."""

    def __init__(self, inner: Any, traj_token: str) -> None:
        self._inner = inner
        self._traj_token = traj_token

    @property
    def session_id(self) -> str:
        return self._traj_token

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _HardenedCaptureRuntime:
    """Runs OpenEnv's ``CaptureServer`` ASGI app on ``127.0.0.1`` (this computer's own harness
    code reaches it there) and, when ``uds_path`` is given, on that ``0600`` Unix socket, which
    the batch's relay container forwards to (:func:`start_capture_relay`). Never on an address a
    task container can route to."""

    def __init__(
        self,
        *,
        capture: Any,
        auth_manager: TrajectoryAuthManager,
        port: int = 0,
        uds_path: Path | None = None,
        served_max_model_len: int | None = None,
    ) -> None:
        self.capture = capture
        self.bind_host = "127.0.0.1"
        self.port = max(0, int(port))
        self.uds_path = uds_path
        self.token_map: dict[str, str] = {}
        self.trajectory_overlays: dict[str, dict[str, Any]] = {}
        self.usage_totals: dict[str, dict[str, int]] = {}
        self._health_token = secrets.token_urlsafe(24)
        self.guarded_app = build_guarded_capture_asgi(
            capture.app,
            auth_manager=auth_manager,
            internal_health_token=self._health_token,
            session_token_map=self.token_map,
            trajectory_overlays=self.trajectory_overlays,
            served_max_model_len=served_max_model_len,
            usage_totals=self.usage_totals,
        )
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.bind_host}:{self.port}"

    @property
    def health_token(self) -> str:
        """The token ``/health`` answers to (the relay's own check uses it)."""
        return self._health_token

    def start(self, timeout_s: float = 20.0) -> None:
        import uvicorn

        sockets: list[socket.socket] = []
        try:
            tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(tcp)
            tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            tcp.bind((self.bind_host, self.port))
            self.port = int(tcp.getsockname()[1])
            if self.uds_path is not None:
                uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sockets.append(uds)
                old_umask = os.umask(0o177)
                try:
                    uds.bind(str(self.uds_path))
                finally:
                    os.umask(old_umask)
                os.chmod(self.uds_path, 0o600)
        except Exception:
            for sock in sockets:
                with contextlib.suppress(OSError):
                    sock.close()
            raise
        config = uvicorn.Config(self.guarded_app, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": sockets}, daemon=True
        )
        self._thread.start()

        probe_url = f"{self.url}/health"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self._thread.is_alive():
                raise RuntimeError(
                    f"hardened capture proxy exited before binding {self.bind_host}:{self.port}"
                )
            req = urllib.request.Request(
                probe_url,
                headers={_INTERNAL_HEALTH_HEADER: self._health_token},
            )
            try:
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    if resp.status == 200:
                        return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError(
            f"hardened capture proxy did not become ready on {self.url} within {timeout_s:.0f}s"
        )

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        if self.uds_path is not None:
            with contextlib.suppress(OSError):
                self.uds_path.unlink()


def _watch_trial_exceptions(trial: Any, seen: list[str]) -> None:
    """Record the type of every exception Harbor records on ``trial`` into ``seen``.

    Harbor keeps only the first on the trial's result (``Trial._record_exception``), so an agent
    timeout would hide a verifier timeout after it. Harbor still calls the method for each one,
    so a wrapper on this one trial sees them all."""
    original = getattr(trial, "_record_exception", None)
    if not callable(original):
        return

    def _record(exc: BaseException) -> Any:
        seen.append(type(exc).__name__)
        return original(exc)

    with contextlib.suppress(AttributeError, TypeError):
        trial._record_exception = _record


def _trial_exception_types(trial: Any, seen: Sequence[str]) -> list[str]:
    """Every exception type Harbor recorded on ``trial`` (``seen`` by the wrapper, else the one
    on its result)."""
    if seen:
        return list(seen)
    info = getattr(getattr(trial, "result", None), "exception_info", None)
    kind = getattr(info, "exception_type", None)
    return [str(kind)] if kind else []


def _convert_harbor_rollout(
    raw: Any,
    *,
    req: RolloutRequest,
    trace_path: Path | None = None,
    trial_exceptions: Sequence[str] = (),
    usage_override: Mapping[str, int] | None = None,
) -> RolloutResult:
    """Convert an OpenEnv ``HarborRolloutResult`` into Actuator's frozen ``RolloutResult``.

    ``trial_exceptions`` are the exception types Harbor recorded on the trial
    (:func:`_watch_trial_exceptions`). A timeout measures the task's own agent or verifier
    against its declared time, so it is an outcome, never this computer's failure
    (``infra_error``): the verifier ran out of time (``VerifierTimeoutError``) scores 0; the
    agent ran out of time (``AgentTimeoutError``) and the verifier graded what it left keeps
    that grade. Both are marked ``timed_out`` and have ``ok=False``, so they count in every score
    but are never trained on (a run cut off mid-way, as long-output filtering leaves out)."""
    raw_turns = getattr(raw, "turns", None) or ()
    turns: list[RolloutTurn] = []
    n_tool_calls = 0
    output_tokens = 0
    reasoning_tokens = 0
    final_text = ""

    for idx, turn in enumerate(raw_turns):
        prompt_ids = tuple(int(x) for x in (getattr(turn, "prompt_token_ids", None) or ()))
        output_ids = tuple(int(x) for x in (getattr(turn, "completion_token_ids", None) or ()))
        logprobs = tuple(float(x) for x in (getattr(turn, "per_token_logps", None) or ()))
        tcalls = tuple(dict(tc) for tc in (getattr(turn, "tool_calls", None) or ()))
        text = str(getattr(turn, "text", "") or "")
        if text:
            final_text = text
        n_tool_calls += max(len(tcalls), int(getattr(turn, "n_tools", 0) or 0))
        output_tokens += len(output_ids)
        turns.append(
            RolloutTurn(
                turn_idx=int(getattr(turn, "turn", idx)),
                prompt_ids=prompt_ids,
                output_ids=output_ids,
                output_logprobs=logprobs,
                tool_calls=tcalls,
                assistant_text=text,
            )
        )

    if output_tokens == 0:
        output_tokens = int(getattr(raw, "n_trainable_tokens", 0) or 0)
    if output_tokens == 0:
        raw_usage = getattr(raw, "usage", None)
        if isinstance(raw_usage, Mapping):
            u_out, u_reas = _usage_tokens_from_obj({"usage": raw_usage})
            if u_out > 0:
                output_tokens = u_out
            if u_reas > 0:
                reasoning_tokens = u_reas
    if output_tokens == 0 and usage_override is not None:
        output_tokens = max(0, int(usage_override.get("output_tokens", 0) or 0))
    if reasoning_tokens == 0 and usage_override is not None:
        reasoning_tokens = max(0, int(usage_override.get("reasoning_tokens", 0) or 0))

    findings = [str(f) for f in (getattr(raw, "findings", None) or ())]
    turn_mismatch = sum(1 for f in findings if "mismatch" in f.lower())
    if str(getattr(raw, "atif", "") or "").upper() == "MISMATCH":
        turn_mismatch = max(turn_mismatch, 1)

    raw_ok = bool(getattr(raw, "ok", False))
    raw_reward = getattr(raw, "reward", None)
    raw_error = getattr(raw, "error", None)
    raw_exc_type = getattr(raw, "exception_type", None)

    exc_types = set(trial_exceptions)
    if raw_exc_type:
        exc_types.add(str(raw_exc_type))
    timed_out: str | None = None
    timed_out_reward = 0.0
    if "VerifierTimeoutError" in exc_types:
        timed_out = "verifier"
    elif (
        "AgentTimeoutError" in exc_types
        and raw_reward is not None
        and not isinstance(raw_reward, bool)
    ):
        with contextlib.suppress(TypeError, ValueError):
            value = float(raw_reward)
            if math.isfinite(value):
                timed_out, timed_out_reward = "agent", value
    if timed_out is not None:
        return RolloutResult(
            task_id=req.task_id,
            group_id=req.group_id,
            attempt_idx=req.attempt_idx,
            harness_name=req.harness.name,
            ok=False,
            reward=timed_out_reward,
            correctness=timed_out_reward,
            n_tool_calls=n_tool_calls,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            wall_s=float(getattr(raw, "wall_s", 0.0) or 0.0),
            turns=tuple(turns),
            infra_error=None,
            turn_mismatch=turn_mismatch,
            final_text=final_text,
            atif_path=trace_path,
            timed_out=timed_out,
        )

    infra_error: str | None = None
    if not raw_ok or raw_reward is None:
        if raw_error:
            prefix = f"{raw_exc_type}: " if raw_exc_type else ""
            infra_error = f"{prefix}{raw_error}"
        elif raw_reward is None:
            infra_error = "verifier produced no reward (container or verifier failure)"
        else:
            infra_error = "rollout reported ok=False without error message"
        return RolloutResult(
            task_id=req.task_id,
            group_id=req.group_id,
            attempt_idx=req.attempt_idx,
            harness_name=req.harness.name,
            ok=False,
            reward=0.0,
            correctness=0.0,
            n_tool_calls=n_tool_calls,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            wall_s=float(getattr(raw, "wall_s", 0.0) or 0.0),
            turns=tuple(turns),
            infra_error=infra_error,
            turn_mismatch=turn_mismatch,
            final_text=final_text,
            atif_path=trace_path,
        )

    reward_val = float(raw_reward)
    return RolloutResult(
        task_id=req.task_id,
        group_id=req.group_id,
        attempt_idx=req.attempt_idx,
        harness_name=req.harness.name,
        ok=True,
        reward=reward_val,
        correctness=reward_val,
        n_tool_calls=n_tool_calls,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        wall_s=float(getattr(raw, "wall_s", 0.0) or 0.0),
        turns=tuple(turns),
        infra_error=None,
        turn_mismatch=turn_mismatch,
        final_text=final_text,
        atif_path=trace_path,
    )


def _run_coroutine_sync(coro: Any) -> Any:
    """Execute ``coro`` synchronously even if the caller already holds a running event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class HarborOpenEnvBridge:
    """In-process hardened OpenEnv + Harbor bridge implementing ``HarnessRolloutProtocol``.

    Orchestrates ``openenv.core.harness.capture.CaptureServer`` behind Actuator's
    HMAC-authenticated route-allowlisted ASGI wrapper (on ``127.0.0.1`` and a ``0600`` Unix
    socket), audits every task sandbox before launch, runs every trial from a copy of its task
    with Actuator's network policy forced (:func:`stage_isolated_task`) on one shared network per
    batch that reaches nothing but the batch's relay to the model (:func:`create_run_network`,
    :func:`start_capture_relay`), checks the plan Harbor will apply before each trial starts
    (:func:`verify_trial_network_policy`), reports what this computer could not run as
    ``infra_error`` and timeouts as scored ``timed_out`` outcomes, and removes the batch's
    containers, relay, network and task copies on exit. Each batch (one ``run_rollouts`` call)
    stages into a folder of its own, under ``trials_dir`` when given (Harbor's trial records
    stay there), so batches of one bridge never share a copy or a cleanup.
    """

    def __init__(
        self,
        *,
        run_id: str | None = None,
        port: int = 0,
        trials_dir: Path | None = None,
        trace_dir: Path | None = None,
        reward_key: str = "",
        force_build: bool = False,
        keep_sandbox: bool = False,
        max_output_tokens: int = 2048,
        provider: str = "openai",
        api_key: str | None = None,
        auth_header: str = "Authorization",
        sampling: dict[str, Any] | None = None,
        eval_sampling: dict[str, Any] | None = None,
        purpose: str = "auto",
        capture_level: str = "tokens",
        max_concurrent_containers: int = 1,
        on_rollout_complete: Callable[[RolloutResult], None] | None = None,
        rollout_fn: Callable[..., Any] | None = None,
        capture_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.auth = TrajectoryAuthManager(run_id=run_id)
        self.run_id = self.auth.run_id
        self._port = port
        self._trials_dir = trials_dir
        self._trace_dir = trace_dir
        self._reward_key = reward_key
        self._force_build = force_build
        self._keep_sandbox = keep_sandbox
        self._max_output_tokens = max_output_tokens
        self._provider = provider
        self._api_key = api_key
        self._auth_header = auth_header
        self._sampling = dict(sampling) if sampling is not None else None
        self._eval_sampling = dict(eval_sampling) if eval_sampling is not None else None
        self._purpose = purpose
        self._capture_level = capture_level
        self._max_concurrent_containers = max(1, int(max_concurrent_containers))
        self._on_rollout_complete = on_rollout_complete
        self._rollout_fn = rollout_fn
        self._capture_factory = capture_factory
        self._harness_images: dict[str, Any] = {}
        self._prebaked: dict[tuple[str, str, str], Any] = {}
        self._cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_batches: dict[str, dict[str, Any]] = {}

    def reset_cancel(self) -> None:
        """Allow subsequent rollout batches after an earlier worker stop."""
        self._cancel_event.clear()

    def request_cancel(self) -> None:
        """Signal any in-flight rollout batch to abort promptly so shutdown cleans its containers."""
        self._cancel_event.set()
        with self._active_lock:
            records = list(self._active_batches.values())
        for record in records:
            abort_event = record.get("shutdown_abort")
            if isinstance(abort_event, threading.Event):
                abort_event.set()
            loop = record.get("loop")
            tasks = record.get("tasks")
            if loop is not None and tasks and not loop.is_closed():
                def _cancel_tasks(task_list: list[Any]) -> None:
                    for task in list(task_list):
                        if not task.done():
                            task.cancel()

                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_cancel_tasks, tasks)

    def _cleanup_batch_resources(self, batch_id: str, record: dict[str, Any]) -> None:
        """Idempotently stop the capture proxy, batch relay, containers, and network for one batch."""
        runtime = record.get("runtime")
        if runtime is not None:
            with contextlib.suppress(Exception):
                runtime.stop()
        relay_dir = record.get("relay_dir")
        if relay_dir is not None or record.get("relay_started"):
            # The relay serves only this batch: removed even when task containers are kept.
            with contextlib.suppress(Exception):
                stop_capture_relay(batch_id)
            if relay_dir is not None:
                shutil.rmtree(relay_dir, ignore_errors=True)
        if not self._keep_sandbox:
            staged_dir = record.get("staged_dir")
            run_network = record.get("run_network")
            owns_staged_dir = bool(record.get("owns_staged_dir", False))
            with contextlib.suppress(Exception):
                cleanup_run_containers(batch_id, staged_dir, network_name=run_network)
            if staged_dir is not None:
                # The batch's task copies go with it; under a given trials_dir, Harbor's trial
                # records (logs, verifier output) stay in the batch's folder.
                shutil.rmtree(
                    staged_dir if owns_staged_dir else staged_dir / "tasks",
                    ignore_errors=True,
                )

    def cleanup_active_batches(self) -> None:
        """Force-clean every in-flight suffixed batch plus the bridge's base ``run_id`` fallback."""
        with self._active_lock:
            pending = list(self._active_batches.items())
        for bid, record in pending:
            self._cleanup_batch_resources(bid, record)
            with self._active_lock:
                self._active_batches.pop(bid, None)
        if not self._keep_sandbox:
            with contextlib.suppress(Exception):
                cleanup_run_containers(self.run_id)

    @property
    def harness_images(self) -> list[dict[str, Any]]:
        """Pre-installed harness images these rollouts ran on (receipt ``harness_runtime``)."""
        return [img.to_dict() for img in self._harness_images.values()]

    def _prebake_requests(
        self, req_list: Sequence[RolloutRequest]
    ) -> tuple[dict[int, str], dict[int, str]]:
        """Pre-install each sandbox-installed harness into its task image; map requests onto it.

        Returns ``({request index: harness import path}, {request index: image})`` for requests
        whose harness installs into the task container. Host-side harnesses (``terminus-2``)
        are left unchanged.
        """
        from actuator.adapters.trl.harbor_prebake import (
            HarnessImageError,
            ensure_harness_image,
            harness_install_class,
            prebaked_harness_name,
        )
        from actuator.harness.contracts import resolve_harness_version

        harness_by_idx: dict[int, str] = {}
        image_by_idx: dict[int, str] = {}
        installs: dict[str, bool] = {}
        for idx, req in enumerate(req_list):
            name = req.harness.name
            if name not in installs:
                try:
                    installs[name] = harness_install_class(name) is not None
                except KeyError as exc:
                    raise HarnessImageError(f"Unknown harness {name!r}: {exc}") from None
            if not installs[name]:
                continue
            try:
                version = resolve_harness_version(name, req.harness.version)
            except ValueError as exc:
                raise HarnessImageError(str(exc)) from None
            if version is None:
                raise HarnessImageError(
                    f"No release is pinned for the {name} harness, so Actuator cannot pre-install "
                    "it into the task image. Pin one in the recipe, for example "
                    f"harness_versions: {{{name}: \"1.2.3\"}}. Nothing was run."
                )
            cache_key = (str(req.task_dir), name, version)
            image = self._prebaked.get(cache_key)
            if image is None:
                image = ensure_harness_image(
                    req.task_dir,
                    name,
                    version,
                    container_env=_DEFAULT_CONTAINER_ENV,
                    rebuild=self._force_build,
                )
                if image is None:
                    continue
                self._prebaked[cache_key] = image
                self._harness_images.setdefault(image.image, image)
            harness_by_idx[idx] = prebaked_harness_name(name, version)
            image_by_idx[idx] = image.image
        return harness_by_idx, image_by_idx

    @staticmethod
    def _stage_requests(
        req_list: Sequence[RolloutRequest], staged_dir: Path, image_by_idx: Mapping[int, str]
    ) -> dict[int, Path]:
        """Stage one isolated copy per (task folder, image) for every request of the batch.

        Each copy lives in a folder of its own named by a digest of the source folder and the
        image, so two tasks that share a folder name (or a task run on two images) never
        share a copy."""
        staged: dict[tuple[str, str], Path] = {}
        by_idx: dict[int, Path] = {}
        for idx, req in enumerate(req_list):
            src = Path(req.task_dir).resolve()
            image = image_by_idx.get(idx, "")
            key = (str(src), image)
            dest = staged.get(key)
            if dest is None:
                digest = hashlib.sha256(f"{src}\0{image}".encode()).hexdigest()[:16]
                dest = stage_isolated_task(
                    src,
                    staged_dir / "tasks" / digest / src.name,
                    docker_image=image or None,
                )
                staged[key] = dest
            by_idx[idx] = dest
        return by_idx

    def _load_openenv(self) -> tuple[Callable[..., Any], Callable[..., Any]]:
        capture_factory = self._capture_factory
        rollout_fn = self._rollout_fn
        if capture_factory is None:
            from openenv.core.harness.capture import CaptureServer

            capture_factory = CaptureServer
        if rollout_fn is None:
            from openenv.harbor.rollout import run_rollout

            rollout_fn = run_rollout
        return capture_factory, rollout_fn

    def _persist_trace(
        self,
        req: RolloutRequest,
        raw_result: Any,
        *,
        traj_token: str,
        exception_types: Sequence[str] = (),
    ) -> Path | None:
        if self._trace_dir is None:
            return None
        # One file per rollout: arms, groups and candidates of one step share this folder, so
        # the name carries the group (which names the arm) and a digest of everything that
        # tells two rollouts of one task apart; a name already taken gets a counter.
        identity = json.dumps(
            [req.group_id, req.task_id, req.attempt_idx, req.harness.name,
             str(req.harness_patch_dir or ""), req.model_name, req.seed],
            default=str,
        )
        stem = (
            f"{_sanitize_id_segment(req.task_id, max_len=48)}-"
            f"{_sanitize_id_segment(req.group_id, max_len=48)}-a{req.attempt_idx}-"
            f"{hashlib.sha256(identity.encode()).hexdigest()[:10]}"
        )
        trace_path = self._trace_dir / f"{stem}.json"
        n = 1
        while trace_path.exists():
            n += 1
            trace_path = self._trace_dir / f"{stem}-{n}.json"
        body_payload = {
            "task_id": req.task_id,
            "group_id": req.group_id,
            "attempt_idx": req.attempt_idx,
            "harness": req.harness.name,
            "ok": bool(getattr(raw_result, "ok", False)),
            "reward": getattr(raw_result, "reward", None),
            "error": getattr(raw_result, "error", None),
            "harbor_exceptions": list(exception_types),
            "findings": list(getattr(raw_result, "findings", None) or ()),
            "turns": [
                {
                    "turn": int(getattr(t, "turn", i)),
                    "text": str(getattr(t, "text", "") or ""),
                    "tool_calls": list(getattr(t, "tool_calls", None) or ()),
                }
                for i, t in enumerate(getattr(raw_result, "turns", None) or ())
            ],
        }
        return write_sanitized_trace(
            trace_path,
            headers={},
            body_text=json.dumps(body_payload, sort_keys=True),
            metadata={"run_id": self.run_id, "task_id": req.task_id},
            extra_secrets=(self.auth.run_secret, traj_token),
        )

    def run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[RolloutResult]:
        """Execute a batch of rollout requests through the hardened OpenEnv + Harbor bridge.

        A SIGTERM (a cancelled job) still removes this batch's containers and network first
        (:func:`stop_cleanly_on_sigterm`)."""
        with stop_cleanly_on_sigterm():
            return self._run_rollouts(requests)

    def _run_rollouts(self, requests: Sequence[RolloutRequest]) -> list[RolloutResult]:
        req_list = list(requests)
        if not req_list:
            return []

        # Fail loudly BEFORE booting any proxy or container if any task fails sandbox security,
        # harness patch validation, or reasoning_effort validation.
        patch_overlays_by_idx: dict[int, tuple[Path, str]] = {}
        sampling_overrides_by_idx: dict[int, dict[str, Any]] = {}
        for idx, req in enumerate(req_list):
            assert_task_sandbox_safe(
                req.task_dir,
                allow_task_env=req.harness.allow_task_env,
            )
            if req.harness_patch_dir is not None:
                resolved_patch = validate_harness_patch_dir(req.harness_patch_dir)
                patch_overlays_by_idx[idx] = (
                    resolved_patch,
                    load_harness_patch_overlay(resolved_patch),
                )
            overrides = build_request_sampling_overrides(
                seed=req.seed,
                reasoning_effort=req.harness.reasoning_effort,
            )
            if overrides:
                sampling_overrides_by_idx[idx] = overrides

        capture_factory, rollout_fn = self._load_openenv()
        first = req_list[0]
        upstream_url = normalize_openenv_llm_url(first.guard_url or first.llm_url)
        model_name = first.model_name or first.harness.model
        served_max_model_len = _probe_served_max_model_len(
            first.llm_url,
            model_name=model_name,
            api_key=self._api_key,
        )
        if served_max_model_len is None and first.guard_url and first.guard_url != first.llm_url:
            served_max_model_len = _probe_served_max_model_len(
                upstream_url,
                model_name=model_name,
                api_key=self._api_key,
            )
        effective_max_output_tokens = self._max_output_tokens
        if served_max_model_len is not None:
            effective_max_output_tokens = min(
                self._max_output_tokens,
                max(256, served_max_model_len // 2),
            )

        # One batch id per call: its folder, network, relay, container labels and cleanup are
        # this batch's alone, even when another batch of the same bridge runs at the same time
        # or an earlier batch wrote into the same trials_dir.
        batch_id = f"{self.run_id[:48]}-{secrets.token_hex(4)}"
        if self._trials_dir is not None:
            staged_dir = ensure_secure_dir(self._trials_dir) / batch_id
            staged_dir.mkdir(mode=0o700)
        else:
            staged_dir = stage_trials_dir(batch_id)
        owns_staged_dir = self._trials_dir is None
        real_harbor = self._rollout_fn is None

        runtime: _HardenedCaptureRuntime | None = None
        results: list[RolloutResult] = []
        policy_errors: list[ActuatorRefusal] = []
        run_network = f"actuator-{batch_id}"
        relay_dir: Path | None = None
        shutdown_abort = threading.Event()
        batch_record: dict[str, Any] = {
            "staged_dir": staged_dir,
            "owns_staged_dir": owns_staged_dir,
            "run_network": run_network,
            "relay_dir": None,
            "relay_started": False,
            "runtime": None,
            "shutdown_abort": shutdown_abort,
            "loop": None,
            "tasks": [],
        }
        with self._active_lock:
            self._active_batches[batch_id] = batch_record
        try:
            if _is_supervisor_shutting_down():
                raise RuntimeError(
                    "sandbox supervisor is shutting down; not starting a new rollout batch"
                )
            if self._cancel_event.is_set():
                raise RuntimeError(
                    "rollout bridge is stopping; not starting a new rollout batch"
                )
            prebaked_harness: dict[int, str] = {}
            task_by_idx: dict[int, Path] = {}
            if real_harbor:
                # Real Harbor rollouts: refuse a computer that cannot cut containers off,
                # install harnesses into their task images first (once, with access to the
                # installers' hosts only), and stage every task with the forced policy.
                _refuse_container_runs()
                ensure_network_isolation_probe()
                prebaked_harness, image_by_idx = self._prebake_requests(req_list)
                task_by_idx = self._stage_requests(req_list, staged_dir, image_by_idx)
                if _is_supervisor_shutting_down():
                    raise RuntimeError(
                        "sandbox supervisor is shutting down; not creating a new network or relay"
                    )
                if self._cancel_event.is_set():
                    raise RuntimeError(
                        "rollout bridge is stopping; not creating a new network or relay"
                    )
                run_network = create_run_network(batch_id)
                with self._active_lock:
                    batch_record["run_network"] = run_network
                # A short private folder for the proxy's socket: Unix socket paths are limited
                # to about 100 bytes, and trials_dir may be long.
                relay_dir = Path(tempfile.mkdtemp(prefix="actuator-relay-"))
                os.chmod(relay_dir, 0o700)
                with self._active_lock:
                    batch_record["relay_dir"] = relay_dir

            capture = capture_factory(
                llm_url=upstream_url,
                model=model_name,
                port=self._port,
                max_output_tokens=effective_max_output_tokens,
                api_key=self._api_key,
                auth_header=self._auth_header,
                capture_level=self._capture_level if first.capture_tokens else "text",
                provider=self._provider,
                admin_key=secrets.token_urlsafe(32),
                max_model_calls=first.harness.agent_step_limit,
            )
            if hasattr(capture, "app") and self._capture_factory is None:
                runtime = _HardenedCaptureRuntime(
                    capture=capture,
                    auth_manager=self.auth,
                    port=self._port,
                    uds_path=relay_dir / _RELAY_SOCKET if relay_dir is not None else None,
                    served_max_model_len=served_max_model_len,
                )
                runtime.start()
                with self._active_lock:
                    batch_record["runtime"] = runtime
                local_intercept_url = runtime.url
                token_map = runtime.token_map
                trajectory_overlays = runtime.trajectory_overlays
                usage_totals = runtime.usage_totals
            else:
                # Injected test capture_factory without a live uvicorn loop.
                local_intercept_url = getattr(capture, "url", "http://127.0.0.1:0")
                token_map = {}
                trajectory_overlays = {}
                usage_totals = {}
            if real_harbor:
                if runtime is None or relay_dir is None:
                    raise ActuatorRefusal(
                        "Real Harbor rollouts need Actuator's own capture proxy behind the relay. "
                        "Nothing was run.",
                        code="relay_unavailable",
                    )
                if _is_supervisor_shutting_down():
                    raise RuntimeError(
                        "sandbox supervisor is shutting down; not starting a new relay container"
                    )
                if self._cancel_event.is_set():
                    raise RuntimeError(
                        "rollout bridge is stopping; not starting a new relay container"
                    )
                with self._active_lock:
                    batch_record["relay_started"] = True
                # Task containers reach the model only through the batch's relay.
                container_intercept_url = start_capture_relay(
                    batch_id,
                    run_network,
                    relay_dir / _RELAY_SOCKET,
                    health_token=runtime.health_token,
                )
                proxy_host = _RELAY_ALIAS
            else:
                container_intercept_url = local_intercept_url
                proxy_host = str(urllib.parse.urlsplit(local_intercept_url).hostname or "")

            def _lock_network(trial: Any, seen_exceptions: list[str]) -> None:
                # Harbor's own policy, checked as Harbor will apply it: the agent phase may
                # reach the relay and nothing else (an explicit list also stops Harbor from
                # adding an inference host it guessed); everything else has no network.
                _watch_trial_exceptions(trial, seen_exceptions)
                try:
                    from harbor.models.task.config import normalize_allowed_hosts

                    trial.config.agent.extra_allowed_hosts = normalize_allowed_hosts([proxy_host])
                    verify_trial_network_policy(trial, agent_hosts=[proxy_host])
                except (SandboxSecurityError, HarborPolicyUnavailable) as exc:
                    policy_errors.append(exc)
                    raise

            async def _run_one(idx: int, req: RolloutRequest, sem: asyncio.Semaphore) -> RolloutResult:
                async with sem:
                    if _is_supervisor_shutting_down():
                        shutdown_abort.set()
                        raise RuntimeError(
                            "sandbox supervisor is shutting down; aborting remaining rollouts"
                        )
                    if shutdown_abort.is_set() or self._cancel_event.is_set():
                        shutdown_abort.set()
                        raise RuntimeError(
                            "rollout bridge is stopping; aborting remaining rollouts"
                        )
                    safe_group = _sanitize_id_segment(req.group_id, max_len=48)
                    safe_traj = _sanitize_id_segment(
                        f"{idx}-{req.task_id}-a{req.attempt_idx}",
                        max_len=64,
                    )
                    traj_token = self.auth.issue_token(safe_group, safe_traj)
                    patch_info = patch_overlays_by_idx.get(idx)
                    resolved_patch_dir = patch_info[0] if patch_info is not None else None
                    overlay_text = patch_info[1] if patch_info is not None else ""
                    sampling_overrides = sampling_overrides_by_idx.get(idx)

                    if overlay_text or sampling_overrides:
                        trajectory_overlays[traj_token] = {
                            "overlay_text": overlay_text,
                            "sampling_overrides": dict(sampling_overrides or {}),
                        }

                    overlay_doc = build_hardened_compose_overlay(
                        req.harness,
                        run_id=batch_id,
                        run_network=run_network,
                        harness_patch_dir=resolved_patch_dir,
                    )
                    overlay_path = staged_dir / f"actuator-hardening-{safe_traj}.json"
                    write_secure_json(overlay_path, overlay_doc)
                    container_env = build_container_env(
                        req.harness,
                        proxy_url=container_intercept_url,
                        traj_token=traj_token,
                        harness_patch_dir=resolved_patch_dir,
                    )
                    registry_proxy = _MappedSessionRegistry(
                        capture.registry,
                        token_map,
                        lambda tok=traj_token: tok,
                    )
                    started = time.monotonic()
                    seen_exceptions: list[str] = []
                    trials_seen: list[Any] = []

                    def _on_trial(trial: Any) -> None:
                        trials_seen.append(trial)
                        _lock_network(trial, seen_exceptions)

                    try:
                        raw = await rollout_fn(
                            task_dir=task_by_idx.get(idx, req.task_dir),
                            harness=prebaked_harness.get(idx, req.harness.name),
                            sandbox=req.harness.sandbox,
                            registry=registry_proxy,
                            intercept_url=container_intercept_url,
                            local_intercept_url=local_intercept_url,
                            model=req.model_name or req.harness.model,
                            trials_dir=staged_dir,
                            dataset=req.harness.dataset,
                            reward_key=self._reward_key,
                            require_reward=True,
                            keep_sandbox=self._keep_sandbox,
                            agent_timeout_sec=req.harness.agent_timeout_sec,
                            agent_step_limit=req.harness.agent_step_limit,
                            force_build=self._force_build and idx not in prebaked_harness,
                            capture_level=self._capture_level if req.capture_tokens else "text",
                            inference=getattr(capture, "inference", None),
                            sampling=self._sampling,
                            eval_sampling=self._eval_sampling,
                            purpose=self._purpose,
                            on_trial_created=_on_trial if real_harbor else None,
                            environment_kwargs={
                                "extra_docker_compose": [str(overlay_path)],
                                "override_memory_mb": int(req.harness.memory_mb),
                                "persistent_env": container_env,
                            },
                        )
                    except (SandboxSecurityError, HarborPolicyUnavailable):
                        raise
                    except Exception as exc:
                        if (
                            _is_supervisor_shutdown_error(exc)
                            or _is_supervisor_shutting_down()
                            or self._cancel_event.is_set()
                            or shutdown_abort.is_set()
                        ):
                            shutdown_abort.set()
                            raise
                        res = RolloutResult(
                            task_id=req.task_id,
                            group_id=req.group_id,
                            attempt_idx=req.attempt_idx,
                            harness_name=req.harness.name,
                            ok=False,
                            reward=0.0,
                            correctness=0.0,
                            n_tool_calls=0,
                            output_tokens=0,
                            wall_s=round(time.monotonic() - started, 3),
                            infra_error=f"{type(exc).__name__}: {str(exc)[:400]}",
                        )
                    else:
                        if policy_errors:
                            # A trial whose network was not cut off as required never ran
                            # (OpenEnv returns the refusal as a failed rollout): stop the batch.
                            raise policy_errors[0]
                        raw_error_text = getattr(raw, "error", None)
                        if (
                            not bool(getattr(raw, "ok", False))
                            and (
                                _is_supervisor_shutdown_error(raw_error_text)
                                or _is_supervisor_shutting_down()
                            )
                        ):
                            shutdown_abort.set()
                            raise RuntimeError(
                                str(
                                    raw_error_text
                                    or "sandbox supervisor is shutting down; rollout aborted"
                                )
                            )
                        exception_types = (
                            _trial_exception_types(trials_seen[-1], seen_exceptions)
                            if trials_seen
                            else []
                        )
                        trace_path = self._persist_trace(
                            req, raw, traj_token=traj_token, exception_types=exception_types
                        )
                        res = _convert_harbor_rollout(
                            raw,
                            req=req,
                            trace_path=trace_path,
                            trial_exceptions=exception_types,
                            usage_override=usage_totals.pop(traj_token, None),
                        )
                    finally:
                        trajectory_overlays.pop(traj_token, None)
                        token_map.pop(traj_token, None)
                        usage_totals.pop(traj_token, None)

                    if self._on_rollout_complete is not None:
                        self._on_rollout_complete(res)
                    return res

            async def _execute_all() -> list[RolloutResult]:
                sem = asyncio.Semaphore(self._max_concurrent_containers)
                loop = asyncio.get_running_loop()
                tasks = [
                    asyncio.create_task(_run_one(idx, req, sem))
                    for idx, req in enumerate(req_list)
                ]
                with self._active_lock:
                    batch_record["loop"] = loop
                    batch_record["tasks"] = tasks
                if self._cancel_event.is_set() or shutdown_abort.is_set():
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                try:
                    return list(await asyncio.gather(*tasks))
                except BaseException:
                    shutdown_abort.set()
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    raise

            results = _run_coroutine_sync(_execute_all())
        finally:
            with self._active_lock:
                batch_record["loop"] = None
                batch_record["tasks"] = []
            self._cleanup_batch_resources(batch_id, batch_record)
            with self._active_lock:
                self._active_batches.pop(batch_id, None)
            _chain_pending_supervisor_sigterm()
        return results
