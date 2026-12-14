"""Native lightweight ``openenv:`` protocol client and RL environment adapter.

Speaks the OpenEnv wire protocol directly over ``websockets`` and ``httpx`` with zero
``torch``, ``gradio``, ``fastmcp``, or ``openenv`` package dependencies:

- Persistent WebSocket ``/ws`` sessions (``reset``, ``step``, ``state``, ``close`` frames)
- HTTP ``/mcp`` JSON-RPC 2.0 tool discovery and invocation (``tools/list``, ``tools/call``,
  and optional persistent ``openenv/session/create`` / ``openenv/session/close``)
- REST Task API routes (``/list_environments``, ``/{env}/splits``, ``/{env}/tasks``,
  ``/{env}/num_tasks``, ``/{env}/task``, ``/{env}/task_range``) plus ``/health``,
  ``/metadata``, and ``/schema``
- Optional local Docker container launch (``openenv:docker://<image>``) bound to an
  ephemeral loopback port on ``127.0.0.1`` with guaranteed ``docker rm -f`` cleanup

Install the optional transport dependencies with ``pip install "actuator-train[openenv]"``.
"""

from __future__ import annotations

import atexit
import contextlib
import inspect
import ipaddress
import json
import keyword
import logging
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from actuator.errors import ActuatorRefusal, install_command
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    StepResult,
    ToolCall,
    ToolResult,
    completion_text,
    extract_fenced_block,
)
from actuator.probes.envs.tool_call import parse_tool_calls

logger = logging.getLogger(__name__)

OPENENV = "openenv:"
"""Prefix for OpenEnv protocol environments (``openenv:<ws|wss|http|https|docker>://...``)."""

OPENENV_RUN_LABEL = "actuator.openenv.run"
"""Docker label applied to local OpenEnv containers so launch teardown can clean orphans."""

_UNSCORED_SHARE = "frac_answers_unscored"
_DEFAULT_CONTAINER_PORT = 8000
_DEFAULT_MAX_WS_BYTES = 100 * 1024 * 1024
_DEFAULT_EPISODE_PROMPT = (
    "You are interacting with an external OpenEnv environment. "
    "Read each observation carefully and respond with your next action."
)

_ACTIVE_CONTAINERS_LOCK = threading.Lock()
_ACTIVE_CONTAINERS: set[str] = set()

__all__ = [
    "OPENENV",
    "OpenEnvAdapter",
    "OpenEnvCapacityError",
    "OpenEnvError",
    "OpenEnvProtocolError",
    "OpenEnvSessionLostError",
    "OpenEnvSpec",
    "OpenEnvStepResult",
    "OpenEnvTransport",
    "check_docker_available",
    "is_openenv_spec",
    "load_openenv_environment",
    "openenv_unavailable",
    "parse_openenv_spec",
]


# ---------------------------------------------------------------------------
# Exceptions & lazy dependency helpers
# ---------------------------------------------------------------------------


class OpenEnvError(RuntimeError):
    """Base error raised when an OpenEnv server or transport fails."""


class OpenEnvProtocolError(OpenEnvError):
    """Server returned an explicit error frame, JSON-RPC error, or malformed payload."""


class OpenEnvSessionLostError(ConnectionError):
    """WebSocket session dropped mid-episode; caller must ``reset()`` a fresh episode."""


class OpenEnvCapacityError(OpenEnvProtocolError):
    """The server refused a new session: it already runs as many as it allows.

    OpenEnv's server answers a WebSocket it cannot give a session with a ``CAPACITY_REACHED``
    error frame carrying ``active_sessions`` and ``max_sessions`` (OpenEnv 0.16
    ``env_server/http_server.py``, ``SessionCapacityError``); its limit is the server's
    ``max_concurrent_envs``, which most environments read from ``MAX_CONCURRENT_ENVS``.
    """

    def __init__(self, message: str, *, active: int | None, limit: int | None) -> None:
        super().__init__(message)
        self.active = active
        self.limit = limit


_REACHED_SERVERS: set[str] = set()
"""Base URLs this process has exchanged at least one reply with. A connection that fails before
a server was ever reached is a wrong address or a server that is not running, said plainly
(:func:`_unreachable`); one that fails after is a dropped episode, scored as unscored (NaN)."""
_REACHED_LOCK = threading.Lock()


def _mark_reached(base_url: str) -> None:
    with _REACHED_LOCK:
        _REACHED_SERVERS.add(base_url)


def _was_reached(base_url: str) -> bool:
    with _REACHED_LOCK:
        return base_url in _REACHED_SERVERS


def _unreachable(where: str, exc: BaseException) -> ActuatorRefusal:
    """The refusal for a server that never answered: plain, with what to check."""
    from actuator.recipes.pipeline import FlowError

    return FlowError(
        f"Can't reach the environment at {where}. Check the address, or that its server is "
        f"running. ({type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else 'no reply'})",
        code="refused",
    )


def _raise_refusal(
    message: str,
    *,
    code: str | None = None,
    remedies: Sequence[Mapping[str, Any]] = (),
) -> Any:
    """Raise :class:`FlowError` (a subclass of :class:`ActuatorRefusal` and ``RuntimeError``)."""
    from actuator.recipes.pipeline import FlowError

    raise FlowError(message, code=code, remedies=remedies)


def _import_websockets() -> Any:
    """Lazily import ``websockets.sync.client`` with an actionable install message."""
    try:
        import websockets.sync.client as ws_sync
    except ImportError:
        cmd = install_command("openenv")
        _raise_refusal(
            "transform.environment: openenv: requires the optional websockets package, "
            f"which is not installed here. Install it with: {cmd}. Nothing was trained.",
            code="addon_missing",
            remedies=[{"command": cmd}],
        )
    return ws_sync


def _import_httpx() -> Any:
    """Lazily import ``httpx`` with an actionable install message."""
    try:
        import httpx
    except ImportError:
        cmd = install_command("openenv")
        _raise_refusal(
            "transform.environment: openenv: requires the optional httpx package, "
            f"which is not installed here. Install it with: {cmd}. Nothing was trained.",
            code="addon_missing",
            remedies=[{"command": cmd}],
        )
    return httpx


# ---------------------------------------------------------------------------
# Pure-Python spec parsing (zero network, zero torch)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenEnvSpec:
    """Parsed ``openenv:`` target specification."""

    raw: str
    transport_kind: Literal["ws", "http", "docker"]
    ws_url: str | None
    http_base_url: str | None
    docker_image: str | None = None
    container_port: int = _DEFAULT_CONTAINER_PORT
    env_name: str | None = None
    split: str | None = None
    is_hf_space: bool = False

    @property
    def display_name(self) -> str:
        """Compact slug naming this OpenEnv target."""
        if self.env_name:
            return self.env_name
        if self.docker_image:
            base = self.docker_image.rsplit("/", 1)[-1].split(":", 1)[0]
            return base or "docker"
        if self.http_base_url:
            parts = urlsplit(self.http_base_url)
            path_tail = parts.path.strip("/").rsplit("/", 1)[-1]
            if path_tail:
                return path_tail
            hostname = parts.hostname or "openenv"
            try:
                ipaddress.ip_address(hostname)
                return f"{hostname}:{parts.port}" if parts.port else hostname
            except ValueError:
                return hostname.split(".", 1)[0]
        return "openenv"

    @property
    def run_name(self) -> str:
        """A folder-safe name for a run on this target: ``openenv-coding-env``,
        ``openenv-localhost-8000`` (an address's dots and colons would read as a file suffix)."""
        if self.env_name or self.docker_image or self.is_hf_space:
            base = self.display_name
        else:
            parts = urlsplit(self.http_base_url or "")
            host = (parts.hostname or "openenv").lower()
            if _is_loopback_host(host):
                host = "localhost"
            base = f"{host}-{parts.port}" if parts.port else host
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", base).strip("-") or "server"
        return slug if slug.startswith("openenv") else f"openenv-{slug}"


def is_openenv_spec(spec: str | None) -> bool:
    """Return True if ``spec`` uses the ``openenv:`` environment prefix."""
    return isinstance(spec, str) and spec.strip().startswith(OPENENV)


def _is_loopback_host(hostname: str | None) -> bool:
    """Return True only when ``hostname`` refers strictly to the local loopback interface."""
    if not hostname:
        return False
    lowered = hostname.lower()
    if lowered == "localhost":
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


def _hf_space_subdomain(owner: str, space: str) -> str:
    """Normalize a Hugging Face ``owner/space`` identifier into its ``*.hf.space`` subdomain."""
    return re.sub(r"[^a-z0-9]", "-", f"{owner}-{space}".lower())


def parse_openenv_spec(spec: str) -> OpenEnvSpec:
    """Parse an ``openenv:`` specification into a normalized :class:`OpenEnvSpec`.

    Accepted forms:
    - ``openenv:ws://host:port[/path]`` and ``openenv:wss://host[:port][/path]``
    - ``openenv:http://host:port[/path]`` and ``openenv:https://<space>.hf.space[/path]``
    - ``openenv:https://huggingface.co/spaces/<owner>/<space>`` (resolved to ``*.hf.space``)
    - ``openenv:docker://<image>``
    """
    raw = (spec or "").strip()
    if not raw:
        _raise_refusal(
            "transform.environment: openenv: specification is empty. Provide a URL or image such as "
            "openenv:ws://127.0.0.1:8000, openenv:https://<space>.hf.space, or "
            "openenv:docker://<image>."
        )

    target = raw[len(OPENENV) :].strip() if raw.startswith(OPENENV) else raw
    if not target:
        _raise_refusal(
            "transform.environment: openenv: is followed by no server URL or Docker image. "
            "Use openenv:ws://host:port, openenv:https://<space>.hf.space, or "
            "openenv:docker://<image>."
        )

    if target.startswith("docker://"):
        image_and_query = target[len("docker://") :].strip()
        image, _, query_str = image_and_query.partition("?")
        image = image.strip()
        if not image or any(ch.isspace() for ch in image):
            _raise_refusal(
                f"transform.environment: invalid Docker image in {raw!r}. "
                "Provide a valid image name such as openenv:docker://coding-env:latest."
            )
        query_pairs = dict(parse_qsl(query_str, keep_blank_values=False)) if query_str else {}
        container_port = _DEFAULT_CONTAINER_PORT
        if "port" in query_pairs:
            try:
                container_port = int(query_pairs["port"])
                if not (1 <= container_port <= 65535):
                    raise ValueError
            except ValueError:
                _raise_refusal(
                    f"transform.environment: invalid container port {query_pairs['port']!r} in {raw!r}."
                )
        return OpenEnvSpec(
            raw=raw,
            transport_kind="docker",
            ws_url=None,
            http_base_url=None,
            docker_image=image,
            container_port=container_port,
            env_name=query_pairs.get("env_name") or None,
            split=query_pairs.get("split") or None,
            is_hf_space=image.startswith("registry.hf.space/"),
        )

    parsed = urlsplit(target)
    scheme = parsed.scheme.lower()
    if scheme not in ("ws", "wss", "http", "https") or not parsed.netloc:
        _raise_refusal(
            f"transform.environment: unsupported openenv target {raw!r}. "
            "Use openenv:ws://..., openenv:wss://..., openenv:http://..., "
            "openenv:https://<space>.hf.space, or openenv:docker://<image>."
        )

    # Convenience rewrite: https://huggingface.co/spaces/<owner>/<space> -> https://<slug>.hf.space
    hostname = (parsed.hostname or "").lower()
    netloc = parsed.netloc
    path = parsed.path or ""
    is_hf_space = hostname.endswith(".hf.space")
    if scheme in ("http", "https") and hostname in ("huggingface.co", "www.huggingface.co"):
        segments = [seg for seg in path.split("/") if seg]
        if len(segments) >= 3 and segments[0] == "spaces":
            subdomain = _hf_space_subdomain(segments[1], segments[2])
            netloc = f"{subdomain}.hf.space"
            scheme = "https"
            rest = segments[3:]
            path = "/" + "/".join(rest) if rest else ""
            is_hf_space = True

    # Pull out optional Actuator selector query parameters without breaking server query strings.
    raw_query = parse_qsl(parsed.query, keep_blank_values=True)
    env_name: str | None = None
    split: str | None = None
    passthrough_query: list[tuple[str, str]] = []
    for k, v in raw_query:
        if k == "env_name" and v:
            env_name = v
        elif k == "split" and v:
            split = v
        else:
            passthrough_query.append((k, v))
    clean_query = urlencode(passthrough_query)

    clean_path = path.rstrip("/")
    base_path = clean_path[:-3] if clean_path.endswith("/ws") else clean_path
    ws_path = f"{base_path}/ws"

    is_ws = scheme in ("ws", "wss")
    http_scheme = "https" if scheme in ("https", "wss") else "http"
    ws_scheme = "wss" if scheme in ("https", "wss") else "ws"

    http_base_url = urlunsplit((http_scheme, netloc, base_path, "", "")).rstrip("/")
    ws_url = urlunsplit((ws_scheme, netloc, ws_path, clean_query, ""))

    return OpenEnvSpec(
        raw=raw,
        transport_kind="ws" if is_ws else "http",
        ws_url=ws_url,
        http_base_url=http_base_url,
        docker_image=None,
        env_name=env_name,
        split=split,
        is_hf_space=is_hf_space,
    )


# ---------------------------------------------------------------------------
# Docker lifecycle for openenv:docker://<image>
# ---------------------------------------------------------------------------


def check_docker_available(*, timeout_s: float = 10.0) -> str | None:
    """Return ``None`` if Docker CLI and daemon are usable, else a plain-English error."""
    if shutil.which("docker") is None:
        return (
            "docker is not on this computer's PATH. Start Docker Desktop or Docker Engine, "
            "or point openenv: at a remote URL such as openenv:https://<space>.hf.space "
            "or openenv:ws://host:port (no local Docker required)."
        )
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            "docker info timed out — the Docker daemon is not responding. Restart Docker "
            "or point openenv: at a remote openenv:https://<space>.hf.space or openenv:ws:// URL."
        )
    except OSError as exc:
        return (
            f"failed to run docker info ({exc}). Start Docker or use a remote "
            "openenv:https://<space>.hf.space or openenv:ws:// URL."
        )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        first = detail[0] if detail else f"exit code {proc.returncode}"
        return (
            f"the Docker daemon is not running ({first}). Start Docker or point openenv: at a "
            "remote openenv:https://<space>.hf.space or openenv:ws:// URL."
        )
    return None


def _force_remove_container(container_id: str) -> None:
    """Best-effort ``docker rm -f`` for a container owned by this process."""
    if not container_id:
        return
    try:
        subprocess.run(
            ["docker", "rm", "-f", container_id],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - best-effort teardown
        logger.debug("Ignoring docker rm -f error for %s: %s", container_id, exc)
    with _ACTIVE_CONTAINERS_LOCK:
        _ACTIVE_CONTAINERS.discard(container_id)


def _cleanup_all_containers_at_exit() -> None:
    with _ACTIVE_CONTAINERS_LOCK:
        ids = list(_ACTIVE_CONTAINERS)
    for cid in ids:
        _force_remove_container(cid)


atexit.register(_cleanup_all_containers_at_exit)


def _allocate_loopback_port() -> int:
    """Bind an ephemeral port on ``127.0.0.1:0`` and return its assigned port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _LocalDockerContainer:
    """Managed local Docker container for ``openenv:docker://<image>`` targets."""

    def __init__(
        self,
        image: str,
        *,
        container_port: int = _DEFAULT_CONTAINER_PORT,
        env_vars: Mapping[str, str] | None = None,
        startup_timeout_s: float = 60.0,
    ) -> None:
        self.image = image
        self.container_port = container_port
        self.env_vars = dict(env_vars or {})
        self.startup_timeout_s = float(startup_timeout_s)
        self.container_id: str | None = None
        self.host_port: int | None = None
        self._lock = threading.Lock()

    @property
    def http_base_url(self) -> str:
        if self.host_port is None:
            raise OpenEnvError("Docker container has not been started.")
        return f"http://127.0.0.1:{self.host_port}"

    @property
    def ws_url(self) -> str:
        if self.host_port is None:
            raise OpenEnvError("Docker container has not been started.")
        return f"ws://127.0.0.1:{self.host_port}/ws"

    def start(self) -> tuple[str, str]:
        """Start the Docker container, wait for readiness, and return ``(http_base_url, ws_url)``."""
        with self._lock:
            if self.container_id is not None and self.host_port is not None:
                return self.http_base_url, self.ws_url

            problem = check_docker_available()
            if problem is not None:
                _raise_refusal(f"transform.environment: openenv:docker://{self.image}: {problem}")

            host_port = _allocate_loopback_port()
            container_name = f"actuator-openenv-{uuid.uuid4().hex[:12]}"
            run_tag = os.environ.get("ACTUATOR_RUN_ID") or str(os.getpid())
            cmd = [
                "docker",
                "run",
                "-d",
                "--name",
                container_name,
                "--label",
                f"{OPENENV_RUN_LABEL}={run_tag}",
                "-p",
                f"127.0.0.1:{host_port}:{self.container_port}",
            ]
            for key, value in self.env_vars.items():
                cmd.extend(["-e", f"{key}={value}"])
            cmd.append(self.image)

            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                stderr = (exc.stderr or exc.stdout or "").strip()
                _raise_refusal(
                    f"transform.environment: failed to start Docker image {self.image!r} "
                    f"(exit {exc.returncode}): {stderr or 'unknown docker error'}."
                )
            except subprocess.TimeoutExpired:
                _force_remove_container(container_name)
                _raise_refusal(
                    f"transform.environment: timed out starting Docker image {self.image!r}. "
                    "Pull the image first with `docker pull` and run again."
                )

            cid = proc.stdout.strip()
            if not cid:
                _raise_refusal(
                    f"transform.environment: docker run for {self.image!r} returned no container id."
                )

            self.container_id = cid
            self.host_port = host_port
            with _ACTIVE_CONTAINERS_LOCK:
                _ACTIVE_CONTAINERS.add(cid)

            try:
                self._wait_for_ready()
            except Exception:
                self.stop()
                raise

            return self.http_base_url, self.ws_url

    def _is_running(self) -> bool:
        if not self.container_id:
            return False
        try:
            proc = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", self.container_id],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return proc.returncode == 0 and proc.stdout.strip().lower() == "true"
        except Exception:  # noqa: BLE001
            return False

    def _tail_logs(self) -> str:
        if not self.container_id:
            return ""
        try:
            proc = subprocess.run(
                ["docker", "logs", "--tail", "30", self.container_id],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        except Exception:  # noqa: BLE001
            return ""

    def _wait_for_ready(self) -> None:
        httpx = _import_httpx()
        ws_sync = _import_websockets()
        deadline = time.monotonic() + self.startup_timeout_s
        health_url = f"{self.http_base_url}/health"
        sleep_s = 0.25

        with httpx.Client(trust_env=False, timeout=2.0) as client:
            while time.monotonic() < deadline:
                if not self._is_running():
                    logs = self._tail_logs()
                    suffix = f" Logs:\n{logs}" if logs else ""
                    _raise_refusal(
                        f"transform.environment: Docker container for {self.image!r} exited before "
                        f"becoming ready.{suffix}"
                    )
                try:
                    resp = client.get(health_url)
                    if resp.status_code == 200:
                        return
                    if resp.status_code in (404, 405):
                        # Custom WS-only OpenEnv server without /health: probe /ws directly.
                        try:
                            with ws_sync.connect(
                                self.ws_url, open_timeout=2.0, close_timeout=1.0, proxy=None
                            ):
                                return
                        except Exception:  # noqa: BLE001
                            pass
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(min(sleep_s, max(0.05, deadline - time.monotonic())))
                sleep_s = min(0.5, sleep_s * 1.25)

        logs = self._tail_logs()
        suffix = f" Logs:\n{logs}" if logs else ""
        _raise_refusal(
            f"transform.environment: Docker container for {self.image!r} did not become ready at "
            f"{self.http_base_url} within {self.startup_timeout_s:.0f}s.{suffix}"
        )

    def stop(self) -> None:
        """Stop and forcibly remove the container (idempotent)."""
        cid = self.container_id
        self.container_id = None
        self.host_port = None
        if cid:
            _force_remove_container(cid)


# ---------------------------------------------------------------------------
# Native OpenEnv Transport (WS /ws + HTTP /mcp + 6 REST Task API routes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenEnvStepResult:
    """Normalized result of an OpenEnv ``reset`` or ``step`` WebSocket exchange."""

    observation: dict[str, Any]
    reward: float | None = None
    done: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _parse_observation_envelope(payload: Any) -> OpenEnvStepResult:
    """Parse an OpenEnv observation payload into :class:`OpenEnvStepResult`."""
    if not isinstance(payload, Mapping):
        raise OpenEnvProtocolError(
            f"Expected JSON object in OpenEnv observation payload, got {type(payload).__name__}"
        )
    raw_obs = payload.get("observation")
    if isinstance(raw_obs, Mapping):
        obs = dict(raw_obs)
    elif raw_obs is None:
        obs = {
            k: v
            for k, v in payload.items()
            if k not in ("reward", "done", "metadata")
        }
    else:
        obs = {"content": raw_obs}

    raw_reward = payload.get("reward")
    if raw_reward is None:
        raw_reward = obs.get("reward")
    reward: float | None
    if raw_reward is None:
        reward = None
    elif isinstance(raw_reward, bool):
        reward = 1.0 if raw_reward else 0.0
    elif isinstance(raw_reward, (int, float)):
        reward = float(raw_reward)
    else:
        try:
            reward = float(raw_reward)
        except (TypeError, ValueError) as exc:
            raise OpenEnvProtocolError(f"Non-numeric reward from OpenEnv server: {raw_reward!r}") from exc

    done = bool(payload.get("done", obs.get("done", False)))
    meta_raw = payload.get("metadata")
    if not isinstance(meta_raw, Mapping):
        meta_raw = obs.get("metadata") if isinstance(obs.get("metadata"), Mapping) else {}
    return OpenEnvStepResult(
        observation=obs,
        reward=reward,
        done=done,
        metadata=dict(meta_raw),
    )


class OpenEnvTransport:
    """Lightweight synchronous OpenEnv wire client.

    Speaks:
    - WebSocket ``/ws`` (4 JSON frames: ``reset``, ``step``, ``state``, ``close``)
    - HTTP ``/mcp`` JSON-RPC 2.0 (``tools/list``, ``tools/call``, plus optional session lifecycle)
    - REST Task API (``/list_environments``, ``/{env}/splits``, ``/{env}/tasks``,
      ``/{env}/num_tasks``, ``/{env}/task``, ``/{env}/task_range``)
    - Info endpoints (``/health``, ``/metadata``, ``/schema``)
    """

    def __init__(
        self,
        spec: str | OpenEnvSpec,
        *,
        connect_timeout_s: float = 10.0,
        message_timeout_s: float = 60.0,
        connect_retries: int = 3,
        startup_timeout_s: float = 60.0,
        max_ws_message_bytes: int = _DEFAULT_MAX_WS_BYTES,
        headers: Mapping[str, str] | None = None,
        docker_env_vars: Mapping[str, str] | None = None,
        _shared_container: _LocalDockerContainer | None = None,
    ) -> None:
        self.spec = parse_openenv_spec(spec) if isinstance(spec, str) else spec
        self.connect_timeout_s = float(connect_timeout_s)
        self.message_timeout_s = float(message_timeout_s)
        self.connect_retries = max(1, int(connect_retries))
        self.startup_timeout_s = float(startup_timeout_s)
        self.max_ws_message_bytes = int(max_ws_message_bytes)
        self._docker_env_vars = dict(docker_env_vars or {})

        merged_headers = dict(headers or {})
        if (
            self.spec.is_hf_space
            and "Authorization" not in merged_headers
            and "authorization" not in {k.lower() for k in merged_headers}
        ):
            hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if hf_token:
                merged_headers["Authorization"] = f"Bearer {hf_token}"
        self._headers = merged_headers

        self._container: _LocalDockerContainer | None = _shared_container
        self._owns_container: bool = _shared_container is None
        self._http_base_url: str | None = self.spec.http_base_url
        self._ws_url: str | None = self.spec.ws_url
        if _shared_container is not None and _shared_container.host_port is not None:
            self._http_base_url = _shared_container.http_base_url
            self._ws_url = _shared_container.ws_url

        self._ws: Any = None
        self._episode_active: bool = False
        self._episode_lost: bool = False
        self._http_client: Any = None
        self._mcp_session_id: str | None = None
        self._jsonrpc_id: int = 0
        self._cached_env_name: str | None = self.spec.env_name
        self._cached_enumerable: bool | None = None
        self._closed: bool = False

    @property
    def http_base_url(self) -> str:
        self._ensure_endpoints()
        assert self._http_base_url is not None
        return self._http_base_url

    @property
    def ws_url(self) -> str:
        self._ensure_endpoints()
        assert self._ws_url is not None
        return self._ws_url

    def _ensure_endpoints(self) -> None:
        if self._http_base_url is not None and self._ws_url is not None:
            return
        if self.spec.transport_kind != "docker" or not self.spec.docker_image:
            raise OpenEnvError(f"OpenEnvSpec has no endpoints: {self.spec.raw!r}")
        if self._container is None:
            self._container = _LocalDockerContainer(
                self.spec.docker_image,
                container_port=self.spec.container_port,
                env_vars=self._docker_env_vars,
                startup_timeout_s=self.startup_timeout_s,
            )
            self._owns_container = True
        self._http_base_url, self._ws_url = self._container.start()

    def clone_session(self) -> OpenEnvTransport:
        """Create a fresh transport sharing the same endpoint/container with its own WS socket."""
        self._ensure_endpoints()
        cloned_spec = (
            self.spec
            if self.spec.transport_kind != "docker"
            else OpenEnvSpec(
                raw=self.spec.raw,
                transport_kind="http",
                ws_url=self._ws_url,
                http_base_url=self._http_base_url,
                docker_image=self.spec.docker_image,
                container_port=self.spec.container_port,
                env_name=self._cached_env_name or self.spec.env_name,
                split=self.spec.split,
                is_hf_space=self.spec.is_hf_space,
            )
        )
        return OpenEnvTransport(
            cloned_spec,
            connect_timeout_s=self.connect_timeout_s,
            message_timeout_s=self.message_timeout_s,
            connect_retries=self.connect_retries,
            startup_timeout_s=self.startup_timeout_s,
            max_ws_message_bytes=self.max_ws_message_bytes,
            headers=self._headers,
            _shared_container=self._container,
        )

    # -- HTTP helper --------------------------------------------------------

    def _http(self) -> Any:
        if self._http_client is None:
            httpx = _import_httpx()
            hostname = urlsplit(self.http_base_url).hostname
            self._http_client = httpx.Client(
                headers=self._headers,
                timeout=self.message_timeout_s,
                trust_env=not _is_loopback_host(hostname),
            )
        return self._http_client

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        allow_404: bool = False,
        timeout_s: float | None = None,
    ) -> Any:
        url = f"{self.http_base_url}{path}"
        client = self._http()
        last_exc: Exception | None = None
        for attempt in range(self.connect_retries):
            try:
                resp = client.request(
                    method,
                    url,
                    json=json_body,
                    timeout=timeout_s if timeout_s is not None else self.message_timeout_s,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 < self.connect_retries:
                    time.sleep(0.25 * (2**attempt))
                    continue
                if not _was_reached(self.http_base_url):
                    raise _unreachable(self._where(), exc) from exc
                raise OpenEnvError(f"HTTP {method} {url} failed: {exc}") from exc

            _mark_reached(self.http_base_url)
            if allow_404 and resp.status_code in (404, 405, 501):
                return None
            if resp.status_code >= 400:
                body_preview = resp.text.strip()[:300]
                raise OpenEnvProtocolError(
                    f"HTTP {method} {url} returned {resp.status_code}: {body_preview}"
                )
            try:
                return resp.json()
            except ValueError as exc:
                raise OpenEnvProtocolError(
                    f"HTTP {method} {url} returned invalid JSON: {resp.text[:200]!r}"
                ) from exc
        raise OpenEnvError(f"HTTP {method} {url} failed: {last_exc}")

    # -- WebSocket /ws (4 OpenEnv JSON frames) ------------------------------

    def connect(self, *, session_id: str | None = None) -> OpenEnvTransport:
        """Open a persistent WebSocket connection to ``/ws`` with bounded setup retries."""
        if self._ws is not None:
            return self
        ws_sync = _import_websockets()
        target_ws_url = self.ws_url
        if session_id:
            parts = urlsplit(target_ws_url)
            query = dict(parse_qsl(parts.query, keep_blank_values=True))
            query["session_id"] = session_id
            target_ws_url = urlunsplit(parts._replace(query=urlencode(query)))

        hostname = urlsplit(target_ws_url).hostname
        connect_kwargs: dict[str, Any] = {
            "open_timeout": self.connect_timeout_s,
            "close_timeout": 5.0,
            "max_size": self.max_ws_message_bytes,
            "ping_interval": 20.0,
            "ping_timeout": 20.0,
        }
        if self._headers:
            connect_kwargs["additional_headers"] = self._headers
        if _is_loopback_host(hostname):
            connect_kwargs["proxy"] = None

        last_exc: Exception | None = None
        for attempt in range(self.connect_retries):
            try:
                self._ws = ws_sync.connect(target_ws_url, **connect_kwargs)
                _mark_reached(self.http_base_url)
                return self
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt + 1 < self.connect_retries:
                    time.sleep(0.25 * (2**attempt))
                    continue
        if isinstance(last_exc, OSError) and not _was_reached(self.http_base_url):
            raise _unreachable(self._where(), last_exc) from last_exc
        raise OpenEnvError(f"Failed to connect WebSocket {target_ws_url}: {last_exc}") from last_exc

    def _where(self) -> str:
        """The address as the person wrote it (without ``openenv:``), for plain messages."""
        raw = self.spec.raw
        return raw[len(OPENENV) :] if raw.startswith(OPENENV) else raw

    def _drop_ws_quietly(self) -> None:
        ws = self._ws
        self._ws = None
        self._episode_active = False
        self._episode_lost = True
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.close()

    def _ws_exchange(self, frame: Mapping[str, Any], *, require_episode: bool) -> dict[str, Any]:
        if require_episode and (self._episode_lost or (self._ws is None and self._episode_active)):
            raise OpenEnvSessionLostError(
                f"Lost WebSocket session to {self._ws_url} mid-episode; call reset() to start a new episode."
            )
        if self._ws is None:
            self.connect()
        assert self._ws is not None
        from websockets.exceptions import ConnectionClosed

        try:
            try:
                self._ws.send(json.dumps(frame))
            except ConnectionClosed:
                # A server that refuses the session (full, for one) sends its error frame and
                # closes at once; when the close beats this send, the frame is still queued, and
                # recv returns it (else raises). OpenEnv's own client reads it the same way
                # (env_client.py, _send_and_receive).
                pass
            raw = self._ws.recv(timeout=self.message_timeout_s)
        except TimeoutError as exc:
            self._drop_ws_quietly()
            raise TimeoutError(
                f"OpenEnv WebSocket {self._ws_url} timed out after {self.message_timeout_s}s "
                f"waiting for {frame.get('type')!r} reply."
            ) from exc
        except Exception as exc:  # noqa: BLE001
            was_active = self._episode_active
            self._drop_ws_quietly()
            if require_episode and was_active:
                raise OpenEnvSessionLostError(
                    f"WebSocket connection to {self._ws_url} dropped mid-episode: {exc}"
                ) from exc
            raise OpenEnvError(
                f"WebSocket error on {frame.get('type')!r} ({self._ws_url}): {exc}"
            ) from exc

        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._drop_ws_quietly()
            raise OpenEnvProtocolError(
                f"OpenEnv server sent malformed JSON frame: {str(raw)[:200]!r}"
            ) from exc

        if not isinstance(parsed, dict):
            raise OpenEnvProtocolError(
                f"OpenEnv server sent non-object frame: {type(parsed).__name__}"
            )
        if parsed.get("type") == "error":
            err = parsed.get("data") if isinstance(parsed.get("data"), Mapping) else {}
            msg = err.get("message") or str(err) or "Unknown OpenEnv server error"
            code = str(err.get("code") or "UNKNOWN").upper()
            if code == "CAPACITY_REACHED":
                # The server closes the socket after this frame (it never made a session).
                self._drop_ws_quietly()
                active, limit = err.get("active_sessions"), err.get("max_sessions")
                raise OpenEnvCapacityError(
                    f"OpenEnv server error ({code}): {msg}",
                    active=active if isinstance(active, int) else None,
                    limit=limit if isinstance(limit, int) else None,
                )
            raise OpenEnvProtocolError(f"OpenEnv server error ({code}): {msg}")
        return parsed

    def reset(self, **kwargs: Any) -> OpenEnvStepResult:
        """Send WebSocket ``reset`` frame and return the initial :class:`OpenEnvStepResult`."""
        self._episode_active = False
        self._episode_lost = False
        reply = self._ws_exchange({"type": "reset", "data": dict(kwargs)}, require_episode=False)
        if reply.get("type") not in ("observation", None):
            raise OpenEnvProtocolError(
                f"Unexpected WebSocket reply type to reset: {reply.get('type')!r}"
            )
        result = _parse_observation_envelope(reply.get("data", {}))
        self._episode_active = not result.done
        return result

    def step(self, action: Mapping[str, Any]) -> OpenEnvStepResult:
        """Send WebSocket ``step`` frame and return the resulting :class:`OpenEnvStepResult`."""
        reply = self._ws_exchange({"type": "step", "data": dict(action)}, require_episode=True)
        if reply.get("type") not in ("observation", None):
            raise OpenEnvProtocolError(
                f"Unexpected WebSocket reply type to step: {reply.get('type')!r}"
            )
        result = _parse_observation_envelope(reply.get("data", {}))
        if result.done:
            self._episode_active = False
        return result

    def state(self) -> dict[str, Any]:
        """Send WebSocket ``state`` frame and return the server's state dictionary."""
        reply = self._ws_exchange({"type": "state"}, require_episode=True)
        if reply.get("type") not in ("state", None):
            raise OpenEnvProtocolError(
                f"Unexpected WebSocket reply type to state: {reply.get('type')!r}"
            )
        data = reply.get("data", {})
        if not isinstance(data, Mapping):
            raise OpenEnvProtocolError(f"Invalid state payload: {type(data).__name__}")
        return dict(data)

    def close_ws(self) -> None:
        """Gracefully send the WebSocket ``close`` frame and close the socket."""
        ws = self._ws
        self._ws = None
        self._episode_active = False
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.send(json.dumps({"type": "close"}))
            with contextlib.suppress(Exception):
                ws.close()

    # -- HTTP /mcp JSON-RPC 2.0 ---------------------------------------------

    def _mcp_rpc(self, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._jsonrpc_id += 1
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": dict(params or {}),
            "id": self._jsonrpc_id,
        }
        data = self._request_json("POST", "/mcp", json_body=payload)
        if not isinstance(data, Mapping):
            raise OpenEnvProtocolError(f"Invalid JSON-RPC response from /mcp: {data!r}")
        return dict(data)

    def mcp_create_session(self) -> str | None:
        """Open a persistent HTTP MCP session if supported by the server."""
        if self._mcp_session_id is not None:
            return self._mcp_session_id
        data = self._mcp_rpc("openenv/session/create")
        if "error" in data and data["error"] is not None:
            err = data["error"]
            code = err.get("code") if isinstance(err, Mapping) else None
            if code == -32601:  # Method not found -> stateless MCP endpoint
                return None
            msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
            raise OpenEnvProtocolError(f"MCP openenv/session/create failed: {msg}")
        result = data.get("result")
        if isinstance(result, Mapping) and result.get("session_id"):
            self._mcp_session_id = str(result["session_id"])
            return self._mcp_session_id
        return None

    def mcp_list_tools(self) -> list[dict[str, Any]]:
        """Discover MCP tools via HTTP ``POST /mcp`` (``tools/list``)."""
        params: dict[str, Any] = {}
        if self._mcp_session_id:
            params["session_id"] = self._mcp_session_id
        data = self._mcp_rpc("tools/list", params)
        if "error" in data and data["error"] is not None:
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
            raise OpenEnvProtocolError(f"MCP tools/list failed: {msg}")
        result = data.get("result")
        raw_tools = result.get("tools", []) if isinstance(result, Mapping) else []
        if not isinstance(raw_tools, list):
            return []
        normalized: list[dict[str, Any]] = []
        for entry in raw_tools:
            if not isinstance(entry, Mapping):
                continue
            name = str(entry.get("name", "")).strip()
            if not name:
                continue
            schema = entry.get("input_schema")
            if schema is None:
                schema = entry.get("inputSchema")
            normalized.append(
                {
                    "name": name,
                    "description": str(entry.get("description", "")),
                    "input_schema": dict(schema) if isinstance(schema, Mapping) else {
                        "type": "object",
                        "properties": {},
                    },
                }
            )
        return normalized

    def mcp_call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> Any:
        """Invoke an MCP tool via HTTP ``POST /mcp`` (``tools/call``)."""
        params: dict[str, Any] = {"name": name, "arguments": dict(arguments or {})}
        if self._mcp_session_id:
            params["session_id"] = self._mcp_session_id
        data = self._mcp_rpc("tools/call", params)
        if "error" in data and data["error"] is not None:
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
            raise OpenEnvProtocolError(f"MCP tools/call({name!r}) failed: {msg}")
        result = data.get("result")
        if (
            isinstance(result, Mapping)
            and "data" in result
            and not any(k in result for k in ("error", "isError", "is_error", "done", "reward"))
        ):
            return result["data"]
        return result

    def mcp_close_session(self) -> None:
        """Close any server-side HTTP MCP session created by this transport."""
        sid = self._mcp_session_id
        self._mcp_session_id = None
        if sid:
            with contextlib.suppress(Exception):
                self._mcp_rpc("openenv/session/close", {"session_id": sid})

    # -- REST Info & 6 Task API Routes --------------------------------------

    def health(self, *, timeout_s: float = 5.0) -> dict[str, Any] | None:
        """Query ``GET /health``; returns ``None`` if endpoint returns 404."""
        data = self._request_json("GET", "/health", allow_404=True, timeout_s=timeout_s)
        return dict(data) if isinstance(data, Mapping) else None

    def metadata(self, *, timeout_s: float = 5.0) -> dict[str, Any] | None:
        """Query ``GET /metadata``; returns ``None`` if endpoint returns 404."""
        data = self._request_json("GET", "/metadata", allow_404=True, timeout_s=timeout_s)
        return dict(data) if isinstance(data, Mapping) else None

    def schema(self, *, timeout_s: float = 5.0) -> dict[str, Any] | None:
        """Query ``GET /schema``; returns ``None`` if endpoint returns 404."""
        data = self._request_json("GET", "/schema", allow_404=True, timeout_s=timeout_s)
        return dict(data) if isinstance(data, Mapping) else None

    def list_environments(self) -> list[str]:
        """Task API route 1: ``GET /list_environments``."""
        data = self._request_json("GET", "/list_environments", allow_404=True)
        if not isinstance(data, list):
            return []
        envs = [str(item) for item in data if item]
        if envs and self._cached_env_name is None:
            self._cached_env_name = envs[0]
        return envs

    def _resolve_env_name(self, env_name: str | None = None) -> str | None:
        if env_name:
            return env_name
        if self._cached_env_name:
            return self._cached_env_name
        envs = self.list_environments()
        if envs:
            self._cached_env_name = envs[0]
            return self._cached_env_name
        return None

    def list_splits(self, env_name: str | None = None) -> list[dict[str, Any]]:
        """Task API route 2: ``GET /{env_name}/splits``."""
        name = self._resolve_env_name(env_name)
        if not name:
            return []
        data = self._request_json("GET", f"/{quote(name, safe='')}/splits", allow_404=True)
        if not isinstance(data, list):
            return []
        splits: list[dict[str, Any]] = []
        for entry in data:
            if isinstance(entry, Mapping):
                splits.append(dict(entry))
            elif isinstance(entry, str) and entry.strip():
                splits.append({"name": entry.strip()})
        return splits

    def list_tasks(self, split: str, env_name: str | None = None) -> list[dict[str, Any]]:
        """Task API route 3: ``POST /{env_name}/tasks``."""
        name = self._resolve_env_name(env_name)
        if not name:
            return []
        data = self._request_json(
            "POST",
            f"/{quote(name, safe='')}/tasks",
            json_body={"split": split},
            allow_404=True,
        )
        if not isinstance(data, Mapping):
            return []
        tasks = data.get("tasks", [])
        return [dict(item) if isinstance(item, Mapping) else {"prompt": str(item)} for item in tasks]

    def num_tasks(self, split: str, env_name: str | None = None) -> int | None:
        """Task API route 4: ``POST /{env_name}/num_tasks``."""
        name = self._resolve_env_name(env_name)
        if not name:
            return None
        data = self._request_json(
            "POST",
            f"/{quote(name, safe='')}/num_tasks",
            json_body={"split": split},
            allow_404=True,
        )
        if isinstance(data, Mapping) and "num_tasks" in data and data["num_tasks"] is not None:
            return int(data["num_tasks"])
        return None

    def get_task(self, split: str, index: int, env_name: str | None = None) -> dict[str, Any] | None:
        """Task API route 5: ``POST /{env_name}/task``."""
        name = self._resolve_env_name(env_name)
        if not name:
            return None
        data = self._request_json(
            "POST",
            f"/{quote(name, safe='')}/task",
            json_body={"split": split, "index": int(index)},
            allow_404=True,
        )
        if isinstance(data, Mapping) and "task" in data:
            task = data["task"]
            return dict(task) if isinstance(task, Mapping) else {"prompt": str(task)}
        return None

    def get_task_range(
        self,
        split: str,
        start: int | None = None,
        stop: int | None = None,
        env_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Task API route 6: ``POST /{env_name}/task_range``."""
        name = self._resolve_env_name(env_name)
        if not name:
            return []
        payload: dict[str, Any] = {"split": split}
        if start is not None:
            payload["start"] = int(start)
        if stop is not None:
            payload["stop"] = int(stop)
        data = self._request_json(
            "POST",
            f"/{quote(name, safe='')}/task_range",
            json_body=payload,
            allow_404=True,
        )
        if not isinstance(data, Mapping):
            return []
        tasks = data.get("tasks", [])
        return [dict(item) if isinstance(item, Mapping) else {"prompt": str(item)} for item in tasks]

    def has_enumerable_tasks(self, *, refresh: bool = False) -> bool:
        """Return True iff the server exposes an enumerable Task API with at least one split."""
        if not refresh and self._cached_enumerable is not None:
            return self._cached_enumerable
        try:
            splits = self.list_splits()
        except OpenEnvProtocolError:
            self._cached_enumerable = False
            return False
        if not splits:
            self._cached_enumerable = False
            return False
        for split in splits:
            split_name = str(split.get("name") or split.get("split") or "").strip()
            if not split_name:
                continue
            declared = split.get("num_tasks")
            if isinstance(declared, int) and declared > 0:
                self._cached_enumerable = True
                return True
            try:
                count = self.num_tasks(split_name)
            except OpenEnvProtocolError:
                count = None
            if count is not None and count > 0:
                self._cached_enumerable = True
                return True
        self._cached_enumerable = False
        return False

    # -- Cleanup ------------------------------------------------------------

    def close(self) -> None:
        """Close WebSocket, MCP session, HTTP client, and any owned Docker container."""
        if self._closed:
            return
        self._closed = True
        try:
            self.close_ws()
        finally:
            try:
                self.mcp_close_session()
            finally:
                try:
                    if self._http_client is not None:
                        with contextlib.suppress(Exception):
                            self._http_client.close()
                        self._http_client = None
                finally:
                    if self._owns_container and self._container is not None:
                        self._container.stop()

    def __enter__(self) -> OpenEnvTransport:
        self._ensure_endpoints()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Action & observation formatting helpers
# ---------------------------------------------------------------------------


def _format_observation(obs: Mapping[str, Any]) -> str:
    """Render an OpenEnv observation dictionary into clean text for the model."""
    if not obs:
        return ""
    for key in ("prompt", "instruction", "text", "content", "observation", "message", "output", "response"):
        val = obs.get(key)
        if isinstance(val, str) and val.strip():
            # Include stdout/stderr alongside primary output when present (e.g. coding_env).
            extras: list[str] = []
            for extra_key in ("stdout", "stderr", "exit_code", "error"):
                if extra_key != key and obs.get(extra_key) not in (None, ""):
                    extras.append(f"{extra_key}: {obs[extra_key]}")
            return val if not extras else val + "\n" + "\n".join(extras)
    if any(k in obs for k in ("stdout", "stderr", "exit_code")):
        parts: list[str] = []
        if obs.get("stdout"):
            parts.append(str(obs["stdout"]))
        if obs.get("stderr"):
            parts.append(f"[stderr]\n{obs['stderr']}")
        if obs.get("exit_code") is not None:
            parts.append(f"[exit_code: {obs['exit_code']}]")
        return "\n".join(parts).strip()
    clean = {k: v for k, v in obs.items() if k not in ("done", "reward", "metadata")}
    return json.dumps(clean, ensure_ascii=False, sort_keys=True) if clean else ""


def _mcp_tools_to_openai_schema(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert MCP ``tools/list`` entries to OpenAI function-calling schema."""
    out: list[dict[str, Any]] = []
    for tool in tools:
        name = str(tool.get("name", "")).strip()
        if not name:
            continue
        params = tool.get("input_schema") or tool.get("inputSchema") or {
            "type": "object",
            "properties": {},
        }
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(tool.get("description", "")),
                    "parameters": dict(params) if isinstance(params, Mapping) else {
                        "type": "object",
                        "properties": {},
                    },
                },
            }
        )
    return out


def _primary_action_field(action_schema: Mapping[str, Any] | None) -> str | None:
    """Identify the primary string field in an OpenEnv JSON action schema."""
    if not isinstance(action_schema, Mapping):
        return None
    props = action_schema.get("properties")
    if not isinstance(props, Mapping):
        return None
    required = [
        str(k)
        for k in (action_schema.get("required") or [])
        if k in props and k != "metadata"
    ]
    candidates = required or [str(k) for k in props if k != "metadata"]
    preferred = ("code", "command", "message", "action", "text", "query", "input", "answer")
    for name in preferred:
        if name in candidates:
            return name
    if len(candidates) == 1:
        return candidates[0]
    return candidates[0] if candidates else None


def _response_to_action(
    response: str,
    action_schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert an assistant text turn into an OpenEnv ``step`` action payload dict."""
    text = (response or "").strip()

    # 1. Explicit JSON object (raw or fenced ```json).
    json_candidate: str | None = None
    if text.startswith("{") and text.endswith("}"):
        json_candidate = text
    else:
        fenced_json = extract_fenced_block(text, languages=("json",))
        if fenced_json and fenced_json.startswith("{"):
            json_candidate = fenced_json
    if json_candidate is not None:
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(json_candidate)
            if isinstance(parsed, dict) and parsed:
                return parsed

    # 2. Schema-guided field mapping (e.g., `code` -> fenced Python block, `message` -> text).
    field_name = _primary_action_field(action_schema)
    if field_name == "code":
        code = extract_fenced_block(text, languages=("python", "py", "")) or text
        return {"code": code}
    if field_name == "command":
        cmd = extract_fenced_block(text, languages=("bash", "sh", "shell", "")) or text
        return {"command": cmd}
    if field_name:
        return {field_name: text}
    return {"message": text}


def _causes_summary(causes: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in sorted(causes.items()))


# ---------------------------------------------------------------------------
# Unified RolloutEnvironment Adapter
# ---------------------------------------------------------------------------


class OpenEnvAdapter(RolloutEnvironment):
    """Unified :class:`RolloutEnvironment` adapter over any OpenEnv server.

    Supports both:
    - **Enumerable Task API servers** (loads prompts/tasks from ``/{env}/splits`` + ``/{env}/tasks``)
    - **Non-enumerable ``ws://`` servers** (generates fixed-seed episode slots and injects each
      episode's real initial observation via ``reset()``'s ``initial_messages``)

    Follows Actuator's failure resilience contract: server disconnects, protocol errors, or
    timeouts mark the episode unscorable (``math.nan``) and track per-cause counts — never
    silently turning a crashed episode into ``0.0``. An episode on a healthy server in which the
    model called none of the tools offered failed its task and scores ``0.0``, as TRL's OpenEnv
    examples score it.
    """

    multi_turn = True

    def __init__(
        self,
        spec: str | OpenEnvSpec,
        *,
        transport: OpenEnvTransport | None = None,
        max_turns: int = 8,
        max_tasks: int | None = None,
        num_episodes: int = 64,
        seed: int = 42,
        split: str | None = None,
        use_http_mcp: bool = False,
        connect_timeout_s: float = 10.0,
        message_timeout_s: float = 60.0,
        headers: Mapping[str, str] | None = None,
        docker_env_vars: Mapping[str, str] | None = None,
    ) -> None:
        self.spec = parse_openenv_spec(spec) if isinstance(spec, str) else spec
        self.transport = transport or OpenEnvTransport(
            self.spec,
            connect_timeout_s=connect_timeout_s,
            message_timeout_s=message_timeout_s,
            headers=headers,
            docker_env_vars=docker_env_vars,
        )
        self.name = self.spec.display_name
        self.description = f"OpenEnv environment ({self.spec.raw})"
        self.max_turns = max(1, int(max_turns))
        self._max_tasks = max_tasks
        self._num_episodes = max(1, int(num_episodes))
        self._base_seed = int(seed)
        self._split = split or self.spec.split
        self._use_http_mcp = bool(use_http_mcp)

        self._action_schema: dict[str, Any] | None = None
        self._mcp_tools: list[dict[str, Any]] = []
        self._mcp_tool_names: set[str] = set()
        self._probed: bool = False
        self._cached_tasks: list[EnvironmentTask] | None = None
        self.tools_schema: list[dict[str, Any]] = []

        self.task_answers: int = 0
        self.task_causes: Counter[str] = Counter()

    def _probe_server_once(self) -> None:
        """Lazily fetch metadata, action schema, and MCP tools on first runtime use."""
        if self._probed:
            return
        self._probed = True
        with contextlib.suppress(OpenEnvError):
            meta = self.transport.metadata(timeout_s=5.0)
            if meta:
                if meta.get("name"):
                    self.name = str(meta["name"])
                if meta.get("description"):
                    self.description = str(meta["description"])

        with contextlib.suppress(OpenEnvError):
            schema = self.transport.schema(timeout_s=5.0)
            if schema and isinstance(schema.get("action"), Mapping):
                self._action_schema = dict(schema["action"])

        with contextlib.suppress(OpenEnvError):
            tools = self.transport.mcp_list_tools()
            if tools:
                self._mcp_tools = tools
                self._mcp_tool_names = {t["name"] for t in tools}
                self.tools_schema = _mcp_tools_to_openai_schema(tools)

    def has_enumerable_tasks(self, *, refresh: bool = False) -> bool:
        """Return True when the OpenEnv server exposes enumerable tasks via its REST Task API."""
        return self.transport.has_enumerable_tasks(refresh=refresh)

    def list_splits(self) -> list[dict[str, Any]]:
        """List splits advertised by the OpenEnv Task API (empty if non-enumerable)."""
        return self.transport.list_splits()

    def check_health(self) -> dict[str, Any]:
        """Verify HTTP health, WebSocket ``/ws`` handshake, MCP tools, and Task API status."""
        result: dict[str, Any] = {
            "ok": False,
            "spec": self.spec.raw,
            "transport_kind": self.spec.transport_kind,
            "http_ok": False,
            "ws_ok": False,
            "env_name": self.name,
            "enumerable_tasks": False,
            "splits": [],
            "mcp_tools": [],
            "action_schema": None,
            "error": None,
        }
        try:
            health = self.transport.health(timeout_s=5.0)
            result["http_ok"] = health is not None and str(health.get("status", "healthy")).lower() == "healthy"
            meta = self.transport.metadata(timeout_s=5.0)
            if meta and meta.get("name"):
                result["env_name"] = str(meta["name"])
            schema = self.transport.schema(timeout_s=5.0)
            if schema and isinstance(schema.get("action"), Mapping):
                result["action_schema"] = dict(schema["action"])

            # Verify live WebSocket /ws connectivity using a short-lived probe session.
            probe = self.transport.clone_session()
            try:
                probe.connect()
                result["ws_ok"] = True
            finally:
                probe.close()

            with contextlib.suppress(OpenEnvError):
                tools = self.transport.mcp_list_tools()
                result["mcp_tools"] = [t["name"] for t in tools]

            enumerable = self.transport.has_enumerable_tasks(refresh=True)
            result["enumerable_tasks"] = enumerable
            if enumerable:
                result["splits"] = self.transport.list_splits()

            result["ok"] = bool(result["ws_ok"])
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["ok"] = False
        return result

    def _select_split(self, splits: Sequence[Mapping[str, Any]]) -> str | None:
        names = [
            str(s.get("name") or s.get("split") or "").strip()
            for s in splits
            if (s.get("name") or s.get("split"))
        ]
        if not names:
            return None
        if self._split and self._split in names:
            return self._split
        if "train" in names:
            return "train"
        return names[0]

    def tasks(self) -> list[EnvironmentTask]:
        """Return tasks from the REST Task API, or fixed-seed episode slots if non-enumerable."""
        if self._cached_tasks is not None:
            return list(self._cached_tasks)

        self._probe_server_once()
        out: list[EnvironmentTask] = []

        if self.has_enumerable_tasks():
            splits = self.list_splits()
            split_name = self._select_split(splits)
            if split_name:
                if self._max_tasks is not None:
                    raw_tasks = self.transport.get_task_range(split_name, 0, self._max_tasks)
                    if not raw_tasks:
                        raw_tasks = self.transport.list_tasks(split_name)[: self._max_tasks]
                else:
                    raw_tasks = self.transport.list_tasks(split_name)

                for idx, item in enumerate(raw_tasks):
                    # A task spec is often a positional stub ({"id", "index", "split"}): OpenEnv's
                    # Task API is discovery only and reset(split=, index=) loads the row, so the
                    # episode's real prompt is reset's observation (OpenEnv docs, task-api.md).
                    prompt = (
                        item.get("prompt")
                        or item.get("instruction")
                        or item.get("question")
                        or ""
                    )
                    answer = item.get("answer") if "answer" in item else item.get("solution")
                    task_id = str(item.get("task_id") or item.get("id") or f"{split_name}_{idx}")
                    sys_prompt = item.get("system_prompt")
                    declared_index = item.get("index")
                    index = (
                        int(declared_index)
                        if isinstance(declared_index, int) and not isinstance(declared_index, bool)
                        else idx
                    )
                    meta = {
                        k: v
                        for k, v in item.items()
                        if k not in ("prompt", "instruction", "question", "answer", "system_prompt")
                    }
                    meta["openenv_split"] = split_name
                    meta["openenv_task_index"] = index
                    meta["openenv_enumerable"] = True
                    out.append(
                        EnvironmentTask(
                            task_id=task_id,
                            prompt=prompt if isinstance(prompt, (str, list)) else str(prompt),
                            answer=answer,
                            metadata=meta,
                            system_prompt=str(sys_prompt) if sys_prompt else None,
                        )
                    )

        if not out:
            # Non-enumerable ws:// server: deterministic fixed-seed episode slots.
            # Real per-episode initial observations are injected on reset() via initial_messages.
            count = min(self._max_tasks, self._num_episodes) if self._max_tasks else self._num_episodes
            base_prompt = (
                f"{self.description}\n{_DEFAULT_EPISODE_PROMPT}"
                if self.description
                else _DEFAULT_EPISODE_PROMPT
            )
            for idx in range(count):
                ep_seed = self._base_seed + idx
                out.append(
                    EnvironmentTask(
                        task_id=f"episode_{idx}",
                        prompt=base_prompt,
                        metadata={
                            "seed": ep_seed,
                            "episode_index": idx,
                            "openenv_enumerable": False,
                        },
                    )
                )

        self._cached_tasks = out
        return list(out)

    def _record_failure(self, state: dict[str, Any], exc: Exception, *, stage: str) -> None:
        state["failure"] = exc
        cause = type(exc).__name__
        self.task_causes[cause] += 1
        first_line = str(exc).splitlines()[0] if str(exc) else ""
        logger.warning(
            "OpenEnv environment %s failed during %s (%s: %s); rollout marked unscorable (NaN).",
            self.name,
            stage,
            cause,
            first_line,
        )

    def _build_reset_kwargs(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        """The ``reset`` frame's data: ``split`` and ``index`` together for a task the Task API
        listed, as OpenEnv selects one (``env.reset(split="test", index=12)``, task-api.md; its
        imported environments refuse one without the other, ``ors_environment.py.tpl``), else
        the episode's ``seed``. The server passes on only the keys its ``reset`` accepts
        (``HTTPEnvServer._get_valid_kwargs``)."""
        meta = task.metadata if isinstance(task, EnvironmentTask) else dict(task)
        kwargs: dict[str, Any] = {}
        if "seed" in meta and meta["seed"] is not None:
            kwargs["seed"] = int(meta["seed"])
        if "episode_id" in meta and meta["episode_id"]:
            kwargs["episode_id"] = str(meta["episode_id"])
        split, index = meta.get("openenv_split"), meta.get("openenv_task_index")
        if meta.get("openenv_enumerable") and split is not None and index is not None:
            kwargs["split"] = str(split)
            kwargs["index"] = int(index)
        return kwargs

    _CAPACITY_WAIT_S = 10.0
    """How long a new episode waits for a session the server is still releasing: OpenEnv closes a
    finished episode's session asynchronously (TRL's OpenEnv guide, "Long runs against a Space")."""

    def _reset_session(self, session: OpenEnvTransport, reset_kwargs: Mapping[str, Any]) -> Any:
        """``session.reset(**reset_kwargs)``, waiting briefly while the server is full, then
        refusing the run in plain words: a full server would otherwise leave every episode past
        its limit unscored for the whole run."""
        deadline = time.monotonic() + self._CAPACITY_WAIT_S
        delay = 0.2
        while True:
            try:
                return session.reset(**reset_kwargs)
            except OpenEnvCapacityError as exc:
                if time.monotonic() + delay < deadline:
                    time.sleep(delay)
                    delay = min(delay * 2, 2.0)
                    continue
                limit = (
                    f"at most {exc.limit} episode{'' if exc.limit == 1 else 's'}"
                    if exc.limit
                    else "a limited number of episodes"
                )
                from actuator.recipes.pipeline import FlowError

                raise FlowError(
                    f"The environment server at {session._where()} is full: it plays {limit} at "
                    f"once, and this run plays more at the same time (every answer of a training "
                    f"step is one episode). Start the server with MAX_CONCURRENT_ENVS set to at "
                    f"least the number of answers one training step writes, plus a few for "
                    f"sessions still closing, or lower per_device_train_batch_size or "
                    f"gradient_accumulation_steps. Nothing more was trained.",
                    code="refused",
                ) from exc

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        """Start a fresh isolated WebSocket episode session and run ``reset``."""
        self._probe_server_once()
        session = self.transport.clone_session()
        state: dict[str, Any] = {
            "session": session,
            "task": task,
            "turns": 0,
            "tool_calls": 0,  # the model's calls that reached the server (step)
            "done": False,
            "last_observation": {},
            "last_reward": None,
            "cumulative_reward": 0.0,
            "failure": None,
            "initial_messages": None,
        }
        try:
            if self._use_http_mcp:
                sid = session.mcp_create_session()
                if sid:
                    session.connect(session_id=sid)
            reset_kwargs = self._build_reset_kwargs(task)
            res = self._reset_session(session, reset_kwargs)
        except ActuatorRefusal:
            session.close()
            raise
        except Exception as exc:  # noqa: BLE001
            self._record_failure(state, exc, stage="reset")
            session.close()
            state["session"] = None
            state["done"] = True
            return state

        state["last_observation"] = res.observation
        state["done"] = bool(res.done)
        if res.reward is not None:
            state["last_reward"] = float(res.reward)
            state["cumulative_reward"] += float(res.reward)

        obs_text = _format_observation(res.observation)
        base_messages = (
            task.to_messages()
            if isinstance(task, EnvironmentTask)
            else (
                list(task["prompt"])
                if isinstance(task.get("prompt"), list)
                else (
                    [{"role": "user", "content": str(task.get("prompt", ""))}]
                    if task.get("prompt")
                    else []
                )
            )
        )
        if obs_text:
            is_enumerable = (
                bool(task.metadata.get("openenv_enumerable"))
                if isinstance(task, EnvironmentTask)
                else bool(task.get("openenv_enumerable"))
            )
            if not is_enumerable or not base_messages:
                sys_msgs = [m for m in base_messages if m.get("role") == "system"]
                state["initial_messages"] = [*sys_msgs, {"role": "user", "content": obs_text}]
            else:
                last_content = str(base_messages[-1].get("content", "")).strip()
                if obs_text.strip() not in last_content:
                    combined = list(base_messages)
                    combined[-1] = {
                        **combined[-1],
                        "content": f"{last_content}\n\n{obs_text}".strip(),
                    }
                    state["initial_messages"] = combined
                else:
                    state["initial_messages"] = base_messages
        elif base_messages:
            state["initial_messages"] = base_messages

        return state

    def _finalize_reward(self, state: dict[str, Any], step_reward: float | None) -> float:
        """The episode's reward: the last one the server sent, else its ``state``'s, else NaN.

        A server that never sent a reward did not score the episode (OpenEnv's ``reward`` is
        ``None`` until it does; TRL's harness reads ``None`` as unscored), so it is unscored,
        never a 0 that would count as a wrong answer in the group's baseline."""
        if state.get("failure") is not None:
            return math.nan
        if step_reward is not None:
            return float(step_reward)
        if state.get("last_reward") is not None:
            return float(state["last_reward"])
        session: OpenEnvTransport | None = state.get("session")
        if session is not None:
            with contextlib.suppress(Exception):
                srv_state = session.state()
                if "reward" in srv_state and srv_state["reward"] is not None:
                    return float(srv_state["reward"])
        self.task_causes["NoReward"] += 1
        return math.nan

    def step(
        self,
        state: dict[str, Any],
        response: str,
        tool_calls: Sequence[ToolCall] | None = None,
    ) -> StepResult:
        """Advance the OpenEnv episode by one model turn (tool call or direct action)."""
        state["turns"] += 1
        if state.get("failure") is not None:
            return StepResult(observation="", reward=math.nan, done=True)

        session: OpenEnvTransport | None = state.get("session")
        if session is None:
            err = OpenEnvSessionLostError("OpenEnv episode session is closed.")
            self._record_failure(state, err, stage="step")
            return StepResult(observation="", reward=math.nan, done=True)

        if state.get("done"):
            return StepResult(
                observation="",
                reward=self._finalize_reward(state, None),
                done=True,
            )

        calls = list(tool_calls) if tool_calls else parse_tool_calls(response)
        if not calls and (self._mcp_tool_names or self._use_http_mcp):
            # A turn that calls none of the server's tools ends the episode, as TRL's tool loop
            # ends it (a tool server takes no plain text). An episode that never called one
            # failed its task: 0.0, as TRL's OpenEnv examples score it (their environment's
            # reward is 0.0 from reset until a tool call sets it); one that did is scored as
            # the server scored it (_finalize_reward). NaN stays for a server that failed.
            state["done"] = True
            return StepResult(
                observation="",
                reward=self._finalize_reward(state, None) if state["tool_calls"] else 0.0,
                done=True,
                info={"turns": state["turns"]},
            )
        state["tool_calls"] += 1
        try:
            if calls and (self._mcp_tool_names or self._use_http_mcp):
                results: list[ToolResult] = []
                last_step: OpenEnvStepResult | None = None
                http_step_reward: float | None = None
                for call in calls:
                    if self._use_http_mcp:
                        out = session.mcp_call_tool(call.name, call.arguments)
                        if isinstance(out, Mapping):
                            raw_reward = out.get("reward")
                            if raw_reward is not None:
                                reward_val = (
                                    1.0
                                    if raw_reward is True
                                    else (0.0 if raw_reward is False else float(raw_reward))
                                )
                                http_step_reward = reward_val
                                state["last_reward"] = reward_val
                                state["cumulative_reward"] += reward_val
                            done_flag = bool(out.get("done", False))
                            err_info = out.get("error")
                            is_err_flag = bool(out.get("isError") or out.get("is_error"))
                            if err_info or is_err_flag:
                                if isinstance(err_info, Mapping):
                                    err_msg = str(err_info.get("message", err_info))
                                elif err_info:
                                    err_msg = str(err_info)
                                else:
                                    err_msg = json.dumps(out, ensure_ascii=False)
                                results.append(
                                    ToolResult(
                                        call_id=call.call_id,
                                        name=call.name,
                                        content=f"Error: {err_msg}",
                                        is_error=True,
                                    )
                                )
                            else:
                                raw_res = out.get("result", out)
                                if isinstance(raw_res, Mapping) and "data" in raw_res:
                                    raw_res = raw_res["data"]
                                content = (
                                    raw_res
                                    if isinstance(raw_res, str)
                                    else json.dumps(raw_res, ensure_ascii=False)
                                )
                                results.append(
                                    ToolResult(
                                        call_id=call.call_id, name=call.name, content=content
                                    )
                                )
                            if done_flag:
                                state["done"] = True
                                break
                        else:
                            content = (
                                out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                            )
                            results.append(
                                ToolResult(call_id=call.call_id, name=call.name, content=content)
                            )
                    else:
                        last_step = session.step(
                            {
                                "type": "call_tool",
                                "tool_name": call.name,
                                "arguments": dict(call.arguments),
                            }
                        )
                        obs_payload = last_step.observation
                        err_info = obs_payload.get("error")
                        if err_info:
                            err_msg = (
                                err_info.get("message", str(err_info))
                                if isinstance(err_info, Mapping)
                                else str(err_info)
                            )
                            results.append(
                                ToolResult(
                                    call_id=call.call_id,
                                    name=call.name,
                                    content=f"Error: {err_msg}",
                                    is_error=True,
                                )
                            )
                        else:
                            raw_res = obs_payload.get("result", obs_payload)
                            if isinstance(raw_res, Mapping) and "data" in raw_res:
                                raw_res = raw_res["data"]
                            content = (
                                raw_res
                                if isinstance(raw_res, str)
                                else json.dumps(raw_res, ensure_ascii=False)
                            )
                            results.append(
                                ToolResult(call_id=call.call_id, name=call.name, content=content)
                            )
                        if last_step.reward is not None:
                            state["last_reward"] = float(last_step.reward)
                            state["cumulative_reward"] += float(last_step.reward)
                        if last_step.done:
                            state["done"] = True
                            break

                obs_text = "\n".join(
                    f'<tool_response name="{r.name}">{r.content}</tool_response>' for r in results
                )
                reached_limit = state["turns"] >= self.max_turns
                is_done = bool(state["done"] or reached_limit)
                step_reward = last_step.reward if last_step else http_step_reward
                final_reward = (
                    self._finalize_reward(state, step_reward)
                    if is_done
                    else (math.nan if step_reward is None else float(step_reward))
                )
                return StepResult(
                    observation=obs_text,
                    reward=final_reward,
                    done=is_done,
                    tool_results=results,
                    info={"turns": state["turns"]},
                )

            # Standard action-based OpenEnv step (or single-tool `step`/`act` call).
            if calls and len(calls) == 1 and calls[0].name in ("step", "act"):
                raw_args = dict(calls[0].arguments)
                schema_props = (
                    self._action_schema.get("properties")
                    if isinstance(self._action_schema, Mapping)
                    else None
                )
                expects_other_field = (
                    isinstance(schema_props, Mapping)
                    and bool(schema_props)
                    and "action" not in schema_props
                )
                if (
                    calls[0].name == "act"
                    and list(raw_args.keys()) == ["action"]
                    and isinstance(raw_args["action"], str)
                    and expects_other_field
                ):
                    action_payload = _response_to_action(raw_args["action"], self._action_schema)
                else:
                    action_payload = raw_args
            else:
                action_payload = _response_to_action(response, self._action_schema)

            step_res = session.step(action_payload)
        except Exception as exc:  # noqa: BLE001
            self._record_failure(state, exc, stage="step")
            return StepResult(
                observation="",
                reward=math.nan,
                done=True,
                info={"error": str(exc), "turns": state["turns"]},
            )

        state["last_observation"] = step_res.observation
        if step_res.reward is not None:
            state["last_reward"] = float(step_res.reward)
            state["cumulative_reward"] += float(step_res.reward)
        state["done"] = bool(step_res.done)

        obs_text = _format_observation(step_res.observation)
        reached_limit = state["turns"] >= self.max_turns
        is_done = bool(step_res.done or reached_limit)
        reward = (
            self._finalize_reward(state, step_res.reward)
            if is_done
            else (math.nan if step_res.reward is None else float(step_res.reward))
        )
        return StepResult(
            observation=obs_text,
            reward=reward,
            done=is_done,
            info={"turns": state["turns"], "metadata": step_res.metadata},
        )

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        """Return the episode's reward, or ``math.nan`` if the environment failed."""
        if not isinstance(state, dict):
            return math.nan
        if state.get("failure") is not None:
            return math.nan
        if state.get("turns", 0) == 0 and not state.get("done"):
            res = self.step(state, completion_text(completion))
            return float(res.reward)
        return self._finalize_reward(state, None)

    def close_episode(self, state: Any) -> None:
        """Close the episode's WebSocket session without stopping a shared container."""
        if isinstance(state, dict):
            session = state.pop("session", None)
            if isinstance(session, OpenEnvTransport):
                session.close()

    def close(self) -> None:
        """Close the shared transport and stop any Docker container owned by this adapter."""
        self.transport.close()

    def __enter__(self) -> OpenEnvAdapter:
        self.transport.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def reward_func(self) -> Callable[..., list[float]]:
        """TRL-compatible reward callable with step-1 all-failure refusal and cause accounting."""
        adapter = self

        def reward(
            completions: list[Any],
            prompts: list[Any] | None = None,
            environments: Sequence[Any] | None = None,
            **columns: Any,
        ) -> list[float]:
            first_batch = adapter.task_answers == 0
            before_causes = Counter(adapter.task_causes)
            values: list[float] = []

            if environments is not None:
                for idx, env_inst in enumerate(environments):
                    comp = completions[idx] if idx < len(completions) else ""
                    getter = getattr(env_inst, "_score_episode", None)
                    val = float(getter(comp)) if callable(getter) else math.nan
                    values.append(val)
            else:
                for idx in range(len(completions)):
                    row: dict[str, Any] = {}
                    if prompts is not None and idx < len(prompts):
                        row["prompt"] = prompts[idx]
                    for key, col_vals in columns.items():
                        if (
                            isinstance(col_vals, Sequence)
                            and not isinstance(col_vals, (str, bytes))
                            and idx < len(col_vals)
                        ):
                            row[key] = col_vals[idx]
                    state = adapter.reset(row)
                    try:
                        values.append(float(adapter.score(state, completions[idx], row)))
                    finally:
                        adapter.close_episode(state)

            failed = sum(1 for v in values if math.isnan(v))
            adapter.task_answers += len(values)
            reward.task_answers = adapter.task_answers  # type: ignore[attr-defined]
            log_metric = columns.get("log_metric")
            if callable(log_metric) and values:
                log_metric(_UNSCORED_SHARE, failed / len(values))
            if first_batch and values and failed == len(values):
                delta = adapter.task_causes - before_causes
                raise ActuatorRefusal(
                    f"No answer of training's first step could be scored by OpenEnv environment "
                    f"{adapter.name!r}; all {len(values)} failed ({_causes_summary(delta)}). "
                    f"Check that the OpenEnv server is reachable and healthy, then run again."
                )
            return values

        slug = re.sub(r"[^a-zA-Z0-9_]", "_", self.name).strip("_") or "env"
        reward.__name__ = f"openenv_{slug}"
        reward.task_answers = 0  # type: ignore[attr-defined]
        reward.task_causes = adapter.task_causes  # type: ignore[attr-defined]
        return reward

    def _resolved_mcp_tool_specs(self) -> list[dict[str, Any]]:
        """Normalize discovered MCP tool specs from ``_mcp_tools``, ``tools_schema``, or ``_mcp_tool_names``."""
        specs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in self._mcp_tools:
            name = str(entry.get("name", "")).strip()
            if name and name not in seen:
                seen.add(name)
                specs.append(
                    {
                        "name": name,
                        "description": str(entry.get("description", "")),
                        "input_schema": dict(entry.get("input_schema") or {}),
                    }
                )
        for entry in self.tools_schema:
            fn_spec = entry.get("function") if isinstance(entry, Mapping) else None
            if not isinstance(fn_spec, Mapping):
                continue
            name = str(fn_spec.get("name", "")).strip()
            if name and name not in seen:
                seen.add(name)
                specs.append(
                    {
                        "name": name,
                        "description": str(fn_spec.get("description", "")),
                        "input_schema": dict(fn_spec.get("parameters") or {}),
                    }
                )
        for name in sorted(self._mcp_tool_names):
            clean = str(name).strip()
            if clean and clean not in seen:
                seen.add(clean)
                specs.append(
                    {
                        "name": clean,
                        "description": f"Invoke the {clean} MCP tool.",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                )
        return specs

    def trl_environment_factory(self) -> Callable[[], Any]:
        """Return a TRL ``GRPOTrainer(environment_factory=...)`` compatible class.

        When the OpenEnv server exposes MCP tools, each tool is exposed as a typed method
        with an ``Args:`` docstring so TRL's ``get_json_schema`` advertises the real MCP tool
        definitions to the model; plain non-MCP servers fall back to ``act(action: str)``.
        """
        parent = self
        if not self._probed and not self._mcp_tools and not self.tools_schema and not self._mcp_tool_names:
            with contextlib.suppress(OpenEnvError):
                self._probe_server_once()

        _json_to_py_type: dict[str, Any] = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": list[Any],
            "object": dict[str, Any],
        }

        def _make_mcp_tool_method(
            tool_name: str,
            safe_name: str,
            description: str,
            input_schema: Mapping[str, Any],
        ) -> Callable[..., str]:
            props = input_schema.get("properties")
            props_map: Mapping[str, Any] = props if isinstance(props, Mapping) else {}
            required_set = {str(r) for r in (input_schema.get("required") or ())}

            ordered_keys = [k for k in props_map if k in required_set] + [
                k for k in props_map if k not in required_set
            ]
            params: list[inspect.Parameter] = [
                inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            annotations: dict[str, Any] = {"return": str}
            py_to_raw: dict[str, str] = {}
            arg_docs: list[str] = []
            used_names: set[str] = {"self"}

            for raw_key in ordered_keys:
                prop = props_map.get(raw_key)
                prop_map = prop if isinstance(prop, Mapping) else {}
                py_name = re.sub(r"[^a-zA-Z0-9_]", "_", str(raw_key)) or "arg"
                if py_name[0].isdigit() or keyword.iskeyword(py_name):
                    py_name = f"arg_{py_name}"
                base_py = py_name
                suffix = 1
                while py_name in used_names:
                    suffix += 1
                    py_name = f"{base_py}_{suffix}"
                used_names.add(py_name)
                py_to_raw[py_name] = str(raw_key)

                raw_type = prop_map.get("type")
                if isinstance(raw_type, list):
                    non_null = [t for t in raw_type if t != "null"]
                    raw_type = non_null[0] if non_null else "string"
                py_type: Any = _json_to_py_type.get(str(raw_type or "string").lower(), str)
                is_req = str(raw_key) in required_set
                ann = py_type if is_req else (py_type | None)
                default = inspect.Parameter.empty if is_req else prop_map.get("default", None)
                params.append(
                    inspect.Parameter(
                        py_name,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        default=default,
                        annotation=ann,
                    )
                )
                annotations[py_name] = ann
                p_desc = str(prop_map.get("description") or f"The {raw_key} parameter.").strip()
                arg_docs.append(f"    {py_name}: {p_desc}")

            sig = inspect.Signature(params, return_annotation=str)
            summary = (description or f"Invoke the {tool_name} OpenEnv MCP tool.").strip()
            doc_parts = [summary]
            if arg_docs:
                doc_parts.append("Args:\n" + "\n".join(arg_docs))
            doc_parts.append("Returns:\n    Tool output from the OpenEnv server.")
            docstring = "\n\n".join(doc_parts)

            def _mcp_tool(self_env: Any, *args: Any, **kwargs: Any) -> str:
                bound = sig.bind(self_env, *args, **kwargs)
                bound.apply_defaults()
                call_args: dict[str, Any] = {}
                for py_name, raw_key in py_to_raw.items():
                    val = bound.arguments.get(py_name)
                    if val is not None or raw_key in required_set:
                        call_args[raw_key] = val
                if self_env._state is None:
                    self_env._state = parent.reset({})
                res = parent.step(
                    self_env._state,
                    "",
                    tool_calls=[ToolCall(name=tool_name, arguments=call_args)],
                )
                if self_env._state.get("failure") is not None:
                    return f"Error: {res.info.get('error', 'environment step failed')}"
                return res.observation

            _mcp_tool.__name__ = safe_name
            _mcp_tool.__qualname__ = f"_TRLOpenEnv.{safe_name}"
            _mcp_tool.__doc__ = docstring
            _mcp_tool.__signature__ = sig  # type: ignore[attr-defined]
            _mcp_tool.__annotations__ = annotations
            return _mcp_tool

        class _TRLOpenEnv:
            def __init__(self) -> None:
                self._state: dict[str, Any] | None = None

            def reset(self, **kwargs: Any) -> str:
                # TRL appends what reset returns to the row's last user message as it is
                # (grpo_trainer.py, `content + observation`), so a prompt with text of its own is
                # kept apart from the environment's first observation by a blank line.
                if self._state is not None:
                    parent.close_episode(self._state)
                self._state = parent.reset(kwargs)
                if self._state.get("failure") is not None:
                    return f"Environment reset failed: {self._state['failure']}"
                observation = _format_observation(self._state.get("last_observation", {}))
                prompt = kwargs.get("prompt")
                last = prompt[-1].get("content") if isinstance(prompt, list) and prompt else prompt
                if observation and isinstance(last, str) and last.strip():
                    return "\n\n" + observation
                return observation

            # Not named get_reward: TRL would add it as a reward column of its own, scored after
            # this adapter's reward_func has already closed the episode (always NaN).
            def _score_episode(self, completion: Any = "") -> float:
                if self._state is None:
                    return math.nan
                try:
                    state = self._state
                    if (
                        state.get("failure") is None
                        and not state.get("tool_calls")
                        and not state.get("done")
                    ):
                        # The model called none of the tools it was offered on a server that
                        # reset its episode: it failed the task, 0.0, as TRL's OpenEnv examples
                        # score it; its last text is not sent as an action.
                        return 0.0
                    return parent.score(state, completion, state.get("task"))
                finally:
                    parent.close_episode(self._state)
                    self._state = None

            def __del__(self) -> None:
                # Not while the interpreter exits: the socket's reader thread no longer runs then,
                # and closing the socket waits for it forever (seen: a run refused mid-step never
                # ended). The process's end closes the socket, and the server ends the session.
                if self._state is not None and not sys.is_finalizing():
                    with contextlib.suppress(Exception):
                        parent.close_episode(self._state)
                self._state = None

        mcp_specs = self._resolved_mcp_tool_specs()
        attached_mcp = 0
        reserved = {"reset", "get_reward"}
        for spec in mcp_specs:
            raw_name = spec["name"]
            safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", raw_name).lstrip("_")
            if not safe_name:
                continue
            if safe_name[0].isdigit() or keyword.iskeyword(safe_name):
                safe_name = f"tool_{safe_name}"
            base_safe = safe_name
            suffix = 1
            while safe_name in reserved:
                suffix += 1
                safe_name = f"{base_safe}_{suffix}"
            reserved.add(safe_name)
            setattr(
                _TRLOpenEnv,
                safe_name,
                _make_mcp_tool_method(
                    raw_name,
                    safe_name,
                    spec["description"],
                    spec["input_schema"],
                ),
            )
            attached_mcp += 1

        if attached_mcp == 0:
            def act(self_env: Any, action: str) -> str:
                """Send an action string or JSON payload to the OpenEnv server and observe the result.

                Args:
                    action: Text, code, or JSON object conforming to the environment's action format.

                Returns:
                    Observation returned by the OpenEnv server.
                """
                if self_env._state is None:
                    self_env._state = parent.reset({})
                res = parent.step(self_env._state, action)
                if self_env._state.get("failure") is not None:
                    return f"Error: {res.info.get('error', 'environment step failed')}"
                return res.observation

            act.__annotations__ = {"action": str, "return": str}
            _TRLOpenEnv.act = act  # type: ignore[attr-defined]

        return _TRLOpenEnv


# ---------------------------------------------------------------------------
# Public preflight & loader entrypoints
# ---------------------------------------------------------------------------


def openenv_unavailable(spec: str) -> str | None:
    """Return a plain-English refusal sentence if ``spec`` cannot run here, else ``None``.

    Checks spec syntax, optional ``websockets`` / ``httpx`` installation, and local Docker
    daemon availability when ``spec`` uses ``openenv:docker://...``. Starts no containers
    and makes no network requests.
    """
    import importlib.util

    try:
        parsed = parse_openenv_spec(spec)
    except ActuatorRefusal as exc:
        return str(exc)

    missing = [pkg for pkg in ("websockets", "httpx") if importlib.util.find_spec(pkg) is None]
    if missing:
        cmd = install_command("openenv")
        return (
            f"transform.environment: {spec} uses the OpenEnv protocol, which requires "
            f"{' and '.join(missing)} (not installed here). Install with: {cmd}."
        )

    if parsed.transport_kind == "docker":
        docker_problem = check_docker_available()
        if docker_problem is not None:
            return f"transform.environment: {spec}: {docker_problem}"

    return None


def load_openenv_environment(spec: str, **kwargs: Any) -> OpenEnvAdapter:
    """Load an ``openenv:...`` specification into a unified :class:`OpenEnvAdapter`."""
    parsed = parse_openenv_spec(spec)
    return OpenEnvAdapter(parsed, **kwargs)
