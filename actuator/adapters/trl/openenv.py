"""Native lightweight ``openenv:`` protocol client and RL environment adapter.

Speaks the OpenEnv wire protocol directly over ``websockets`` and ``httpx`` with zero
``torch``, ``gradio``, ``fastmcp``, or ``openenv`` package dependencies.
"""

from __future__ import annotations

import atexit
import contextlib
import importlib
import importlib.util
import inspect
import json
import keyword
import logging
import math
import os
import re
import shutil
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
from actuator.net.ssrf import is_loopback_host, unwrap_ip, validate_url_target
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
from actuator.runtime._process import find_free_local_port

logger = logging.getLogger(__name__)
OPENENV = "openenv:"
OPENENV_RUN_LABEL = "actuator.openenv.run"
_UNSCORED_SHARE = "frac_answers_unscored"
_DEFAULT_CONTAINER_PORT = 8000
_DEFAULT_MAX_WS_BYTES = 100 * 1024 * 1024
_DEFAULT_EPISODE_PROMPT = (
    "You are interacting with an external OpenEnv environment. "
    "Read each observation carefully and respond with your next action."
)
_OPENENV_SCHEMES = ("ws", "wss", "http", "https")
_JSON_TO_PY_TYPE: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}
_ACTIVE_CONTAINERS_LOCK = threading.Lock()
_ACTIVE_CONTAINERS = set[str]()
_REACHED_LOCK = threading.Lock()
_REACHED_SERVERS = set[str]()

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


class OpenEnvError(RuntimeError):
    """Base OpenEnv error."""


class OpenEnvProtocolError(OpenEnvError):
    """Server returned an error frame, JSON-RPC error, or malformed payload."""


class OpenEnvSessionLostError(ConnectionError):
    """WebSocket session dropped mid-episode; caller must reset."""


class OpenEnvCapacityError(OpenEnvProtocolError):
    """Server reached ``max_concurrent_envs``."""

    def __init__(self, message: str, *, active: int | None, limit: int | None) -> None:
        super().__init__(message)
        self.active = active
        self.limit = limit


def _raise_refusal(
    message: str, *, code: str | None = None, remedies: Sequence[Mapping[str, Any]] = ()
) -> Any:
    from actuator.recipes.pipeline import FlowError

    raise FlowError(message, code=code, remedies=remedies)


def _unreachable(where: str, exc: BaseException) -> ActuatorRefusal:
    from actuator.recipes.pipeline import FlowError

    detail = str(exc).splitlines()[0] if str(exc) else "no reply"
    return FlowError(
        (
            f"Can't reach the environment at {where}. Check the address, or that its server "
            f"is running. ({type(exc).__name__}: {detail})"
        ),
        code="refused",
    )


def _import_dep(mod_name: str, pkg_label: str) -> Any:
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        cmd = install_command("openenv")
        _raise_refusal(
            (
                f"transform.environment: openenv: requires optional {pkg_label}. Install "
                f"with: {cmd}. Nothing was trained."
            ),
            code="addon_missing",
            remedies=[{"command": cmd}],
        )


def _validate_openenv_url(url: str, *, resolve_dns: bool) -> None:
    validate_url_target(
        url,
        allow_loopback=True,
        allow_private=False,
        allowed_schemes=_OPENENV_SCHEMES,
        resolve_dns=resolve_dns,
    )


def _close_quietly(obj: Any) -> None:
    if obj is not None:
        with contextlib.suppress(Exception):
            obj.close()


def _safe_ident(raw: str, reserved: set[str], *, prefix: str, strip_leading: bool = False) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", str(raw))
    ident = cleaned.lstrip("_") if strip_leading else (cleaned or prefix)
    if not ident:
        return ""
    if ident[0].isdigit() or keyword.iskeyword(ident):
        ident = f"{prefix}_{ident}"
    base = ident
    suffix = 1
    while ident in reserved:
        suffix += 1
        ident = f"{base}_{suffix}"
    reserved.add(ident)
    return ident


def _normalize_tool_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, Mapping):
        return None
    fn = entry.get("function") if isinstance(entry.get("function"), Mapping) else entry
    name = str(fn.get("name", "")).strip()
    if not name:
        return None
    raw_schema = (
        fn.get("input_schema")
        if fn.get("input_schema") is not None
        else (fn.get("inputSchema") or fn.get("parameters"))
    )
    return {
        "name": name,
        "description": str(fn.get("description", "")),
        "input_schema": dict(raw_schema)
        if isinstance(raw_schema, Mapping)
        else {"type": "object", "properties": {}},
    }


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
        if self.env_name:
            return self.env_name
        if self.docker_image:
            return self.docker_image.rsplit("/", 1)[-1].split(":", 1)[0] or "docker"
        if self.http_base_url:
            parts = urlsplit(self.http_base_url)
            tail = parts.path.strip("/").rsplit("/", 1)[-1]
            if tail:
                return tail
            hostname = parts.hostname or "openenv"
            return (
                (f"{hostname}:{parts.port}" if parts.port else hostname)
                if unwrap_ip(hostname) is not None
                else hostname.split(".", 1)[0]
            )
        return "openenv"

    @property
    def run_name(self) -> str:
        if self.env_name or self.docker_image or self.is_hf_space:
            base = self.display_name
        else:
            parts = urlsplit(self.http_base_url or "")
            host = (
                "localhost"
                if is_loopback_host(parts.hostname or "")
                else (parts.hostname or "openenv").lower()
            )
            base = f"{host}-{parts.port}" if parts.port else host
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", base).strip("-") or "server"
        return slug if slug.startswith("openenv") else f"openenv-{slug}"


def is_openenv_spec(spec: str | None) -> bool:
    """Return True if ``spec`` uses the ``openenv:`` environment prefix."""
    return isinstance(spec, str) and spec.strip().startswith(OPENENV)


def _parse_docker_spec(raw: str, target: str) -> OpenEnvSpec:
    image, _, query_str = target[len("docker://") :].strip().partition("?")
    image = image.strip()
    if not image or any(ch.isspace() for ch in image):
        _raise_refusal(
            (
                f"transform.environment: invalid Docker image in {raw!r}. Example: "
                "openenv:docker://coding-env:latest."
            )
        )
    qp = dict(parse_qsl(query_str, keep_blank_values=False)) if query_str else {}
    port = _DEFAULT_CONTAINER_PORT
    if "port" in qp:
        try:
            port = int(qp["port"])
            if not (1 <= port <= 65535):
                raise ValueError
        except ValueError:
            _raise_refusal(
                f"transform.environment: invalid container port {qp['port']!r} in {raw!r}."
            )
    return OpenEnvSpec(
        raw=raw,
        transport_kind="docker",
        ws_url=None,
        http_base_url=None,
        docker_image=image,
        container_port=port,
        env_name=qp.get("env_name") or None,
        split=qp.get("split") or None,
        is_hf_space=image.startswith("registry.hf.space/"),
    )


def parse_openenv_spec(spec: str) -> OpenEnvSpec:
    """Parse and SSRF-validate an ``openenv:`` specification into :class:`OpenEnvSpec`."""
    raw = (spec or "").strip()
    target = raw[len(OPENENV) :].strip() if raw.startswith(OPENENV) else raw
    if not raw or not target:
        _raise_refusal(
            (
                "transform.environment: openenv: specification is empty. Provide "
                "openenv:ws://127.0.0.1:8000, openenv:https://<space>.hf.space, or "
                "openenv:docker://<image>."
            )
        )
    if target.startswith("docker://"):
        return _parse_docker_spec(raw, target)
    parsed = urlsplit(target)
    scheme = parsed.scheme.lower()
    if scheme not in _OPENENV_SCHEMES or not parsed.netloc:
        _raise_refusal(
            (
                f"transform.environment: unsupported openenv target {raw!r}. Use "
                "openenv:ws://, wss://, http://, https://<space>.hf.space, or "
                "docker://<image>."
            )
        )
    _validate_openenv_url(target, resolve_dns=False)

    hostname = (parsed.hostname or "").lower()
    netloc = parsed.netloc
    path = parsed.path or ""
    is_hf_space = hostname.endswith(".hf.space")
    if scheme in ("http", "https") and hostname in ("huggingface.co", "www.huggingface.co"):
        segs = [s for s in path.split("/") if s]
        if len(segs) >= 3 and segs[0] == "spaces":
            netloc = f"{re.sub(r'[^a-z0-9]', '-', f'{segs[1]}-{segs[2]}'.lower())}.hf.space"
            scheme = "https"
            is_hf_space = True
            path = "/" + "/".join(segs[3:]) if len(segs) > 3 else ""

    env_name = None
    split = None
    passthrough = []
    for k, v in parse_qsl(parsed.query, keep_blank_values=True):
        if k == "env_name" and v:
            env_name = v
        elif k == "split" and v:
            split = v
        else:
            passthrough.append((k, v))
    clean_path = path.rstrip("/")
    base_path = clean_path[:-3] if clean_path.endswith("/ws") else clean_path
    secure = scheme in ("https", "wss")
    http_base_url = urlunsplit(("https" if secure else "http", netloc, base_path, "", "")).rstrip(
        "/"
    )
    ws_url = urlunsplit(
        ("wss" if secure else "ws", netloc, f"{base_path}/ws", urlencode(passthrough), "")
    )
    _validate_openenv_url(http_base_url, resolve_dns=False)
    return OpenEnvSpec(
        raw=raw,
        transport_kind="ws" if scheme in ("ws", "wss") else "http",
        ws_url=ws_url,
        http_base_url=http_base_url,
        env_name=env_name,
        split=split,
        is_hf_space=is_hf_space,
    )


def _docker_run_capture(
    args: Sequence[str], *, timeout: float
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("docker %s failed: %s", " ".join(args[:2]), exc)
        return None


def check_docker_available(*, timeout_s: float = 10.0) -> str | None:
    """Return ``None`` if Docker CLI and daemon are usable, else a plain-English error."""
    fallback = "openenv:https://<space>.hf.space or openenv:ws://host:port"
    if shutil.which("docker") is None:
        return f"docker is not on PATH. Start Docker, or point openenv: at {fallback}."
    try:
        proc = subprocess.run(
            ["docker", "info"], capture_output=True, text=True, timeout=timeout_s, check=False
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return f"docker info failed ({exc}). Start/restart Docker or use {fallback}."
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        return (
            "the Docker daemon is not running ("
            f"{lines[0] if lines else f'exit code {proc.returncode}'}). Start Docker or use "
            f"{fallback}."
        )
    return None


def _force_remove_container(container_id: str) -> None:
    if container_id:
        _docker_run_capture(["rm", "-f", container_id], timeout=15)
        with _ACTIVE_CONTAINERS_LOCK:
            _ACTIVE_CONTAINERS.discard(container_id)


atexit.register(lambda: [_force_remove_container(c) for c in list(_ACTIVE_CONTAINERS)])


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
        return (
            f"ws://127.0.0.1:{self.host_port}/ws"
            if self.host_port is not None
            else self.http_base_url
        )

    def start(self) -> tuple[str, str]:
        with self._lock:
            if self.container_id is not None and self.host_port is not None:
                return self.http_base_url, self.ws_url
            problem = check_docker_available()
            if problem is not None:
                _raise_refusal(f"transform.environment: openenv:docker://{self.image}: {problem}")
            host_port = find_free_local_port("127.0.0.1")
            name = f"actuator-openenv-{uuid.uuid4().hex[:12]}"
            run_tag = os.environ.get("ACTUATOR_RUN_ID") or str(os.getpid())
            cmd = [
                "docker",
                "run",
                "-d",
                "--name",
                name,
                "--label",
                f"{OPENENV_RUN_LABEL}={run_tag}",
                "-p",
                f"127.0.0.1:{host_port}:{self.container_port}",
            ]
            for k, v in self.env_vars.items():
                cmd.extend(["-e", f"{k}={v}"])
            cmd.append(self.image)
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)
            except subprocess.CalledProcessError as exc:
                _raise_refusal(
                    (
                        f"transform.environment: failed to start Docker image {self.image!r} "
                        f"(exit {exc.returncode}): "
                        f"{(exc.stderr or exc.stdout or '').strip() or 'unknown docker error'}"
                        "."
                    )
                )
            except subprocess.TimeoutExpired:
                _force_remove_container(name)
                _raise_refusal(
                    (
                        "transform.environment: timed out starting Docker image "
                        f"{self.image!r}. Pull it with `docker pull` and retry."
                    )
                )
            cid = proc.stdout.strip()
            if not cid:
                _raise_refusal(
                    (
                        f"transform.environment: docker run for {self.image!r} returned no "
                        "container id."
                    )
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

    def _tail_logs(self) -> str:
        proc = (
            _docker_run_capture(["logs", "--tail", "30", self.container_id], timeout=5)
            if self.container_id
            else None
        )
        return (
            ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip() if proc is not None else ""
        )

    def _wait_for_ready(self) -> None:
        httpx = _import_dep("httpx", "httpx")
        ws_sync = _import_dep("websockets.sync.client", "websockets")
        deadline = time.monotonic() + self.startup_timeout_s
        health_url = f"{self.http_base_url}/health"
        sleep_s = 0.25
        with httpx.Client(trust_env=False, timeout=2.0, follow_redirects=False) as client:
            while time.monotonic() < deadline:
                proc = (
                    _docker_run_capture(
                        ["inspect", "-f", "{{.State.Running}}", self.container_id], timeout=5
                    )
                    if self.container_id
                    else None
                )
                if proc is None or proc.returncode != 0 or proc.stdout.strip().lower() != "true":
                    logs = self._tail_logs()
                    _raise_refusal(
                        (
                            f"transform.environment: Docker container for {self.image!r} "
                            "exited before becoming ready."
                        )
                        + (f" Logs:\n{logs}" if logs else "")
                    )
                try:
                    resp = client.get(health_url)
                    if resp.status_code == 200:
                        return
                    if resp.status_code in (404, 405):
                        with ws_sync.connect(
                            self.ws_url, open_timeout=2.0, close_timeout=1.0, proxy=None
                        ):
                            return
                except Exception as exc:
                    logger.debug("Readiness probe pending for %s: %s", health_url, exc)
                time.sleep(min(sleep_s, max(0.05, deadline - time.monotonic())))
                sleep_s = min(0.5, sleep_s * 1.25)
        logs = self._tail_logs()
        _raise_refusal(
            (
                f"transform.environment: Docker container for {self.image!r} did not become "
                f"ready at {self.http_base_url} within {self.startup_timeout_s:.0f}s."
            )
            + (f" Logs:\n{logs}" if logs else "")
        )

    def stop(self) -> None:
        cid = self.container_id
        self.container_id = None
        self.host_port = None
        if cid:
            _force_remove_container(cid)


@dataclass(frozen=True)
class OpenEnvStepResult:
    """Normalized result of an OpenEnv ``reset`` or ``step`` WebSocket exchange."""

    observation: dict[str, Any]
    reward: float | None = None
    done: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _coerce_reward(raw_reward: Any) -> float | None:
    if raw_reward is None:
        return None
    if isinstance(raw_reward, bool):
        return 1.0 if raw_reward else 0.0
    try:
        return float(raw_reward)
    except (TypeError, ValueError) as exc:
        raise OpenEnvProtocolError(
            f"Non-numeric reward from OpenEnv server: {raw_reward!r}"
        ) from exc


def _parse_observation_envelope(payload: Any) -> OpenEnvStepResult:
    if not isinstance(payload, Mapping):
        raise OpenEnvProtocolError(
            f"Expected JSON object in OpenEnv observation payload, got {type(payload).__name__}"
        )
    raw_obs = payload.get("observation")
    obs = (
        dict(raw_obs)
        if isinstance(raw_obs, Mapping)
        else (
            {k: v for k, v in payload.items() if k not in ("reward", "done", "metadata")}
            if raw_obs is None
            else {"content": raw_obs}
        )
    )
    raw_reward = payload.get("reward") if payload.get("reward") is not None else obs.get("reward")
    meta_raw = (
        payload.get("metadata")
        if isinstance(payload.get("metadata"), Mapping)
        else (obs.get("metadata") if isinstance(obs.get("metadata"), Mapping) else {})
    )
    return OpenEnvStepResult(
        observation=obs,
        reward=_coerce_reward(raw_reward),
        done=bool(payload.get("done", obs.get("done", False))),
        metadata=dict(meta_raw),
    )


def _extract_task_list(data: Any) -> list[dict[str, Any]]:
    tasks = data.get("tasks", []) if isinstance(data, Mapping) else []
    return [dict(i) if isinstance(i, Mapping) else {"prompt": str(i)} for i in tasks]


class OpenEnvTransport:
    """Lightweight synchronous OpenEnv wire client (WS ``/ws``, HTTP ``/mcp``, REST Task API)."""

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
        merged = dict(headers or {})
        if self.spec.is_hf_space and "authorization" not in {k.lower() for k in merged}:
            tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            if tok:
                merged["Authorization"] = f"Bearer {tok}"
        self._headers = merged
        self._container = _shared_container
        self._owns_container = _shared_container is None
        self._http_base_url = self.spec.http_base_url
        self._ws_url = self.spec.ws_url
        if _shared_container is not None and _shared_container.host_port is not None:
            self._http_base_url = _shared_container.http_base_url
            self._ws_url = _shared_container.ws_url
        self._ws: Any = None
        self._http_client: Any = None
        self._episode_active = self._episode_lost = self._closed = False
        self._mcp_session_id: str | None = None
        self._jsonrpc_id = 0
        self._cached_env_name = self.spec.env_name
        self._cached_enumerable = None

    def _ensure_endpoints(self) -> tuple[str, str]:
        if self._http_base_url is None or self._ws_url is None:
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
        return self._http_base_url, self._ws_url

    @property
    def http_base_url(self) -> str:
        return self._ensure_endpoints()[0]

    @property
    def ws_url(self) -> str:
        return self._ensure_endpoints()[1]

    def clone_session(self) -> OpenEnvTransport:
        self._ensure_endpoints()
        spec = (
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
            spec,
            connect_timeout_s=self.connect_timeout_s,
            message_timeout_s=self.message_timeout_s,
            connect_retries=self.connect_retries,
            startup_timeout_s=self.startup_timeout_s,
            max_ws_message_bytes=self.max_ws_message_bytes,
            headers=self._headers,
            _shared_container=self._container,
        )

    def _where(self) -> str:
        return self.spec.raw[len(OPENENV) :] if self.spec.raw.startswith(OPENENV) else self.spec.raw

    def _retry_io(
        self, action: Callable[[], Any], *, label: str, unreachable_only_oserror: bool = False
    ) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.connect_retries):
            try:
                res = action()
                with _REACHED_LOCK:
                    _REACHED_SERVERS.add(self.http_base_url)
                return res
            except Exception as exc:
                last_exc = exc
                logger.debug("OpenEnv %s attempt %d failed: %s", label, attempt + 1, exc)
                if attempt + 1 < self.connect_retries:
                    time.sleep(0.25 * (2**attempt))
        with _REACHED_LOCK:
            reached = self.http_base_url in _REACHED_SERVERS
        if (
            last_exc is not None
            and not reached
            and (not unreachable_only_oserror or isinstance(last_exc, OSError))
        ):
            raise _unreachable(self._where(), last_exc) from last_exc
        raise OpenEnvError(f"{label} failed: {last_exc}") from last_exc

    def _http(self) -> Any:
        if self._http_client is None:
            httpx = _import_dep("httpx", "httpx")
            _validate_openenv_url(self.http_base_url, resolve_dns=True)
            self._http_client = httpx.Client(
                headers=self._headers,
                timeout=self.message_timeout_s,
                trust_env=not is_loopback_host(urlsplit(self.http_base_url).hostname or ""),
                follow_redirects=False,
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
        eff_t = timeout_s if timeout_s is not None else self.message_timeout_s
        resp = self._retry_io(
            lambda: client.request(method, url, json=json_body, timeout=eff_t),
            label=f"HTTP {method} {url}",
        )
        if allow_404 and resp.status_code in (404, 405, 501):
            return None
        if resp.status_code >= 400:
            raise OpenEnvProtocolError(
                f"HTTP {method} {url} returned {resp.status_code}: {resp.text.strip()[:300]}"
            )
        try:
            return resp.json()
        except ValueError as exc:
            raise OpenEnvProtocolError(
                f"HTTP {method} {url} returned invalid JSON: {resp.text[:200]!r}"
            ) from exc

    def connect(self, *, session_id: str | None = None) -> OpenEnvTransport:
        if self._ws is not None:
            return self
        ws_sync = _import_dep("websockets.sync.client", "websockets")
        target = self.ws_url
        if session_id:
            parts = urlsplit(target)
            target = urlunsplit(
                parts._replace(
                    query=urlencode(
                        {
                            **dict(parse_qsl(parts.query, keep_blank_values=True)),
                            "session_id": session_id,
                        }
                    )
                )
            )
        _validate_openenv_url(target, resolve_dns=True)
        kwargs: dict[str, Any] = {
            "open_timeout": self.connect_timeout_s,
            "close_timeout": 5.0,
            "max_size": self.max_ws_message_bytes,
            "ping_interval": 20.0,
            "ping_timeout": 20.0,
            **({"additional_headers": self._headers} if self._headers else {}),
            **({"proxy": None} if is_loopback_host(urlsplit(target).hostname or "") else {}),
        }
        self._ws = self._retry_io(
            lambda: ws_sync.connect(target, **kwargs),
            label=f"WebSocket connect {target}",
            unreachable_only_oserror=True,
        )
        return self

    def _drop_ws_quietly(self) -> None:
        ws = self._ws
        self._ws = None
        self._episode_active = False
        self._episode_lost = True
        _close_quietly(ws)

    def _ws_exchange(
        self, frame: Mapping[str, Any], expected_type: str, *, require_episode: bool
    ) -> dict[str, Any]:
        if require_episode and (self._episode_lost or (self._ws is None and self._episode_active)):
            raise OpenEnvSessionLostError(
                f"Lost WebSocket session to {self._ws_url} mid-episode; call reset()."
            )
        if self._ws is None:
            self.connect()
        assert self._ws is not None
        from websockets.exceptions import ConnectionClosed

        try:
            with contextlib.suppress(ConnectionClosed):
                self._ws.send(json.dumps(frame))
            raw = self._ws.recv(timeout=self.message_timeout_s)
        except TimeoutError as exc:
            self._drop_ws_quietly()
            raise TimeoutError(
                (
                    f"OpenEnv WebSocket {self._ws_url} timed out after "
                    f"{self.message_timeout_s}s on {frame.get('type')!r}."
                )
            ) from exc
        except Exception as exc:
            was_active = self._episode_active
            self._drop_ws_quietly()
            if require_episode and was_active:
                raise OpenEnvSessionLostError(
                    f"WebSocket connection to {self._ws_url} dropped mid-episode: {exc}"
                ) from exc
            raise OpenEnvError(
                f"WebSocket error on {frame.get('type')!r} ({self._ws_url}): {exc}"
            ) from exc
        raw_str = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        try:
            parsed = json.loads(raw_str)
        except json.JSONDecodeError as exc:
            self._drop_ws_quietly()
            raise OpenEnvProtocolError(
                f"OpenEnv server sent malformed JSON frame: {str(raw_str)[:200]!r}"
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
                self._drop_ws_quietly()
                a = err.get("active_sessions")
                lim = err.get("max_sessions")
                raise OpenEnvCapacityError(
                    f"OpenEnv server error ({code}): {msg}",
                    active=a if isinstance(a, int) else None,
                    limit=lim if isinstance(lim, int) else None,
                )
            raise OpenEnvProtocolError(f"OpenEnv server error ({code}): {msg}")
        if parsed.get("type") not in (expected_type, None):
            raise OpenEnvProtocolError(
                f"Unexpected WebSocket reply type to {frame.get('type')}: {parsed.get('type')!r}"
            )
        return parsed

    def _ws_step(
        self, kind: str, data: Mapping[str, Any], *, require_episode: bool
    ) -> OpenEnvStepResult:
        res = _parse_observation_envelope(
            self._ws_exchange(
                {"type": kind, "data": dict(data)}, "observation", require_episode=require_episode
            ).get("data", {})
        )
        self._episode_active = not res.done
        return res

    def reset(self, **kwargs: Any) -> OpenEnvStepResult:
        self._episode_active = self._episode_lost = False
        return self._ws_step("reset", kwargs, require_episode=False)

    def step(self, action: Mapping[str, Any]) -> OpenEnvStepResult:
        return self._ws_step("step", action, require_episode=True)

    def state(self) -> dict[str, Any]:
        data = self._ws_exchange({"type": "state"}, "state", require_episode=True).get("data", {})
        if not isinstance(data, Mapping):
            raise OpenEnvProtocolError(f"Invalid state payload: {type(data).__name__}")
        return dict(data)

    def close_ws(self) -> None:
        ws = self._ws
        self._ws = None
        self._episode_active = False
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.send(json.dumps({"type": "close"}))
            _close_quietly(ws)

    def _mcp_call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        label: str | None = None,
        allow_not_found: bool = False,
    ) -> Any:
        self._jsonrpc_id += 1
        data = self._request_json(
            "POST",
            "/mcp",
            json_body={
                "jsonrpc": "2.0",
                "method": method,
                "params": dict(params or {}),
                "id": self._jsonrpc_id,
            },
        )
        if not isinstance(data, Mapping):
            raise OpenEnvProtocolError(f"Invalid JSON-RPC response from /mcp: {data!r}")
        err = data.get("error")
        if err is not None:
            if allow_not_found and isinstance(err, Mapping) and err.get("code") == -32601:
                return None
            raise OpenEnvProtocolError(
                (
                    f"MCP {label or method} failed: "
                    f"{err.get('message', str(err)) if isinstance(err, Mapping) else str(err)}"
                )
            )
        return data.get("result")

    def mcp_create_session(self) -> str | None:
        if self._mcp_session_id is None:
            res = self._mcp_call("openenv/session/create", allow_not_found=True)
            if (isinstance(res, Mapping)) and (res.get("session_id")):
                self._mcp_session_id = str(res["session_id"])
        return self._mcp_session_id

    def mcp_list_tools(self) -> list[dict[str, Any]]:
        res = self._mcp_call(
            "tools/list", {"session_id": self._mcp_session_id} if self._mcp_session_id else {}
        )
        raw = res.get("tools", []) if isinstance(res, Mapping) else []
        return (
            [t for e in raw if (t := _normalize_tool_entry(e)) is not None]
            if isinstance(raw, list)
            else []
        )

    def mcp_call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> Any:
        params: dict[str, Any] = {
            "name": name,
            "arguments": dict(arguments or {}),
            **({"session_id": self._mcp_session_id} if self._mcp_session_id else {}),
        }
        res = self._mcp_call("tools/call", params, label=f"tools/call({name!r})")
        return (
            res["data"]
            if (
                isinstance(res, Mapping)
                and "data" in res
                and not any(k in res for k in ("error", "isError", "is_error", "done", "reward"))
            )
            else res
        )

    def mcp_close_session(self) -> None:
        sid = self._mcp_session_id
        self._mcp_session_id = None
        if sid:
            with contextlib.suppress(Exception):
                self._mcp_call("openenv/session/close", {"session_id": sid})

    def _get_info(self, path: str, timeout_s: float) -> dict[str, Any] | None:
        data = self._request_json("GET", path, allow_404=True, timeout_s=timeout_s)
        return dict(data) if isinstance(data, Mapping) else None

    def health(self, *, timeout_s: float = 5.0) -> dict[str, Any] | None:
        return self._get_info("/health", timeout_s)

    def metadata(self, *, timeout_s: float = 5.0) -> dict[str, Any] | None:
        return self._get_info("/metadata", timeout_s)

    def schema(self, *, timeout_s: float = 5.0) -> dict[str, Any] | None:
        return self._get_info("/schema", timeout_s)

    def list_environments(self) -> list[str]:
        data = self._request_json("GET", "/list_environments", allow_404=True)
        envs = [str(item) for item in data if item] if isinstance(data, list) else []
        if envs and self._cached_env_name is None:
            self._cached_env_name = envs[0]
        return envs

    def _task_api(
        self,
        method: str,
        suffix: str,
        env_name: str | None = None,
        json_body: Mapping[str, Any] | None = None,
    ) -> Any:
        name = env_name or self._cached_env_name
        if not name:
            envs = self.list_environments()
            if envs:
                name = self._cached_env_name = envs[0]
        return (
            self._request_json(
                method, f"/{quote(name, safe='')}/{suffix}", json_body=json_body, allow_404=True
            )
            if name
            else None
        )

    def list_splits(self, env_name: str | None = None) -> list[dict[str, Any]]:
        data = self._task_api("GET", "splits", env_name=env_name)
        return (
            [
                dict(e) if isinstance(e, Mapping) else {"name": e.strip()}
                for e in data
                if isinstance(e, Mapping) or (isinstance(e, str) and e.strip())
            ]
            if isinstance(data, list)
            else []
        )

    def list_tasks(self, split: str, env_name: str | None = None) -> list[dict[str, Any]]:
        return _extract_task_list(
            self._task_api("POST", "tasks", env_name=env_name, json_body={"split": split})
        )

    def num_tasks(self, split: str, env_name: str | None = None) -> int | None:
        data = self._task_api("POST", "num_tasks", env_name=env_name, json_body={"split": split})
        return (
            int(data["num_tasks"])
            if isinstance(data, Mapping) and data.get("num_tasks") is not None
            else None
        )

    def get_task(
        self, split: str, index: int, env_name: str | None = None
    ) -> dict[str, Any] | None:
        data = self._task_api(
            "POST", "task", env_name=env_name, json_body={"split": split, "index": int(index)}
        )
        return (
            (
                dict(data["task"])
                if isinstance(data["task"], Mapping)
                else {"prompt": str(data["task"])}
            )
            if isinstance(data, Mapping) and "task" in data
            else None
        )

    def get_task_range(
        self,
        split: str,
        start: int | None = None,
        stop: int | None = None,
        env_name: str | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "split": split,
            **({"start": int(start)} if start is not None else {}),
            **({"stop": int(stop)} if stop is not None else {}),
        }
        return _extract_task_list(
            self._task_api("POST", "task_range", env_name=env_name, json_body=payload)
        )

    def has_enumerable_tasks(self, *, refresh: bool = False) -> bool:
        if not refresh and self._cached_enumerable is not None:
            return self._cached_enumerable
        self._cached_enumerable = False
        try:
            splits = self.list_splits()
        except OpenEnvProtocolError:
            return False
        for split in splits:
            sname = str(split.get("name") or split.get("split") or "").strip()
            if not sname:
                continue
            if isinstance(split.get("num_tasks"), int) and split["num_tasks"] > 0:
                self._cached_enumerable = True
                return True
            with contextlib.suppress(OpenEnvProtocolError):
                cnt = self.num_tasks(sname)
                if cnt is not None and cnt > 0:
                    self._cached_enumerable = True
                    return True
        return False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.ExitStack() as stack:
            if self._owns_container and self._container is not None:
                stack.callback(self._container.stop)
            client = self._http_client
            self._http_client = None
            stack.callback(_close_quietly, client)
            stack.callback(self.mcp_close_session)
            stack.callback(self.close_ws)

    def __enter__(self) -> OpenEnvTransport:
        self._ensure_endpoints()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _format_observation(obs: Mapping[str, Any]) -> str:
    if not obs:
        return ""
    for key in (
        "prompt",
        "instruction",
        "text",
        "content",
        "observation",
        "message",
        "output",
        "response",
    ):
        val = obs.get(key)
        if isinstance(val, str) and val.strip():
            extras = [
                f"{ek}: {obs[ek]}"
                for ek in ("stdout", "stderr", "exit_code", "error")
                if ek != key and obs.get(ek) not in (None, "")
            ]
            return val if not extras else val + "\n" + "\n".join(extras)
    if any(k in obs for k in ("stdout", "stderr", "exit_code")):
        parts = (
            ([str(obs["stdout"])] if obs.get("stdout") else [])
            + ([f"[stderr]\n{obs['stderr']}"] if obs.get("stderr") else [])
            + ([f"[exit_code: {obs['exit_code']}]"] if obs.get("exit_code") is not None else [])
        )
        return "\n".join(parts).strip()
    clean = {k: v for k, v in obs.items() if k not in ("done", "reward", "metadata")}
    return json.dumps(clean, ensure_ascii=False, sort_keys=True) if clean else ""


def _primary_action_field(action_schema: Mapping[str, Any] | None) -> str | None:
    if not isinstance(action_schema, Mapping):
        return None
    props = action_schema.get("properties")
    if not isinstance(props, Mapping):
        return None
    cands = [
        str(k) for k in (action_schema.get("required") or []) if k in props and k != "metadata"
    ] or [str(k) for k in props if k != "metadata"]
    return next(
        (
            p
            for p in ("code", "command", "message", "action", "text", "query", "input", "answer")
            if p in cands
        ),
        cands[0] if cands else None,
    )


def _response_to_action(
    response: str, action_schema: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    text = (response or "").strip()
    json_cand = text if (text.startswith("{") and text.endswith("}")) else None
    if json_cand is None:
        fenced = extract_fenced_block(text, languages=("json",))
        if fenced and (fenced.startswith("{")):
            json_cand = fenced
    if json_cand is not None:
        with contextlib.suppress(json.JSONDecodeError):
            parsed = json.loads(json_cand)
            if isinstance(parsed, dict) and parsed:
                return parsed
    field_name = _primary_action_field(action_schema)
    if field_name == "code":
        return {"code": extract_fenced_block(text, languages=("python", "py", "")) or text}
    if field_name == "command":
        return {
            "command": extract_fenced_block(text, languages=("bash", "sh", "shell", "")) or text
        }
    return {field_name or "message": text}


def _format_tool_result(call: ToolCall, payload: Any) -> ToolResult:
    if isinstance(payload, Mapping):
        err_info = payload.get("error")
        is_err = bool(payload.get("isError") or payload.get("is_error"))
        if err_info or is_err:
            err_msg = (
                str(err_info.get("message", err_info))
                if isinstance(err_info, Mapping)
                else (str(err_info) if err_info else json.dumps(payload, ensure_ascii=False))
            )
            return ToolResult(
                call_id=call.call_id, name=call.name, content=f"Error: {err_msg}", is_error=True
            )
        raw_res = payload.get("result", payload)
        if isinstance(raw_res, Mapping) and "data" in raw_res:
            raw_res = raw_res["data"]
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            content=raw_res
            if isinstance(raw_res, str)
            else json.dumps(raw_res, ensure_ascii=False),
        )
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        content=payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False),
    )


def _make_mcp_tool_method(
    parent: OpenEnvAdapter,
    tool_name: str,
    safe_name: str,
    description: str,
    input_schema: Mapping[str, Any],
) -> Callable[..., str]:
    props_map: Mapping[str, Any] = (
        input_schema["properties"] if isinstance(input_schema.get("properties"), Mapping) else {}
    )
    req_set = {str(r) for r in (input_schema.get("required") or ())}
    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    annotations = {"return": str}
    py_to_raw = {}
    arg_docs = []
    used = {"self"}
    for raw_key in [k for k in props_map if k in req_set] + [
        k for k in props_map if k not in req_set
    ]:
        pm = props_map[raw_key] if isinstance(props_map.get(raw_key), Mapping) else {}
        py_name = _safe_ident(str(raw_key), used, prefix="arg")
        py_to_raw[py_name] = str(raw_key)
        raw_type = (
            next((t for t in pm["type"] if t != "null"), "string")
            if isinstance(pm.get("type"), list)
            else pm.get("type")
        )
        py_type = _JSON_TO_PY_TYPE.get(str(raw_type or "string").lower(), str)
        is_req = str(raw_key) in req_set
        ann = py_type if is_req else (py_type | None)
        params.append(
            inspect.Parameter(
                py_name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=inspect.Parameter.empty if is_req else pm.get("default", None),
                annotation=ann,
            )
        )
        annotations[py_name] = ann
        arg_docs.append(
            f"    {py_name}: {str(pm.get('description') or f'The {raw_key} parameter.').strip()}"
        )

    sig = inspect.Signature(params, return_annotation=str)
    doc = "\n\n".join(
        [(description or f"Invoke the {tool_name} OpenEnv MCP tool.").strip()]
        + (["Args:\n" + "\n".join(arg_docs)] if arg_docs else [])
        + ["Returns:\n    Tool output from the OpenEnv server."]
    )

    def _mcp_tool(self_env: Any, *args: Any, **kwargs: Any) -> str:
        bound = sig.bind(self_env, *args, **kwargs)
        bound.apply_defaults()
        call_args = {
            rk: bound.arguments.get(pn)
            for pn, rk in py_to_raw.items()
            if bound.arguments.get(pn) is not None or rk in req_set
        }
        if self_env._state is None:
            self_env._state = parent.reset({})
        res = parent.step(
            self_env._state, "", tool_calls=[ToolCall(name=tool_name, arguments=call_args)]
        )
        return (
            f"Error: {res.info.get('error', 'environment step failed')}"
            if self_env._state.get("failure") is not None
            else res.observation
        )

    _mcp_tool.__name__ = safe_name
    _mcp_tool.__qualname__ = f"_TRLOpenEnv.{safe_name}"
    _mcp_tool.__doc__ = doc
    _mcp_tool.__annotations__ = annotations
    setattr(_mcp_tool, "__signature__", sig)
    return _mcp_tool


class OpenEnvAdapter(RolloutEnvironment):
    """Unified :class:`RolloutEnvironment` adapter over any OpenEnv server with honest ``NaN`` unscored semantics."""

    multi_turn = True
    _CAPACITY_WAIT_S = 10.0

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
        self._mcp_tools = list[dict[str, Any]]()
        self._mcp_tool_names = set[str]()
        self._probed = False
        self._cached_tasks = None
        self.tools_schema = []
        self.task_answers = 0
        self.task_causes = Counter()

    def _probe_server_once(self) -> None:
        if self._probed:
            return
        self._probed = True
        with contextlib.suppress(OpenEnvError):
            meta = self.transport.metadata(timeout_s=5.0)
            if meta:
                self.name = str(meta.get("name") or self.name)
                self.description = str(meta.get("description") or self.description)
        with contextlib.suppress(OpenEnvError):
            schema = self.transport.schema(timeout_s=5.0)
            if schema and isinstance(schema.get("action"), Mapping):
                self._action_schema = dict(schema["action"])
        with contextlib.suppress(OpenEnvError):
            tools = self.transport.mcp_list_tools()
            if tools:
                self._mcp_tools = tools
                self._mcp_tool_names = {t["name"] for t in tools}
                self.tools_schema = [
                    {
                        "type": "function",
                        "function": {
                            "name": t["name"],
                            "description": t["description"],
                            "parameters": t["input_schema"],
                        },
                    }
                    for t in tools
                ]

    def has_enumerable_tasks(self, *, refresh: bool = False) -> bool:
        return self.transport.has_enumerable_tasks(refresh=refresh)

    def list_splits(self) -> list[dict[str, Any]]:
        return self.transport.list_splits()

    def check_health(self) -> dict[str, Any]:
        res: dict[str, Any] = {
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
            h = self.transport.health(timeout_s=5.0)
            res["http_ok"] = h is not None and str(h.get("status", "healthy")).lower() == "healthy"
            meta = self.transport.metadata(timeout_s=5.0)
            if meta and meta.get("name"):
                res["env_name"] = str(meta["name"])
            schema = self.transport.schema(timeout_s=5.0)
            if schema and isinstance(schema.get("action"), Mapping):
                res["action_schema"] = dict(schema["action"])
            with self.transport.clone_session() as probe:
                probe.connect()
                res["ws_ok"] = True
            with contextlib.suppress(OpenEnvError):
                res["mcp_tools"] = [t["name"] for t in self.transport.mcp_list_tools()]
            res["enumerable_tasks"] = self.transport.has_enumerable_tasks(refresh=True)
            if res["enumerable_tasks"]:
                res["splits"] = self.transport.list_splits()
            res["ok"] = bool(res["ws_ok"])
        except Exception as exc:
            logger.debug("OpenEnv health check failed for %s: %s", self.spec.raw, exc)
            res["error"], res["ok"] = f"{type(exc).__name__}: {exc}", False
        return res

    def _select_split(self, splits: Sequence[Mapping[str, Any]]) -> str | None:
        names = [
            str(s.get("name") or s.get("split") or "").strip()
            for s in splits
            if (s.get("name") or s.get("split"))
        ]
        return (
            None
            if not names
            else (
                self._split
                if (self._split and self._split in names)
                else ("train" if "train" in names else names[0])
            )
        )

    def tasks(self) -> list[EnvironmentTask]:
        if self._cached_tasks is not None:
            return list(self._cached_tasks)
        self._probe_server_once()
        out: list[EnvironmentTask] = []
        if self.has_enumerable_tasks():
            sname = self._select_split(self.list_splits())
            if sname:
                raw_tasks = (
                    (
                        self.transport.get_task_range(sname, 0, self._max_tasks)
                        or self.transport.list_tasks(sname)[: self._max_tasks]
                    )
                    if self._max_tasks is not None
                    else self.transport.list_tasks(sname)
                )
                for idx, item in enumerate(raw_tasks):
                    prompt = (
                        item.get("prompt") or item.get("instruction") or item.get("question") or ""
                    )
                    di = item.get("index")
                    meta = {
                        k: v
                        for k, v in item.items()
                        if k not in ("prompt", "instruction", "question", "answer", "system_prompt")
                    }
                    meta.update(
                        {
                            "openenv_split": sname,
                            "openenv_task_index": int(di)
                            if isinstance(di, int) and not isinstance(di, bool)
                            else idx,
                            "openenv_enumerable": True,
                        }
                    )
                    out.append(
                        EnvironmentTask(
                            task_id=str(item.get("task_id") or item.get("id") or f"{sname}_{idx}"),
                            prompt=prompt if isinstance(prompt, (str, list)) else str(prompt),
                            answer=item.get("answer") if "answer" in item else item.get("solution"),
                            metadata=meta,
                            system_prompt=str(item["system_prompt"])
                            if item.get("system_prompt")
                            else None,
                        )
                    )
        if not out:
            count = (
                min(self._max_tasks, self._num_episodes) if self._max_tasks else self._num_episodes
            )
            base_prompt = (
                f"{self.description}\n{_DEFAULT_EPISODE_PROMPT}"
                if self.description
                else _DEFAULT_EPISODE_PROMPT
            )
            out = [
                EnvironmentTask(
                    task_id=f"episode_{i}",
                    prompt=base_prompt,
                    metadata={
                        "seed": self._base_seed + i,
                        "episode_index": i,
                        "openenv_enumerable": False,
                    },
                )
                for i in range(count)
            ]
        self._cached_tasks = out
        return list(out)

    def _record_failure(self, state: dict[str, Any], exc: Exception, *, stage: str) -> None:
        state["failure"] = exc
        cause = type(exc).__name__
        self.task_causes[cause] += 1
        logger.warning(
            "OpenEnv environment %s failed during %s (%s: %s); rollout marked unscorable (NaN).",
            self.name,
            stage,
            cause,
            str(exc).splitlines()[0] if str(exc) else "",
        )

    def _reset_session(self, session: OpenEnvTransport, reset_kwargs: Mapping[str, Any]) -> Any:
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
                _raise_refusal(
                    (
                        f"The environment server at {session._where()} is full ({limit} at "
                        "once). Raise MAX_CONCURRENT_ENVS or lower batch/accumulation size."
                    ),
                    code="refused",
                )

    def reset(self, task: EnvironmentTask | Mapping[str, Any]) -> dict[str, Any]:
        self._probe_server_once()
        session = self.transport.clone_session()
        state: dict[str, Any] = {
            "session": session,
            "task": task,
            "turns": 0,
            "tool_calls": 0,
            "done": False,
            "last_observation": {},
            "last_reward": None,
            "cumulative_reward": 0.0,
            "failure": None,
            "initial_messages": None,
        }
        meta = task.metadata if isinstance(task, EnvironmentTask) else dict(task)
        reset_kw: dict[str, Any] = {
            **({"seed": int(meta["seed"])} if meta.get("seed") is not None else {}),
            **({"episode_id": str(meta["episode_id"])} if meta.get("episode_id") else {}),
        }
        if (
            meta.get("openenv_enumerable")
            and meta.get("openenv_split") is not None
            and meta.get("openenv_task_index") is not None
        ):
            reset_kw["split"], reset_kw["index"] = (
                str(meta["openenv_split"]),
                int(meta["openenv_task_index"]),
            )
        try:
            if self._use_http_mcp:
                sid = session.mcp_create_session()
                if sid:
                    session.connect(session_id=sid)
            res = self._reset_session(session, reset_kw)
        except ActuatorRefusal:
            session.close()
            raise
        except Exception as exc:
            self._record_failure(state, exc, stage="reset")
            session.close()
            state["session"], state["done"] = None, True
            return state
        state["last_observation"], state["done"] = res.observation, bool(res.done)
        if res.reward is not None:
            state["last_reward"], state["cumulative_reward"] = (
                float(res.reward),
                state["cumulative_reward"] + float(res.reward),
            )
        obs_text = _format_observation(res.observation)
        raw_p = None if isinstance(task, EnvironmentTask) else task.get("prompt")
        base_msgs = (
            task.to_messages()
            if isinstance(task, EnvironmentTask)
            else (
                list(raw_p)
                if isinstance(raw_p, list)
                else ([{"role": "user", "content": str(raw_p)}] if raw_p else [])
            )
        )
        if not obs_text:
            state["initial_messages"] = base_msgs or None
        elif not bool(meta.get("openenv_enumerable")) or not base_msgs:
            state["initial_messages"] = [
                *(m for m in base_msgs if m.get("role") == "system"),
                {"role": "user", "content": obs_text},
            ]
        else:
            last_c = str(base_msgs[-1].get("content", "")).strip()
            state["initial_messages"] = (
                [*base_msgs[:-1], {**base_msgs[-1], "content": f"{last_c}\n\n{obs_text}".strip()}]
                if obs_text.strip() not in last_c
                else base_msgs
            )
        return state

    def _finalize_reward(self, state: dict[str, Any], step_reward: float | None) -> float:
        if state.get("failure") is not None:
            return math.nan
        if step_reward is not None:
            return float(step_reward)
        if state.get("last_reward") is not None:
            return float(state["last_reward"])
        session = state.get("session")
        if session is not None:
            with contextlib.suppress(Exception):
                srv_r = session.state().get("reward")
                if srv_r is not None:
                    return float(srv_r)
        self.task_causes["NoReward"] += 1
        return math.nan

    def _step_mcp_tools(
        self, state: dict[str, Any], session: OpenEnvTransport, calls: Sequence[ToolCall]
    ) -> StepResult:
        results = []
        step_reward = None
        for call in calls:
            if self._use_http_mcp:
                payload = session.mcp_call_tool(call.name, call.arguments)
                cur_r = (
                    _coerce_reward(payload.get("reward")) if isinstance(payload, Mapping) else None
                )
                cur_done = (
                    bool(payload.get("done", False)) if isinstance(payload, Mapping) else False
                )
            else:
                st = session.step(
                    {"type": "call_tool", "tool_name": call.name, "arguments": dict(call.arguments)}
                )
                payload = st.observation
                cur_r = st.reward
                cur_done = st.done
            results.append(_format_tool_result(call, payload))
            if cur_r is not None:
                step_reward = float(cur_r)
                state["last_reward"], state["cumulative_reward"] = (
                    step_reward,
                    state["cumulative_reward"] + step_reward,
                )
            if cur_done:
                state["done"] = True
                break
        is_done = bool(state["done"] or state["turns"] >= self.max_turns)
        reward = (
            self._finalize_reward(state, step_reward)
            if is_done
            else (math.nan if step_reward is None else step_reward)
        )
        obs = "\n".join(
            f'<tool_response name="{r.name}">{r.content}</tool_response>' for r in results
        )
        return StepResult(
            observation=obs,
            reward=reward,
            done=is_done,
            tool_results=results,
            info={"turns": state["turns"]},
        )

    def _resolve_action_payload(self, response: str, calls: Sequence[ToolCall]) -> dict[str, Any]:
        if len(calls) == 1 and calls[0].name in ("step", "act"):
            raw_args = dict(calls[0].arguments)
            props = (
                self._action_schema.get("properties")
                if isinstance(self._action_schema, Mapping)
                else None
            )
            if (
                calls[0].name == "act"
                and list(raw_args.keys()) == ["action"]
                and isinstance(raw_args["action"], str)
                and isinstance(props, Mapping)
                and props
                and "action" not in props
            ):
                return _response_to_action(raw_args["action"], self._action_schema)
            return raw_args
        return _response_to_action(response, self._action_schema)

    def step(
        self, state: dict[str, Any], response: str, tool_calls: Sequence[ToolCall] | None = None
    ) -> StepResult:
        state["turns"] += 1
        if state.get("failure") is not None:
            return StepResult(observation="", reward=math.nan, done=True)
        session = state.get("session")
        if session is None:
            self._record_failure(
                state, OpenEnvSessionLostError("OpenEnv episode session is closed."), stage="step"
            )
            return StepResult(observation="", reward=math.nan, done=True)
        if state.get("done"):
            return StepResult(observation="", reward=self._finalize_reward(state, None), done=True)
        calls = list(tool_calls) if tool_calls else parse_tool_calls(response)
        is_mcp = bool(self._mcp_tool_names or self._use_http_mcp)
        if not calls and is_mcp:
            state["done"] = True
            return StepResult(
                observation="",
                reward=self._finalize_reward(state, None) if state["tool_calls"] else 0.0,
                done=True,
                info={"turns": state["turns"]},
            )
        state["tool_calls"] += 1
        try:
            if calls and is_mcp:
                return self._step_mcp_tools(state, session, calls)
            step_res = session.step(self._resolve_action_payload(response, calls))
        except Exception as exc:
            self._record_failure(state, exc, stage="step")
            return StepResult(
                observation="",
                reward=math.nan,
                done=True,
                info={"error": str(exc), "turns": state["turns"]},
            )
        state["last_observation"], state["done"] = step_res.observation, bool(step_res.done)
        if step_res.reward is not None:
            state["last_reward"], state["cumulative_reward"] = (
                float(step_res.reward),
                state["cumulative_reward"] + float(step_res.reward),
            )
        is_done = bool(step_res.done or state["turns"] >= self.max_turns)
        reward = (
            self._finalize_reward(state, step_res.reward)
            if is_done
            else (math.nan if step_res.reward is None else float(step_res.reward))
        )
        return StepResult(
            observation=_format_observation(step_res.observation),
            reward=reward,
            done=is_done,
            info={"turns": state["turns"], "metadata": step_res.metadata},
        )

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        if not isinstance(state, dict) or state.get("failure") is not None:
            return math.nan
        return (
            float(self.step(state, completion_text(completion)).reward)
            if (state.get("turns", 0) == 0 and not state.get("done"))
            else self._finalize_reward(state, None)
        )

    def close_episode(self, state: Any) -> None:
        if isinstance(state, dict):
            session = state.pop("session", None)
            if isinstance(session, OpenEnvTransport):
                session.close()

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> OpenEnvAdapter:
        self.transport.__enter__()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def reward_func(self) -> Callable[..., list[float]]:
        adapter = self

        def reward(
            completions: list[Any],
            prompts: list[Any] | None = None,
            environments: Sequence[Any] | None = None,
            **columns: Any,
        ) -> list[float]:
            first_batch = adapter.task_answers == 0
            before = Counter(adapter.task_causes)
            values = []
            if environments is not None:
                values = [
                    float(g(completions[i] if i < len(completions) else ""))
                    if callable(g := getattr(e, "_score_episode", None))
                    else math.nan
                    for i, e in enumerate(environments)
                ]
            else:
                for i, comp in enumerate(completions):
                    row: dict[str, Any] = {
                        **(
                            {"prompt": prompts[i]}
                            if prompts is not None and i < len(prompts)
                            else {}
                        ),
                        **{
                            k: vals[i]
                            for k, vals in columns.items()
                            if isinstance(vals, Sequence)
                            and not isinstance(vals, (str, bytes))
                            and i < len(vals)
                        },
                    }
                    state = adapter.reset(row)
                    try:
                        values.append(float(adapter.score(state, comp, row)))
                    finally:
                        adapter.close_episode(state)
            failed = sum(1 for v in values if math.isnan(v))
            adapter.task_answers += len(values)
            setattr(reward, "task_answers", adapter.task_answers)
            log_metric = columns.get("log_metric")
            if callable(log_metric) and values:
                log_metric(_UNSCORED_SHARE, failed / len(values))
            if first_batch and values and failed == len(values):
                summary = ", ".join(
                    f"{k} {c}" for k, c in sorted((adapter.task_causes - before).items())
                )
                raise ActuatorRefusal(
                    (
                        "No answer of training's first step could be scored by OpenEnv "
                        f"environment {adapter.name!r}; all {len(values)} failed ({summary}). "
                        "Check that the server is reachable."
                    )
                )
            return values

        reward.__name__ = f"openenv_{re.sub(r'[^a-zA-Z0-9_]', '_', self.name).strip('_') or 'env'}"
        setattr(reward, "task_answers", 0)
        setattr(reward, "task_causes", adapter.task_causes)
        return reward

    def _resolved_mcp_tool_specs(self) -> list[dict[str, Any]]:
        specs = []
        seen = set()
        fallbacks = [
            {
                "name": n,
                "description": f"Invoke the {n} MCP tool.",
                "input_schema": {"type": "object", "properties": {}},
            }
            for n in sorted(self._mcp_tool_names)
        ]
        for entry in (*self._mcp_tools, *self.tools_schema, *fallbacks):
            norm = _normalize_tool_entry(entry)
            if norm is not None and norm["name"] not in seen:
                seen.add(norm["name"])
                specs.append(norm)
        return specs

    def trl_environment_factory(self) -> Callable[[], Any]:
        parent = self
        if (
            not self._probed
            and not self._mcp_tools
            and not self.tools_schema
            and not self._mcp_tool_names
        ):
            with contextlib.suppress(OpenEnvError):
                self._probe_server_once()

        class _TRLOpenEnv:
            def __init__(self) -> None:
                self._state: dict[str, Any] | None = None

            def reset(self, **kwargs: Any) -> str:
                if self._state is not None:
                    parent.close_episode(self._state)
                self._state = parent.reset(kwargs)
                if self._state.get("failure") is not None:
                    return f"Environment reset failed: {self._state['failure']}"
                obs = _format_observation(self._state.get("last_observation", {}))
                prompt = kwargs.get("prompt")
                last = prompt[-1].get("content") if isinstance(prompt, list) and prompt else prompt
                return ("\n\n" + obs) if (obs and isinstance(last, str) and last.strip()) else obs

            def _score_episode(self, completion: Any = "") -> float:
                if self._state is None:
                    return math.nan
                try:
                    st = self._state
                    return (
                        0.0
                        if (
                            st.get("failure") is None
                            and not st.get("tool_calls")
                            and not st.get("done")
                        )
                        else parent.score(st, completion, st.get("task"))
                    )
                finally:
                    parent.close_episode(self._state)
                    self._state = None

            def __del__(self) -> None:
                if self._state is not None and not sys.is_finalizing():
                    with contextlib.suppress(Exception):
                        parent.close_episode(self._state)
                self._state = None

        attached = 0
        reserved = {"reset", "get_reward"}
        for spec in self._resolved_mcp_tool_specs():
            safe = _safe_ident(spec["name"], reserved, prefix="tool", strip_leading=True)
            if safe:
                setattr(
                    _TRLOpenEnv,
                    safe,
                    _make_mcp_tool_method(
                        parent, spec["name"], safe, spec["description"], spec["input_schema"]
                    ),
                )
                attached += 1
        if attached == 0:

            def act(self_env: Any, action: str) -> str:
                """Send an action string or JSON payload to the OpenEnv server and observe the result.

                Args:
                    action: Text, code, or JSON object conforming to the environment's action format.
                """
                if self_env._state is None:
                    self_env._state = parent.reset({})
                res = parent.step(self_env._state, action)
                return (
                    f"Error: {res.info.get('error', 'environment step failed')}"
                    if self_env._state.get("failure") is not None
                    else res.observation
                )

            act.__annotations__ = {"action": str, "return": str}
            setattr(_TRLOpenEnv, "act", act)
        return _TRLOpenEnv


def openenv_unavailable(spec: str) -> str | None:
    """Return a plain-English refusal sentence if ``spec`` cannot run here, else ``None``."""
    try:
        parsed = parse_openenv_spec(spec)
    except ActuatorRefusal as exc:
        return str(exc)
    missing = [p for p in ("websockets", "httpx") if importlib.util.find_spec(p) is None]
    if missing:
        return (
            f"transform.environment: {spec} uses the OpenEnv protocol, which requires "
            f"{' and '.join(missing)} (not installed here). Install with: "
            f"{install_command('openenv')}."
        )
    if parsed.transport_kind == "docker":
        err = check_docker_available()
        if err is not None:
            return f"transform.environment: {spec}: {err}"
    return None


def load_openenv_environment(spec: str, **kwargs: Any) -> OpenEnvAdapter:
    """Load an ``openenv:...`` specification into a unified :class:`OpenEnvAdapter`."""
    return OpenEnvAdapter(parse_openenv_spec(spec), **kwargs)
