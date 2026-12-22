"""Shared pure-stdlib loopback port, managed-subprocess lifecycle, HTTP health, and GPU memory helpers."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.net.ssrf import is_loopback_host

logger = logging.getLogger(__name__)
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

__all__ = [
    "ManagedServerHandle",
    "assert_loopback_host",
    "assert_loopback_url",
    "find_free_local_port",
    "loopback_get_status",
    "loopback_post_json",
    "normalize_gpu_uuid",
    "pgid_alive",
    "query_gpu_mem_bytes_nvidia_smi",
    "server_health",
    "spawn_managed_server",
    "stop_managed_server",
    "tail_log_file",
    "terminate_process_group",
    "wait_http_health",
]


@dataclass
class ManagedServerHandle:
    """Running loopback subprocess handle with process-group teardown."""

    proc: subprocess.Popen[Any]
    pgid: int | None
    port: int
    host: str
    base_url: str
    cmd: tuple[str, ...]
    label: str = "Managed server"
    log_path: Path | None = None
    log_fh: Any = None
    startup_s: float | None = None
    stopped: bool = False

    def __enter__(self) -> ManagedServerHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self.stopped:
            stop_managed_server(self)


def assert_loopback_host(host: str, *, label: str = "Local server") -> str:
    """Validate that ``host`` is strictly loopback and normalize ``localhost`` to ``127.0.0.1``."""
    cleaned = str(host or "").strip()
    if not is_loopback_host(cleaned, strict=True):
        raise ActuatorRefusal(
            f"{label} must bind strictly to loopback (127.0.0.1/localhost/::1), refused {host!r}.",
            code="refused",
            facts={"host": host},
        )
    return "127.0.0.1" if cleaned.lower() == "localhost" else cleaned


def assert_loopback_url(url: str, *, label: str = "Local server") -> str:
    """Validate that ``url`` targets an HTTP(S) loopback endpoint."""
    cleaned = str(url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not is_loopback_host(
        (parsed.hostname or "").strip(), strict=True
    ):
        raise ActuatorRefusal(
            f"{label} requires a loopback HTTP(S) URL, refused {url!r}.",
            code="refused",
            facts={"url": url},
        )
    return cleaned


def find_free_local_port(host: str = "127.0.0.1") -> int:
    """Allocate an ephemeral free TCP port on a loopback address."""
    bind_host = assert_loopback_host(host, label="Ephemeral port bind")
    with socket.socket(
        socket.AF_INET6 if ":" in bind_host else socket.AF_INET, socket.SOCK_STREAM
    ) as sock:
        sock.bind((bind_host, 0))
        return int(sock.getsockname()[1])


def loopback_get_status(url: str, *, timeout: float = 5.0) -> int:
    """Perform a proxy-bypassed HTTP GET against a loopback URL and return its status code."""
    with _LOOPBACK_OPENER.open(
        urllib.request.Request(assert_loopback_url(url), method="GET"), timeout=float(timeout)
    ) as resp:
        return int(resp.status)


def loopback_post_json(
    url: str, payload: Mapping[str, Any], *, timeout: float = 120.0
) -> dict[str, Any]:
    """POST JSON to a loopback HTTP endpoint bypassing ambient proxy env vars."""
    req = urllib.request.Request(
        assert_loopback_url(url),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _LOOPBACK_OPENER.open(req, timeout=float(timeout)) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def server_health(base_url: str, *, timeout_s: float = 3.0) -> bool:
    """Return True if a loopback server answers ``GET /health`` with HTTP 200."""
    try:
        return loopback_get_status(f"{base_url.rstrip('/')}/health", timeout=timeout_s) == 200
    except (urllib.error.URLError, OSError, TimeoutError, ActuatorRefusal):
        return False


def tail_log_file(log_path: Path | None, *, lines: int = 40) -> str:
    """Return the last ``lines`` lines of ``log_path``, or ``'<log unavailable>'``."""
    if log_path is None:
        return "<log unavailable>"
    try:
        return "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
        )
    except OSError as exc:
        logger.debug("Could not read server log %s: %s", log_path, exc)
        return "<log unavailable>"


def pgid_alive(pgid: int) -> bool:
    """Return True if any process in POSIX process group ``pgid`` still exists."""
    if not hasattr(os, "killpg"):
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _signal_group_or_proc(proc: subprocess.Popen[Any] | None, pgid: int | None, sig: int) -> None:
    if pgid is not None and hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, sig)
    if proc is not None and proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill() if sig == signal.SIGKILL else proc.terminate()


def _resolve_pgid(proc: subprocess.Popen[Any]) -> int | None:
    if not hasattr(os, "getpgid"):
        return None
    try:
        return os.getpgid(proc.pid)
    except OSError:
        return proc.pid


def terminate_process_group(
    proc: subprocess.Popen[Any] | None,
    pgid: int | None = None,
    *,
    grace_s: float = 15.0,
    kill_wait_s: float = 10.0,
    label: str = "Managed server",
) -> None:
    """Send SIGTERM then SIGKILL to an entire POSIX process group and verify zero survivors."""
    pgid = _resolve_pgid(proc) if (pgid is None and proc is not None) else pgid

    def _alive() -> bool:
        return (proc is not None and proc.poll() is None) or (pgid is not None and pgid_alive(pgid))

    _signal_group_or_proc(proc, pgid, signal.SIGTERM)
    deadline = time.monotonic() + float(grace_s)
    while time.monotonic() < deadline and _alive():
        time.sleep(0.15)
    if _alive():
        logger.warning(
            "%s process group %s did not exit within %.1fs; sending SIGKILL.", label, pgid, grace_s
        )
        _signal_group_or_proc(proc, pgid, signal.SIGKILL)
        kill_deadline = time.monotonic() + float(kill_wait_s)
        while time.monotonic() < kill_deadline and _alive():
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.25)
            time.sleep(0.15)
    if proc is not None and proc.poll() is None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)
    if pgid is not None and pgid_alive(pgid):
        raise RuntimeError(
            (
                f"{label} process group {pgid} survived SIGKILL; refusing to continue with "
                "orphaned processes."
            )
        )


def spawn_managed_server(
    cmd: Sequence[str],
    *,
    port: int,
    host: str = "127.0.0.1",
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    log_path: Path | None = None,
    start_new_session: bool = True,
    label: str = "Managed server",
) -> ManagedServerHandle:
    """Spawn a loopback server subprocess in its own process group."""
    bind_host = assert_loopback_host(host, label=label)
    log_fh: Any = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            list(cmd),
            stdout=log_fh if log_fh is not None else subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            start_new_session=bool(start_new_session and os.name == "posix"),
        )
    except BaseException:
        if log_fh is not None:
            with contextlib.suppress(OSError):
                log_fh.close()
        raise
    url_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    return ManagedServerHandle(
        proc=proc,
        pgid=_resolve_pgid(proc),
        port=int(port),
        host=bind_host,
        base_url=f"http://{url_host}:{int(port)}",
        cmd=tuple(str(c) for c in cmd),
        label=label,
        log_path=log_path,
        log_fh=log_fh,
    )


def stop_managed_server(
    handle: ManagedServerHandle,
    *,
    grace_s: float = 15.0,
    verify_vram: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Terminate ``handle``'s process group cleanly and run optional VRAM release verification."""
    try:
        terminate_process_group(handle.proc, handle.pgid, grace_s=grace_s, label=handle.label)
    finally:
        handle.stopped = True
        if handle.log_fh is not None:
            with contextlib.suppress(OSError):
                handle.log_fh.close()
            handle.log_fh = None
    return verify_vram() if verify_vram is not None else None


def wait_http_health(
    proc: subprocess.Popen[Any],
    health_url: str,
    *,
    timeout_s: float = 300.0,
    poll_interval_s: float = 0.25,
    request_timeout_s: float = 3.0,
    log_path: Path | None = None,
    label: str = "Managed server",
) -> float:
    """Poll ``health_url`` until HTTP 200 or ``proc`` exits; return elapsed startup seconds."""
    target = assert_loopback_url(health_url, label=label)
    t0 = time.perf_counter()
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(
                (
                    f"{label} exited prematurely with code {rc}. Log tail ({log_path}):\n"
                    f"{tail_log_file(log_path)}"
                )
            )
        try:
            if loopback_get_status(target, timeout=request_timeout_s) == 200:
                return time.perf_counter() - t0
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        time.sleep(float(poll_interval_s))
    raise TimeoutError(
        (
            f"{label} did not become healthy at {target} within {timeout_s:.0f}s.\nLog tail ("
            f"{log_path}):\n{tail_log_file(log_path)}"
        )
    )


def normalize_gpu_uuid(raw: str | None) -> str | None:
    """Normalize an NVIDIA GPU UUID string to lowercase ``gpu-<uuid>``."""
    text = str(raw or "").strip().lower()
    return None if not text else (text if text.startswith("gpu-") else f"gpu-{text}")


def query_gpu_mem_bytes_nvidia_smi(
    gpu_index: int = 0, *, gpu_uuid: str | None = None
) -> tuple[int, int] | None:
    """Return ``(free_bytes, total_bytes)`` for one NVIDIA GPU via ``nvidia-smi``, or ``None``."""
    target_uuid = normalize_gpu_uuid(gpu_uuid)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.PIPE,
            text=True,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("nvidia-smi memory probe unavailable: %s", exc)
        return None
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        row_idx = int(parts[0]) if parts[0].isdigit() else None
        if (target_uuid is not None and normalize_gpu_uuid(parts[1]) == target_uuid) or (
            target_uuid is None and row_idx == int(gpu_index)
        ):
            try:
                free_b = int(float(parts[2]) * (1024**2))
                total_b = int(float(parts[3]) * (1024**2))
            except ValueError as exc:
                logger.debug("Malformed nvidia-smi memory row %r: %s", line, exc)
                continue
            if total_b > 0:
                return free_b, total_b
    return None
