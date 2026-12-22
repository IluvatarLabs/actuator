"""Docker isolation network, capture relay container, hardened compose overlay, and cleanup."""

from __future__ import annotations

import contextlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.trl._harbor_sandbox_audit import (
    _CONTAINER_PATCH_MOUNT,
    SandboxSecurityError,
    ensure_secure_dir,
    validate_harness_patch_dir,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import HarnessTarget

ISOLATION_POLICY = "actuator.task-isolation/2"
TASK_CAP_DROP: tuple[str, ...] = ("MKNOD", "NET_RAW", "SETPCAP", "SYS_CHROOT")
RELAY_IMAGE = (
    "gogost/gost:3.2.7-nightly.20260602"
    "@sha256:afc0137758ab4ce399d47a299f9abbacbf522b52a17e59cbb4b4e7a1a66e9196"
)

_RELAY_ALIAS = "actuator-relay"
_RELAY_PORT = 8080
_RELAY_SOCKET = "capture.sock"
_MIN_DOCKER = (28, 0)
_ISOLATED_GATEWAY_OPTION = "com.docker.network.bridge.gateway_mode_ipv4"
_POOL_EXHAUSTED_MARKERS: tuple[str, ...] = (
    "all predefined address pools have been fully subnetted",
    "could not find an available, non-overlapping",
)
_POOL_RETRY_S = 1800.0
_TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"
_INTERNAL_HEALTH_HEADER = "x-actuator-internal-health"
_SAFE_DOCKER_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _refuse_container_runs() -> None:
    from actuator.harness.contracts import container_runs_refusal

    refusal = container_runs_refusal()
    if refusal is not None:
        raise ActuatorRefusal(refusal + " Nothing was run.", code="container_runs_unsupported")


def _docker_server_version(docker: str) -> tuple[int, int] | None:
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
    return (int(found.group(1)), int(found.group(2))) if (proc.returncode == 0 and found) else None


def _network_is_isolated(docker: str, name: str) -> tuple[bool, str]:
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
        str(c.get("Gateway") or "")
        for c in (ipam.get("Config") or [])
        if isinstance(c, Mapping) and str(c.get("Gateway") or "").strip()
    ]
    seen = (
        f"internal={info.get('Internal')}, gateway mode="
        f"{options.get(_ISOLATED_GATEWAY_OPTION)!r}, gateway addresses={gateways}, IPv6="
        f"{info.get('EnableIPv6')}"
    )
    ok = (
        info.get("Internal") is True
        and options.get(_ISOLATED_GATEWAY_OPTION) == "isolated"
        and not gateways
        and not info.get("EnableIPv6")
    )
    return ok, seen


def create_run_network(run_id: str, *, wait_s: float = _POOL_RETRY_S) -> str:
    """Create the isolated internal Docker network shared by one rollout batch."""
    _refuse_container_runs()
    if not _SAFE_DOCKER_IDENT_RE.fullmatch(run_id):
        raise SandboxSecurityError(
            f"invalid run_id {run_id!r} for a Docker network label",
            violations=(f"unsafe run_id label: {run_id!r}",),
        )
    docker = shutil.which("docker")
    if docker is None:
        raise ActuatorRefusal(
            (
                "Docker is not installed or not on PATH, so no task container can run. "
                "Nothing was run."
            ),
            code="docker_unavailable",
        )
    version = _docker_server_version(docker)
    needed = ".".join(map(str, _MIN_DOCKER))
    if version is None or version < _MIN_DOCKER:
        found = (
            "an unknown version (is Docker running?)"
            if version is None
            else ".".join(map(str, version))
        )
        raise ActuatorRefusal(
            (
                f"Agent tasks need Docker Engine {needed} or newer; this Docker is {found}. "
                "Nothing was run."
            ),
            code="docker_too_old",
        )

    name = f"actuator-{run_id}"
    give_up_at = time.monotonic() + wait_s
    told = False
    while True:
        proc = subprocess.run(
            [
                docker,
                "network",
                "create",
                "--driver",
                "bridge",
                "--internal",
                "--ipv6=false",
                "--opt",
                f"{_ISOLATED_GATEWAY_OPTION}=isolated",
                "--label",
                f"actuator.run_id={run_id}",
                name,
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode == 0:
            break
        said = " ".join((proc.stderr or proc.stdout or "").split())
        exhausted = any(m in said for m in _POOL_EXHAUSTED_MARKERS)
        if not exhausted or time.monotonic() >= give_up_at:
            hint = (
                " Remove unused networks with `docker network prune`."
                if exhausted
                else " Check that Docker is running."
            )
            raise ActuatorRefusal(
                (
                    f"Docker could not create the batch network ({said[-300:]}).{hint} "
                    "Nothing was run."
                ),
                code="docker_network_unavailable",
            )
        if not told:
            print(
                (
                    "actuator: Docker has no free network address range; waiting up to "
                    f"{wait_s / 60:.0f} minutes ..."
                ),
                file=sys.stderr,
                flush=True,
            )
            told = True
        time.sleep(random.uniform(5.0, 15.0))
    isolated, seen = _network_is_isolated(docker, name)
    if not isolated:
        subprocess.run(
            [docker, "network", "rm", name], capture_output=True, timeout=30, check=False
        )
        raise ActuatorRefusal(
            f"Docker made network {name} reachable from this computer ({seen}). Nothing was run.",
            code="docker_network_unavailable",
        )
    return name


def _ensure_relay_image(docker: str) -> None:
    if (
        subprocess.run(
            [docker, "image", "inspect", RELAY_IMAGE], capture_output=True, timeout=60, check=False
        ).returncode
        == 0
    ):
        return
    print(
        "actuator: downloading the relay image (one time, ~50 MB) ...", file=sys.stderr, flush=True
    )
    pulled = subprocess.run(
        [docker, "pull", "--quiet", RELAY_IMAGE],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if pulled.returncode != 0:
        said = " ".join((pulled.stderr or pulled.stdout or "").split())[-300:]
        raise ActuatorRefusal(
            f"Could not download relay image {RELAY_IMAGE} ({said}). Nothing was run.",
            code="relay_unavailable",
        )


def stop_capture_relay(run_id: str) -> None:
    """Remove the batch's relay container if present."""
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


def start_capture_relay(run_id: str, network: str, socket_path: Path, *, health_token: str) -> str:
    """Start the batch's relay container and return the URL task containers use for the model."""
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
            (
                "Docker is not installed or not on PATH, so no task container can run. "
                "Nothing was run."
            ),
            code="docker_unavailable",
        )
    _ensure_relay_image(docker)
    confined = [
        "--label",
        f"actuator.run_id={run_id}",
        "--network",
        network,
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
    ]
    started = subprocess.run(
        [
            docker,
            "run",
            "--detach",
            "--name",
            f"actuator-relay-{run_id}",
            *confined,
            "--network-alias",
            _RELAY_ALIAS,
            "--pids-limit",
            "64",
            "--memory",
            "64m",
            "--memory-swap",
            "64m",
            "--volume",
            f"{socket_path.parent}:/relay:ro",
            RELAY_IMAGE,
            "-L",
            f"tcp://:{_RELAY_PORT}",
            "-F",
            f"unix:///relay/{socket_path.name}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if started.returncode != 0:
        said = " ".join((started.stderr or started.stdout or "").split())[-300:]
        raise ActuatorRefusal(
            f"Docker could not start the capture relay ({said}). Nothing was run.",
            code="relay_unavailable",
        )
    url = f"http://{_RELAY_ALIAS}:{_RELAY_PORT}"
    said = ""
    for _ in range(10):
        check = subprocess.run(
            [
                docker,
                "run",
                "--rm",
                *confined,
                "--pids-limit",
                "16",
                "--memory",
                "32m",
                "--entrypoint",
                "wget",
                RELAY_IMAGE,
                "-q",
                "-O",
                "/dev/null",
                "-T",
                "5",
                "--header",
                f"{_INTERNAL_HEALTH_HEADER}: {health_token}",
                f"{url}/health",
            ],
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
        (
            "Task containers could not reach the model through Actuator's relay ("
            f"{said or 'no answer'}). Nothing was run."
        ),
        code="relay_unavailable",
    )


def build_hardened_compose_overlay(
    target: HarnessTarget,
    *,
    run_id: str,
    run_network: str,
    harness_patch_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Build the hardened Docker Compose overlay every trial runs with."""
    net = str(run_network).strip()
    if (
        not net
        or net.lower() in {"host", "none", "bridge"}
        or not _SAFE_DOCKER_IDENT_RE.fullmatch(net)
    ):
        raise SandboxSecurityError(
            f"invalid or unsafe Docker network {run_network!r}",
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
        main_svc["volumes"] = [
            f"{validate_harness_patch_dir(harness_patch_dir)}:{_CONTAINER_PATCH_MOUNT}:ro"
        ]
    return {
        "services": {"main": main_svc},
        "networks": {"default": {"name": net, "external": True}},
    }


def ensure_network_isolation_probe(attempts: int = 3) -> None:
    """Verify Harbor's Docker network-isolation check passes up front with retries."""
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
        (
            f"Docker could not confirm network isolation after {max(1, attempts)} attempts. "
            "Nothing was run."
        ),
        code="docker_network_isolation_unavailable",
    )


@contextlib.contextmanager
def stop_cleanly_on_sigterm() -> Iterator[None]:
    """Ensure SIGTERM runs block cleanup before exiting when on the main thread."""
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
    """Create a ``0700`` trial staging dir under ``ACTUATOR_TASKS_PARENT`` or the temp folder."""
    base = parent
    if base is None:
        env_parent = os.environ.get(_TASKS_PARENT_ENV)
        if env_parent:
            base = ensure_secure_dir(Path(env_parent))
    folder = Path(
        tempfile.mkdtemp(
            prefix=f"actuator-tasks-{run_id[:16]}-", dir=str(base) if base is not None else None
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
    """Remove Compose projects in ``trials_dir`` and every container/network labelled with ``run_id``."""
    if trials_dir is not None:
        with contextlib.suppress(Exception):
            from actuator.cli.launch import remove_task_containers

            remove_task_containers(trials_dir, run_id=run_id)
    executable = shutil.which(docker_bin)
    if executable is None or not _SAFE_DOCKER_IDENT_RE.fullmatch(run_id):
        return
    try:
        listed = subprocess.run(
            [executable, "ps", "--all", "--quiet", "--filter", f"label=actuator.run_id={run_id}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        cids = [ln.strip() for ln in listed.stdout.splitlines() if ln.strip()]
        if cids:
            subprocess.run(
                [executable, "rm", "--force", "--volumes", *cids],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        candidate_nets: list[str] = []
        net_list = subprocess.run(
            [executable, "network", "ls", "--quiet", "--filter", f"label=actuator.run_id={run_id}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if net_list.returncode == 0:
            candidate_nets.extend(nid for ln in net_list.stdout.splitlines() if (nid := ln.strip()))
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
