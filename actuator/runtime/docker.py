"""The ``docker`` CLI: detect, run, inspect, and clean up labelled containers."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple


class DockerStatus(NamedTuple):
    ok: bool
    version: str | None
    reason: str | None

    @property
    def release(self) -> tuple[int, int] | None:
        m = re.match(r"\s*(\d+)\.(\d+)", self.version or "")
        return (int(m[1]), int(m[2])) if m else None


def docker(*args: str, timeout: float | None = 30.0) -> subprocess.CompletedProcess[str] | None:
    exe = shutil.which("docker")
    if exe is None:
        return None
    try:
        return subprocess.run(
            [exe, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            start_new_session=True,
            env={k: v for k, v in os.environ.items() if k != "COMPOSE_FILE"},
        )
    except (OSError, subprocess.SubprocessError):
        return None


def confined(
    name: str,
    image: str,
    command: Sequence[str],
    *,
    user: str,
    options: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> list[str]:
    return [
        shutil.which("docker") or "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--user",
        user,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        *options,
        *(f"--env={k}={v}" for k, v in (env or {}).items()),
        image,
        *command,
    ]


def docker_status(*, timeout: float = 10.0) -> DockerStatus:
    if shutil.which("docker") is None:
        return DockerStatus(False, None, "missing")
    done = docker("version", "--format", "{{.Server.Version}}", timeout=timeout)
    if done is None:
        return DockerStatus(
            False, None, f"docker version failed or did not answer within {timeout:g}s"
        )
    if done.returncode == 0 and done.stdout.strip():
        return DockerStatus(True, done.stdout.strip(), None)
    lines = (done.stderr or done.stdout).strip().splitlines()
    return DockerStatus(False, None, lines[0] if lines else f"exit code {done.returncode}")


def inspect(*target: str, timeout: float = 30.0) -> Any:
    *kind, name = target
    done = docker(*kind, "inspect", "--format", "{{json .}}", name, timeout=timeout)
    if done is None or done.returncode != 0:
        return None
    try:
        return json.loads(done.stdout)
    except ValueError:
        return None


def failure(done: subprocess.CompletedProcess[str] | None) -> str | None:
    if done is None:
        return "it did not start, or did not answer in time"
    if done.returncode == 0:
        return None
    lines = done.stderr.strip().splitlines()
    return f"exited {done.returncode}" + (f": {lines[-1]}" if lines else "")


def _listed(what: str, *command: str) -> list[str]:
    done = docker(*command)
    said = failure(done)
    if said:
        print(f"actuator: could not list {what} ({said}).", file=sys.stderr)
        return []
    return done.stdout.split()


def remove_labelled(labels: Iterable[str]) -> None:
    for label in labels:
        wanted = ("--filter", f"label={label}")
        found = _listed(f"the containers of {label}", "ps", "-aq", *wanted)
        if found:
            said = failure(docker("rm", "--force", "--volumes", *found, timeout=None))
            if said:
                print(
                    f"actuator: could not remove the containers of {label} ({', '.join(found[:5])}: {said}).",
                    file=sys.stderr,
                )
        for net in _listed(f"the networks of {label}", "network", "ls", "-q", *wanted):
            said = failure(docker("network", "rm", net))
            if said and "not found" not in said.lower():
                print(f"actuator: could not remove network {net} ({said}).", file=sys.stderr)
