"""Reproducible, secret-safe run provenance for audit logs and receipts.

The environment record intentionally captures runtime facts and installed
package versions, not ``os.environ``: environment variables commonly contain
credentials and are not required to reproduce the Python execution surface.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any

__all__ = ["RunProvenance", "capture_run_provenance", "config_digest"]


def _canonical(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return {"non_finite_float": repr(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonical(item) for item in value]
        return sorted(
            items,
            key=lambda item: json.dumps(item, sort_keys=True, default=str),
        )
    if callable(value):
        module = getattr(value, "__module__", type(value).__module__)
        name = getattr(value, "__qualname__", type(value).__qualname__)
        return {"callable": f"{module}.{name}"}
    return {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": repr(value),
    }


def config_digest(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        _canonical(config),
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=32)
def _git_cached(cwd_text: str) -> tuple[str | None, bool | None, str | None]:
    cwd = Path(cwd_text)

    def run(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                # --no-optional-locks: provenance is a read; without it `git status`
                # refreshes the index, so every `actuator run` from inside a
                # checkout would rewrite .git/index.
                ["git", "--no-optional-locks", "-C", str(cwd), *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return completed.stdout.strip() if completed.returncode == 0 else None

    root = run("rev-parse", "--show-toplevel")
    sha = run("rev-parse", "--verify", "HEAD") if root is not None else None
    status = (
        run("status", "--porcelain", "--untracked-files=normal")
        if root is not None
        else None
    )
    return sha, None if status is None else bool(status), root


def _git(cwd: Path) -> dict[str, Any]:
    sha, dirty, root = _git_cached(str(cwd))
    return {"sha": sha, "dirty": dirty, "root": root}


@lru_cache(maxsize=1)
def _package_items() -> tuple[tuple[str, str], ...]:
    found: dict[str, str] = {}
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name")
        if name:
            found[str(name)] = str(distribution.version)
    return tuple(sorted(found.items(), key=lambda item: item[0].lower()))


def _packages() -> dict[str, str]:
    return dict(_package_items())


def _environment(cwd: Path) -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cwd": str(cwd),
        "packages": _packages(),
    }


@dataclass(frozen=True)
class RunProvenance:
    config_sha256: str
    code: Mapping[str, Any]
    environment: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "config_sha256": self.config_sha256,
            "code": dict(self.code),
            "environment": dict(self.environment),
        }


def capture_run_provenance(
    config: Mapping[str, Any], *, cwd: str | Path | None = None
) -> RunProvenance:
    root = Path.cwd() if cwd is None else Path(cwd)
    root = root.resolve()
    return RunProvenance(
        config_sha256=config_digest(config),
        code=_git(root),
        environment=_environment(root),
    )
