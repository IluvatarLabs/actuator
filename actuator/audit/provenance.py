"""Reproducible, secret-safe run provenance (pure stdlib, never captures env)."""

from __future__ import annotations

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

from actuator.audit.evidence import digest_bytes


def _canon(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return {"non_finite_float": repr(v)}
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Path):
        return str(v)
    if is_dataclass(v) and not isinstance(v, type):
        return _canon(asdict(v))
    if isinstance(v, Mapping):
        return {str(k): _canon(val) for k, val in sorted(v.items(), key=lambda p: str(p[0]))}
    if isinstance(v, (list, tuple)):
        return [_canon(i) for i in v]
    if isinstance(v, (set, frozenset)):
        return sorted(
            (_canon(i) for i in v), key=lambda x: json.dumps(x, sort_keys=True, default=str)
        )
    mod = getattr(v, "__module__", type(v).__module__)
    name = getattr(v, "__qualname__", type(v).__qualname__)
    return (
        {"callable": f"{mod}.{name}"} if callable(v) else {"type": f"{mod}.{name}", "repr": repr(v)}
    )


def config_digest(config: Mapping[str, Any]) -> str:
    raw = json.dumps(_canon(config), allow_nan=False, separators=(",", ":"), sort_keys=True)
    return digest_bytes(raw.encode())


@lru_cache(maxsize=32)
def _git_cached(cwd_text: str) -> tuple[str | None, bool | None, str | None]:
    def run(*args: str) -> str | None:
        cmd = ["git", "--no-optional-locks", "-C", cwd_text, *args]
        try:
            p = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=2.0)
        except (OSError, subprocess.SubprocessError):
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    root = run("rev-parse", "--show-toplevel")
    if not root:
        return None, None, None
    st = run("status", "--porcelain", "--untracked-files=normal")
    return run("rev-parse", "--verify", "HEAD"), None if st is None else bool(st), root


@lru_cache(maxsize=1)
def _pkgs() -> dict[str, str]:
    found = {
        str(d.metadata["Name"]): str(d.version)
        for d in metadata.distributions()
        if d.metadata.get("Name")
    }
    return dict(sorted(found.items(), key=lambda kv: kv[0].lower()))


@dataclass(frozen=True)
class RunProvenance:
    config_sha256: str
    code: Mapping[str, Any]
    environment: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def capture_run_provenance(config: Mapping[str, Any]) -> RunProvenance:
    root = Path.cwd().resolve()
    sha, dirty, git_root = _git_cached(str(root))
    env = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cwd": str(root),
        "packages": _pkgs(),
    }
    return RunProvenance(config_digest(config), {"sha": sha, "dirty": dirty, "root": git_root}, env)
