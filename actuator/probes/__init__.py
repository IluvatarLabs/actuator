"""``actuator.probes`` — deterministic probe packs, RL environments, and LLM judges.

Shipped probe packs live under ``packs/`` and are declared in
:mod:`actuator.probes.manifest`. Optional third-party probe pack distributions
may also advertise directories via the ``actuator.probes`` entry-point group.

``PACK_NAMES``, :func:`pack_dir`, :func:`load_pack`, and :func:`load_pack_from`
provide stdlib-only pack loading with SHA-256 prompt integrity verification.
"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path

from actuator.errors import ActuatorRefusal
from actuator.probes.envs import (
    BUILTIN_ENV_NAMES,
    EnvironmentTask,
    RolloutEnvironment,
    list_environments,
    load_environment,
)
from actuator.probes.judge import JudgeConfig, LLMJudge, judge_reward
from actuator.probes.manifest import PACKS_ROOT, SHIPPED_PACKS
from actuator.probes.pack import (
    PackScore,
    Probe,
    ProbePack,
    Provenance,
    Rubric,
    read_pack,
    sha256_of,
)
from actuator.probes.verifiers import (
    BUILTIN_VERIFIER_NAMES,
    extract_committed_answer,
    list_verifiers,
    load_verifier,
    multidoc_reward_fn,
    score_multidoc_response,
)

__all__ = [
    "BUILTIN_ENV_NAMES",
    "BUILTIN_VERIFIER_NAMES",
    "PACKS_ROOT",
    "PACK_NAMES",
    "EnvironmentTask",
    "JudgeConfig",
    "LLMJudge",
    "PackScore",
    "Probe",
    "ProbePack",
    "Provenance",
    "RolloutEnvironment",
    "Rubric",
    "UnknownProbePack",
    "extract_committed_answer",
    "judge_reward",
    "list_environments",
    "list_verifiers",
    "load_environment",
    "load_pack",
    "load_pack_from",
    "load_verifier",
    "multidoc_reward_fn",
    "pack_dir",
    "read_pack",
    "score_multidoc_response",
    "sha256_of",
]


def _discover_probe_packs() -> dict[str, Path]:
    """Discover shipped probe packs plus any third-party ``actuator.probes`` entry points."""
    dirs: dict[str, Path] = {}
    for name in SHIPPED_PACKS:
        candidate = PACKS_ROOT / name
        if candidate.is_dir():
            dirs[name] = candidate
    try:
        entries = metadata.entry_points(group="actuator.probes")
    except Exception:  # noqa: BLE001 - malformed metadata never breaks built-in packs
        entries = ()
    for ep in entries:
        try:
            loaded = ep.load()
        except Exception:  # noqa: BLE001 - isolate broken third-party plugins
            continue
        if isinstance(loaded, dict):
            for name, raw_path in loaded.items():
                path = Path(raw_path)
                if path.is_dir():
                    dirs.setdefault(str(name), path)
        elif isinstance(loaded, (str, Path)):
            path = Path(loaded)
            if path.is_dir():
                dirs.setdefault(ep.name, path)
    return dict(sorted(dirs.items()))


_REGISTERED: dict[str, Path] = _discover_probe_packs()
PACK_NAMES: tuple[str, ...] = tuple(_REGISTERED)


class UnknownProbePack(ActuatorRefusal, KeyError):
    """Named a pack that is not installed."""

    def __str__(self) -> str:
        return self.args[0] if self.args else ""


def pack_dir(name: str) -> Path:
    """Return the directory a registered probe pack's bytes live in."""
    if name not in _REGISTERED:
        raise UnknownProbePack(
            f"unknown probe pack {name!r}; installed packs are {list(PACK_NAMES)}"
        )
    return _REGISTERED[name]


def load_pack(name: str) -> ProbePack:
    """Load a registered pack by name, verifying its committed SHA-256 digest."""
    return read_pack(pack_dir(name))


def load_pack_from(directory: str | Path) -> ProbePack:
    """Load a probe pack from any directory."""
    return read_pack(Path(directory))
