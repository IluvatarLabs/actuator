"""``actuator.probes`` — deterministic probe packs, RL environments, and LLM judges."""

from __future__ import annotations

import importlib
import logging
from importlib import metadata
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs import (
    BUILTIN_ENV_NAMES as BUILTIN_ENV_NAMES,
    EnvironmentTask as EnvironmentTask,
    RolloutEnvironment as RolloutEnvironment,
    list_environments as list_environments,
    load_environment as load_environment,
)
from actuator.probes.pack import Probe as Probe, ProbePack as ProbePack, read_pack

_LAZY: dict[str, tuple[str, str]] = {
    "JudgeConfig": ("actuator.probes.judge", "JudgeConfig"),
    "LLMJudge": ("actuator.probes.judge", "LLMJudge"),
    "judge_reward": ("actuator.probes.judge", "judge_reward"),
    "BUILTIN_VERIFIER_NAMES": ("actuator.probes.verifiers", "BUILTIN_VERIFIER_NAMES"),
    "AnswerEquivalenceJudge": ("actuator.probes.verifiers", "AnswerEquivalenceJudge"),
    "AnswerJudge": ("actuator.probes.verifiers", "AnswerJudge"),
    "connect_answer_judge": ("actuator.probes.verifiers", "connect_answer_judge"),
    "load_verifier": ("actuator.probes.verifiers", "load_verifier"),
}
_LOG = logging.getLogger(__name__)
PACKS_ROOT = Path(__file__).resolve().parent / "packs"
SHIPPED_PACKS: tuple[str, ...] = ("format-invariants", "gsm8k-mini", "refusals")


def _discover_probe_packs() -> dict[str, Path]:
    dirs = {name: PACKS_ROOT / name for name in SHIPPED_PACKS if (PACKS_ROOT / name).is_dir()}
    try:
        entries = metadata.entry_points(group="actuator.probes")
    except Exception as exc:
        _LOG.debug("Failed to query actuator.probes entry points: %s", exc)
        return dict(sorted(dirs.items()))
    for ep in entries:
        try:
            loaded = ep.load()
        except Exception as exc:
            _LOG.debug("Skipping broken probe pack plugin %s: %s", getattr(ep, "name", ep), exc)
            continue
        items = loaded.items() if isinstance(loaded, dict) else [(ep.name, loaded)]
        for name, raw in items:
            if isinstance(raw, (str, Path)) and Path(raw).is_dir():
                dirs.setdefault(str(name), Path(raw))
    return dict(sorted(dirs.items()))


_REGISTERED = _discover_probe_packs()
PACK_NAMES: tuple[str, ...] = tuple(_REGISTERED)


class UnknownProbePack(ActuatorRefusal, KeyError):
    def __str__(self) -> str:
        return self.args[0] if self.args else ""


def pack_dir(name: str) -> Path:
    if name not in _REGISTERED:
        raise UnknownProbePack(f"unknown probe pack {name!r}; installed: {list(PACK_NAMES)}")
    return _REGISTERED[name]


def load_pack(name: str) -> ProbePack:
    return read_pack(pack_dir(name))


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module 'actuator.probes' has no attribute {name!r}")
    return getattr(importlib.import_module(target[0]), target[1])


__all__ = sorted(
    {
        "BUILTIN_ENV_NAMES",
        "EnvironmentTask",
        "PACKS_ROOT",
        "PACK_NAMES",
        "Probe",
        "ProbePack",
        "RolloutEnvironment",
        "UnknownProbePack",
        "list_environments",
        "load_environment",
        "load_pack",
        "pack_dir",
        "read_pack",
        *_LAZY,
    }
)
