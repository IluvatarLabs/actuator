"""Zero-config starter RL environments and unified ``env:``/``vf:``/``harbor:``/``openenv:`` registry."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs._core_envs import (
    FormatFollowEnvironment,
    JsonSchemaEnvironment,
    MathVerifyEnvironment,
    SQLExecEnvironment,
)
from actuator.probes.envs._sci_envs import SciChemEnvironment, SciProvenanceEnvironment
from actuator.probes.envs.base import (
    EnvironmentTask as EnvironmentTask,
    RolloutEnvironment as RolloutEnvironment,
    StepResult as StepResult,
    ToolCall as ToolCall,
    ToolResult as ToolResult,
    completion_text as completion_text,
    play_task as play_task,
    strip_think_block as strip_think_block,
)
from actuator.probes.envs.countdown_code import CountdownCodeEnvironment
from actuator.probes.envs.kernel_bench import KernelBenchEnvironment
from actuator.probes.envs.python_exec import PythonExecEnvironment
from actuator.probes.envs.sci_code import SciCodeEnvironment
from actuator.probes.envs.sci_math import SciMathEnvironment
from actuator.probes.envs.tool_call import ToolCallEnvironment

_REGISTRY: dict[str, Callable[..., RolloutEnvironment]] = {
    "math-verify": MathVerifyEnvironment,
    "python-exec": PythonExecEnvironment,
    "countdown-code": CountdownCodeEnvironment,
    "json-schema": JsonSchemaEnvironment,
    "tool-call": ToolCallEnvironment,
    "sql-exec": SQLExecEnvironment,
    "format-follow": FormatFollowEnvironment,
    "sci-math": SciMathEnvironment,
    "sci-chem": SciChemEnvironment,
    "sci-code": SciCodeEnvironment,
    "sci-provenance": SciProvenanceEnvironment,
    "kernel-bench": KernelBenchEnvironment,
}
BUILTIN_ENV_NAMES: tuple[str, ...] = tuple(_REGISTRY)
_EXT = (
    ("vf:", "actuator.adapters.trl.environments", "load_verifiers_environment"),
    ("harbor:", "actuator.adapters.trl.environments", "load_harbor_environment"),
    ("openenv:", "actuator.adapters.trl.openenv", "load_openenv_environment"),
)
__all__ = sorted(
    {
        "BUILTIN_ENV_NAMES",
        "EnvironmentTask",
        "RolloutEnvironment",
        "StepResult",
        "ToolCall",
        "ToolResult",
        "completion_text",
        "list_environments",
        "load_environment",
        "play_task",
        "register_environment",
        "strip_think_block",
        *(cls.__name__ for cls in _REGISTRY.values()),
    }
)


def register_environment(name: str, factory: Callable[..., RolloutEnvironment]) -> None:
    clean = name.strip().lower()
    if not clean:
        raise ValueError("environment name must be non-empty")
    _REGISTRY[clean] = factory


def list_environments() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name, factory in _REGISTRY.items():
        env = factory()
        out.append(
            {
                "name": name,
                "title": env.title or name,
                "spec": f"env:{name}",
                "description": env.description,
                "multi_turn": bool(env.multi_turn),
                "max_turns": int(env.max_turns),
                "num_tasks": len(env.tasks()),
            }
        )
    return out


def load_environment(spec: str, **kwargs: Any) -> RolloutEnvironment:
    raw = (spec or "").strip()
    if not raw:
        known = ", ".join(f"env:{n}" for n in _REGISTRY)
        raise ActuatorRefusal(f"Empty environment spec. Built-in environments: {known}.")
    for pfx, mod, fn in _EXT:
        if raw.startswith(pfx):
            return getattr(importlib.import_module(mod), fn)(raw, **kwargs)
    name = raw.removeprefix("env:").strip().lower() if raw.startswith("env:") else raw.lower()
    factory = _REGISTRY.get(name)
    if factory is None:
        known = ", ".join(f"env:{n}" for n in sorted(_REGISTRY))
        raise ActuatorRefusal(
            f"Unknown RL environment {spec!r}. Built-in environments are {known}; "
            "external environments use vf:<package> (verifiers), harbor:<dataset>, "
            "or openenv:<url|hf-space|docker://image>."
        )
    return factory(**kwargs)
