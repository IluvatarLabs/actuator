"""Zero-config starter RL environments and unified ``env:``/``vf:``/``harbor:``/``openenv:`` registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    StepResult,
    ToolCall,
    ToolResult,
    completion_text,
    strip_think_block,
)
from actuator.probes.envs.countdown_code import CountdownCodeEnvironment
from actuator.probes.envs.format_follow import FormatFollowEnvironment
from actuator.probes.envs.json_schema import JsonSchemaEnvironment
from actuator.probes.envs.kernel_bench import KernelBenchEnvironment
from actuator.probes.envs.math_verify import MathVerifyEnvironment
from actuator.probes.envs.python_exec import PythonExecEnvironment
from actuator.probes.envs.sci_chem import SciChemEnvironment
from actuator.probes.envs.sci_code import SciCodeEnvironment
from actuator.probes.envs.sci_math import SciMathEnvironment
from actuator.probes.envs.sci_provenance import SciProvenanceEnvironment
from actuator.probes.envs.sql_exec import SQLExecEnvironment
from actuator.probes.envs.tool_call import ToolCallEnvironment

__all__ = [
    "BUILTIN_ENV_NAMES",
    "CountdownCodeEnvironment",
    "EnvironmentTask",
    "FormatFollowEnvironment",
    "JsonSchemaEnvironment",
    "KernelBenchEnvironment",
    "MathVerifyEnvironment",
    "PythonExecEnvironment",
    "RolloutEnvironment",
    "SQLExecEnvironment",
    "SciChemEnvironment",
    "SciCodeEnvironment",
    "SciMathEnvironment",
    "SciProvenanceEnvironment",
    "StepResult",
    "ToolCall",
    "ToolCallEnvironment",
    "ToolResult",
    "completion_text",
    "list_environments",
    "load_environment",
    "register_environment",
    "strip_think_block",
]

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


def register_environment(name: str, factory: Callable[..., RolloutEnvironment]) -> None:
    """Register a custom environment factory under ``name`` (usable as ``env:<name>``)."""
    clean = name.strip().lower()
    if not clean:
        raise ValueError("environment name must be non-empty")
    _REGISTRY[clean] = factory


def list_environments() -> list[dict[str, Any]]:
    """Return metadata for every registered built-in starter RL environment."""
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
    """Load an RL environment by ``env:``, ``vf:``, ``harbor:``, ``openenv:``, or bare name."""
    raw = (spec or "").strip()
    if not raw:
        raise ActuatorRefusal(
            (
                "Empty environment spec. Built-in environments: "
                f"{', '.join(f'env:{n}' for n in _REGISTRY)}."
            )
        )
    if raw.startswith("vf:"):
        from actuator.adapters.trl.environments import load_verifiers_environment

        return load_verifiers_environment(raw, **kwargs)
    if raw.startswith("harbor:"):
        from actuator.adapters.trl.environments import load_harbor_environment

        return load_harbor_environment(raw, **kwargs)
    if raw.startswith("openenv:"):
        from actuator.adapters.trl.openenv import load_openenv_environment

        return load_openenv_environment(raw, **kwargs)

    name = raw.removeprefix("env:").strip().lower() if raw.startswith("env:") else raw.lower()
    factory = _REGISTRY.get(name)
    if factory is None:
        known = ", ".join(f"env:{n}" for n in sorted(_REGISTRY))
        raise ActuatorRefusal(
            f"Unknown RL environment {spec!r}. Built-in environments are {known}; "
            f"external environments use vf:<package> (verifiers), harbor:<dataset>, "
            f"or openenv:<url|hf-space|docker://image>."
        )
    return factory(**kwargs)
