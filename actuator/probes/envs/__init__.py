"""Zero-config starter RL environments and unified environment registry.

Exposes zero-setup built-in environments (``env:<name>``):

1. ``math-verify`` — exact symbolic and numeric math equivalence (GSM8K / MATH)
2. ``python-exec`` — model-written Python run inside a locked-down Docker container automatically when Docker and the Python image are available (falling back to a separate local process with a warning otherwise; set ``ACTUATOR_PYTHON_EXEC_DOCKER=1`` to require Docker fail-closed), scored by unit-test pass rate checked outside it
3. ``json-schema`` — strict JSON validity and recursive JSON Schema conformance
4. ``tool-call`` — multi-turn calculator, search, and KV-store tool calling
5. ``sql-exec`` — in-memory SQLite execution + result-set equivalence
6. ``format-follow`` — verifiable instruction-following constraints (IFEval-style)
7. ``sci-math`` — symbolic math, formula derivation, significant figures, and SI unit conversions
8. ``sci-chem`` — SMILES canonicalization, RDKit molecular design, and reaction stoichiometry balancing
9. ``sci-code`` — deterministic scientific computing, statistics, and numerical verification
10. ``sci-provenance`` — grounded citation, numeric faithfulness, and abstention verification
11. ``kernel-bench`` — 15-family LLM-inference GPU kernel optimization suite (60 tasks) with parent-graded parity and physical roofline checks

:func:`load_environment` also dispatches ``vf:<name>`` (Prime Intellect ``verifiers``),
``harbor:<dataset>`` (Harbor Docker container task sets), and
``openenv:<url|hf-space|docker://image>`` (OpenEnv protocol servers) through the TRL
adapter so every caller uses one uniform registry.
"""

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

try:
    from actuator.probes.envs.context_compaction import ContextCompactionEnv
except ImportError:
    ContextCompactionEnv = None  # type: ignore[assignment,misc]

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
if ContextCompactionEnv is not None:
    _REGISTRY["context-compaction"] = ContextCompactionEnv
    __all__.append("ContextCompactionEnv")
    __all__.sort()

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
    """Load an RL environment by spec: ``env:<name>``, ``vf:<name>``, ``harbor:<dataset>``, or ``openenv:<url>``.

    Also accepts bare built-in names (e.g. ``"math-verify"``). Raises
    :class:`~actuator.errors.ActuatorRefusal` for unknown names.
    """
    raw = (spec or "").strip()
    if not raw:
        raise ActuatorRefusal(
            f"Empty environment spec. Built-in environments: {', '.join(f'env:{n}' for n in _REGISTRY)}."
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
