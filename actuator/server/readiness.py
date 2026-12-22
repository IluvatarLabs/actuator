# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What this computer still needs before an agent-harness run can start, said before Start.

A harness or co-optimization run checks these itself once it starts (the pipeline's pre-spend
checks in ``actuator.recipes.pipeline.run_pipeline_recipe`` and the Harbor hygiene runner), but
only after Start was pressed: here the same facts are read before, so Setup and the recipe screen
list each missing piece with its fix and Start stays off until none is left. Every check is
local and cheap: an import lookup, ``docker info`` (an answer kept 15 seconds), the reflection model's key
in the environment (``harness.refine.validate_reflection_credentials``, which makes no request),
whether each harness has a release Actuator can install (``pipeline.harness_runnable_refusal``),
and a request or two to a model server where the run needs one here (``GET /v1/models``: the run
uses a server already running only when it serves the run's model, as
``run_pipeline_recipe`` requires).

Each item is ``{"code", "plain", "detail", "addon", "field"}``: ``plain`` one sentence with no
flag, command or variable; ``detail`` the fix (``None`` where an add-on's Install is the fix);
``addon`` the add-on that answers it (``GET /v0/addons`` names); ``field`` the train option that
answers it (``reflection_model``), else ``None``. Hardware the run cannot use at all (weight
training without an NVIDIA graphics card) is the compatibility report's to say, not this list's.
On a computer where Actuator does not run agent-task containers at all
(``harness.contracts.container_runs_refusal``) the list is that one reason alone, under the code
of the run's own refusal (``stages.AGENT_TASKS_PLATFORM_CODE``), which nothing on the list fixes.

Stdlib only at import.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Needs",
    "frozen_pipeline",
    "normalize_steps_enabled",
    "pipeline_needs",
    "platform_item",
    "readiness",
    "request_needs",
    "step_enabled",
]

# The harnesses' names as Setup lists them (`HarnessSetup.tsx`'s HARNESS_CHOICES).
_HARNESS_WORDS = {"pi": "Pi", "opencode": "OpenCode", "hermes": "Hermes", "codex": "Codex"}
# Steps that change no model weights: a pipeline made only of these needs no training engine.
_FROZEN_STEPS = frozenset(
    {
        "verifier_hygiene",
        "qualify",
        "harness_refine",
        "eval_harness",
        "bundle",
        "skillopt_sleep",
        "task_synth",
        "acl_filter",
        "company_brain",
        "trace_repair",
    }
)
_OPTIMIZER_MODULES = {"gepa": "gepa", "skillopt": "skillopt"}
_DEFAULT_LLM_URL = "http://127.0.0.1:8000"
_DOCKER_KEEP_S = 15.0
_docker_lock = threading.Lock()
_docker_seen: tuple[float, str | None] | None = None


@dataclass
class Needs:
    """What one harness run asks of this computer."""

    tasks: bool = True
    docker: bool = True
    optimizers: set[str] = field(default_factory=set)
    guard: bool = False
    reflection: list[tuple[str, str]] = field(default_factory=list)
    """``(model, base_url)`` per step that asks a reflection model; ``("", "")`` when unnamed."""
    frozen: bool = False
    """No model weights change: the model is served by a server here, never trained."""
    model: str = ""
    llm_url: str = ""
    """The model server a step names (``config.llm_url``), which the run uses before
    ``ACTUATOR_LLM_URL``; empty when none does."""
    harnesses: list[tuple[str, str | None]] = field(default_factory=list)
    """``(harness, pinned release or None)`` for each harness the run's agent tasks use."""
    needs_model_server: bool = True
    """Whether the run's agent tasks query a live model server (False for pure hygiene/task_synth)."""


_FALSEY_BOOL_STRINGS: frozenset[str] = frozenset({"0", "false", "f", "n", "no", "off"})


def step_enabled(step_or_val: Any) -> bool:
    """Normalize a raw step mapping (or raw ``enabled`` value) matching Pydantic v2 ``bool`` coercion."""
    raw = step_or_val.get("enabled", True) if isinstance(step_or_val, Mapping) else step_or_val
    if raw is None:
        return True
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw == 0:
        return False
    return not (isinstance(raw, str) and raw.strip().lower() in _FALSEY_BOOL_STRINGS)


def normalize_steps_enabled(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``doc`` with each ``steps`` entry's ``enabled`` normalized via
    :func:`step_enabled` so downstream readiness, platform, and compatibility checks treat
    Pydantic-coerced falsy values (``0``, ``"false"``, ``"no"``, ``"off"``) identically to
    ``False``."""
    raw_steps = doc.get("steps")
    if not isinstance(raw_steps, list):
        return dict(doc)
    norm_steps = [
        ({**s, "enabled": step_enabled(s)} if isinstance(s, Mapping) else s) for s in raw_steps
    ]
    return {**doc, "steps": norm_steps}


def _enabled_steps(doc: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    steps = doc.get("steps")
    if not isinstance(steps, list):
        return []
    return [s for s in steps if isinstance(s, Mapping) and step_enabled(s)]


def _config(step: Mapping[str, Any]) -> Mapping[str, Any]:
    cfg = step.get("config")
    return cfg if isinstance(cfg, Mapping) else {}


def frozen_pipeline(doc: Mapping[str, Any]) -> bool:
    """Whether a ``steps:`` pipeline changes no model weights (only checks, harness refinement
    with weights frozen, held-out scoring and bundling, none of them reading a trained adapter),
    so the training engine is not needed to run it."""
    steps = _enabled_steps(doc)
    if not steps:
        return False
    for step in steps:
        if str(step.get("kind") or "") not in _FROZEN_STEPS:
            return False
        if step.get("kind") == "harness_refine" and _config(step).get("weights_frozen") is False:
            return False
        inputs = step.get("inputs")
        if isinstance(inputs, Mapping) and "adapter" in inputs:
            return False
    return True


def request_needs(body: Mapping[str, Any]) -> Needs | None:
    """What a ``POST /v0/train`` request for an agent harness asks; ``None`` for any other run
    (a request names a harness, a harness optimizer, or alternating co-optimization)."""
    harness = str(body.get("harness") or "").strip()
    harness_opt = body.get("harness_opt") if body.get("harness_opt") in _OPTIMIZER_MODULES else None
    coopt = body.get("coopt") == "alternating"
    if not (harness or harness_opt or coopt):
        return None
    needs = Needs(guard=bool(body.get("guard")), frozen=bool(harness_opt) and not coopt)
    overrides = body.get("overrides") if isinstance(body.get("overrides"), Mapping) else {}
    needs.model = str(body.get("model") or overrides.get("model") or "").strip()
    needs.harnesses = [(harness or "pi", None)]
    if harness_opt or coopt:
        needs.optimizers.add(harness_opt or "gepa")
        needs.reflection.append(
            (
                str(
                    body.get("reflection_model")
                    or os.environ.get("ACTUATOR_REFLECTION_MODEL")
                    or ""
                ).strip(),
                str(body.get("reflection_api_base") or "").strip(),
            )
        )
    return needs


def _is_container_task_step(step: Mapping[str, Any], *, top_harness: Any) -> bool:
    """Whether one enabled pipeline step starts agent-task containers (aligned with
    :func:`actuator.recipes.stages.runs_agent_tasks`), excluding non-container Apple Silicon MLX
    ``harness_adapter`` steps (:func:`actuator.recipes.stages.is_local_mlx_harness_step`)."""
    from actuator.recipes.stages import (
        AGENT_TASK_STEP_KINDS,
        _harness_named,
        is_local_mlx_harness_step,
    )

    kind = str(step.get("kind") or "")
    if kind == "harness_adapter" and is_local_mlx_harness_step(step, top_harness=top_harness):
        return False
    if kind in AGENT_TASK_STEP_KINDS:
        return True
    cfg = _config(step)
    if kind == "task_synth" and str(cfg.get("verify_mode", "")).strip().lower() == "docker":
        return True
    if kind in ("lora_soup", "super_adapter") and cfg.get("tune_weights_on_dev") is True:
        return True
    body = step.get("recipe")
    transform = body.get("transform") if isinstance(body, Mapping) else None
    transform = transform if isinstance(transform, Mapping) else {}
    return bool(
        (kind == "grpo" or transform.get("kind") == "grpo")
        and any(
            _harness_named(v)
            for v in (
                cfg.get("harness"),
                cfg.get("harnesses"),
                transform.get("harness"),
                transform.get("harnesses"),
                top_harness,
            )
        )
    )


def _reflection_spec(step: Mapping[str, Any], doc: Mapping[str, Any]) -> tuple[str, str]:
    cfg = _config(step)
    model = str(
        cfg.get("reflection_model")
        or doc.get("reflection_model")
        or os.environ.get("ACTUATOR_REFLECTION_MODEL")
        or ""
    ).strip()
    base = str(
        cfg.get("reflection_api_base")
        or cfg.get("reflection_base_url")
        or os.environ.get("ACTUATOR_REFLECTION_BASE_URL")
        or ""
    ).strip()
    return model, base


def pipeline_needs(doc: Mapping[str, Any]) -> Needs | None:
    """What a ``steps:`` pipeline recipe asks; ``None`` where none of its enabled steps starts
    agent-task containers (aligned with ``stages.runs_agent_tasks``, skipping local Apple Silicon
    MLX ``harness_adapter`` steps) or requires offline reflection credentials
    (``skillopt_sleep`` / ``trace_repair``)."""
    steps = _enabled_steps(doc)
    top_harness = doc.get("harness")
    task_steps = [s for s in steps if _is_container_task_step(s, top_harness=top_harness)]

    if not task_steps:
        offline_reflection = [
            _reflection_spec(step, doc)
            for step in steps
            if str(step.get("kind") or "") in ("skillopt_sleep", "trace_repair")
        ]
        if not offline_reflection:
            return None
        return Needs(
            tasks=False,
            docker=False,
            guard=any(_config(s).get("guard") is True for s in steps),
            reflection=offline_reflection,
            frozen=frozen_pipeline(doc),
            model=str(doc.get("model") or "").strip(),
            needs_model_server=False,
        )

    needs = Needs(
        tasks=True,
        frozen=frozen_pipeline(doc),
        model=str(doc.get("model") or "").strip(),
        needs_model_server=any(
            str(s.get("kind") or "") not in ("verifier_hygiene", "task_synth") for s in task_steps
        ),
    )
    sandboxes = {
        "docker"
        if str(s.get("kind") or "") == "task_synth"
        else str(_config(s).get("sandbox") or "docker")
        for s in task_steps
    }
    needs.docker = "docker" in sandboxes
    needs.llm_url = next(
        (
            str(_config(s)["llm_url"]).strip()
            for s in steps
            if str(_config(s).get("llm_url") or "").strip()
        ),
        "",
    )
    pins = doc.get("harness_versions") if isinstance(doc.get("harness_versions"), Mapping) else {}
    names: list[str] = []
    for step in task_steps:
        if step.get("kind") in ("verifier_hygiene", "task_synth"):
            continue
        cfg = _config(step)
        body = step.get("recipe")
        transform = body.get("transform") if isinstance(body, Mapping) else None
        transform = transform if isinstance(transform, Mapping) else {}
        listed = cfg.get("harnesses") or transform.get("harnesses")
        if isinstance(listed, list) and listed:
            names.extend(str(h).strip() for h in listed if str(h).strip())
        else:
            names.append(
                str(cfg.get("harness") or transform.get("harness") or top_harness or "pi").strip()
            )
    needs.harnesses = [(n, str(pins[n]) if n in pins else None) for n in dict.fromkeys(names)]
    for step in steps:
        cfg = _config(step)
        kind = str(step.get("kind") or "")
        if cfg.get("guard") is True:
            needs.guard = True
        if kind in ("harness_refine", "coopt"):
            engine = str(
                (cfg.get("engine") if kind == "harness_refine" else cfg.get("harness_engine"))
                or "gepa"
            )
            if engine in _OPTIMIZER_MODULES:
                needs.optimizers.add(engine)
            needs.reflection.append(_reflection_spec(step, doc))
        elif kind in ("skillopt_sleep", "trace_repair"):
            needs.reflection.append(_reflection_spec(step, doc))
    return needs


def _docker_problem() -> str | None:
    """``None`` when Docker >= 28 answers here (kept 15 s), else ``missing``, ``not_running``,
    or ``too_old``, asked again every time so Check Again sees Docker the moment it starts."""
    global _docker_seen
    from actuator.harness.contracts import MIN_DOCKER_MAJOR

    with _docker_lock:
        if _docker_seen is not None and time.monotonic() - _docker_seen[0] < _DOCKER_KEEP_S:
            return _docker_seen[1]
    docker = shutil.which("docker")
    if docker is None:
        problem: str | None = "missing"
    else:
        try:
            done = subprocess.run(
                [docker, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=6,
                check=False,
            )
            raw_ver = (done.stdout or "").strip()
            if done.returncode != 0 or not raw_ver:
                problem = "not_running"
            else:
                match = re.match(r"(\d+)", raw_ver)
                problem = None if (match and int(match.group(1)) >= MIN_DOCKER_MAJOR) else "too_old"
        except (OSError, subprocess.SubprocessError):
            problem = "not_running"
    with _docker_lock:
        _docker_seen = (time.monotonic(), problem) if problem is None else None
    return problem


def _missing(*modules: str) -> bool:
    return any(importlib.util.find_spec(m) is None for m in modules)


def _item(
    code: str,
    plain: str,
    *,
    detail: str | None = None,
    addon: str | None = None,
    field: str | None = None,
) -> dict[str, Any]:
    return {"code": code, "plain": plain, "detail": detail, "addon": addon, "field": field}


def _reflection_items(model: str, base_url: str) -> list[dict[str, Any]]:
    if not model:
        return [
            _item(
                "reflection_model_required",
                "Improving the harness needs a reflection model: a second model that reads what "
                "went wrong on practice tasks and suggests changes.",
                detail="Name one under Reflection model: a Claude or OpenAI model, with its API "
                "key set where Actuator starts, or a model served on this computer, through "
                "Ollama (for example ollama/qwen3:8b) or any OpenAI-compatible server at the "
                "address you give, which needs no key.",
                field="reflection_model",
            )
        ]
    from actuator.errors import ActuatorRefusal
    from actuator.harness.refine import ReflectionLMConfig, validate_reflection_credentials

    config = ReflectionLMConfig(model=model, base_url=base_url)
    try:
        validate_reflection_credentials(config)
    except ActuatorRefusal:
        address = config.resolved_base_url()
        if not address.startswith(("http://", "https://")):
            return [
                _item(
                    "reflection_address_invalid",
                    "The reflection model's server address is not a web address.",
                    detail=(
                        "Give an address that starts with http:// or https://, or leave it empty."
                    ),
                    field="reflection_model",
                )
            ]
        key = "ANTHROPIC_API_KEY" if config.targets_anthropic() else "OPENAI_API_KEY"
        return [
            _item(
                "reflection_key_missing",
                f"The reflection model {config.resolved_model()} runs on a hosted service and "
                "needs its API key, which Actuator was not started with.",
                detail=f"Use a model on this computer instead (for example ollama/qwen3:8b), or "
                f"set {key} where Actuator starts and start it again.",
                field="reflection_model",
            )
        ]
    return []


def _model_server_items(needs: Needs, machine_kind: str) -> list[dict[str, Any]]:
    """The model the agent runs during tasks: served here by a server the person starts (or a
    managed vLLM on an NVIDIA graphics card), as ``run_pipeline_recipe`` requires: a server the
    run is told to use (a step's ``llm_url``, else ``ACTUATOR_LLM_URL``) must answer and, where
    it lists its models, list the run's; one already on port 8000 is used only when it serves
    the run's model and the run loads no adapter into it."""
    from actuator.recipes.pipeline import (
        _is_llm_endpoint_reachable,
        _listed_model_ids,
        _served_models,
        _serves_model,
    )

    model = needs.model
    declared = needs.llm_url or os.environ.get("ACTUATOR_LLM_URL", "").strip()
    if declared:
        if not _is_llm_endpoint_reachable(declared, timeout_s=1.0):
            return [
                _item(
                    "model_server_unreachable",
                    f"The model server Actuator was told to use ({declared}) does not answer.",
                    detail="Start it, then check again.",
                )
            ]
        entries = _served_models(declared, timeout_s=1.0)
        if entries is not None and model and not _serves_model(entries, model):
            return [
                _item(
                    "model_server_wrong_model",
                    f"The model server Actuator was told to use ({declared}) serves "
                    f"{_listed_model_ids(entries)}, not {model}.",
                    detail=f"Start it with {model} under that name, or choose the model it "
                    "serves, then check again.",
                )
            ]
        return []
    entries = _served_models(_DEFAULT_LLM_URL, timeout_s=1.0)
    serves = entries is not None and (not model or _serves_model(entries, model))
    if serves and needs.frozen:
        return []  # The server already running here serves the model and loads no adapter.
    if machine_kind == "cuda":
        if not _missing("vllm"):
            return []  # The run starts its own vLLM server on the graphics card.
        return [
            _item(
                "vllm_missing",
                "Agent tasks need vLLM to run the model during tasks, and it is not installed.",
                addon="rl",
            )
        ]
    named = model or "the starting model"
    if entries is not None and not serves:
        return [
            _item(
                "model_server_wrong_model",
                f"The model server at {_DEFAULT_LLM_URL} serves {_listed_model_ids(entries)}, not "
                f"{named}, the model this run improves the harness for.",
                detail=f"Start one that serves {named} under that name on port 8000 (llama-server, "
                "the MLX server, vLLM or Ollama), then check again.",
            )
        ]
    return [
        _item(
            "model_server_missing",
            f"Improving the harness on this computer needs {named} running in a model server "
            f"here, and none answers at {_DEFAULT_LLM_URL}.",
            detail="Start one that serves it on port 8000 (llama-server, the MLX server, vLLM or "
            "Ollama), then check again.",
        )
    ]


def _harness_items(needs: Needs) -> list[dict[str, Any]]:
    """A harness Actuator installs into each task's container with no release to install, which
    the run refuses before anything starts (``pipeline.harness_runnable_refusal``)."""
    from actuator.harness.contracts import OFFERED_HARNESSES
    from actuator.recipes.pipeline import harness_runnable_refusal

    offered = [_HARNESS_WORDS.get(h, h) for h in OFFERED_HARNESSES]
    choose = (
        f"Choose {', '.join(offered[:-1])} or {offered[-1]}."
        if len(offered) > 1
        else f"Choose {offered[0]}."
    )
    items: list[dict[str, Any]] = []
    for name, pin in needs.harnesses:
        if harness_runnable_refusal(name, pin) is None:
            continue
        items.append(
            _item(
                "harness_not_runnable",
                f"The {name} harness has no release Actuator can install into the task "
                "containers and record, so it cannot run yet.",
                detail=choose,
            )
        )
    return items


def platform_item() -> dict[str, Any] | None:
    """The one item of a computer where Actuator does not run agent-task containers
    (``harness.contracts.container_runs_refusal``), under the run's own refusal code; ``None``
    where it runs them."""
    from actuator.harness.contracts import container_runs_refusal
    from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE

    reason = container_runs_refusal()
    return None if reason is None else _item(AGENT_TASKS_PLATFORM_CODE, reason)


def readiness(needs: Needs | None) -> list[dict[str, Any]] | None:
    """Every piece this computer still needs for ``needs``, in the order they are fixed; ``[]``
    when it has them all; ``None`` for a run that needs no readiness checks."""
    if needs is None:
        return None
    if needs.tasks or needs.docker:
        platform = platform_item()
        if platform is not None:
            # Nothing else here can make agent tasks run on this computer: the one reason, alone.
            return [platform]
    from actuator.recipes.hardware import detect

    machine_kind = detect().kind
    if needs.tasks and not needs.frozen and machine_kind != "cuda":
        # Weight training in containers here is refused by the compatibility report (it needs an
        # NVIDIA graphics card); a list of what else is missing would only distract from that.
        return []
    items: list[dict[str, Any]] = []
    if needs.tasks and _missing("harbor", "openenv"):
        items.append(
            _item(
                "harbor_missing",
                "Agent tasks need the Harbor Agent Tasks add-on, which is not installed.",
                addon="harbor",
            )
        )
    if needs.tasks and needs.docker:
        problem = _docker_problem()
        if problem == "missing":
            items.append(
                _item(
                    "docker_missing",
                    "Agent tasks run inside Docker, which is not installed on this computer.",
                    detail="Install Docker 28 or newer on Linux, start the Docker service, then "
                    "check again.",
                )
            )
        elif problem == "not_running":
            items.append(
                _item(
                    "docker_not_running",
                    "Docker is installed but not running, and agent tasks run inside it.",
                    detail="Start the Docker service, then check again.",
                )
            )
        elif problem == "too_old":
            items.append(
                _item(
                    "docker_too_old",
                    "Docker is installed, but agent tasks require Docker Engine 28 or newer.",
                    detail="Upgrade Docker to 28 or newer on Linux, then check again.",
                )
            )
    if any(_missing(_OPTIMIZER_MODULES[name]) for name in sorted(needs.optimizers)):
        items.append(
            _item(
                "optimizer_missing",
                (
                    "Improving the harness needs the Harness Optimizers add-on, which is not "
                    "installed."
                ),
                addon="optimize",
            )
        )
    if needs.guard and _missing("atif_scan"):
        items.append(
            _item(
                "guard_missing",
                "The safety guard needs the Tool-Call Safety Guard add-on, which is not installed.",
                detail="Install it, or turn the safety guard off.",
                addon="safeagents",
            )
        )
    if needs.tasks:
        items.extend(_harness_items(needs))
    said: set[tuple[str, str]] = set()
    for model, base_url in needs.reflection:
        if (model, base_url) in said:
            continue
        said.add((model, base_url))
        items.extend(_reflection_items(model, base_url))
    if needs.tasks and needs.needs_model_server:
        items.extend(_model_server_items(needs, machine_kind))
    return items
