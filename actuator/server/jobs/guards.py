# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What stops a job before it starts: expert locks, missing add-ons, and agent-task readiness."""

from __future__ import annotations

import importlib.util
import os
import platform
import tomllib
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from actuator import engine
from actuator.actuators import _gguf_tools, quantize
from actuator.adapters import llmcompressor
from actuator.doors import heretic
from actuator.errors import ActuatorRefusal, install_command, installer_command
from actuator.eval.quantized import detect_runtime
from actuator.harness import contracts
from actuator.harness.refine import ReflectionLMConfig, validate_reflection_credentials
from actuator.recipes.blocks.harness import harness_names
from actuator.recipes.hardware import detect
from actuator.recipes.pipeline import (
    _is_llm_endpoint_reachable,
    _listed_model_ids,
    _served_models,
    _serves_model,
    harness_runnable_refusal,
)
from actuator.recipes.planner.roundtrip import step_enabled
from actuator.recipes.schema import load_recipe_or_pipeline
from actuator.recipes.stages import (
    AGENT_TASKS_PLATFORM_CODE,
    REFLECT_KINDS,
    StepSpec,
    agent_task_steps,
    is_local_mlx_harness_step,
    runs_agent_tasks,
)
from actuator.server import settings
from actuator.server.jobs.kinds import (
    WEIGHT_FORMATS,
    Is,
    JobKind,
    _validate_pipeline_recipe_source,
    export_form,
    is_frozen_harness_opt,
    kind_of,
)
from actuator.server.summary import part, read_json

VLLM_FORMATS = frozenset({"vllm", "awq", "gptq", "autoround", "fp8", "nvfp4"})
FROZEN_STEPS = frozenset(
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
CONVERSION_CHECKS = {
    "chat": "the chat check",
    "long_context": "the long-text check",
    "verdict": "the comparison with the original",
}
_OPTIMIZERS = ("gepa", "skillopt")
_HARNESS_WORDS = {"pi": "Pi", "opencode": "OpenCode", "hermes": "Hermes", "codex": "Codex"}
_LLM = "http://127.0.0.1:8000"
Step = tuple[str, Mapping[str, Any], Mapping[str, Any]]


@dataclass
class Needs:
    """What a run on agent tasks needs from this computer before it can start."""

    tasks: bool = True
    docker: bool = True
    optimizers: set[str] = field(default_factory=set)
    guard: bool = False
    reflection: list[tuple[str, str]] = field(default_factory=list)
    frozen: bool = False
    model: str = ""
    llm_url: str = ""
    harnesses: list[tuple[str, str | None]] = field(default_factory=list)
    needs_model_server: bool = True


def text_of(obj: Mapping[str, Any], *keys: str, default: str = "") -> str:
    """The first of ``keys`` that holds something, in lower case."""
    found = (str(obj[k]).strip().lower() for k in keys if obj.get(k) is not None)
    return next(filter(None, found), default)


def recipe_document(source: str | Path | None, text: str | None = None) -> dict[str, Any] | None:
    """A recipe as a mapping, from ``text`` or the file ``source``; None when it is not one."""
    if text is None and source is not None:
        with suppress(OSError, UnicodeDecodeError):
            text = Path(source).expanduser().read_text(encoding="utf-8")
    for read in (yaml.safe_load, tomllib.loads):
        with suppress(yaml.YAMLError, tomllib.TOMLDecodeError):
            doc = read(text or "")
            if isinstance(doc, dict):
                return doc
    return None


def _request_document(body: Mapping[str, Any], text: str | None) -> dict[str, Any] | None:
    if text is not None:
        return recipe_document(None, text)
    ref = body.get("source_path") or body.get("recipe")
    if not isinstance(ref, str) or not ref.strip():
        return None
    if not Path(ref).expanduser().is_file():
        with suppress(ActuatorRefusal):
            ref = _validate_pipeline_recipe_source(ref)
    return recipe_document(ref)


def _steps(doc: Mapping[str, Any] | None) -> list[Step]:
    """Each step that runs, as its kind, its settings and the whole step."""
    for key, config in (("steps", "config"), ("stages", None)):
        listed = (doc or {}).get(key)
        if isinstance(listed, list):
            return [
                (text_of(s, "kind"), part(s, config) if config else s, s)
                for s in listed
                if isinstance(s, Mapping) and (config is None or step_enabled(s))
            ]
    return []


def _read(doc: Mapping[str, Any]) -> Any:
    """The recipe or pipeline a document describes; None where its check has more to say."""
    with suppress(ActuatorRefusal, ValueError):
        return load_recipe_or_pipeline(doc)
    return None


def plays_agent_tasks(doc: Mapping[str, Any] | None) -> bool:
    recipe = _read(doc) if doc is not None else None
    return recipe is not None and runs_agent_tasks(recipe)


def _trim_on(value: Any) -> bool:
    if isinstance(value, Mapping):
        choices = value.get("choices")
        return not isinstance(choices, list) or any(map(_trim_on, choices))
    return bool(value.strip()) if isinstance(value, str) else value not in (None, False)


def asks_trim(doc: Any) -> bool:
    """Whether a recipe, at any depth and in a step that runs, trims the vocabulary."""
    if isinstance(doc, Mapping):
        return doc.get("enabled") is not False and any(
            (key in ("trim_vocab", "export.trim_vocab") and _trim_on(value)) or asks_trim(value)
            for key, value in doc.items()
        )
    return isinstance(doc, list) and any(map(asks_trim, doc))


def ran_trimmed(job: Mapping[str, Any]) -> bool:
    """Whether a job trimmed the vocabulary: its command, its recipe or its receipt says so."""
    if any(word.partition("=")[0] == "--trim-vocab" for word in job["command"]):
        return True
    report = Path(job["report"])
    receipt = read_json(report / "receipt.json")
    recipes = [report / name for name in ("recipe.yaml", "recipe.toml", "pipeline.yaml")]
    source = str(part(receipt, "run").get("source") or "")
    recipes += [Path(source)] if source else []
    recipes += [Path(job["source"])] if kind_of(job["kind"]).has(Is.RECIPE) else []
    return asks_trim(receipt.get("recipe")) or any(asks_trim(recipe_document(p)) for p in recipes)


def _trims_vocab(
    body: Mapping[str, Any], source: str | None, doc: Mapping[str, Any] | None
) -> bool:
    """Whether a request trims: itself, by its recipe, or by the recipe a search starts from."""
    given = body.get("set") or []
    said: list[Any] = [body, doc]
    for setting in [given] if isinstance(given, str) else given:
        name, _, value = str(setting).partition("=")
        said.append(
            {name.strip(): yaml.safe_load(value) if value.strip().lower() != "none" else None}
        )
    beside = Path(source).expanduser().parent if source else Path()
    for base in ((doc or {}).get("base"), (doc or {}).get("base_recipe")):
        if isinstance(base, str) and base.strip():
            said += [recipe_document(Path(base)), recipe_document(beside / base)]
    return any(map(asks_trim, said))


def _removes_refusals(doc: Mapping[str, Any] | None) -> bool:
    """Whether a recipe removes refusals (all surgery but loosening over-refusal does)."""
    transforms = [part(doc, "transform")]
    for kind, config, step in _steps(doc):
        mode = text_of(step, "mode") or text_of(part(step, "params"), "mode")
        if kind == "surgery" and (text_of(step, "method") == "heretic" or mode != "overrefusal"):
            return True
        own = part(part(step, "recipe"), "transform")
        transforms += [{"kind": kind}, config, own, step if kind == "train" else {}]
    return any("abliterate" in (text_of(t, "method"), text_of(t, "kind")) for t in transforms)


def refuse_locked(
    kind: str,
    body: Mapping[str, Any],
    *,
    source: str | None = None,
    doc: Mapping[str, Any] | None = None,
    earlier: Mapping[str, Any] | None = None,
) -> None:
    """Refuse refusal removal and vocabulary trimming until Settings allows them."""
    spec = kind_of(kind)
    asked = spec.holds == "surgery" and (
        text_of(body, "engine") == "heretic" or text_of(body, "mode") != "overrefusal"
    )
    if (asked or _removes_refusals(doc)) and not settings.abliteration_allowed():
        raise ActuatorRefusal(settings.ABLITERATION_LOCKED_REASON, code="abliteration_locked")
    again = spec.source == "job" and earlier is not None and ran_trimmed(earlier)
    if (again or _trims_vocab(body, source, doc)) and not settings.vocab_trim_allowed():
        raise ActuatorRefusal(settings.VOCAB_TRIM_LOCKED_REASON, code="vocab_trim_locked")


def _refuse_pipeline_addons(doc: Mapping[str, Any] | None, label: str) -> None:
    """Refuse a pipeline one of whose steps needs llm-compressor or vLLM where it is missing."""
    made = ""  # the format of the model the next check reads, and its KV cache's
    kv_made = ""
    compresses = recovers = checks = fp8 = False
    for kind, config, _ in _steps(doc):
        kv = text_of(config, "kv_quant")
        if kind in ("export", "quantize"):
            default = "gguf" if kind == "quantize" else "auto"
            form = text_of(config, "format", "runtime", default=default)
            compresses |= form in VLLM_FORMATS
            if form != "passthrough":
                made = form
                kv_made = kv
        elif kind in ("eval", "eval_quantized"):
            runtime = text_of(config, "runtime", "format", default="auto")
            on = made if runtime == "auto" else runtime
            if on in VLLM_FORMATS or text_of(config, "vllm_base_url"):
                checks = True
                fp8 |= (kv or kv_made) == "fp8"
        elif kind in ("recover", "recover_eora"):
            recovers = True
        elif not kind.startswith("eval_"):
            compresses |= kind in ("rotate", "prune", "prune_moe")
            made = ""
            kv_made = ""
    if compresses or recovers:
        refuse_missing_llmcompressor(label, allow_current_eora=not compresses)
    if checks:
        refuse_unchecked_vllm(require_vllm=fp8)


def refuse_unready_pipeline(doc: Mapping[str, Any] | None, label: str) -> None:
    """The checks a pipeline gets again when it is resumed from its own folder."""
    refuse_locked("pipeline", {}, doc=doc)
    _refuse_pipeline_addons(doc, label)


def _trains_nothing(kind: str, config: Mapping[str, Any], step: Mapping[str, Any]) -> bool:
    return (
        kind in FROZEN_STEPS
        and not (kind == "harness_refine" and config.get("weights_frozen") is False)
        and "adapter" not in part(step, "inputs")
    )


def frozen_pipeline(doc: Mapping[str, Any]) -> bool:
    steps = _steps(doc) if isinstance(doc.get("steps"), list) else []
    return bool(steps) and all(_trains_nothing(*step) for step in steps)


def _named(*values: Any) -> str:
    """The first of ``values`` that names something."""
    return next(filter(None, (str(v or "").strip() for v in values)), "")


def _reflection(given: Mapping[str, Any], doc: Mapping[str, Any]) -> tuple[str, str]:
    """The reflection model a request or step names, and its address."""
    env = os.environ.get
    own = given.get("reflection_model")
    at = (given.get("reflection_api_base"), given.get("reflection_base_url"))
    model = _named(own, doc.get("reflection_model"), env("ACTUATOR_REFLECTION_MODEL"))
    return model, _named(*at, env("ACTUATOR_REFLECTION_BASE_URL"))


def request_needs(body: Mapping[str, Any]) -> Needs | None:
    """What a training request on agent tasks needs; None when it runs none."""
    harness = str(body.get("harness") or "").strip()
    optimizer = body.get("harness_opt") if body.get("harness_opt") in _OPTIMIZERS else None
    alternating = body.get("coopt") == "alternating"
    if not (harness or optimizer or alternating):
        return None
    needs = Needs(
        guard=bool(body.get("guard")),
        frozen=bool(optimizer) and not alternating,
        model=_named(body.get("model"), part(body, "overrides").get("model")),
        harnesses=[(harness or "pi", None)],
    )
    if optimizer or alternating:
        needs.optimizers.add(optimizer or "gepa")
        needs.reflection.append(_reflection(body, {}))
    return needs


def pipeline_needs(doc: Mapping[str, Any]) -> Needs | None:
    """What a pipeline's agent-task and harness steps need; None when it has none."""
    pipe = _read(doc)
    if pipe is None:
        return None
    needs = Needs(
        frozen=frozen_pipeline(doc),
        model=pipe.model or "",
        needs_model_server=False,
        tasks=False,
        docker=False,
    )
    names: list[str] = []
    plays = agent_task_steps(pipe)
    for step in pipe.enabled_steps():
        needs.guard = needs.guard or step.asked("guard") is True
        if step.kind in REFLECT_KINDS:
            key = {"harness_refine": "engine", "coopt": "harness_engine"}.get(step.kind)
            chosen = step.asked(key, "gepa") if key else None
            if chosen in _OPTIMIZERS:
                needs.optimizers.add(chosen)
            needs.reflection.append(_reflection(step.config, doc))
        if step not in plays:
            continue
        needs.tasks = True
        needs.llm_url = needs.llm_url or str(step.asked("llm_url") or "").strip()
        sandbox = "docker" if step.kind == "task_synth" else step.asked("sandbox", "docker")
        needs.docker = needs.docker or sandbox == "docker"
        if step.kind not in ("verifier_hygiene", "task_synth"):
            needs.needs_model_server = True
            names += harness_names(pipe, step)
    if not needs.tasks and not needs.reflection:
        return None
    pins = pipe.harness_versions
    needs.harnesses = [(name, pins.get(name)) for name in dict.fromkeys(names)]
    return needs


def _missing(*modules: str) -> bool:
    return any(importlib.util.find_spec(m) is None for m in modules)


def _item(
    code: str,
    plain: str,
    detail: str | None = None,
    *,
    addon: str | None = None,
    field: str | None = None,
) -> dict[str, Any]:
    return {"code": code, "plain": plain, "detail": detail, "addon": addon, "field": field}


def _reflection_item(model: str, base_url: str) -> dict[str, Any] | None:
    code = "reflection_model_required"
    why = "Improving the harness needs a reflection model."
    fix = "Name a hosted model (with its API key set) or a local model (e.g. ollama/qwen3:8b)."
    if model:
        try:
            validate_reflection_credentials(ReflectionLMConfig(model=model, base_url=base_url))
            return None
        except ActuatorRefusal as exc:
            code = "reflection_model_unusable"
            why, _, fix = str(exc).removesuffix(" Nothing was run.").partition(". ")
    return _item(code, why, fix or None, field="reflection_model")


def _model_server_item(needs: Needs, machine: str) -> dict[str, Any] | None:
    declared = needs.llm_url or os.environ.get("ACTUATOR_LLM_URL", "").strip()
    named = needs.model or "the model"
    kinds = "(llama-server, MLX, vLLM, or Ollama)"
    if declared and not _is_llm_endpoint_reachable(declared, timeout_s=1.0):
        why = f"The model server ({declared}) does not answer."
        return _item("model_server_unreachable", why, "Start it, then check again.")
    served = _served_models(declared or _LLM, timeout_s=1.0)
    serves = served is not None and (not needs.model or _serves_model(served, needs.model))
    if serves and (declared or needs.frozen):
        return None
    if declared and served is None:
        return None
    if machine == "cuda" and not declared:
        why = "Agent tasks need vLLM, which is not installed."
        return _item("vllm_missing", why, addon="rl") if _missing("vllm") else None
    if served is not None and not serves:
        fix = f"Start it with {named} or choose the model it serves, then check again."
        if not declared:
            fix = f"Start a server serving {named} on port 8000 {kinds}."
        why = f"The model server ({declared or _LLM}) serves {_listed_model_ids(served)}"
        return _item("model_server_wrong_model", f"{why}, not {named}.", fix)
    return _item(
        "model_server_missing",
        f"Improving the harness here needs {named} served at {_LLM}.",
        f"Start a server on port 8000 {kinds}, then check again.",
    )


def readiness(needs: Needs | None) -> list[dict[str, Any]] | None:
    """Everything missing before ``needs`` can run here, each with its fix."""
    if needs is None:
        return None
    if needs.tasks or needs.docker:
        reason = contracts.container_runs_refusal()
        if reason is not None:
            return [_item(AGENT_TASKS_PLATFORM_CODE, reason)]
    machine = detect().kind
    if needs.tasks and not needs.frozen and machine != "cuda":
        return []
    items: list[dict[str, Any] | None] = []
    if needs.tasks and _missing("harbor", "openenv"):
        why = "Agent tasks need the Harbor Agent Tasks add-on."
        items.append(_item("harbor_missing", why, addon="harbor"))
    if needs.tasks and needs.docker:
        docker = contracts.container_runtime_refusal()
        if docker is not None:
            items.append(_item(contracts.DOCKER_UNAVAILABLE_CODE, docker))
    if needs.optimizers and _missing(*needs.optimizers):
        why = "Improving the harness needs the Harness Optimizers add-on."
        items.append(_item("optimizer_missing", why, addon="optimize"))
    if needs.guard and _missing("atif_scan"):
        why = "The safety guard needs the Tool-Call Safety Guard add-on."
        turn_off = "Install it, or turn the safety guard off."
        items.append(_item("guard_missing", why, turn_off, addon="safeagents"))
    offered = [_HARNESS_WORDS.get(h, h) for h in contracts.OFFERED_HARNESSES]
    choose = f"Choose {', '.join(offered[:-1])} or {offered[-1]}."
    for name, pin in needs.harnesses if needs.tasks else ():
        if harness_runnable_refusal(name, pin) is not None:
            why = f"The {name} harness has no installable release for task containers yet."
            items.append(_item("harness_not_runnable", why, choose))
    items += [_reflection_item(*lm) for lm in dict.fromkeys(needs.reflection)]
    if needs.tasks and needs.needs_model_server:
        items.append(_model_server_item(needs, machine))
    return [item for item in items if item is not None]


def _eval_runtime(body: Mapping[str, Any]) -> str | None:
    runtime = body.get("runtime")
    if runtime not in (None, "auto"):
        return str(runtime)
    with suppress(ActuatorRefusal):
        artifact = body.get("artifact")
        if isinstance(artifact, str) and artifact:
            return detect_runtime(artifact)
    return None


def _eval_checks_vllm(body: Mapping[str, Any]) -> bool:
    raw = body.get("eval") or []
    asked = ",".join(map(str, raw if isinstance(raw, list) else [raw])).lower().split(",")
    served = {"quantized", "long-context", "agent-env"} & {name.strip() for name in asked}
    return bool(served) and _eval_runtime(body) == "vllm"


def _step_engine(step: StepSpec) -> str | None:
    converts = {"export": "format", "quantize": "format", "eval_quantized": "runtime"}
    if step.kind in converts and step.asked(converts[step.kind]) == "mlx":
        return "mlx"
    named = str(step.asked("engine"))
    return {"mlx": "mlx", "unsloth": "unsloth", "trl": "trl", "actuator": "trl"}.get(named)


def _recipe_engine(doc: Mapping[str, Any]) -> tuple[bool, str | None]:
    pipe = _read(doc)
    engines = [
        "mlx" if is_local_mlx_harness_step(step) else _step_engine(step)
        for step in (pipe.enabled_steps() if pipe else ())
        if not _trains_nothing(step.kind, step.config, {"inputs": step.inputs})
    ]
    if set(engines) == {"mlx"}:
        return True, "mlx"
    return bool(engines), next((e for e in ("unsloth", "trl") if e in engines), None)


def _eval_engine(body: Mapping[str, Any]) -> tuple[bool, str | None]:
    if str(body.get("harness") or "").strip():
        return False, None
    plain = all(body.get(k) is None for k in ("device", "dtype", "kv_cache"))
    evals = body["eval"] if isinstance(body.get("eval"), list) else [body.get("eval")]
    on_mlx = engine.machine() == "mps" and (
        (evals == ["heldout"] and plain and engine.unavailable("mlx") is None)
        or (evals == ["quantized"] and _eval_runtime(body) == "mlx")
    )
    return True, "mlx" if on_mlx else "trl"


def _export_engine(body: dict[str, Any]) -> tuple[bool, str | None]:
    form = export_form(body)
    if form not in WEIGHT_FORMATS:
        return False, None
    only_mlx = (
        engine.machine() == "mps"
        and engine.unavailable("mlx") is None
        and engine.unavailable("trl") is not None
    )
    converts = form == "gguf" and body.get("converter") and not body.get("imatrix")
    merges = bool(body.get("artifact")) and quantize.is_adapter(str(body["artifact"]))
    if form == "mlx" or (only_mlx and (form == "merged" or (converts and merges))):
        return True, "mlx"
    return (merges if converts else True), "trl"


def engine_needed(
    kind: str,
    body: dict[str, Any],
    text: str | None,
    *,
    doc: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Whether the job needs a training engine here, and which (None: this machine's own)."""
    spec = kind_of(kind)
    if spec.engine == "request":
        named = body.get("engine") or part(body, "overrides").get("training.engine")
        return (False, None) if is_frozen_harness_opt(body) else (True, named)
    if spec.engine == "recipe":
        if spec.has(Is.RECIPE):
            doc = doc if doc is not None else _request_document(body, text)
        if doc is not None and isinstance(doc.get("steps"), list):
            return _recipe_engine(doc)
        return True, None
    if spec.engine == "judge":
        return _eval_engine(body)
    if spec.engine == "format":
        return _export_engine(body)
    if spec.engine == "model":
        return body.get("model") is not None, "trl"
    if spec.engine == "backend":
        source = body.get("source_path")
        written = recipe_document(source, text) if source or text else None
        backend = body.get("backend") or (written or {}).get("backend")
        return backend == "transformers", "trl"
    return spec.engine == "trl", "trl"


def _refuse_addon(addon: str, what: str, command: str, *, installable: bool = True) -> None:
    raise ActuatorRefusal(
        f"{what}; install it from Add-ons or run {command}. Nothing was started.",
        code="addon_missing",
        facts={"addon": addon},
        remedies=(*([{"addon": addon}] if installable else []), {"command": command}),
    )


def refuse_missing_llmcompressor(what: str, *, allow_current_eora: bool = False) -> None:
    from actuator.server.addons import ADDONS_BY_NAME, ready_beside

    here = ("compressed_tensors", "torch", "transformers", "safetensors")
    if (allow_current_eora and not _missing(*here)) or ready_beside(ADDONS_BY_NAME["vllm-export"]):
        return
    missing = f"{what} needs llm-compressor beside Actuator (looked for {llmcompressor.python()})"
    _refuse_addon("vllm-export", missing, installer_command("--with-llmcompressor"))


def refuse_unchecked_vllm(*, require_vllm: bool = False) -> None:
    if _missing("vllm") and (require_vllm or _missing("compressed_tensors")):
        _refuse_addon(
            "vllm",
            "Checking a vLLM export needs vLLM installed",
            install_command("vllm"),
            installable=platform.system() == "Linux",
        )


def conversion_words(outcome: str | None, blocked: list[str] | None) -> str:
    """Why a converted model goes no further, as the start of a sentence."""
    if outcome == "unverified":
        return "This conversion's record does not verify: files changed"
    if outcome != "blocked" or not blocked:
        return "This conversion's checks have not all passed"
    named = [CONVERSION_CHECKS.get(name, name) for name in blocked]
    listed = " and ".join(filter(None, (", ".join(named[:-1]), named[-1])))
    return f"This conversion was held back by {listed}"


def _refuse_gguf(body: dict[str, Any]) -> None:
    sized = any(body.get(limit) is not None for limit in ("target_vram", "max_kld"))
    offline = _gguf_tools.offline()
    if body.get("ollama"):
        quantize.refuse_without_ollama()
        names = quantize.ollama_names(str(body["ollama"]), quantize.gguf_types(body.get("quant")))
        quantize.refuse_taken_ollama(names, replace=body.get("ollama_replace") is True)
    if not body.get("converter") and engine.tools_missing() and offline:
        looked = f"(looked in {engine.tools_dir()})"
        raise quantize.tools_refusal(f"GGUF export needs llama.cpp tools {looked}.")
    if sized and body.get("converter") and offline:
        converter = str(body["converter"])
        quantize.gguf_tools([quantize.GGUF_DEFAULT], converter=converter, verbose=False)


def _runs_agents(spec: JobKind, body: dict[str, Any], doc: Mapping[str, Any] | None) -> bool:
    if spec.engine == "judge":
        return bool(str(body.get("harness") or "").strip())
    if spec.is_train:
        return request_needs(body) is not None
    return plays_agent_tasks(doc)


def refuse_unequipped(
    kind: str,
    body: dict[str, Any],
    text: str | None,
    *,
    doc: Mapping[str, Any] | None = None,
) -> None:
    """Refuse a job this computer cannot run as it is, naming what to install."""
    spec = kind_of(kind)
    if doc is None and spec.has(Is.RECIPE):
        doc = _request_document(body, text)
    if _runs_agents(spec, body, doc if spec.has(Is.RECIPE) else None):
        for reason, code in (
            (contracts.container_runs_refusal(), AGENT_TASKS_PLATFORM_CODE),
            (contracts.container_runtime_refusal(), contracts.DOCKER_UNAVAILABLE_CODE),
        ):
            if reason is not None:
                raise ActuatorRefusal(f"{reason} Nothing was started.", code=code)
    form = export_form(body) if spec.is_export else None
    if spec.compressor is not None:
        refuse_missing_llmcompressor(spec.compressor, allow_current_eora=kind.endswith("recover"))
    elif form == "vllm":
        refuse_missing_llmcompressor("vLLM quantization export")
    elif spec.is_pipeline:
        _refuse_pipeline_addons(doc, "This pipeline")
    needed, which = engine_needed(kind, body, text, doc=doc)
    missing = engine.unavailable(which) if needed else None
    if missing is not None:
        raise missing
    if spec.holds == "surgery" and text_of(body, "engine") == "heretic":
        program = heretic.program()
        if not program.is_file():
            missing = f"heretic is not installed beside Actuator (looked for {program})"
            _refuse_addon("heretic", missing, installer_command("--with-heretic"))
    if form == "gguf":
        _refuse_gguf(body)
    elif form == "mlx":
        quantize.mlx_ready()
    if spec.engine == "judge" and _eval_checks_vllm(body):
        refuse_unchecked_vllm(require_vllm=text_of(body, "kv_quant") == "fp8")
