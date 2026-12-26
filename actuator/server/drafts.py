# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Draft an editable, hardware-fitted recipe from a plain-English goal."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal
from actuator.recipes import hardware, named
from actuator.recipes.pipeline import validate_document
from actuator.recipes.schema import HEADS, parse_recipe, value_at
from actuator.recipes.schema.places import leaves
from actuator.recipes.train import as_yaml, draft as train_draft
from actuator.server.routes_data import Examples
from actuator.server.settings import offline_now
from actuator.server.summary import part
from actuator.server.web import Asked, load_transformers

_SAYS = {
    "distill": r"distill|teacher model|smaller copy of|compress from",
    "router": r"router|route (?:between|queries|to)|cheap(?:er|est) model|cost[- ]quality",
    "circuit_breaker": r"circuit[_ ]breaker|refuse harmful|jailbreak",
    "decision": r"classif|guardrail|prompt[- ]injection|triage|categorize|moderation|spam|decision",
    "grpo": (
        r"verifiable|unit test|pass tests|grpo|reinforcement|reward|"
        r"math proof|solve equations|reasoning|code execution|rubric score"
    ),
    "dpo": r"preference|dpo|orpo|kto|better than|chosen|rejected|pairwise|thumbs up",
}
_PLAN_STEPS = (
    "Build a 40-row held-out golden evaluation set first (never trained on).",
    "Preview 5 generated training rows before generating the full 200-row dataset.",
    "Review and mark golden/rejected rows in Studio Examples before training.",
)
_PREFS = ("dpo", "orpo", "kto", "simpo")
_SAMPLE = "example:tiny-sft"


def _seen(machine: hardware.Machine) -> str:
    if machine.kind == "mps":
        return f"Apple Silicon ({min(machine.gpu_memory_gib, default=0.0):.0f} GB)"
    if machine.kind == "cuda":
        return (
            f"NVIDIA CUDA ({', '.join(f'{gib:.0f} GB' for gib in machine.gpu_memory_gib) or 'GPU'})"
        )
    return "no graphics card"


def _transform(kind: str, source: str | None, wanted: str) -> dict[str, Any]:
    if kind == "grpo":
        if source and source.startswith(("env:", "vf:", "harbor:")):
            return {"kind": kind, "environment": source}
        scorer = "json-schema" if re.search(r"json|structured", wanted) else "math-verify"
        return {
            "kind": kind,
            **({"dataset": source} if source else {}),
            "environment": f"env:{scorer}",
        }
    if kind == "circuit_breaker" and not source:
        return {"kind": kind}
    return {
        "kind": kind,
        "dataset": source
        or ("HuggingFaceH4/ultrafeedback_binarized" if kind in _PREFS else _SAMPLE),
    }


def _draft_of(
    name: str,
    transform: dict[str, Any],
    machine: hardware.Machine,
    *,
    model: str,
    epochs: int,
    read_hub: bool,
) -> train_draft.Draft:
    kind = transform["kind"]
    head = kind in HEADS
    base: dict[str, Any] = {
        "run": {"id": name},
        "model": model or "Qwen/Qwen3-0.6B",
        "transform": transform,
        "budget": {"epochs": epochs},
        "eval": {"mode": "fast", "heldout_fraction": 0.1, "generation_samples": 0 if head else 8},
        "export": {"format": "adapter"},
        "report": f"runs/{name}/",
    }
    start = train_draft.Draft(kind, machine, known={"read_hub": read_hub})
    for path, value in leaves(base):
        start.add(path, value)
    if not head:
        start.add("lora", {}, "", "default")
    return train_draft.filled(start)


def _fit_draft(draft: train_draft.Draft) -> None:
    """Apply Core's hardware fitter, falling back to 4-bit + layer offload on tight single GPUs."""
    train_draft.fit(draft)
    found = draft.fitted()
    if found.here is None or found.fits or draft.machine.kind != "cuda" or draft.gpus != 1:
        return
    if draft.kind not in HEADS and not draft.value("quantization"):
        low = named.read("low-memory", draft.kind, draft.engine)
        if train_draft._takes(draft, low):
            for path, value in low.items():
                draft.change(path, value, "low-memory: reduces GPU memory for this card")
            draft.settle()
            train_draft.fit(draft)
            found = draft.fitted()
            if found.here is None or found.fits:
                return
    fixed = {*draft.left_out, *filter(draft.typed, draft.lines)}
    ways = found.ways(fixed, takes=lambda sets: train_draft._takes(draft, sets))
    off = next((way for way in ways if way.name == "offload-layers"), None)
    if off is not None:
        train_draft._write_way(draft, found, off)
        draft.settle()


def _check(
    recipe: dict[str, Any], machine: hardware.Machine | None = None, *, read_hub: bool = False
) -> tuple[list[str], list[str]]:
    try:
        parsed = parse_recipe(recipe, source="<describe-draft.yaml>")
    except Exception as exc:
        return [str(exc)], []
    errors: list[str] = []
    warnings: list[str] = []
    try:
        warnings += map(str, validate_document(parsed)[1].warnings)
    except Exception as exc:
        errors.append(str(exc))
    if not errors and machine is not None:
        found = hardware.fit(parsed, machine, read_hub=read_hub)
        if found.here is not None and found.here.floor > found.room:
            gib = found.here.floor / (1024**3)
            errors.append(
                f"By the memory estimate, training takes at least {gib:.1f} GiB {found.here.where}, "
                f"more than {found.against}. Choose a smaller model or a GPU with more memory."
            )
    return errors, warnings


def _adopt(
    draft: Mapping[str, Any], baseline: dict[str, Any], machine: hardware.Machine, *, read_hub: bool
) -> tuple[dict[str, Any], list[str]]:
    recipe = baseline
    known = set(_check(baseline, machine, read_hub=read_hub)[0])
    left: list[str] = []

    def runs(name: str, value: Any) -> bool:
        nonlocal recipe
        tried = {**recipe, name: value}
        if set(_check(tried, machine, read_hub=read_hub)[0]) - known:
            return False
        recipe = tried
        return True

    for name, value in draft.items():
        if runs(name, value):
            continue
        if not isinstance(value, dict) or not isinstance(recipe.get(name), dict):
            left.append(name)
            continue
        for field, one in value.items():
            if not runs(name, {**part(recipe, name), field: one}):
                left.append(f"{name}.{field}")
    return recipe, [f"Left out the draft's {name}, which does not run here." for name in left]


class _Intake(Asked):
    goal_text: str = ""
    good_criteria: str = ""
    examples: Examples = []
    data_source: str = ""
    model: str = ""
    assistant_provider: str = ""
    allow_unisolated_cli: bool = False


def _ask(
    intake: _Intake, baseline: dict[str, Any], suits: str
) -> tuple[dict[str, Any] | None, str | None]:
    from actuator.eval.providers import complete_text

    shown = [f"- Input: {e.input}\n  Expected: {e.output}" for e in intake.examples[:5]]
    prompt = "\n".join(
        (
            "Refine this Actuator post-training YAML recipe (return ONLY valid YAML).",
            f"Goal: {intake.goal_text}",
            f"Criteria: {intake.good_criteria or '(none)'}",
            f"Data: {intake.data_source or 'generate'}",
            f"Hardware: {suits}",
            "Seed examples:",
            *(shown or ["(none)"]),
            f"```yaml\n{yaml.safe_dump(baseline, sort_keys=False)}```\n",
        )
    )
    try:
        text = complete_text(
            intake.assistant_provider,
            prompt,
            system_prompt="Draft valid, minimal Actuator YAML recipes. Output YAML only.",
            temperature=0.0,
            max_tokens=1024,
            emit_notice=False,
            required_capability="generation",
            allow_unisolated_cli=intake.allow_unisolated_cli,
        )
        fenced = re.search(r"```(?:ya?ml)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        recipe = yaml.safe_load(fenced.group(1) if fenced else text)
    except ActuatorRefusal:
        raise
    except Exception as exc:
        why = (
            f"was not valid YAML ({exc})"
            if isinstance(exc, yaml.YAMLError)
            else f"did not come ({exc})"
        )
        return None, f"The assistant's answer {why}, so this is Actuator's own draft."
    return (
        (recipe, None)
        if isinstance(recipe, dict)
        else (None, "The assistant's answer was not a recipe, so this is Actuator's own draft.")
    )


def draft_recipe(body: Mapping[str, Any]) -> dict[str, Any]:
    """Editable recipe for a plain-English goal, fitted and checked for this computer."""
    intake = _Intake.of(body)
    if not intake.goal_text:
        raise ActuatorRefusal("Describe what you want the model to change (goal_text is required).")
    examples = [ex.model_dump() for ex in intake.examples]
    source = None if intake.data_source in ("", "generate") else intake.data_source
    load_transformers()
    machine = hardware.detect()
    read_hub = not offline_now()
    wanted = f"{intake.goal_text}\n{intake.good_criteria}".lower()
    kind = next((name for name, pat in _SAYS.items() if re.search(pat, wanted)), "sft")
    if source == _SAMPLE and kind in _PREFS:
        kind = "sft"
    name = (
        re.sub(r"[^a-z0-9]+", "-", intake.goal_text.lower()).strip("-")[:42].strip("-")
        or "custom-post-train"
    )
    epochs = 2 if len(examples) <= 5 else 1
    transform = _transform(kind, source, wanted)
    draft = _draft_of(
        name, transform, machine, model=intake.model, epochs=epochs, read_hub=read_hub
    )
    why_pick = ""
    if not intake.model and kind not in HEADS:
        rec = draft.recipe()
        entry, why_pick = hardware.default_model(
            machine,
            rec.having({"transform.teacher_model": rec.model}) if kind == "distill" else rec,
        )
        if entry:
            draft = _draft_of(
                name, transform, machine, model=entry["id"], epochs=epochs, read_hub=read_hub
            )
    _fit_draft(draft)
    baseline = draft.document
    quant = baseline.get("quantization")
    loaded = f"with {quant}" if quant else "in full precision"
    if part(baseline, "training").get("offload_layers"):
        loaded += " and layer offloading"
    model_name = baseline["model"]
    engine_name = draft.engine or "trl"
    suits = (
        f"Detected {_seen(machine)}: {model_name} on '{engine_name}' {loaded}. {why_pick}".strip()
    )
    recipe: dict[str, Any] | None = None
    warnings: list[str] = []
    repairs: list[str] = []
    if intake.assistant_provider:
        recipe, problem = _ask(intake, baseline, suits)
        if problem:
            warnings.append(problem)
    drafted_by = "deterministic" if recipe is None else "assistant"
    errors, notes = _check(recipe or baseline, machine, read_hub=read_hub)
    if errors and recipe is not None:
        recipe, repairs = _adopt(recipe, baseline, machine, read_hub=read_hub)
        errors, notes = _check(recipe, machine, read_hub=read_hub)
    recipe = baseline if recipe is None else recipe
    warnings = list(dict.fromkeys([*warnings, *notes]))
    if source is None:
        warnings.append(
            "No existing dataset was attached: approve synthetic data generation or attach "
            "JSONL/CSV before training."
        )
        if len(examples) < 3:
            warnings.append(
                "Adding 3-5 concrete input/output examples improves synthetic data quality and held-out checks."
            )
    kept = {k: v for k, v in draft.reasons.items() if value_at(recipe, k) == value_at(baseline, k)}
    transform = part(recipe, "transform")
    kind = transform.get("kind", kind)
    if kind == "distill" and not transform.get("teacher_model"):
        warnings.append("Name a teacher model: a distillation learns from another model's answers.")
    step_rows = (
        (
            "review_recipe",
            "Review editable YAML recipe",
            f"Model {recipe.get('model')} using {kind}.",
        ),
        (
            "prepare_data",
            "Verify training dataset",
            f"Use dataset {source} with automatic held-out split.",
        )
        if source is not None
        else (
            "prepare_data",
            "Generate or attach training data",
            "Preview and approve synthetic data generation before writing rows.",
        ),
        (
            "download_and_train",
            "Download model weights & start training",
            "Nothing downloads or trains until you click Start Training.",
        ),
        (
            "paired_verdict",
            "Inspect paired Verdict before export",
            "Compare before vs. after on held-out examples before exporting.",
        ),
    )
    return {
        "recipe_yaml": as_yaml(recipe, kept),
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "repairs_applied": repairs,
        "hardware_fit": {
            "device": machine.kind,
            "gpu_memory_gib": [round(float(gib), 1) for gib in machine.gpu_memory_gib],
            "selected_model": recipe.get("model"),
            "engine": part(recipe, "training").get("engine"),
            "quantization": recipe.get("quantization"),
            "fit_note": suits,
        },
        "data_plan": None
        if source is not None
        else {
            "needed": True,
            "mode": "synthetic_from_concept",
            "method": kind,
            "target_training_rows": 200,
            "heldout_golden_rows": 40,
            "seed_examples_count": len(examples),
            "good_criteria": intake.good_criteria
            or "Accurate, concise, and faithful to the seed examples.",
            "suggested_steps": list(_PLAN_STEPS),
        },
        "approval_steps": [
            {
                "id": sid,
                "title": title,
                "detail": detail,
                "requires_approval": True,
                "status": "ready_for_review" if sid == "review_recipe" else "pending_approval",
            }
            for sid, title, detail in step_rows
        ],
        "draft_source": drafted_by,
        "setup_draft": {
            "project": name.replace("-", " ").title()[:60],
            "model": recipe.get("model"),
            "goal": kind,
            "dataset": transform.get("environment") or source,
            "quantization": recipe.get("quantization"),
            "epochs": part(recipe, "budget").get("epochs"),
            "steps": part(recipe, "budget").get("steps"),
            "lora_r": part(recipe, "lora").get("r"),
            "examples": examples,
        },
    }
