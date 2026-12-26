# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Recipes: the catalog, checking and editing a pipeline, drafts, templates and run previews."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from actuator.cli._main import PROCESSOR_NOTE, _processor_note
from actuator.errors import ActuatorRefusal, refusal_record
from actuator.io.atomic import atomic_write_text
from actuator.recipes import compat, hardware
from actuator.recipes.catalog import catalog_root, fetch_catalog, list_catalog
from actuator.recipes.named import listing
from actuator.recipes.planner import (
    apply_pipeline_edits,
    build_block_catalog,
    extract_pipeline_doc,
    step_enabled,
    validate_recipe_mapping,
)
from actuator.recipes.planner.plan import _validation_result
from actuator.recipes.schema import load_recipe_or_pipeline
from actuator.recipes.stages import (
    REFLECT_KINDS,
    agent_tasks_refusal,
    is_pipeline_document,
    is_stages_pipeline_document,
)
from actuator.server import previews
from actuator.server.drafts import draft_recipe
from actuator.server.jobs.guards import (
    frozen_pipeline,
    pipeline_needs,
    readiness,
    recipe_document,
    request_needs,
)
from actuator.server.jobs.kinds import (
    _validate_pipeline_recipe_source,
    options,
    resolve_examples,
)
from actuator.server.routes_data import MAX_RECIPE_BYTES
from actuator.server.summary import Payload, part
from actuator.server.web import Asked, Body, Ctx, Routes, file_name, in_thread, yaml_mapping

logger = logging.getLogger(__name__)
# What a computer lacks, by the choices a finding is about; the first one counts.
_NEEDS = {
    "two_servers": "Needs 2 or more NVIDIA graphics cards",
    "one_card": "Needs 2 or more NVIDIA graphics cards",
    "not_a_mac": "Needs an Apple silicon Mac",
    "not_nvidia": "Needs an NVIDIA graphics card",
}
recipes = Routes("Recipes")
job_options = Routes("Jobs")
ROUTES = (recipes, job_options)


def _hardware_note(recipe: Payload) -> str | None:
    """What a catalog recipe needs that this computer does not have."""
    recipe = load_recipe_or_pipeline(recipe)
    if agent_tasks_refusal(recipe) is not None:
        return "Needs a Linux computer with Docker"
    known = {"can_reflect": True, "looks_up": False, "draft": True}  # its data are still to come
    report = compat.check(recipe, machine=hardware.detect(), **known)
    about = {name for finding in report.blocking for name in finding.facts.get("choices", ())}
    found = next((note for name, note in _NEEDS.items() if name in about), None)
    if found:
        return found
    return None if report.ok else report.blocking[0].message.rstrip(".")


def _defaults(recipe: Payload) -> Payload:
    """The settings a single-run recipe fills in on the training form."""
    transform = part(recipe, "transform")
    embed = part(transform, "embed")
    lora = part(recipe, "lora")
    given = {key: transform.get(key) for key in ("dataset", "environment", "reward")}
    given["dataset"] = given["dataset"] or given["environment"]
    return {
        key: value
        for key, value in {
            **given,
            "embed_loss": embed.get("loss"),
            "matryoshka_dims": ",".join(map(str, embed.get("matryoshka_dims") or ())),
            "embed_mini_batch": embed.get("mini_batch_size"),
            "lora_r": lora.get("r"),
            "lora_alpha": lora.get("alpha"),
            "quantization": recipe.get("quantization"),
        }.items()
        if value not in (None, "")
    }


def _harness_preset(doc: Payload) -> Payload | None:
    """A pipeline as the training form's agent settings, when the form can say all of it."""
    steps = [(s.get("kind"), part(s, "config")) for s in doc.get("steps") or () if step_enabled(s)]
    kinds = [kind for kind, _ in steps]
    if kinds.count("harness_adapter") > 1 or {"super_adapter", "lora_soup"} & {*kinds}:
        return None
    improving = {"coopt": "harness_engine", "harness_refine": "engine"}
    kind = next((k for k in improving if k in kinds), None)
    if kind is None and "harness_adapter" not in kinds:
        return None
    config = next((c for k, c in steps if k == kind), {})
    first = {
        key: next((c[key] for _, c in steps if isinstance(c.get(key), str)), None)
        for key in ("dataset", "harness")
    }
    harness = doc.get("harness") or first["harness"]
    if first["dataset"] is None or harness is None:
        return None
    return {
        "coopt": "alternating" if kind == "coopt" else None,
        "harness_opt": config.get(improving[kind]) or "gepa" if kind else None,
        "reflection_model": config.get("reflection_model") or doc.get("reflection_model"),
        "harness": harness,
        "source_hub": first["dataset"],
        "guard": any(c.get("guard") is True for _, c in steps),
        "model": doc.get("model"),
        "exact": kind is not None and frozen_pipeline(doc),
    }


def _catalog_entry(entry: Payload) -> Payload:
    path = str(fetch_catalog(entry["id"]))
    recipe = recipe_document(path, None) or {}
    note = _hardware_note(recipe)
    steps = {"steps": extract_pipeline_doc(recipe)} if is_pipeline_document(recipe) else {}
    return {
        **entry,
        **_defaults(recipe),
        "path": path,
        "available": note is None,
        "hardware_note": note,
        "preset": _harness_preset(recipe),
        **steps,
    }


@recipes.get("/v0/recipes")
def list_recipes() -> Payload:
    """Every recipe setting, and the ready-made recipes with what each needs."""
    listed = listing()
    try:
        return {**listed, "catalog": [_catalog_entry(entry) for entry in list_catalog()]}
    except ActuatorRefusal as exc:
        logger.warning("the recipe catalog could not be read: %s", exc)
        return {**listed, "catalog": None}


def _source(body: Mapping[str, Any]) -> tuple[Any, str, str, str | None]:
    """A recipe to check, its text, a name for it, and its text again when it may be shown."""
    text, path, recipe = (body.get(key) for key in ("source_text", "source_path", "recipe"))
    if sum(given is not None for given in (text, path, recipe)) != 1:
        raise ActuatorRefusal("give exactly one of source_text, source_path or recipe to validate")
    if recipe is not None:
        path = _validate_pipeline_recipe_source(recipe)
    label = "<recipe.yaml>"
    ours = False
    if path is not None:
        file = Path(str(path)).expanduser()
        if not file.is_file():
            raise ActuatorRefusal(f"source_path {path!r} is not a file this server can read")
        text = file.read_text(encoding="utf-8")
        label = str(file.resolve())
        with suppress(ActuatorRefusal):
            ours = Path(label).is_relative_to(catalog_root().resolve())
    if not isinstance(text, str):
        raise ActuatorRefusal("source_text must be a YAML string")
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        said = f"Invalid YAML syntax: {exc}"
        if path is not None and not ours:
            mark = getattr(exc, "problem_mark", None)
            at = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            said = f"Invalid YAML syntax{at}."
        raise ActuatorRefusal(said, facts={"valid": False, "error": said}) from None
    shown = ours and len(text.encode("utf-8")) <= MAX_RECIPE_BYTES
    return parsed, text, label, text if shown else None


def _check_stages(doc: Payload, body: Mapping[str, Any], shown: str | None) -> Payload:
    """Check a compression pipeline as written, or as it would run on the model and data given."""
    given = {key: body[key] for key in ("model", "data", "eval_data") if key in body}
    as_run = bool(given)
    resolve_examples(given)
    for key, value in given.items():
        if value is not None and not isinstance(value, str):
            raise ActuatorRefusal(f"{key} must be a path or identifier string")
        if value and value.strip():
            doc = {**doc, "calibration_data" if key == "data" else key: value.strip()}
    anyway = body.get("export_anyway")
    if anyway is not None and not isinstance(anyway, bool):
        raise ActuatorRefusal("export_anyway must be true or false")
    how = {
        "allow_hub": as_run,
        "require_data": as_run,
        "export_anyway": bool(anyway),
        "raise_on_incompatible": True,
    }
    return validate_recipe_mapping(doc, stages_opts=how, source_yaml=shown)


def _with_reflection(doc: Payload, body: Mapping[str, Any]) -> Payload:
    """The pipeline with the reflection model and address a request asks for."""
    given = {key: body.get(key) for key in ("reflection_model", "reflection_api_base")}
    given = {k: v.strip() for k, v in given.items() if isinstance(v, str) and v.strip()}
    if not given or not isinstance(doc.get("steps"), list):
        return doc

    def changed(step: Any) -> Any:
        if not isinstance(step, dict) or step.get("kind") not in REFLECT_KINDS:
            return step
        config = dict(part(step, "config"))
        if "reflection_model" in given:
            config.pop("reflection_api_base", None)
        return {**step, "config": {**config, **given}}

    return {**doc, "steps": [changed(step) for step in doc["steps"]]}


def _run_notes(recipe: Any) -> list[str]:
    return [note for note in _processor_note(recipe) if note != PROCESSOR_NOTE]


@recipes.post("/v0/validate")
def validate(body: Body) -> Payload:
    """Check a recipe or pipeline without running it."""
    doc, text, label, shown = _source(body)
    if not isinstance(doc, dict):
        said = "Recipe YAML must be a mapping (key: value object) at the top level."
        refused = refusal_record(ActuatorRefusal(said))
        return _validation_result(ok=False, errors=[said], refused=refused)
    if is_stages_pipeline_document(doc):
        return _check_stages(doc, body, shown)
    said = {"source_label": label, "raw_yaml": text, "source_yaml": shown}
    if not is_pipeline_document(doc):
        return validate_recipe_mapping(doc, extra_warnings_fn=_run_notes, **said)
    doc = _with_reflection(doc, body)
    needs = pipeline_needs(doc)
    return {**validate_recipe_mapping(doc, **said), "readiness": readiness(needs)}


@recipes.get("/v0/pipeline/blocks")
def pipeline_blocks() -> Payload:
    """Every step a pipeline can have, with its settings."""
    return build_block_catalog()


@recipes.post("/v0/pipeline/plan")
def plan_pipeline(body: Body) -> Payload:
    """Edit a pipeline and check the result."""

    def given(key: str, kind: type) -> Any:
        return body[key] if isinstance(body.get(key), kind) else None

    edited = apply_pipeline_edits(
        given("source_text", str), doc=given("doc", dict), operations=given("operations", list)
    )
    return {**edited, "validation": validate({"source_text": edited["yaml"]})}


@recipes.post("/v0/describe/draft")
def draft(body: Body) -> Payload:
    """Draft a recipe from a description of what is wanted."""
    return draft_recipe(body)


@recipes.post("/v0/describe/templates", status_code=201)
def save_template(ctx: Ctx, body: Body) -> Payload:
    """Keep a recipe as a template of your own."""
    name = file_name(body.get("name"), "template name", "invalid_template_name")
    recipe = yaml_mapping(body.get("recipe_yaml"), "recipe_yaml")
    try:
        load_recipe_or_pipeline(recipe, source=f"{name}.yaml")
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(f"Invalid Actuator recipe template: {exc}") from None
    folder = ctx.store.root.resolve() / "templates"
    if folder.is_symlink():
        raise ActuatorRefusal("Templates folder cannot be a symbolic link.")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.yaml"
    if path.is_symlink():
        raise ActuatorRefusal(f"Template {name!r} cannot be a symbolic link.")
    atomic_write_text(path, body["recipe_yaml"].rstrip() + "\n")
    return {"name": name, "path": str(path)}


class _EnvironmentCheck(Asked):
    environment: str = Field(
        min_length=1, description="env:math-verify, vf:<name>, harbor:<dataset> or openenv:<url>"
    )
    max_tasks: int = Field(8, ge=1, strict=True)


@recipes.post("/v0/env/check")
def check_environment(body: Body) -> Payload:
    """Try a reinforcement learning environment on a few of its tasks."""
    from actuator.recipes.pipeline import heldout

    asked = _EnvironmentCheck.of(body)
    return heldout.check_environment(
        asked.environment, max_tasks=min(asked.max_tasks, 128)
    ).to_dict()


@recipes.get("/v0/train/options")
def train_options() -> Payload:
    """Every option of `actuator train`, and the environments a model can learn in."""
    from actuator.probes.envs import list_environments

    environments = []
    for item in list_environments():
        title = item.get("title") or item["name"]
        if title == item["name"]:
            words = re.split(r"[-_]+", title)
            title = " ".join(word.capitalize() for word in words if word)
        about = str(item.get("description") or "").replace("`", "")
        environments.append({**item, "title": title, "description": about})
    return {"options": options("train"), "environments": environments}


@job_options.get("/v0/jobs/options")
def options_of(kind: str = "train") -> Payload:
    """Every option of the command a kind of job runs."""
    return {"kind": kind, "options": options(kind)}


@recipes.post("/v0/train/preview")
async def preview_training(ctx: Ctx, body: Body) -> Payload:
    """What a training request would run, before it is started."""
    quick, settled, remote = await in_thread(ctx, previews.quick_preview, ctx, body)

    def tell() -> None:
        if not settled:
            ctx.store.events.publish("models.changed", {})

    wait = previews.WAIT if settled or remote else None
    try:
        full = await in_thread(ctx, previews.full_preview, body, timeout=wait, late=tell)
    except TimeoutError:
        full = quick
    needs = await in_thread(ctx, lambda: readiness(request_needs(body)))
    return {**full, "readiness": needs}
