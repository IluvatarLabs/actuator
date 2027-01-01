"""The recipe a training step runs: its own, with what its kind implies and earlier steps made."""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.recipes import schema, stages
from actuator.recipes.schema.fields import setting
from actuator.recipes.schema.options import NUMERIC, Trains
from actuator.recipes.schema.places import put, value_at
from actuator.recipes.stages import PipelineRecipe, StepSpec, method_of
from actuator.recipes.train.draft import complete

# What each data step leaves for later ones: how a recipe names it, the artifact, the option it fills.
PREPARED_DATA = {
    "$task_synth": ("synthesized_tasks", "synthesized_tasks_dir"),
    "$acl_filter": ("acl_filtered_dataset", "acl_filtered_path"),
    "$company_brain": ("company_brain_dataset", "company_brain_dataset_path"),
    "$company_brain_skills": ("company_brain_skills", "company_brain_skill_cards_dir"),
}
PLACEHOLDER_OWNER = {
    "$task_synth": "task_synth",
    "$acl_filter": "acl_filter",
    "$company_brain": "company_brain",
    "$company_brain_skills": "company_brain",
}
_SKILL_PLACEHOLDERS = {
    "$company_brain_skills": ("$company_brain", "company_brain_skill_cards_dir"),
}
PENDING_ROWS = {made: f"local:__{name[1:]}__" for name, (made, _) in PREPARED_DATA.items()}


def placeholder_owner(name: str) -> str:
    """The block kind that produces placeholder ``name`` (with or without leading ``$``)."""
    key = name if name.startswith("$") else f"${name}"
    return PLACEHOLDER_OWNER.get(key, key[1:])


# What a kind of step starts from where its recipe does not say it.
_IMPLIED: dict[str, dict[str, Any]] = {
    **{kind: {"lora": {}} for kind in stages.ADAPTER_BY_DEFAULT},
    "sdft": {"transform.teacher_model_kind": "base"},
    "trace_sft": {"budget": {"epochs": 1}},
}
_QAT_BITS = {1.58: "ste-1.58", 2: "ste-2bit", 4: "int4"}


class Qat(Trains):
    bits: Annotated[Literal[1.58, 2, 4], NUMERIC] | None = setting(
        None, "Bits to train for, where no `qat_scheme` says it."
    )


_READ_TRACES = ("trace_repair", "trace_sft", "skillopt_sleep")
_CARDS = "transform.skald_skill_cards_dir"


def _said(value: Any) -> str:
    return str(value or "").strip()


# Data that earlier steps prepare


def reads_placeholder(placeholder: str, step: StepSpec) -> bool:
    """Whether a step reads the output of an earlier data step through ``placeholder``."""
    named = [step.asked(name) for name in ("dataset", "source", "environment")]
    if placeholder in _SKILL_PLACEHOLDERS:
        cards = step.asked("skald_skill_cards_dir")
        if cards or not step.asked("skald_enabled"):
            return _said(cards) == placeholder
        placeholder = _SKILL_PLACEHOLDERS[placeholder][0]
    return placeholder in map(_said, named)


def pending_outputs(step: StepSpec, seen: Collection[str]) -> dict[str, Path]:
    """Stand-ins for the data steps ``step`` reads, so it compiles before they have run."""
    return {
        option: Path(f"__{name[1:]}__")
        for name, (_, option) in PREPARED_DATA.items()
        if placeholder_owner(name) in seen and reads_placeholder(name, step)
    }


def _fill_data(body: dict[str, Any], filled: Mapping[str, Path], rows: str | None) -> None:
    """Name the step's data: ``rows``, and what earlier data steps wrote for their placeholders."""
    said = body["transform"]
    plays = said["kind"] in ("grpo", "sdpo")
    learns = said.get("skald_enabled") and not said.get("skald_skill_cards_dir")
    for placeholder, (data_ref, option) in _SKILL_PLACEHOLDERS.items():
        skills = filled.get(option)
        implied = learns and _said(said.get("dataset")) == data_ref
        if skills and (implied or value_at(body, _CARDS) == placeholder):
            put(body, _CARDS, str(skills))
            break
    made = {}
    for name, (_, option) in PREPARED_DATA.items():
        path = filled.get(option)
        if path is not None:
            tasks = option == "synthesized_tasks_dir"
            place = "harbor:" if tasks and plays else "local:"
            made[name] = f"{place if tasks or str(path).startswith('__') else ''}{path}"
    for name in ("dataset", "environment"):
        if _said(said.get(name)) in made:
            said[name] = made[_said(said[name])]
    if _said(rows):
        said.pop("environment", None)
        said["dataset"] = made.get(_said(rows), _said(rows))
    data = _said(said.get("dataset"))
    if plays and data.startswith(schema.MANAGED_ENV_PREFIXES) and not said.get("environment"):
        said["environment"] = said.pop("dataset")


# The recipe of a step


def step_recipe(
    pipeline: PipelineRecipe,
    step: StepSpec,
    *,
    parent_out: Path,
    model: str | None = None,
    rows: str | None = None,
    init_adapter_path: str | Path | None = None,
    harness_patch_dir: str | Path | None = None,
    vllm_lora_name: str | None = None,
    task_ids: Sequence[str] = (),
    **filled: Path,
) -> schema.ApplianceRecipe:
    """The training recipe of a step: its own, on the ``model`` and the ``rows`` it is given and
    with what earlier data steps wrote (``filled``, named as in :func:`pending_outputs`)."""
    body = copy.deepcopy(pipeline.compile_step_recipe(step, parent_out=parent_out))
    if _said(model):
        body["model"] = _said(model)
    if not isinstance(body.get("transform") or {}, Mapping):
        why = f"needs a mapping of settings for `transform`, got {body['transform']!r}."
        raise ActuatorRefusal(f"Step {step.id!r} ({step.kind}) {why} Nothing was run.")
    transform = body["transform"] = dict(body.get("transform") or {})
    if transform.get("kind") in (None, "", step.kind):
        transform["kind"] = method_of(step.kind)
    transform.setdefault("acl_scope", pipeline.effective_acl_scope(step))
    for place, value in _IMPLIED.get(step.kind, {}).items():
        if value_at(body, place, "") == "":
            put(body, place, copy.deepcopy(value))
    if step.kind == "qat" and not value_at(body, "training.qat_scheme"):
        put(body, "training.qat_scheme", _qat_scheme(step))
    _fill_data(body, filled, rows)
    if transform["kind"] == "grpo":
        if value_at(body, "training.vllm_mode") and value_at(body, "training.use_vllm") is None:
            put(body, "training.use_vllm", True)
        if pipeline.harness and not transform.get("harness"):
            transform["harness"] = pipeline.harness
        if transform.get("harness"):
            named = [name for name in map(_said, task_ids) if name]
            chosen = {"task_ids": named, "vllm_lora_name": _said(vllm_lora_name)}
            chosen["harness_patch_dir"] = harness_patch_dir and str(harness_patch_dir)
            transform |= {key: value for key, value in chosen.items() if value}
    if init_adapter_path is not None and stages.STEP_BLOCKS[step.kind].from_adapter:
        transform["init_adapter_path"] = str(init_adapter_path)
    return schema.parse_recipe(body, source=f"{pipeline.source}:{step.id}")


def _on_mac(compiled: schema.ApplianceRecipe) -> schema.ApplianceRecipe:
    """A step that the Mac's agent trainer runs, as MLX's own GRPO, whose rules it shares. What
    only the agent trainer reads is left out, and its tasks stand in for rows and a reward."""
    t = compiled.transform
    alone = dict.fromkeys(("environment", "harness", "efficiency_weight", "token_weight_mode"))
    alone |= {"dataset": t.dataset or "upstream-local-env", "reward": t.reward or "gsm8k-mini"}
    left = {k: v for k, v in compiled.trainer_args.items() if k != "num_generations"}
    own = t.model_copy(update=alone)
    return compiled.model_copy(update={"transform": own, "trainer_args": left})


def _qat_scheme(step: StepSpec) -> str:
    scheme = _QAT_BITS.get(step.options.bits)
    if scheme:
        return scheme
    why = "requires `qat_scheme` (e.g. 'int4', 'nvfp4', 'ste-1.58')."
    raise ActuatorRefusal(f"Step {step.id!r} (qat) {why}", code="qat_missing_scheme")


def recipe_to_check(
    pipeline: PipelineRecipe,
    step: StepSpec,
    *,
    model: str | None = None,
    rows: str | None = None,
    adapter: str | None = None,
    seen: Collection[str] = (),
    **on: Any,
) -> schema.ApplianceRecipe | None:
    """The training recipe a step will run, or ``None`` when it trains nothing.

    ``rows`` are a path, or the artifact of a data step that has not run yet; ``adapter`` is a path
    or the step that will make it, and ``seen`` are the kinds of the steps before this one. ``on``
    is what :func:`complete` asks: the computer, its GPUs, and whether to look a model up.
    """
    if step.kind in _READ_TRACES:
        from actuator.recipes.blocks.traces import named_traces

        named_traces(step)
    if method_of(step.kind) is None:
        return None
    given: dict[str, Any] = {"rows": rows and PENDING_ROWS.get(rows, rows)}
    if step.kind == "trace_sft":
        given = {"rows": None if step.asked("dataset") else "upstream-traces"}
    else:
        given |= pending_outputs(step, seen)
    compiled = step_recipe(
        pipeline,
        step,
        parent_out=Path(pipeline.report),
        model=model,
        init_adapter_path=adapter,
        **given,
    )
    if not stages.is_local_mlx_harness_step(step):
        return complete(compiled, **on)
    from actuator.probes.envs import load_environment
    from actuator.recipes.blocks.train_step import mlx_settings

    mlx_settings(step, compiled)
    named = _said(compiled.transform.environment)
    if named.startswith("env:"):
        try:
            load_environment(named)
        except (KeyError, ValueError, ImportError) as exc:
            raise ActuatorRefusal(f"cannot load {named!r} ({exc}).") from None
    return _on_mac(compiled)
