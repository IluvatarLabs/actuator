"""One question for everything: what is wrong with this request, and what to do about it."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from actuator.harness import task_sets
from actuator.recipes import stages
from actuator.recipes.compat import flow, order, pipeline, training, weights
from actuator.recipes.compat.clashes import clashes, reasons_against
from actuator.recipes.compat.step import Asked, Made, Options, Step, input_of, read_model
from actuator.recipes.contracts import CompatFinding, CompatReport, refuse, warn
from actuator.recipes.hardware.detect import Machine
from actuator.recipes.registry import BLOCKS, BlockDef, find_block, load
from actuator.recipes.schema import ApplianceRecipe, parse_recipe, value_at
from actuator.recipes.schema.options import accepted, read_options, settle
from actuator.recipes.schema.places import bare_names
from actuator.recipes.stages import PipelineRecipe
from actuator.recipes.traits import ModelTraits

Rule = Callable[[Step], Iterable[CompatFinding]]
# Beside its form fields, what a block of a list reads.
_READ_BY_ALL = ("model", "calibration_data", "eval_data", "export_anyway")


# Reading a request


_AN_EDIT = {"method": "actuator", "mode": "refusal", "output": "merged"}


def _options_of(
    block: BlockDef, config: Mapping[str, Any], recipe: Mapping[str, Any]
) -> tuple[BlockDef, Options, list[CompatFinding]]:
    """A step's block and its options as their types, and what is wrong with them."""
    read = read_options(block.kind, config)
    options = Options(read.stated, read.options)
    if block.kind == "quantize":
        block = BLOCKS.get(f"quantize_{options.format}", block)
    elif block.kind == "abliterate":
        options |= {**_AN_EDIT, **(value_at(recipe, "transform.surgery") or {})}
    return block, options, read.wrong


def _of_pipeline(pipe: PipelineRecipe) -> list[Step]:
    names = [spec.id for spec in pipe.steps]
    steps = []
    for spec in pipe.enabled_steps():
        block, options, wrong = _options_of(BLOCKS[spec.kind], spec.config, spec.recipe or {})
        inputs = tuple(input_of(key, raw, names) for key, raw in spec.inputs.items())
        scope = spec.acl_scope
        step = Step(block, options, spec.id, spec=spec, inputs=inputs, scope=scope, problems=wrong)
        steps.append(step)
    return steps


def _of_recipe(recipe: ApplianceRecipe) -> list[Step]:
    """One recipe is a training step, and an export of its model where it asks for one."""
    kind = find_block(recipe.transform.kind)
    if recipe.transform.kind == "abliterate":
        block, options, wrong = _options_of(kind, {}, recipe.model_dump(exclude_unset=True))
        return [Step(block, options, recipe=recipe, problems=wrong)]
    trained = Step(kind, recipe=recipe)
    if "gguf" not in recipe.formats or recipe.transform.kind == "cartridge":
        return [trained]
    said = recipe.export.model_dump(exclude_unset=True, exclude={"lora_dtype", "format"})
    said |= {} if said.get("imatrix") else {"imatrix": None}
    block, options, wrong = _options_of(BLOCKS["quantize_gguf"], said, {})
    return [trained, Step(block, options, problems=wrong)]


def _of_names(names: Sequence[Any], options: Mapping[str, Any]) -> list[Step]:
    """Blocks named in a list, each with those of the options that it reads."""
    given = {key: value for key, value in options.items() if value not in (None, False)}
    steps = []
    unread = {key: value for key, value in given.items() if key not in ("format", *_READ_BY_ALL)}
    for name in names:
        block = find_block(name)
        if block is None:
            near = ", ".join(f"`{kind}`" for kind in BLOCKS)
            missing = refuse("unknown_block", f"There is no block `{name}`.", f"Use one of {near}.")
            steps.append(Step(BlockDef(str(name), "0", ""), problems=[missing]))
            continue
        if block.kind == "quantize":
            block = find_block(f"export_{given.get('format', 'gguf')}") or block
        method = stages.method_of(block.kind)
        reads = {*accepted(block.kind), *(bare_names(method) if method else ())}
        if len(names) == 1 and block.kind.startswith("quantize"):
            reads = {*given}
            unread = {}
        mine = {key: value for key, value in given.items() if key in (*_READ_BY_ALL, *reads)}
        unread = {key: value for key, value in unread.items() if key not in reads}
        config, recipe, _, _ = settle(block.kind, mine, {})
        block, read, wrong = _options_of(block, config, recipe)
        steps.append(Step(block, read, problems=wrong))
    for key in unread:
        said = f"{' and '.join(f'`{step.kind}`' for step in steps)} does not read `{key}`."
        steps[0].problems.append(refuse("option_not_read", said, f"Remove `{key}`.", option=key))
    return steps


def read(what: Any, model: Any, options: Mapping[str, Any] | None, **known: Any) -> Asked:
    """A recipe, a pipeline, an unfinished form, or the names of blocks, as steps."""
    file = None
    if isinstance(what, Mapping):
        whole = "steps" in what or "stages" in what
        what = stages.parse_pipeline_recipe(what) if whole else parse_recipe(filled(what))
        known["draft"] = known.get("draft") or not whole
    if isinstance(what, PipelineRecipe):
        off = tuple(step.id for step in what.steps if not step.enabled)
        asked = Asked(_of_pipeline(what), pipe=what, skipped=off, scope=what.acl_scope, **known)
        named = what.model
    elif isinstance(what, ApplianceRecipe):
        asked = Asked(_of_recipe(what), scope=what.transform.acl_scope, **known)
        named = what.model if what.model != _UNNAMED else None
        file = what.gguf_file
    else:
        names = [what] if isinstance(what, str) else list(what)
        alone = isinstance(what, str) or not known.get("draft")
        asked = Asked(_of_names(names, options or {}), named=True, alone=alone, **known)
        named = (options or {}).get("model")
    model = model or named
    if model is not None:
        traits = read_model(model, file, asked.read_hub)
        asked.start = Made(traits.artifact_kind, name=traits.source, traits=traits)
    return asked


_UNNAMED = "unnamed/model"
_NEEDED = {
    "cartridge": {"cartridge": {"context_text": "text"}},
    "distill": {"teacher_model": _UNNAMED},
    "grpo": {"reward": "unnamed"},
    "mopd": {"teacher_model": _UNNAMED},
    "router": {"router": {"candidates": [_UNNAMED, "unnamed/other"]}},
    "sdpo": {"reward": "unnamed"},
}


def filled(document: Mapping[str, Any]) -> dict[str, Any]:
    """A form that is not filled in yet, with stand-ins, so that the rest of it can be checked."""
    said = dict(document)
    transform = {"kind": "sft", **(said.get("transform") or {})}
    kind = transform["kind"]
    harness = said.pop("harness", None)
    if harness:
        transform.setdefault("harness", harness)
    plays = transform.get("environment") or transform.get("external_agent")
    needed = {"dataset": flow.UNNAMED_ROWS} if kind != "abliterate" else {}
    needed |= _NEEDED.get(kind, {})
    transform = {**({} if plays else needed), **transform}
    return {"model": _UNNAMED, **said, "transform": transform}


# What a block says about itself


def renamed(step: Step) -> Iterator[CompatFinding]:
    """What reading an older file moved or left out."""
    notes = step.spec.notes if step.spec else step.recipe.notes if step.recipe else ()
    if notes:
        dropped = any("left out" in note for note in notes)
        remedy = "Update the recipe to remove unused settings." if dropped else "It runs as before."
        yield warn("setting_moved", " ".join(notes), remedy)


def shipped(step: Step) -> Iterator[CompatFinding]:
    """Whether this release has the step."""
    if step.block.unshipped and step.asked.pipe is not None:
        why = f"This release has no `{step.kind}` step for a pipeline."
        yield refuse("stage_not_available", why, step.block.unshipped)


def held_back(step: Step) -> Iterator[CompatFinding]:
    """A model whose own check failed goes no further by itself."""
    folder = step.model.blocked_run_dir
    allowed = step.asked.export_anyway or step.options.export_anyway
    if folder and step.block.requires_unblocked_gate and not (allowed or step.trains):
        yield refuse(
            "ship_gate_blocked",
            f"The check of {folder} held this model back, so `{step.kind}` does not go on with it.",
            f"See why with `actuator explain {folder}`, or pass `--export-anyway`.",
        )


def readable(step: Step) -> Iterator[CompatFinding]:
    """The model must be here when nothing may be fetched."""
    start = step.asked.looks_up and step.start
    if start and not start.step and start.traits and start.traits.offline_missing:
        yield refuse(
            "offline_missing",
            f"`{start.name}` is not on this computer, and it works offline.",
            "Go online (unset `HF_HUB_OFFLINE`), or name a model folder on this computer.",
            {"choose": "model"},
        )


# Asked of every step, then of every training run, then of the whole.
EVERY: tuple[Rule, ...] = (
    renamed,
    shipped,
    held_back,
    readable,
    flow.check_kinds,
    flow.check_inputs,
    flow.check_needs,
    flow.check_access,
    clashes,
    weights.generation,
    weights.rows,
    weights.exported,
    weights.trained_grid,
    weights.live_steering,
    pipeline.files,
    pipeline.packed_parts,
    pipeline.eval_rows,
    pipeline.judges,
    order.check_unused,
)
WHOLE = (order.check_order, pipeline.whole, task_sets.problems)


def check(
    what: ApplianceRecipe | PipelineRecipe | Mapping[str, Any] | str | Sequence[str],
    *,
    model: str | ModelTraits | None = None,
    options: Mapping[str, Any] | None = None,
    machine: Machine | None = None,
    gpus: int = 1,
    **known: Any,
) -> CompatReport:
    """What is wrong with a recipe, a pipeline, a form that is not filled in yet, or blocks by name.

    Without a ``machine`` nothing is asked about the computer. ``known`` are the other facts of
    :class:`Asked`.
    """
    asked = read(what, model, options, machine=machine, gpus=gpus, **known)
    flow.follow(asked)
    found = []
    for step in asked.steps:
        rules = [*EVERY, *(training.RULES if step.trains else ())]
        rules += [load(step.block.rules)] if step.block.rules else []
        # The rules of a block read its options, so they wait until those are right.
        said = [*step.problems, *(f for rule in rules if not step.problems for f in rule(step))]
        ids = (step.id,) if step.id else ()
        found += [
            replace(f, block=f.block or step.kind, stage_ids=f.stage_ids or ids) for f in said
        ]
    found += [finding for rule in WHOLE for finding in rule(asked)]
    canonical = order.canonical_order(asked)
    ordered_codes = ("stage_order_violation", "vocab_trim_after_quantization")
    found = [
        replace(f, stage_order=canonical or None)
        if f.stage_order is None and (f.state == "ordered" or f.code in ordered_codes)
        else f
        for f in found
    ]
    once = {(f.code, f.message): f for f in reversed(found)}
    said = sorted(reversed(once.values()), key=lambda f: not f.is_blocking)
    recipes = {step.id: step.recipe for step in asked.steps if step.recipe is not None}
    return CompatReport(tuple(said), canonical, recipes)


def sharing_for(recipe: ApplianceRecipe, *, gpus: int = 1, read_hub: bool = False) -> str:
    """How a run shares its GPU with vLLM: as its recipe says, or for ``auto`` as well as it can.

    ``shared`` is one copy of the weights for both, ``sleep`` two that take turns, and ``none``
    leaves vLLM as it is.
    """
    said = recipe.trainer_settings.vllm_weight_sharing
    if gpus > 1 or not recipe.trainer_settings.use_vllm:
        return "none"
    if said != "auto":
        return said or "none"
    asked = read(recipe, None, None, read_hub=read_hub)
    flow.follow(asked)
    run = asked.steps[0]
    if run.sharded or run.is_gguf or reasons_against("sharing", run):
        return "none"
    unread = not run.model.config_loaded
    against = unread or training.unserved(run) or reasons_against("one_copy", run)
    return "sleep" if against else "shared"
