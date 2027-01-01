"""What each step takes from the steps before it, what it leaves, and which of that does not fit."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import replace
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.blocks import same_model
from actuator.recipes.compat.files import is_specialist_bundle, on_disk, scope_on_disk
from actuator.recipes.compat.step import Asked, Input, Made, Step, read_model
from actuator.recipes.compat.training import lacks_rows
from actuator.recipes.contracts import (
    BUNDLE_PACKS,
    BUNDLES,
    EXPORT_READS,
    PACKED,
    WEIGHTS,
    CompatFinding,
    refuse,
    warn,
)
from actuator.recipes.schema.places import value_at
from actuator.recipes.stages import acl_allows_target, is_restricted_acl_scope
from actuator.recipes.train.steps import PREPARED_DATA, reads_placeholder, recipe_to_check

ADAPTERS = ("adapter", "lora_gguf")
# Stands in for the examples nobody named, so that the rest can be checked.
UNNAMED_ROWS = "unnamed/rows"
_KINDS = (*WEIGHTS, *BUNDLES, "harness_patch", "verdict")
_ROWS = (
    "acl_filtered_dataset",
    "company_brain_dataset",
    "synthesized_tasks",
    "heldout_data",
)
# What a step can read: the names an input may have for it, and the artifacts that can fill it.
ROLES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "weights": (("model", "source", "input", "quantized", *WEIGHTS), WEIGHTS),
    "model": (("model", "merged"), ("merged",)),
    "adapter": (("adapter",), ADAPTERS),
    "rows": (("dataset", "data", "calibration_data"), _ROWS),
    "sparse_profile": (("sparse_profile",), ("sparse_profile",)),
    "split": (("split", "qualified_split"), ("qualified_split",)),
    "harness_patch": (("harness_patch", "patch"), ("harness_patch",)),
    "traces": (("traces",), ("traces",)),
    "report": (("quarantine",), ("quarantine_report",)),
    "kit": (("source",), ("serving_kit",)),
    "nothing": ((), ()),
    "anything": ((), ()),
}
_TRAINING = ("model", "adapter", "rows", "split", "harness_patch", "traces")
_NAMES = {
    "acl_filtered_dataset": "examples",
    "sparse_profile": "a sparse attention head profile",
    "model": "a whole model",
    "weights": "a model",
    "rows": "examples",
    "split": "a task split",
    "traces": "recorded runs",
    "merged": "16-bit weights",
    "quantized": "a quantized model",
    "adapter": "an adapter",
    "lora_gguf": "a GGUF adapter",
    "gguf": "a GGUF file",
    "vllm": "a model quantized for vLLM",
    "mlx": "a model quantized for MLX",
    "torchao": "a model quantized by TorchAO",
}


def kinds_named(kinds: Any) -> str:
    return " or ".join(_NAMES.get(kind, f"a {kind.replace('_', ' ')}") for kind in kinds)


def reads(step: Step) -> tuple[str, ...]:
    """The roles an input of ``step`` can have."""
    trains = step.block.trains or step.kind == "trace_sft"
    if step.kind == "eval_heldout":
        given: tuple[str, ...] = ("weights", "rows", "sparse_profile")
    else:
        given = ("weights", "rows") if step.block.accepts else _TRAINING if trains else ()
    left = ["adapter", "harness_patch"] if step.agent_on_mac else []
    left += [] if step.block.from_adapter else ["adapter"]
    return step.block.takes or tuple(role for role in given if role not in left)


def role_of(step: Step, entry: Input) -> str:
    roles = reads(step)
    named = (r for r in roles if entry.key in ROLES[r][0] or entry.artifact in ROLES[r][1])
    return next(named, "anything" if "anything" in roles else "")


# What a step takes


def _from_step(step: Step, entry: Input, role: str, made: Iterable[Made]) -> Made | None:
    """The artifact an input names, or the one of that step which fits the input."""
    mine = [m for m in made if m.step == entry.step]
    open_ = role in ("weights", "anything")  # whether the weights fit is asked in ``check_kinds``
    fits = {*(step.block.accepts if open_ else ROLES.get(role, ((), ()))[1])}
    named = entry.artifact or (entry.key in _KINDS and role == "anything" and entry.key)
    if named:
        wanted = {"model": WEIGHTS, "bundle": ("bundle", *BUNDLES)}.get(named, (named,))
        fits = {*wanted} if open_ else fits & {*wanted}
    last = mine[-1] if mine and open_ and not named else None
    return next((m for m in mine if m.kind in fits), last)


def _from_path(entry: Input, role: str) -> Made:
    scope = scope_on_disk(entry.path)
    if role in ("weights", "model", "adapter") and on_disk(entry.path):
        traits = read_model(entry.path)
        return Made(traits.artifact_kind, name=entry.path, traits=traits, scope=scope)
    if is_specialist_bundle(entry.path) or entry.key in BUNDLES:
        return Made("cartridge_bundle", name=entry.path, scope=scope or "restricted:unknown")
    fills = ROLES.get(role, ((), (entry.key,)))[1]
    kind = entry.key if entry.key in fills else next(iter(fills), entry.key)
    return Made(kind, name=entry.path, scope=scope)


def _start(step: Step, made: list[Made]) -> Made | None:
    """The model a step works on: its input, the one it names, the newest, or the pipeline's own."""
    accepts = step.block.accepts or {"merged"}
    wired = {role: m for role, m in reversed(step.taken) if role in ("weights", "model", "adapter")}
    if step.block.trains and step.kind != "abliterate":
        wired.pop("adapter", None)  # it goes on from it, on the model it was trained on
    if wired:
        return next(iter(wired.values()))
    named = step.options.model or step.body.get("model")
    if named:
        traits = read_model(named, read_hub=step.asked.read_hub)
        return Made(traits.artifact_kind, name=str(named), traits=traits)
    held = [m for m in reversed(made) if m.kind in WEIGHTS]
    if "any" in step.block.needs:  # it hands on what it is given, or the newest thing made
        packs = BUNDLE_PACKS if step.kind == "bundle" else (WEIGHTS, BUNDLES)
        given = [m for _, m in step.taken if m.kind != "verdict"]
        given += [m for kinds in packs for m in reversed(made) if m.kind in kinds]
        return next(iter(given), None)
    if "anything" in step.block.takes:  # it names what it works on
        return step.asked.start
    # What works on adapters too takes the newest weights as they are, and one that wants whole
    # weights must be told of an adapter nobody merged.
    newest = held[0].kind if held and step.block.accepts else ""
    if "adapter" in accepts and newest or "merged" in accepts and newest in ADAPTERS:
        return held[0]
    return next((m for m in held if m.kind in accepts), step.asked.start)


def awaited(step: Step) -> list[str]:
    """The prepared data a step asks for by name, as in ``dataset: $acl_filter``."""
    return [name[1:] for name in PREPARED_DATA if step.spec and reads_placeholder(name, step.spec)]


def _prepared(step: Step, made: list[Made]) -> Iterator[Made]:
    """The rows of earlier steps that a step asks for by name."""
    for name in awaited(step):
        wanted = PREPARED_DATA[f"${name}"][0]
        yield from [m for m in made if m.kind == wanted][-1:]


def _compile(step: Step) -> None:
    """Read the recipe a training step runs, on the model and the rows it is given."""
    taken = dict(reversed(step.taken))
    adapter = taken.get("adapter")
    rows = taken.get("rows")
    start = step.start
    whole = start is not None and (start.step or start.kind not in ADAPTERS)
    given = {
        "model": start.name if whole else None,
        "rows": rows and (rows.name if not rows.step else rows.kind),
        "adapter": adapter and (adapter.step or adapter.name),
        "seen": {before.kind for before in step.before},
        "machine": step.asked.machine,
        "gpus": step.asked.gpus,
        "read_hub": step.asked.read_hub,
    }
    try:
        step.recipe = recipe_to_check(step.asked.pipe, step.spec, **given)
        if step.recipe and lacks_rows(step.recipe.transform):
            given["rows"] = UNNAMED_ROWS
            step.recipe = recipe_to_check(step.asked.pipe, step.spec, **given)
    except (ActuatorRefusal, ValueError) as exc:
        code = getattr(exc, "code", None)
        code = "invalid_step_recipe" if code in (None, "refused") else code
        wrong = [f"`{p.path}`: {p.message}" for p in getattr(exc, "problems", ())] or [str(exc)]
        how = "Correct the `recipe` of this step."
        step.problems += [refuse(code, f"{step.named}: {why}", how) for why in wrong]


# What a step leaves


def gives_scope(step: Step) -> str:
    """The access scope of what a step makes, from user-stated values only (not class defaults)."""
    o = step.options
    said = o.get("target_acl_scope") or o.get("output_acl_scope") or o.get("acl_scope")
    if not said and step.body:
        said = value_at(step.body, "transform.acl_scope")
    if step.kind in ("company_brain", "acl_filter"):
        said = said or o.get("source_acl_scope")
    elif not said and step.kind == "export":  # a copy is for whom the original is
        said = step.scope or (step.start and step.start.scope)
    return str(said or step.scope or step.asked.scope)


def _kinds_left(step: Step) -> tuple[str, ...]:
    """The kinds of things a step makes."""
    kind = step.kind
    if step.block.eval_only:
        return ("verdict",)
    if kind.startswith("quantize_"):
        return (kind.removeprefix("quantize_"),)
    if kind == "export":
        form = step.options.format or "passthrough"
        given = step.start.kind if step.start else "bundle"
        return (given if form == "passthrough" else form,)
    if kind == "abliterate":
        return (step.options.output or "merged",)
    hinted = tuple(hint.partition(" ")[0] for hint in step.block.outputs_hint)
    if not step.trains or not set(hinted) <= {"adapter", "merged"}:
        return hinted
    alone = step.asked.pipe is None  # one recipe merges by itself what it exports
    held = ("heldout_data",) if not alone and step.recipe.eval.mode != "none" else ()
    if alone or step.recipe.lora is None or step.recipe.saved_as == "merged":
        return (*held, "merged")
    return (*held, *(ADAPTERS if step.recipe.saved_as == "lora-gguf" else ("adapter",)))


def _converted(step: Step) -> dict[str, Any]:
    """What a conversion makes of a model, whatever it was before."""
    dense = ("is_moe", "is_mla", "is_fused_qkv", "gguf_drops_output")
    return {
        **dict.fromkeys(dense, False),
        "num_nextn_predict_layers": 0,
        "architectures": ("Qwen3_5ForCausalLM",),
        "model_type": "qwen3_5_text",
        "is_hybrid": True,
        "non_interval_hybrid": not _keeps_interval(step.model.num_hidden_layers, step.options),
        "config_loaded": True,
    }


def _keeps_interval(count: int | None, options: Mapping[str, Any]) -> bool:
    """Whether a converted model has full attention on every k-th layer, as MLX needs."""
    from actuator.doors.convert import fixed_interval, select_full_attention_layers

    share = options.get("full_attn_ratio") or 0.25
    named = options.get("full_attn_layers")
    count = count or (max(named) + 1 if named else round(8 / share))
    try:
        full = select_full_attention_layers(count, full_attn_ratio=share, explicit_layers=named)
    except ActuatorRefusal:  # a layer that the model does not have
        return False
    kinds = ["full_attention" if layer in full else "linear" for layer in range(count)]
    return fixed_interval(kinds) is not None


def _leave(step: Step) -> tuple[Made, ...]:
    if step.block.unshipped:
        return ()
    start = step.start
    carried = same_model(step.kind.partition("_")[0], step.options) and start and start.weights
    written = {"quantization_config": None, "offline_missing": False, "blocked_run_dir": None}
    traits = replace(step.model, **written, **(_converted(step) if step.kind == "convert" else {}))
    scope = gives_scope(step)
    about = tuple(m for role, m in step.taken if m.kind != "verdict" and role != "rows")
    about = about or ((start,) if start else ())
    return tuple(
        Made(
            kind,
            step.id,
            step.model_name,
            carried or step.id,
            replace(traits, artifact_kind=kind) if kind in WEIGHTS else None,
            scope,
            about if kind == "verdict" else (),
        )
        for kind in _kinds_left(step)
    )


def follow(asked: Asked) -> None:
    """Give every step what it takes, and note what it leaves for the next."""
    made: list[Made] = []
    for step in asked.steps:
        if asked.named:
            step.start = asked.start
            continue
        for entry in step.inputs:
            role = role_of(step, entry)
            found = _from_path(entry, role) if entry.path else _from_step(step, entry, role, made)
            step.taken += [(role, found)] if found else []
        step.start = _start(step, made)
        for item in _prepared(step, made):
            if item.kind in _ROWS:
                step.taken.append(("rows", item))
            else:
                step.taken.append(("skills", item))
        if step.spec is not None:
            _compile(step)
        step.leaves = _leave(step)
        made += step.leaves


# What does not fit


def _of(made: Made) -> str:
    return f"step `{made.step}` leaves" if made.step else f"`{made.name}` holds"


def check_kinds(step: Step) -> Iterator[CompatFinding]:
    """Every block says which kinds of model it accepts; whatever it is given is asked here."""
    accepts = step.block.accepts
    if step.trains:  # only MLX trains on what it quantized
        accepts = {"adapter", "gguf", "merged", "quantized"}
        accepts |= {"mlx"} if step.engine == "mlx" else set()
    elif step.kind == "export":
        accepts = EXPORT_READS.get(step.options.format, accepts)
    given = [step.start]
    if "anything" in step.block.takes:
        given = [m for role, m in step.taken if role == "anything"]
        given = given or [step.start] * ("any" in step.block.needs)
    own = step.kind == "mergekit" and step.options.config  # its file names the models
    for one in filter(None, given):
        if accepts and (one.step or step.taken or not own):
            yield from _misfit(step, one, accepts)


def _misfit(step: Step, given: Made, accepts: Collection[str]) -> Iterator[CompatFinding]:
    quantized = given.kind == "merged" and given.traits is not None and given.traits.is_quantized
    kind = "quantized" if quantized else given.kind
    if kind in accepts:
        return
    if "merged" in accepts and given.kind in ADAPTERS:
        yield refuse(
            "unmerged_adapter",
            f"{step.named} works on a whole model, and {_of(given)} an adapter that is not merged "
            "into one.",
            "Add a `merge_base` step before it, or train with `export.format: merged`.",
        )
        return
    unspecified = given.name == "<unspecified>" and given.kind == "merged" and not quantized
    if given.step or (step.asked.alone and not unspecified) or quantized or given.kind != "merged":
        wants = kinds_named(sorted(accepts))
        maker = f"before step `{given.step}`" if given.step else "from the 16-bit model"
        packed = "merged" in accepts and (quantized or given.kind in PACKED)
        yield refuse(
            "artifact_kind_mismatch",
            f"{step.named} works on {wants}, and {_of(given)} {kinds_named([kind])}.",
            f"Run it {maker}." if packed else f"Give it {wants}.",
            **({"received": given.kind} if packed else {}),
        )


def check_inputs(step: Step) -> Iterator[CompatFinding]:
    """Whether each input is one the step reads, and something the step it names really makes."""
    roles = reads(step)
    filled: dict[str, list[str]] = {}
    for entry in step.inputs:
        role = role_of(step, entry)
        maker = next((s for s in step.before if s.id == entry.step), None)
        if not role:
            keys = ", ".join(f"`{key}`" for r in roles for key in ROLES[r][0][:2])
            yield refuse(
                "unconsumed_step_input",
                f"{step.named} reads no input named `{entry.key}`.",
                f"Name it for what it is: {keys}." if keys else "Remove it.",
            )
        elif maker is not None and not _from_step(step, entry, role, maker.leaves):
            wanted = kinds_named([entry.artifact or (entry.key if role == "anything" else role)])
            makes = kinds_named(m.kind for m in maker.leaves) or "nothing a later step reads"
            yield refuse(
                "incompatible_step_input",
                f"{step.named} asks step `{maker.id}` for {wanted}, and it makes {makes}.",
                "Wire a step that makes it.",
            )
        if role not in ("", "anything", "adapter"):
            filled.setdefault(role, []).append(f"inputs.{entry.key}")
    if "traces" in filled:  # a step can name them itself too
        said = {**(step.body.get("transform") or {}), **step.options}
        filled["traces"] += [key for key in ("traces", "source", "dataset") if said.get(key)]
    for role, keys in filled.items():
        if len(keys) > 1:
            yield refuse(
                "two_inputs_for_one_role",
                f"{step.named} takes {kinds_named([role])} once, and `{'` and `'.join(keys)}` both "
                "bring one.",
                "Keep one of them.",
            )


def check_needs(step: Step) -> Iterator[CompatFinding]:
    """Whether a step has the thing it cannot do without."""
    if step.asked.pipe and step.trains and step.t.dataset == UNNAMED_ROWS:
        yield (warn if step.asked.draft else refuse)(
            "dataset_needed",
            f"{step.named} names no examples to learn from.",
            "Name some in `recipe.transform.dataset`, or give `--data`.",
            {"choose": "data"},
        )
    needs = {*(step.block.needs if step.asked.pipe else ())}
    what = kinds_named(sorted(step.block.accepts if needs == {"weights"} else needs))
    has = {name for role, made in step.taken for name in (role, made.kind)}
    has |= {key for key, value in step.options.items() if value}
    if (
        "weights" in needs
        and step.start
        and (step.start.step or step.start.kind in step.block.accepts)
    ):
        has.add("weights")
    if "any" in needs:
        what = "something to deliver"
        has |= needs if step.start else set()
    if needs and not needs & has:
        yield refuse(
            "missing_step_input",
            f"{step.named} needs {what}, and no step before it makes one.",
            "Put the step that makes it first, or name one in `inputs`.",
        )


def check_verdict(step: Step) -> Iterator[CompatFinding]:
    """A bundle must deliver the weights, and the harness, that its verdict is about."""
    given = [m for _, m in step.taken if m.kind != "verdict"]
    made = [m for before in step.before for m in before.leaves]
    given = given or [step.start] * bool(step.start)
    said = [m for _, m in step.taken if m.kind == "verdict"]
    wired = bool(said)
    said = said or [m for m in made if m.kind == "verdict"][-1:]
    for verdict in said:
        for one in given:
            alike = [m for m in verdict.about if (m.kind in WEIGHTS) == (one.kind in WEIGHTS)]
            same = [m for m in alike if (m.weights or m.name) == (one.weights or one.name)]
            if not alike or same or not (one.step or wired) or one.kind in BUNDLES:
                continue
            judged = alike[0].step or alike[0].name
            yield refuse(
                "bundle_evaluated_artifact_mismatch",
                f"{step.named} delivers what step `{one.step}` made, but step `{verdict.step}` "
                f"judged `{judged}`.",
                f"Wire `{judged}` into the inputs of `{step.id}`, or judge what is delivered.",
            )


# Who may read it

_READERS = (
    "weights",
    "model",
    "adapter",
    "rows",
    "skills",
    "anything",
    "harness_patch",
    "traces",
)


def check_access(step: Step) -> Iterator[CompatFinding]:
    """Nothing a step reads may reach people its scope keeps out."""
    if not (step.leaves or step.trains) or step.block.eval_only:
        return
    gives = gives_scope(step)
    o = step.options
    taken = [m for role, m in step.taken if role in _READERS]
    if step.start and step.start not in taken and not (step.inputs and step.block.trains):
        taken.append(step.start)
    cleared = o.weight_eligible is True and not is_restricted_acl_scope(gives)
    cleared = cleared and step.trains
    sources = [(_of(m), m.scope) for m in taken if m.scope]
    own = o.source_acl_scope or o.data_acl_scope or o.dataset_acl_scope or step.scope
    if step.kind not in ("company_brain", "acl_filter"):  # they keep back what they must
        sources.append(("its own data is", own))
    if step.trains:
        data = str(step.t.dataset or "").strip()
        if data.lower().startswith("company_brain:"):
            sources.append((f"`{data}` is", data.partition(":")[2].strip()))
    for source, scope in dict.fromkeys(sources):
        if scope and not cleared and not acl_allows_target(str(scope), gives):
            yield refuse(
                "acl_scope_leak",
                f"{step.named} makes something for `{gives}`, and {source} for `{scope}` only.",
                f"Set `acl_scope: {scope}` on it"
                + (", or `weight_eligible: true` once these examples are cleared." * step.trains),
                source_scope=str(scope),
            )
