"""What a pipeline needs beside weights: files that exist, rows to judge on, judges of their own."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import product
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat.files import has_unseen_rows, on_disk
from actuator.recipes.compat.step import Asked, Step, reward_names
from actuator.recipes.contracts import PACKED, CompatFinding, refuse, warn
from actuator.recipes.gguf_header import resolve_gguf_shards_strict

_TOPICS = ("topic_pos", "topic_neg", "eval_topic")
_ROWS = (*_TOPICS, "data", "dataset", "eval_data", "calibration_data", "safety_data", "pack")
_ROWS += ("retain_dataset", "protect", "calibrate_judge", "redteam_pack", "imatrix_path")
_MODELS = ("model", "base_model", "teacher_model", "against", "adapter", "merged", *PACKED)
# Options that take the path of a file and no Hub name, by the kind of step.
_FILES_ONLY = {
    "abliterate": _TOPICS,
    "convert": ("eval_data",),
    "eval_safety": ("data", "dataset"),
    "mergekit": ("config",),
}


def _named(step: Step) -> dict[str, Any]:
    """The files, datasets and models that a step names, by the setting that names each."""
    said: dict[str, Any] = {}
    if step.asked.pipe and not step.before:
        said = {key: getattr(step.asked.pipe, key) for key in ("calibration_data", "eval_data")}
    if step.start and not step.start.step:
        said["model"] = step.start.name
    if step.trains:
        read = ("dataset", "teacher_model", "retain_dataset")
        said |= {f"transform.{key}": getattr(step.t, key) for key in read}
    said |= {key: value for key, value in step.options.items() if value}
    said |= {f"inputs.{entry.key}": entry.path for entry in step.inputs if entry.path}
    checks = step.options.behavioral_checks or ()
    packs = [check for check in checks if isinstance(check, Mapping)]
    return said | {
        f"behavioral_checks.{check.get('name')}.pack": check.get("pack") for check in packs
    }


def files(step: Step) -> Iterator[CompatFinding]:
    """Whether what a step reads is on this computer, unless an earlier step writes it."""
    from actuator.recipes.pipeline.types import looks_like_local_dataset_path

    if not step.asked.looks_up:
        return
    pipe = step.asked.pipe
    written = [pipe and pipe.report, *(value for s in step.before for value in s.options.values())]
    folders = [Path(value).resolve() for value in written if isinstance(value, str) and value]
    files_only = (*_FILES_ONLY.get(step.kind, ()), "split")
    for setting, name in _named(step).items():
        key = setting.rpartition(".")[2]
        plain = isinstance(name, str) and (looks_like_local_dataset_path(name) or key in files_only)
        code = "model_not_found" if key in _MODELS else "dataset_not_found"
        if not plain or on_disk(name) or not (key in files_only or key in (*_ROWS, *_MODELS)):
            continue
        path = Path(name).expanduser().resolve()
        if not any(map(path.is_relative_to, folders)):
            yield refuse(
                code,
                f"`{setting}: {name}`: there is no {path}.",
                "Correct the path, or take what an earlier step makes with `inputs`.",
                {"choose": "model" if key in _MODELS else "data"},
            )


def packed_parts(step: Step) -> Iterator[CompatFinding]:
    """A GGUF model may be several files, and all of them must be there."""
    model = Path(step.model_name).expanduser()
    inside = step.recipe.gguf_file if step.recipe and model.is_dir() else None
    if (step.start and step.start.step) or not (inside or model.suffix.lower() == ".gguf"):
        return
    try:
        if model.exists():
            resolve_gguf_shards_strict(model / inside if inside else model, check_header=False)
    except ActuatorRefusal as exc:
        folder = model if inside else model.parent
        held = ", ".join(sorted(path.name for path in folder.glob("*.gguf"))[:8])
        yield refuse(
            "model_not_found",
            str(exc).removesuffix("Nothing was run.").strip(),
            f"Put what is missing there, or name another file: {folder} holds {held or 'none'}.",
            {"choose": "model"},
        )


def eval_rows(step: Step) -> Iterator[CompatFinding]:
    """A judgment needs examples that nothing was trained on."""
    if step.kind not in ("eval_heldout", "eval_quantized"):
        return
    o = step.options
    pipe = step.asked.pipe
    given = o.data or o.dataset or o.eval_data or (pipe and pipe.eval_data)
    given = given or any(entry.key in ("data", "dataset") for entry in step.inputs)
    kept = map(has_unseen_rows, (step.model_name, o.against))
    earlier = any(
        s.trains and (step.kind == "eval_quantized" or s.recipe.eval.mode != "none")
        for s in step.before
    )
    if not (given or earlier or any(kept)):
        yield (warn if step.asked.draft else refuse)(
            "eval_data_missing",
            f"{step.named} has no examples to judge the model on.",
            "Name some in `data`, in `eval_data` for the whole recipe, or give `--eval-data`.",
            {"choose": "data"},
        )


def _group_judges(step: Step) -> list[str]:
    rewards = reward_names(step.t.reward) if step.trains else ()
    return [name for name in rewards if "judge:group:" in name.lower()]


def _verdict_judge(step: Step) -> str:
    """The model that judges the result of a step; words for judging by rule name none."""
    from actuator.eval.behavioral import _clean_judge

    named = step.options.judge
    if step.trains:
        named = str(step.recipe.eval.judge or "").removeprefix("judge:")
    return _clean_judge(named) or ""


def judges(step: Step) -> Iterator[CompatFinding]:
    """A judge favours models of its own family."""
    from actuator.eval.providers import same_model_family

    trainers = _group_judges(step)
    if step.trains and step.s.sequential_judge_model:
        trainers.append(step.s.sequential_judge_model)
    verdict = _verdict_judge(step)
    audits = step.kind in ("eval_safety", "eval_epistemic")
    pairs = [(judge, step.model_name, "judge_same_family") for judge in trainers]
    pairs += [(verdict, step.model_name, "judge_same_family")] * audits
    if verdict:
        earlier = (judge for s in (*step.before, step) for judge in _group_judges(s))
        pairs += [(verdict, judge, "judge_group_same_family_as_verdict") for judge in earlier]
    for judge, other, code in pairs:
        same, family = same_model_family(judge, other) if judge and other else (False, "")
        if same:
            trained = "the judge that trained it" if "verdict" in code else "the model it judges"
            yield refuse(
                code,
                f"`{judge}` is of the same family ({family}) as {trained}, `{other}`, and a judge "
                "favours its own kind.",
                "Name a judge of another family.",
            )


def whole(asked: Asked) -> Iterator[CompatFinding]:
    """What is asked of a pipeline as one."""
    pipe = asked.pipe
    if pipe is None:
        return
    from actuator.actuators._calibration import assert_disjoint_files

    kinds = {step.kind for step in asked.steps}
    if not asked.steps:
        yield refuse(
            "empty_pipeline", "Every step of this recipe is switched off.", "Switch one on."
        )
    if asked.export_mode and not kinds & {"cartridge", "soft_prompt_compose"}:
        yield refuse(
            "pipeline_export_flag_unsupported",
            f"`--export {asked.export_mode}` is for one training run, and this recipe has steps.",
            "Remove `--export`, and add an `export` step.",
        )
    fits = {pipe.calibration_data, *(step.options.calibration_data for step in asked.steps)}
    judged = {pipe.eval_data, *(step.options.eval_data for step in asked.steps)}
    judged |= {step.options.data for step in asked.steps if step.block.eval_only}
    for one, other in product(fits - {None}, judged - {None}):
        try:
            assert_disjoint_files(one, other)
        except ActuatorRefusal as exc:
            yield refuse(
                "calibration_eval_overlap",
                f"The model would be judged on examples that it was fitted to: {exc}",
                "Name other examples in `calibration_data` or in `eval_data`.",
                {"choose": "data"},
            )
