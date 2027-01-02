"""``actuator run``, ``resume`` and ``stop``: execute a recipe, continue one, or stop early."""

from __future__ import annotations

import contextlib
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt
from actuator.cli._render import labelled, render_account
from actuator.cli.commands import (
    EXIT_BLOCKED,
    EXIT_OK,
    EXIT_REFUSED,
    find_recipe,
    parser,
    read_recipe,
)
from actuator.cli.commands.doctor import processor_note
from actuator.cli.commands.options import settings_of
from actuator.cli.commands.runs import (
    RECIPE_FILE,
    claimed,
    give_up,
    is_pipeline_run_dir,
    last_checkpoint,
    pipeline_resume_point,
    resume_point,
    step_of,
    write_recipe,
)
from actuator.cli.commands.validate import is_mergekit, pipeline_mde_line
from actuator.cli.declare import typed_flags
from actuator.cli.flags import OVER_ALL_STEPS, PIPELINE_ONLY
from actuator.data import rows
from actuator.errors import ActuatorRefusal, relay_refusal
from actuator.eval.spec import HELDOUT
from actuator.io.atomic import read_json
from actuator.io.checkpoints import is_fsdp_checkpoint, random_state_ranks
from actuator.recipes import hardware, pipeline, stages
from actuator.recipes.hardware import home
from actuator.recipes.memory.settings import method_name
from actuator.recipes.pipeline import run_steps_pipeline
from actuator.recipes.schema import load_recipe_or_pipeline, put
from actuator.recipes.schema.places import value_at
from actuator.recipes.stages import PipelineRecipe
from actuator.recipes.train import GOAL_WORDS, as_yaml, complete
from actuator.runtime import launch
from actuator.runtime._process import stops_on_sigterm


def steps_of(recipe: Any) -> str:
    return " -> ".join(f"{step.id} ({step.kind})" for step in recipe.enabled_steps())


def print_dry_run(recipe: Any, notes: Sequence[str], warnings: Sequence[str]) -> None:
    lines = list(notes)
    steps = isinstance(recipe, PipelineRecipe)
    if steps:
        lines += [f"Pipeline steps: {steps_of(recipe)}", *pipeline.coopt_plan_notes(recipe)]
        warnings = warnings or ["clean (0 incompatible, 0 degraded)"]
    lines += [f"Compatibility: {w}" for w in warnings]
    if steps:
        mde = pipeline_mde_line(recipe)
        if mde:
            lines.append(mde)
    elif recipe.transform.external_agent is not None:
        lines.append("Your agent is started once when the run begins.")
    lines.append("Dry run (read-only): nothing was written to disk.")
    print("\n".join(f"# {line}" for line in lines))


def _planned(recipe: Any, held: Any) -> list[str]:
    return (
        pipeline.check_summary(recipe, held)
        + pipeline.pre_flight_notes(recipe, held)
        + pipeline.outside_calls(recipe, held)
        + processor_note(recipe)
    )


def _split_notes(recipe: Any) -> list[str]:
    named = recipe.transform.dataset
    split = (
        read_json(Path(named).expanduser().with_name("split.json"))
        if named and rows.split_parts(named)
        else None
    )
    if not split:
        return []
    notes: list[str] = []
    copies = split.get("copies_set_aside")
    if copies:
        notes.append(
            f"{copies:,} duplicate example{'s' * (copies != 1)} set aside before the split"
        )
    unused = ", ".join(split.get("unused_columns") or ())
    if unused:
        reads = "a reward may still read them; " if recipe.transform.kind == "grpo" else ""
        notes.append(
            f"your data's columns not trained on: {unused} ({reads}--columns names the columns to read)"
        )
    if split.get("split_note"):
        notes.append(split["split_note"])
    if split.get("revision_verified") is False:
        notes.append(
            "the Hub could not be asked (or offline mode is on), so the copy of the data already "
            "on this computer was read, which may not be the revision you pinned"
        )
    return notes


def _where(recipe: Any, gpus: int) -> str:
    s = recipe.trainer_settings
    if s.engine == "mlx" or s.device == "mps":
        return "this Mac"
    if s.device == "cpu" or hardware.detect().kind != "cuda":
        return "this computer's processor (CPU)"
    server = ", and another for vLLM's server" if launch.serves(recipe) else ""
    return ("an NVIDIA GPU" if gpus == 1 else f"{gpus} NVIDIA GPUs") + server


def _exported(recipe: Any, gpus: int) -> str:
    s = recipe.trainer_settings
    in_4bit = recipe.quantization is not None or s.experts_in_4bit is True
    apart = launch.needs_processes(recipe, gpus) or s.engine == "mlx"
    if recipe.saved_as != "merged" or recipe.lora is None or apart or not in_4bit:
        return recipe.saved_as
    mode = "fast" if recipe.eval.mode == "fast" else "single-process"
    return (
        f"adapter (4-bit {mode} mode writes the adapter; run actuator export --merged or --eval "
        "strict --export merged for 16-bit merged weights)"
    )


def plan_lines(
    recipe: Any, folder: Path, data: str | None, gpus: int, notes: Sequence[str], held: Any
) -> list[str]:
    transform = recipe.transform
    doing = GOAL_WORDS.get(transform.kind.replace("_", "-"), "training").partition(" (")[0]
    length = "auto budget"
    if recipe.budget is not None:
        epochs = recipe.budget.epochs
        length = (
            f"{epochs} pass{'es' * (epochs != 1)} over the data"
            if epochs
            else f"{recipe.budget.steps} steps"
        )
    named = recipe.named_recipes
    which = " then ".join(f"the {n} recipe" for n in named.names) + ": " if named else ""
    asked = {
        "mode": recipe.eval.mode,
        "judge": recipe.eval.judge,
        "canary": recipe.eval.canary and "on",
        "strict-gate": recipe.eval.strict_gate and "on",
        "also": ", ".join(c.probe for c in recipe.eval.checks or () if c.probe != HELDOUT),
        "export": _exported(recipe, gpus),
    }
    kind = f"{method_name(transform.kind)}{' with LoRA' * (recipe.lora is not None)}"
    said = {
        "Folder": folder,
        "Data": data or transform.environment or transform.dataset,
        "Model": recipe.model.split("@")[0],
        "Training": f"{which}{doing} ({kind}), {length}, on {_where(recipe, gpus)}",
        "Verdict": ", ".join(f"{k}={v}" for k, v in asked.items() if v),
    }
    lines = [line for label, text in said.items() if text for line in labelled(label, [str(text)])]
    return lines + labelled("Note", [*notes, *_split_notes(recipe), *_planned(recipe, held)])


def cmd_stop(args: Any) -> int:
    stop = launch.request_stop(args.run)
    print(
        f"Asked the run in {args.run} to stop ({stop}). It ends after the step it is on, keeps "
        f"the model, and judges it. Then: actuator explain {args.run} --plain"
    )
    return EXIT_OK


def _resume_pipeline(args: Any, run: Path) -> int:
    fixed = typed_flags(args, "gpus", "fsdp_offload", "stop_after_round")
    if fixed:
        raise ActuatorRefusal(
            f"{' and '.join(fixed)} cannot change when a pipeline run resumes: each step keeps "
            f"what it began with. Run `actuator resume {run}` without. Nothing was run.",
            code="compat_conflict",
            facts={"unsupported_flags": fixed, "run": str(run)},
        )
    recipe = stages.load_pipeline_document(pipeline_resume_point(run))
    with stops_on_sigterm():
        done = run_steps_pipeline(
            recipe,
            out_dir=Path(args.out) if args.out else run,
            resume=True,
            resume_from=run,
            allow_hub=True,
            overwrite=args.overwrite,
            export_anyway=args.export_anyway,
            verbose=getattr(args, "verbose", False),
        )
    print(
        f"  resumed pipeline {run.name} in {done.run_dir}\n"
        f"  final artifact: {done.artifact_path} ({done.verdict})\n  receipt: {done.receipt_path}"
    )
    return done.exit_code


def cmd_resume(args: Any) -> int:
    run = Path(args.run)
    with pipeline.using(run):
        if is_pipeline_run_dir(run):
            return _resume_pipeline(args, run)
        checkpoint = resume_point(run)
    sharded = is_fsdp_checkpoint(checkpoint)
    if sharded and args.gpus == 1:
        raise ActuatorRefusal(
            f"{checkpoint} is an FSDP checkpoint, which resumes only under FSDP on 2 or more GPUs. "
            "Leave out --gpus 1, or pass --gpus 2 (or more). Nothing was run."
        )
    if args.gpus is None:
        ranks = random_state_ranks(checkpoint)
        args.gpus = max(ranks[-1] + 1 if ranks else 1, 2 if ranks or sharded else 1)
    launch.check_gpus(args.gpus)
    written = run / RECIPE_FILE
    document = read_recipe(written)
    notes: list[str] = []
    if sharded and not args.fsdp_offload:
        args.fsdp_offload = launch.takes_offload(load_recipe(written, args), args.gpus)
        how = "enabling --fsdp-offload" if args.fsdp_offload else "resuming with FSDP2"
        notes = labelled("FSDP", [f"{checkpoint.name} was saved by FSDP; {how}"])
    training = dict(document.get("training") or {})
    again = str(written) + (
        ", with its training.resume_from_checkpoint removed"
        if training.pop("resume_from_checkpoint", None)
        else ""
    )
    training["resume_from_checkpoint"] = str(checkpoint.resolve())
    if args.stop_after_round is None:
        training.pop("stop_after_round", None)
    else:
        training["stop_after_round"] = args.stop_after_round
    text = (
        f"# Resumed from {checkpoint.resolve()} (source: {written.resolve()}).\n"
        + yaml.safe_dump(document | {"training": training}, sort_keys=False)
    )
    with claimed(args, run.with_name(f"{run.name}-resumed"), {"RUN": [checkpoint, written]}):
        path = write_recipe(args, text)
        _, torn = last_checkpoint(run)
        notes += labelled("Skipped", [f"{problem}, so it was passed over" for problem in torn])
        said = f"{run} from step {step_of(checkpoint)}; {run} is left as it is"
        if args.verbose:
            print(f"{text}\n  wrote {path}, on {args.gpus} GPU{'s' * (args.gpus > 1)}")
        print("\n".join([*labelled("Resuming", [said]), *notes]))
        return start_written(args, path, again=again)


def start_written(args: Any, path: Path, **how: Any) -> int:
    named = (
        "overwrite",
        "verbose",
        "gpus",
        "fsdp_offload",
        "reflection_model",
        "reflection_api_base",
        *OVER_ALL_STEPS,
    )
    given = parser.options(
        "run", recipe=str(path), out=str(path.parent), **{n: getattr(args, n, None) for n in named}
    )
    given.claimed = args.claimed
    given.created = args.created
    try:
        return start(given, load_recipe(path, given), **how)
    finally:
        args.claimed = given.claimed
        args.created = given.created


def load_recipe(path: str | Path, args: Any) -> Any:
    recipe = load_recipe_or_pipeline(path)
    if not isinstance(recipe, PipelineRecipe):
        return recipe
    return pipeline.with_choices(recipe, vars(args) | {"calibration_data": args.data})


def _named_recipe(args: Any) -> Any:
    named = args.recipe
    args.recipe = str(find_recipe(named))
    if is_mergekit(read_recipe(args.recipe, strict=False)):
        raise ActuatorRefusal(
            f"{named} is a model-merge configuration, which actuator merge reads, not a training "
            f"recipe: actuator merge {named} --out <dir>. Nothing was run."
        )
    recipe = load_recipe(args.recipe, args)
    steps = isinstance(recipe, PipelineRecipe)
    if steps and args.no_cache:
        raise ActuatorRefusal(
            f"--no-cache applies to recipes of one training run, and {named} has several steps. To measure "
            f"their originals again, delete {home() / 'measurements'}. Nothing was run."
        )
    useless = [] if steps else typed_flags(args, *PIPELINE_ONLY)
    if useless:
        raise ActuatorRefusal(
            f"{', '.join(useless)} appl{'y' if useless[1:] else 'ies'} to pipeline recipes (steps:), "
            f"and {named} is a training recipe. Use `actuator train`, or edit the recipe. Nothing was run."
        )
    asked = settings_of(args)
    typed = {p: f for p, f in asked.typed.items() if p not in OVER_ALL_STEPS}
    if steps and typed:
        shown = " and ".join(dict.fromkeys(typed.values()))
        keys = ", ".join(f"{p}: {asked.settings[p]}" for p in typed)
        raise ActuatorRefusal(
            f"{shown} set what one training run does, and {named} has several steps. Set {keys} "
            "under `recipe:` of the step it is for. Nothing was run."
        )
    return recipe


def _dry_run(args: Any, recipe: Any) -> int:
    steps = isinstance(recipe, PipelineRecipe)
    if steps:
        recipe = recipe.model_copy(update={"report": args.out or recipe.report})
    asked = (
        {
            "export_mode": getattr(args, "export.format", None),
            "has_reflection_lm": bool(args.reflection_model),
            "starts": True,
        }
        if steps
        else {}
    )
    with contextlib.redirect_stdout(sys.stderr):
        report, *_ = launch.preflight(
            recipe, args.gpus, offload=args.fsdp_offload, runs=False, read_hub=False, **asked
        )
    stated = {
        "exclude_none": True,
        "exclude_unset": not steps,
        **({"exclude": {"source"}} if steps else {}),
    }
    print(
        as_yaml(recipe.model_dump(mode="json", **stated), {} if steps else recipe.reasons), end=""
    )
    for name, sub in report.recipes.items():
        held = sub.model_dump(mode="json")
        lines: dict[str, Any] = {}
        for path in sub.reasons:
            put(lines, path, value_at(held, path))
        print(f"# Step {name}, where its recipe says nothing:")
        print(textwrap.indent(as_yaml(lines, sub.reasons), "#   "), end="")
    held = None if steps else pipeline.plan_held_out(recipe, read_hub=False)
    print_dry_run(
        recipe, [] if steps else [*recipe.notes, *_planned(recipe, held)], report.warnings
    )
    return EXIT_OK


def print_run_account(run: Path, *, typed_flags: bool, recipe: str | None = None) -> None:
    if (run / RECEIPT_FILENAME).is_file():
        print(
            "\n".join(
                render_account(read_receipt(run), run, typed_flags=typed_flags, recipe=recipe)
            )
        )


def cmd_run(args: Any) -> int:
    if launch.inside_launch():
        with stops_on_sigterm():
            return pipeline.run_recipe(args)
    launch.check_gpus(args.gpus)
    recipe = _named_recipe(args)
    if isinstance(recipe, PipelineRecipe):
        carried_steps = getattr(args, "_carried_step_notes", None) or {}
        for step in recipe.steps:
            prior = carried_steps.get(step.id)
            if prior:
                step._notes = tuple(dict.fromkeys([*prior, *step.notes]))
    else:
        prior_notes = getattr(args, "_carried_notes", ()) or ()
        if prior_notes:
            recipe._notes = tuple(dict.fromkeys([*prior_notes, *recipe.notes]))
        typed = settings_of(args, recipe).settings
        if args.model is not None:
            typed["model"] = args.model
        if args.data is not None:
            typed["transform.dataset"] = args.data
        if args.dry_run and args.out is not None:
            typed["report"] = args.out
        recipe = complete(recipe.having(typed) if typed else recipe, gpus=args.gpus or 1)
    return _dry_run(args, recipe) if args.dry_run else start(args, recipe)


def start(
    args: Any,
    recipe: Any,
    *,
    trains_on: str | None = None,
    notes: Sequence[str] = (),
    again: str | None = None,
) -> int:
    run = pipeline.run_folder(args.out or recipe.report, args.new_run_id)
    by_train = trains_on is not None
    wrote = labelled("Recipe", [f"{run / RECIPE_FILE} (every setting, with the reason for it)"])

    def plan(held: Any) -> None:
        lines = (
            processor_note(recipe)
            if args.verbose
            else plan_lines(recipe, run, trains_on, args.gpus, notes or recipe.notes, held)
            + wrote * by_train
        )
        if lines:
            print("\n".join(lines), flush=True)

    if isinstance(recipe, PipelineRecipe):
        if by_train and not args.verbose:
            print(
                "\n".join(
                    [
                        *labelled("Folder", [str(run)]),
                        *labelled("Pipeline", [steps_of(recipe)]),
                        *wrote,
                    ]
                ),
                flush=True,
            )
        with stops_on_sigterm():
            done = run_steps_pipeline(
                recipe,
                out_dir=Path(args.out or recipe.report),
                overwrite=args.overwrite,
                verbose=args.verbose,
                new_run_id=args.new_run_id,
                calibration_data=args.data,
                eval_data=args.eval_data,
                export_anyway=args.export_anyway,
                reflection_model=args.reflection_model,
                reflection_api_base=args.reflection_api_base,
                strict_gate=getattr(args, "eval.strict_gate", False),
                gpus=args.gpus,
                export_mode=getattr(args, "export.format", None),
            )
        args.claimed = done.run_dir
        code = EXIT_BLOCKED if done.exit_code else EXIT_OK
    else:
        with stops_on_sigterm():
            code = launch.relaunch(args, recipe, plan=plan)
        args.claimed = args.claimed or run
        if code == EXIT_REFUSED:
            relay_refusal()
            give_up(args)
    if not args.verbose and args.claimed is not None:
        print_run_account(args.claimed, typed_flags=by_train, recipe=again)
    return code
