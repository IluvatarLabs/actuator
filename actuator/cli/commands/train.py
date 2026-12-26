"""``actuator train``: compile data, flags, and hardware into a recipe; preview or run it."""

from __future__ import annotations

import contextlib
import json
import shlex
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server
from actuator.cli._render import labelled, outline
from actuator.cli.commands import EXIT_OK, EXIT_REFUSED, doctor, record_refusal, run
from actuator.cli.commands.options import Asked, settings_of
from actuator.cli.commands.runs import RECIPE_FILE, claimed, default_out, write_recipe
from actuator.cli.flags import FILES
from actuator.errors import ActuatorRefusal, as_refusal, refusal_record
from actuator.eval.heldout import MAX_ROWS
from actuator.recipes import hardware, memory, pipeline, train as compiler
from actuator.recipes.plan import plan_recipe
from actuator.recipes.schema import RecipeValidationError, about, flags, load_recipe_or_pipeline
from actuator.recipes.stages import PipelineRecipe
from actuator.runtime import launch

_PLANNED = (
    "ok",
    "refusal_reason",
    "model",
    "transform_kind",
    "device",
    "gpus",
    "fit",
    "peak_gib",
    "effective_batch_size",
    "compiled_steps",
    "estimated_tokens",
    "learning_rate",
    "lr_mode",
    "estimated_total_usd",
    "max_cost_usd",
    "notes",
)
_NAMES = ("data", "model", "exclude-datasets-of")


@dataclass
class _Checked:
    made: Any
    recipe: Any
    warnings: Sequence[str]
    compatibility: Any
    fitting: Any

    @property
    def is_pipeline(self) -> bool:
        return isinstance(self.recipe, PipelineRecipe)


def cmd_train(args: Any) -> int:
    args.dry_run = args.dry_run or args.plan
    if not args.as_json:
        return run_train(args)
    if not args.dry_run:
        raise ActuatorRefusal(
            "--json goes with --dry-run or --plan: it prints the preview of a run instead of "
            "starting it. Add --dry-run or --plan, or leave out --json. Nothing was written."
        )
    preview: dict[str, Any] = dict.fromkeys(
        ("recipe", "settings", "split", "command", "out", "estimate", "refused")
    )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            run_train(args, preview)
    except Exception as exc:
        if as_refusal(exc) is None:
            raise
        preview["refused"] = refusal_record(exc)
        record_refusal(exc)
    print(json.dumps(preview, indent=2))
    return EXIT_OK if preview["refused"] is None else EXIT_REFUSED


@contextlib.contextmanager
def _in_options(asked: Asked, args: Any, folder: Path) -> Iterator[None]:
    try:
        yield
    except ActuatorRefusal as exc:
        said = (
            "\n".join(f"`{p.path}`: {p.message}." for p in exc.problems) + "\nNothing was written."
            if isinstance(exc, RecipeValidationError)
            else str(exc)
        )
        said = asked.words(said).replace("Nothing was run.", "Nothing was written.")
        said = said.replace(str(folder / "data" / "train.jsonl"), " and ".join(args.data or ()))
        if exc.code == "out_of_memory" and asked.settings.get("quantization", "") is None:
            said = said.replace("--low-memory", "--low-memory (leave out --quant null for it)", 1)
        raise ActuatorRefusal(said, code=exc.code, facts=exc.facts, remedies=exc.remedies) from None


def _described(found: _Checked) -> dict[str, Any]:
    recipe = found.recipe
    notes = [note for note, _ in found.made.notes]
    if found.is_pipeline:
        from actuator.harness.coopt import coopt_plan

        total = 0
        for step in recipe.enabled_steps():
            if step.kind == "coopt":
                plan = coopt_plan(step.options, step.recipe)
                if plan["weight_steps"] > 0:
                    total += plan["weight_steps"] + plan["matched_steps_max"]
            elif isinstance(step.recipe, Mapping):
                total += (step.recipe.get("budget") or {}).get("steps") or 0
        return {
            "engine": "pipeline",
            "engine_installed": True,
            "steps": total or None,
            "pipeline_steps": [s.kind for s in recipe.enabled_steps()],
            "quant_4bit": None,
            "notes": [*notes, *pipeline.coopt_plan_notes(recipe)],
        }
    named = recipe.trainer_settings.engine
    judged = min(found.made.split.get("unseen", 0), MAX_ROWS)
    return {
        "engine": named or "trl",
        "engine_installed": engine.unavailable(named) is None,
        "steps": recipe.budget and recipe.budget.steps,
        "quant_4bit": "affine4"
        if named == "mlx"
        else ("nf4" if hardware.detect().kind == "cuda" else None),
        "compatibility": found.compatibility,
        "notes": [*notes, *pipeline.outside_calls(recipe, None, judged=judged)],
    }


def _one_card(args: Any, *, plain: bool) -> str | None:
    if args.gpus != 1 or is_dedicated_vllm_server(flags.typed(args).get("training.vllm_mode")):
        return None
    return launch.pin_one_card(plain=plain, apply=not args.dry_run)


def _dry_run(args: Any, asked: Asked, out: Path, preview: dict[str, Any] | None) -> int:
    path = out / RECIPE_FILE
    with tempfile.TemporaryDirectory(prefix="actuator-dryrun-") as scratch:
        folder = Path(scratch)
        with contextlib.redirect_stdout(sys.stderr), doctor.nothing_written():
            with _in_options(asked, args, folder):
                made = compiler.compile_train(args, asked, out=out, folder=folder)
            args.gpus = made.gpus
            text = made.text(compiler.heading(path, written=False))
            if preview is not None:
                preview["recipe"] = text
            with _in_options(asked, args, folder):
                doc = made.document
                if "transform" in doc and made.rows is not None:
                    doc = doc | {"transform": doc["transform"] | {"dataset": str(made.rows)}}
                recipe = load_recipe_or_pipeline(doc, source=str(path))
                extra = (
                    {
                        "export_mode": flags.typed(args).get("export.format"),
                        "has_reflection_lm": bool(args.reflection_model),
                    }
                    if isinstance(recipe, PipelineRecipe)
                    else {}
                )
                report, _, fitting = launch.preflight(
                    recipe, args.gpus, offload=args.fsdp_offload, runs=False, **extra
                )
                found = _Checked(made, recipe, report.warnings, report.compatibility, fitting)
    plan = None
    if args.plan and not found.is_pipeline:
        budget = found.recipe.budget
        plan = plan_recipe(
            found.recipe,
            gpus=args.gpus,
            dataset_rows=found.made.split.get("train"),
            gpu_hourly_usd=budget and budget.gpu_hourly_usd,
            max_cost_usd=budget and budget.max_cost_usd,
            strict_eval=found.recipe.eval.mode == "strict",
        )
    if preview is None:
        if plan is not None:
            said = {**(plan.vram or {}), **(plan.cost or {}), **plan.to_dict()}
            said["notes"] = [*plan.notes, *((plan.cost or {}).get("notes") or ())]
            lines = [
                "Deterministic RunPlan (read-only; zero weights loaded)",
                *outline(said, *_PLANNED),
            ]
            print("\n".join(f"# {line}" for line in lines), end="\n\n")
        if args.out is None:
            print(f"# Suggested output directory: {out} (--out DIR chooses another).\n")
        one_card = _one_card(args, plain=False)
        if one_card:
            print(f"# {one_card}\n")
        for note in [] if found.is_pipeline else doctor.processor_note(found.recipe):
            print(f"# {note}\n")
        if not found.is_pipeline:
            print(memory.describe(found.fitting.found), end="")
        print(text, end="")
        run.print_dry_run(found.recipe, [note for note, _ in found.made.notes], found.warnings)
        gpus_flag = f" --gpus {args.gpus}" if args.gpus != 1 else ""
        then = (
            "The run writes the rows this recipe names as it starts: run the same command without --dry-run."
            if f"{out / 'data'}/" in text
            else f"Save this YAML as recipe.yaml and run: actuator run recipe.yaml{gpus_flag}"
        )
        print(f"# {then}")
        return EXIT_OK
    settings = made.settings
    why = made.left_out.get("lora")
    if why:
        settings.append({"key": "full_finetuning", "value": True, "why": why})
    command = ["actuator", "run", str(path), "--out", str(out)]
    if args.gpus != 1:
        command += ["--gpus", str(args.gpus)]
    if args.fsdp_offload:
        command.append("--fsdp-offload")
    estimate = None
    if not found.is_pipeline:
        verdict = found.fitting.verdict
        peak = verdict["peak_gib"]
        estimate = (
            memory.summary(found.fitting.found)
            | {"fit": verdict}
            | ({} if peak is None else {"peak_gib": peak})
        )
    preview.update(
        settings=settings,
        split=made.split or None,
        command=shlex.join(command),
        out=str(out),
        estimate=estimate,
        plan=_described(found),
    )
    if plan is not None:
        preview["run_plan"] = plan.to_dict()
    return EXIT_OK


def run_train(args: Any, preview: dict[str, Any] | None = None) -> int:
    """Compile flags/data into a recipe and execute (or preview on ``--dry-run``)."""
    given = list(args.data or ())
    flagged = list(args.data_flag or ())
    if given and flagged and given != flagged:
        raise ActuatorRefusal(
            f"The data was given twice, as {' '.join(given)} and as --data {' --data '.join(flagged)}; "
            "give it one way. Nothing was written."
        )
    if not given and not flagged and (args.method or args.goal) != "circuit-breaker":
        raise ActuatorRefusal(
            f"Name the data to train on: actuator train DATA, where DATA is a {FILES} file, "
            "example:tiny-sft, a Hub dataset id, or an RL environment "
            "(env:/vf:/harbor:/openenv:). Nothing was written."
        )
    args.data = given or flagged
    asked = settings_of(args)
    if "transform.harness" in asked.settings:
        useless = [
            *dict.fromkeys(
                flag
                for path, flag in asked.typed.items()
                if path.startswith("eval.")
                and path != "eval.strict_gate"
                and asked.settings[path] not in ("fast", "none")
            ),
            *(["--dev"] if args.dev is not None else ()),
        ]
        if useless:
            shares = (
                "; to hold back other shares of the tasks, set dev_fraction and test_fraction "
                "in the recipe that --dry-run prints"
                if {"--dev", "--unseen"} & {*useless}
                else ""
            )
            raise ActuatorRefusal(
                f"{', '.join(useless)} cannot go with --harness: this run holds tasks back from training, "
                "plays them with the model before and after, and their own tests give the verdict. Leave "
                f"{'them' if useless[1:] else 'it'} out{shares}. Nothing was written."
            )
    folder = default_out(args.data[0] if args.data else "circuit-breaker")
    with doctor.nothing_written():
        resumed = flags.typed(args).get("training.resume_from_checkpoint")
        if resumed:
            pipeline.refuse_unresumable(resumed)
        launch.check_gpus(args.gpus)
    if args.dry_run:
        return _dry_run(args, asked, Path(args.out or folder), preview)

    chosen = args.out is None
    one_card = _one_card(args, plain=not args.verbose)
    marked = (p for p, one in flags.flagged().items() if about(one.field).file)
    reads = {f"--{n}": getattr(args, n.replace("-", "_")) for n in _NAMES} | {
        asked.typed[p]: asked.settings[p]
        for p in ("transform.teacher_model", *marked, *flags.PASSTHROUGHS)
        if p in asked.settings
    }
    with claimed(args, folder, reads) as out:
        args.out = str(out)
        reading = f"{' and '.join(args.data)} and checking the run (downloading if needed) ..."
        said = None if args.verbose else labelled("Reading", [reading])[0]
        log = None if args.verbose else out / launch.TRAINING_LOG
        with launch.saying(said, log), doctor.nothing_written(), _in_options(asked, args, out):
            made = compiler.compile_train(args, asked, out=out, folder=out)
        args.gpus = made.gpus
        path = out / RECIPE_FILE
        text = made.text(compiler.heading(path))
        if args.verbose:
            if chosen:
                print(
                    f"# The run directory is {out} (no --out was given; --out DIR chooses one).\n"
                )
            if one_card:
                print(f"# {one_card}\n")
            recipe = load_recipe_or_pipeline(made.document, source=str(path))
            if not isinstance(recipe, PipelineRecipe):
                print(
                    memory.describe(
                        hardware.fit(recipe, gpus=args.gpus, offload=args.fsdp_offload)
                    ),
                    end="",
                )
            print(f"{text}\n  wrote {path}")
        elif one_card:
            print(one_card)
        write_recipe(args, text)
        counted = sum(made.split.values())
        data = " and ".join(args.data) + (f": {counted:,} examples" if counted else "")
        with _in_options(asked, args, out):
            return run.start_written(args, path, trains_on=data, notes=[n for n, _ in made.notes])
