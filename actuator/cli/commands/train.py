"""``actuator train`` — compile data + hardware into a recipe, preview/plan, or execute."""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import shlex
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.cli._render import labelled
from actuator.cli.commands.parser import (
    _FILES,
    DEFAULT_EXPORT_MODE,
    EXIT_OK,
    EXIT_REFUSED,
    parse_control_flags,
    record_refusal,
    refuse_unscored_canary,
    resolve_eval_flags,
)
from actuator.cli.commands.run import (
    claim_out,
    cmd_run,
    cuda_levers_unavailable,
    default_out,
    discard_out,
    mps_available,
    plan_lines,
    processor_note,
    refuse_unavailable,
    vllm_unavailable,
    written_refusal,
)
from actuator.cli.commands.validate import pipeline_mde_line
from actuator.errors import ActuatorRefusal, plain_error, refusal_record


def cmd_train(args: Any) -> int:
    if getattr(args, "plan", False):
        args.dry_run = True
    if not getattr(args, "as_json", False):
        return run_train(args)
    if not args.dry_run:
        raise ActuatorRefusal(
            (
                "--json goes with --dry-run or --plan: it prints the preview of a run "
                "instead of starting it. Add --dry-run or --plan, or leave out --json. "
                "Nothing was written."
            )
        )
    preview: dict[str, Any] = dict.fromkeys(
        ("recipe", "settings", "split", "command", "out", "estimate", "refused")
    )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            run_train(args, preview)
    except ActuatorRefusal as exc:
        preview["refused"] = refusal_record(exc)
        record_refusal(exc)
    except Exception as exc:
        if plain_error(exc) is None:
            raise
        preview["refused"] = refusal_record(exc)
        record_refusal(exc)
    print(json.dumps(preview, indent=2))
    return EXIT_OK if preview["refused"] is None else EXIT_REFUSED


def _inject_v2_document_fields(document: dict[str, Any], opts: Mapping[str, Any]) -> dict[str, Any]:
    from actuator.eval.spec import normalize_canary_suites

    doc = dict(document)
    doc["eval_mode"], doc["strict_gate"] = opts["eval_mode"], opts["strict_gate"]
    if opts["export_mode"] is not None:
        doc["export_mode"] = opts["export_mode"]
    elif "export_mode" not in doc:
        tf_kind = (
            str((doc.get("transform") or {}).get("kind") or "").strip().lower()
            if isinstance(doc.get("transform"), Mapping)
            else ""
        )
        doc["export_mode"] = "bundle" if tf_kind == "cartridge" else DEFAULT_EXPORT_MODE
    suites = normalize_canary_suites(opts["canary"])
    if suites:
        doc["canary"] = True if suites == ("general",) else ",".join(suites)
    if opts["safety_audit"] or "safety" in suites:
        doc["safety_audit"] = True
    if opts["epistemic"]:
        doc["epistemic"] = True
    if opts["judge"]:
        doc["judge"] = opts["judge"]
    if opts["control"] is not None:
        from actuator.recipes.schema import merge_control

        doc["control"] = merge_control(doc.get("control"), opts["control"])
    if opts["eval_mode"] == "none":
        doc["preserve"] = []
    return doc


def _pipeline_planned_steps(recipe: Any) -> int | None:
    from actuator.harness.coopt import coopt_plan

    total = 0
    found = False
    for step in recipe.enabled_steps():
        if step.kind == "coopt":
            plan = coopt_plan(step.config, step.recipe)
            if plan["weight_steps"] > 0:
                total = total + plan["weight_steps"] + plan["matched_steps_max"]
                found = True
        else:
            if isinstance(step.recipe, Mapping):
                b = step.recipe.get("budget")
                if isinstance(b, Mapping):
                    st = b.get("steps")
                    if isinstance(st, int) and not isinstance(st, bool) and st > 0:
                        total = total + st
                        found = True
    return total if found else None


def _outside_calls(recipe: Any, unseen: int) -> list[str]:
    from actuator.eval.heldout import MAX_ROWS
    from actuator.recipes import pipeline

    return pipeline.outside_calls(recipe, None, judged=min(unseen, MAX_ROWS))


def _preview_plan(
    recipe: Any,
    notices: Sequence[tuple[str, str]],
    split: Mapping[str, int] | None = None,
    *,
    processes: int | None = None,
) -> dict[str, Any]:
    from actuator import engine as engines
    from actuator.recipes import hardware, pipeline
    from actuator.recipes.compat import check_recipe_compatibility
    from actuator.recipes.schema import ApplianceRecipe

    named = getattr(getattr(recipe, "trainer_settings", None), "engine", None)
    engine = named or "trl"
    steps = getattr(getattr(recipe, "budget", None), "steps", None)
    quant = "affine4" if engine == "mlx" else ("nf4" if hardware.detect().kind == "cuda" else None)
    compat_dict = (
        check_recipe_compatibility(
            recipe, context=pipeline.compat_context_for(recipe, processes=processes)
        ).to_dict()
        if isinstance(recipe, ApplianceRecipe)
        else None
    )
    return {
        "engine": engine,
        "engine_installed": engines.unavailable(named) is None,
        "steps": steps if isinstance(steps, int) and not isinstance(steps, bool) else None,
        "quant_4bit": quant,
        **({"compatibility": compat_dict} if compat_dict is not None else {}),
        "notes": [
            *(plain for _, plain in notices),
            *_outside_calls(recipe, (split or {}).get("unseen", 0)),
        ],
    }


def _estimate(document: dict[str, Any], fit: dict[str, Any] | None) -> dict[str, Any] | None:
    from actuator.recipes import memory

    try:
        found = memory.summary(document)
    except (ActuatorRefusal, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(
            f"# memory estimate unavailable: {type(exc).__name__}: {' '.join(str(exc).split())}",
            file=sys.stderr,
        )
        return None
    found["fit"] = fit
    if fit is not None and fit.get("peak_gib") is not None:
        found["peak_gib"] = fit["peak_gib"]
    return found


def _print_deterministic_plan(plan_dict: Mapping[str, Any]) -> None:
    vram_d = plan_dict.get("vram") or {}
    cost_d = plan_dict.get("cost") or {}
    print("# Deterministic RunPlan (read-only; zero weights loaded)")
    print(
        (
            f"#   model={plan_dict['model']} method={plan_dict['transform_kind']} device="
            f"{plan_dict['device']} gpus={plan_dict['gpus']} effective_batch="
            f"{plan_dict['effective_batch_size']} steps={plan_dict['compiled_steps']} tokens="
            f"{plan_dict['estimated_tokens']}"
        )
    )
    print(f"#   lr={plan_dict['learning_rate']:.3g} (mode={plan_dict['lr_mode']})")
    print(
        (
            f"#   vram_fit={vram_d.get('fit')} peak_gib={vram_d.get('peak_gib')} est_cost_usd="
            f"{cost_d.get('estimated_total_usd')} max_cost_usd={cost_d.get('max_cost_usd')} "
            f"ok={plan_dict['ok']}"
        )
    )
    if plan_dict.get("refusal_reason"):
        print(f"#   refusal_reason={plan_dict['refusal_reason']}")
    for note in (*(plan_dict.get("notes") or ()), *(cost_d.get("notes") or ())):
        print(f"#   note: {note}")
    print()


def _train_dry_run(
    args: Any,
    *,
    out: Path,
    chosen_out: bool,
    one_card: str | None,
    opts: Mapping[str, Any],
    preview: dict[str, Any] | None,
) -> int:
    from actuator.cli import launch
    from actuator.recipes import memory, pipeline
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.schema import load_recipe_or_pipeline, parse_recipe
    from actuator.recipes.stages import PipelineRecipe, is_pipeline_document
    from actuator.recipes.train import (
        FULL_FINETUNING_WHY,
        RECIPE_FILENAME,
        compile_train,
        render_recipe,
        settings as settings_fn,
    )

    with tempfile.TemporaryDirectory(prefix="actuator-dryrun-") as scratch:
        orig_out = args.out
        args.out = str(Path(scratch))
        try:
            notices: list[tuple[str, str]] = []
            split_counts: dict[str, int] = {}
            ckw: dict[str, Any] = {
                "mps_available": mps_available,
                "cuda_levers_unavailable": cuda_levers_unavailable,
                "vllm_unavailable": vllm_unavailable,
                "notices": notices,
                "split_counts": split_counts,
            }
            if "dry_run" in inspect.signature(compile_train).parameters:
                ckw["dry_run"] = True
            val_report: Any = None
            fit: Any = None
            with contextlib.redirect_stdout(sys.stderr):
                document, comments, local = compile_train(args, **ckw)
                if is_pipeline_document(document):
                    runnable_doc = {**document, "report": str(out)}
                    recipe = load_recipe_or_pipeline(
                        runnable_doc, source=str(out / RECIPE_FILENAME)
                    )
                    hw_r = hardware_recipe_refusal(recipe)
                    if hw_r is not None:
                        raise written_refusal(hw_r) from None
                    _, val_report = pipeline.validate_document(recipe, processes=args.gpus)
                    notices.extend((w, w) for w in (getattr(val_report, "warnings", ()) or ()))
                else:
                    document = _inject_v2_document_fields(document, opts)
                    runnable_tf = dict(document["transform"])
                    if runnable_tf.get("dataset") is not None:
                        runnable_tf["dataset"] = (
                            args.data[0]
                            if len(args.data) == 1
                            else str(out / "data" / "train.jsonl")
                        )
                    runnable_doc = {**document, "report": str(out), "transform": runnable_tf}
                    parsed_tf = dict(document["transform"])
                    if (
                        parsed_tf.get("dataset") is not None
                        and local is not None
                        and Path(local).is_file()
                    ):
                        parsed_tf["dataset"] = str(local)
                    recipe = parse_recipe(
                        {**document, "transform": parsed_tf}, source=str(out / RECIPE_FILENAME)
                    )
                    _, val_report = pipeline.validate_document(recipe, processes=args.gpus)
                    notices.extend((w, w) for w in (getattr(val_report, "warnings", ()) or ()))
                    refuse_unavailable(recipe, runs=False)
                    try:
                        cards = launch.check(recipe, args.gpus, fsdp_offload=args.fsdp_offload)
                        if preview is not None:
                            fit = launch.check_before_download(
                                recipe,
                                cards,
                                args.gpus,
                                offload=args.fsdp_offload,
                                eval_mode=opts["eval_mode"],
                            )
                    except ActuatorRefusal as exc:
                        raise written_refusal(exc) from None

            target_path = out / RECIPE_FILENAME
            rendered = render_recipe(
                runnable_doc, comments, path=target_path, written=False, split=False
            )
            compat_warnings = list(getattr(val_report, "warnings", ()) or ())
            det_plan: Any = None
            if getattr(args, "plan", False) and not isinstance(recipe, PipelineRecipe):
                from actuator.recipes.plan import plan_recipe as _build_run_plan

                eff_lr = (
                    "auto"
                    if (
                        getattr(args, "training.lr_mode", None) == "auto"
                        or getattr(args, "lr_mode", None) == "auto"
                        or getattr(recipe.trainer_settings, "lr_mode", "fixed") == "auto"
                    )
                    else "default"
                )
                det_plan = _build_run_plan(
                    recipe,
                    gpus=args.gpus,
                    dataset_rows=(split_counts.get("train") if split_counts else None),
                    lr_mode=eff_lr,
                    gpu_hourly_usd=getattr(args, "gpu_hourly_usd", None),
                    max_cost_usd=getattr(args, "max_cost_usd", None),
                    strict_eval=(opts["eval_mode"] == "strict"),
                    read_hub=False,
                    probe_device=False,
                )

            if preview is not None:
                chosen = settings_fn(runnable_doc, comments)
                if getattr(args, "full_finetuning", False):
                    chosen.append(
                        {"key": "full_finetuning", "value": True, "why": FULL_FINETUNING_WHY}
                    )
                plan_data = (
                    {
                        "engine": "pipeline",
                        "engine_installed": True,
                        "steps": _pipeline_planned_steps(recipe),
                        "pipeline_steps": [s.kind for s in recipe.enabled_steps()],
                        "quant_4bit": None,
                        "notes": [*(p for _, p in notices), *pipeline.coopt_plan_notes(recipe)],
                    }
                    if isinstance(recipe, PipelineRecipe)
                    else _preview_plan(recipe, notices, split_counts, processes=args.gpus)
                )
                preview.update(
                    recipe=rendered,
                    settings=chosen,
                    split=split_counts or None,
                    command=shlex.join(
                        ["actuator", "run", str(target_path), "--out", str(out)]
                        + (["--gpus", str(args.gpus)] if args.gpus != 1 else [])
                        + (["--fsdp-offload"] if args.fsdp_offload else [])
                    ),
                    out=str(out),
                    estimate=None
                    if isinstance(recipe, PipelineRecipe)
                    else _estimate(runnable_doc, fit),
                    plan=plan_data,
                    **({"run_plan": det_plan.to_dict()} if det_plan is not None else {}),
                )
                return EXIT_OK

            if det_plan is not None:
                _print_deterministic_plan(det_plan.to_dict())
            if chosen_out:
                print(f"# Suggested output directory: {out} (--out DIR chooses another).\n")
            if one_card:
                print(f"# {one_card}\n")
            if not isinstance(recipe, PipelineRecipe):
                for line in processor_note(recipe):
                    print(f"# {line}\n")
                try:
                    print(memory.describe(runnable_doc, gpus=args.gpus), end="")
                except (
                    ActuatorRefusal,
                    OSError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    TypeError,
                ) as exc:
                    print(
                        (
                            f"# memory estimate unavailable: {type(exc).__name__}: "
                            f"{' '.join(str(exc).split())}\n"
                        )
                    )
            print(rendered, end="")
            if isinstance(recipe, PipelineRecipe):
                print(
                    (
                        "# Pipeline steps: "
                        f"{' -> '.join(f'{s.id} ({s.kind})' for s in recipe.enabled_steps())}"
                    )
                )
                for note in pipeline.coopt_plan_notes(recipe):
                    print(f"# {note}")
                print(
                    "\n".join(f"# Compatibility: {w}" for w in compat_warnings)
                    if compat_warnings
                    else "# Compatibility: clean (0 incompatible, 0 degraded)"
                )
                mde = pipeline_mde_line(recipe)
                if mde:
                    print(f"# {mde}")
            elif compat_warnings:
                for w in compat_warnings:
                    print(f"# Compatibility: {w}")
            if len(args.data) > 1:
                print(
                    (
                        "# Dry run (read-only): nothing was written to disk. The run mixes "
                        "the datasets into the split this recipe names as it starts: run the "
                        "same command without --dry-run."
                    )
                )
            else:
                print(
                    (
                        "# Dry run (read-only): nothing was written to disk. Save this YAML "
                        "as recipe.yaml and run: actuator run recipe.yaml"
                    )
                )
            return EXIT_OK
        finally:
            args.out = orig_out


def _resolve_train_opts(args: Any) -> dict[str, Any]:
    from actuator.eval.spec import normalize_canary_suites

    given = list(args.data or [])
    flagged = list(args.data_flag or [])
    if given and flagged and given != flagged:
        raise ActuatorRefusal(
            (
                f"The data was given twice, as {' '.join(given)} and as --data "
                f"{' --data '.join(flagged)}; give it one way. Nothing was written."
            )
        )
    args.data = given or flagged
    if (
        not args.data
        and (getattr(args, "method", None) or getattr(args, "goal", "auto")) != "circuit-breaker"
    ):
        raise ActuatorRefusal(
            (
                f"Name the data to train on: actuator train DATA, where DATA is a {_FILES} "
                "file, example:tiny-sft, a Hub dataset id, or an RL environment "
                "(env:/vf:/harbor:/openenv:). Nothing was written."
            )
        )
    eval_mode, judge, eval_spec = resolve_eval_flags(args)
    refuse_unscored_canary(args, eval_mode)
    canary_suites = normalize_canary_suites(getattr(args, "canary", None))
    canary: bool | str = (
        False
        if not canary_suites
        else (True if canary_suites == ("general",) else ",".join(canary_suites))
    )
    safety_audit = (
        bool(getattr(args, "safety_audit", False))
        or bool(getattr(args, "safety_canary", False))
        or bool(getattr(args, "preserve_safety", False))
        or ("safety" in canary_suites)
    )
    epistemic = bool(getattr(args, "epistemic", False))
    control = getattr(args, "control", None) or parse_control_flags(args)
    args.eval_mode = eval_mode
    args.judge = judge
    args.control = control
    args.eval = eval_spec or "heldout"
    args.safety_audit = safety_audit
    args.epistemic = epistemic
    return {
        "eval_mode": eval_mode,
        "judge": judge,
        "strict_gate": bool(getattr(args, "strict_gate", False)),
        "export_mode": getattr(args, "export_mode", None),
        "canary": canary,
        "safety_audit": safety_audit,
        "epistemic": epistemic,
        "overwrite": bool(getattr(args, "overwrite", False)),
        "control": control,
    }


def run_train(args: Any, preview: dict[str, Any] | None = None) -> int:
    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server
    from actuator.cli import launch
    from actuator.recipes import memory, pipeline
    from actuator.recipes import named as named_mod
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.schema import load_recipe_or_pipeline, parse_recipe
    from actuator.recipes.stages import PipelineRecipe, is_pipeline_document
    from actuator.recipes.train import RECIPE_FILENAME, compile_train, render_recipe

    opts = _resolve_train_opts(args)
    chosen_out = args.out is None
    out = (
        default_out(args.data[0] if args.data else "circuit-breaker")
        if chosen_out
        else Path(args.out)
    )
    if not args.dry_run and not chosen_out and out.exists():
        if not out.is_dir():
            raise ActuatorRefusal(
                (
                    f"--out {out} exists and is a file, not a directory. Pass a directory "
                    "path. Nothing was written."
                )
            )
        if any(out.iterdir()) and not opts["overwrite"]:
            raise ActuatorRefusal(
                (
                    f"--out {out} already exists and is not an empty directory. Pass a new "
                    "--out, or pass --overwrite to replace it. Nothing was written."
                )
            )

    typed_map = named_mod.typed(args)
    try:
        resumed = typed_map.get("training.resume_from_checkpoint")
        if resumed is not None:
            pipeline.refuse_unresumable(resumed)
        launch.check_gpus(args.gpus, fsdp_offload=args.fsdp_offload)
    except ActuatorRefusal as exc:
        raise written_refusal(exc) from None

    detail = args.verbose or args.dry_run
    one_card = (
        launch.pin_one_card(plain=not detail, apply=not args.dry_run)
        if args.gpus == 1 and not is_dedicated_vllm_server(typed_map.get("training.vllm_mode"))
        else None
    )
    if args.dry_run:
        return _train_dry_run(
            args, out=out, chosen_out=chosen_out, one_card=one_card, opts=opts, preview=preview
        )

    if opts["overwrite"] and out.is_dir():
        discard_out(out, created=False)
    out, created = claim_out(out, numbered=chosen_out)
    args.out = str(out)
    args.claimed = out
    path = out / RECIPE_FILENAME
    notices = []
    reading = f"{' and '.join(args.data)} and checking the run (downloading if needed) ..."
    try:
        with launch.saying(
            None if detail else labelled("Reading", [reading])[0],
            None if detail else out / launch.TRAINING_LOG,
        ):
            document, comments, local = compile_train(
                args,
                mps_available=mps_available,
                cuda_levers_unavailable=cuda_levers_unavailable,
                vllm_unavailable=vllm_unavailable,
                notices=notices,
            )
            is_pipe = is_pipeline_document(document)
            if is_pipe:
                recipe = load_recipe_or_pipeline(document, source=str(path))
                hw_r = hardware_recipe_refusal(recipe)
                if hw_r is not None:
                    raise written_refusal(hw_r) from None
                pipeline.validate_document(recipe, processes=args.gpus)
            else:
                document = _inject_v2_document_fields(document, opts)
                parsed_tf = dict(document["transform"])
                if parsed_tf.get("dataset") is not None or (
                    local is not None and Path(local).is_file()
                ):
                    parsed_tf["dataset"] = str(local)
                recipe = parse_recipe({**document, "transform": parsed_tf}, source=str(path))
                pipeline.validate_document(recipe, processes=args.gpus)
                refuse_unavailable(recipe)
                try:
                    launch.check(recipe, args.gpus, fsdp_offload=args.fsdp_offload)
                except ActuatorRefusal as exc:
                    raise written_refusal(exc) from None
        if detail:
            if chosen_out:
                print(
                    f"# The run directory is {out} (no --out was given; --out DIR chooses one).\n"
                )
            if one_card:
                print(f"# {one_card}\n")
            if not isinstance(recipe, PipelineRecipe):
                for line in processor_note(recipe):
                    print(f"# {line}\n")
                try:
                    print(memory.describe(document, gpus=args.gpus), end="")
                except (
                    ActuatorRefusal,
                    OSError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    TypeError,
                ) as exc:
                    print(
                        (
                            f"# memory estimate unavailable: {type(exc).__name__}: "
                            f"{' '.join(str(exc).split())}\n"
                        )
                    )
        text = render_recipe(document, comments, path=path, written=True, split=not is_pipe)
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            raise ActuatorRefusal(
                (
                    f"{path} appeared while train was writing it. Pass --overwrite or a new "
                    "--out. Nothing was run."
                )
            ) from None
    except BaseException:
        discard_out(out, created=created)
        args.claimed = None
        raise

    if detail:
        print(f"{text}\n  wrote {path}")
    elif isinstance(recipe, PipelineRecipe):
        chain = " -> ".join(f"{s.id} ({s.kind})" for s in recipe.enabled_steps())
        for line in [
            *labelled("Folder", [str(out)]),
            *labelled("Pipeline", [chain]),
            *labelled("Recipe", [f"{path} (every setting, with the reason for it)"]),
        ]:
            print(line)
        if one_card:
            print(one_card)
    else:
        held = (
            pipeline.plan_held_out(recipe, read_hub=False) if opts["eval_mode"] == "none" else None
        )
        for line in [
            *plan_lines(
                recipe, out, " and ".join(args.data), args.gpus, [c for c, _ in notices], held=held
            ),
            *labelled("Recipe", [f"{path} (every setting, with the reason for it)"]),
        ]:
            print(line)
        if one_card:
            print(one_card)
    return cmd_run(
        argparse.Namespace(
            recipe=str(path),
            out=args.out,
            new_run_id=None,
            no_cache=False,
            dry_run=False,
            eval=opts["eval_mode"],
            eval_mode=opts["eval_mode"],
            no_eval=opts["eval_mode"] == "none",
            verify_export=opts["eval_mode"] == "strict",
            strict_gate=opts["strict_gate"],
            export_mode=opts["export_mode"] or document.get("export_mode") or DEFAULT_EXPORT_MODE,
            canary=opts["canary"],
            safety_audit=opts["safety_audit"],
            epistemic=opts["epistemic"],
            judge=opts["judge"],
            control=None,
            overwrite=opts["overwrite"],
            verbose=args.verbose,
            gpus=args.gpus,
            fsdp_offload=args.fsdp_offload,
            reflection_model=getattr(args, "reflection_model", None),
            reflection_api_base=getattr(args, "reflection_api_base", None),
            owned={"dir": str(out), "created": created, "parent": args},
            by_train=True,
        )
    )
