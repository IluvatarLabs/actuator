"""``actuator run``, ``actuator resume``, ``actuator stop``, adapter probes, and Ctrl-C/OOM recovery."""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.cli._render import labelled, render_account
from actuator.cli.commands._run_recovery import (
    _CHECKPOINT as _CHECKPOINT,
    _EXAMPLE_PREFIX as _EXAMPLE_PREFIX,
    MAC_PROCESSOR_NOTE as MAC_PROCESSOR_NOTE,
    PROCESSOR_NOTE as PROCESSOR_NOTE,
    _carries_on as _carries_on,
    _checkpoints as _checkpoints,
    _last_checkpoint as _last_checkpoint,
    _offloaded as _offloaded,
    _passed_over,
    _processes_of,
    _resume_by_recipe as _resume_by_recipe,
    _resumes_from as _resumes_from,
    _training_began as _training_began,
    apply_pipeline_reflection_overrides,
    claim_out,
    cuda_levers_unavailable as cuda_levers_unavailable,
    default_out as default_out,
    discard_out,
    end_by_ctrl_c as end_by_ctrl_c,
    is_pipeline_run_dir,
    kept_after_out_of_memory as kept_after_out_of_memory,
    mps_available as mps_available,
    pipeline_resume_point,
    plan_lines,
    processor_note,
    refuse_unavailable,
    resume_point,
    stopped_account as stopped_account,
    unsloth_unavailable as unsloth_unavailable,
    vllm_unavailable as vllm_unavailable,
    written_refusal,
)
from actuator.cli.commands.parser import (
    EXIT_BLOCKED,
    EXIT_OK,
    EXIT_REFUSED,
    RECIPE_FILENAME,
    parse_control_flags,
    resolve_eval_flags,
    typed_mode,
)
from actuator.cli.commands.validate import is_mergekit, pipeline_mde_line
from actuator.errors import ActuatorRefusal, relay_refusal

_CONTROL_FLAGS = (
    "preserve_kl",
    "replay_mix",
    "adaptive_kl",
    "adaptive_kl_ema",
    "adaptive_kl_factor",
    "preserve_safety",
    "safety_data",
)


def cmd_resume(args: Any) -> int:
    import yaml
    from actuator.cli import launch
    from actuator.recipes import stages
    from actuator.recipes.pipeline import is_fsdp_checkpoint, run_steps_pipeline

    run = Path(args.run)
    if is_pipeline_run_dir(run):
        from actuator.recipes.pipeline.runtime import load_effective_pipeline_options

        bad = [
            f
            for f, v in (
                ("--gpus", getattr(args, "gpus", None) is not None),
                ("--fsdp-offload", bool(getattr(args, "fsdp_offload", False))),
            )
            if v
        ]
        if bad:
            raise ActuatorRefusal(
                (
                    f"{', '.join(bad)} {'is' if len(bad) == 1 else 'are'} not accepted when "
                    f"resuming a multi-stage pipeline run. Remove {', '.join(bad)} and run "
                    f"`actuator resume {run}` again. Nothing was run."
                ),
                code="compat_conflict",
                facts={"unsupported_flags": bad, "run": str(run)},
            )
        pf = pipeline_resume_point(run)
        saved_opts = load_effective_pipeline_options(run)
        target = Path(args.out) if getattr(args, "out", None) else run
        with launch.stops_on_sigterm():
            res = run_steps_pipeline(
                stages.load_pipeline_document(pf),
                out_dir=target,
                resume=True,
                resume_from=run,
                overwrite=bool(getattr(args, "overwrite", False)),
                strict_gate=bool(
                    getattr(args, "strict_gate", False) or saved_opts.get("strict_gate", False)
                ),
                export_anyway=bool(
                    getattr(args, "export_anyway", False) or saved_opts.get("export_anyway", False)
                ),
                gpus=saved_opts.get("gpus"),
                export_mode=saved_opts.get("export_mode"),
                calibration_data=saved_opts.get("calibration_data"),
                eval_data=saved_opts.get("eval_data"),
                reflection_model=saved_opts.get("reflection_model"),
                reflection_api_base=saved_opts.get("reflection_api_base"),
                allow_hub=True,
            )
        print(
            (
                f"  resumed pipeline {run.name} in {res.run_dir}\n  final artifact: "
                f"{res.artifact_path} ({res.verdict})\n  receipt: {res.receipt_path}"
            )
        )
        return res.exit_code

    written = run / RECIPE_FILENAME
    checkpoint = resume_point(run)
    fsdp_ckpt = is_fsdp_checkpoint(checkpoint)
    if fsdp_ckpt and args.gpus == 1:
        raise ActuatorRefusal(
            (
                f"{checkpoint} is an FSDP checkpoint, which can only resume under FSDP on 2 "
                "or more GPUs (--gpus 2 or more). Remove --gpus 1 or pass --gpus 2 (or "
                "more). Nothing was run."
            )
        )
    gpus = _processes_of(checkpoint) if args.gpus is None else args.gpus
    fsdp_offload = bool(getattr(args, "fsdp_offload", False))
    launch.check_gpus(gpus, fsdp_offload=fsdp_offload)
    document = yaml.safe_load(written.read_text(encoding="utf-8"))
    fsdp_note: str | None = None
    if fsdp_ckpt and not fsdp_offload and gpus >= 2:
        tr = document.get("training") or {}
        ta = document.get("trainer_args") or {}
        tf = document.get("transform") or {}
        if (
            tr.get("engine") != "unsloth"
            and not tr.get("use_liger_kernel")
            and not (tf.get("kind") == "sft" and ta.get("loss_type") == "chunked_nll")
        ):
            fsdp_offload = args.fsdp_offload = True
            fsdp_note = (
                f"auto-detected FSDP checkpoint ({checkpoint.name}); enabling --fsdp-offload"
            )
        else:
            fsdp_note = f"auto-detected FSDP checkpoint ({checkpoint.name}); resuming with FSDP2"
    again = f"{written}" + (
        ", with its training.resume_from_checkpoint removed"
        if (document.get("training") or {}).get("resume_from_checkpoint")
        else ""
    )
    resumed_tr = {
        **(document.get("training") or {}),
        "resume_from_checkpoint": str(checkpoint.resolve()),
    }
    sar = getattr(args, "stop_after_round", None)
    if sar is not None:
        resumed_tr["stop_after_round"] = int(sar)
    else:
        resumed_tr.pop("stop_after_round", None)
    document["training"] = resumed_tr
    chosen = args.out is None
    overwrite = bool(getattr(args, "overwrite", False))
    out = run.with_name(f"{run.name}-resumed") if chosen else Path(args.out)
    if not chosen and out.exists():
        if not out.is_dir():
            raise ActuatorRefusal(
                f"--out {out} exists and is a file, not a directory. Nothing was written."
            )
        if any(out.iterdir()) and not overwrite:
            raise ActuatorRefusal(
                (
                    f"--out {out} already exists and is not an empty directory. Pass "
                    "--overwrite or a new --out. Nothing was written."
                )
            )
    if overwrite and out.is_dir():
        discard_out(out, created=False)
    out, created = claim_out(out, numbered=chosen)
    args.claimed = out
    path = out / RECIPE_FILENAME
    text = (
        f"# Resumed from {checkpoint.resolve()}: the recipe {written.resolve()} ran, with "
        f"training.resume_from_checkpoint\n# set to that checkpoint. {run.resolve()} is "
        "left as it was.\n"
    ) + yaml.safe_dump(document, sort_keys=False)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    except BaseException:
        discard_out(out, created=created)
        args.claimed = None
        raise
    step = checkpoint.name.split("-")[-1]
    passed = [
        f"{t}, so the step before it is resumed"
        for t in _passed_over(checkpoint.parent, checkpoint)
    ]
    if args.verbose:
        print(
            (
                f"{text}\n  wrote {path}, resuming from step {step} on {gpus} GPU"
                f"{'s' if gpus > 1 else ''}"
            )
        )
        if fsdp_note:
            print(f"  {fsdp_note}")
        for line in passed:
            print(f"  skipped {line}")
    else:
        print(labelled("Resuming", [f"{run} from step {step}; {run} is left as it was"])[0])
        if fsdp_note:
            print(labelled("FSDP", [fsdp_note])[0])
        for line in labelled("Skipped", passed):
            print(line)
    return cmd_run(
        argparse.Namespace(
            recipe=str(path),
            out=str(out),
            new_run_id=None,
            no_cache=False,
            dry_run=False,
            overwrite=overwrite,
            verbose=args.verbose,
            gpus=gpus,
            fsdp_offload=fsdp_offload,
            owned={"dir": str(out), "created": created, "parent": args},
            again=again,
        )
    )


def cmd_stop(args: Any) -> int:
    from actuator.cli import launch

    stop = launch.request_stop(args.run)
    print(
        (
            f"Asked the run in {args.run} to stop ({stop}): it ends training when the current "
            "step finishes, saves the model, and computes its Verdict. When it ends: "
            f"actuator explain {args.run} --plain"
        )
    )
    return EXIT_OK


def _apply_cli_overrides_to_recipe(recipe: Any, opts: Mapping[str, Any]) -> Any:
    from actuator.eval.spec import normalize_canary_suites

    updates: dict[str, Any] = {}
    for k in ("eval_mode", "export_mode", "gguf_file", "judge", "control"):
        if opts.get(k) is not None:
            updates[k] = opts[k]
    if opts.get("strict_gate"):
        updates["strict_gate"] = True
    suites = normalize_canary_suites(opts.get("canary"))
    if suites:
        updates["canary"] = True if suites == ("general",) else ",".join(suites)
    if opts.get("safety_audit") or "safety" in suites:
        updates["safety_audit"] = True
    if opts.get("epistemic"):
        updates["epistemic"] = True
    if opts.get("allow_high_lr"):
        from actuator.recipes.schema import PreFlightSection

        pf = getattr(recipe, "pre_flight", None)
        updates["pre_flight"] = (
            pf.model_copy(update={"allow_high_lr": True})
            if (pf is not None and hasattr(pf, "model_copy"))
            else PreFlightSection(allow_high_lr=True)
        )
    sar = opts.get("stop_after_round")
    if sar is not None:
        if int(sar) <= 0:
            raise ActuatorRefusal("--stop-after-round must be a positive integer (>= 1).")
        from actuator.recipes.schema import is_gguf_source, offload_layers_active

        tr_s = getattr(recipe, "trainer_settings", None)
        tr_tf = getattr(recipe, "transform", None)
        is_streamed = bool(
            getattr(tr_tf, "kind", None) == "grpo"
            and not getattr(tr_s, "use_vllm", False)
            and getattr(tr_s, "gguf_packed", None) is not False
            and is_gguf_source(
                getattr(recipe, "model", ""),
                updates.get("gguf_file", getattr(recipe, "gguf_file", None)),
            )
            and offload_layers_active(getattr(tr_s, "offload_layers", None))
        )
        if getattr(tr_s, "vllm_mode", None) != "sequential" and not is_streamed:
            raise ActuatorRefusal(
                (
                    "--stop-after-round applies only to recipes with training.vllm_mode: "
                    "sequential or streamed packed-GGUF GRPO."
                )
            )
        from actuator.recipes.schema import TrainingSettings

        tr_sec = getattr(recipe, "training", None)
        updates["training"] = (
            tr_sec.model_copy(update={"stop_after_round": int(sar)})
            if (tr_sec is not None and hasattr(tr_sec, "model_copy"))
            else TrainingSettings(stop_after_round=int(sar))
        )
    if opts.get("early_stop"):
        from actuator.recipes.pipeline import early_stopped

        recipe = early_stopped(recipe)
    if not updates:
        return recipe
    if hasattr(recipe, "model_copy"):
        accepted = {
            k: v for k, v in updates.items() if k in getattr(type(recipe), "model_fields", {})
        }
        if accepted:
            return recipe.model_copy(update=accepted)
    for k, v in updates.items():
        if hasattr(recipe, k):
            with contextlib.suppress(AttributeError, TypeError):
                setattr(recipe, k, v)
    return recipe


def _recipe_file(spec: str) -> str:
    if Path(spec).expanduser().is_file():
        return spec
    from actuator.recipes.catalog import fetch_catalog

    try:
        return str(fetch_catalog(spec))
    except ActuatorRefusal as exc:
        why = str(exc).split(" Use list_catalog()")[0].strip().rstrip(".")
        raise ActuatorRefusal(
            (
                f"{spec}: no such file, and not a catalog recipe ({why}). Give a path to a "
                "recipe YAML, or a catalog id from `actuator recipes list`. Nothing was run."
            )
        ) from None


def _refuse_merge_configuration(spec: str, path: str) -> None:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return
    if not is_mergekit(text):
        return
    how = (
        f"actuator merge {spec} --out DIR [--data FILE]"
        if Path(spec).expanduser().is_file()
        else (
            f"actuator recipes fetch {spec} --out {Path(path).name}, then actuator merge "
            f"{Path(path).name} --out DIR [--data FILE]"
        )
    )
    raise ActuatorRefusal(
        (
            f"{spec} is a model-merge configuration, which actuator merge reads, not a "
            f"training recipe: {how}. Nothing was run."
        )
    )


def _read_yaml_mapping(path: str) -> dict[str, Any] | None:
    import yaml

    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    return raw if isinstance(raw, dict) else None


def _load_cli_recipe(path: str | Path, *, processes: int | None = None) -> Any:
    from actuator.recipes import stages
    from actuator.recipes.schema import load_recipe_or_pipeline

    raw = _read_yaml_mapping(str(path))
    if raw is not None and stages.is_stages_pipeline_document(raw):
        return stages.load_pipeline_document(path)
    return load_recipe_or_pipeline(path, processes=processes)


def _refuse_typed_checks(args: Any, opts: Mapping[str, Any]) -> None:
    from actuator.eval.spec import format_canary_suites, normalize_canary_suites
    from actuator.recipes import pipeline
    from actuator.recipes.stages import PipelineRecipe

    eval_mode = opts["eval_mode"] if opts["has_explicit_eval"] else None
    mode_as = typed_mode(args) if eval_mode is not None else None
    suites = normalize_canary_suites(opts["canary"])
    if not suites and not opts["safety_audit"] and not opts["epistemic"] and mode_as is None:
        return
    loaded = _load_cli_recipe(args.recipe)
    if isinstance(loaded, PipelineRecipe):
        return
    update: dict[str, Any] = {"eval_mode": eval_mode} if eval_mode is not None else {}
    if suites:
        update["canary"] = True if suites == ("general",) else ",".join(suites)
    if opts["safety_audit"]:
        update["safety_audit"] = True
    if opts["epistemic"]:
        update["epistemic"] = True
    s_as = (
        "--safety-canary"
        if getattr(args, "safety_canary", False)
        else (
            "--preserve-safety"
            if getattr(args, "preserve_safety", False)
            else ("--eval safety" if opts["safety_audit"] else None)
        )
    )
    refusal = pipeline.unmade_check(
        loaded.model_copy(update=update),
        canary_as=format_canary_suites(suites) if suites else None,
        mode_as=mode_as,
        safety_as=s_as,
        epistemic_as="--eval epistemic" if opts["epistemic"] else None,
    )
    if (refusal) is not None:
        raise ActuatorRefusal(f"{refusal} Nothing was run.", code="canary_unscored")


def _refuse_typed_on_mac(args: Any, opts: Mapping[str, Any]) -> None:
    from actuator.adapters.mlx import MLX_CANNOT, mlx_refusal
    from actuator.eval.spec import format_canary_suites, normalize_canary_suites
    from actuator.recipes import pipeline
    from actuator.recipes.stages import PipelineRecipe

    suites = normalize_canary_suites(opts["canary"])
    flags = [
        (name, flag)
        for name, flag, asked in (
            ("canary", format_canary_suites(suites), bool(suites)),
            *(
                (n, f"--{n.replace('_', '-')}", getattr(args, n, None) is not None)
                for n in ("preserve_kl", "replay_mix", "adaptive_kl")
            ),
            ("preserve", "--agem", bool(getattr(args, "agem", False))),
            ("early_stop", "--early-stop", opts["early_stop"]),
        )
        if asked
    ]
    extra: list[tuple[str, str, str, str]] = []
    if getattr(args, "preserve_safety", False):
        extra.append(
            (
                "anchor safety guardrails during training",
                "--preserve-safety",
                "leave out",
                "--preserve-safety",
            )
        )
    elif opts["safety_audit"]:
        sf = "--safety-canary" if getattr(args, "safety_canary", False) else "--eval safety"
        extra.append(("run the safety calibration check", sf, "leave out", sf))
    if opts["epistemic"]:
        extra.append(
            (
                "run the epistemic calibration check",
                "--eval epistemic",
                "leave out",
                "--eval epistemic",
            )
        )
    if not flags and not extra:
        return
    recipe = _load_cli_recipe(args.recipe)
    if isinstance(recipe, PipelineRecipe) or recipe.trainer_settings.engine != "mlx":
        return
    mode = opts["eval_mode"] or recipe.eval_mode
    typed = [
        (MLX_CANNOT[n], f, "leave out", f) for n, f in flags if n != "canary" or mode == "fast"
    ]
    typed += [item for item in extra if mode == "fast" or item[1] == "--preserve-safety"]
    if typed:
        own = pipeline.mac_cannot(recipe.model_copy(update={"eval_mode": mode}))
        raise ActuatorRefusal(
            mlx_refusal(
                [*own, *typed],
                engine="Remove training.engine: mlx from the recipe",
                ends="Nothing was run.",
            )
        )


def _copies_line(document: Mapping[str, Any]) -> list[str]:
    copies = (document.get("data") or {}).get("copies_set_aside")
    if not copies:
        return []
    return labelled(
        "Copies",
        [
            (
                f"{copies:,} repeated example{'s were' if copies != 1 else ' was'} set aside, "
                "so each held-back example was judged once and none of them was trained on."
            )
        ],
    )


def _discard_untrained(owned: dict[str, Any], run_dir: Path) -> bool:
    from actuator.recipes.pipeline import RUN_ARTIFACTS

    if (
        not any((run_dir / n).exists() for n in RUN_ARTIFACTS)
        and not (run_dir / "checkpoints").exists()
    ):
        discard_out(Path(owned["dir"]), created=bool(owned["created"]))
        return True
    return False


def _cmd_run_dry_run(args: Any, opts: Mapping[str, Any]) -> int:
    import yaml
    from actuator.cli import launch
    from actuator.eval.spec import normalize_canary_suites
    from actuator.recipes import pipeline
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.schema import load_recipe_or_pipeline, parse_recipe
    from actuator.recipes.stages import (
        is_pipeline_document,
        is_stages_pipeline_document,
        stages_doc_to_steps,
    )

    recipe_path = Path(args.recipe)
    if not recipe_path.is_file():
        raise ActuatorRefusal(f"{recipe_path}: no such file. Give a path to a recipe YAML.")
    raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ActuatorRefusal(f"{recipe_path}: recipe YAML must be a mapping at the top level.")
    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus
    offload = bool(getattr(args, "fsdp_offload", False))
    if gpus < 1:
        try:
            launch.check_gpus(raw_gpus)
        except ActuatorRefusal as exc:
            raise written_refusal(exc) from None

    if is_pipeline_document(raw) or is_stages_pipeline_document(raw):
        if is_stages_pipeline_document(raw):
            raw = stages_doc_to_steps(raw, source=str(recipe_path))
        raw.update(
            {
                k: str(v)
                for k, v in (
                    ("report", args.out),
                    ("model", getattr(args, "model", None)),
                    ("calibration_data", getattr(args, "data", None)),
                    ("eval_data", getattr(args, "eval_data", None)),
                )
                if v is not None
            }
        )
        refl_m = getattr(args, "reflection_model", None)
        refl_b = getattr(args, "reflection_api_base", None)
        pipe_recipe = apply_pipeline_reflection_overrides(
            load_recipe_or_pipeline(raw, source=str(recipe_path), processes=gpus), refl_m, refl_b
        )
        with contextlib.redirect_stdout(sys.stderr):
            hw_r = hardware_recipe_refusal(pipe_recipe)
            if hw_r is not None:
                raise written_refusal(hw_r) from None
            _, report = pipeline.validate_document(
                pipe_recipe,
                processes=gpus,
                has_reflection_lm=bool(refl_m and str(refl_m).strip()),
                export_mode=opts["export_mode"],
            )
        print(
            yaml.safe_dump(pipe_recipe.model_dump(mode="json", exclude_none=True), sort_keys=False),
            end="",
        )
        print(
            (
                "# Pipeline steps: "
                f"{' -> '.join(f'{s.id} ({s.kind})' for s in pipe_recipe.enabled_steps())}"
            )
        )
        for note in pipeline.coopt_plan_notes(pipe_recipe):
            print(f"# {note}")
        warnings = list(getattr(report, "warnings", ()) or ())
        print(
            "\n".join(f"# Compatibility: {w}" for w in warnings)
            if warnings
            else "# Compatibility: clean (0 incompatible, 0 degraded)"
        )
        mde = pipeline_mde_line(pipe_recipe)
        if mde:
            print(f"# {mde}")
        print("# Dry run (read-only): nothing was written to disk.")
        return EXIT_OK

    for k in ("eval_mode", "export_mode", "gguf_file", "judge", "control"):
        if opts.get(k) is not None:
            raw[k] = opts[k]
    if opts["strict_gate"]:
        raw["strict_gate"] = True
    suites = normalize_canary_suites(opts["canary"])
    if suites:
        raw["canary"] = True if suites == ("general",) else ",".join(suites)
    if opts["safety_audit"] or "safety" in suites:
        raw["safety_audit"] = True
    if opts["epistemic"]:
        raw["epistemic"] = True
    if opts["allow_high_lr"]:
        raw["pre_flight"] = {**dict(raw.get("pre_flight") or {}), "allow_high_lr": True}
    if opts.get("stop_after_round") is not None:
        raw["training"] = {
            **dict(raw.get("training") or {}),
            "stop_after_round": int(opts["stop_after_round"]),
        }
    if opts["early_stop"]:
        tr_b = dict(raw.get("training") or {})
        tr_b.setdefault("select_best", True)
        tr_b.setdefault("early_stopping_patience", 3)
        raw["training"] = tr_b
    if args.out is not None:
        raw["report"] = str(args.out)

    recipe = parse_recipe(raw, source=str(recipe_path), processes=gpus)
    with contextlib.redirect_stdout(sys.stderr):
        compat_report = pipeline.refuse_incompatible(recipe, processes=gpus)
        hw_r = hardware_recipe_refusal(recipe)
        if hw_r is not None:
            raise written_refusal(hw_r) from None
        try:
            launch.check(recipe, gpus, fsdp_offload=offload, read_hub=False)
        except ActuatorRefusal as exc:
            raise written_refusal(exc) from None
        _, val_report = pipeline.validate_document(recipe, processes=gpus)
        refuse_unavailable(recipe, runs=False, read_hub=False)
    held = pipeline.plan_held_out(recipe, read_hub=False)
    val_warns = getattr(val_report, "warnings", ()) or ()
    said = [
        *compat_report.notes(),
        *pipeline.check_summary(recipe, held),
        *pipeline.pre_flight_notes(recipe, held),
        *pipeline.outside_calls(recipe, held),
        *(f"warning: {w}" for w in val_warns),
        *processor_note(recipe),
        *(f"Compatibility: {w}" for w in val_warns),
    ]
    print(yaml.safe_dump(raw, sort_keys=False), end="")
    for line in said:
        print(f"# {line}")
    print("# Dry run (read-only): nothing was written to disk.")
    return EXIT_OK


def _resolve_run_opts(args: Any) -> dict[str, Any]:
    from actuator.eval.spec import normalize_canary_suites

    has_explicit_eval = (
        bool(getattr(args, "no_eval", False))
        or bool(getattr(args, "verify_export", False))
        or getattr(args, "eval", None) is not None
    )
    if has_explicit_eval:
        eval_mode, judge, _ = resolve_eval_flags(args)
        args.eval_mode = eval_mode
        if judge is not None:
            args.judge = judge
    else:
        eval_mode = getattr(args, "eval_mode", None)
        raw_j = getattr(args, "judge", None)
        judge = (
            (str(raw_j).strip().removeprefix("judge:").strip() or None)
            if raw_j is not None
            else None
        )
        if judge is not None:
            args.judge = judge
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
    control = getattr(args, "control", None)
    if control is None and (
        any(getattr(args, n, None) not in (None, False) for n in _CONTROL_FLAGS)
        or bool(getattr(args, "agem", False))
    ):
        raw_doc = _read_yaml_mapping(args.recipe)
        base_ctrl = (
            raw_doc.get("control")
            if isinstance(raw_doc, dict) and isinstance(raw_doc.get("control"), Mapping)
            else None
        )
        control = parse_control_flags(args, base=base_ctrl)
    args.control = control
    return {
        "has_explicit_eval": has_explicit_eval,
        "eval_mode": eval_mode,
        "judge": judge,
        "strict_gate": bool(getattr(args, "strict_gate", False)),
        "export_mode": getattr(args, "export_mode", None),
        "canary": canary,
        "safety_audit": safety_audit,
        "epistemic": bool(getattr(args, "epistemic", False)),
        "early_stop": bool(getattr(args, "early_stop", False)),
        "allow_high_lr": bool(getattr(args, "allow_high_lr", False)),
        "control": control,
        "gguf_file": getattr(args, "gguf_file", None),
        "stop_after_round": getattr(args, "stop_after_round", None),
    }


def _run_steps_pipeline_live(args: Any, recipe: Any, opts: Mapping[str, Any], gpus: int) -> int:
    from actuator.cli import launch
    from actuator.recipes import pipeline

    refl_m = getattr(args, "reflection_model", None)
    refl_b = getattr(args, "reflection_api_base", None)
    recipe = apply_pipeline_reflection_overrides(recipe, refl_m, refl_b)
    if getattr(args, "model", None):
        recipe = recipe.model_copy(update={"model": args.model})
    target_root = Path(args.out) if args.out is not None else Path(recipe.report)
    new_run_id = getattr(args, "new_run_id", None)
    owned = getattr(args, "owned", None)
    plain = not (getattr(args, "verbose", False) or launch.inside_launch())
    by_train = bool(getattr(args, "by_train", False))
    with launch.stops_on_sigterm():
        try:
            res = pipeline.run_steps_pipeline(
                recipe,
                out_dir=target_root,
                overwrite=bool(getattr(args, "overwrite", False)),
                dry_run=False,
                verbose=bool(getattr(args, "verbose", False)),
                new_run_id=new_run_id,
                calibration_data=getattr(args, "data", None),
                eval_data=getattr(args, "eval_data", None),
                export_anyway=bool(getattr(args, "export_anyway", False)),
                reflection_model=refl_m,
                reflection_api_base=refl_b,
                strict_gate=opts["strict_gate"],
                gpus=gpus,
                export_mode=opts["export_mode"],
            )
        except BaseException:
            if owned is not None:
                _discard_untrained(
                    owned, target_root / str(new_run_id) if new_run_id else target_root
                )
            raise
    run_dir = res.run_dir
    args.claimed = run_dir
    if plain:
        from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

        if (run_dir / RECEIPT_FILENAME).is_file():
            doc = read_receipt(run_dir)
            for line in [
                *render_account(
                    doc, run_dir, typed_flags=by_train, recipe=getattr(args, "again", None)
                ),
                *_copies_line(doc),
            ]:
                print(line)
    return EXIT_BLOCKED if getattr(res, "exit_code", 0) != 0 else EXIT_OK


def cmd_run(args: Any) -> int:
    from actuator.cli import launch
    from actuator.recipes import stages
    from actuator.recipes.stages import PipelineRecipe

    if not getattr(args, "by_train", False):
        spec = str(args.recipe)
        args.recipe = _recipe_file(spec)
        _refuse_merge_configuration(spec, args.recipe)
        parsed_doc = _read_yaml_mapping(args.recipe)
        pipe_only = [
            f
            for f, v in (
                ("--model", getattr(args, "model", None)),
                ("--data", getattr(args, "data", None)),
                ("--eval-data", getattr(args, "eval_data", None)),
                ("--export-anyway", getattr(args, "export_anyway", False)),
            )
            if v
        ]
        if pipe_only and not (
            parsed_doc is not None
            and (
                stages.is_pipeline_document(parsed_doc)
                or stages.is_stages_pipeline_document(parsed_doc)
            )
        ):
            raise ActuatorRefusal(
                (
                    f"{', '.join(pipe_only)} apply to multi-stage pipeline recipes, not "
                    "single-stage training recipes. Use `actuator train` or edit "
                    f"{args.recipe}. Nothing was run."
                )
            )

    opts = _resolve_run_opts(args)
    if not getattr(args, "by_train", False):
        _refuse_typed_checks(args, opts)
        _refuse_typed_on_mac(args, opts)
    if getattr(args, "dry_run", False):
        return _cmd_run_dry_run(args, opts)

    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus
    if not launch.inside_launch() and gpus < 1:
        launch.check_gpus(raw_gpus)
    recipe = _load_cli_recipe(args.recipe, processes=None if launch.inside_launch() else gpus)
    if isinstance(recipe, PipelineRecipe):
        return _run_steps_pipeline_live(args, recipe, opts, gpus)

    recipe = _apply_cli_overrides_to_recipe(recipe, opts)
    owned = getattr(args, "owned", None)
    plain = not (getattr(args, "verbose", False) or launch.inside_launch())
    by_train = bool(getattr(args, "by_train", False))
    run_dir = launch.report_dir(args, recipe)
    if by_train:
        args.claimed = run_dir
    if not launch.inside_launch():
        from actuator.recipes import pipeline

        def plan_run() -> None:
            args.held_out = pipeline.plan_held_out(recipe)
            if plain and not by_train:
                for line in plan_lines(recipe, run_dir, None, gpus, held=args.held_out):
                    print(line, flush=True)
            elif not by_train:
                for line in processor_note(recipe):
                    print(line, flush=True)

        args.plan_run = plan_run
    with launch.stops_on_sigterm():
        try:
            if not launch.inside_launch():
                code = launch.relaunch(args, recipe)
            else:
                from actuator.recipes.pipeline import run_recipe

                code = run_recipe(args)
        except BaseException as exc:
            if (
                owned is not None
                and not isinstance(exc, launch.LoggedRefusal)
                and _discard_untrained(owned, run_dir)
            ):
                args.claimed = None
                if owned.get("parent") is not None:
                    owned["parent"].claimed = None
            raise
    if getattr(args, "claimed", None) is None:
        args.claimed = run_dir
    if code == EXIT_REFUSED:
        relay_refusal()
        if owned is not None and _discard_untrained(owned, run_dir):
            args.claimed = None
            if owned.get("parent") is not None:
                owned["parent"].claimed = None
    if plain:
        from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

        if (run_dir / RECEIPT_FILENAME).is_file():
            doc = read_receipt(run_dir)
            for line in [
                *render_account(
                    doc, run_dir, typed_flags=by_train, recipe=getattr(args, "again", None)
                ),
                *_copies_line(doc),
            ]:
                print(line)
    return code
