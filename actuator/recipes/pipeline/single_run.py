"""Single-recipe training/evaluation orchestration, strict subprocess flow, and CLI entrypoint."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from actuator.audit.receipt import write_receipt
from actuator.errors import ActuatorRefusal, plain_error, write_refusal
from actuator.eval.spec import is_pack
from actuator.probes import ProbePack, load_pack
from actuator.recipes.pipeline._single_run_fast import (
    _data_block as _data_block,
    _fast_evidence as _fast_evidence,
    _pre_flight_record as _pre_flight_record,
    _refuse_recipe_deps,
    _run_fast_pipeline,
    _run_no_eval_pipeline,
)
from actuator.recipes.pipeline._single_run_strict import (
    _discard_scored_export,
    after_training,
)
from actuator.recipes.pipeline.eval_prep import (
    UNPLANNED,
    _bind_handed_off_sources,
    _with_handed_split,
    measure_reference,
    plan_held_out,
    write_held_out,
)
from actuator.recipes.pipeline.export_ops import (
    _attach_strict_gguf_lora_verdict,
    _keep_adapter,
    save_model_and_tokenizer,
)
from actuator.recipes.pipeline.types import (
    _ADVISED,
    ADAPTER_DIR,
    EXIT_OK,
    HANDLED_LAUNCHES,
    PHASES_FILE,
    PROBE_SCORES_FILE,
    PROGRESS_FILE,
    REFUSED_FILE,
    SCORED_EXPORT,
    TRAINED_FILE,
    TRAINING_STAGE_ENV,
    FlowError,
    PipelineResult,
    StageRecord,
    _engine,
    _phase,
    claim_run_dir,
    early_stopped,
    refuse_claimed,
    refuse_unavailable_engine,
)
from actuator.recipes.pipeline.validate import validate_document
from actuator.recipes.schema import ApplianceRecipe, load_recipe_or_pipeline
from actuator.recipes.stages import TRAINING_RECIPE_KINDS, PipelineRecipe, StepSpec

logger = logging.getLogger(__name__)

_RUN_PIPELINE_KWARGS = frozenset(
    {
        "out_dir",
        "overwrite",
        "dry_run",
        "eval_mode",
        "strict_gate",
        "export_mode",
        "canary",
        "safety_audit",
        "epistemic",
        "judge",
        "verbose",
        "use_cache",
        "new_run_id",
        "held",
        "calibration_data",
        "eval_data",
        "export_anyway",
        "resume",
        "resume_from",
        "allow_hub",
    }
)
_STEPS_PIPELINE_KWARGS = frozenset(
    {
        "out_dir",
        "overwrite",
        "dry_run",
        "verbose",
        "calibration_data",
        "eval_data",
        "export_anyway",
        "resume",
        "resume_from",
        "allow_hub",
        "new_run_id",
        "strict_gate",
        "export_mode",
        "gpus",
        "reflection_model",
        "reflection_api_base",
    }
)


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print(f"[actuator] {message}")


def _restore_env(name: str, previous: str | None) -> None:
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous


def _apply_overrides(recipe: ApplianceRecipe, **kw: Any) -> ApplianceRecipe:
    keys = (
        "eval_mode",
        "strict_gate",
        "export_mode",
        "canary",
        "safety_audit",
        "epistemic",
        "judge",
        "control",
    )
    updates = {k: kw[k] for k in keys if kw.get(k) is not None}
    sar = kw.get("stop_after_round")
    if sar is not None:
        from actuator.recipes.schema import TrainingSettings

        tr = recipe.training
        updates["training"] = (
            tr.model_copy(update={"stop_after_round": int(sar)})
            if tr is not None
            else TrainingSettings(stop_after_round=int(sar))
        )
    return recipe.model_copy(update=updates) if updates else recipe


def _apply_steps_overrides(
    recipe: PipelineRecipe,
    *,
    calibration_data: str | Path | None = None,
    eval_data: str | Path | None = None,
    export_anyway: bool = False,
) -> PipelineRecipe:
    if calibration_data is None and eval_data is None and not export_anyway:
        return recipe
    cal_str = str(calibration_data) if calibration_data is not None else None
    eval_str = str(eval_data) if eval_data is not None else None
    updated_steps: list[StepSpec] = []
    for step in recipe.steps:
        cfg = dict(step.config)
        changed = False
        if cal_str is not None:
            if step.kind in ("quantize", "prune_moe", "recover_eora", "export"):
                cfg["calibration_data"] = cal_str
                changed = True
            elif (
                step.kind in TRAINING_RECIPE_KINDS
                and cfg.get("dataset") is None
                and not (
                    isinstance(step.recipe, Mapping)
                    and isinstance(step.recipe.get("transform"), Mapping)
                    and step.recipe["transform"].get("dataset")
                )
            ):
                cfg["dataset"] = cal_str
                changed = True
        if eval_str is not None and step.kind in (
            "eval_quantized",
            "eval_safety",
            "eval_epistemic",
            "eval_heldout",
        ):
            cfg["data"] = eval_str
            changed = True
        if export_anyway and step.kind in ("export", "quantize"):
            cfg["export_anyway"] = True
            changed = True
        updated_steps.append(step.model_copy(update={"config": cfg}) if changed else step)
    top_updates: dict[str, Any] = {"steps": tuple(updated_steps)}
    if cal_str is not None:
        top_updates["calibration_data"] = cal_str
    if eval_str is not None:
        top_updates["eval_data"] = eval_str
    return recipe.model_copy(update=top_updates)


def run_steps_pipeline(pipeline: PipelineRecipe | str | Path, **options: Any) -> PipelineResult:
    """Run a ``steps:`` :class:`PipelineRecipe` while forwarding SDK override kwargs cleanly."""
    from actuator.recipes.pipeline.runtime import run_pipeline_recipe
    from actuator.recipes.stages import load_pipeline_document

    unknown = set(options) - _STEPS_PIPELINE_KWARGS
    if unknown:
        raise TypeError(
            f"run_steps_pipeline() got unexpected keyword argument(s): {sorted(unknown)}"
        )
    out_dir = options.get("out_dir")
    overwrite = bool(options.get("overwrite", False))
    dry_run = bool(options.get("dry_run", False))
    verbose = bool(options.get("verbose", False))
    resume = bool(options.get("resume", False))
    allow_hub = options.get("allow_hub")
    loaded = load_pipeline_document(pipeline) if isinstance(pipeline, (str, Path)) else pipeline
    if isinstance(loaded, PipelineRecipe):
        loaded = _apply_steps_overrides(
            loaded,
            calibration_data=options.get("calibration_data"),
            eval_data=options.get("eval_data"),
            export_anyway=bool(options.get("export_anyway", False)),
        )
    eff_hub = (not dry_run) if allow_hub is None else bool(allow_hub)
    prev_off = os.environ.get("HF_HUB_OFFLINE")
    if not eff_hub:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        return run_pipeline_recipe(
            loaded,
            out_dir=out_dir,
            overwrite=overwrite,
            resume=resume,
            resume_from=options.get("resume_from"),
            dry_run=dry_run,
            verbose=verbose,
            new_run_id=options.get("new_run_id"),
            strict_gate=bool(options.get("strict_gate", False)),
            export_mode=options.get("export_mode"),
            export_anyway=bool(options.get("export_anyway", False)),
            calibration_data=options.get("calibration_data"),
            eval_data=options.get("eval_data"),
            gpus=options.get("gpus"),
            reflection_model=options.get("reflection_model"),
            reflection_api_base=options.get("reflection_api_base"),
        )
    finally:
        if not eff_hub:
            _restore_env("HF_HUB_OFFLINE", prev_off)


def run_pipeline(
    recipe: ApplianceRecipe | PipelineRecipe | str | Path, **options: Any
) -> PipelineResult:
    """Execute a complete Actuator training + Verdict + export run (single-stage or ``steps:``)."""
    unknown = set(options) - _RUN_PIPELINE_KWARGS
    if unknown:
        raise TypeError(f"run_pipeline() got unexpected keyword argument(s): {sorted(unknown)}")
    out_dir = options.get("out_dir")
    overwrite = bool(options.get("overwrite", False))
    dry_run = bool(options.get("dry_run", False))
    verbose = bool(options.get("verbose", False))
    use_cache = bool(options.get("use_cache", True))
    new_run_id = options.get("new_run_id")
    held = options.get("held", UNPLANNED)
    loaded = load_recipe_or_pipeline(recipe) if isinstance(recipe, (str, Path)) else recipe
    if isinstance(loaded, PipelineRecipe):
        return run_steps_pipeline(
            loaded,
            out_dir=out_dir,
            overwrite=overwrite,
            dry_run=dry_run,
            verbose=verbose,
            new_run_id=new_run_id,
            strict_gate=bool(options.get("strict_gate", False)),
            export_mode=options.get("export_mode"),
            calibration_data=options.get("calibration_data"),
            eval_data=options.get("eval_data"),
            export_anyway=bool(options.get("export_anyway", False)),
            resume=bool(options.get("resume", False)),
            resume_from=options.get("resume_from"),
            allow_hub=options.get("allow_hub"),
        )
    active = _apply_overrides(
        loaded,
        **{
            k: options.get(k)
            for k in (
                "eval_mode",
                "strict_gate",
                "export_mode",
                "canary",
                "safety_audit",
                "epistemic",
                "judge",
            )
        },
    )
    if active.transform.kind == "circuit_breaker" and active.lora is None:
        from actuator.recipes.schema import LoRASettings

        active = active.model_copy(update={"lora": LoRASettings()})
    active = _resolve_auto_lr_recipe(
        active, gpus=max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    )
    target_root = Path(out_dir) if out_dir is not None else Path(active.report)
    planned_dir = target_root / new_run_id if new_run_id else target_root
    validate_document(active)
    refuse_unavailable_engine(active)
    if held is UNPLANNED:
        held = plan_held_out(active, read_hub=not dry_run)
    if dry_run:
        return PipelineResult(
            run_dir=planned_dir,
            verdict="dry_run",
            receipt_path=None,
            artifact_path=None,
            exit_code=EXIT_OK,
            receipt=None,
        )
    return _execute_single_recipe(
        active,
        target_root=target_root,
        planned_dir=planned_dir,
        held=held,
        overwrite=overwrite,
        verbose=verbose,
        use_cache=use_cache,
        new_run_id=new_run_id,
    )


def _execute_single_recipe(
    active: ApplianceRecipe,
    *,
    target_root: Path,
    planned_dir: Path,
    held: Any,
    overwrite: bool,
    verbose: bool,
    use_cache: bool,
    new_run_id: str | None,
) -> PipelineResult:
    from actuator.cli.launch import ensure_persistent_compile_caches
    from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE, runs_agent_tasks

    ensure_persistent_compile_caches()
    if runs_agent_tasks(active):
        from actuator.harness.contracts import (
            DOCKER_UNAVAILABLE_CODE,
            container_runs_refusal,
            container_runtime_refusal,
        )

        pr = container_runs_refusal()
        if pr is not None:
            raise ActuatorRefusal(f"{pr} Nothing was run.", code=AGENT_TASKS_PLATFORM_CODE)
        rr = container_runtime_refusal()
        if rr is not None:
            raise ActuatorRefusal(f"{rr} Nothing was run.", code=DOCKER_UNAVAILABLE_CODE)
    _refuse_recipe_deps(active)
    pre = active.pre_flight
    if (held is not None and (held.rows is not None or held.deferred)) or (
        pre is not None and (pre.check_env or pre.filter_pass_rate is not None)
    ):
        refuse_claimed(planned_dir, overwrite=overwrite)
    active, advisory = write_held_out(active, held, planned_dir)
    _ADVISED[:] = [advisory]
    if active.eval_mode == "strict":
        return _dispatch_strict_recipe(
            active,
            target_root=target_root,
            planned_dir=planned_dir,
            new_run_id=new_run_id,
            overwrite=overwrite,
            verbose=verbose,
            use_cache=use_cache,
        )
    run_dir = claim_run_dir(target_root, new_run_id=new_run_id, overwrite=overwrite)
    (run_dir / PHASES_FILE).write_text("", encoding="utf-8")
    with _pipeline_spend_scope(active, run_dir) as spend_ledger:
        res = (
            _run_no_eval_pipeline(active, run_dir=run_dir, verbose=verbose)
            if active.eval_mode == "none"
            else _run_fast_pipeline(active, run_dir=run_dir, verbose=verbose)
        )
    if spend_ledger is not None and isinstance(res.receipt, dict):
        res.receipt["spend"] = spend_ledger.snapshot()
        if res.receipt_path is not None and res.receipt_path.is_file():
            write_receipt(run_dir, res.receipt)
    return res


def _dispatch_strict_recipe(
    active: ApplianceRecipe,
    *,
    target_root: Path,
    planned_dir: Path,
    new_run_id: str | None,
    overwrite: bool,
    verbose: bool,
    use_cache: bool,
) -> PipelineResult:
    if active.transform.kind in (
        "embed",
        "rerank",
        "decision",
        "router",
        "cartridge",
        "reward_head",
    ):
        raise ActuatorRefusal(
            (
                f"transform.kind: {active.transform.kind} does not support eval_mode: strict "
                "(--verify-export); use --eval fast or --no-eval. Nothing was run."
            )
        )
    from actuator.recipes.schema import is_gguf_source

    if (
        is_gguf_source(active.model, active.gguf_file)
        and active.trainer_settings.gguf_packed is not False
    ):
        run_dir = claim_run_dir(target_root, new_run_id=new_run_id, overwrite=overwrite)
        (run_dir / PHASES_FILE).write_text("", encoding="utf-8")
        gguf_rec = (
            active.model_copy(update={"export_mode": "lora-gguf"})
            if (active.export_mode != "lora-gguf" and active.lora is not None)
            else active
        )
        with _pipeline_spend_scope(gguf_rec, run_dir) as sl:
            res = _run_fast_pipeline(gguf_rec, run_dir=run_dir, verbose=verbose)
            _attach_strict_gguf_lora_verdict(gguf_rec, run_dir, res)
        if (
            sl is not None
            and isinstance(res.receipt, dict)
            and res.receipt_path is not None
            and res.receipt_path.is_file()
        ):
            res.receipt["spend"] = sl.snapshot()
            write_receipt(run_dir, res.receipt)
        return res
    with _pipeline_spend_scope(active, planned_dir) as sl:
        res = _run_strict_pipeline(
            active,
            report_root=target_root,
            new_run_id=new_run_id,
            overwrite=overwrite,
            verbose=verbose,
            use_cache=use_cache,
        )
    if (
        sl is not None
        and isinstance(res.receipt, dict)
        and res.receipt_path is not None
        and res.receipt_path.is_file()
    ):
        res.receipt["spend"] = sl.snapshot()
        write_receipt(res.run_dir, res.receipt)
    return res


def _resolve_auto_lr_recipe(recipe: ApplianceRecipe, *, gpus: int = 1) -> ApplianceRecipe:
    from actuator.recipes.plan import resolve_auto_lr_recipe

    return resolve_auto_lr_recipe(recipe, gpus=gpus)


def _pipeline_budget_proxy(loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec]) -> Any:
    top_b = getattr(loaded, "budget", None)
    max_cost = getattr(top_b, "max_cost_usd", None) if top_b is not None else None
    gpu_hourly = getattr(top_b, "gpu_hourly_usd", None) if top_b is not None else None
    caps: list[float] = []
    for s in enabled_steps:
        cfg = s.config or {}
        rb = (s.recipe or {}).get("budget") if isinstance(s.recipe, Mapping) else None
        raw_cap = (
            cfg.get("max_cost_usd")
            if cfg.get("max_cost_usd") is not None
            else (rb.get("max_cost_usd") if isinstance(rb, Mapping) else None)
        )
        if raw_cap is not None and not isinstance(raw_cap, bool):
            caps.append(float(raw_cap))
        if gpu_hourly is None:
            raw_g = (
                cfg.get("gpu_hourly_usd")
                if cfg.get("gpu_hourly_usd") is not None
                else (rb.get("gpu_hourly_usd") if isinstance(rb, Mapping) else None)
            )
            if raw_g is not None and not isinstance(raw_g, bool):
                gpu_hourly = float(raw_g)
    if max_cost is None and caps:
        max_cost = min(caps)
    return (
        None
        if (max_cost is None and gpu_hourly is None)
        else SimpleNamespace(
            budget=SimpleNamespace(max_cost_usd=max_cost, gpu_hourly_usd=gpu_hourly)
        )
    )


def _pipeline_spend_scope(recipe: Any, run_dir: Path | None) -> Any:
    from actuator.audit.spend import spend_scope

    return spend_scope(recipe, run_dir)


def run_recipe(args: Any) -> int:
    from actuator.recipes.pipeline.runtime import run_pipeline_recipe

    recipe: ApplianceRecipe | None = None
    try:
        stage = os.environ.get(TRAINING_STAGE_ENV)
        processes = int(os.environ.get("WORLD_SIZE", "1"))
        if not stage and processes > 1:
            raise FlowError(
                (
                    f"Run with `actuator run {args.recipe} --gpus {processes}` rather than "
                    "launching manually so Actuator coordinates evaluation after training. "
                    "Nothing was run."
                )
            )
        recipe = load_recipe_or_pipeline(args.recipe)
        if isinstance(recipe, PipelineRecipe):
            return run_pipeline_recipe(
                recipe,
                out_dir=getattr(args, "out", None),
                overwrite=bool(getattr(args, "overwrite", False)),
                dry_run=bool(getattr(args, "dry_run", False)),
                verbose=bool(getattr(args, "verbose", False)),
                new_run_id=getattr(args, "new_run_id", None),
            ).exit_code
        if stage:
            recipe = _with_handed_split(_bind_handed_off_sources(recipe))
        eval_ov = (
            "strict"
            if getattr(args, "verify_export", False)
            else ("none" if getattr(args, "no_eval", False) else getattr(args, "eval_mode", None))
        )
        recipe = _apply_overrides(
            recipe,
            eval_mode=eval_ov,
            strict_gate=True if getattr(args, "strict_gate", False) else None,
            export_mode=getattr(args, "export_mode", None),
            canary=getattr(args, "canary", None),
            safety_audit=True
            if (
                getattr(args, "safety_canary", False)
                or getattr(args, "safety_audit", False)
                or getattr(args, "preserve_safety", False)
            )
            else None,
            epistemic=True if getattr(args, "epistemic", False) else None,
            judge=getattr(args, "judge", None),
            control=getattr(args, "control", None),
            stop_after_round=getattr(args, "stop_after_round", None),
        )
        if getattr(args, "early_stop", False):
            recipe = early_stopped(recipe)
        recipe = _resolve_auto_lr_recipe(recipe, gpus=max(1, processes))
        if stage:
            return _train(recipe, args, _begin_stage(recipe, args))
        return run_pipeline(
            recipe,
            out_dir=getattr(args, "out", None),
            overwrite=bool(getattr(args, "overwrite", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
            verbose=bool(getattr(args, "verbose", False)),
            use_cache=not bool(getattr(args, "no_cache", False)),
            new_run_id=getattr(args, "new_run_id", None),
        ).exit_code
    except Exception as exc:
        _record_launched_refusal(args, recipe, exc)
        raise


def _record_launched_refusal(args: Any, recipe: ApplianceRecipe | None, exc: Exception) -> None:
    stage = os.environ.get(TRAINING_STAGE_ENV)
    if (int(os.environ.get("WORLD_SIZE", "1")) > 1 and int(os.environ.get("RANK", "0")) != 0) or (
        not stage and int(os.environ.get("WORLD_SIZE", "1")) <= 1
    ):
        return
    sentence = str(exc) if isinstance(exc, ActuatorRefusal) else plain_error(exc)
    if sentence is None:
        return
    out = stage or getattr(args, "out", None) or (recipe.report if recipe is not None else None)
    if out is None:
        return
    run_dir = Path(out) if stage else Path(out) / (getattr(args, "new_run_id", None) or "")
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / REFUSED_FILE).write_text(sentence + "\n", encoding="utf-8")
    except OSError:
        logger.warning("could not write %s in %s", REFUSED_FILE, run_dir)
    write_refusal(exc)


def _run_strict_pipeline(
    recipe: ApplianceRecipe,
    *,
    report_root: Path,
    new_run_id: str | None,
    overwrite: bool,
    verbose: bool,
    use_cache: bool,
) -> PipelineResult:
    run_dir = claim_run_dir(report_root, new_run_id=new_run_id, overwrite=overwrite)
    args = SimpleNamespace(
        out=str(report_root),
        new_run_id=new_run_id,
        no_cache=not use_cache,
        verbose=verbose,
        strict_gate=recipe.strict_gate,
    )
    recipe = measure_reference(recipe, report_root, use_cache=use_cache, verbose=verbose)
    _train(recipe, args, run_dir)
    rc = after_training(recipe, run_dir, args)
    rpath = run_dir / "receipt.json"
    rec = json.loads(rpath.read_text(encoding="utf-8")) if rpath.is_file() else None
    ginfo = (rec or {}).get("ship_gate") or {}
    einfo = (rec or {}).get("export") or {}
    art = Path(einfo["path"]) if (einfo.get("performed") and einfo.get("path")) else None
    return PipelineResult(
        run_dir=run_dir,
        verdict=str(ginfo.get("verdict") or ginfo.get("status") or "unknown"),
        receipt_path=rpath if rpath.is_file() else None,
        artifact_path=art,
        exit_code=rc,
        receipt=rec,
    )


def _begin_stage(recipe: ApplianceRecipe, args: Any) -> Path | None:
    validate_document(recipe)
    _refuse_recipe_deps(recipe)
    refuse_unavailable_engine(recipe)
    run_dir = (
        claim_run_dir(
            Path(getattr(args, "out", None) or recipe.report),
            new_run_id=getattr(args, "new_run_id", None),
            overwrite=bool(getattr(args, "overwrite", False)),
        )
        if _writes_the_record(recipe)
        else None
    )
    if _engine(recipe) != "mlx":
        from actuator.adapters.trl.appliance import quiet_backend_logging

        quiet_backend_logging()
    return run_dir


def _train(recipe: ApplianceRecipe, args: Any, run_dir: Path | None) -> int:
    try:
        return _training_stage(recipe, args, run_dir)
    except BaseException:
        if run_dir is not None:
            _discard_scored_export(run_dir)
        raise


def _training_stage(recipe: ApplianceRecipe, args: Any, run_dir: Path | None) -> int:
    packs = {n: load_pack(n) for n in dict.fromkeys(recipe.probes) if is_pack(n)}
    if run_dir is None:
        _run_trl_training_only(recipe, packs, None)
        return EXIT_OK
    verbose = bool(getattr(args, "verbose", False))
    stages = []
    t0 = time.perf_counter()
    _phase(run_dir, "train", "started")
    if _engine(recipe) == "mlx":
        from actuator.actuators.export import inspect_artifact
        from actuator.adapters.mlx import is_peft_adapter_dir, mlx_key_notes, train_to_artifact

        art_p, training = train_to_artifact(recipe, run_dir)
        staged = None if is_peft_adapter_dir(art_p) else inspect_artifact(art_p)
        training = {**training, "mlx_notes": mlx_key_notes(recipe)}
        merge = None
        ctrl_sum = None
        exported = None
        _phase(run_dir, "train", "done")
    else:
        training, staged, merge, ctrl_sum, exported = _run_trl_training_only(recipe, packs, run_dir)
    stages.append(
        StageRecord(
            f"train ({'ml-native control' if ctrl_sum else 'control omitted'})",
            "completed",
            time.perf_counter() - t0 - (exported or 0.0),
            f"{training.get('steps')} steps",
        )
    )
    if exported is not None:
        stages.append(
            StageRecord(
                "scored export (merge, write)" if staged is not None else "adapter for merge",
                "written",
                exported,
                str(staged.path) if staged is not None else str(run_dir / ADAPTER_DIR),
            )
        )
    if verbose:
        for st in stages:
            print(f"{st.name}: {st.detail}")
    (run_dir / TRAINED_FILE).write_text(
        json.dumps(
            {
                "training": training,
                "staged": None if staged is None else staged.as_dict(),
                "merge": merge,
                "stages": [s.as_dict() for s in stages],
                "control_summary": ctrl_sum,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return EXIT_OK


def _run_trl_training_only(
    recipe: ApplianceRecipe, packs: Mapping[str, ProbePack], run_dir: Path | None
) -> tuple[dict[str, Any], Any, dict[str, Any] | None, dict[str, Any] | None, float | None]:
    from actuator.actuators.export import export_backend_native
    from actuator.adapters.trl.appliance import (
        build_trainer,
        discard_scratch,
        gather_adapter,
        gather_sharded,
        launch_read_back,
        merged_dtype,
        probe_score_callback,
        saved_dir,
        train_kwargs,
    )
    from actuator.adapters.trl.methods import drop_page_cache, merge_lora, trained_config
    from actuator.adapters.trl.progress import ProgressCallback
    from actuator.adapters.trl.readback import read_back
    from actuator.control import attach_control

    trainer, tokenizer = build_trainer(recipe, run_dir=run_dir)
    if run_dir is not None:
        trainer.add_callback(ProgressCallback(run_dir / PROGRESS_FILE))
    prof = (
        None
        if (recipe.evaluation is not None and recipe.evaluation.batch_only)
        else recipe.evaluation
    )
    if recipe.probe_scores is not None:
        items = recipe.probe_scores.items or {
            e.probe: range(len(packs[e.probe].prompts))
            for e in recipe.preserve
            if is_pack(e.probe) and e.probe in packs
        }
        if items:
            trainer.add_callback(
                probe_score_callback(
                    trainer,
                    tokenizer,
                    packs,
                    items,
                    every=recipe.probe_scores.every,
                    path=None if run_dir is None else run_dir / PROBE_SCORES_FILE,
                    **({"profile": prof} if prof is not None else {}),
                )
            )
    ctrl_cfg = recipe.control_config()
    control_session = attach_control(trainer, ctrl_cfg, transform_kind=recipe.transform.kind)
    safety_anchor = None
    if ctrl_cfg.enabled and ctrl_cfg.preserve is not None and ctrl_cfg.preserve.safety_anchor:
        from actuator.adapters.trl.appliance import thinking_setting
        from actuator.adapters.trl.circuit_breaker import (
            SafetyAnchorConfig,
            wrap_trainer_safety_anchor,
        )

        safety_anchor = wrap_trainer_safety_anchor(
            trainer,
            tokenizer=getattr(tokenizer, "tokenizer", tokenizer),
            config=SafetyAnchorConfig(
                kl_coef=ctrl_cfg.preserve.kl_coef if ctrl_cfg.preserve.kl_coef > 0.0 else 0.1,
                safety_every_n_steps=ctrl_cfg.preserve.safety_every_n_steps,
                safety_dataset=ctrl_cfg.preserve.safety_dataset,
                direction=ctrl_cfg.preserve.direction,
                seed=recipe.run.seed,
                enable_thinking=bool(thinking_setting(recipe)),
            ),
        )
    try:
        trainer.train(**train_kwargs(recipe))
        training = {**read_back(trainer, recipe.transform.kind), **launch_read_back(trainer)}
        if run_dir is not None:
            _phase(run_dir, "train", "done")
            _phase(run_dir, "save", "started")
        s0 = time.perf_counter()
        staged = None
        merge = None
        model = None
        if trainer.is_fsdp_enabled and recipe.lora is not None:
            gather_adapter(trainer, writer=run_dir is not None)
            if run_dir is not None:
                _keep_adapter(saved_dir(trainer), run_dir / ADAPTER_DIR, tokenizer)
                merge = trained_config(trainer.model)
        elif trainer.is_fsdp_enabled:
            model = gather_sharded(trainer, recipe, writer=run_dir is not None)
        elif run_dir is not None:
            model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
            if recipe.lora is not None:
                save_model_and_tokenizer((model, tokenizer), run_dir / ADAPTER_DIR)
                ad_only = (
                    recipe.eval_mode == "none"
                    and recipe.export_mode == "adapter"
                    and recipe.transform.merge_back is None
                )
                if (
                    not (
                        recipe.quantization is not None
                        or getattr(model, "is_loaded_in_4bit", False)
                    )
                    and not ad_only
                ):
                    if getattr(trainer, "optimizer", None) is not None:
                        trainer.optimizer.state.clear()
                    model = merge_lora(model, merged_dtype(recipe))
                else:
                    merge = trained_config(model)
                    model = None
        if model is not None and run_dir is not None:
            drop_page_cache(recipe.model, recipe.model_args)
            staged = export_backend_native(
                (model, tokenizer),
                run_dir / SCORED_EXPORT,
                exporter=save_model_and_tokenizer,
                hashed=False,
            )
        exported = time.perf_counter() - s0
        if run_dir is not None:
            _phase(run_dir, "save", "done")
    finally:
        discard_scratch(trainer)
    cs = dict(control_session.state_dict()) if control_session.attached else None
    if safety_anchor is not None:
        cs = {**(cs or {}), "safety_anchor": safety_anchor.state_dict()}
    return training, staged, merge, cs, exported


def _writes_the_record(recipe: ApplianceRecipe) -> bool:
    from actuator.adapters.trl.appliance import launch_engine

    engine = launch_engine()
    fsdp = engine in ("FSDP1", "FSDP2")
    if fsdp and recipe.transform.kind == "distill":
        raise FlowError(
            (
                f"`transform.kind: distill` under FSDP is not supported. {HANDLED_LAUNCHES} "
                "Nothing was trained."
            )
        )
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if ws == 1:
        return True
    from actuator.adapters.trl.appliance import launched_processes, rank0_loading

    procs, idx = launched_processes(recipe)
    if procs != ws:
        raise FlowError(
            f"WORLD_SIZE={ws} does not match accelerate's {procs} processes. Nothing was trained."
        )
    if engine == "DEEPSPEED":
        raise FlowError(
            (
                f"DeepSpeed on {procs} processes is not handled by the merge/export path. "
                f"{HANDLED_LAUNCHES} Nothing was trained."
            )
        )
    kind = recipe.transform.kind
    beta = recipe.effective_grpo_beta()
    if (
        rank0_loading()
        and recipe.lora is None
        and (kind in ("dpo", "kto") or (kind == "grpo" and beta > 0.0))
    ):
        raise FlowError(
            (
                f"Full-weight `{kind}` under FSDP rank-0 loading leaves the reference model "
                "uninitialized on non-zero ranks. Use LoRA or DDP. Nothing was trained."
            )
        )
    if fsdp and recipe.probe_scores is not None:
        raise FlowError(
            (
                "Mid-run probe generation (`probe_scores`) under FSDP can hang. Drop "
                "probe_scores or use DDP. Nothing was trained."
            )
        )
    return idx == 0
