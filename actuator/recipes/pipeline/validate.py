"""Step recipe compilation, document validation, and pre-spend refusal checks."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.spec import is_pack
from actuator.probes import load_pack
from actuator.recipes.pipeline._validate_checks import (
    _check_compat_and_refuse,
    _check_group_judge_refusals,
    _check_recipe_compat,
    _compat_advisory_lines,
    _first_row as _first_row,
    _refuse_mismatched_rows,
    _refuse_unmeasurable_checks,
    _refuse_unrun_on_mac,
    _refuse_unrunnable_document,
    coopt_plan_notes as coopt_plan_notes,
    mac_cannot as mac_cannot,
    refuse_incompatible,
    refuse_unscorable_rows,
    unmade_check as unmade_check,
)
from actuator.recipes.pipeline._validate_compile import (
    _compile_pipeline_step_recipe,
    _step_uses_acl_filter_placeholder,
    _step_uses_company_brain_placeholder,
    _step_uses_company_brain_skills_placeholder,
    _step_uses_task_synth_placeholder,
    _validate_task_synth_placeholders,
)
from actuator.recipes.pipeline.types import (
    EXAMPLE,
    ValidationReport,
    _engine,
    local_dataset_path,
)
from actuator.recipes.schema import ApplianceRecipe, hub_source, resolve_distill_teacher
from actuator.recipes.stages import (
    TRAINING_RECIPE_KINDS,
    CompatReport,
    PipelineRecipe,
    StageArtifactRef,
    StepSpec,
    parse_step_input_ref,
)


def validate_document(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    processes: int | None = None,
    has_reflection_lm: bool = False,
    export_mode: str | None = None,
) -> tuple[ApplianceRecipe | PipelineRecipe, ValidationReport]:
    """Validate *recipe* before spending compute. Returns ``(recipe, ValidationReport)``."""
    from actuator.recipes.pipeline.eval_prep import plan_held_out

    if isinstance(recipe, PipelineRecipe):
        group_warnings, compat_report, _ = _refuse_before_spending_with_compat(
            recipe,
            processes=processes,
            has_reflection_lm=has_reflection_lm,
            export_mode=export_mode,
        )
        warnings = list(dict.fromkeys([*group_warnings, *_compat_advisory_lines(compat_report)]))
        return recipe, ValidationReport(ok=True, warnings=tuple(warnings))
    if recipe.transform.dataset is not None:
        local_dataset_path(recipe.transform.dataset)
    recipe_compat_warnings, compat_report, rl_compat_report = _refuse_before_spending_with_compat(
        recipe, processes=processes, has_reflection_lm=has_reflection_lm, export_mode=export_mode
    )
    plan_held_out(recipe, read_hub=False)
    for name in dict.fromkeys(recipe.probes):
        if is_pack(name):
            load_pack(name)
    rl_notes = rl_compat_report.notes() if rl_compat_report is not None else ()
    warnings = list(dict.fromkeys([*rl_notes, *recipe_compat_warnings]))
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import mlx_key_notes

        warnings.extend(mlx_key_notes(recipe))
    warnings.extend(w for w in _compat_advisory_lines(compat_report) if w not in warnings)
    return recipe, ValidationReport(
        ok=True,
        warnings=tuple(warnings),
        compatibility=rl_compat_report.to_dict() if rl_compat_report is not None else None,
    )


def refuse_before_spending(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    processes: int | None = None,
    has_reflection_lm: bool = False,
    harness_versions: Mapping[str, str] | None = None,
    export_mode: str | None = None,
) -> None:
    """Check every refusal knowable from *recipe* and local inputs before loading models."""
    _refuse_before_spending_with_compat(
        recipe,
        processes=processes,
        has_reflection_lm=has_reflection_lm,
        harness_versions=harness_versions,
        export_mode=export_mode,
    )


def _validate_local_mlx_harness_step_config(
    pipeline: PipelineRecipe, step: StepSpec, *, model_override: str | None = None
) -> None:
    from actuator.adapters.mlx.harness_rl import MLXHarnessRLConfig

    body = dict(step.recipe or {})
    lora = dict(body.get("lora") or {})
    tr = dict(body.get("training") or {})
    ta = dict(body.get("trainer_args") or {})
    tf = dict(body.get("transform") or {})
    eff_model = str(
        model_override or step.config.get("model") or body.get("model") or pipeline.model or ""
    ).strip()
    if not eff_model:
        raise ActuatorRefusal(
            f"Step {step.id!r} (harness_adapter, engine=mlx) requires a model.", code="refused"
        )
    raw_quant = (
        step.config.get("quantization")
        if step.config.get("quantization") is not None
        else body.get("quantization")
    )
    raw_effort = step.config.get("reasoning_effort")
    if raw_effort is None and isinstance(tr.get("enable_thinking"), bool):
        raw_effort = "on" if tr["enable_thinking"] else "off"
    tok_mode: Any = (
        "dr_grpo"
        if str(
            step.config.get("token_weight_mode") or tf.get("token_weight_mode") or "uniform"
        ).strip()
        == "dr_grpo"
        else "uniform"
    )
    try:
        MLXHarnessRLConfig(
            model=eff_model,
            lora_rank=int(step.config.get("lora_rank", lora.get("r", 16))),
            lora_alpha=float(step.config.get("lora_alpha", lora.get("alpha", 32.0))),
            lora_layers=int(step.config.get("lora_layers", 16)),
            learning_rate=float(step.config.get("learning_rate", tr.get("learning_rate", 1e-5))),
            group_size=int(
                step.config.get(
                    "group_size", step.config.get("num_generations", ta.get("num_generations", 4))
                )
            ),
            kl_beta=float(step.config.get("kl_beta", tr.get("beta", 0.04))),
            clip_eps=float(step.config.get("clip_eps", 0.2)),
            logprob_chunk_size=int(step.config.get("logprob_chunk_size", 128)),
            token_weight_mode=tok_mode,
            efficiency_weight=float(
                step.config.get("efficiency_weight", tf.get("efficiency_weight", 0.0))
            ),
            efficiency_budget_calls=int(step.config.get("efficiency_budget_calls", 30)),
            max_seq_len=int(step.config.get("max_seq_len", tr.get("max_length", 4096))),
            max_grad_norm=float(step.config.get("max_grad_norm", 1.0)),
            seed=int(step.config.get("seed", pipeline.run.seed)),
            reasoning_effort=raw_effort,
            quantization=str(raw_quant) if raw_quant is not None else None,
        )
    except ValueError as exc:
        raise ActuatorRefusal(
            f"Step {step.id!r} (harness_adapter, engine=mlx): {exc} Nothing was run.",
            code="refused",
        ) from None
    env_spec = str(step.config.get("environment") or tf.get("environment") or "").strip()
    if env_spec.startswith("env:"):
        from actuator.probes.envs import load_environment

        try:
            load_environment(env_spec)
        except (ActuatorRefusal, KeyError, ValueError, ImportError) as exc:
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} (harness_adapter, engine=mlx): unknown local "
                    f"environment {env_spec!r} ({exc}). Nothing was run."
                ),
                code="refused",
            ) from None


def _preflight_pipeline_steps(
    recipe: PipelineRecipe,
    *,
    processes: int | None,
    has_reflection_lm: bool,
    export_mode: str | None,
) -> tuple[list[str], CompatReport, Any]:
    from actuator.recipes.compat import compile_abliterate_surgery_settings
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.pipeline.receipts import _refuse_unpinned_harnesses
    from actuator.recipes.stages import is_local_mlx_harness_step

    if recipe.model is not None:
        hub_source(recipe.model)
    hw_ref = hardware_recipe_refusal(recipe)
    if hw_ref is not None:
        raise hw_ref
    enabled = list(recipe.enabled_steps())
    _refuse_unpinned_harnesses(recipe, enabled)
    group_warnings = _check_group_judge_refusals(recipe)
    _validate_task_synth_placeholders(recipe)
    compat_report = _check_compat_and_refuse(
        recipe, has_reflection_lm=has_reflection_lm, export_mode=export_mode
    )
    parent_out = Path(recipe.report)
    known_ids = {s.id for s in enabled}
    step_models: dict[str, str] = {}
    latest_16bit: str | None = recipe.model
    seen = {"ts": False, "af": False, "cb": False}

    for step in enabled:
        pf_m = _pf_resolve_model(step, known_ids, step_models, latest_16bit, recipe.model)
        pf_d = _pf_resolve_dataset(step, known_ids)
        eff_m = str(
            pf_m
            or step.config.get("model")
            or ((step.recipe or {}).get("model") if isinstance(step.recipe, Mapping) else None)
            or latest_16bit
            or recipe.model
            or ""
        ).strip()
        if eff_m:
            step_models[step.id] = eff_m
        if step.kind == "task_synth":
            seen["ts"] = True
            continue
        if step.kind == "acl_filter":
            seen["af"] = True
            raw_ds = str(step.config.get("dataset") or "").strip()
            if raw_ds.startswith(EXAMPLE):
                local_dataset_path(raw_ds)
            continue
        if step.kind == "company_brain":
            seen["cb"] = True
            continue
        if step.kind in ("merge_base", "convert", "rotate", "prune_moe", "mergekit"):
            if eff_m:
                latest_16bit = eff_m
            continue
        latest_16bit = _preflight_compile_step(
            recipe,
            step,
            parent_out=parent_out,
            seen=seen,
            pf_m=pf_m,
            pf_d=pf_d,
            latest_16bit=latest_16bit,
            processes=processes,
            has_reflection_lm=has_reflection_lm,
            is_local_mlx_fn=is_local_mlx_harness_step,
            compile_ablit_fn=compile_abliterate_surgery_settings,
        )
    return group_warnings, compat_report, None


def _pf_resolve_model(
    step: StepSpec,
    known_ids: set[str],
    step_models: Mapping[str, str],
    latest_16bit: str | None,
    pipe_model: str | None,
) -> str | None:
    for in_k, ref in step.inputs.items():
        parsed = parse_step_input_ref(ref, known_step_ids=known_ids)
        if parsed is None:
            continue
        kn = str(in_k).strip().lower().replace("-", "_")
        if parsed[0] == "path" and kn in ("model", "merged"):
            return str(parsed[1])
        if parsed[0] == "step" and (
            kn in ("model", "merged")
            or str(parsed[2] or "").strip().lower().replace("-", "_") == "merged"
        ):
            return step_models.get(parsed[1]) or latest_16bit or pipe_model
    rec_m = step.recipe.get("model") if isinstance(step.recipe, Mapping) else None
    if (isinstance(step.config.get("model"), str) and step.config["model"].strip()) or (
        isinstance(rec_m, str) and rec_m.strip()
    ):
        return None
    if latest_16bit and (latest_16bit != pipe_model or not pipe_model):
        return latest_16bit
    return None


def _pf_resolve_dataset(step: StepSpec, known_ids: set[str]) -> str | None:
    for in_k, ref in step.inputs.items():
        parsed = parse_step_input_ref(ref, known_step_ids=known_ids)
        if parsed is None:
            continue
        kn = str(in_k).strip().lower().replace("-", "_")
        an = str(parsed[2] or "").strip().lower().replace("-", "_") if parsed[0] == "step" else ""
        if kn in ("dataset", "data") or an in (
            "acl_filtered_dataset",
            "company_brain_dataset",
            "synthesized_tasks",
        ):
            if parsed[0] == "path":
                return str(parsed[1])
            return {
                "acl_filtered_dataset": "local:__acl_filter__",
                "company_brain_dataset": "local:__company_brain__",
                "synthesized_tasks": "local:__task_synth__",
            }.get(an, "local:__acl_filter__")
    return None


def _preflight_compile_step(
    recipe: PipelineRecipe,
    step: StepSpec,
    *,
    parent_out: Path,
    seen: Mapping[str, bool],
    pf_m: str | None,
    pf_d: str | None,
    latest_16bit: str | None,
    processes: int | None,
    has_reflection_lm: bool,
    **helpers: Any,
) -> str | None:
    compile_kw = {
        "parent_out": parent_out,
        "model_override": pf_m,
        "dataset_override": pf_d,
        "synthesized_tasks_dir": Path("__task_synth__")
        if (seen["ts"] and _step_uses_task_synth_placeholder(step))
        else None,
        "acl_filtered_path": Path("__acl_filter__")
        if (seen["af"] and _step_uses_acl_filter_placeholder(step))
        else None,
        "company_brain_dataset_path": Path("__company_brain__")
        if (seen["cb"] and _step_uses_company_brain_placeholder(step))
        else None,
        "company_brain_skill_cards_dir": Path("__company_brain_skills__")
        if (seen["cb"] and _step_uses_company_brain_skills_placeholder(step))
        else None,
    }
    has_body = bool(step.recipe) and (step.kind in TRAINING_RECIPE_KINDS or step.kind == "coopt")
    is_bare_special = not step.recipe and step.kind in (
        "abliterate",
        "cartridge",
        "decision",
        "router",
        "reward_head",
        "qat",
        "circuit_breaker",
    )
    is_bare_va = (
        not step.recipe
        and step.config.get("vocab_adapt") is not None
        and (step.kind in TRAINING_RECIPE_KINDS or step.kind in ("coopt", "trace_sft"))
    )
    if has_body or is_bare_special or is_bare_va:
        is_mlx = (
            has_body
            and step.kind == "harness_adapter"
            and helpers["is_local_mlx_fn"](step, top_harness=recipe.harness)
        )
        if is_mlx:
            _validate_local_mlx_harness_step_config(recipe, step, model_override=pf_m)
        step_rec = _compile_pipeline_step_recipe(recipe, step, **compile_kw)
        if is_mlx:
            step_rec = step_rec.model_copy(
                update={
                    "transform": step_rec.transform.model_copy(
                        update={"harness": None, "harnesses": ()}
                    )
                }
            )
        if step.kind == "abliterate":
            _refuse_before_spending_with_compat(
                step_rec,
                processes=processes,
                has_reflection_lm=has_reflection_lm,
                harness_versions=recipe.harness_versions,
                _allow_pipeline_abliterate=True,
            )
            if (
                helpers["compile_ablit_fn"](step.id, step.config, step.recipe)["output"]
                != "adapter"
            ):
                return step_rec.model
            return latest_16bit
        refuse_before_spending(
            step_rec,
            processes=processes,
            has_reflection_lm=has_reflection_lm,
            harness_versions=recipe.harness_versions,
            export_mode=step_rec.export_mode if is_bare_va else None,
        )
        if step_rec.export_mode == "merged" or step_rec.lora is None:
            return step_rec.model
        return latest_16bit
    if step.kind == "trace_sft" and step.recipe:
        has_tr = any(
            isinstance(r, StageArtifactRef) and r.artifact == "traces" for r in step.inputs.values()
        ) or bool(step.config.get("traces") or step.config.get("source"))
        bc = dict(step.recipe)
        tr = dict(bc.get("transform") or {})
        tr.setdefault("kind", "sft")
        if has_tr and not tr.get("dataset"):
            tr["dataset"] = "upstream-traces"
        bc["transform"] = tr
        step_rec = _compile_pipeline_step_recipe(
            recipe,
            step.model_copy(update={"recipe": bc}),
            parent_out=parent_out,
            model_override=pf_m,
        )
        refuse_before_spending(
            step_rec,
            processes=processes,
            has_reflection_lm=has_reflection_lm,
            harness_versions=recipe.harness_versions,
        )
    return latest_16bit


def _refuse_before_spending_with_compat(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    processes: int | None = None,
    has_reflection_lm: bool = False,
    harness_versions: Mapping[str, str] | None = None,
    export_mode: str | None = None,
    _allow_pipeline_abliterate: bool = False,
) -> tuple[list[str], CompatReport, Any]:
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.pipeline.vllm_client import harness_runnable_refusal
    from actuator.recipes.stages import agent_tasks_refusal

    if not isinstance(recipe, (ApplianceRecipe, PipelineRecipe)) and hasattr(recipe, "recipe"):
        recipe = recipe.recipe
    plat_ref = agent_tasks_refusal(recipe)
    if plat_ref is not None:
        raise plat_ref
    if isinstance(recipe, PipelineRecipe):
        return _preflight_pipeline_steps(
            recipe,
            processes=processes,
            has_reflection_lm=has_reflection_lm,
            export_mode=export_mode,
        )
    for name in (
        recipe.model,
        recipe.tokenizer,
        recipe.trainer_settings.chat_template,
        resolve_distill_teacher(recipe.transform.teacher_model, recipe.model),
        *((recipe.transform.teacher_models or {}).values()),
    ):
        if name is not None:
            hub_source(name)
    _refuse_unmeasurable_checks(recipe)
    _refuse_unrunnable_document(
        recipe, processes, _allow_pipeline_abliterate=_allow_pipeline_abliterate
    )
    rl_report = refuse_incompatible(recipe, processes=processes)
    for h_name in dict.fromkeys(
        (
            *((recipe.transform.harness,) if recipe.transform.harness else ()),
            *recipe.transform.harnesses,
        )
    ):
        reason = harness_runnable_refusal(str(h_name), (harness_versions or {}).get(str(h_name)))
        if (reason) is not None:
            raise ActuatorRefusal(
                f"{reason} Nothing was run.", code="refused", facts={"harness": str(h_name)}
            )
    hw_ref = hardware_recipe_refusal(recipe)
    if hw_ref is not None:
        raise hw_ref
    _refuse_unrun_on_mac(recipe)
    rec_warnings = _check_recipe_compat(recipe)
    rec_warnings.extend(_check_group_judge_refusals(recipe))
    compat_report = _check_compat_and_refuse(recipe, has_reflection_lm=has_reflection_lm)
    tf = recipe.transform
    path = None
    if tf.dataset is not None and tf.dataset not in (
        "local:__task_synth__",
        "local:__acl_filter__",
        "local:__company_brain__",
    ):
        path = local_dataset_path(tf.dataset)
        if path is not None and path.is_file():
            _refuse_mismatched_rows(path, tf.dataset, tf.kind)
    refuse_unscorable_rows(recipe, path)
    ctrl = recipe.control_config()
    if (
        ctrl.enabled
        and ctrl.preserve is not None
        and ctrl.preserve.replay_ratio > 0.0
        and ctrl.preserve.replay_dataset
    ):
        local_dataset_path(ctrl.preserve.replay_dataset)
    return rec_warnings, compat_report, rl_report
