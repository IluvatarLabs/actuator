"""Top-level multi-step pipeline and harness compatibility evaluator."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.recipes.compat._pipeline_eval_acl import (
    _check_company_brain_step,
    _check_step_acl_flow,
    _init_pipeline_acl_and_qualify,
)
from actuator.recipes.compat._pipeline_eval_steps import (
    _check_composition_and_cartridge_rules,
    _check_harness_and_coopt_rules,
    _check_surgery_rotate_vlm,
)
from actuator.recipes.compat._pipeline_promoted import (
    _check_chunked_kl_fallback,
    _check_hardware_kernels,
    _check_harness_task_sets,
    _check_promoted_stage_contracts,
    _check_shared_backbone_and_init_adapter,
    _check_sub4bit_qat_and_ptq,
)
from actuator.recipes.compat._rules_train_shared import DistillRulesInput, collect_distill_hits
from actuator.recipes.compat._rules_vllm_optim import hits_to_harness_findings
from actuator.recipes.compat.rules_compose import _dedupe_findings
from actuator.recipes.compat.rules_pipeline import (
    _ACL_FILTER_PLACEHOLDER,
    _COMPANY_BRAIN_PLACEHOLDER,
    _OFFLINE_TRANSFORMS,
    _ON_POLICY_DISTILL_KINDS,
    _TASK_SYNTH_PLACEHOLDER,
    _VERIFICATION_KINDS,
    _VERIFIER_PREP_KINDS,
    _WARM_START_KINDS,
    _add_hf,
    _check_canonical_ordering,
    _check_step_input_declarations,
    _effective_step_acl,
    _extract_group_judge_model,
    _extract_verdict_judges,
    _has_verifiable_reward_in_step,
    _hf,
    _normalize_recipe,
    _pipeline_has_deterministic_verifier,
    _PipelineView,
    _step_harnesses,
    _step_model,
    _step_uses_company_brain_skills_placeholder,
    _step_uses_placeholder,
    _StepView,
)
from actuator.recipes.compat.traits import (
    _as_float,
    _as_int,
    _as_mapping,
    _model_family,
    _ModelTraits,
    _normalize_hardware,
    _normalize_model_traits,
)
from actuator.recipes.contracts import HarnessCompatFinding, HarnessCompatReport
from actuator.recipes.stages import (
    ALLOWED_STEP_CONFIG_KEYS,
    UNSHIPPED_BLOCK_KINDS,
    validate_acl_scope,
    validate_step_config,
)


def check_compatibility(
    recipe: Any,
    *,
    hardware: Any = None,
    model_traits: Any = None,
    strict_unshipped: bool = True,
    has_reflection_lm: bool = False,
    check_task_sets: bool = False,
    export_mode: str | None = None,
) -> HarnessCompatReport:
    """Validate cross-block compatibility, canonical ordering, hardware, traits, and ACLs."""
    pipeline = _normalize_recipe(recipe)
    hw = _normalize_hardware(hardware)
    findings: list[HarnessCompatFinding] = []
    enabled = tuple(s for s in pipeline.steps if s.enabled)
    if not enabled:
        return HarnessCompatReport(
            findings=(
                _hf(
                    "incompatible",
                    "empty_pipeline",
                    "pipeline",
                    "steps",
                    "Recipe has no enabled steps to execute.",
                    remedy="Enable at least one step in the pipeline.",
                ),
            )
        )
    _check_pipeline_preamble(
        pipeline, enabled, strict_unshipped, export_mode, model_traits, check_task_sets, findings
    )
    acl_state = _init_pipeline_acl_and_qualify(pipeline, enabled, findings)
    verdict_judges = _extract_verdict_judges(enabled, pipeline)
    enabled_kinds = {s.kind for s in enabled}
    pctx = {
        "enabled": enabled,
        "pipeline": pipeline,
        "hw": hw,
        "model_traits": model_traits,
        "has_reflection_lm": has_reflection_lm,
        "acl_state": acl_state,
        "verdict_judges": verdict_judges,
        "enabled_kinds": enabled_kinds,
    }
    for idx, step in enumerate(enabled):
        _check_one_step(idx, step, pctx, findings)
    _check_sub4bit_qat_and_ptq(enabled, pipeline, findings)
    if all(s.kind in _VERIFICATION_KINDS for s in enabled) and not any(
        f.level == "incompatible" for f in findings
    ):
        _add_hf(
            findings,
            "compatible",
            "standalone_eval_compatible",
            enabled[0].kind,
            "external_checkpoint",
            "Standalone verification runs directly on any local or Hugging Face checkpoint.",
            stage_ids=tuple(s.step_id for s in enabled),
            spec_label="Compatible (Standalone)",
        )
    if not findings:
        _add_hf(
            findings,
            "compatible",
            "recipe_compatible",
            enabled[0].kind or "recipe",
            enabled[-1].kind or "recipe",
            "All enabled blocks passed compatibility, ordering, and ACL checks.",
        )
    return HarnessCompatReport(findings=_dedupe_findings(findings))


def _check_pipeline_preamble(
    pipeline: _PipelineView,
    enabled: Sequence[_StepView],
    strict_unshipped: bool,
    export_mode: str | None,
    model_traits: Any,
    check_task_sets: bool,
    findings: list[HarnessCompatFinding],
) -> None:
    if pipeline.acl_scope is not None:
        try:
            validate_acl_scope(pipeline.acl_scope)
        except ValueError as exc:
            _add_hf(
                findings,
                "incompatible",
                "invalid_acl_scope",
                "pipeline",
                "acl_scope",
                str(exc),
                remedy="Use 'public', 'org', 'tenant:<id>', or 'group:<id>'.",
            )
    if export_mode is not None and str(export_mode).strip():
        from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

        eff = str(export_mode).strip().lower()
        sp_steps = [s for s in enabled if s.kind in ("cartridge", "soft_prompt_compose")]
        if sp_steps and unsupported_cartridge_export_targets(eff):
            _add_hf(
                findings,
                "incompatible",
                "cartridge_unsupported_target",
                "cartridge_bundle",
                f"export:{eff}",
                f"Export target {eff!r} is unsupported for soft-prompt cartridge pipelines.",
                remedy=(
                    "Omit `--export` (or use `bundle`) and load via `actuator.load_cartridge(...)`."
                ),
                stage_ids=tuple(s.step_id for s in sp_steps),
            )
        elif pipeline.is_multi_step and not sp_steps:
            _add_hf(
                findings,
                "incompatible",
                "pipeline_export_flag_unsupported",
                "pipeline",
                f"export:{eff}",
                (
                    f"Top-level `--export {eff}` is not supported on multi-step `steps:` "
                    "pipelines; declare an explicit `export` step."
                ),
                remedy="Remove `--export` and configure an `export` step.",
            )
    if strict_unshipped:
        for s in enabled:
            if s.kind in UNSHIPPED_BLOCK_KINDS:
                lbl, alt = UNSHIPPED_BLOCK_KINDS[s.kind]
                msg = (
                    (
                        f"Block {s.kind!r} (step {s.step_id!r}) is not yet supported inside "
                        "`steps:` pipelines."
                    )
                    if lbl == "stages_or_cli"
                    else (
                        f"Block {s.kind!r} (step {s.step_id!r}) is planned for an {lbl} and "
                        "is not available in the current release."
                    )
                )
                _add_hf(
                    findings,
                    "incompatible",
                    "stage_not_available",
                    s.kind,
                    "runtime",
                    msg,
                    remedy=alt,
                    stage_ids=(s.step_id,),
                )
    if pipeline.is_multi_step or len(enabled) > 1:
        _check_canonical_ordering(enabled, findings, pipeline_model=pipeline.model)
    if pipeline.is_multi_step:
        _check_step_input_declarations(enabled, findings, pipeline=pipeline)
        _check_promoted_stage_contracts(enabled, pipeline, model_traits, findings)
    seen_ts = False
    seen_af = False
    seen_cb = False
    for s in enabled:
        if s.kind == "task_synth":
            seen_ts = True
        if _step_uses_placeholder(s, _TASK_SYNTH_PLACEHOLDER) and not seen_ts:
            _add_hf(
                findings,
                "incompatible",
                "task_synth_order",
                s.kind or "step",
                "task_synth",
                (
                    f"Step {s.step_id!r} ({s.kind}) references '$task_synth', requiring an "
                    "earlier enabled task_synth step."
                ),
                remedy="Add an enabled task_synth step before this step.",
                stage_ids=(s.step_id,),
            )
        if _step_uses_placeholder(s, _ACL_FILTER_PLACEHOLDER) and not seen_af:
            _add_hf(
                findings,
                "incompatible",
                "acl_filter_order",
                s.kind or "step",
                "acl_filter",
                (
                    f"Step {s.step_id!r} ({s.kind}) references '$acl_filter', requiring an "
                    "earlier enabled acl_filter step."
                ),
                remedy="Add an enabled acl_filter step before this step.",
                stage_ids=(s.step_id,),
            )
        if _step_uses_placeholder(s, _COMPANY_BRAIN_PLACEHOLDER) and not seen_cb:
            _add_hf(
                findings,
                "incompatible",
                "company_brain_order",
                s.kind or "step",
                "company_brain",
                (
                    f"Step {s.step_id!r} ({s.kind}) references '$company_brain', requiring an "
                    "earlier enabled company_brain step."
                ),
                remedy="Add an enabled company_brain step before this step.",
                stage_ids=(s.step_id,),
            )
        if _step_uses_company_brain_skills_placeholder(s) and not seen_cb:
            _add_hf(
                findings,
                "incompatible",
                "company_brain_skills_order",
                s.kind or "step",
                "company_brain",
                (
                    f"Step {s.step_id!r} ({s.kind}) requires '$company_brain_skills' from an "
                    "earlier enabled company_brain step."
                ),
                remedy="Add an enabled company_brain step (mode: brightendata) before this step.",
                stage_ids=(s.step_id,),
            )
        if s.kind == "acl_filter":
            seen_af = True
        if s.kind == "company_brain":
            seen_cb = True
    if check_task_sets:
        _check_harness_task_sets(enabled, pipeline, findings)


def _check_one_step(
    idx: int, step: _StepView, pctx: Mapping[str, Any], findings: list[HarnessCompatFinding]
) -> None:
    enabled = pctx["enabled"]
    pipeline = pctx["pipeline"]
    hw = pctx["hw"]
    model_traits = pctx["model_traits"]
    has_reflection_lm = pctx["has_reflection_lm"]
    acl_state = pctx["acl_state"]
    enabled_kinds = pctx["enabled_kinds"]
    if (pipeline.is_multi_step) and (step.config):
        unk = validate_step_config(step.kind, step.config)
        if unk:
            _add_hf(
                findings,
                "incompatible",
                "unknown_step_config_key",
                step.kind or "step",
                "config",
                (
                    f"Step {step.step_id!r} ({step.kind}) contains unrecognized config key(s): "
                    f"{', '.join(unk)}."
                ),
                remedy=(
                    f"Accepted keys for {step.kind!r}: "
                    f"{', '.join(sorted(ALLOWED_STEP_CONFIG_KEYS.get(step.kind, ())))}."
                ),
                stage_ids=(step.step_id,),
            )
    if step.kind in ("company_brain", "acl_filter"):
        _check_company_brain_step(step, findings)
    if (
        step.kind in ("harness_refine", "coopt")
        and not has_reflection_lm
        and not str(
            step.config.get("reflection_model")
            or pipeline.root_doc.get("reflection_model")
            or os.environ.get("ACTUATOR_REFLECTION_MODEL")
            or ""
        ).strip()
    ):
        _add_hf(
            findings,
            "incompatible",
            "reflection_model_required",
            step.kind,
            "reflection_model",
            (
                f"Step {step.step_id!r} ({step.kind}) requires a reflection model and none is "
                "configured."
            ),
            remedy="Set config.reflection_model, --reflection-model, or ACTUATOR_REFLECTION_MODEL.",
            stage_ids=(step.step_id,),
        )
    tr = _as_mapping(step.recipe_body.get("training"))
    s_model = _step_model(step, pipeline)
    en_think = tr.get("enable_thinking") if isinstance(tr.get("enable_thinking"), bool) else None
    traits = _normalize_model_traits(model_traits, s_model, enable_thinking=en_think)
    prior = enabled[:idx]
    _check_harness_and_coopt_rules(step, prior, pipeline, acl_state, enabled_kinds, findings)
    _check_composition_and_cartridge_rules(step, idx, enabled, pipeline, findings)
    _check_step_acl_flow(step, prior, pipeline, s_model, acl_state, findings)
    _check_verifier_judge_and_distill(step, prior, pctx, traits, s_model, findings)
    _check_hardware_kernels(step, pipeline, hw, findings)
    _check_surgery_rotate_vlm(step, idx, enabled, pipeline, traits, findings)
    _check_chunked_kl_fallback(step, pipeline, hw, findings)
    _check_shared_backbone_and_init_adapter(step, pipeline, findings)


def _check_verifier_and_judge(
    step: _StepView,
    prior: Sequence[_StepView],
    pctx: Mapping[str, Any],
    traits: _ModelTraits,
    s_model: str | None,
    findings: list[HarnessCompatFinding],
) -> None:
    enabled = pctx["enabled"]
    pipeline = pctx["pipeline"]
    acl_state = pctx["acl_state"]
    verdict_judges = pctx["verdict_judges"]
    enabled_kinds = pctx["enabled_kinds"]
    if (
        step.kind in _VERIFIER_PREP_KINDS
        and not _has_verifiable_reward_in_step(step, pipeline)
        and not any(
            _has_verifiable_reward_in_step(o, pipeline)
            for o in enabled
            if o.step_id != step.step_id and o.kind not in _OFFLINE_TRANSFORMS
        )
    ):
        _add_hf(
            findings,
            "incompatible",
            "verifier_step_without_verifiable_reward",
            step.kind,
            "dataset",
            f"{step.kind} (step {step.step_id!r}) requires a verifiable reward or environment.",
            remedy=f"Supply harbor:/vf:/env: or a reward verifier, or remove {step.kind}.",
            stage_ids=(step.step_id,),
        )
    tj = _extract_group_judge_model(step, pipeline)
    if tj is not None or step.kind == "judge_group":
        if tj is not None:
            tn, tfam = _model_family(tj)
            if s_model:
                pn, pfam = _model_family(s_model)
                if tn == pn or (tfam and tfam == pfam):
                    _add_hf(
                        findings,
                        "incompatible",
                        "judge_group_same_family_as_policy",
                        "judge_group",
                        "policy_model",
                        (
                            f"Training group judge {tj!r} shares model family {tfam!r} with "
                            f"policy model {s_model!r}."
                        ),
                        remedy="Select a group judge from a different model family.",
                        stage_ids=(step.step_id,),
                    )
            for vsid, vj in verdict_judges:
                vn, vfam = _model_family(vj)
                if tn == vn or (tfam and tfam == vfam):
                    _add_hf(
                        findings,
                        "incompatible",
                        "judge_group_same_family_as_verdict",
                        "judge_group",
                        "eval_harness",
                        (
                            f"Training group judge {tj!r} shares model family {tfam!r} with "
                            f"Verdict judge {vj!r}."
                        ),
                        remedy=(
                            "Use a deterministic verifier or a Verdict judge from a "
                            "different model family."
                        ),
                        stage_ids=(step.step_id, vsid) if vsid != step.step_id else (step.step_id,),
                    )
        if _pipeline_has_deterministic_verifier(step, enabled, pipeline):
            _add_hf(
                findings,
                "degraded",
                "judge_group_with_deterministic_verifier",
                "judge_group",
                "deterministic_verifier",
                (
                    "judge:group: relative LLM judging is configured alongside an existing "
                    "deterministic verifier."
                ),
                remedy="Use the deterministic verifier directly for training rewards.",
                stage_ids=(step.step_id,),
                overridable=True,
                spec_label="Degraded (Caveat)",
            )
    if step.kind == "trace_sft":
        ev_p = [s for s in prior if s.kind in ("harness_refine", "coopt")]
        if (
            ev_p
            or step.config.get("after_harness_refine") is True
            or step.config.get("evolved_harness") is True
        ):
            _add_hf(
                findings,
                "degraded",
                "trace_sft_after_harness_refine",
                "trace_sft",
                ev_p[-1].kind if ev_p else "harness_refine",
                (
                    "Full-trajectory imitation (trace_sft) placed after "
                    f"{ev_p[-1].kind if ev_p else 'harness_refine'} frequently regresses."
                ),
                remedy="Use localized trace_repair or on-policy grpo / harness_adapter.",
                stage_ids=(ev_p[-1].step_id, step.step_id) if ev_p else (step.step_id,),
                overridable=True,
                spec_label="Degraded (Caveat)",
            )
    if step.kind in ("grpo", "harness_adapter"):
        pr = next(
            (
                v
                for raw in (
                    step.config.get("base_pass_rate"),
                    step.config.get("qualify_pass_rate"),
                    step.recipe_body.get("base_pass_rate"),
                    acl_state["qual_pr"],
                    traits.base_pass_rate,
                )
                if (v := _as_float(raw)) is not None
            ),
            None,
        )
        has_ws = bool(
            ({s.kind for s in prior} & _WARM_START_KINDS)
            or step.config.get("warm_start") is True
            or step.config.get("warm_started") is True
            or step.config.get("init_adapter")
            or step.recipe_body.get("warm_start") is True
        )
        if pr is not None and pr < 0.10 and not has_ws:
            ev_on = (
                bool(enabled_kinds & {"harness_refine", "coopt"})
                or step.config.get("evolved_harness") is True
            )
            _add_hf(
                findings,
                "degraded",
                "grpo_low_base_pass_rate",
                step.kind,
                "qualify",
                f"Base pass rate is {pr:.1%} (< 10%) on {step.kind} without a warm-start.",
                remedy="Warm-start with trace_repair before RL."
                if ev_on
                else "Add a short trace warm-start before RL.",
                stage_ids=(step.step_id,),
                overridable=True,
                spec_label="Degraded (Caveat)",
            )


def _check_step_distill(
    step: _StepView,
    pipeline: _PipelineView,
    traits: _ModelTraits,
    findings: list[HarnessCompatFinding],
) -> None:
    body = step.recipe_body
    tf = _as_mapping(step.recipe_body.get("transform"))
    tr = _as_mapping(step.recipe_body.get("training"))
    ta = _as_mapping(step.recipe_body.get("trainer_args"))
    on_pol = bool(tr.get("distill_on_policy") or step.config.get("distill_on_policy"))
    raw_uni = (
        step.config.get("uni_mopd_init_adapters")
        if step.config.get("uni_mopd_init_adapters") is not None
        else tf.get("uni_mopd_init_adapters")
    )
    uni = (
        tuple(raw_uni)
        if isinstance(raw_uni, (list, tuple))
        else ((raw_uni,) if isinstance(raw_uni, str) and raw_uni.strip() else ())
    )
    def_tmk = "base" if (step.kind == "sdft" and pipeline.is_multi_step) else "ema"
    distill_inp = DistillRulesInput(
        kind=step.kind,
        on_policy_flag=on_pol,
        engine=str(tr.get("engine") or step.config.get("engine") or "").strip().lower(),
        quantization=body.get("quantization") or step.config.get("quantization"),
        use_vllm=tr["use_vllm"] if "use_vllm" in tr else step.config.get("use_vllm"),
        vllm_mode=str(tr.get("vllm_mode") or step.config.get("vllm_mode") or "").strip().lower(),
        use_liger_kernel=bool(
            tr.get("use_liger_kernel")
            or ta.get("use_liger_kernel")
            or step.config.get("use_liger_kernel")
        ),
        max_staleness=ta["max_staleness"]
        if "max_staleness" in ta
        else step.config.get("max_staleness"),
        ext_student_url=str(
            ta.get("vllm_server_base_url") or step.config.get("vllm_server_base_url") or ""
        ).strip(),
        has_teacher_urls=bool(
            tf.get("teacher_server_urls") or step.config.get("teacher_server_urls")
        ),
        has_managed_teachers=bool(
            tf.get("teacher_models")
            or tf.get("teacher_model")
            or step.config.get("teacher_models")
            or step.config.get("teacher_model")
        ),
        beta=_as_float(
            next(
                (
                    v
                    for v in (tr.get("beta"), ta.get("beta"), step.config.get("beta"))
                    if v is not None
                ),
                None,
            )
        ),
        teacher_top_k=_as_int(
            ta["teacher_top_k"]
            if ta.get("teacher_top_k") is not None
            else step.config.get("teacher_top_k")
        ),
        has_reward=bool(step.config.get("reward") or tf.get("reward")),
        has_env=bool(step.config.get("environment") or tf.get("environment")),
        include_environment_feedback=bool(
            step.config.get("include_environment_feedback")
            or ta.get("include_environment_feedback")
        ),
        distillation_weight=_as_float(
            step.config["distillation_weight"]
            if step.config.get("distillation_weight") is not None
            else ta.get("distillation_weight")
        ),
        has_harness=bool(_step_harnesses(step, pipeline)),
        distillation_mode=step.config.get("distillation_mode") or ta.get("distillation_mode"),
        distillation_topk=step.config["distillation_topk"]
        if step.config.get("distillation_topk") is not None
        else ta.get("distillation_topk"),
        use_teacher_server=bool(
            step.config.get("use_teacher_server") or ta.get("use_teacher_server")
        ),
        teacher_model_kind=str(
            step.config.get("teacher_model_kind")
            or tf.get("teacher_model_kind")
            or tr.get("teacher_model_kind")
            or ta.get("teacher_model_kind")
            or def_tmk
        )
        .strip()
        .lower(),
        lora_enabled=not (
            ("lora" in body and body.get("lora") is None) or step.config.get("lora") is False
        ),
        lora_args=_as_mapping(body.get("lora_args") or step.config.get("lora_args")),
        skald_enabled=bool(step.config.get("skald_enabled") or tf.get("skald_enabled")),
        skald_dir=step.config.get("skald_skill_cards_dir")
        or step.config.get("skill_cards_dir")
        or tf.get("skald_skill_cards_dir"),
        skald_tilt=_as_float(
            step.config["skald_tilt_init"]
            if step.config.get("skald_tilt_init") is not None
            else tf.get("skald_tilt_init")
        ),
        skald_adv_gate=bool(
            step.config.get("skald_advantage_gate") or tf.get("skald_advantage_gate")
        ),
        uni_adapters=uni,
        uni_merge_method=str(
            step.config.get("uni_mopd_merge_method") or tf.get("uni_mopd_merge_method") or "svd"
        ),
        uni_target_rank=_as_int(
            step.config["uni_mopd_target_rank"]
            if step.config.get("uni_mopd_target_rank") is not None
            else tf.get("uni_mopd_target_rank")
        ),
        student_model=str(
            body.get("model") or step.config.get("model") or pipeline.model or ""
        ).strip()
        or None,
        target_acl_scope=_effective_step_acl(step, pipeline),
        has_teacher_models=bool(step.config.get("teacher_models") or tf.get("teacher_models")),
        fsdp_enabled=bool(
            os.environ.get("ACCELERATE_USE_FSDP")
            or os.environ.get("FSDP_SHARDING_STRATEGY")
            or ta.get("fsdp")
            or ta.get("fsdp_config")
            or tr.get("fsdp")
        ),
        is_vlm=traits.is_vlm,
        is_thinking=(
            traits.is_thinking
            and (step.kind in _ON_POLICY_DISTILL_KINDS or (step.kind == "distill" and on_pol))
        ),
        check_mopd_gpus=False,
    )
    findings.extend(hits_to_harness_findings(collect_distill_hits(distill_inp), (step.step_id,)))


def _check_verifier_judge_and_distill(
    step: _StepView,
    prior: Sequence[_StepView],
    pctx: Mapping[str, Any],
    traits: _ModelTraits,
    s_model: str | None,
    findings: list[HarnessCompatFinding],
) -> None:
    _check_verifier_and_judge(step, prior, pctx, traits, s_model, findings)
    _check_step_distill(step, pctx["pipeline"], traits, findings)
