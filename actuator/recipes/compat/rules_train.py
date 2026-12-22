"""Single-recipe training compatibility, stage ordering, veto, and MCP network policy."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from actuator.net.ssrf import is_loopback_host
from actuator.recipes.compat._artifacts import _has_vision_dataset, compat_context_for
from actuator.recipes.compat._rules_train_guards import (
    _QUANT_EXPORT_FORMATS,
    _check_core_and_lr_guards,
    _check_veto_filter_selfdistill,
    _discover_filter_metadata,
    _f,
    _resolved_training_values,
    veto_requested as veto_requested,
)
from actuator.recipes.compat._rules_train_shared import (
    DistillRulesInput,
    TrainRulesInput,
    collect_distill_hits,
    collect_fp8_qat_mlx_hits,
    collect_gguf_train_hits,
    collect_offload_and_seq_vllm_hits,
    collect_specialist_embed_hits,
)
from actuator.recipes.compat._rules_train_validate import (
    _build_shared_optim_input,
    _build_vocab_adapt_input,
    validate_recipe_compatibility as validate_recipe_compatibility,
)
from actuator.recipes.compat._rules_vllm_optim import (
    _explicit_use_reentrant_true,
    _has_sequential_adaptive_entropy,
    _has_sequential_eval_selection,
    _has_sequential_multiturn_env,
    _is_per_reward_normalization,
    _resolve_explicit_use_vllm,
    _streamed_gguf_non_neutral_sampling,
    collect_custom_optim_hits,
    collect_vllm_sharing_hits,
    collect_vocab_adapt_hits,
    hits_to_compat_findings,
)
from actuator.recipes.compat.traits import (
    ModelTraits,
    _as_float,
    _as_int,
    _as_mapping,
    _compute_capability,
    _get_attr_or_key,
    _is_hybrid_traits,
    _is_vlm,
    _normalize_hardware,
    _normalize_model_traits,
    inspect_model_traits,
)
from actuator.recipes.contracts import (
    STAGE_LABELS,
    STAGE_ORDER,
    CompatContext,
    CompatFinding,
    CompatReport,
)
from actuator.recipes.schema import ApplianceRecipe, is_gguf_source


def _export_format(recipe: Any) -> str | None:
    fmt = _get_attr_or_key(_get_attr_or_key(recipe, "export"), "format")
    if isinstance(fmt, str) and fmt.strip():
        return fmt.strip().lower()
    mode = _get_attr_or_key(recipe, "export_mode")
    return mode.strip().lower() if isinstance(mode, str) and mode.strip() else None


def check_mcp_network_policy(
    host: str, *, allow_remote: bool, has_bearer_key: bool
) -> CompatFinding | None:
    """Fail-closed network guard for ``/mcp``: loopback is allowed; remote requires both flags."""
    if is_loopback_host(host):
        return None
    missing = [
        lbl
        for cond, lbl in (
            (not allow_remote, "--allow-remote"),
            (not has_bearer_key, "a bearer token"),
        )
        if cond
    ]
    if not missing:
        return None
    host_label = host.strip() if isinstance(host, str) and host.strip() else "<unset>"
    return _f(
        "mcp_non_loopback_refused",
        "mcp_server",
        f"host:{host_label}",
        "incompatible",
        (
            f"Refusing to expose the AI-assistant connection (/mcp) on {host_label!r} without "
            f"{' and '.join(missing)}: it listens only on this computer unless both are given."
        ),
        remedy="Bind to 127.0.0.1, or pass --allow-remote together with a bearer key.",
        plain=(
            "The connection for AI assistants listens only on this computer unless remote "
            "access and a key are both set."
        ),
        blocks_run=True,
    )


def resolve_stage_order(recipe: Any, *, context: CompatContext | None = None) -> tuple[str, ...]:
    """Return active canonical pipeline stages for ``recipe``, in execution order."""
    transform = _get_attr_or_key(recipe, "transform")
    kind = str(_get_attr_or_key(transform, "kind", "sft") or "sft").strip().lower()
    training = _resolved_training_values(recipe)
    eval_sec = _get_attr_or_key(recipe, "eval")
    exp_sec = _get_attr_or_key(recipe, "export")
    pf = _get_attr_or_key(recipe, "pre_flight")
    exp_fmt = _export_format(recipe)
    eval_mode = str(_get_attr_or_key(recipe, "eval_mode", "fast") or "fast").strip().lower()
    flags = {
        "pre_flight": bool(_get_attr_or_key(pf, "check_env", False))
        or _get_attr_or_key(pf, "filter_pass_rate") is not None
        or _discover_filter_metadata(recipe)[0] is not None,
        "env_rollout": bool(
            _get_attr_or_key(transform, "environment")
            or _get_attr_or_key(transform, "tools")
            or _get_attr_or_key(transform, "external_agent") is not None
            or (kind == "grpo" and bool(training.get("use_vllm")))
        ),
        "core_train": kind not in ("abliterate", "steer"),
        "surgery": kind in ("abliterate", "steer")
        or _get_attr_or_key(transform, "surgery") is not None,
        "merge_adapter": _get_attr_or_key(recipe, "lora") is not None
        and (
            _get_attr_or_key(recipe, "export_mode") == "merged"
            or _get_attr_or_key(transform, "merge_back") is not None
            or exp_fmt in ("merged", *_QUANT_EXPORT_FORMATS)
        ),
        "pre_ptq": _get_attr_or_key(recipe, "pre_ptq") is not None
        or _get_attr_or_key(exp_sec, "rotate") is not None
        or _get_attr_or_key(exp_sec, "prune_experts") is not None,
        "export_quant": exp_fmt in _QUANT_EXPORT_FORMATS
        or bool(_get_attr_or_key(exp_sec, "gguf"))
        or _get_attr_or_key(exp_sec, "target_vram") is not None
        or _get_attr_or_key(exp_sec, "quant") is not None,
        "verify_audit": eval_mode != "none"
        or bool(_get_attr_or_key(recipe, "canary", False))
        or bool(_get_attr_or_key(recipe, "judge"))
        or bool(_get_attr_or_key(recipe, "integrity_audit", False))
        or bool(_get_attr_or_key(eval_sec, "integrity_audit", False)),
    }
    return tuple(s for s in STAGE_ORDER if flags.get(s))


def check_recipe_compatibility(
    recipe: Any, *, context: CompatContext | None = None
) -> CompatReport:
    """Every compatibility, safety-guard and stage-ordering check, before anything loads."""
    ctx = (
        context
        if context is not None
        else (
            compat_context_for(recipe) if isinstance(recipe, ApplianceRecipe) else CompatContext()
        )
    )
    findings: list[CompatFinding] = []
    transform = _get_attr_or_key(recipe, "transform")
    kind = str(_get_attr_or_key(transform, "kind", "sft") or "sft").strip().lower()
    raw_training = _get_attr_or_key(recipe, "training")
    training = _resolved_training_values(recipe)
    trainer_args: Mapping[str, Any] = _get_attr_or_key(recipe, "trainer_args") or {}
    engine_args: Mapping[str, Any] = _get_attr_or_key(recipe, "engine_args") or {}
    lora = _get_attr_or_key(recipe, "lora")
    quantization = _get_attr_or_key(recipe, "quantization")
    engine = training.get("engine")
    env_raw = _get_attr_or_key(transform, "environment")
    env_str = str(env_raw).strip() if isinstance(env_raw, str) else None
    use_vllm = bool(training.get("use_vllm", False))
    vllm_mode = training.get("vllm_mode")
    allow_high_lr = bool(
        ctx.allow_high_lr
        or _get_attr_or_key(_get_attr_or_key(recipe, "pre_flight"), "allow_high_lr", False)
    )
    _check_core_and_lr_guards(
        recipe,
        ctx,
        findings,
        transform=transform,
        kind=kind,
        raw_training=raw_training,
        training=training,
        trainer_args=trainer_args,
        engine_args=engine_args,
        lora=lora,
        quantization=quantization,
        engine=engine,
        env_str=env_str,
        use_vllm=use_vllm,
        vllm_mode=vllm_mode,
        allow_high_lr=allow_high_lr,
    )
    _check_veto_filter_selfdistill(
        recipe,
        ctx,
        findings,
        transform=transform,
        kind=kind,
        training=training,
        trainer_args=trainer_args,
        quantization=quantization,
        engine=engine,
        env_str=env_str,
        use_vllm=use_vllm,
        vllm_mode=vllm_mode,
    )
    _check_shared_recipe_rules(
        recipe,
        ctx,
        findings,
        transform=transform,
        kind=kind,
        raw_training=raw_training,
        training=training,
        trainer_args=trainer_args,
        lora=lora,
        quantization=quantization,
        engine=engine,
        use_vllm=use_vllm,
        vllm_mode=vllm_mode,
    )
    stages = resolve_stage_order(recipe, context=ctx)
    if len(stages) >= 2:
        findings.append(
            _f(
                "canonical_stage_order",
                stages[0],
                stages[-1],
                "ordered",
                "Stages run in order: " + " -> ".join(stages) + ".",
                stage_order=stages,
                auto_action="enforce_canonical_stage_order",
                plain="Steps run in order: "
                + ", then ".join(STAGE_LABELS[s].lower() for s in stages)
                + ".",
            )
        )
    return CompatReport(findings=tuple(findings))


def _check_recipe_guard_conflicts(
    recipe: Any, ctx: CompatContext, findings: list[CompatFinding], kw: Mapping[str, Any]
) -> tuple[bool, bool]:
    transform = kw["transform"]
    kind = kw["kind"]
    raw_training = kw["raw_training"]
    training = kw["training"]
    trainer_args = kw["trainer_args"]
    use_vllm = kw["use_vllm"]
    vllm_mode = kw["vllm_mode"]
    is_per_reward = _is_per_reward_normalization(transform, raw_training, training, trainer_args)
    loss_type = (
        str(trainer_args.get("loss_type") or training.get("loss_type") or "").strip().lower()
    )
    scale_rew = trainer_args.get("scale_rewards")
    if is_per_reward and (
        loss_type == "dr_grpo"
        or scale_rew is False
        or (isinstance(scale_rew, str) and scale_rew.strip().lower() == "none")
    ):
        findings.append(
            _f(
                "per_reward_norm_dr_grpo_conflict",
                "reward_normalization:per_reward",
                "loss_type:dr_grpo" if loss_type == "dr_grpo" else "scale_rewards:none",
                "incompatible",
                (
                    "reward_normalization: per_reward divides each reward by its spread, "
                    "while loss_type: dr_grpo / scale_rewards: none disables scaling."
                ),
                remedy="Choose one: remove reward_normalization: per_reward, or the dr_grpo loss.",
                plain=(
                    "Scoring each reward separately and the no-scaling loss work against "
                    "each other."
                ),
                blocks_run=True,
                remedies=(
                    {"set": {"reward_normalization": "group"}, "label": "Score rewards together"},
                ),
            )
        )
    if is_per_reward and use_vllm and vllm_mode in ("async", "sequential"):
        findings.append(
            _f(
                "per_reward_norm_async_unsupported",
                "reward_normalization:per_reward",
                f"vllm_mode:{vllm_mode}",
                "incompatible",
                (
                    "reward_normalization: per_reward is not supported with "
                    f"training.vllm_mode: {vllm_mode}."
                ),
                remedy=(
                    "Use training.vllm_mode: colocate or server, or drop "
                    f"reward_normalization to keep vllm_mode: {vllm_mode}."
                ),
                plain=(
                    "Scoring each reward separately does not work with this off-policy vLLM mode."
                ),
                blocks_run=True,
                remedies=(
                    {"set": {"reward_normalization": "group"}, "label": "Score rewards together"},
                    {"set": {"vllm_mode": "colocate"}, "label": "Answer and train in turn"},
                ),
            )
        )
    if ctx.fsdp_enabled:
        optim_raw = str(
            _get_attr_or_key(raw_training, "optim") or training.get("optim") or ""
        ).strip()
        if optim_raw and (
            "bnb" in optim_raw.lower()
            or "8bit" in optim_raw.lower()
            or optim_raw.lower().startswith("paged_")
        ):
            findings.append(
                _f(
                    "fsdp2_bnb_optim_unsupported",
                    "distributed:fsdp2",
                    f"optim:{optim_raw}",
                    "incompatible",
                    (
                        "FSDP2 shards parameters as PyTorch DTensors, and training.optim: "
                        f"{optim_raw} fails on DTensors."
                    ),
                    remedy="Set training.optim: adamw_torch when training with FSDP2.",
                    plain=(
                        "Sharing the model across graphics cards does not work with an 8-bit or "
                        "paged optimizer."
                    ),
                    blocks_run=True,
                    remedies=({"set": {"optim": "adamw_torch"}, "label": "Use PyTorch AdamW"},),
                )
            )
    ctrl = _as_mapping(_get_attr_or_key(recipe, "control"))
    ctrl_on = bool(ctrl) and bool(ctrl.get("enabled", True))
    preserve = _as_mapping(ctrl.get("preserve") or ctrl.get("preserve_kl")) if ctrl_on else {}
    if ctrl_on and bool(preserve.get("project_conflicts", False)) and kind == "grpo":
        findings.append(
            _f(
                "agem_unsupported_on_grpo",
                "agem",
                "grpo",
                "incompatible",
                (
                    "A-GEM gradient conflict projection (control.preserve.project_conflicts: "
                    "true) is not supported on GRPO."
                ),
                remedy="Disable --agem / project_conflicts on GRPO, or use SFT/DPO.",
                plain="A-GEM gradient projection is not supported on GRPO.",
                blocks_run=True,
            )
        )
    return is_per_reward, ctrl_on


def _build_check_train_input(
    recipe: Any, ctx: CompatContext, kw: Mapping[str, Any], state: Mapping[str, Any]
) -> TrainRulesInput:
    transform = kw["transform"]
    raw_training = kw["raw_training"]
    training = kw["training"]
    trainer_args = kw["trainer_args"]
    tf_map = state["tf_map"]
    hw_info = state["hw_info"]
    exp_sec = _get_attr_or_key(recipe, "export")
    exp_extra = getattr(exp_sec, "model_extra", None)
    exp_ollama = bool(
        (isinstance(exp_extra, Mapping) and exp_extra.get("ollama"))
        or (isinstance(exp_sec, Mapping) and exp_sec.get("ollama"))
        or _get_attr_or_key(exp_sec, "ollama", False)
    )
    embed_cfg = _get_attr_or_key(transform, "embed")
    offload_val = (
        _get_attr_or_key(raw_training, "offload_layers")
        if _get_attr_or_key(raw_training, "offload_layers") is not None
        else training.get("offload_layers")
    )
    raw_sharing = (
        _get_attr_or_key(raw_training, "vllm_weight_sharing")
        if _get_attr_or_key(raw_training, "vllm_weight_sharing") is not None
        else training.get("vllm_weight_sharing")
    )
    turn_off_vllm = {
        "use_vllm": False,
        "vllm_mode": None,
        **(
            {"vllm_weight_sharing": "none"}
            if (
                raw_sharing is not None
                and str(raw_sharing).strip().lower() not in ("", "none", "false")
            )
            else {}
        ),
    }
    is_gguf_vis = state["traits_norm"].is_vlm or _has_vision_dataset(
        tf_map, dataset_columns=ctx.dataset_columns
    )
    if state["is_gguf"] and not is_gguf_vis and state["model_name"]:
        is_gguf_vis = inspect_model_traits(
            state["model_name"], allow_hub=False, gguf_file=state["gguf_str"]
        ).has_processor
    return TrainRulesInput(
        kind=kw["kind"],
        model=state["model_name"],
        engine=kw["engine"],
        quantization=kw["quantization"],
        is_gguf=state["is_gguf"],
        uses_lora=kw["lora"] is not None,
        use_vllm=state["eff_use_vllm"],
        vllm_mode=state["eff_vllm_mode"],
        offload_layers=offload_val,
        cpu_offload_activations=bool(
            _get_attr_or_key(raw_training, "cpu_offload_activations") is True
            or training.get("cpu_offload_activations") is True
        ),
        rollout_kv_cache=_get_attr_or_key(raw_training, "rollout_kv_cache")
        if _get_attr_or_key(raw_training, "rollout_kv_cache") is not None
        else training.get("rollout_kv_cache"),
        route_flagged=_get_attr_or_key(raw_training, "route_flagged")
        if _get_attr_or_key(raw_training, "route_flagged") is not None
        else training.get("route_flagged"),
        sequential_judge_model=_get_attr_or_key(raw_training, "sequential_judge_model")
        or training.get("sequential_judge_model"),
        gpus=state["gpus_ctx"],
        fsdp_enabled=state["fsdp_ctx"],
        distributed=training.get("distributed"),
        is_vision=is_gguf_vis,
        cast_lm_head_to_fp32=trainer_args.get("cast_lm_head_to_fp32") is True,
        probe_scores_present=_get_attr_or_key(recipe, "probe_scores") is not None,
        per_reward_norm=state["is_per_reward"],
        bad_sampling=_streamed_gguf_non_neutral_sampling(raw_training, training, trainer_args),
        multiturn_env=_has_sequential_multiturn_env(tf_map, trainer_args=trainer_args),
        eval_selection=_has_sequential_eval_selection(
            training, raw_training=raw_training, trainer_args=trainer_args
        ),
        adaptive_entropy=_has_sequential_adaptive_entropy(training, trainer_args),
        reentrant_true=_explicit_use_reentrant_true(training, trainer_args),
        has_merge_back=_get_attr_or_key(transform, "merge_back") is not None,
        export_ollama=exp_ollama,
        export_targets=(
            _get_attr_or_key(exp_sec, "format"),
            _get_attr_or_key(exp_sec, "export_format"),
            _get_attr_or_key(recipe, "export_mode"),
        ),
        eval_mode=str(_get_attr_or_key(recipe, "eval_mode") or "").strip().lower(),
        control_enabled=state["ctrl_on"],
        control_active_details=state["ctrl_on"],
        embed_matryoshka=bool(
            _get_attr_or_key(embed_cfg, "matryoshka_dims") if embed_cfg is not None else False
        ),
        has_harness=bool(
            _get_attr_or_key(transform, "harness") or _get_attr_or_key(transform, "harnesses")
        ),
        execution_mode=str(
            _get_attr_or_key(transform, "execution_mode")
            or _get_attr_or_key(recipe, "execution_mode")
            or ""
        )
        .strip()
        .lower(),
        resume_from_checkpoint=_get_attr_or_key(raw_training, "resume_from_checkpoint")
        if _get_attr_or_key(raw_training, "resume_from_checkpoint") is not None
        else (
            training.get("resume_from_checkpoint")
            if training.get("resume_from_checkpoint") is not None
            else trainer_args.get("resume_from_checkpoint")
        ),
        external_vllm_server=bool(
            trainer_args.get("vllm_server_base_url") or os.environ.get("ACTUATOR_VLLM_SERVER")
        ),
        gpu_count=hw_info.gpu_count if hw_info is not None else None,
        explicit_single_gpu=(state["raw_gpus_ctx"] == 1),
        include_full_gguf_checks=False,
        turn_off_vllm_set=turn_off_vllm,
    )


def _build_check_distill_input(
    recipe: Any, ctx: CompatContext, kw: Mapping[str, Any], state: Mapping[str, Any]
) -> DistillRulesInput:
    transform = kw["transform"]
    raw_training = kw["raw_training"]
    training = kw["training"]
    trainer_args = kw["trainer_args"]
    hw_info = state["hw_info"]
    dev_val = state["dev_val"]
    traits_norm = state["traits_norm"]
    ext_url = str(trainer_args.get("vllm_server_base_url") or "").strip()
    has_t_urls = bool(_get_attr_or_key(transform, "teacher_server_urls"))
    min_mopd = (
        1
        if (
            (bool(ext_url) and has_t_urls)
            or bool(
                os.environ.get("ACTUATOR_TRAINING_STAGE") and os.environ.get("ACTUATOR_VLLM_SERVER")
            )
        )
        else 2
    )
    too_few_mopd = (
        dev_val in ("cpu", "mps")
        or kw["engine"] == "mlx"
        or (
            hw_info is not None
            and (
                hw_info.kind in ("cpu", "mps")
                or (
                    hw_info.kind == "cuda"
                    and hw_info.gpu_count is not None
                    and hw_info.gpu_count < min_mopd
                )
            )
        )
    )
    raw_uni = _get_attr_or_key(transform, "uni_mopd_init_adapters") or ()
    uni_ad = (
        tuple(raw_uni)
        if isinstance(raw_uni, (list, tuple))
        else ((raw_uni,) if isinstance(raw_uni, str) and raw_uni.strip() else ())
    )
    return DistillRulesInput(
        kind=kw["kind"],
        on_policy_flag=bool(training.get("distill_on_policy")),
        engine=str(kw["engine"] or ""),
        quantization=kw["quantization"],
        use_vllm=state["raw_use_vllm"],
        vllm_mode=str(kw["vllm_mode"] or ""),
        use_liger_kernel=bool(
            _get_attr_or_key(raw_training, "use_liger_kernel", False)
            or training.get("use_liger_kernel")
            or trainer_args.get("use_liger_kernel")
        ),
        max_staleness=trainer_args.get("max_staleness"),
        ext_student_url=ext_url,
        has_teacher_urls=has_t_urls,
        has_managed_teachers=bool(
            _get_attr_or_key(transform, "teacher_models")
            or _get_attr_or_key(transform, "teacher_model")
        ),
        beta=_as_float(
            _get_attr_or_key(raw_training, "beta")
            if _get_attr_or_key(raw_training, "beta") is not None
            else (
                training.get("beta")
                if training.get("beta") is not None
                else trainer_args.get("beta")
            )
        ),
        teacher_top_k=_as_int(trainer_args.get("teacher_top_k")),
        has_reward=bool(_get_attr_or_key(transform, "reward")),
        has_env=bool(_get_attr_or_key(transform, "environment")),
        include_environment_feedback=bool(trainer_args.get("include_environment_feedback")),
        distillation_weight=_as_float(trainer_args.get("distillation_weight")),
        has_harness=bool(
            _get_attr_or_key(transform, "harness") or _get_attr_or_key(transform, "harnesses")
        ),
        distillation_mode=trainer_args.get("distillation_mode"),
        distillation_topk=trainer_args.get("distillation_topk"),
        use_teacher_server=bool(trainer_args.get("use_teacher_server")),
        teacher_model_kind=str(
            _get_attr_or_key(transform, "teacher_model_kind")
            or _get_attr_or_key(raw_training, "teacher_model_kind")
            or training.get("teacher_model_kind")
            or trainer_args.get("teacher_model_kind")
            or "ema"
        )
        .strip()
        .lower(),
        lora_enabled=kw["lora"] is not None,
        lora_args=_as_mapping(_get_attr_or_key(recipe, "lora_args")),
        skald_enabled=bool(_get_attr_or_key(transform, "skald_enabled", False)),
        skald_dir=_get_attr_or_key(transform, "skald_skill_cards_dir"),
        skald_tilt=_as_float(_get_attr_or_key(transform, "skald_tilt_init")),
        skald_adv_gate=bool(_get_attr_or_key(transform, "skald_advantage_gate", False)),
        uni_adapters=uni_ad,
        uni_merge_method=str(_get_attr_or_key(transform, "uni_mopd_merge_method") or "svd"),
        uni_target_rank=_as_int(_get_attr_or_key(transform, "uni_mopd_target_rank")),
        student_model=state["model_name"],
        target_acl_scope=_get_attr_or_key(transform, "acl_scope"),
        has_teacher_models=bool(_get_attr_or_key(transform, "teacher_models")),
        fsdp_enabled=ctx.fsdp_enabled,
        is_vlm=traits_norm.is_vlm
        or bool(
            ctx.dataset_columns
            and ({str(c).strip().lower() for c in ctx.dataset_columns} & {"image", "images"})
        ),
        is_thinking=traits_norm.is_thinking,
        check_mopd_gpus=True,
        too_few_mopd_gpus=too_few_mopd,
        min_mopd_gpus=min_mopd,
        hw_label=hw_info.label
        if hw_info is not None
        else (dev_val or str(kw["engine"] or "unknown")),
    )


def _check_shared_recipe_rules(
    recipe: Any, ctx: CompatContext, findings: list[CompatFinding], **kw: Any
) -> None:
    transform = kw["transform"]
    kind = kw["kind"]
    raw_training = kw["raw_training"]
    training = kw["training"]
    trainer_args = kw["trainer_args"]
    engine = kw["engine"]
    vllm_mode = kw["vllm_mode"]
    tf_map = _as_mapping(transform)
    is_per_reward, ctrl_on = _check_recipe_guard_conflicts(recipe, ctx, findings, kw)
    hw_info = _normalize_hardware(ctx.hardware) if ctx.hardware is not None else None
    dev_val = (
        str(_get_attr_or_key(raw_training, "device") or training.get("device") or "")
        .strip()
        .lower()
    )
    en_think = (
        training.get("enable_thinking")
        if isinstance(training.get("enable_thinking"), bool)
        else None
    )
    model_name = str(_get_attr_or_key(recipe, "model", "") or "").strip() or None
    traits_norm = _normalize_model_traits(ctx.model_traits, model_name, enable_thinking=en_think)
    raw_tmap = _as_mapping(ctx.model_traits) if ctx.model_traits is not None else {}
    if isinstance(ctx.model_traits, ModelTraits):
        for k in (
            "is_hybrid",
            "layer_types",
            "is_moe",
            "artifact_kind",
            "model_type",
            "has_processor",
            "has_ple",
            "ple_ngram_size",
        ):
            raw_tmap.setdefault(k, getattr(ctx.model_traits, k))
    ctx_cc = hw_info.compute_capability if hw_info is not None else None
    if (ctx_cc is None) and (ctx.hardware is not None):
        hw_caps = getattr(ctx.hardware, "compute_caps", None)
        if hw_caps:
            ctx_cc = min(hw_caps)
    ctx_cc = ctx_cc if ctx_cc is not None else _compute_capability(raw_tmap, None)
    raw_gguf = _get_attr_or_key(recipe, "gguf_file")
    gguf_str = str(raw_gguf) if raw_gguf is not None else None
    is_gguf = (
        raw_tmap.get("artifact_kind") == "gguf"
        or _get_attr_or_key(raw_training, "gguf_packed") is True
        or training.get("gguf_packed") is True
        or is_gguf_source(model_name, gguf_str)
    )
    eff_vllm_mode = (
        vllm_mode
        if vllm_mode is not None
        else (
            trainer_args.get("vllm_mode")
            if trainer_args.get("vllm_mode") is not None
            else ("async" if kind == "mopd" else None)
        )
    )
    raw_use_vllm = (
        _get_attr_or_key(raw_training, "use_vllm")
        if _get_attr_or_key(raw_training, "use_vllm") is not None
        else training.get("use_vllm")
    )
    eff_use_vllm = _resolve_explicit_use_vllm(
        raw_use_vllm,
        trainer_args.get("use_vllm"),
        training.get("use_vllm"),
        vllm_mode=eff_vllm_mode,
        default_use_vllm=(kind == "mopd"),
    )
    raw_gpus_ctx = _as_int(
        _get_attr_or_key(raw_training, "gpus")
        or training.get("gpus")
        or _get_attr_or_key(recipe, "gpus")
    )
    gpus_ctx = max(1, ctx.num_processes, raw_gpus_ctx or 1)
    fsdp_ctx = bool(
        ctx.fsdp_enabled
        or training.get("fsdp")
        or trainer_args.get("fsdp")
        or trainer_args.get("fsdp_config")
    )
    state = {
        "tf_map": tf_map,
        "hw_info": hw_info,
        "dev_val": dev_val,
        "model_name": model_name,
        "traits_norm": traits_norm,
        "gguf_str": gguf_str,
        "is_gguf": is_gguf,
        "eff_vllm_mode": eff_vllm_mode,
        "raw_use_vllm": raw_use_vllm,
        "eff_use_vllm": eff_use_vllm,
        "raw_gpus_ctx": raw_gpus_ctx,
        "gpus_ctx": gpus_ctx,
        "fsdp_ctx": fsdp_ctx,
        "is_per_reward": is_per_reward,
        "ctrl_on": ctrl_on,
    }
    train_inp = _build_check_train_input(recipe, ctx, kw, state)
    distill_inp = _build_check_distill_input(recipe, ctx, kw, state)
    hits = [
        *collect_specialist_embed_hits(train_inp, include_multigpu=True),
        *collect_distill_hits(distill_inp),
        *collect_gguf_train_hits(train_inp),
        *collect_offload_and_seq_vllm_hits(train_inp, include_per_reward=False),
    ]
    if engine == "mlx" and train_inp.has_merge_back:
        hits.extend(
            collect_fp8_qat_mlx_hits(TrainRulesInput(kind=kind, engine="mlx", has_merge_back=True))
        )
    shared_inp = _build_shared_optim_input(
        recipe,
        tf_map,
        training,
        raw_training,
        trainer_args,
        {
            "kind": kind,
            "is_gguf": is_gguf,
            "gpus": gpus_ctx,
            "fsdp_enabled": fsdp_ctx,
            "effective_host": dev_val or (hw_info.kind if hw_info is not None else None),
            "cc": ctx_cc,
            "traits_flags": (
                bool(traits_norm.is_vlm or _is_vlm(raw_tmap)),
                bool(ctx.is_moe is True or raw_tmap.get("is_moe")),
                _is_hybrid_traits(raw_tmap),
            ),
        },
    )
    hits.extend([*collect_vllm_sharing_hits(shared_inp), *collect_custom_optim_hits(shared_inp)])
    if _get_attr_or_key(recipe, "vocab_adapt") is not None:
        va_tmap = dict(raw_tmap)
        if not va_tmap and model_name:
            insp = inspect_model_traits(model_name, allow_hub=False, gguf_file=gguf_str)
            va_tmap = {
                "has_ple": bool(insp.has_ple),
                "ple_ngram_size": insp.ple_ngram_size,
                "artifact_kind": insp.artifact_kind,
            }
        hits.extend(
            collect_vocab_adapt_hits(
                _build_vocab_adapt_input(
                    recipe,
                    tf_map,
                    training,
                    va_tmap,
                    kind=kind,
                    is_gguf=bool(is_gguf or va_tmap.get("artifact_kind") == "gguf"),
                    gpus=max(
                        int(ctx.num_processes or 1),
                        int(_as_int(training.get("gpus") or _get_attr_or_key(recipe, "gpus")) or 1),
                    ),
                    fsdp_enabled=bool(ctx.fsdp_enabled),
                    use_vllm=eff_use_vllm,
                    vllm_mode=eff_vllm_mode,
                )
            )
        )
    findings.extend(hits_to_compat_findings(hits))
