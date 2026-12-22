"""Recipe input builders and static recipe compatibility validation."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.recipes.compat._artifacts import _has_vision_dataset
from actuator.recipes.compat._rules_train_shared import (
    TrainRulesInput,
    collect_fp8_qat_mlx_hits,
    collect_gguf_train_hits,
    collect_offload_and_seq_vllm_hits,
    collect_specialist_embed_hits,
)
from actuator.recipes.compat._rules_vllm_optim import (
    SharedVllmOptimInput,
    VocabAdaptInput,
    _explicit_use_reentrant_true,
    _has_sequential_adaptive_entropy,
    _has_sequential_eval_selection,
    _has_sequential_multiturn_env,
    _is_per_reward_normalization,
    _read_cartridge_tokenizer_fingerprint,
    _resolve_explicit_use_vllm,
    _streamed_gguf_non_neutral_sampling,
    collect_custom_optim_hits,
    collect_vllm_sharing_hits,
    collect_vocab_adapt_hits,
    hits_to_compatibility_findings,
)
from actuator.recipes.compat.rules_compose import (
    _APPLE_HOSTS,
    _TEXT_ONLY_EXPORT_FORMATS,
    _canonicalize_blocks,
    _cf,
    _check_drop_subblocks,
    _check_hardware_scheme,
    _check_mlp_slicing,
    _check_moe_pruning,
    _check_vocab_trim,
    _normalize_block,
)
from actuator.recipes.compat.traits import (
    ModelTraits,
    _as_float,
    _as_int,
    _as_mapping,
    _compute_capability,
    _get_attr_or_key,
    _is_hybrid_traits,
    _is_sub3bit_quant,
    _is_vlm,
    _normalize_host,
    _normalize_quant_list,
    _schema_bool,
    inspect_model_traits,
)
from actuator.recipes.contracts import (
    CANONICAL_STAGE_ORDER,
    CompatibilityFinding,
    CompatibilityReport,
    build_compatibility_report,
)
from actuator.recipes.schema import is_gguf_source, offload_layers_active


def _prequantized_mlx_mode(
    recipe: Any, engine: Any, model_spec: Any, export_map: Mapping[str, Any]
) -> str | None:
    if engine != "mlx" or not isinstance(model_spec, str) or not model_spec.strip():
        return None
    from actuator.adapters.mlx import _explicit_adapter_export_mode, is_prequantized_mlx_base

    if not is_prequantized_mlx_base(model_spec, read_hub=False):
        return None
    if hasattr(recipe, "model_fields_set"):
        return _explicit_adapter_export_mode(recipe)
    exp_fmt = export_map.get("format")
    raw_mode = _get_attr_or_key(recipe, "export_mode")
    return (
        str(exp_fmt)
        if exp_fmt in ("adapter", "lora-gguf")
        else (str(raw_mode) if raw_mode in ("adapter", "lora-gguf") else None)
    )


def _build_vocab_adapt_input(
    recipe: Any,
    transform: Mapping[str, Any],
    training: Mapping[str, Any],
    traits_map: Mapping[str, Any],
    *,
    kind: str,
    is_gguf: bool,
    gpus: int,
    fsdp_enabled: bool,
    use_vllm: bool,
    vllm_mode: Any,
) -> VocabAdaptInput:
    raw_exp = _as_mapping(_get_attr_or_key(recipe, "export"))
    exp_mode = (
        _get_attr_or_key(recipe, "export_mode")
        or raw_exp.get("format")
        or ("bundle" if kind == "cartridge" else "adapter")
    )
    cart_raw = (
        transform.get("cartridge")
        or _get_attr_or_key(recipe, "cartridge")
        or traits_map.get("cartridge")
    )
    eval_rec = _as_mapping(_get_attr_or_key(recipe, "evaluation"))
    canary_raw = eval_rec.get("canary") or ()
    canary_set = (
        {str(canary_raw).strip().lower()}
        if isinstance(canary_raw, str)
        else (
            {str(c).strip().lower() for c in canary_raw}
            if isinstance(canary_raw, Sequence)
            else set()
        )
    )
    tok_src = _get_attr_or_key(recipe, "tokenizer") or _get_attr_or_key(recipe, "model")
    lora_val = _get_attr_or_key(recipe, "lora")
    return VocabAdaptInput(
        vocab_adapt=_get_attr_or_key(recipe, "vocab_adapt"),
        is_gguf=is_gguf,
        engine=training.get("engine"),
        quantization=_get_attr_or_key(recipe, "quantization"),
        gpus=gpus,
        fsdp_enabled=fsdp_enabled,
        distributed=bool(training.get("distributed") or traits_map.get("distributed")),
        export_mode=str(exp_mode),
        has_hashed_ple=bool(traits_map.get("has_ple") or traits_map.get("has_hashed_ple")),
        ple_ngram_size=traits_map.get("ple_ngram_size"),
        use_vllm=use_vllm,
        vllm_mode=str(vllm_mode) if vllm_mode is not None else None,
        transform_kind=kind,
        teacher_model_kind=transform.get("teacher_model_kind")
        or training.get("teacher_model_kind"),
        distill_teacher_source=training.get("distill_teacher_source")
        or transform.get("distill_teacher_source"),
        cartridge_present=bool(cart_raw is not None or kind == "cartridge"),
        cartridge_tokenizer_fingerprint=traits_map.get("cartridge_tokenizer_fingerprint")
        or _read_cartridge_tokenizer_fingerprint(cart_raw),
        adapted_tokenizer_fingerprint=traits_map.get("adapted_tokenizer_fingerprint"),
        after_stage=traits_map.get("after_stage"),
        has_prior_train=bool(traits_map.get("has_prior_train")),
        tokenizer_source=str(tok_src) if tok_src is not None else None,
        tokenizer_type=traits_map.get("tokenizer_type"),
        init_adapter_path=transform.get("init_adapter_path"),
        safety_audit=bool(
            _get_attr_or_key(recipe, "safety_audit")
            or eval_rec.get("safety_audit")
            or ("safety" in canary_set)
        ),
        epistemic=bool(
            _get_attr_or_key(recipe, "epistemic")
            or eval_rec.get("epistemic")
            or ("science" in canary_set)
        ),
        has_lora=lora_val is not None and lora_val is not False,
        optim=training.get("optim"),
        route_flagged=bool(training.get("route_flagged")),
    )


def _build_shared_optim_input(
    recipe: Any,
    transform: Mapping[str, Any],
    training: Mapping[str, Any],
    raw_training: Any,
    trainer_args: Mapping[str, Any],
    env: Mapping[str, Any],
) -> SharedVllmOptimInput:
    kind = env["kind"]
    is_gguf = env["is_gguf"]
    gpus = env["gpus"]
    fsdp_enabled = env["fsdp_enabled"]
    effective_host = env["effective_host"]
    cc = env["cc"]
    traits_flags = env["traits_flags"]
    lora = _get_attr_or_key(recipe, "lora")
    eng_args = _as_mapping(_get_attr_or_key(recipe, "engine_args"))
    ctrl = _as_mapping(_get_attr_or_key(recipe, "control"))
    ctrl_on = bool(ctrl) and bool(ctrl.get("enabled", True))
    preserve = _as_mapping(ctrl.get("preserve") or ctrl.get("preserve_kl")) if ctrl_on else {}
    kl_coef = float(preserve.get("kl_coef", preserve.get("beta", 0.0)) or 0.0)
    raw_uni = transform.get("uni_mopd_init_adapters")
    uni = (
        tuple(raw_uni)
        if isinstance(raw_uni, (list, tuple))
        else ((raw_uni,) if isinstance(raw_uni, str) and raw_uni.strip() else ())
    )
    grpo_beta = (
        float(recipe.effective_grpo_beta())
        if hasattr(recipe, "effective_grpo_beta") and callable(recipe.effective_grpo_beta)
        else float(
            _as_float(_get_attr_or_key(raw_training, "beta"))
            if _as_float(_get_attr_or_key(raw_training, "beta")) is not None
            else (
                _as_float(training.get("beta"))
                if _as_float(training.get("beta")) is not None
                else (_as_float(trainer_args.get("beta")) or kl_coef or 0.0)
            )
        )
    )
    engram = _get_attr_or_key(raw_training, "engram_offload")
    if engram is None:
        engram = training.get("engram_offload")
    if engram is None and (
        _get_attr_or_key(raw_training, "ple_cpu_offload") is True
        or training.get("ple_cpu_offload") is True
    ):
        engram = "ram"
    raw_use_vllm = (
        _get_attr_or_key(raw_training, "use_vllm")
        if _get_attr_or_key(raw_training, "use_vllm") is not None
        else training.get("use_vllm")
    )
    return SharedVllmOptimInput(
        kind=kind,
        distill_on_policy=_schema_bool(training.get("distill_on_policy")),
        has_harness=bool(str(transform.get("harness") or "").strip()),
        engine=training.get("engine"),
        raw_use_vllm=raw_use_vllm,
        vllm_mode=training.get("vllm_mode"),
        vllm_weight_sharing=_get_attr_or_key(raw_training, "vllm_weight_sharing")
        if _get_attr_or_key(raw_training, "vllm_weight_sharing") is not None
        else training.get("vllm_weight_sharing"),
        optim=_get_attr_or_key(raw_training, "optim")
        or training.get("optim")
        or trainer_args.get("optim"),
        lora_present=lora is not None,
        lora_obj=lora,
        lora_args=_as_mapping(_get_attr_or_key(recipe, "lora_args")),
        lora_merge_aware=_get_attr_or_key(raw_training, "lora_merge_aware")
        if _get_attr_or_key(raw_training, "lora_merge_aware") is not None
        else training.get("lora_merge_aware"),
        init_adapter_path=transform.get("init_adapter_path"),
        uni_mopd_adapters=uni,
        uni_mopd_merge_method=str(transform.get("uni_mopd_merge_method") or "svd"),
        uni_mopd_target_rank=_as_int(transform.get("uni_mopd_target_rank")),
        model_args=_as_mapping(_get_attr_or_key(recipe, "model_args")),
        quantization=_get_attr_or_key(recipe, "quantization"),
        is_gguf=is_gguf,
        experts_in_4bit=_get_attr_or_key(raw_training, "experts_in_4bit") is True
        or training.get("experts_in_4bit") is True,
        dtype=str(_get_attr_or_key(raw_training, "dtype") or training.get("dtype") or "")
        .strip()
        .lower(),
        device=_normalize_host(_get_attr_or_key(raw_training, "device") or training.get("device")),
        effective_host=effective_host,
        cc=cc,
        gpus=gpus,
        fsdp_enabled=fsdp_enabled,
        deepspeed_enabled=bool(trainer_args.get("deepspeed") or training.get("deepspeed")),
        offload_layers_on=offload_layers_active(
            _get_attr_or_key(raw_training, "offload_layers")
            if _get_attr_or_key(raw_training, "offload_layers") is not None
            else training.get("offload_layers")
        ),
        activation_offloading=bool(
            _schema_bool(_get_attr_or_key(raw_training, "activation_offloading"))
            or _schema_bool(training.get("activation_offloading"))
            or _schema_bool(trainer_args.get("activation_offloading"))
        ),
        route_flagged=bool(
            _get_attr_or_key(raw_training, "route_flagged") or training.get("route_flagged")
        ),
        qat_scheme=_get_attr_or_key(raw_training, "qat_scheme") or training.get("qat_scheme"),
        fp8_training=_get_attr_or_key(raw_training, "fp8_training") or training.get("fp8_training"),
        engram_offload=engram,
        chat_template=_get_attr_or_key(raw_training, "chat_template")
        or training.get("chat_template"),
        expandable_segments=_get_attr_or_key(raw_training, "expandable_segments") is True
        or training.get("expandable_segments") is True,
        compile_layers_on=eng_args.get("compile_layers", True) is not False,
        use_liger_kernel=bool(
            _schema_bool(_get_attr_or_key(raw_training, "use_liger_kernel"))
            or _schema_bool(training.get("use_liger_kernel"))
            or _schema_bool(trainer_args.get("use_liger_kernel"))
        ),
        cast_lm_head_to_fp32=trainer_args.get("cast_lm_head_to_fp32") is True,
        vllm_enable_sleep_mode=trainer_args.get("vllm_enable_sleep_mode") is True,
        grpo_beta=grpo_beta,
        precompute_ref_log_probs=trainer_args.get("precompute_ref_log_probs") is True,
        control_enabled=ctrl_on,
        project_conflicts=bool(preserve.get("project_conflicts", False)),
        kl_coef=kl_coef,
        adaptive_kl=ctrl.get("adaptive_kl") if ctrl_on else None,
        safety_anchor=bool(preserve.get("safety_anchor", False)),
        is_vlm=traits_flags[0],
        is_moe=traits_flags[1],
        is_hybrid=traits_flags[2],
    )


def _build_validate_train_input(
    recipe: Any,
    traits: Mapping[str, Any],
    host_kind: Any,
    state: Mapping[str, Any],
) -> TrainRulesInput:
    training = state["training"]
    transform = state["transform"]
    trainer_args = state["trainer_args"]
    control = state["control"]
    export = state["export"]
    preserve = state["preserve"]
    ts_obj = state["ts_obj"]
    model_spec = state["model_spec"]
    eff_eval_mode = (
        str(
            _get_attr_or_key(recipe, "eval_mode")
            or _as_mapping(_get_attr_or_key(recipe, "eval")).get("mode")
            or ""
        )
        .strip()
        .lower()
    )
    return TrainRulesInput(
        kind=state["kind"],
        model=str(model_spec) if model_spec is not None else None,
        engine=state["engine"],
        quantization=state["quantization"],
        is_gguf=state["is_gguf"],
        gguf_packed=training.get("gguf_packed"),
        uses_lora=state["lora"] is not None,
        lora_args=state["lora_args"],
        export_mode=state["exp_fmt"],
        use_vllm=state["use_vllm"],
        vllm_mode=state["vllm_mode"],
        offload_layers=training.get("offload_layers"),
        cpu_offload_activations=bool(
            training.get("cpu_offload_activations")
            or (getattr(ts_obj, "cpu_offload_activations", False) if ts_obj is not None else False)
        ),
        gradient_checkpointing=False
        if (
            training.get("gradient_checkpointing") is False
            or trainer_args.get("gradient_checkpointing") is False
        )
        else None,
        rollout_kv_cache=training.get("rollout_kv_cache"),
        qat_scheme=state["qat_scheme"],
        fp8_training=state["fp8_training"],
        packing=bool(
            _schema_bool(training.get("packing")) or _schema_bool(trainer_args.get("packing"))
        ),
        distill_on_policy=_schema_bool(training.get("distill_on_policy")),
        route_flagged=training.get("route_flagged")
        if training.get("route_flagged") is not None
        else (getattr(ts_obj, "route_flagged", None) if ts_obj is not None else None),
        sequential_judge_model=training.get("sequential_judge_model")
        or (getattr(ts_obj, "sequential_judge_model", None) if ts_obj is not None else None),
        gpus=state["gpus"],
        fsdp_enabled=state["fsdp"],
        distributed=training.get("distributed"),
        is_vision=state["is_vision"],
        cast_lm_head_to_fp32=trainer_args.get("cast_lm_head_to_fp32") is True,
        probe_scores_present=_get_attr_or_key(recipe, "probe_scores") is not None,
        per_reward_norm=_is_per_reward_normalization(transform, training, trainer_args, ts_obj),
        bad_sampling=_streamed_gguf_non_neutral_sampling(training, trainer_args, ts_obj),
        multiturn_env=_has_sequential_multiturn_env(transform, trainer_args=trainer_args),
        eval_selection=_has_sequential_eval_selection(
            training, raw_training=ts_obj, trainer_args=trainer_args
        ),
        adaptive_entropy=_has_sequential_adaptive_entropy(training, trainer_args),
        reentrant_true=_explicit_use_reentrant_true(training, trainer_args),
        host_kind=state["eff_host"],
        cc=state["cc"],
        has_merge_back=_get_attr_or_key(transform, "merge_back") is not None,
        prequantized_mlx_adapter_mode=_prequantized_mlx_mode(
            recipe, state["engine"], model_spec, export
        ),
        export_ollama=bool(export.get("ollama")),
        export_targets=(
            export.get("format"),
            export.get("export_format"),
            _get_attr_or_key(recipe, "export_mode"),
        ),
        eval_mode=eff_eval_mode,
        control_enabled=state["ctrl_on"],
        control_active_details=bool(
            control.get("enabled") is True
            or preserve
            or state["adaptive_kl"] is not None
            or state["project_conflicts"]
        ),
        embed_matryoshka=bool(_as_mapping(transform.get("embed")).get("matryoshka_dims")),
        router_candidates=_as_mapping(transform.get("router")).get("candidates"),
        router_fallback=_as_mapping(transform.get("router")).get("fallback"),
        has_harness=bool(transform.get("harness") or transform.get("harnesses")),
        execution_mode=str(
            transform.get("execution_mode") or _get_attr_or_key(recipe, "execution_mode") or ""
        )
        .strip()
        .lower(),
        resume_from_checkpoint=training.get("resume_from_checkpoint")
        if training.get("resume_from_checkpoint") is not None
        else (
            trainer_args.get("resume_from_checkpoint")
            if trainer_args.get("resume_from_checkpoint") is not None
            else (getattr(ts_obj, "resume_from_checkpoint", None) if ts_obj is not None else None)
        ),
        external_vllm_server=bool(
            trainer_args.get("vllm_server_base_url") or os.environ.get("ACTUATOR_VLLM_SERVER")
        ),
        gpu_count=_as_int(getattr(host_kind, "gpu_count", None) if host_kind is not None else None)
        or _as_int(traits.get("gpu_count")),
        explicit_single_gpu=(state["explicit_gpus"] == 1),
        include_full_gguf_checks=True,
    )


def _extract_validate_state(
    recipe: Any, host_kind: str | None, model_traits: Mapping[str, Any] | ModelTraits | None
) -> dict[str, Any]:
    traits = (
        {
            "artifact_kind": model_traits.artifact_kind,
            "model_type": model_traits.model_type,
            "architectures": list(model_traits.architectures),
            "is_moe": model_traits.is_moe,
            "is_mla": model_traits.is_mla,
            "is_hybrid": model_traits.is_hybrid,
            "layer_types": model_traits.layer_types,
            "has_processor": model_traits.has_processor,
            "has_engram": model_traits.has_engram,
            "has_ple": model_traits.has_ple,
            "ple_ngram_size": model_traits.ple_ngram_size,
        }
        if isinstance(model_traits, ModelTraits)
        else dict(model_traits or {})
    )
    host = _normalize_host(host_kind)
    cc = _compute_capability(traits, None)
    if (cc is None) and (host_kind is not None):
        host_caps = getattr(host_kind, "compute_caps", None)
        if host_caps:
            cc = min(host_caps)
    training_raw = _get_attr_or_key(recipe, "training")
    training = _as_mapping(training_raw)
    transform = _as_mapping(_get_attr_or_key(recipe, "transform"))
    trainer_args = _as_mapping(_get_attr_or_key(recipe, "trainer_args"))
    control = _as_mapping(_get_attr_or_key(recipe, "control"))
    export = _as_mapping(_get_attr_or_key(recipe, "export"))
    model_spec = _get_attr_or_key(recipe, "model")
    gguf_file = _get_attr_or_key(recipe, "gguf_file")
    kind = str(transform.get("kind") or "sft").strip().lower().replace("-", "_")
    exp_fmt = (
        str(
            export.get("format")
            or _get_attr_or_key(recipe, "export_mode")
            or ("bundle" if kind == "cartridge" else "adapter")
        )
        .strip()
        .lower()
    )
    is_gguf = (
        traits.get("artifact_kind") == "gguf"
        or training.get("gguf_packed") is True
        or is_gguf_source(
            str(model_spec) if model_spec is not None else None,
            str(gguf_file) if gguf_file is not None else None,
        )
    )
    ts_obj = getattr(recipe, "trainer_settings", None)
    vllm_mode = (
        training.get("vllm_mode")
        if training.get("vllm_mode") is not None
        else (
            trainer_args.get("vllm_mode")
            if trainer_args.get("vllm_mode") is not None
            else (
                getattr(ts_obj, "vllm_mode", None)
                if (ts_obj is not None and getattr(ts_obj, "vllm_mode", None) is not None)
                else ("async" if kind == "mopd" else None)
            )
        )
    )
    use_vllm = _resolve_explicit_use_vllm(
        training.get("use_vllm"),
        trainer_args.get("use_vllm"),
        getattr(ts_obj, "use_vllm", None)
        if (ts_obj is not None and "use_vllm" not in training)
        else None,
        vllm_mode=vllm_mode,
        default_use_vllm=(kind == "mopd"),
    )
    explicit_gpus = _as_int(training.get("gpus") or _get_attr_or_key(recipe, "gpus"))
    gpus = (
        _as_int(
            explicit_gpus
            or traits.get("gpus")
            or traits.get("num_processes")
            or os.environ.get("WORLD_SIZE")
        )
        or 1
    )
    fsdp = bool(
        training.get("fsdp")
        or trainer_args.get("fsdp")
        or trainer_args.get("fsdp_config")
        or traits.get("fsdp_enabled")
        or os.environ.get("ACCELERATE_USE_FSDP")
        or os.environ.get("FSDP_SHARDING_STRATEGY")
    )
    is_vision = _is_vlm(traits) or _has_vision_dataset(transform)
    if is_gguf and not is_vision and not traits and model_spec is not None:
        is_vision = inspect_model_traits(
            str(model_spec), allow_hub=False, gguf_file=str(gguf_file) if gguf_file else None
        ).has_processor
    ctrl_on = bool(control) and bool(control.get("enabled", True))
    preserve = _as_mapping(control.get("preserve") or control.get("preserve_kl")) if ctrl_on else {}
    adaptive_kl = control.get("adaptive_kl") if ctrl_on else None
    project_conflicts = bool(preserve.get("project_conflicts", False))
    safety_anchor = bool(preserve.get("safety_anchor", False))
    kl_active = ctrl_on and (
        float(preserve.get("kl_coef", preserve.get("beta", 0.0)) or 0.0) > 0.0
        or bool(adaptive_kl)
        or safety_anchor
    )
    return {
        "traits": traits,
        "training_raw": training_raw,
        "training": training,
        "transform": transform,
        "trainer_args": trainer_args,
        "control": control,
        "export": export,
        "preserve": preserve,
        "ts_obj": ts_obj,
        "model_spec": model_spec,
        "kind": kind,
        "engine": training.get("engine"),
        "quantization": _get_attr_or_key(recipe, "quantization"),
        "lora": _get_attr_or_key(recipe, "lora"),
        "lora_args": _as_mapping(_get_attr_or_key(recipe, "lora_args")),
        "exp_fmt": exp_fmt,
        "is_gguf": is_gguf,
        "use_vllm": use_vllm,
        "vllm_mode": vllm_mode,
        "qat_scheme": training.get("qat_scheme"),
        "fp8_training": training.get("fp8_training"),
        "gpus": gpus,
        "fsdp": fsdp,
        "is_vision": is_vision,
        "eff_host": _normalize_host(training.get("device")) or host,
        "cc": cc,
        "ctrl_on": ctrl_on,
        "adaptive_kl": adaptive_kl,
        "project_conflicts": project_conflicts,
        "safety_anchor": safety_anchor,
        "kl_active": kl_active,
        "explicit_gpus": explicit_gpus,
    }


def validate_recipe_compatibility(
    recipe: Any,
    *,
    host_kind: str | None = None,
    model_traits: Mapping[str, Any] | ModelTraits | None = None,
    allow_custom_runtime: bool = False,
) -> CompatibilityReport:
    """Validate an :class:`ApplianceRecipe` or plain recipe dict before loading weights."""
    st = _extract_validate_state(recipe, host_kind, model_traits)
    traits = st["traits"]
    training = st["training"]
    transform = st["transform"]
    train_inp = _build_validate_train_input(recipe, traits, host_kind, st)
    hits = [
        *collect_gguf_train_hits(train_inp),
        *collect_offload_and_seq_vllm_hits(train_inp, include_per_reward=True),
        *collect_fp8_qat_mlx_hits(train_inp),
        *collect_specialist_embed_hits(train_inp, include_multigpu=False),
    ]
    if _get_attr_or_key(recipe, "vocab_adapt") is not None:
        hits.extend(
            collect_vocab_adapt_hits(
                _build_vocab_adapt_input(
                    recipe,
                    transform,
                    training,
                    traits,
                    kind=st["kind"],
                    is_gguf=st["is_gguf"],
                    gpus=st["gpus"],
                    fsdp_enabled=st["fsdp"],
                    use_vllm=st["use_vllm"],
                    vllm_mode=st["vllm_mode"],
                )
            )
        )
    shared_inp = _build_shared_optim_input(
        recipe,
        transform,
        training,
        st["training_raw"],
        st["trainer_args"],
        {
            "kind": st["kind"],
            "is_gguf": st["is_gguf"],
            "gpus": st["gpus"],
            "fsdp_enabled": st["fsdp"],
            "effective_host": st["eff_host"],
            "cc": st["cc"],
            "traits_flags": (
                _is_vlm(traits),
                bool(traits.get("is_moe")),
                _is_hybrid_traits(traits),
            ),
        },
    )
    hits.extend([*collect_vllm_sharing_hits(shared_inp), *collect_custom_optim_hits(shared_inp)])
    findings = hits_to_compatibility_findings(hits)
    _append_recipe_compat_specifics(
        findings,
        {
            **st,
            "dtype": str(training.get("dtype") or "").strip().lower(),
            "fused_kl_req": st["preserve"].get("fused", True),
            "allow_custom_runtime": allow_custom_runtime,
        },
    )
    active = [
        b
        for b in (
            _normalize_block(st["kind"]),
            "qat" if st["qat_scheme"] else None,
            "fused_kl"
            if (st["kl_active"] and st["preserve"].get("fused", True) is not False)
            else None,
            "agem" if st["project_conflicts"] else None,
            "safety_anchor" if st["safety_anchor"] else None,
            _normalize_block(f"quantize_{st['exp_fmt']}")
            if st["exp_fmt"] in _TEXT_ONLY_EXPORT_FORMATS
            else None,
        )
        if b
    ]
    return build_compatibility_report(
        findings,
        _canonicalize_blocks(active) if active else CANONICAL_STAGE_ORDER,
        clean_blocks=tuple(active),
    )


def _append_recipe_compat_specifics(
    findings: list[CompatibilityFinding], cfg: Mapping[str, Any]
) -> None:
    kind = cfg["kind"]
    engine = cfg["engine"]
    quantization = cfg["quantization"]
    lora = cfg["lora"]
    qat_scheme = cfg["qat_scheme"]
    export = cfg["export"]
    exp_fmt = cfg["exp_fmt"]
    dtype = cfg["dtype"]
    eff_host = cfg["eff_host"]
    cc = cfg["cc"]
    traits = cfg["traits"]
    kl_active = cfg["kl_active"]
    fused_kl_req = cfg["fused_kl_req"]
    project_conflicts = cfg["project_conflicts"]
    allow_custom_runtime = cfg["allow_custom_runtime"]
    if project_conflicts and not kl_active:
        findings.append(
            _cf(
                ("agem",),
                "agem_without_retain_anchor",
                (
                    "A-GEM gradient conflict projection (control.preserve.project_conflicts: "
                    "true) requires an active retain or KL anchor (kl_coef > 0, adaptive_kl, "
                    "or safety_anchor)."
                ),
                (
                    "Enable --preserve-kl or --adaptive-kl (or safety_anchor), or set "
                    "project_conflicts: false."
                ),
            )
        )
    if project_conflicts and engine == "mlx":
        findings.append(
            _cf(
                ("agem", "mlx"),
                "agem_unsupported_on_mlx",
                (
                    "A-GEM gradient conflict projection (control.preserve.project_conflicts: "
                    "true) is not supported by the Apple Silicon MLX engine (mlx-lm)."
                ),
                "Use the PyTorch/TRL engine, or disable --agem / project_conflicts.",
            )
        )
    if project_conflicts and kind == "grpo":
        findings.append(
            _cf(
                ("agem", "grpo"),
                "agem_unsupported_on_grpo",
                (
                    "A-GEM gradient conflict projection (control.preserve.project_conflicts: "
                    "true) is not supported on GRPO."
                ),
                "Disable --agem / project_conflicts on GRPO, or use SFT/DPO.",
            )
        )
    if _is_vlm(traits) and exp_fmt in _TEXT_ONLY_EXPORT_FORMATS:
        findings.append(
            _cf(
                (f"quantize_{exp_fmt}",),
                "vlm_text_only_export",
                (
                    f"Export format {exp_fmt!r} is text-only and cannot export a "
                    "vision-language model with its processor intact."
                ),
                "Set export.format to 'adapter' or 'merged' for vision-language models.",
            )
        )
    if qat_scheme:
        _check_hardware_scheme(
            str(qat_scheme), host=eff_host, cc=cc, blocks=("qat",), findings=findings
        )
    export_scheme = export.get("scheme")
    if export_scheme:
        _check_hardware_scheme(
            str(export_scheme),
            host=eff_host,
            cc=cc,
            blocks=(f"quantize_{exp_fmt}" if exp_fmt in _TEXT_ONLY_EXPORT_FORMATS else "export",),
            findings=findings,
        )
    if (
        (engine == "mlx" or quantization == "affine4" or exp_fmt == "mlx")
        and eff_host is not None
        and eff_host not in _APPLE_HOSTS
    ):
        findings.append(
            _cf(
                ("mlx",),
                "hardware_mlx_requires_apple_silicon",
                f"MLX training/export requires Apple Silicon (mps); target host is {eff_host!r}.",
                (
                    "Use training.engine: actuator or trl (and quantization: nf4 on CUDA) on "
                    "this host."
                ),
            )
        )
    if quantization == "nf4" and eff_host is not None and eff_host in ("cpu", *_APPLE_HOSTS):
        findings.append(
            _cf(
                ("qlora",),
                "hardware_nf4_requires_cuda",
                f"4-bit NF4 QLoRA requires an NVIDIA CUDA GPU; target host is {eff_host!r}.",
                (
                    "Use quantization: affine4 with training.engine: mlx on Apple Silicon, "
                    "or train without 4-bit NF4 on CPU."
                ),
            )
        )
    if kl_active and fused_kl_req is not False:
        reasons = [
            msg
            for cond, msg in (
                (
                    eff_host in ("cpu", *_APPLE_HOSTS),
                    f"device {eff_host!r} has no CUDA Triton kernel",
                ),
                (dtype == "float16", "float16 GradScaler disables the fused kernel"),
                (
                    lora is None or traits.get("trainable_lm_head") is True,
                    "trainable lm_head (full-weight fine-tuning) requires eager logits",
                ),
            )
            if cond
        ]
        if reasons:
            findings.append(
                _cf(
                    ("fused_kl",),
                    "fused_kl_eager_fallback",
                    (
                        "Fused chunked KL will automatically fall back to eager "
                        f"PreservationAnchor with higher VRAM usage ({'; '.join(reasons)})."
                    ),
                    (
                        "Run LoRA/QLoRA in bfloat16 on CUDA to use the low-VRAM fused KL "
                        "kernel, or keep the safe eager fallback."
                    ),
                    state="degraded",
                )
            )
    quant_list = _normalize_quant_list(export.get("quant_types", export.get("quant")))
    if (
        quant_list
        and not (
            export.get("imatrix") or export.get("calibration_mode") or export.get("calibration")
        )
        and not (export.get("target_vram") is not None or export.get("max_kld") is not None)
    ):
        sub3 = [q for q in quant_list if _is_sub3bit_quant(q)]
        if sub3:
            findings.append(
                _cf(
                    ("quantize_gguf",),
                    "sub3bit_without_imatrix",
                    (
                        f"Sub-3-bit uniform quantization ({', '.join(sub3)}) without imatrix "
                        "calibration risks severe degradation on reasoning and multi-turn "
                        "agents."
                    ),
                    (
                        "Enable --imatrix --calibration-mode assistant-only, or use "
                        "--target-vram for dynamic mixed-precision allocation."
                    ),
                    state="degraded",
                )
            )
    if export.get("drop_subblocks"):
        _check_drop_subblocks(allow_custom_runtime=allow_custom_runtime, findings=findings)
    if export.get("slice_mlp"):
        _check_mlp_slicing(traits, allow_custom_runtime=allow_custom_runtime, findings=findings)
    if export.get("prune_experts") is not None:
        _check_moe_pruning(
            export.get("prune_experts"),
            traits,
            allow_custom_runtime=allow_custom_runtime,
            findings=findings,
        )
    if export.get("trim_vocab") is not None:
        _check_vocab_trim(traits, findings=findings)
