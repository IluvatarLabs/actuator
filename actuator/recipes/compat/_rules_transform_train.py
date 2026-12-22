"""Training and vocabulary-adaptation block validation rules."""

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
    VocabAdaptInput,
    _explicit_use_reentrant_true,
    _has_sequential_adaptive_entropy,
    _has_sequential_eval_selection,
    _has_sequential_multiturn_env,
    _is_per_reward_normalization,
    _read_cartridge_tokenizer_fingerprint,
    _resolve_explicit_use_vllm,
    _streamed_gguf_non_neutral_sampling,
    collect_vocab_adapt_hits,
    hits_to_issues,
)
from actuator.recipes.compat.rules_compose import _check_torchao_scheme_and_hw
from actuator.recipes.compat.traits import (
    ModelTraits,
    _as_int,
    _norm_artifact_kind,
    _schema_bool,
)
from actuator.recipes.contracts import STE_QAT_SCHEMES, CompatIssue, CompatState


def _add(
    issues: list[CompatIssue],
    state: CompatState,
    code: str,
    block: str,
    message: str,
    remedy: str,
    facts: Mapping[str, Any] | None = None,
) -> None:
    issues.append(
        CompatIssue(
            state=state,
            code=code,
            block=block,
            message=message,
            remedy=remedy,
            facts=dict(facts or {}),
        )
    )


def _opt(opts: Mapping[str, Any], fallback: Mapping[str, Any], key: str) -> Any:
    return opts[key] if opts.get(key) is not None else fallback.get(key)


def _build_train_rules_input(
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    *,
    method: str,
    engine: Any,
    uses_mlx: bool,
    uses_lora: bool,
    route_flagged: Any,
) -> tuple[TrainRulesInput, bool, Any]:
    machine = ctx["machine"]
    training_cfg = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
    transform_cfg = opts.get("transform") if isinstance(opts.get("transform"), Mapping) else {}
    trainer_args = opts.get("trainer_args") if isinstance(opts.get("trainer_args"), Mapping) else {}
    engine_args = opts.get("engine_args") if isinstance(opts.get("engine_args"), Mapping) else {}
    export_dict = opts.get("export") if isinstance(opts.get("export"), Mapping) else {}
    lora_args = opts.get("lora_args")
    exp_mode = str(opts.get("export_mode") or export_dict.get("format") or "").strip().lower()
    vllm_mode = _opt(opts, training_cfg, "vllm_mode")
    if vllm_mode is None:
        vllm_mode = trainer_args.get("vllm_mode")
    if vllm_mode is None and method == "mopd":
        vllm_mode = "async"
    use_vllm = _resolve_explicit_use_vllm(
        opts.get("use_vllm"),
        training_cfg.get("use_vllm"),
        trainer_args.get("use_vllm"),
        engine_args.get("use_vllm"),
        opts.get("vllm"),
        vllm_mode=vllm_mode,
        default_use_vllm=(method == "mopd"),
    )
    gpus = _as_int(opts.get("gpus") or training_cfg.get("gpus")) or 1
    fsdp = bool(
        opts.get("fsdp")
        or opts.get("fsdp_offload")
        or training_cfg.get("fsdp")
        or trainer_args.get("fsdp")
        or trainer_args.get("fsdp_config")
    )
    known_min = min(machine.compute_caps_sm) if machine.compute_caps_sm else None
    cc = (known_min // 10, known_min % 10) if known_min is not None else None
    grad_ckpt = (
        opts.get("gradient_checkpointing")
        if "gradient_checkpointing" in opts
        else training_cfg.get("gradient_checkpointing")
    )
    if trainer_args.get("gradient_checkpointing") is False:
        grad_ckpt = False
    preq_mlx = (
        exp_mode
        if (
            uses_mlx
            and _norm_artifact_kind(traits.artifact_kind) == "mlx"
            and opts.get("_export_mode_explicit", True)
            and exp_mode in ("adapter", "lora-gguf")
        )
        else None
    )
    train_inp = TrainRulesInput(
        kind=method,
        model=str(opts.get("model") or traits.source),
        engine=engine,
        quantization=opts.get("quantization"),
        is_gguf=(traits.artifact_kind == "gguf"),
        gguf_packed=_opt(opts, training_cfg, "gguf_packed"),
        uses_lora=uses_lora,
        lora_args=lora_args if isinstance(lora_args, Mapping) else {},
        export_mode=exp_mode,
        use_vllm=use_vllm,
        vllm_mode=vllm_mode,
        offload_layers=_opt(opts, training_cfg, "offload_layers"),
        cpu_offload_activations=bool(_opt(opts, training_cfg, "cpu_offload_activations")),
        gradient_checkpointing=grad_ckpt,
        rollout_kv_cache=_opt(opts, training_cfg, "rollout_kv_cache"),
        qat_scheme=opts.get("qat_scheme"),
        fp8_training=_opt(opts, training_cfg, "fp8_training"),
        packing=bool(
            _schema_bool(_opt(opts, training_cfg, "packing"))
            or _schema_bool(trainer_args.get("packing"))
        ),
        distill_on_policy=_schema_bool(_opt(opts, training_cfg, "distill_on_policy")),
        route_flagged=route_flagged if route_flagged else None,
        optim=opts.get("optim") or training_cfg.get("optim") or trainer_args.get("optim"),
        sequential_judge_model=opts.get("sequential_judge_model")
        or training_cfg.get("sequential_judge_model"),
        gpus=gpus,
        fsdp_enabled=fsdp,
        distributed=opts.get("distributed") or training_cfg.get("distributed"),
        is_vision=traits.has_processor or _has_vision_dataset(transform_cfg, opts=opts),
        cast_lm_head_to_fp32=trainer_args.get("cast_lm_head_to_fp32") is True,
        probe_scores_present=opts.get("probe_scores") is not None,
        per_reward_norm=_is_per_reward_normalization(
            transform_cfg, opts, training_cfg, trainer_args
        ),
        bad_sampling=_streamed_gguf_non_neutral_sampling(opts, training_cfg, trainer_args),
        multiturn_env=_has_sequential_multiturn_env(
            transform_cfg, opts=opts, trainer_args=trainer_args
        ),
        eval_selection=_has_sequential_eval_selection(
            training_cfg, opts=opts, trainer_args=trainer_args
        ),
        adaptive_entropy=_has_sequential_adaptive_entropy(opts, training_cfg, trainer_args),
        reentrant_true=_explicit_use_reentrant_true(opts, training_cfg, trainer_args),
        host_kind=machine.kind,
        cc=cc,
        sm_unknown=(machine.min_compute_cap_sm is None),
        has_merge_back=transform_cfg.get("merge_back") is not None
        or opts.get("merge_back") is not None,
        prequantized_mlx_adapter_mode=preq_mlx,
        export_ollama=bool(export_dict.get("ollama") or opts.get("ollama")),
        export_targets=(
            opts.get("export_mode"),
            opts.get("format"),
            opts.get("export_format"),
            export_dict.get("format"),
            export_dict.get("export_format"),
        ),
        include_full_gguf_checks=True,
    )
    return train_inp, use_vllm, vllm_mode


def _val_train(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    training_cfg = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
    control_cfg = opts.get("control") if isinstance(opts.get("control"), Mapping) else {}
    transform_cfg = opts.get("transform") if isinstance(opts.get("transform"), Mapping) else {}
    raw_method = (
        (transform_cfg.get("kind") or opts.get("method") or opts.get("kind") or "sft")
        if transform_cfg
        else (opts.get("method") or opts.get("kind") or "sft")
    )
    method = (
        "circuit_breaker"
        if str(raw_method).strip().lower() == "circuit-breaker"
        else str(raw_method).strip().lower()
    )
    quant = opts.get("quantization")
    qat = opts.get("qat_scheme")
    engine = _opt(opts, training_cfg, "engine")
    uses_mlx = engine == "mlx" or quant == "affine4"
    lora_opt = opts.get("lora")
    lora_args = opts.get("lora_args")
    uses_lora = (
        lora_opt is True
        or (isinstance(lora_opt, Mapping) and bool(lora_opt))
        or (isinstance(lora_args, Mapping) and bool(lora_args))
    )
    route_flagged = (
        opts.get("route_flagged")
        or training_cfg.get("route_flagged")
        or control_cfg.get("route_flagged")
        or transform_cfg.get("route_flagged")
    )
    train_inp, use_vllm, vllm_mode = _build_train_rules_input(
        traits,
        opts,
        ctx,
        method=method,
        engine=engine,
        uses_mlx=uses_mlx,
        uses_lora=uses_lora,
        route_flagged=route_flagged,
    )
    hits = [
        *collect_gguf_train_hits(train_inp),
        *collect_offload_and_seq_vllm_hits(
            train_inp, include_per_reward=True, include_custom_opt_seq=True
        ),
        *collect_fp8_qat_mlx_hits(train_inp),
    ]
    if method == "cartridge":
        hits.extend(
            collect_specialist_embed_hits(
                TrainRulesInput(
                    kind="cartridge",
                    engine="mlx" if engine == "mlx" else None,
                    use_vllm=use_vllm,
                    vllm_mode=vllm_mode,
                    export_ollama=train_inp.export_ollama,
                    export_targets=train_inp.export_targets,
                )
            )
        )
    if opts.get("vocab_adapt") not in (None, False):
        hits.extend(
            _collect_block_vocab_adapt(
                traits,
                opts,
                ctx,
                method=method,
                use_vllm=use_vllm,
                vllm_mode=vllm_mode,
                is_train_block=True,
            )
        )
    issues.extend(hits_to_issues(hits, block))
    _val_train_tail(
        block,
        traits,
        opts,
        ctx,
        issues,
        method=method,
        quant=quant,
        qat=qat,
        engine=engine,
        uses_mlx=uses_mlx,
        uses_lora=uses_lora,
        route_flagged=route_flagged,
    )


def _val_train_tail(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
    **kw: Any,
) -> None:
    machine = ctx["machine"]
    os_name = ctx["os_name"]
    arch_name = ctx["arch_name"]
    training_cfg = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
    trainer_args = opts.get("trainer_args") if isinstance(opts.get("trainer_args"), Mapping) else {}
    engine_args = opts.get("engine_args") if isinstance(opts.get("engine_args"), Mapping) else {}
    method = kw["method"]
    quant = kw["quant"]
    qat = kw["qat"]
    engine = kw["engine"]
    uses_mlx = kw["uses_mlx"]
    uses_lora = kw["uses_lora"]
    route_flagged = kw["route_flagged"]
    qat_warmup = _opt(opts, training_cfg, "qat_warmup_steps")
    if qat_warmup is not None:
        if isinstance(qat_warmup, bool) or not isinstance(qat_warmup, int) or qat_warmup < 0:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                f"`train.qat_warmup_steps` must be a non-negative integer, got {qat_warmup!r}.",
                "Set `qat_warmup_steps` to 0 or a positive integer.",
                {"field": "qat_warmup_steps", "value": qat_warmup},
            )
        elif qat_warmup > 0 and qat is None:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                "`train.qat_warmup_steps` requires `qat_scheme` to be set.",
                "Set `qat_scheme` alongside `qat_warmup_steps`, or remove `qat_warmup_steps`.",
                {"field": "qat_warmup_steps", "value": qat_warmup},
            )
    if quant is not None and quant not in ("nf4", "affine4") and qat is not None:
        _add(
            issues,
            "incompatible",
            "qlora_qat_conflict",
            block,
            (
                f"QLoRA (`quantization: {quant}`) cannot be combined with fake-quant QAT "
                f"(`qat_scheme: {qat}`)."
            ),
            (
                "Remove `quantization` to run QAT on 16-bit weights, or remove `qat_scheme` "
                "to run QLoRA."
            ),
            {"quantization": quant, "qat_scheme": qat},
        )
    if route_flagged:
        if uses_lora:
            _add(
                issues,
                "incompatible",
                "graft_lora_incompatible",
                block,
                "Gradient routing (GRAFT / `route_flagged`) cannot be combined with LoRA adapters.",
                "Use GRAFT's `mlp_branch` adapter mode instead of `lora`.",
                {"route_flagged": route_flagged},
            )
        gpus_v = opts.get("gpus") or training_cfg.get("gpus")
        dist_v = opts.get("distributed") or training_cfg.get("distributed")
        g_conf = [
            lbl
            for cond, lbl in (
                (
                    bool(
                        opts.get("vllm")
                        or training_cfg.get("use_vllm")
                        or engine_args.get("use_vllm")
                    ),
                    "vllm",
                ),
                (
                    bool(
                        opts.get("async_grpo")
                        or training_cfg.get("async_grpo")
                        or trainer_args.get("async_grpo")
                    ),
                    "async_grpo",
                ),
                (
                    (isinstance(gpus_v, int) and gpus_v > 1) or dist_v in ("ddp", "fsdp", "fsdp2"),
                    "ddp",
                ),
                (uses_mlx, "mlx"),
            )
            if cond
        ]
        if g_conf:
            _add(
                issues,
                "incompatible",
                "graft_runtime_incompatible",
                block,
                (
                    "Gradient routing (GRAFT / `route_flagged`) is supported only on "
                    f"single-GPU CUDA PyTorch sync GRPO/SFT, not with {', '.join(g_conf)}."
                ),
                "Run GRAFT on a single CUDA GPU with synchronous PyTorch GRPO/SFT.",
                {"route_flagged": route_flagged, "conflicts": g_conf},
            )
    if uses_mlx and (method in ("circuit_breaker", "simpo") or bool(route_flagged)):
        what = "graft" if (route_flagged and method not in ("circuit_breaker", "simpo")) else method
        _add(
            issues,
            "incompatible",
            "mlx_behavioral_unsupported",
            block,
            f"`{what}` is not supported on Apple Silicon MLX (`engine: mlx`).",
            "Use a CUDA host (`engine: actuator`), or use `dpo` or `orpo` on MLX.",
            {"engine": engine or "mlx", "method": method, "graft": bool(route_flagged)},
        )
    if uses_mlx:
        if (traits.model_type or "").lower() == "qwen3_5_text":
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                (
                    "Apple Silicon MLX training (`engine: mlx`) does not yet support "
                    "converted `qwen3_5_text` hybrid models."
                ),
                (
                    "Train the converted hybrid model on a CUDA GPU with `engine: actuator` "
                    "or `trl`, or export to MLX for inference."
                ),
                {"model_type": traits.model_type, "engine": engine or "mlx"},
            )
        if machine.kind != "mps" and not (os_name == "darwin" and arch_name == "arm64"):
            _add(
                issues,
                "incompatible",
                "engine_unavailable",
                block,
                (
                    "MLX training (`engine: mlx` / `quantization: affine4`) requires an "
                    f"Apple Silicon Mac, not {os_name}/{machine.kind}."
                ),
                "Use `engine: actuator` on CUDA/CPU or run on Apple Silicon.",
                {"engine": engine, "quantization": quant},
            )
    if qat is not None:
        qat_low = str(qat).strip().lower()
        if qat_low not in STE_QAT_SCHEMES:
            if qat_low in {"nvfp4", "mxfp4", "mxfp8"} and engine not in {None, "actuator", "trl"}:
                _add(
                    issues,
                    "incompatible",
                    "engine_unavailable",
                    block,
                    (
                        f"Blackwell microscaling QAT (`qat_scheme: {qat_low}`) requires `engine: "
                        f"actuator` or `trl`, not {engine!r}."
                    ),
                    "Set `engine: actuator` (or `trl`) for Blackwell QAT.",
                    {"qat_scheme": qat_low, "engine": engine},
                )
            _check_torchao_scheme_and_hw(
                issues,
                block=block,
                scheme=qat_low,
                machine=machine,
                os_name=os_name,
                arch_name=arch_name,
                is_qat=True,
            )


def _collect_block_vocab_adapt(
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    *,
    method: str | None,
    use_vllm: bool,
    vllm_mode: Any,
    is_train_block: bool,
) -> list[Any]:
    tr = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
    exp = opts.get("export") if isinstance(opts.get("export"), Mapping) else {}
    ta = opts.get("trainer_args") if isinstance(opts.get("trainer_args"), Mapping) else {}
    ev = opts.get("evaluation") if isinstance(opts.get("evaluation"), Mapping) else {}
    can = ev.get("canary") or opts.get("canary") or ()
    can_set = (
        {str(can).strip().lower()}
        if isinstance(can, str)
        else ({str(c).strip().lower() for c in can} if isinstance(can, Sequence) else set())
    )
    va_after = opts.get("after_stage")
    if not is_train_block and va_after is None:
        if traits.artifact_kind in ("gguf", "compressed-tensors", "torchao", "mlx"):
            va_after = "quantize"
        elif traits.artifact_kind == "peft-adapter":
            va_after = "core_train"
    return collect_vocab_adapt_hits(
        VocabAdaptInput(
            vocab_adapt=opts.get("vocab_adapt")
            if (is_train_block or isinstance(opts.get("vocab_adapt"), Mapping))
            else opts,
            is_gguf=bool(
                traits.artifact_kind == "gguf"
                or opts.get("is_gguf")
                or tr.get("gguf_packed") is True
            ),
            engine=opts.get("engine") or tr.get("engine"),
            quantization=opts.get("quantization"),
            gpus=int(
                _as_int(opts.get("gpus") or tr.get("gpus") or os.environ.get("WORLD_SIZE")) or 1
            ),
            fsdp_enabled=bool(
                opts.get("fsdp")
                or tr.get("fsdp")
                or ta.get("fsdp")
                or ta.get("fsdp_config")
                or os.environ.get("ACCELERATE_USE_FSDP")
                or os.environ.get("FSDP_SHARDING_STRATEGY")
            ),
            distributed=bool(opts.get("distributed") or tr.get("distributed")),
            export_mode=str(
                exp.get("format")
                or opts.get("export_mode")
                or opts.get("export_format")
                or "adapter"
            ),
            has_hashed_ple=bool(traits.has_ple or opts.get("has_hashed_ple")),
            ple_ngram_size=opts.get("ple_ngram_size")
            if opts.get("ple_ngram_size") is not None
            else traits.ple_ngram_size,
            use_vllm=use_vllm,
            vllm_mode=vllm_mode,
            transform_kind=method,
            teacher_model_kind=opts.get("teacher_model_kind") or tr.get("teacher_model_kind"),
            distill_teacher_source=opts.get("distill_teacher_source")
            or tr.get("distill_teacher_source"),
            cartridge_present=bool(opts.get("cartridge") or method == "cartridge"),
            cartridge_tokenizer_fingerprint=opts.get("cartridge_tokenizer_fingerprint")
            or _read_cartridge_tokenizer_fingerprint(opts.get("cartridge")),
            adapted_tokenizer_fingerprint=opts.get("adapted_tokenizer_fingerprint"),
            after_stage=va_after,
            has_prior_train=ctx["has_prior_train"],
            tokenizer_source=opts.get("tokenizer") or traits.source,
            tokenizer_type=opts.get("tokenizer_type"),
            init_adapter_path=opts.get("init_adapter_path") or opts.get("init_adapter"),
            safety_audit=bool(
                opts.get("safety_audit") or ev.get("safety_audit") or ("safety" in can_set)
            ),
            epistemic=bool(opts.get("epistemic") or ev.get("epistemic") or ("science" in can_set)),
            has_lora=(opts.get("lora") is not None and opts.get("lora") is not False)
            if "lora" in opts
            else None,
            optim=opts.get("optim") or tr.get("optim"),
            route_flagged=bool(opts.get("route_flagged") or tr.get("route_flagged")),
        )
    )


def _val_vocab_adapt(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    tr = opts.get("training") if isinstance(opts.get("training"), Mapping) else {}
    ta = opts.get("trainer_args") if isinstance(opts.get("trainer_args"), Mapping) else {}
    hits = _collect_block_vocab_adapt(
        traits,
        opts,
        ctx,
        method=opts.get("transform_kind") or opts.get("method"),
        use_vllm=bool(opts.get("use_vllm") or tr.get("use_vllm") or ta.get("use_vllm")),
        vllm_mode=opts.get("vllm_mode") or tr.get("vllm_mode") or ta.get("vllm_mode"),
        is_train_block=False,
    )
    issues.extend(hits_to_issues(hits, block))
