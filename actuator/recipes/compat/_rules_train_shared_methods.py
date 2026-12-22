"""Shared input contracts and method-specific rules for specialists, embeddings, and distillation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.recipes.compat._rules_vllm_optim import _validate_uni_mopd_adapters_preload
from actuator.recipes.compat.traits import _as_int
from actuator.recipes.contracts import _rule_hit as _hit
from actuator.recipes.contracts import _RuleHit

_SDFT_ONLY_KINDS = frozenset(("self-distill", "self_distill", "sdft", "opsd"))
_SELF_DISTILL_KINDS = _SDFT_ONLY_KINDS | frozenset(("sdpo",))


@dataclass(frozen=True)
class TrainRulesInput:
    kind: str
    model: str | None = None
    engine: str | None = None
    quantization: str | None = None
    is_gguf: bool = False
    gguf_packed: Any = None
    uses_lora: bool = False
    lora_args: Mapping[str, Any] = field(default_factory=dict)
    export_mode: str = "adapter"
    use_vllm: bool = False
    vllm_mode: str | None = None
    offload_layers: Any = None
    cpu_offload_activations: bool = False
    gradient_checkpointing: Any = None
    rollout_kv_cache: Any = None
    qat_scheme: Any = None
    qat_warmup_steps: Any = None
    fp8_training: Any = None
    packing: bool = False
    distill_on_policy: bool = False
    route_flagged: Any = None
    optim: str | None = None
    sequential_judge_model: Any = None
    gpus: int = 1
    fsdp_enabled: bool = False
    distributed: str | None = None
    is_vision: bool = False
    cast_lm_head_to_fp32: bool = False
    probe_scores_present: bool = False
    per_reward_norm: bool = False
    bad_sampling: Mapping[str, Any] = field(default_factory=dict)
    multiturn_env: bool = False
    eval_selection: bool = False
    adaptive_entropy: bool = False
    reentrant_true: bool = False
    host_kind: str | None = None
    cc: tuple[int, int] | None = None
    sm_unknown: bool = False
    has_merge_back: bool = False
    prequantized_mlx_adapter_mode: str | None = None
    model_type: str | None = None
    export_ollama: bool = False
    export_targets: tuple[str, ...] = ()
    eval_mode: str = ""
    control_enabled: bool = False
    control_active_details: bool = False
    embed_matryoshka: bool = False
    router_candidates: Sequence[Any] | None = None
    router_fallback: Any = None
    has_harness: bool = False
    execution_mode: str = ""
    resume_from_checkpoint: Any = None
    external_vllm_server: bool = False
    gpu_count: int | None = None
    explicit_single_gpu: bool = False
    include_full_gguf_checks: bool = True
    turn_off_vllm_set: Mapping[str, Any] = field(
        default_factory=lambda: {"use_vllm": False, "vllm_mode": None}
    )


def collect_specialist_embed_hits(
    inp: TrainRulesInput, *, include_multigpu: bool = False
) -> list[_RuleHit]:
    """Single canonical evaluator for ``embed``, ``rerank``, ``decision``, ``router``, ``cartridge``, ``reward_head``."""
    hits: list[_RuleHit] = []
    if inp.kind in ("embed", "rerank"):
        if inp.engine in ("mlx", "unsloth"):
            hits.append(
                _hit(
                    "embed_rerank_engine_unsupported",
                    f"transform:{inp.kind}",
                    f"engine:{inp.engine}",
                    (
                        f"`transform.kind: {inp.kind}` trains through sentence-transformers "
                        f"on PyTorch and does not support `training.engine: {inp.engine}`."
                    ),
                    "Use training.engine: actuator or trl.",
                    recipe_compat_code="embed_rerank_unsupported_engine",
                    blocks=(inp.kind, inp.engine),
                    remedies=({"set": {"engine": "actuator"}, "label": "Use Actuator's engine"},),
                )
            )
        if inp.quantization in ("nf4", "affine4") and not inp.uses_lora:
            hits.append(
                _hit(
                    "embed_rerank_quantized_requires_lora",
                    f"transform:{inp.kind}",
                    f"quantization:{inp.quantization}",
                    (
                        f"`transform.kind: {inp.kind}` with `quantization: {inp.quantization}"
                        "` requires a LoRA adapter (`lora:`)."
                    ),
                    "Add a `lora:` block (or `--lora-r 16`), or drop 4-bit quantization.",
                    blocks=(inp.kind, "qlora"),
                    remedies=(
                        {"set": {"lora_r": 16}, "label": "Use LoRA (rank 16)"},
                        {"set": {"quant": None}, "label": "Train in full precision"},
                    ),
                )
            )
        if inp.kind == "rerank" and inp.embed_matryoshka:
            hits.append(
                _hit(
                    "matryoshka_only_for_embed",
                    "transform:rerank",
                    "matryoshka_dims",
                    (
                        "`transform.embed.matryoshka_dims` applies only to bi-encoder "
                        "embeddings (`transform.kind: embed`), not rerankers."
                    ),
                    "Remove matryoshka_dims, or switch to transform.kind: embed.",
                    blocks=("rerank", "matryoshka"),
                    remedies=(
                        {"set": {"matryoshka_dims": ""}, "label": "Clear Matryoshka dimensions"},
                    ),
                )
            )
        if inp.control_enabled and inp.control_active_details:
            hits.append(
                _hit(
                    "embed_rerank_control_unsupported",
                    f"transform:{inp.kind}",
                    "control",
                    (
                        "Generative KL/A-GEM control hooks are not supported on "
                        f"`transform.kind: {inp.kind}`."
                    ),
                    "Remove the control: block (or set control.enabled: false).",
                    blocks=("control", inp.kind),
                    remedies=(
                        {
                            "set": {"preserve_kl": None, "adaptive_kl": None, "agem": False},
                            "label": "Turn off KL / A-GEM hooks",
                        },
                    ),
                )
            )
        if include_multigpu and inp.eval_mode == "strict":
            hits.append(
                _hit(
                    "embed_rerank_strict_eval_unsupported",
                    f"transform:{inp.kind}",
                    "eval_mode:strict",
                    (
                        f"`transform.kind: {inp.kind}` does not support `eval_mode: strict` "
                        "(--verify-export)."
                    ),
                    "Use --eval fast (the default) or --no-eval.",
                    blocks=(inp.kind, "eval_strict"),
                    remedies=({"set": {"verify_export": False}, "label": "Use fast Verdict"},),
                )
            )
        if include_multigpu and (inp.fsdp_enabled or inp.gpus > 1):
            hits.append(
                _hit(
                    "embed_rerank_multi_gpu_unsupported",
                    f"transform:{inp.kind}",
                    f"distributed:gpus={inp.gpus}",
                    f"`transform.kind: {inp.kind}` trains on one GPU in this release.",
                    "Train with --gpus 1.",
                    blocks=(inp.kind, "distributed"),
                    remedies=({"set": {"gpus": 1}, "label": "Train on one graphics card"},),
                )
            )
    elif inp.kind in ("decision", "router", "cartridge", "reward_head"):
        _append_specialist_hits(inp, hits, include_multigpu=include_multigpu)
    return hits


def _append_specialist_hits(
    inp: TrainRulesInput, hits: list[_RuleHit], *, include_multigpu: bool
) -> None:
    if inp.engine in ("mlx", "unsloth"):
        hits.append(
            _hit(
                "specialist_engine_unsupported",
                f"transform:{inp.kind}",
                f"engine:{inp.engine}",
                (
                    f"`transform.kind: {inp.kind}` runs frozen-backbone feature extraction on "
                    f"PyTorch and does not support `training.engine: {inp.engine}`."
                ),
                "Use training.engine: actuator or trl (or leave it unset).",
                recipe_compat_code="specialist_unsupported_engine",
                block_issue_code="cartridge_mlx_unsupported"
                if (inp.kind == "cartridge" and inp.engine == "mlx")
                else "engine_unavailable",
                blocks=(inp.kind, inp.engine),
                remedies=({"set": {"engine": "actuator"}, "label": "Use Actuator's engine"},),
                facts={"method": inp.kind, "engine": inp.engine},
            )
        )
    if inp.uses_lora:
        hits.append(
            _hit(
                "specialist_lora_unsupported",
                f"transform:{inp.kind}",
                "lora",
                f"`transform.kind: {inp.kind}` trains a frozen-backbone head without LoRA weights.",
                "Remove the `lora:` block.",
                blocks=(inp.kind, "lora"),
                remedies=({"set": {"lora_r": None}, "label": "Remove LoRA"},),
            )
        )
    if inp.quantization in ("nf4", "affine4"):
        hits.append(
            _hit(
                "specialist_quantization_unsupported",
                f"transform:{inp.kind}",
                f"quantization:{inp.quantization}",
                (
                    f"`transform.kind: {inp.kind}` extracts frozen hidden states in native "
                    f"precision and does not support `quantization: {inp.quantization}`."
                ),
                "Remove `quantization:` from the recipe.",
                blocks=(inp.kind, inp.quantization),
                remedies=({"set": {"quant": None}, "label": "Use full-precision frozen backbone"},),
            )
        )
    if inp.control_enabled and inp.control_active_details:
        hits.append(
            _hit(
                "specialist_control_unsupported",
                f"transform:{inp.kind}",
                "control",
                (
                    "Generative KL/A-GEM control hooks are not supported on `transform.kind: "
                    f"{inp.kind}`."
                ),
                "Remove the control: block (or set control.enabled: false).",
                blocks=("control", inp.kind),
                remedies=(
                    {
                        "set": {"preserve_kl": None, "adaptive_kl": None, "agem": False},
                        "label": "Turn off KL / A-GEM hooks",
                    },
                ),
            )
        )
    if inp.eval_mode == "strict":
        hits.append(
            _hit(
                "specialist_strict_eval_unsupported",
                f"transform:{inp.kind}",
                "eval_mode:strict",
                (
                    f"`transform.kind: {inp.kind}` does not support `eval.mode: strict` "
                    "(--verify-export)."
                ),
                "Use eval.mode: fast (the default) or eval.mode: none.",
                blocks=(inp.kind, "eval_strict"),
                remedies=({"set": {"verify_export": False}, "label": "Use fast Verdict"},),
            )
        )
    if include_multigpu and (inp.fsdp_enabled or inp.gpus > 1):
        hits.append(
            _hit(
                "specialist_multi_gpu_unsupported",
                f"transform:{inp.kind}",
                f"distributed:gpus={inp.gpus}",
                f"`transform.kind: {inp.kind}` trains on a single GPU or CPU.",
                "Train with --gpus 1.",
                blocks=(inp.kind, "distributed"),
                remedies=({"set": {"gpus": 1}, "label": "Train on one GPU"},),
            )
        )
    if inp.kind == "cartridge":
        from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

        bad = unsupported_cartridge_export_targets(*inp.export_targets, ollama=inp.export_ollama)
        if bad:
            hits.append(
                _hit(
                    "cartridge_unsupported_target",
                    "transform:cartridge",
                    f"export:{bad[0]}",
                    (
                        "`transform.kind: cartridge` does not support export/serving target "
                        f"{bad[0]!r}; soft-prompt cartridges support Hugging Face "
                        "inputs_embeds serving only."
                    ),
                    (
                        "Set `export.format: bundle` and load via "
                        "`actuator.load_cartridge(...)` with Hugging Face `inputs_embeds`."
                    ),
                    blocks=("cartridge", bad[0]),
                    remedies=({"set": {"export_format": "bundle"}, "label": "Save as bundle"},),
                    facts={"method": "cartridge", "target": bad[0], "targets": bad},
                )
            )
        if inp.use_vllm or inp.vllm_mode is not None:
            hits.append(
                _hit(
                    "cartridge_vllm_unsupported",
                    "transform:cartridge",
                    "vllm",
                    (
                        "`transform.kind: cartridge` does not support vLLM serving or "
                        "rollouts; soft-prompt cartridges support Hugging Face inputs_embeds "
                        "serving only."
                    ),
                    "Set `training.use_vllm: false` and omit `training.vllm_mode`.",
                    blocks=("cartridge", "vllm"),
                    remedies=({"set": {"use_vllm": False}, "label": "Turn off vLLM"},),
                    facts={"method": "cartridge", "use_vllm": True},
                )
            )
    if (
        inp.kind == "router"
        and isinstance(inp.router_candidates, Sequence)
        and not isinstance(inp.router_candidates, (str, bytes))
    ):
        if len(set(inp.router_candidates)) < 2:
            hits.append(
                _hit(
                    "router_too_few_candidates",
                    "router",
                    "candidates",
                    "Router requires at least 2 distinct candidate models.",
                    "List >= 2 models in transform.router.candidates.",
                    blocks=("router", "candidates"),
                )
            )
        if inp.router_fallback is not None and inp.router_fallback not in inp.router_candidates:
            hits.append(
                _hit(
                    "router_fallback_not_in_candidates",
                    "router",
                    "fallback",
                    (
                        f"transform.router.fallback {inp.router_fallback!r} must be listed in "
                        "transform.router.candidates."
                    ),
                    "Set transform.router.fallback to one of transform.router.candidates.",
                    blocks=("router", "fallback"),
                )
            )


@dataclass(frozen=True)
class DistillRulesInput:
    kind: str
    on_policy_flag: bool = False
    engine: str = ""
    quantization: Any = None
    use_vllm: Any = None
    vllm_mode: str = ""
    use_liger_kernel: bool = False
    max_staleness: Any = None
    ext_student_url: str = ""
    has_teacher_urls: bool = False
    has_managed_teachers: bool = False
    beta: float | None = None
    teacher_top_k: int | None = None
    has_reward: bool = False
    has_env: bool = False
    include_environment_feedback: bool = False
    distillation_weight: float | None = None
    has_harness: bool = False
    distillation_mode: str | None = None
    distillation_topk: Any = None
    use_teacher_server: bool = False
    teacher_model_kind: str = "ema"
    lora_enabled: bool = True
    lora_args: Mapping[str, Any] = field(default_factory=dict)
    skald_enabled: bool = False
    skald_dir: Any = None
    skald_tilt: float | None = None
    skald_adv_gate: bool = False
    uni_adapters: tuple[Any, ...] = ()
    uni_merge_method: str = "svd"
    uni_target_rank: int | None = None
    student_model: str | None = None
    target_acl_scope: str | None = None
    has_teacher_models: bool = False
    fsdp_enabled: bool = False
    is_vlm: bool = False
    is_thinking: bool = False
    check_mopd_gpus: bool = False
    too_few_mopd_gpus: bool = False
    min_mopd_gpus: int = 2
    hw_label: str = "unknown"


def collect_distill_hits(inp: DistillRulesInput) -> list[_RuleHit]:
    """Single canonical evaluator for MOPD, SDPO, SDFT/self_distill, SKALD, Uni-MOPD, and multi-teacher distill."""
    hits: list[_RuleHit] = []
    if inp.kind == "mopd":
        _append_mopd_hits(inp, hits)
    if inp.kind == "sdpo":
        _append_sdpo_hits(inp, hits)
    if inp.kind in ("sdft", "self_distill", "self-distill", "opsd", "sdpo"):
        outside = [
            k for k in ("modules_to_save", "trainable_token_indices") if inp.lora_args.get(k)
        ]
        if inp.lora_args.get("use_dora") is True:
            outside.append("use_dora")
        if inp.lora_args.get("bias") not in (None, "none"):
            outside.append(f"bias: {inp.lora_args.get('bias')}")
        if inp.teacher_model_kind == "ema" and inp.lora_enabled and outside:
            code = (
                "sdpo_ema_needs_plain_lora"
                if inp.kind == "sdpo"
                else "self_distill_ema_needs_plain_lora"
            )
            hits.append(
                _hit(
                    code,
                    f"{inp.kind}:ema",
                    "lora_args",
                    (
                        "The moving-average teacher (teacher_model_kind: ema) is kept as a "
                        "second LoRA adapter, and lora_args trains weights outside plain "
                        f"LoRA matrices ({', '.join(outside)})."
                    ),
                    "Set teacher_model_kind: base or live, or drop those lora_args.",
                    remedies=(
                        {
                            "set": {"teacher_model_kind": "base"},
                            "label": "Use the starting model as teacher",
                        },
                        {
                            "set": {"teacher_model_kind": "live"},
                            "label": "Use the current model as teacher",
                        },
                    ),
                )
            )
    _append_skald_uni_mt_hits(inp, hits)
    return hits


def _append_mopd_hits(inp: DistillRulesInput, hits: list[_RuleHit]) -> None:
    if inp.check_mopd_gpus and inp.too_few_mopd_gpus:
        hits.append(
            _hit(
                "mopd_requires_two_cuda_gpus",
                "transform:mopd",
                f"hardware:{inp.hw_label}",
                (
                    "Multi-server on-policy distillation (transform.kind: mopd) requires at "
                    f"least {inp.min_mopd_gpus} NVIDIA CUDA GPU(s); target host is "
                    f"{inp.hw_label}."
                ),
                (
                    "Run on a host with 2 or more NVIDIA CUDA GPUs, or use single-GPU "
                    "on-policy distill."
                ),
            )
        )
    bad_stale = inp.max_staleness is not None and (
        isinstance(inp.max_staleness, bool)
        or _as_int(inp.max_staleness) is None
        or (_as_int(inp.max_staleness) or 0) < 0
    )
    reasons = [
        msg
        for cond, msg in (
            (
                inp.use_liger_kernel,
                "use_liger_kernel: true is incompatible with AsyncDistillationTrainer",
            ),
            (bad_stale, f"max_staleness must be an integer >= 0 (got {inp.max_staleness!r})"),
            (
                inp.use_vllm is False or (bool(inp.vllm_mode) and inp.vllm_mode != "async"),
                "MOPD requires training.use_vllm: true and training.vllm_mode: async",
            ),
            (
                inp.engine in ("mlx", "unsloth"),
                f"training.engine: {inp.engine} does not run MOPD (use actuator or trl)",
            ),
            (
                inp.quantization is not None and str(inp.quantization).strip() != "",
                (
                    f"quantization: {inp.quantization} is incompatible with MOPD (16-bit vLLM "
                    "student server mismatch)"
                ),
            ),
            (
                bool(inp.ext_student_url) and inp.has_managed_teachers and not inp.has_teacher_urls,
                (
                    "external vllm_server_base_url with teacher_models/teacher_model "
                    "requires teacher_server_urls"
                ),
            ),
        )
        if cond
    ]
    if reasons:
        hits.append(
            _hit(
                "mopd_runtime_requirements",
                "mopd",
                "runtime",
                "MOPD runtime constraint violated: " + "; ".join(reasons) + ".",
                (
                    "Set use_liger_kernel: false, max_staleness >= 0, use_vllm: true, "
                    "vllm_mode: async, engine: actuator or trl, drop quantization, and "
                    "supply matching server URLs."
                ),
            )
        )
    eff_top_k = inp.teacher_top_k if inp.teacher_top_k is not None else 8
    if inp.beta is not None and abs(inp.beta - 1.0) < 1e-9 and eff_top_k > 1:
        hits.append(
            _hit(
                "mopd_beta_support_advisory",
                "mopd",
                "beta:1.0",
                (
                    f"MOPD with beta=1.0 and teacher_top_k={eff_top_k} narrows TRL "
                    "AsyncDistillationTrainer's support to the single realized token (width "
                    "1), ignoring teacher_top_k > 1."
                ),
                (
                    "Use beta=0.0 (forward KL) to score all teacher_top_k tokens, or set "
                    "teacher_top_k=1 when using beta=1.0."
                ),
                state="degraded",
                blocks_run=False,
                overridable=True,
                spec_label="Degraded (Caveat)",
            )
        )


def _append_sdpo_hits(inp: DistillRulesInput, hits: list[_RuleHit]) -> None:
    if not (inp.has_reward or inp.has_env or inp.include_environment_feedback or inp.skald_enabled):
        hits.append(
            _hit(
                "sdpo_requires_reward_or_feedback",
                "sdpo",
                "reward",
                (
                    "SDPO requires transform.reward, transform.environment, "
                    "include_environment_feedback: true, or skald_enabled: true."
                ),
                (
                    "Set reward (for example 'env:math-verify'), environment, "
                    "include_environment_feedback: true, or skald_enabled: true."
                ),
            )
        )
    elif (
        not (inp.has_reward or inp.has_env)
        and abs((1.0 if inp.distillation_weight is None else inp.distillation_weight) - 1.0) > 1e-9
    ):
        dw_eff = 1.0 if inp.distillation_weight is None else inp.distillation_weight
        hits.append(
            _hit(
                "sdpo_feedback_only_requires_pure_distillation",
                "sdpo",
                "distillation_weight",
                (
                    "Feedback-only SDPO (without reward or environment) requires "
                    f"distillation_weight: 1.0, got {dw_eff:g}."
                ),
                (
                    "Set distillation_weight: 1.0 for pure feedback self-distillation, or "
                    "add reward / environment."
                ),
            )
        )
    if inp.has_harness:
        hits.append(
            _hit(
                "sdpo_external_harness_not_supported",
                "sdpo",
                "harness",
                (
                    "SDPO runs single-turn on-policy self-distillation and does not support "
                    "external agent harnesses."
                ),
                "Use grpo / harness_adapter for external agent harnesses, or drop harness.",
            )
        )
    dmode = str(inp.distillation_mode or "sampled_token").strip().lower()
    if dmode == "topk_logits" and (
        inp.distillation_topk is None
        or isinstance(inp.distillation_topk, bool)
        or (_as_int(inp.distillation_topk) or 0) <= 0
    ):
        hits.append(
            _hit(
                "sdpo_topk_requires_distillation_topk",
                "sdpo",
                "distillation_topk",
                (
                    "SDPO with distillation_mode='topk_logits' requires a positive integer "
                    "distillation_topk (for example 100 or 16)."
                ),
                (
                    "Set distillation_topk to a positive integer, or use "
                    "distillation_mode='sampled_token' / 'full_logits'."
                ),
            )
        )
    if inp.use_teacher_server:
        dw_eff = 1.0 if inp.distillation_weight is None else inp.distillation_weight
        bad_ts = [
            msg
            for cond, msg in (
                (abs(dw_eff - 1.0) > 1e-9, f"distillation_weight must be 1.0 (got {dw_eff:g})"),
                (
                    inp.teacher_model_kind != "live",
                    f"teacher_model_kind must be 'live' (got {inp.teacher_model_kind!r})",
                ),
                (
                    dmode not in ("sampled_token", "topk_logits"),
                    f"distillation_mode must be 'sampled_token' or 'topk_logits' (got {dmode!r})",
                ),
                (inp.use_vllm is not True, "training.use_vllm must be true"),
                (
                    inp.vllm_mode != "server",
                    f"training.vllm_mode must be 'server' (got {inp.vllm_mode or 'unset'!r})",
                ),
            )
            if cond
        ]
        if bad_ts:
            hits.append(
                _hit(
                    "sdpo_teacher_server_constraints",
                    "sdpo",
                    "use_teacher_server",
                    "SDPO with use_teacher_server: true violates TRL SDPOConfig requirements: "
                    + "; ".join(bad_ts)
                    + ".",
                    (
                        "Set distillation_weight: 1.0, teacher_model_kind: live, "
                        "distillation_mode: sampled_token or topk_logits, use_vllm: true, "
                        "and vllm_mode: server."
                    ),
                )
            )


def _append_skald_uni_mt_hits(inp: DistillRulesInput, hits: list[_RuleHit]) -> None:
    skald_req = (
        inp.skald_enabled
        or bool(inp.skald_dir)
        or (inp.skald_tilt is not None and inp.skald_tilt > 0.0)
        or inp.skald_adv_gate
    )
    if skald_req and inp.kind not in _SELF_DISTILL_KINDS:
        hits.append(
            _hit(
                "skald_requires_self_distill_or_sdpo",
                inp.kind or "step",
                "skald",
                (
                    "SKALD skill-card teacher views apply only to self_distill, sdft, or "
                    f"sdpo, not {inp.kind!r}."
                ),
                "Disable SKALD settings or switch to self_distill, sdft, or sdpo.",
            )
        )
    elif inp.skald_adv_gate and inp.kind != "sdpo":
        hits.append(
            _hit(
                "skald_requires_self_distill_or_sdpo",
                inp.kind or "step",
                "skald_advantage_gate",
                f"skald_advantage_gate requires group rewards from sdpo, not {inp.kind!r}.",
                "Disable skald_advantage_gate or switch to sdpo.",
            )
        )
    if inp.skald_tilt is not None and inp.skald_tilt > 0.0 and inp.kind in _SELF_DISTILL_KINDS:
        if (
            str(inp.distillation_mode).strip().lower()
            if inp.distillation_mode is not None
            else ("sampled_token" if inp.kind == "sdpo" else "topk_logits")
        ) == "sampled_token":
            hits.append(
                _hit(
                    "skald_tilt_requires_logits",
                    f"{inp.kind}:sampled_token",
                    "skald_tilt_init",
                    (
                        "skald_tilt_init > 0.0 requires token-distribution logits and cannot "
                        "run with distillation_mode: sampled_token."
                    ),
                    (
                        "Set distillation_mode: topk_logits or full_logits, or set "
                        "skald_tilt_init: 0.0."
                    ),
                )
            )
    if inp.uni_adapters:
        if not (inp.kind == "mopd" or (inp.kind == "distill" and inp.on_policy_flag)):
            hits.append(
                _hit(
                    "uni_mopd_adapter_compat",
                    inp.kind or "step",
                    "uni_mopd_init_adapters",
                    (
                        "uni_mopd_init_adapters applies only to on-policy distill or mopd, "
                        f"not {inp.kind!r}."
                    ),
                    (
                        "Enable distill_on_policy: true on distill, switch to mopd, or clear "
                        "uni_mopd_init_adapters."
                    ),
                )
            )
        else:
            for err in _validate_uni_mopd_adapters_preload(
                inp.uni_adapters,
                merge_method=inp.uni_merge_method,
                target_rank=inp.uni_target_rank,
                student_model=inp.student_model,
                target_acl_scope=inp.target_acl_scope,
            ):
                hits.append(
                    _hit(
                        "uni_mopd_adapter_compat",
                        inp.kind,
                        "uni_mopd_init_adapters",
                        err,
                        (
                            "Provide at least 2 valid same-base LoRA adapters with "
                            "compatible ACL scopes and method 'svd' or 'cat'."
                        ),
                    )
                )
    if inp.kind == "distill" and inp.has_teacher_models:
        mt_reasons = [
            msg
            for cond, msg in (
                (
                    not inp.on_policy_flag,
                    "off-policy distill takes a single teacher_model, not teacher_models",
                ),
                (inp.fsdp_enabled, "multi-teacher local on-policy distill does not support FSDP"),
                (
                    inp.is_vlm,
                    "multi-teacher local on-policy distill does not support vision/VLM data",
                ),
            )
            if cond
        ]
        if mt_reasons:
            hits.append(
                _hit(
                    "distill_multi_teacher_constraints",
                    "distill:teacher_models",
                    "constraints",
                    "Multi-teacher distillation constraint violated: "
                    + "; ".join(mt_reasons)
                    + ".",
                    (
                        "Use on-policy text distillation without FSDP for local "
                        "teacher_models, or switch to mopd."
                    ),
                )
            )
    if (
        inp.kind in _SELF_DISTILL_KINDS
        or inp.kind == "mopd"
        or (inp.kind == "distill" and inp.on_policy_flag)
    ) and inp.is_thinking:
        hits.append(
            _hit(
                "on_policy_distill_thinking_advisory",
                inp.kind,
                "thinking_model",
                (
                    f"On-policy distillation ({inp.kind}) on a thinking/reasoning model can "
                    "trigger reasoning-length collapse; monitor chain-of-thought health on "
                    "dev."
                ),
                (
                    "Monitor reasoning token counts on dev and tune learning rate or beta if "
                    "reasoning collapse appears."
                ),
                state="degraded",
                blocks_run=False,
                overridable=True,
                spec_label="Degraded (Caveat)",
            )
        )
