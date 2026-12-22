"""Single-source rules for colocated vLLM weight sharing and custom full-weight optimizers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.recipes.contracts import _rule_hit as _hit
from actuator.recipes.contracts import _RuleHit
from actuator.recipes.optimizers import (
    get_custom_optimizer,
    is_actgra_optimizer,
    lora_colocated_vllm_ineligible_reasons,
    lora_shared_vllm_ineligible_reasons,
    unsupported_shared_vllm_model_args,
)


def _normalize_sharing_value(raw: Any) -> str | None:
    if raw is None or raw is False:
        return "none" if raw is False else None
    if isinstance(raw, str):
        low = raw.strip().lower()
        return (
            "none"
            if low in ("none", "off")
            else (low if low in ("auto", "shared", "sleep") else None)
        )
    return None


@dataclass(frozen=True)
class SharedVllmOptimInput:
    kind: str
    distill_on_policy: bool = False
    has_harness: bool = False
    engine: str | None = None
    raw_use_vllm: Any = None
    vllm_mode: str | None = None
    vllm_weight_sharing: str | None = None
    optim: str | None = None
    lora_present: bool = False
    lora_obj: Any = None
    lora_args: Mapping[str, Any] = field(default_factory=dict)
    lora_merge_aware: Any = None
    init_adapter_path: Any = None
    uni_mopd_adapters: Sequence[Any] = ()
    uni_mopd_merge_method: str | None = "svd"
    uni_mopd_target_rank: int | None = None
    model_args: Mapping[str, Any] = field(default_factory=dict)
    quantization: str | None = None
    is_gguf: bool = False
    experts_in_4bit: bool = False
    dtype: str = ""
    device: str | None = None
    effective_host: str | None = None
    cc: tuple[int, int] | None = None
    gpus: int = 1
    fsdp_enabled: bool = False
    deepspeed_enabled: bool = False
    offload_layers_on: bool = False
    activation_offloading: bool = False
    route_flagged: bool = False
    qat_scheme: Any = None
    fp8_training: Any = None
    engram_offload: Any = None
    chat_template: Any = None
    expandable_segments: bool = False
    compile_layers_on: bool = True
    use_liger_kernel: bool = False
    cast_lm_head_to_fp32: bool = False
    vllm_enable_sleep_mode: bool = False
    grpo_beta: float = 0.0
    precompute_ref_log_probs: bool = False
    control_enabled: bool = False
    project_conflicts: bool = False
    kl_coef: float = 0.0
    adaptive_kl: Any = None
    safety_anchor: bool = False
    is_vlm: bool = False
    is_moe: bool = False
    is_hybrid: bool = False


def collect_vllm_sharing_hits(inp: SharedVllmOptimInput) -> list[_RuleHit]:
    """Evaluate colocated vLLM weight-sharing rules (shared/sleep/config)."""
    from actuator.adapters.trl.vllm_placement import is_non_colocated_vllm

    out: list[_RuleHit] = []
    sharing = _normalize_sharing_value(inp.vllm_weight_sharing)
    custom_opt = get_custom_optimizer(inp.optim)
    colocated_eligible = (
        inp.raw_use_vllm is not False
        and not is_non_colocated_vllm(inp.vllm_mode, use_vllm=True)
        and inp.engine not in ("mlx", "unsloth")
        and not inp.has_harness
        and (inp.kind in ("grpo", "sdpo") or (inp.kind == "distill" and inp.distill_on_policy))
    )
    bad_model_args = unsupported_shared_vllm_model_args(inp.model_args)
    colocated_lora = (
        lora_colocated_vllm_ineligible_reasons(
            inp.lora_obj,
            lora_args=inp.lora_args,
            init_adapter_path=inp.init_adapter_path,
            uni_mopd_adapters=inp.uni_mopd_adapters,
        )
        if (inp.lora_present or inp.init_adapter_path or inp.uni_mopd_adapters)
        else []
    )
    if colocated_eligible and (bad_model_args or colocated_lora):
        reasons = [
            *(
                [
                    (
                        "model_args contains override(s) not forwarded to colocated vLLM: "
                        f"{', '.join(bad_model_args)}"
                    )
                ]
                if bad_model_args
                else []
            ),
            *colocated_lora,
        ]
        out.append(
            _hit(
                "colocated_vllm_config_incompatible",
                "vllm_mode:colocate",
                "model_or_lora_args",
                f"Colocated vLLM cannot honor these model/LoRA settings ({'; '.join(reasons)}).",
                (
                    "Set training.use_vllm: false (native generation), or remove the "
                    "unsupported model_args / lora_bias overrides."
                ),
                blocks=("use_vllm", inp.kind),
                plain=(
                    "Fast colocated vLLM rollouts cannot apply these model or LoRA bias "
                    "overrides. Disable vLLM rollouts or remove those overrides."
                ),
                remedies=({"set": {"use_vllm": False}, "label": "Use native rollout generation"},),
                blocks_run=True,
            )
        )
    if sharing in ("shared", "sleep"):
        scope_reasons = [
            msg
            for cond, msg in (
                (inp.raw_use_vllm is False, "training.use_vllm is false"),
                (
                    is_non_colocated_vllm(inp.vllm_mode, use_vllm=True),
                    f"training.vllm_mode is {inp.vllm_mode!r}",
                ),
                (inp.kind not in ("grpo", "distill", "sdpo"), f"transform.kind is {inp.kind!r}"),
                (
                    inp.kind == "distill" and not inp.distill_on_policy,
                    "distill is off-policy (training.distill_on_policy is false)",
                ),
                (inp.has_harness, "transform.harness uses managed HTTP vLLM servers"),
                (
                    bool(bad_model_args),
                    "model_args contains override(s) not forwarded to colocated vLLM: "
                    + ", ".join(bad_model_args),
                ),
            )
            if cond
        ] + list(colocated_lora)
        if scope_reasons:
            out.append(
                _hit(
                    "vllm_weight_sharing_scope_incompatible",
                    f"vllm_weight_sharing:{sharing}",
                    f"transform:{inp.kind}",
                    (
                        f"training.vllm_weight_sharing: {sharing} applies only to single-GPU "
                        "colocated GRPO, SDPO, and on-policy distillation ("
                        f"{'; '.join(scope_reasons)})."
                    ),
                    (
                        "Set training.vllm_weight_sharing: none, or use single-GPU colocated "
                        "GRPO / SDPO / on-policy distill with training.use_vllm: true."
                    ),
                    blocks=("vllm_weight_sharing", inp.kind),
                    plain=(
                        "Single-GPU vLLM weight sharing only applies to single-GPU colocated "
                        "GRPO, SDPO, or on-policy distillation. Turn it off for this run."
                    ),
                    remedies=(
                        {
                            "set": {"vllm_weight_sharing": "none"},
                            "label": "Turn off vLLM weight sharing",
                        },
                    ),
                    blocks_run=True,
                )
            )
    if sharing == "shared":
        shared_reasons = _shared_vllm_ineligibility(inp, custom_opt, bad_model_args)
        if shared_reasons:
            can_sleep = (
                inp.gpus <= 1
                and not inp.fsdp_enabled
                and inp.engine not in ("mlx", "unsloth")
                and not inp.is_gguf
                and not bad_model_args
                and not colocated_lora
            )
            rems = (
                (
                    {"set": {"vllm_weight_sharing": "sleep"}, "label": "Switch to sleep mode"},
                    {"set": {"vllm_weight_sharing": "none"}, "label": "Turn off weight sharing"},
                )
                if can_sleep
                else ({"set": {"vllm_weight_sharing": "none"}, "label": "Turn off weight sharing"},)
            )
            out.append(
                _hit(
                    "vllm_weight_sharing_shared_incompatible",
                    "vllm_weight_sharing:shared",
                    "model_or_training",
                    (
                        "training.vllm_weight_sharing: shared requires a single-GPU dense "
                        "BF16/FP16 text-only causal LM (full-weight or compatible LoRA) on "
                        f"actuator or trl ({'; '.join(shared_reasons)})."
                    ),
                    (
                        "Use training.vllm_weight_sharing: sleep (or auto) for 4-bit, GGUF, "
                        "non-dense architectures, or unsupported LoRA options, or drop the "
                        "conflicting setting."
                    ),
                    blocks=("vllm_weight_sharing", "train"),
                    plain=(
                        "Zero-copy vLLM weight sharing works on single-GPU 16-bit dense text "
                        "models (full-weight or compatible LoRA). Switch to sleep mode or "
                        "turn it off."
                    ),
                    remedies=rems,
                    blocks_run=True,
                )
            )
    if sharing == "sleep" and inp.expandable_segments:
        out.append(
            _hit(
                "vllm_weight_sharing_sleep_disables_expandable_segments",
                "vllm_weight_sharing:sleep",
                "expandable_segments:true",
                (
                    "training.vllm_weight_sharing: sleep conflicts with CUDA "
                    "expandable_segments (vLLM CuMemAllocator); Actuator automatically "
                    "disables expandable_segments before CUDA initialization."
                ),
                "Leave training.expandable_segments unset or false when using sleep mode.",
                state="ordered",
                blocks=("vllm_weight_sharing", "expandable_segments"),
                plain=(
                    "Sleep mode for fast rollouts conflicts with expandable GPU memory "
                    "segments, so Actuator turns expandable segments off automatically for "
                    "this run."
                ),
                remedies=(
                    {"set": {"expandable_segments": False}, "label": "Disable expandable segments"},
                ),
                blocks_run=False,
                auto_action="disable_expandable_segments",
                changes_run=True,
            )
        )
    return out


def _shared_vllm_ineligibility(
    inp: SharedVllmOptimInput, custom_opt: Any, bad_model_args: Sequence[str]
) -> list[str]:
    engram_on = inp.engram_offload not in (None, False) and str(
        inp.engram_offload
    ).strip().lower() not in ("", "none", "off")
    reasons = [
        lbl
        for cond, lbl in (
            (
                inp.gpus > 1 or inp.fsdp_enabled,
                f"multi-GPU / FSDP ({inp.gpus} GPUs)" if inp.gpus > 1 else "FSDP is enabled",
            ),
            (inp.engine in ("mlx", "unsloth"), f"training.engine is {inp.engine!r}"),
            (inp.quantization in ("nf4", "affine4"), f"quantization is {inp.quantization!r}"),
            (inp.is_gguf, "packed GGUF base weights"),
            (inp.experts_in_4bit, "training.experts_in_4bit is true"),
            (
                bool(bad_model_args),
                "model_args contains override(s) not forwarded by zero-copy shared vLLM: "
                + ", ".join(bad_model_args),
            ),
            (inp.is_vlm, "vision-language (VLM) architecture"),
            (inp.is_moe, "mixture-of-experts (MoE) architecture"),
            (inp.is_hybrid, "hybrid / linear-attention architecture"),
            (inp.cast_lm_head_to_fp32, "trainer_args.cast_lm_head_to_fp32 is true"),
            (inp.vllm_enable_sleep_mode, "trainer_args.vllm_enable_sleep_mode is true"),
            (inp.dtype == "float32", "training.dtype is float32"),
            (
                not inp.dtype and not inp.lora_present and custom_opt is None,
                (
                    "training.dtype is unset on stock full-weight training (loads FP32; set "
                    "training.dtype: bfloat16 or float16)"
                ),
            ),
            (
                engram_on,
                (
                    f"training.engram_offload ({inp.engram_offload!r}) offloads embedding "
                    "tables after load"
                ),
            ),
            (
                isinstance(inp.chat_template, str) and bool(inp.chat_template.strip()),
                f"training.chat_template ({inp.chat_template!r}) resizes embeddings after load",
            ),
            (
                bool(inp.qat_scheme),
                f"training.qat_scheme ({inp.qat_scheme!r}) wraps linear layers after load",
            ),
            (
                bool(inp.fp8_training),
                f"training.fp8_training ({inp.fp8_training!r}) swaps linear modules after load",
            ),
        )
        if cond
    ]
    if inp.lora_present or inp.init_adapter_path or inp.uni_mopd_adapters:
        reasons.extend(
            lora_shared_vllm_ineligible_reasons(
                inp.lora_obj,
                lora_args=inp.lora_args,
                lora_merge_aware=inp.lora_merge_aware,
                init_adapter_path=inp.init_adapter_path,
                uni_mopd_adapters=inp.uni_mopd_adapters,
                uni_mopd_merge_method=inp.uni_mopd_merge_method,
                uni_mopd_target_rank=inp.uni_mopd_target_rank,
            )
        )
    return reasons


def collect_custom_optim_hits(inp: SharedVllmOptimInput) -> list[_RuleHit]:
    """Evaluate custom full-weight optimizer rules (e.g. ActGRA)."""
    custom_opt = get_custom_optimizer(inp.optim)
    if custom_opt is None:
        return []
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    out: list[_RuleHit] = []
    opt_name = custom_opt.name
    std_rem = ({"set": {"optim": "adamw_torch"}, "label": "Use standard AdamW optimizer"},)
    mj, mn = custom_opt.min_compute_capability
    hw_reasons = [
        lbl
        for cond, lbl in (
            (
                custom_opt.requires_full_weights and inp.lora_present,
                "lora adapter is enabled (requires full-weight training)",
            ),
            (inp.quantization in ("nf4", "affine4"), f"quantization: {inp.quantization} is set"),
            (inp.is_gguf, "packed GGUF base weights are not full BF16"),
            (inp.experts_in_4bit, "training.experts_in_4bit is true"),
            (
                custom_opt.requires_bf16_weights and inp.dtype in ("float32", "float16"),
                f"training.dtype is {inp.dtype!r} (requires bfloat16)",
            ),
            (
                inp.engine in ("mlx", "unsloth"),
                f"training.engine is {inp.engine!r} (requires actuator or trl)",
            ),
            (
                custom_opt.cuda_only
                and (
                    inp.effective_host in ("cpu", "mps", "apple", "apple_silicon", "rocm")
                    or inp.device in ("cpu", "mps")
                ),
                (
                    f"target hardware is {inp.device or inp.effective_host or 'non-CUDA'!r} "
                    "(CUDA-only)"
                ),
            ),
            (
                inp.cc is not None and inp.cc < custom_opt.min_compute_capability,
                (
                    f"GPU compute capability {inp.cc[0]}.{inp.cc[1]} is below required {mj}."
                    f"{mn} (native BF16)"
                )
                if inp.cc
                else "",
            ),
        )
        if cond
    ]
    if hw_reasons:
        out.append(
            _hit(
                "custom_optim_weights_or_hardware_incompatible",
                f"optim:{opt_name}",
                "weights_or_hardware",
                (
                    f"training.optim: {opt_name} is a CUDA BF16 (compute capability >= 8.0) "
                    f"full-weight optimizer ({'; '.join(hw_reasons)})."
                ),
                (
                    "Train full weights in bfloat16 on an NVIDIA Ampere or newer GPU with "
                    "training.engine: actuator or trl, or switch training.optim to "
                    "adamw_torch."
                ),
                blocks=(opt_name, "train"),
                plain=(
                    f"The {opt_name} optimizer trains full 16-bit weights on modern NVIDIA "
                    "GPUs without LoRA or 4-bit quantization. Switch back to the standard "
                    "optimizer or remove LoRA/quantization."
                ),
                remedies=std_rem,
                blocks_run=True,
            )
        )
    dist_reasons = [
        lbl
        for cond, lbl in (
            (not custom_opt.fsdp2_safe and inp.fsdp_enabled, "FSDP2 sharding is enabled"),
            (
                not custom_opt.ddp_safe and inp.gpus > 1,
                f"--gpus {inp.gpus} multi-GPU training is requested",
            ),
            (inp.deepspeed_enabled, "DeepSpeed is enabled"),
            (inp.offload_layers_on, "training.offload_layers layer streaming is active"),
            (inp.activation_offloading, "training.activation_offloading is true"),
        )
        if cond
    ]
    if dist_reasons:
        out.append(
            _hit(
                "custom_optim_distributed_or_offload_incompatible",
                f"optim:{opt_name}",
                "distributed_or_offload",
                (
                    f"training.optim: {opt_name} runs on single-GPU or multi-GPU DDP CUDA "
                    "without FSDP2, DeepSpeed, layer streaming, or activation offloading ("
                    f"{'; '.join(dist_reasons)})."
                ),
                (
                    "Disable FSDP2/DeepSpeed/offload_layers/activation_offloading (using "
                    "single-GPU or DDP), or switch training.optim to adamw_torch for FSDP2."
                ),
                blocks=(opt_name, "distributed"),
                plain=(
                    f"The {opt_name} optimizer does not support FSDP2 sharding, DeepSpeed, "
                    "layer streaming, or activation offloading."
                ),
                remedies=std_rem,
                blocks_run=True,
            )
        )
    if custom_opt.uses_linear_hooks and is_sequential_vllm(
        inp.vllm_mode, use_vllm=(inp.raw_use_vllm is not False)
    ):
        out.append(
            _hit(
                "custom_optim_sequential_vllm_incompatible",
                f"optim:{opt_name}",
                "vllm_mode:sequential",
                (
                    f"training.optim: {opt_name} uses linear autograd hooks and cannot "
                    "combine with training.vllm_mode: sequential."
                ),
                (
                    "Use training.vllm_mode: colocate with training.vllm_weight_sharing: "
                    f"shared for {opt_name}, or switch training.optim to adamw_torch."
                ),
                blocks=(opt_name, "vllm_mode:sequential"),
                plain=(
                    f"The {opt_name} optimizer cannot combine with sequential stop-and-swap vLLM."
                ),
                remedies=(
                    {
                        "set": {"vllm_mode": "colocate", "vllm_weight_sharing": "shared"},
                        "label": "Use colocated shared-weight vLLM",
                    },
                    *std_rem,
                ),
                blocks_run=True,
            )
        )
    wrap_reasons = [
        lbl
        for cond, lbl in (
            (
                inp.route_flagged,
                "training.route_flagged (GRAFT) uses its own SplitMomentAdamW optimizer",
            ),
            (bool(inp.qat_scheme), f"training.qat_scheme ({inp.qat_scheme!r}) wraps linear layers"),
            (
                bool(inp.fp8_training),
                f"training.fp8_training ({inp.fp8_training!r}) swaps linear modules",
            ),
            (
                inp.project_conflicts,
                "control.preserve.project_conflicts (A-GEM) requires dense parameter grads",
            ),
            (
                inp.control_enabled and inp.safety_anchor,
                "control.preserve.safety_anchor requires LoRA adapter toggling",
            ),
            (
                inp.control_enabled
                and (inp.kl_coef > 0.0 or bool(inp.adaptive_kl))
                and inp.kind != "grpo",
                "control.preserve KL / adaptive_kl uses LoRA adapter toggling on non-ref methods",
            ),
        )
        if cond
    ]
    if wrap_reasons:
        out.append(
            _hit(
                "custom_optim_wrapper_or_control_incompatible",
                f"optim:{opt_name}",
                "wrappers_or_control",
                (
                    f"training.optim: {opt_name} cannot combine with mutually exclusive "
                    "linear wrappers or adapter-toggling control hooks ("
                    f"{'; '.join(wrap_reasons)})."
                ),
                (
                    "Disable route_flagged, qat_scheme, fp8_training, A-GEM, and non-ref "
                    "control.preserve hooks, or switch training.optim to adamw_torch."
                ),
                blocks=(opt_name, "wrappers"),
                plain=(
                    f"The {opt_name} optimizer cannot combine with GRAFT, QAT, FP8, A-GEM, or "
                    "adapter-based forgetting hooks."
                ),
                remedies=std_rem,
                blocks_run=True,
            )
        )
    _append_custom_optim_tail(inp, custom_opt, std_rem, out)
    return out


def _append_custom_optim_tail(
    inp: SharedVllmOptimInput,
    custom_opt: Any,
    std_rem: tuple[Mapping[str, Any], ...],
    out: list[_RuleHit],
) -> None:
    opt_name = custom_opt.name
    if inp.kind not in custom_opt.supported_kinds:
        sup = ", ".join(custom_opt.supported_kinds)
        out.append(
            _hit(
                "custom_optim_method_unsupported",
                f"optim:{opt_name}",
                f"transform:{inp.kind}",
                f"training.optim: {opt_name} supports transform.kind in ({sup}), not {inp.kind!r}.",
                (
                    f"Use training.optim: {opt_name} with {sup}, or switch training.optim to "
                    "adamw_torch."
                ),
                blocks=(opt_name, inp.kind),
                plain=f"The {opt_name} optimizer supports {sup} runs only, not {inp.kind}.",
                remedies=std_rem,
                blocks_run=True,
            )
        )
    if inp.has_harness:
        out.append(
            _hit(
                "custom_optim_harness_unsupported",
                f"optim:{opt_name}",
                "transform:harness",
                (
                    f"training.optim: {opt_name} is not supported with external "
                    "transform.harness runs."
                ),
                (
                    "Switch training.optim to adamw_torch for agent-harness GRPO runs, or "
                    "train without transform.harness."
                ),
                blocks=(opt_name, "harness"),
                plain=f"The {opt_name} optimizer does not support external agent-harness runs.",
                remedies=std_rem,
                blocks_run=True,
            )
        )
    if inp.is_moe:
        out.append(
            _hit(
                "custom_optim_moe_unsupported",
                f"optim:{opt_name}",
                "model:moe",
                (
                    f"training.optim: {opt_name} does not support 3D stacked "
                    "Mixture-of-Experts expert weights."
                ),
                (
                    "Use LoRA/QLoRA (or --offload-layers auto) for MoE models, or switch "
                    "training.optim to adamw_torch."
                ),
                blocks=(opt_name, "moe"),
                plain=(
                    f"The {opt_name} optimizer works on dense models and does not support "
                    "mixture-of-experts models."
                ),
                remedies=std_rem,
                blocks_run=True,
            )
        )
    if is_actgra_optimizer(opt_name) and not inp.lora_present:
        if inp.kind == "grpo" and inp.grpo_beta > 0.0:
            out.append(
                _hit(
                    "actgra_ref_model_double_vram_warning",
                    f"optim:{opt_name}",
                    f"grpo:beta={inp.grpo_beta:g}",
                    (
                        f"Full-weight GRPO with training.optim: {opt_name} and beta="
                        f"{inp.grpo_beta:g} > 0 loads a second full BF16 reference model copy "
                        "(2x weight VRAM)."
                    ),
                    "Set training.beta: 0.0 for single-GPU 24-32 GB fits, or use a larger GPU.",
                    state="degraded",
                    blocks=(opt_name, "grpo_ref_model"),
                    plain=(
                        "With a non-zero KL penalty, full-weight GRPO keeps a second full "
                        "copy of the model in GPU memory. Set beta to 0 to fit on a 24-32 GB "
                        "GPU."
                    ),
                    remedies=({"set": {"beta": 0.0}, "label": "Set GRPO beta to 0.0"},),
                    blocks_run=False,
                )
            )
        elif inp.kind == "dpo" and not inp.precompute_ref_log_probs:
            out.append(
                _hit(
                    "actgra_ref_model_double_vram_warning",
                    f"optim:{opt_name}",
                    "dpo:live_ref_model",
                    (
                        f"Full-weight DPO with training.optim: {opt_name} without "
                        "trainer_args.precompute_ref_log_probs: true loads a second full "
                        "BF16 reference model copy."
                    ),
                    "Set trainer_args.precompute_ref_log_probs: true for single-GPU 24-32 GB fits.",
                    state="degraded",
                    blocks=(opt_name, "dpo_ref_model"),
                    plain=(
                        "Full-weight DPO keeps a second full copy of the model in GPU memory "
                        "unless reference scores are precomputed."
                    ),
                    remedies=(
                        {
                            "set": {"trainer_args.precompute_ref_log_probs": True},
                            "label": "Precompute DPO reference scores",
                        },
                    ),
                    blocks_run=False,
                )
            )
    if custom_opt.uses_linear_hooks and inp.engine in (None, "actuator") and inp.compile_layers_on:
        out.append(
            _hit(
                "custom_optim_disables_compile_layers",
                f"optim:{opt_name}",
                "fastpath:compile_layers",
                (
                    f"training.optim: {opt_name} uses custom linear autograd hooks and stands "
                    "fastpath.compile_layers aside while keeping fast_attention, fused_norm, "
                    "fused_loss, and lean_step active."
                ),
                "Leave engine_args.compile_layers unset (auto-disabled) or set it to false.",
                state="ordered",
                blocks=(opt_name, "compile_layers"),
                plain=(
                    f"To keep {opt_name}'s low-memory hooks safe, Actuator turns off layer "
                    "compilation while keeping attention, norm, and fused loss speed-ups on."
                ),
                remedies=(
                    {
                        "set": {"engine_args.compile_layers": False},
                        "label": "Disable compile_layers",
                    },
                ),
                blocks_run=False,
                auto_action="disable_compile_layers",
                changes_run=True,
            )
        )
    if custom_opt.uses_linear_hooks and inp.use_liger_kernel:
        out.append(
            _hit(
                "custom_optim_guards_liger_kernel",
                f"optim:{opt_name}",
                "training:use_liger_kernel",
                (
                    f"training.optim: {opt_name} freezes lm_head; Actuator guards Liger fused "
                    "cross-entropy so frozen lm_head weights never crash."
                ),
                (
                    "Disable training.use_liger_kernel on the actuator engine, or rely on "
                    "the pre-load guard."
                ),
                state="ordered",
                blocks=(opt_name, "use_liger_kernel"),
                plain=(
                    f"Actuator guards Liger's loss kernel when using {opt_name} so the frozen "
                    "output layer never errors."
                ),
                remedies=({"set": {"use_liger_kernel": False}, "label": "Disable Liger kernel"},),
                blocks_run=False,
                auto_action="guard_liger_frozen_lm_head",
                changes_run=True,
            )
        )
