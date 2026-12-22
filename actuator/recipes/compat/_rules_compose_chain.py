"""Transform-chain ordering, hardware scheme, and structural compression compatibility rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from actuator.recipes.compat.traits import (
    _arch_of,
    _compute_capability,
    _is_sub3bit_quant,
    _is_vlm,
    _normalize_host,
    _normalize_quant_list,
)
from actuator.recipes.contracts import (
    _BLOCK_ALIASES,
    _FINE_RANK,
    _HYBRID_MODEL_TYPE_TOKENS,
    _STAGE_INDEX,
    _SUB_STAGE_RANK,
    BLOCK_SPECS,
    CANONICAL_STAGE_ORDER,
    STOCK_ARRAY_FFN_ARCHS,
    TORCHAO_SCHEMES,
    TORCHAO_UNSUPPORTED,
    CompatibilityFinding,
    CompatibilityReport,
    CompatibilityState,
    CompatIssue,
    build_compatibility_report,
)
from actuator.recipes.hardware import Machine

_SURGERY_BLOCKS = frozenset({"abliterate", "spellbreaker", "overrefusal", "steer_bake"})
_PTQ_BLOCKS = frozenset(
    {"quantize_gguf", "dynamic_gguf", "quantize_vllm", "quantize_torchao", "quantize_mlx"}
)
_TEXT_ONLY_EXPORT_FORMATS = frozenset({"gguf", "torchao", "vllm", "mlx"})
_UNQUANTIZED_GGUF_TYPES = frozenset({"f16", "bf16", "f32"})
_RECOVERY_QAT_MATCHING_QUANTS = frozenset({"tq1_0", "tq2_0", "mlx_2bit", "2bit", "q2_0"})
_RETAIN_ANCHOR_BLOCKS = frozenset(
    {"fused_kl", "safety_anchor", "safe_sft", "heal", "circuit_breaker"}
)
_CONVERT_SUPPORTED_HIDDEN_ACTS = frozenset({"silu", "swiglu"})
_BLACKWELL_SCHEMES = frozenset({"nvfp4", "mxfp4", "mxfp4_moe"})
_ADA_PLUS_SCHEMES = frozenset({"fp8", "fp8-fp8", "fp8-int4"})
_OLDER_CUDA_HOSTS = frozenset(
    {"cuda_volta", "volta", "cuda_turing", "turing", "cuda_ampere", "ampere"}
)
_ADA_HOPPER_HOSTS = frozenset({"cuda_ada", "ada", "cuda_hopper", "hopper"})
_APPLE_HOSTS = frozenset({"mps", "apple", "apple_silicon", "mlx"})


def _cf(
    blocks: tuple[str, ...],
    code: str,
    message: str,
    remedy: str,
    *,
    state: CompatibilityState = "incompatible",
    stage_order: tuple[str, ...] | None = None,
    enforced_blocking: bool | None = None,
) -> CompatibilityFinding:
    return CompatibilityFinding(
        state=state,
        blocks=blocks,
        code=code,
        message=message,
        remedy=remedy,
        stage_order=stage_order,
        enforced_blocking=enforced_blocking,
    )


def _normalize_block(name: str) -> str | None:
    key = str(name).strip().lower().replace(" ", "_")
    for cand in (key, key.replace("-", "_")):
        if cand in BLOCK_SPECS:
            return cand
        if cand in _BLOCK_ALIASES:
            return _BLOCK_ALIASES[cand]
    return None


def _block_rank(block_name: str) -> tuple[int, int, int]:
    spec = BLOCK_SPECS[block_name]
    return (
        _STAGE_INDEX[spec.stage],
        _SUB_STAGE_RANK[spec.sub_stage],
        _FINE_RANK.get(block_name, 0),
    )


def _canonicalize_blocks(blocks: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        name
        for _, name in sorted(enumerate(blocks), key=lambda pair: (_block_rank(pair[1]), pair[0]))
    )


def _check_torchao_scheme_and_hw(
    issues: list[CompatIssue],
    *,
    block: str,
    scheme: str,
    machine: Machine,
    os_name: str,
    arch_name: str,
    is_qat: bool,
) -> None:
    low = scheme.strip().lower()
    if low in TORCHAO_UNSUPPORTED:
        issues.append(
            CompatIssue(
                "incompatible",
                "torchao_scheme_unsupported",
                block,
                f"TorchAO scheme {low!r} cannot be written cleanly on this install.",
                f"Choose one of {sorted(TORCHAO_SCHEMES)} instead.",
                {"scheme": low},
            )
        )
        return
    if low not in TORCHAO_SCHEMES:
        issues.append(
            CompatIssue(
                "incompatible",
                "torchao_scheme_unknown",
                block,
                f"Unknown TorchAO scheme {low!r}.",
                f"Choose one of {sorted(TORCHAO_SCHEMES)}.",
                {"scheme": low},
            )
        )
        return
    if is_qat and not (os_name == "linux" and arch_name in {"x86_64", "amd64"}):
        issues.append(
            CompatIssue(
                "incompatible",
                "engine_unavailable",
                block,
                f"TorchAO QAT ({low}) requires Linux x86_64, not {os_name}/{arch_name}.",
                "Run TorchAO QAT on a Linux x86_64 NVIDIA host.",
                {"scheme": low, "host_os": os_name, "host_arch": arch_name},
            )
        )
    min_sm = (
        100
        if low in {"nvfp4", "mxfp4", "mxfp8"}
        else (89 if low == "fp8-fp8" else (80 if low == "int4" else None))
    )
    if min_sm is None:
        return
    sm = machine.min_compute_cap_sm
    known_min = min(machine.compute_caps_sm) if machine.compute_caps_sm else None
    if machine.kind != "cuda":
        issues.append(
            CompatIssue(
                "incompatible",
                "sm_unsupported",
                block,
                (
                    f"TorchAO `{low}` requires an NVIDIA CUDA GPU with SM {min_sm}+, not "
                    f"{machine.kind}."
                ),
                f"Run on an NVIDIA SM {min_sm}+ GPU or choose a portable format like GGUF.",
                {"scheme": low, "min_sm": min_sm, "machine_kind": machine.kind},
            )
        )
    elif known_min is not None and known_min < min_sm:
        issues.append(
            CompatIssue(
                "incompatible",
                "sm_unsupported",
                block,
                (
                    f"TorchAO `{low}` requires NVIDIA SM {min_sm}+, but detected GPU compute "
                    f"capability is SM {known_min}."
                ),
                f"Run on SM {min_sm}+ hardware or select a lower-SM scheme.",
                {"scheme": low, "min_sm": min_sm, "sm": known_min},
            )
        )
    elif sm is None:
        issues.append(
            CompatIssue(
                "degraded",
                "sm_unknown",
                block,
                (
                    f"TorchAO `{low}` requires NVIDIA SM {min_sm}+, but GPU compute "
                    "capability could not be verified on this host."
                ),
                (
                    f"Verify every visible NVIDIA GPU supports SM {min_sm}+ before running `"
                    f"{low}`, or choose GGUF."
                ),
                {"scheme": low, "min_sm": min_sm, "known_sm": list(machine.compute_caps_sm)},
            )
        )


def _check_hardware_scheme(
    scheme: str,
    *,
    host: str | None,
    cc: tuple[int, int] | None,
    blocks: tuple[str, ...],
    findings: list[CompatibilityFinding],
) -> None:
    low = scheme.strip().lower()
    if low in _BLACKWELL_SCHEMES:
        if (
            host is not None
            and host in ("cpu", *_APPLE_HOSTS, *_OLDER_CUDA_HOSTS, *_ADA_HOPPER_HOSTS)
        ) or (cc is not None and cc < (10, 0)):
            findings.append(
                _cf(
                    blocks,
                    "hardware_blackwell_required",
                    (
                        f"{low} requires a Blackwell-generation NVIDIA CUDA GPU; current host "
                        f"({host or cc}) cannot execute it."
                    ),
                    (
                        "Use a portable quantization format such as GGUF, int4, or fp8-fp8 "
                        "(on Ada/Hopper GPUs), or run on a Blackwell GPU."
                    ),
                )
            )
    elif low in _ADA_PLUS_SCHEMES:
        if (host is not None and host in ("cpu", *_APPLE_HOSTS, *_OLDER_CUDA_HOSTS)) or (
            cc is not None and cc < (8, 9)
        ):
            findings.append(
                _cf(
                    blocks,
                    "hardware_ada_required",
                    (
                        f"{low} requires an Ada or newer NVIDIA CUDA GPU; current host ("
                        f"{host or cc}) cannot execute it."
                    ),
                    "Use int4, nf4, GGUF, or MLX (on Apple Silicon) instead.",
                )
            )


def _check_moe_pruning(
    prune_experts: Any,
    traits: Mapping[str, Any],
    *,
    allow_custom_runtime: bool,
    findings: list[CompatibilityFinding],
) -> None:
    expert_count = traits.get("expert_count")
    if traits.get("is_moe") is False or (
        "expert_count" in traits and (expert_count is None or int(expert_count) <= 0)
    ):
        findings.append(
            _cf(
                ("prune_experts",),
                "moe_prune_dense_model",
                (
                    "Physical MoE expert pruning requires a Mixture-of-Experts model; this "
                    "model is dense."
                ),
                "Drop --prune-experts for dense models, or use dynamic GGUF quantization instead.",
            )
        )
        return
    counts: list[int] = []
    non_uniform = False
    if isinstance(prune_experts, int) and not isinstance(prune_experts, bool):
        counts = [prune_experts]
    elif isinstance(prune_experts, Mapping):
        counts = [int(v) for v in prune_experts.values()]
        non_uniform = len(set(counts)) > 1
    elif isinstance(prune_experts, Sequence) and not isinstance(prune_experts, (str, bytes)):
        counts = [int(v) for v in prune_experts]
        non_uniform = len(set(counts)) > 1
    if non_uniform and not allow_custom_runtime:
        findings.append(
            _cf(
                ("prune_experts",),
                "moe_prune_non_uniform",
                (
                    "Non-uniform per-layer expert counts are not supported by stock "
                    "llama.cpp or Ollama, which require a single uniform expert_count across "
                    "layers."
                ),
                (
                    "Pass a single uniform integer to --prune-experts, or pass "
                    "--allow-custom-runtime if targeting a patched runtime."
                ),
            )
        )
    if counts:
        min_kept = min(counts)
        max_kept = max(counts)
        used = traits.get("expert_used_count")
        if min_kept <= 0 or (used is not None and min_kept < int(used)):
            active_note = f"active expert_used_count ({int(used)})" if used is not None else "1"
            findings.append(
                _cf(
                    ("prune_experts",),
                    "moe_prune_below_active",
                    (
                        f"Requested kept expert count ({min_kept}) is below {active_note}; "
                        "the router cannot select more active experts than remain in the "
                        "model."
                    ),
                    f"Set --prune-experts to at least {int(used) if used is not None else 1}.",
                )
            )
        if expert_count is not None and int(expert_count) > 0 and max_kept > int(expert_count):
            findings.append(
                _cf(
                    ("prune_experts",),
                    "moe_prune_exceeds_total",
                    (
                        f"Requested kept expert count ({max_kept}) exceeds the model's total "
                        f"expert_count ({int(expert_count)})."
                    ),
                    f"Choose a kept expert count strictly below {int(expert_count)}.",
                )
            )


def _check_mlp_slicing(
    traits: Mapping[str, Any], *, allow_custom_runtime: bool, findings: list[CompatibilityFinding]
) -> None:
    if not allow_custom_runtime:
        arch = _arch_of(traits)
        if arch not in STOCK_ARRAY_FFN_ARCHS:
            which = f"architecture {arch!r}" if arch else "an unspecified architecture"
            findings.append(
                _cf(
                    ("slice_mlp",),
                    "mlp_slice_unsupported_arch",
                    (
                        f"Wanda per-layer MLP width slicing on {which} is not natively supported "
                        "by stock llama.cpp (array feed_forward_length is stock-safe only on: "
                        f"{', '.join(sorted(STOCK_ARRAY_FFN_ARCHS))})."
                    ),
                    (
                        "Omit --slice-mlp to preserve stock llama.cpp/Ollama compatibility, use "
                        "dynamic GGUF quantization, or opt in with --allow-custom-runtime."
                    ),
                )
            )


def _check_drop_subblocks(
    *, allow_custom_runtime: bool, findings: list[CompatibilityFinding]
) -> None:
    if not allow_custom_runtime:
        findings.append(
            _cf(
                ("drop_subblocks",),
                "custom_runtime_required",
                (
                    "Sub-block dropping requires runtime skip metadata not supported by "
                    "stock llama.cpp, Ollama, vLLM, or MLX."
                ),
                (
                    "Drop the drop_subblocks block for stock runtimes, or explicitly opt in "
                    "with --allow-custom-runtime."
                ),
            )
        )


def _check_vocab_trim(traits: Mapping[str, Any], *, findings: list[CompatibilityFinding]) -> None:
    ple_ngram = traits.get("ple_ngram_size")
    if bool(traits.get("has_hashed_ple")) or (
        isinstance(ple_ngram, (int, float)) and not isinstance(ple_ngram, bool) and ple_ngram > 0
    ):
        findings.append(
            _cf(
                ("trim_vocab",),
                "vocab_trim_hashed_ple",
                (
                    "GGUF vocabulary trimming (gpt2/bpe/gemma4/llama/t5) is incompatible "
                    "with hashed n-gram per-layer embedding architectures because "
                    "renumbering token IDs invalidates the n-gram hash table."
                ),
                "Omit --trim-vocab for models with hashed n-gram per-layer embeddings.",
            )
        )


def _check_chain_ordering(
    known_blocks: Sequence[str], canonical: tuple[str, ...], findings: list[CompatibilityFinding]
) -> None:
    if tuple(known_blocks) == canonical:
        return
    pos: dict[str, list[int]] = {}
    for idx, name in enumerate(known_blocks):
        pos.setdefault(name, []).append(idx)
    canon_str = " -> ".join(canonical)
    specific_hit = False

    def _after(first: str, second: str) -> bool:
        return first in pos and second in pos and max(pos[first]) > min(pos[second])

    def _emit(
        state: Literal["incompatible", "ordered"], blocks: tuple[str, ...], code: str, msg: str
    ) -> None:
        nonlocal specific_hit
        specific_hit = True
        findings.append(
            _cf(
                blocks,
                code,
                msg,
                f"Run blocks in canonical order: {canon_str}.",
                state=state,
                stage_order=canonical,
                enforced_blocking=True,
            )
        )

    if "vocab_adapt" in pos:
        for prior in (
            "sft",
            "dpo",
            "orpo",
            "simpo",
            "kto",
            "grpo",
            "embed",
            "rerank",
            "distill",
            "self_distill",
            "sdpo",
            "mopd",
            "safe_sft",
            "circuit_breaker",
            "qat",
            "recovery_qat",
            "graft",
            "merge_adapter",
            *sorted(_PTQ_BLOCKS),
        ):
            if _after("vocab_adapt", prior):
                _emit(
                    "incompatible",
                    ("vocab_adapt", prior),
                    "vocab_adapt_stage_order_invalid",
                    (
                        "`vocab_adapt` must run before `core_train`, `merge_base`, and "
                        f"`quantize` (cannot be placed after {prior!r})."
                    ),
                )
                break
    for surg in sorted(_SURGERY_BLOCKS):
        if _after(surg, "heal"):
            _emit(
                "ordered",
                (surg, "heal"),
                "surgery_before_heal",
                f"Post-surgery healing must run after {surg}, not before it.",
            )
        for ptq in sorted(_PTQ_BLOCKS):
            if _after(surg, ptq):
                _emit(
                    "ordered",
                    (surg, ptq),
                    "surgery_before_ptq",
                    (
                        f"Directional surgery ({surg}) must run on 16-bit weights before "
                        f"post-training quantization ({ptq})."
                    ),
                )
    for target in (
        "rotate",
        "imatrix",
        "gguf_convert",
        "prune_experts",
        "slice_mlp",
        "drop_subblocks",
        *sorted(_PTQ_BLOCKS),
        "trim_vocab",
    ):
        if _after("convert", target):
            _emit(
                "ordered",
                ("convert", target),
                "convert_before_compression_and_ptq",
                (
                    "Architecture conversion (`convert`) must run on 16-bit dense weights "
                    f"before {target}."
                ),
            )
            break
    for target in (
        "imatrix",
        "gguf_convert",
        "prune_experts",
        "slice_mlp",
        "drop_subblocks",
        *sorted(_PTQ_BLOCKS),
    ):
        if _after("rotate", target):
            _emit(
                "ordered",
                ("rotate", target),
                "rotate_before_calibration_and_ptq",
                (
                    f"Offline weight rotation must run on 16-bit weights before {target} so "
                    "calibration statistics and pruning match the rotated basis."
                ),
            )
            break
    if _after("imatrix", "prune_experts") or _after("imatrix", "slice_mlp"):
        _emit(
            "ordered",
            ("imatrix", "prune_experts"),
            "imatrix_before_structural_slicing",
            (
                "16-bit imatrix calibration must precede MoE expert pruning and MLP slicing "
                "so importance statistics guide slicing and subset cleanly."
            ),
        )
    for ptq in sorted(_PTQ_BLOCKS):
        if _after(ptq, "trim_vocab"):
            _emit(
                "ordered",
                (ptq, "trim_vocab"),
                "vocab_trim_after_quantization",
                (
                    "Rule-P BPE vocabulary trimming copies kept quantized rows byte-for-byte "
                    f"and must run after {ptq}."
                ),
            )
            break
    if not specific_hit:
        findings.append(
            _cf(
                tuple(known_blocks),
                "out_of_order",
                (
                    f"Requested block order ({' -> '.join(known_blocks)}) violates the "
                    f"canonical pipeline stage order ({canon_str})."
                ),
                f"Reorder blocks to: {canon_str}.",
                state="ordered",
                stage_order=canonical,
                enforced_blocking=True,
            )
        )


def validate_transform_chain(
    blocks: Sequence[str],
    *,
    model_traits: Mapping[str, Any] | None = None,
    host_kind: str | None = None,
    allow_custom_runtime: bool = False,
    context: Mapping[str, Any] | None = None,
) -> CompatibilityReport:
    """Validate pairwise compatibility, traits, hardware, and stage ordering of a block chain."""
    traits = dict(model_traits or {})
    ctx = dict(context or {})
    host = _normalize_host(host_kind)
    cc = _compute_capability(traits, ctx)
    findings = []
    known = []
    for raw in blocks:
        norm = _normalize_block(raw)
        if norm is None:
            findings.append(
                _cf(
                    (str(raw),),
                    "unknown_block",
                    f"Unknown transformation block {raw!r}.",
                    (
                        "Use a known block from BLOCK_SPECS such as sft, abliterate, "
                        "merge_adapter, rotate, imatrix, dynamic_gguf, trim_vocab, or verify."
                    ),
                )
            )
        else:
            known.append(norm)
    canonical = _canonicalize_blocks(known) if known else CANONICAL_STAGE_ORDER
    bset = set(known)
    if known:
        _check_chain_ordering(known, canonical, findings)
    quant_mode = str(ctx.get("quantization") or "").strip().lower()
    qat_scheme = str(ctx.get("qat_scheme") or "").strip().lower()
    if quant_mode in ("nf4", "affine4") and (
        "qat" in bset or "recovery_qat" in bset or bool(qat_scheme)
    ):
        findings.append(
            _cf(
                ("qlora", "qat"),
                "qlora_qat_incompatible",
                (
                    f"QLoRA ({quant_mode}) cannot be combined with quantization-aware "
                    "training because fake-quant QAT requires 16-bit base weights."
                ),
                (
                    "Remove 4-bit QLoRA quantization to run QAT on 16-bit weights, or drop "
                    "QAT and use PTQ export."
                ),
            )
        )
    if "agem" in bset and not (
        (bset & _RETAIN_ANCHOR_BLOCKS)
        or float(ctx.get("kl_coef") or 0.0) > 0.0
        or bool(ctx.get("adaptive_kl"))
        or bool(ctx.get("safety_anchor"))
    ):
        findings.append(
            _cf(
                ("agem",),
                "agem_without_retain_anchor",
                "A-GEM orthogonal gradient projection requires an active retain or KL anchor.",
                (
                    "Enable --preserve-kl or --adaptive-kl (or the fused_kl, safety_anchor, "
                    "or heal block) alongside A-GEM."
                ),
            )
        )
    if bool(ctx.get("is_quantized_input") or traits.get("is_quantized")):
        for blk in sorted(
            bset & (_SURGERY_BLOCKS | {"convert", "rotate", "prune_experts", "slice_mlp"})
        ):
            findings.append(
                _cf(
                    (blk,),
                    f"{blk}_on_quantized_weights",
                    (
                        f"Block {blk!r} cannot run in place on already-quantized 4-bit/8-bit "
                        "or GGUF weights without severe distortion."
                    ),
                    (
                        f"Run {blk} on the 16-bit base or merged checkpoint first, then "
                        "quantize afterward."
                    ),
                )
            )
    _validate_chain_traits_and_hw(
        bset, traits, ctx, host, cc, qat_scheme, allow_custom_runtime, findings
    )
    return build_compatibility_report(findings, canonical, clean_blocks=tuple(known))


def _validate_chain_traits_and_hw(
    bset: set[str],
    traits: Mapping[str, Any],
    ctx: Mapping[str, Any],
    host: str | None,
    cc: tuple[int, int] | None,
    qat_scheme: str,
    allow_custom_runtime: bool,
    findings: list[CompatibilityFinding],
) -> None:
    if "convert" in bset:
        conv_arch = _arch_of(traits) or ""
        if traits.get("is_hybrid") or any(tok in conv_arch for tok in _HYBRID_MODEL_TYPE_TOKENS):
            findings.append(
                _cf(
                    ("convert",),
                    "convert_already_hybrid",
                    (
                        "Architecture conversion (`convert`) applies to dense softmax "
                        "transformers only, not already-hybrid/SSM models."
                    ),
                    "Remove `convert` for models that already use hybrid/linear attention.",
                )
            )
        if traits.get("is_moe"):
            findings.append(
                _cf(
                    ("convert",),
                    "convert_requires_dense",
                    (
                        "Architecture conversion (`convert`) supports dense MLP transformers "
                        "only, not Mixture-of-Experts models."
                    ),
                    "Use a dense transformer as input to `convert`, or omit `convert`.",
                )
            )
        conv_act = traits.get("hidden_act")
        if (
            isinstance(conv_act, str)
            and conv_act.strip().lower() not in _CONVERT_SUPPORTED_HIDDEN_ACTS
        ):
            findings.append(
                _cf(
                    ("convert",),
                    "convert_requires_swiglu",
                    (
                        "Architecture conversion (`convert`) requires SwiGLU/SiLU MLP "
                        f"layers, got hidden_act={conv_act!r}."
                    ),
                    "Use a SwiGLU/SiLU dense model (such as Qwen3, Qwen2.5, Llama 3, or Mistral).",
                )
            )
    if "steer_live" in bset and (bset & _PTQ_BLOCKS) and "steer_bake" not in bset:
        findings.append(
            _cf(
                ("steer_live", *tuple(sorted(bset & _PTQ_BLOCKS))),
                "unbaked_steering_export",
                (
                    "Live steering hooks apply only to a warm PyTorch session and are not "
                    "carried into GGUF, vLLM, TorchAO, or MLX exports."
                ),
                "Bake the steering vector with the steer_bake block before running PTQ export.",
            )
        )
    if "rotate" in bset and traits.get("absorbable_rotation") is False:
        findings.append(
            _cf(
                ("rotate",),
                "rotation_non_absorbable_arch",
                (
                    "Offline orthogonal weight rotation cannot be absorbed cleanly into this "
                    "architecture's normalization and residual structure."
                ),
                (
                    "Skip offline weight rotation and use imatrix-guided dynamic GGUF "
                    "quantization instead."
                ),
            )
        )
    export_quants = _normalize_quant_list(ctx.get("quant_types") or ctx.get("export_quant"))
    if "recovery_qat" in bset and export_quants:
        mismatched = [q for q in export_quants if q not in _RECOVERY_QAT_MATCHING_QUANTS]
        if mismatched:
            findings.append(
                _cf(
                    ("recovery_qat", *tuple(sorted(bset & _PTQ_BLOCKS))),
                    "recovery_qat_grid_mismatch",
                    (
                        "Sub-4-bit recovery QAT aligns weights to tq2_0/tq1_0 or 2-bit MLX "
                        f"grids, which does not match export quant(s) {', '.join(mismatched)}."
                    ),
                    "Export to tq2_0, tq1_0, or 2-bit MLX to match the recovery QAT grid.",
                    state="degraded",
                )
            )
    if _is_vlm(traits) and (bset & _PTQ_BLOCKS):
        findings.append(
            _cf(
                tuple(sorted(bset & _PTQ_BLOCKS)),
                "vlm_text_only_export",
                (
                    "Text-only quantized exporters (GGUF, TorchAO, vLLM, MLX) cannot export "
                    "a vision-language model with its vision processor intact."
                ),
                "Export the LoRA adapter or merged 16-bit checkpoint instead.",
            )
        )
    if "prune_experts" in bset:
        _check_moe_pruning(
            ctx.get("prune_experts"),
            traits,
            allow_custom_runtime=allow_custom_runtime,
            findings=findings,
        )
    if "slice_mlp" in bset:
        _check_mlp_slicing(traits, allow_custom_runtime=allow_custom_runtime, findings=findings)
    if "drop_subblocks" in bset:
        _check_drop_subblocks(allow_custom_runtime=allow_custom_runtime, findings=findings)
    if "trim_vocab" in bset:
        _check_vocab_trim(traits, findings=findings)
    if "quantize_mlx" in bset and host is not None and host not in _APPLE_HOSTS:
        findings.append(
            _cf(
                ("quantize_mlx",),
                "hardware_mlx_requires_apple_silicon",
                f"MLX quantization requires Apple Silicon (mps); current host is {host!r}.",
                "Export with GGUF, TorchAO, or vLLM on this host instead.",
            )
        )
    if qat_scheme:
        _check_hardware_scheme(qat_scheme, host=host, cc=cc, blocks=("qat",), findings=findings)
    for q_name in export_quants:
        _check_hardware_scheme(
            q_name,
            host=host,
            cc=cc,
            blocks=tuple(sorted(bset & _PTQ_BLOCKS)) or ("quantize_gguf",),
            findings=findings,
        )
    if "fused_kl" in bset:
        reasons = [
            msg
            for cond, msg in (
                (
                    host in ("cpu", *_APPLE_HOSTS),
                    f"host device {host!r} has no CUDA Triton fused kernel",
                ),
                (
                    str(ctx.get("dtype") or "").strip().lower() == "float16",
                    "float16 GradScaler disables the fused kernel",
                ),
                (
                    ctx.get("trainable_lm_head") is True
                    or traits.get("trainable_lm_head") is True
                    or ctx.get("full_finetune") is True,
                    "trainable lm_head requires eager logits",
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
                        "Chunked fused KL will fall back safely to eager PreservationAnchor "
                        f"with higher memory usage ({'; '.join(reasons)})."
                    ),
                    (
                        "Use a CUDA GPU with bfloat16 and a frozen lm_head (LoRA/QLoRA) to "
                        "run the low-VRAM fused KL kernel."
                    ),
                    state="degraded",
                )
            )
    if (
        ("quantize_gguf" in bset)
        and (not (bset & {"imatrix", "dynamic_gguf", "recovery_qat"}))
        and (not ctx.get("imatrix"))
    ):
        low_q = [q for q in export_quants if _is_sub3bit_quant(q)]
        if low_q:
            findings.append(
                _cf(
                    ("quantize_gguf",),
                    "sub3bit_without_imatrix",
                    (
                        f"Sub-3-bit uniform GGUF quantization ({', '.join(low_q)}) without "
                        "imatrix calibration risks severe quality and multi-turn agent "
                        "degradation."
                    ),
                    (
                        "Pass --imatrix --calibration-mode assistant-only, or use --target-vram "
                        "for sensitivity-weighted dynamic mixed-precision GGUF."
                    ),
                    state="degraded",
                )
            )
