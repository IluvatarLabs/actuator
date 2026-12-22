"""Quantized export block validation rules (GGUF, vLLM, MLX, and TorchAO)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from actuator.recipes.compat._artifacts import _local_run_has_train_rows
from actuator.recipes.compat._rules_transform_modify import _extend_compat_findings
from actuator.recipes.compat._rules_transform_train import _add
from actuator.recipes.compat.rules_compose import (
    _UNQUANTIZED_GGUF_TYPES,
    _check_moe_pruning,
    _check_torchao_scheme_and_hw,
)
from actuator.recipes.compat.traits import (
    ModelTraits,
    _gguf_uses_k_quants,
    _is_offline,
    _normalize_kv,
    _normalize_quant_list,
)
from actuator.recipes.contracts import (
    GGUF_DROPS_OUTPUT,
    GGUF_KV_DTYPES,
    MLX_AWQ_MODEL_TYPES,
    MLX_FIXED_MODES,
    MLX_QUANT_PREDICATES,
    VLLM_KV_DTYPES,
    CompatibilityFinding,
    CompatIssue,
)

_GGUF_UNQUANTIZED_KV = frozenset({"f32", "f16", "bf16"})
_MLX_AFFINE_BITS = frozenset({2, 3, 4, 5, 6, 8})
_MLX_AFFINE_GROUP_SIZES = frozenset({32, 64, 128})
_MLX_METHODS = frozenset({"convert", "dynamic-quant", "gptq", "dwq", "awq"})
_VLLM_VERIFIED_PAIRS = frozenset(
    {
        ("none", "rtn"),
        ("none", "gptq"),
        ("none", "autoround"),
        ("spinquant", "rtn"),
        ("smoothquant", "rtn"),
        ("awq", "rtn"),
        ("awq", "gptq"),
        ("quip", "gptq"),
    }
)
_VLLM_FP4_AMBIGUOUS = frozenset({"FP4", "W4A4_FP4", "W4A4-FP4", "INT4_FP4"})
_VLLM_KNOWN_SCHEMES = frozenset(
    {
        "W4A16",
        "W4A16_ASYM",
        "W4A16_SYM",
        "W8A16",
        "W8A8",
        "W4A4",
        "FP8",
        "FP8_DYNAMIC",
        "FP8_BLOCK",
        "NVFP4",
        "MXFP4",
    }
)


def _check_no_gguf_only_opts(
    block: str,
    runtime: str,
    opts: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    gguf_only = [f for f in ("ollama", "kv_quant_v", "imatrix_path") if opts.get(f) is not None]
    if gguf_only:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            f"`{block}` does not support GGUF-only option(s): {', '.join(gguf_only)}.",
            "Remove those options or switch `runtime: gguf`.",
            {"runtime": runtime, "unsupported_fields": gguf_only},
        )


def _val_export_gguf(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    raw_q = opts.get("quant")
    if raw_q is not None and (
        opts.get("target_vram") is not None or opts.get("max_kld") is not None
    ):
        q_items = (
            list(_normalize_quant_list(raw_q))
            if isinstance(raw_q, (str, Sequence))
            else [str(raw_q).strip().lower()]
        )
        if q_items and q_items != ["q4_k_m"]:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                (
                    f"Explicit `--quant {raw_q}` cannot be combined with `--target-vram` or "
                    "`--max-kld`."
                ),
                "Omit `--quant` for dynamic allocation, or omit `--target-vram`/`--max-kld`.",
                {
                    "quant": raw_q,
                    "target_vram": opts.get("target_vram"),
                    "max_kld": opts.get("max_kld"),
                },
            )
    if opts.get("allocation") is not None and (
        opts.get("target_vram") is not None or opts.get("max_kld") is not None
    ):
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            "`--allocation` cannot be combined with `--target-vram` or `--max-kld`.",
            "Omit `--allocation`, or omit `--target-vram` and `--max-kld`.",
            {
                "allocation": str(opts.get("allocation")),
                "target_vram": opts.get("target_vram"),
                "max_kld": opts.get("max_kld"),
            },
        )
    if opts.get("prune_experts") is not None:
        tmap: dict[str, Any] = {"arch": traits.model_type}
        if traits.config_loaded and not traits.offline_missing and traits.artifact_kind != "gguf":
            tmap["is_moe"] = traits.is_moe
        pf_list: list[CompatibilityFinding] = []
        _check_moe_pruning(
            opts.get("prune_experts"),
            tmap,
            allow_custom_runtime=bool(opts.get("allow_custom_runtime", False)),
            findings=pf_list,
        )
        _extend_compat_findings(
            issues, block, pf_list, {"prune_experts": opts.get("prune_experts")}
        )
    if opts.get("trim_vocab") is not None:
        ql = _normalize_quant_list(raw_q)
        if (
            ql
            and (opts.get("target_vram") is None)
            and (opts.get("max_kld") is None)
            and (opts.get("allocation") is None)
            and (all(q in _UNQUANTIZED_GGUF_TYPES for q in ql))
        ):
            _add(
                issues,
                "incompatible",
                "vocab_trim_after_quantization",
                block,
                "Rule-P BPE vocabulary trimming must run on a quantized GGUF.",
                "Quantize the GGUF (for example q4_k_m or --target-vram) before applying --trim-vocab.",
                {"quant": raw_q, "trim_vocab": opts.get("trim_vocab")},
            )
    if opts.get("max_kld") is not None and bool(opts.get("no_judge")):
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                "`--max-kld` requires judging quantized tiers against the 16-bit reference "
                "and cannot be combined with `--no-judge`."
            ),
            "Remove `--no-judge` or omit `--max-kld`.",
            {"max_kld": opts.get("max_kld"), "no_judge": True},
        )
    cal_mode = str(opts.get("calibration_mode") or "full").strip().lower()
    if (
        (bool(opts.get("imatrix")) or cal_mode in {"assistant-dense", "assistant-masked"})
        and not opts.get("imatrix_path")
        and (ctx["calibration_data"] or opts.get("calibration_data")) is None
        and not ctx["has_prior_train"]
        and not _local_run_has_train_rows(traits.source)
    ):
        _add(
            issues,
            "incompatible" if ctx["require_data"] else "degraded",
            "calibration_data_missing",
            block,
            (
                "GGUF importance-matrix calibration (`--imatrix` / `calibration_mode="
                f"{cal_mode}`) requires calibration rows."
            ),
            "Pass `--calibration-data FILE` / `--data FILE` (or omit `--imatrix`).",
            {"imatrix": bool(opts.get("imatrix")), "calibration_mode": cal_mode},
        )
    if traits.gguf_drops_output or (
        ctx["embeddings_untied"] and any(a in GGUF_DROPS_OUTPUT for a in traits.architectures)
    ):
        _add(
            issues,
            "incompatible",
            "gguf_drops_output",
            block,
            (
                "llama.cpp's GGUF converter drops untied `lm_head.weight` on "
                f"{list(traits.architectures)}."
            ),
            "Skip `rotate` before GGUF on this family, or export to `vllm` / `torchao`.",
            {
                "architectures": list(traits.architectures),
                "embeddings_untied": ctx["embeddings_untied"],
            },
        )
    if ctx["basis_rotated"] and opts.get("imatrix_path"):
        _add(
            issues,
            "incompatible",
            "stale_imatrix_after_rotate",
            block,
            (
                "Offline weight rotation changes the activation basis and invalidates any "
                "pre-computed `imatrix_path`."
            ),
            (
                "Recompute the importance matrix after `rotate` (`imatrix: true`, no "
                "pre-rotation `imatrix_path`)."
            ),
            {"imatrix_path": opts.get("imatrix_path")},
        )
    if ctx["basis_rotated"] and _gguf_uses_k_quants(
        raw_q, opts.get("target_vram"), opts.get("max_kld")
    ):
        _add(
            issues,
            "degraded",
            "rotate_gguf_kquant_unproven",
            block,
            (
                "Feeding rotated weights into GGUF K-quants is opt-in and not generally "
                "proven to improve quality."
            ),
            (
                "Verify quality with downstream quantized evaluation or remove `rotate` for "
                "K-quant GGUF."
            ),
            {"quant": raw_q},
        )
    kv = _normalize_kv(opts.get("kv_quant"))
    kv_v = _normalize_kv(opts.get("kv_quant_v"))
    for lbl, val in (("kv_quant", kv), ("kv_quant_v", kv_v)):
        if val is not None and val not in GGUF_KV_DTYPES:
            _add(
                issues,
                "incompatible",
                "kv_quant_unsupported_runtime",
                block,
                f"GGUF / llama.cpp does not support `{lbl}={val!r}`.",
                f"Use one of GGUF's supported KV cache types: {sorted(GGUF_KV_DTYPES)}.",
                {"runtime": "gguf", "kv_quant": val, "allowed": sorted(GGUF_KV_DTYPES)},
            )
    eff_v = kv_v or kv
    if (
        eff_v is not None
        and eff_v in GGUF_KV_DTYPES - _GGUF_UNQUANTIZED_KV
        and traits.head_dim is not None
        and traits.head_dim % 32 != 0
    ):
        _add(
            issues,
            "incompatible",
            "gguf_vcache_head_dim",
            block,
            (
                f"Quantized GGUF V-cache (`{eff_v}`) requires `head_dim` divisible by 32, got "
                f"`head_dim={traits.head_dim}`."
            ),
            "Use `kv_quant: f16` (or `bf16`) for models whose head_dim is not a multiple of 32.",
            {"head_dim": traits.head_dim, "kv_quant": eff_v},
        )
    if traits.is_mla and kv is not None and kv_v is not None and kv != kv_v:
        _add(
            issues,
            "incompatible",
            "gguf_mla_asymmetric_kv",
            block,
            (
                "MLA models require symmetric K and V cache quantization in llama.cpp, got K="
                f"{kv!r} and V={kv_v!r}."
            ),
            "Set matching K and V cache types.",
            {"kv_quant": kv, "kv_quant_v": kv_v},
        )


def _val_export_vllm(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    machine = ctx["machine"]
    pre = str(opts.get("pre_transform") or "none").strip().lower()
    algo = str(opts.get("algorithm") or "rtn").strip().lower()
    scheme = str(opts.get("scheme") or "FP8_DYNAMIC").strip().upper()
    fp4_flag = bool(opts.get("fp4"))
    if pre in {"quarot", "sparsegpt", "2:4"}:
        _add(
            issues,
            "incompatible",
            "vllm_modifier_unavailable",
            block,
            f"llm-compressor does not ship `{pre}`.",
            "Use one of `none`, `spinquant`, `smoothquant`, `awq`, or `quip`.",
            {"pre_transform": pre},
        )
    elif pre == "awq" and algo in {"", "none"}:
        _add(
            issues,
            "incompatible",
            "vllm_awq_requires_quantizer",
            block,
            "`awq` is a scaling pre-transform only and must be paired with `rtn` or `gptq`.",
            "Set `algorithm: rtn` or `algorithm: gptq` alongside `pre_transform: awq`.",
            {"pre_transform": pre, "algorithm": algo},
        )
    elif (pre, algo) not in _VLLM_VERIFIED_PAIRS:
        _add(
            issues,
            "incompatible",
            "vllm_unverified_modifier_pair",
            block,
            (
                f"Unsupported llm-compressor modifier combination `pre_transform={pre!r}` + "
                f"`algorithm={algo!r}`."
            ),
            (
                "Use an upstream-verified pair: (none + rtn/gptq/autoround), (spinquant + "
                "rtn), (smoothquant + rtn), (awq + rtn/gptq), or (quip + gptq)."
            ),
            {"pre_transform": pre, "algorithm": algo},
        )
    elif pre == "smoothquant" and not (scheme == "W8A8" or scheme.startswith("FP8")):
        _add(
            issues,
            "incompatible",
            "vllm_smoothquant_scheme_mismatch",
            block,
            f"`smoothquant` is verified only with W8A8 or FP8 schemes, got {scheme!r}.",
            "Use `scheme: W8A8`, `FP8_DYNAMIC`, or `FP8_BLOCK` with `smoothquant`.",
            {"pre_transform": pre, "scheme": scheme},
        )
    if scheme in _VLLM_FP4_AMBIGUOUS or (scheme == "W4A4" and fp4_flag):
        _add(
            issues,
            "incompatible",
            "vllm_w4a4_fp4_conflation",
            block,
            f"Scheme {scheme!r} conflates integer W4A4 with floating-point FP4.",
            "Use `NVFP4` or `MXFP4` for 4-bit floating-point, or `W4A4` without FP4.",
            {"scheme": scheme, "fp4": fp4_flag},
        )
    elif scheme not in _VLLM_KNOWN_SCHEMES:
        _add(
            issues,
            "incompatible",
            "vllm_unknown_scheme",
            block,
            f"Unknown llm-compressor scheme {scheme!r}.",
            f"Use a supported scheme: {sorted(_VLLM_KNOWN_SCHEMES)}.",
            {"scheme": scheme},
        )
    kv = _normalize_kv(opts.get("kv_quant"))
    if kv is not None:
        if kv not in VLLM_KV_DTYPES:
            _add(
                issues,
                "incompatible",
                "kv_quant_unsupported_runtime",
                block,
                f"vLLM does not support `kv_quant={kv!r}`.",
                f"Use one of vLLM's supported KV cache types: {sorted(VLLM_KV_DTYPES)}.",
                {"runtime": "vllm", "kv_quant": kv, "allowed": sorted(VLLM_KV_DTYPES)},
            )
        elif kv == "fp8" and (traits.is_fused_qkv or traits.is_mla):
            _add(
                issues,
                "incompatible",
                "vllm_kv_fp8_requires_separate_kv",
                block,
                (
                    "vLLM FP8 KV-cache quantization requires separate `k_proj`/`v_proj` "
                    f"layers, which this {'MLA' if traits.is_mla else 'fused QKV'} model ("
                    f"{traits.model_type}) does not have."
                ),
                "Remove `kv_quant: fp8` (use `f16` or `bf16` KV cache).",
                {
                    "model_type": traits.model_type,
                    "is_fused_qkv": traits.is_fused_qkv,
                    "is_mla": traits.is_mla,
                },
            )
    _check_no_gguf_only_opts(block, "vllm", opts, issues)
    if fp4_flag and scheme not in {"NVFP4", "MXFP4", "W4A4"} and scheme not in _VLLM_FP4_AMBIGUOUS:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            f"`fp4: true` conflicts with non-FP4 scheme {scheme!r}.",
            "Use `scheme: NVFP4` or `MXFP4`, or remove `fp4: true`.",
            {"scheme": scheme, "fp4": True},
        )
    known_min = min(machine.compute_caps_sm) if machine.compute_caps_sm else None
    if scheme == "NVFP4" and machine.kind == "cuda":
        if known_min is not None and known_min < 75:
            _add(
                issues,
                "incompatible",
                "sm_unsupported",
                block,
                f"vLLM NVFP4 requires at least SM 75, found SM {known_min}.",
                "Use a Turing (SM 75) or newer NVIDIA GPU, or export to GGUF.",
                {"sm": known_min, "min_sm": 75, "scheme": scheme},
            )
        elif known_min is not None and known_min < 100:
            _add(
                issues,
                "degraded",
                "vllm_nvfp4_below_sm100",
                block,
                (
                    f"NVFP4 on SM {known_min} (below Blackwell SM 100) runs in degraded "
                    "weight-only fallback mode."
                ),
                "Use Blackwell (SM 100+) for native NVFP4 speed, or `W4A16`/`FP8_DYNAMIC`.",
                {"sm": known_min, "recommended_sm": 100, "scheme": scheme},
            )
        elif machine.min_compute_cap_sm is None:
            _add(
                issues,
                "degraded",
                "sm_unknown",
                block,
                (
                    "vLLM `NVFP4` is hardware-sensitive (SM 75+, native SM 100+), but GPU "
                    "compute capability could not be verified."
                ),
                "Verify every visible NVIDIA GPU supports NVFP4, or choose `W4A16`.",
                {
                    "scheme": scheme,
                    "recommended_sm": 100,
                    "known_sm": list(machine.compute_caps_sm),
                },
            )
    elif (
        machine.kind == "cuda"
        and machine.min_compute_cap_sm is None
        and (scheme in {"FP8", "FP8_DYNAMIC", "FP8_BLOCK", "MXFP4"} or kv == "fp8")
    ):
        rec = 100 if scheme == "MXFP4" else 89
        _add(
            issues,
            "degraded",
            "sm_unknown",
            block,
            (
                f"vLLM `{scheme}` is hardware-sensitive (native support on SM {rec}+), but "
                "GPU compute capability could not be verified."
            ),
            f"Verify every visible NVIDIA GPU supports SM {rec}+, or choose `W4A16`.",
            {
                "scheme": scheme,
                "kv_quant": kv,
                "recommended_sm": rec,
                "known_sm": list(machine.compute_caps_sm),
            },
        )
    if (
        (algo in {"gptq", "autoround"} or pre in {"smoothquant", "awq"} or kv == "fp8")
        and (ctx["calibration_data"] or opts.get("calibration_data")) is None
        and not ctx["has_prior_train"]
        and not _local_run_has_train_rows(traits.source)
    ):
        _add(
            issues,
            "incompatible" if ctx["require_data"] else "degraded",
            "calibration_data_missing",
            block,
            (
                f"`export-vllm` ({scheme}, pre_transform={pre}, algorithm={algo}, kv_quant="
                f"{kv or 'none'}) requires calibration rows."
            ),
            "Pass `--calibration-data FILE` (or set `calibration_data` in the pipeline recipe).",
            {"scheme": scheme, "pre_transform": pre, "algorithm": algo, "kv_quant": kv},
        )


def _val_export_mlx_methods(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    *,
    mlx_method: str,
    q_mode: str,
    q_bits: Any,
    q_group: Any,
    issues: list[CompatIssue],
) -> None:
    if mlx_method == "dwq":
        if q_mode != "affine":
            _add(
                issues,
                "incompatible",
                "mlx_dwq_requires_affine",
                block,
                f"MLX `dwq` requires `q_mode: affine`, got {q_mode!r}.",
                "Set `q_mode: affine` with `q_bits < 8` for DWQ.",
                {"mlx_method": mlx_method, "q_mode": q_mode},
            )
        if q_bits is not None and int(q_bits) >= 8:
            _add(
                issues,
                "incompatible",
                "mlx_dwq_requires_lt8",
                block,
                f"MLX `dwq` requires `q_bits < 8`, got `q_bits={q_bits}`.",
                "Use `q_bits: 4` (or 2, 3, 5, 6) for DWQ, or `mlx_method: convert` for 8-bit.",
                {"mlx_method": mlx_method, "q_bits": q_bits},
            )
    if mlx_method == "awq":
        if traits.config_loaded and (traits.model_type or "").lower() not in MLX_AWQ_MODEL_TYPES:
            _add(
                issues,
                "incompatible",
                "mlx_awq_unsupported_model",
                block,
                (
                    f"mlx-lm AWQ does not support model type {traits.model_type!r}; supported "
                    f"types: {sorted(MLX_AWQ_MODEL_TYPES)}."
                ),
                "Use `mlx_method: gptq`, `dwq`, or `convert`.",
                {"model_type": traits.model_type, "supported": sorted(MLX_AWQ_MODEL_TYPES)},
            )
        if _is_offline() and not bool(opts.get("awq_cached")):
            _add(
                issues,
                "incompatible",
                "offline_missing",
                block,
                (
                    "mlx-lm AWQ fetches calibration/config data online and cannot run "
                    "offline unless cached."
                ),
                "Disable offline mode or use `mlx_method: gptq` / `dwq`.",
                {"mlx_method": mlx_method},
            )
    if mlx_method == "dynamic-quant":
        from actuator.actuators import _mlx_compress

        eff_g = int(q_group) if q_group is not None else 64
        min_bpw, max_bpw = _mlx_compress.dynamic_quant_bpw_bounds(eff_g)
        t_bpw = opts.get("target_bpw")
        if t_bpw is None:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                "MLX `dynamic-quant` requires `--target-bpw` (for example 4.5).",
                f"Set `target_bpw` between {min_bpw:.2f} and {max_bpw:.2f}.",
                {"mlx_method": mlx_method},
            )
        elif not (min_bpw - 1e-9 <= float(t_bpw) <= max_bpw + 1e-9):
            _add(
                issues,
                "incompatible",
                "budget_infeasible",
                block,
                (
                    f"MLX `dynamic-quant` `target_bpw={t_bpw!r}` is outside [{min_bpw:.2f}, "
                    f"{max_bpw:.2f}] at `q_group_size={eff_g}`."
                ),
                f"Set `target_bpw` between {min_bpw:.2f} and {max_bpw:.2f}.",
                {
                    "mlx_method": mlx_method,
                    "target_bpw": t_bpw,
                    "min_bpw": min_bpw,
                    "max_bpw": max_bpw,
                    "q_group_size": eff_g,
                },
            )
        elif q_bits is not None:
            low_eff = _mlx_compress.affine_effective_bpw(int(q_bits), eff_g)
            if low_eff > float(t_bpw) + 1e-9 or int(q_bits) >= 8:
                _add(
                    issues,
                    "incompatible",
                    "compat_conflict",
                    block,
                    (
                        f"Explicit `q_bits={q_bits}` (effective {low_eff:.2f} bpw) conflicts "
                        f"with `target_bpw={t_bpw}`."
                    ),
                    (
                        "Omit `q_bits` for `dynamic-quant`, or choose a compatible `q_bits` "
                        "/ `target_bpw`."
                    ),
                    {
                        "mlx_method": mlx_method,
                        "q_bits": q_bits,
                        "q_group_size": eff_g,
                        "effective_bpw": low_eff,
                        "target_bpw": t_bpw,
                    },
                )
    if mlx_method == "gptq" and q_bits is not None and int(q_bits) not in {2, 4, 8}:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            f"MLX `gptq` only supports `q_bits` in {{2, 4, 8}}, got `q_bits={q_bits}`.",
            "Choose `q_bits` in {2, 4, 8} for MLX GPTQ.",
            {"mlx_method": mlx_method, "q_bits": q_bits},
        )
    eff_cal = ctx["calibration_data"] or opts.get("calibration_data")
    if mlx_method in {"gptq", "awq", "dynamic-quant"} and eff_cal is not None:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                f"MLX `{mlx_method}` uses mlx-lm's built-in calibration corpus and does not "
                f"accept `--calibration-data` ({eff_cal})."
            ),
            "Omit `--calibration-data`, or use `mlx_method: dwq`.",
            {"mlx_method": mlx_method, "calibration_data": str(eff_cal)},
        )


def _val_export_mlx(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    if traits.non_interval_hybrid:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            (
                "Apple Silicon MLX (`export-mlx`) requires a fixed full-attention interval "
                "(`(layer + 1) % k == 0`)."
            ),
            "Use a fixed-interval layout in `convert`, or export to `gguf` or `vllm`.",
            {
                "model_type": traits.model_type,
                "full_attention_interval": traits.full_attention_interval,
                "non_interval_hybrid": True,
            },
        )
    mlx_method = str(opts.get("mlx_method") or "convert").strip().lower()
    q_mode = str(opts.get("q_mode") or "affine").strip().lower()
    q_bits = opts.get("q_bits")
    q_group = opts.get("q_group_size")
    pred = opts.get("quant_predicate")
    if mlx_method not in _MLX_METHODS:
        _add(
            issues,
            "incompatible",
            "mlx_unknown_method",
            block,
            f"Unknown MLX compression method {mlx_method!r}.",
            f"Choose one of {sorted(_MLX_METHODS)}.",
            {"mlx_method": mlx_method},
        )
    if q_mode in MLX_FIXED_MODES:
        if mlx_method not in {"convert", "dwq"}:
            _add(
                issues,
                "incompatible",
                "compat_conflict",
                block,
                f"MLX `{mlx_method}` only supports `q_mode: affine`, got {q_mode!r}.",
                f"Use `mlx_method: convert` for `{q_mode}` or set `q_mode: affine`.",
                {"mlx_method": mlx_method, "q_mode": q_mode},
            )
        req_g, req_b = MLX_FIXED_MODES[q_mode]
        if (q_bits is not None and int(q_bits) != req_b) or (
            q_group is not None and int(q_group) != req_g
        ):
            _add(
                issues,
                "incompatible",
                "mlx_mode_fixed_params",
                block,
                (
                    f"MLX `q_mode={q_mode!r}` requires fixed `q_group_size={req_g}` and "
                    f"`q_bits={req_b}`."
                ),
                f"Set `q_group_size: {req_g}` and `q_bits: {req_b}` (or omit both).",
                {
                    "q_mode": q_mode,
                    "required_group_size": req_g,
                    "required_bits": req_b,
                    "q_group_size": q_group,
                    "q_bits": q_bits,
                },
            )
    elif q_mode == "affine":
        if q_bits is not None and int(q_bits) not in _MLX_AFFINE_BITS:
            _add(
                issues,
                "incompatible",
                "mlx_invalid_q_bits",
                block,
                (
                    f"MLX affine quantization supports bits {sorted(_MLX_AFFINE_BITS)}, got "
                    f"{q_bits!r}."
                ),
                "Choose `q_bits` in {2, 3, 4, 5, 6, 8}.",
                {"q_bits": q_bits},
            )
        if q_group is not None and int(q_group) not in _MLX_AFFINE_GROUP_SIZES:
            _add(
                issues,
                "incompatible",
                "mlx_invalid_group_size",
                block,
                (
                    "MLX affine quantization supports group sizes "
                    f"{sorted(_MLX_AFFINE_GROUP_SIZES)}, got {q_group!r}."
                ),
                "Choose `q_group_size` in {32, 64, 128}.",
                {"q_group_size": q_group},
            )
    else:
        _add(
            issues,
            "incompatible",
            "mlx_unknown_mode",
            block,
            f"Unknown MLX quantization mode {q_mode!r}.",
            "Choose `q_mode` in {affine, mxfp4, nvfp4, mxfp8}.",
            {"q_mode": q_mode},
        )
    if pred is not None:
        ps = str(pred).strip()
        if q_mode != "affine":
            _add(
                issues,
                "incompatible",
                "mlx_predicate_requires_affine",
                block,
                f"`--quant-predicate` ({ps}) requires `q_mode: affine`, not {q_mode!r}.",
                "Set `q_mode: affine` or remove `quant_predicate`.",
                {"quant_predicate": ps, "q_mode": q_mode},
            )
        elif ps not in MLX_QUANT_PREDICATES:
            _add(
                issues,
                "incompatible",
                "mlx_unknown_predicate",
                block,
                f"Unknown MLX quant predicate {ps!r}.",
                f"Use one of {sorted(MLX_QUANT_PREDICATES)}.",
                {"quant_predicate": ps},
            )
    _val_export_mlx_methods(
        block,
        traits,
        opts,
        ctx,
        mlx_method=mlx_method,
        q_mode=q_mode,
        q_bits=q_bits,
        q_group=q_group,
        issues=issues,
    )
    kv = _normalize_kv(opts.get("kv_quant"))
    if kv is not None:
        _add(
            issues,
            "incompatible",
            "compat_conflict",
            block,
            f"`--kv-quant {kv}` is not supported on `export-mlx`.",
            "Omit `--kv-quant` during `export-mlx` and pass it at eval/serve time.",
            {"runtime": "mlx", "kv_quant": kv},
        )
    _check_no_gguf_only_opts(block, "mlx", opts, issues)


def _val_export_torchao(
    block: str,
    traits: ModelTraits,
    opts: Mapping[str, Any],
    ctx: Mapping[str, Any],
    issues: list[CompatIssue],
) -> None:
    _check_no_gguf_only_opts(block, "torchao", opts, issues)
    _check_torchao_scheme_and_hw(
        issues,
        block=block,
        scheme=str(opts.get("scheme") or "int4").strip().lower(),
        machine=ctx["machine"],
        os_name=ctx["os_name"],
        arch_name=ctx["arch_name"],
        is_qat=False,
    )
