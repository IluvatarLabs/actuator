"""Chain ordering, export compatibility, adapter composition, and surgery/quantize config compilers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import ValidationError

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat._rules_compose_adapters import (
    _acl_allows_target as _acl_allows_target,
    _dedupe_findings as _dedupe_findings,
    _is_restricted_acl as _is_restricted_acl,
    _is_same_or_within as _is_same_or_within,
    _normalize_modules_to_save as _normalize_modules_to_save,
    _paths_overlap as _paths_overlap,
    acl_allows_target as acl_allows_target,
    check_adapter_composition as check_adapter_composition,
)
from actuator.recipes.compat._rules_compose_chain import (
    _APPLE_HOSTS as _APPLE_HOSTS,
    _CONVERT_SUPPORTED_HIDDEN_ACTS as _CONVERT_SUPPORTED_HIDDEN_ACTS,
    _TEXT_ONLY_EXPORT_FORMATS as _TEXT_ONLY_EXPORT_FORMATS,
    _UNQUANTIZED_GGUF_TYPES as _UNQUANTIZED_GGUF_TYPES,
    _canonicalize_blocks as _canonicalize_blocks,
    _cf as _cf,
    _check_drop_subblocks as _check_drop_subblocks,
    _check_hardware_scheme as _check_hardware_scheme,
    _check_mlp_slicing as _check_mlp_slicing,
    _check_moe_pruning as _check_moe_pruning,
    _check_torchao_scheme_and_hw as _check_torchao_scheme_and_hw,
    _check_vocab_trim as _check_vocab_trim,
    _normalize_block as _normalize_block,
    validate_transform_chain as validate_transform_chain,
)
from actuator.recipes.compat.traits import (
    _as_mapping,
    _compute_capability,
    _is_sub3bit_quant,
    _is_vlm,
    _norm_artifact_kind,
    _normalize_host,
    _normalize_quant_list,
)
from actuator.recipes.contracts import (
    CANONICAL_STAGE_ORDER,
    CompatibilityFinding,
    CompatibilityReport,
    build_compatibility_report,
)

_QUANTIZE_ROUTING_KEYS = frozenset({"format", "model"})
_QUANTIZE_ALLOWED_KEYS_BY_FORMAT: dict[str, frozenset[str]] = {
    "gguf": frozenset(
        {
            "quant",
            "target_vram",
            "max_kld",
            "imatrix",
            "imatrix_path",
            "calibration_mode",
            "calibration_mix",
            "calibration_data",
            "eval_data",
            "kv_quant",
            "kv_quant_v",
            "context",
            "cpu_moe",
            "ollama",
            "no_nextn",
            "mtp",
            "converter",
            "trim_vocab",
            "text_only",
            "no_judge",
            "export_anyway",
            "prune_experts",
            "allocation",
            "allow_custom_runtime",
        }
    ),
    "vllm": frozenset(
        {
            "scheme",
            "pre_transform",
            "algorithm",
            "fp4",
            "kv_quant",
            "calibration_mode",
            "calibration_data",
            "eval_data",
            "export_anyway",
        }
    ),
    "mlx": frozenset(
        {
            "mlx_method",
            "q_bits",
            "q_mode",
            "q_group_size",
            "quant_predicate",
            "target_bpw",
            "dwq_cache_targets",
            "calibration_mode",
            "calibration_data",
            "eval_data",
            "awq_cached",
            "export_anyway",
        }
    ),
    "torchao": frozenset({"scheme", "as_trained", "eval_data", "export_anyway"}),
}
_QUANTIZE_ALIASES_BY_FORMAT: dict[str, dict[str, str]] = {
    "gguf": {"quantization": "quant"},
    "vllm": {"quantization": "scheme", "quant": "scheme", "method": "algorithm"},
    "mlx": {"method": "mlx_method", "bits": "q_bits"},
    "torchao": {"quantization": "scheme", "quant": "scheme"},
}
_VALIDATE_EXPORT_KWARGS = frozenset(
    {
        "target_vram",
        "max_kld",
        "imatrix",
        "prune_experts",
        "slice_mlp",
        "drop_subblocks",
        "trim_vocab",
        "allow_custom_runtime",
        "is_quantized_input",
        "rotate",
        "surgery",
    }
)


def _check_export_transforms_and_quants(
    fmt: str,
    traits: Mapping[str, Any],
    quants: tuple[str, ...],
    canonical: tuple[str, ...],
    is_dynamic_gguf: bool,
    kwargs: Mapping[str, Any],
    findings: list[CompatibilityFinding],
) -> None:
    target_vram = kwargs.get("target_vram")
    max_kld = kwargs.get("max_kld")
    imatrix = bool(kwargs.get("imatrix", False))
    prune_experts = kwargs.get("prune_experts")
    slice_mlp = bool(kwargs.get("slice_mlp", False))
    drop_subblocks = bool(kwargs.get("drop_subblocks", False))
    trim_vocab = kwargs.get("trim_vocab")
    allow_custom_runtime = bool(kwargs.get("allow_custom_runtime", False))
    is_quantized_input = bool(kwargs.get("is_quantized_input", False))
    rotate = bool(kwargs.get("rotate", False))
    surgery = bool(kwargs.get("surgery", False))
    if is_quantized_input:
        for flag, blk, code, msg, rem in (
            (
                surgery,
                "abliterate",
                "surgery_on_quantized_weights",
                (
                    "Directional surgery cannot run cleanly in place on already-quantized "
                    "4-bit/8-bit or GGUF weights."
                ),
                (
                    "Run surgery on the 16-bit base or merged checkpoint first, then "
                    "quantize afterward."
                ),
            ),
            (
                rotate,
                "rotate",
                "rotate_on_quantized_weights",
                "Offline weight rotation requires 16-bit weights prior to quantization.",
                "Apply rotation to the 16-bit checkpoint before quantizing.",
            ),
            (
                prune_experts is not None,
                "prune_experts",
                "prune_experts_on_quantized_weights",
                (
                    "Physical MoE expert pruning requires an unquantized 16-bit GGUF file; "
                    "this input GGUF is already quantized."
                ),
                "Run --prune-experts on the 16-bit base or merged checkpoint before quantizing.",
            ),
            (
                slice_mlp,
                "slice_mlp",
                "slice_mlp_on_quantized_weights",
                (
                    "Wanda per-layer MLP width slicing requires an unquantized 16-bit GGUF "
                    "file; this input GGUF is already quantized."
                ),
                "Run --slice-mlp on the 16-bit base or merged checkpoint before quantizing.",
            ),
        ):
            if flag:
                findings.append(_cf((blk,), code, msg, rem))
    if rotate and traits.get("absorbable_rotation") is False:
        findings.append(
            _cf(
                ("rotate",),
                "rotation_non_absorbable_arch",
                (
                    "Offline orthogonal weight rotation cannot be absorbed cleanly into this "
                    "architecture's normalization layers."
                ),
                "Skip the rotate block and calibrate with --imatrix or --target-vram instead.",
            )
        )
    if target_vram is not None or max_kld is not None:
        if fmt != "gguf":
            findings.append(
                _cf(
                    (fmt,),
                    "dynamic_budget_requires_gguf",
                    (
                        "--target-vram and --max-kld mixed-precision allocation apply only "
                        "to --gguf exports."
                    ),
                    "Pass --gguf alongside --target-vram or --max-kld.",
                )
            )
        if len(quants) > 1:
            findings.append(
                _cf(
                    ("dynamic_gguf",),
                    "multi_quant_with_dynamic_budget",
                    (
                        f"Cannot combine multiple explicit --quant types ({', '.join(quants)}"
                        ") with --target-vram or --max-kld auto-allocation."
                    ),
                    (
                        "Omit --quant (or pass at most one floor type) when using "
                        "--target-vram or --max-kld."
                    ),
                )
            )
    if prune_experts is not None:
        _check_moe_pruning(
            prune_experts, traits, allow_custom_runtime=allow_custom_runtime, findings=findings
        )
    if slice_mlp:
        _check_mlp_slicing(traits, allow_custom_runtime=allow_custom_runtime, findings=findings)
    if drop_subblocks:
        _check_drop_subblocks(allow_custom_runtime=allow_custom_runtime, findings=findings)
    if trim_vocab is not None:
        unquant_only = (
            not is_quantized_input
            and not is_dynamic_gguf
            and all(q in _UNQUANTIZED_GGUF_TYPES for q in quants)
        )
        if fmt != "gguf":
            findings.append(
                _cf(
                    ("trim_vocab", fmt),
                    "vocab_trim_requires_gguf",
                    (
                        "Multi-format GGUF vocabulary trimming (gpt2/bpe/gemma4/llama/t5) "
                        "operates on quantized GGUF files."
                    ),
                    "Use --gguf with --trim-vocab.",
                )
            )
        elif unquant_only:
            findings.append(
                _cf(
                    ("trim_vocab", "quantize_gguf"),
                    "vocab_trim_after_quantization",
                    (
                        "Multi-format GGUF vocabulary trimming must run after quantization "
                        "so kept quantized tensor rows are copied byte-for-byte without "
                        "requantizing."
                    ),
                    (
                        "Quantize the GGUF (for example q4_k_m or --target-vram) before "
                        "applying --trim-vocab."
                    ),
                    state="ordered",
                    stage_order=canonical,
                    enforced_blocking=True,
                )
            )
        _check_vocab_trim(traits, findings=findings)
    if rotate and not is_quantized_input and (imatrix or prune_experts is not None or slice_mlp):
        downstream = tuple(
            n
            for n, on in (
                ("imatrix", imatrix),
                ("prune_experts", prune_experts is not None),
                ("slice_mlp", slice_mlp),
            )
            if on
        )
        findings.append(
            _cf(
                ("rotate", *downstream),
                "rotate_before_calibration_and_slicing",
                (
                    "Offline weight rotation must precede imatrix calibration and MoE/MLP "
                    "structural slicing so activation statistics match the rotated basis."
                ),
                f"Execute in canonical order: {' -> '.join(canonical)}.",
                state="ordered",
                stage_order=canonical,
                enforced_blocking=False,
            )
        )
    if (fmt == "gguf") and (not imatrix) and (not is_dynamic_gguf):
        low_q = [q for q in quants if _is_sub3bit_quant(q)]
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


def validate_export_compatibility(
    *,
    format: str,
    model_traits: Mapping[str, Any] | None = None,
    quant_types: Sequence[str] = (),
    host_kind: str | None = None,
    **kwargs: Any,
) -> CompatibilityReport:
    """Validate an export or compression pipeline request before running external tools."""
    unknown = set(kwargs) - _VALIDATE_EXPORT_KWARGS
    if unknown:
        raise TypeError(
            f"validate_export_compatibility() got unexpected keyword argument(s): {sorted(unknown)}"
        )
    fmt = str(format).strip().lower()
    traits = dict(model_traits or {})
    quants = _normalize_quant_list(quant_types)
    host = _normalize_host(host_kind)
    cc = _compute_capability(traits, None)
    findings: list[CompatibilityFinding] = []
    is_dynamic_gguf = fmt == "gguf" and (
        kwargs.get("target_vram") is not None or kwargs.get("max_kld") is not None
    )
    export_block = (
        "dynamic_gguf"
        if is_dynamic_gguf
        else (_normalize_block(f"quantize_{fmt}") if fmt in _TEXT_ONLY_EXPORT_FORMATS else None)
    )
    active = [
        blk
        for cond, blk in (
            (bool(kwargs.get("surgery", False)), "abliterate"),
            (bool(kwargs.get("rotate", False)), "rotate"),
            (bool(kwargs.get("imatrix", False)), "imatrix"),
            (kwargs.get("prune_experts") is not None, "prune_experts"),
            (bool(kwargs.get("slice_mlp", False)), "slice_mlp"),
            (bool(kwargs.get("drop_subblocks", False)), "drop_subblocks"),
            (export_block is not None, export_block or ""),
            (kwargs.get("trim_vocab") is not None, "trim_vocab"),
        )
        if cond and blk
    ]
    canonical = _canonicalize_blocks(active) if active else CANONICAL_STAGE_ORDER

    from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

    if _norm_artifact_kind(
        traits.get("artifact_kind")
    ) == "cartridge-bundle" and unsupported_cartridge_export_targets(fmt):
        findings.append(
            _cf(
                ("cartridge", fmt),
                "cartridge_unsupported_target",
                (
                    f"Soft-prompt cartridge bundles cannot be exported to {fmt!r}; only "
                    "Hugging Face `inputs_embeds` serving is supported."
                ),
                (
                    "Load the cartridge bundle directly with "
                    "`actuator.load_cartridge(bundle_dir)` and serve via "
                    "`prepare_inputs_embeds(...)`."
                ),
            )
        )
    if _is_vlm(traits) and fmt in _TEXT_ONLY_EXPORT_FORMATS:
        findings.append(
            _cf(
                (export_block or fmt,),
                "vlm_text_only_export",
                (
                    f"Text-only quantized export format {fmt!r} cannot export a "
                    "vision-language model with its vision processor intact."
                ),
                "Export the LoRA adapter or merged 16-bit checkpoint instead.",
            )
        )
    if fmt == "mlx" and host is not None and host not in _APPLE_HOSTS:
        findings.append(
            _cf(
                ("quantize_mlx",),
                "hardware_mlx_requires_apple_silicon",
                f"MLX export requires Apple Silicon (mps); current host is {host!r}.",
                "Export to GGUF, TorchAO, or vLLM on this host instead.",
            )
        )
    for q_name in quants:
        _check_hardware_scheme(
            q_name, host=host, cc=cc, blocks=(export_block or fmt,), findings=findings
        )
    _check_export_transforms_and_quants(
        fmt, traits, quants, canonical, is_dynamic_gguf, kwargs, findings
    )
    return build_compatibility_report(findings, canonical, clean_blocks=tuple(active))


def normalize_quantize_step_config(
    step_id: str,
    config: Mapping[str, Any],
    *,
    fmt_override: str | None = None,
    step_kind: str = "quantize",
) -> tuple[str, dict[str, Any]]:
    """Normalize and strictly allowlist ``quantize`` (or PTQ ``export``) step options."""
    fmt = str(fmt_override or config.get("format") or "gguf").strip().lower()
    if fmt not in _QUANTIZE_ALLOWED_KEYS_BY_FORMAT:
        raise ActuatorRefusal(
            (
                f"Step {step_id!r} ({step_kind}) unsupported quantization format {fmt!r}; "
                "supported formats are 'gguf', 'vllm', 'mlx', and 'torchao'."
            ),
            code="quantize_unknown_format",
            facts={"step_id": step_id, "format": fmt},
        )
    allowed = _QUANTIZE_ALLOWED_KEYS_BY_FORMAT[fmt]
    aliases = _QUANTIZE_ALIASES_BY_FORMAT[fmt]
    normalized = {}
    sources = {}
    unused = []
    for raw_key, raw_val in config.items():
        if raw_val is None or raw_key in _QUANTIZE_ROUTING_KEYS:
            continue
        canon = raw_key if raw_key in allowed else aliases.get(raw_key)
        if canon is None:
            unused.append(str(raw_key))
            continue
        if canon in normalized:

            def _cmp(v: Any) -> Any:
                return (
                    (
                        v.strip().upper()
                        if (canon == "scheme" and fmt == "vllm")
                        else v.strip().lower()
                    )
                    if isinstance(v, str)
                    else v
                )

            if _cmp(normalized[canon]) != _cmp(raw_val):
                raise ActuatorRefusal(
                    (
                        f"Step {step_id!r} ({step_kind}, format={fmt!r}) sets conflicting `"
                        f"{sources[canon]}={normalized[canon]!r}` and `{raw_key}={raw_val!r}`."
                    ),
                    code="compat_conflict",
                    facts={
                        "step_id": step_id,
                        "format": fmt,
                        "option_a": sources[canon],
                        "option_b": raw_key,
                    },
                )
        else:
            normalized[canon], sources[canon] = raw_val, str(raw_key)
    if unused:
        bad = sorted(unused)
        raise ActuatorRefusal(
            (
                f"Step {step_id!r} ({step_kind}, format={fmt!r}) does not accept option(s): "
                f"{', '.join(bad)}."
            ),
            code="quantize_incompatible_options",
            facts={"step_id": step_id, "format": fmt, "unsupported": bad},
        )
    if fmt == "vllm" and isinstance(normalized.get("scheme"), str):
        normalized["scheme"] = normalized["scheme"].strip().upper()
    elif fmt == "torchao" and isinstance(normalized.get("scheme"), str):
        normalized["scheme"] = normalized["scheme"].strip().lower()
    elif fmt == "mlx" and isinstance(normalized.get("mlx_method"), str):
        normalized["mlx_method"] = normalized["mlx_method"].strip().lower()
    if fmt == "vllm" and isinstance(normalized.get("algorithm"), str):
        normalized["algorithm"] = normalized["algorithm"].strip().lower()
    return fmt, normalized


def compile_abliterate_surgery_settings(
    step_id: str, step_config: Mapping[str, Any], recipe_body: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Compile ONE canonical surgery configuration for modular ``abliterate`` steps."""
    from actuator.recipes.schema import SurgerySection

    body = _as_mapping(recipe_body)
    transform = _as_mapping(_as_mapping(recipe_body).get("transform"))
    raw_surg = _as_mapping(transform.get("surgery"))
    engine_cands: list[tuple[str, str]] = []
    for label, raw_v in (
        ("config.tool", step_config.get("tool")),
        ("config.method", step_config.get("method")),
        ("transform.tool", transform.get("tool")),
        ("transform.surgery.engine", raw_surg.get("engine")),
    ):
        if raw_v is not None and str(raw_v).strip():
            norm_v = str(raw_v).strip().lower()
            if norm_v not in ("actuator", "heretic", "spellbreaker"):
                raise ActuatorRefusal(
                    (
                        f"Step {step_id!r} (abliterate) unsupported surgery engine/method "
                        f"{raw_v!r} in {label}; expected 'actuator', 'spellbreaker', or "
                        "'heretic'."
                    ),
                    code="abliterate_invalid_config",
                    facts={"step_id": step_id, "field": label, "value": raw_v},
                )
            engine_cands.append((label, norm_v))
    method_name = "actuator"
    if engine_cands:
        first_lbl, first_val = engine_cands[0]
        for other_lbl, other_val in engine_cands[1:]:
            if other_val != first_val:
                raise ActuatorRefusal(
                    (
                        f"Step {step_id!r} (abliterate) sets conflicting surgery engines: "
                        f"{first_lbl}={first_val!r} vs {other_lbl}={other_val!r}."
                    ),
                    code="compat_conflict",
                    facts={"step_id": step_id, "field_a": first_lbl, "field_b": other_lbl},
                )
        method_name = first_val
    section_engine = "heretic" if method_name == "heretic" else "actuator"
    cfg_mode = (
        str(step_config["mode"]).strip().lower()
        if (step_config.get("mode") is not None and str(step_config["mode"]).strip())
        else None
    )
    surg_mode = (
        str(raw_surg["mode"]).strip().lower()
        if (raw_surg.get("mode") is not None and str(raw_surg["mode"]).strip())
        else None
    )
    if cfg_mode is not None and surg_mode is not None and cfg_mode != surg_mode:
        raise ActuatorRefusal(
            (
                f"Step {step_id!r} (abliterate) sets conflicting modes: config.mode="
                f"{step_config.get('mode')!r} vs transform.surgery.mode="
                f"{raw_surg.get('mode')!r}."
            ),
            code="compat_conflict",
            facts={
                "step_id": step_id,
                "config_mode": step_config.get("mode"),
                "surgery_mode": raw_surg.get("mode"),
            },
        )
    mode_val = cfg_mode or surg_mode or "refusal"
    if mode_val not in ("refusal", "overrefusal", "topic"):
        raise ActuatorRefusal(
            (
                f"Step {step_id!r} (abliterate) invalid mode {mode_val!r}; expected "
                "'refusal', 'overrefusal', or 'topic'."
            ),
            code="abliterate_invalid_config",
            facts={"step_id": step_id, "mode": mode_val},
        )
    explicit_outs: list[tuple[str, str]] = []
    for label, raw_v in (
        ("transform.surgery.output", raw_surg.get("output")),
        ("config.output", step_config.get("output")),
        ("config.export_mode", step_config.get("export_mode")),
        ("recipe.export_mode", body.get("export_mode")),
    ):
        if raw_v is not None and str(raw_v).strip():
            nv = str(raw_v).strip().lower()
            if nv not in ("adapter", "merged"):
                raise ActuatorRefusal(
                    (
                        f"Step {step_id!r} (abliterate) unsupported output/export_mode "
                        f"{raw_v!r} in {label}; expected 'merged' or 'adapter'."
                    ),
                    code="abliterate_invalid_config",
                    facts={"step_id": step_id, "field": label, "value": raw_v},
                )
            explicit_outs.append((label, nv))
    if len(explicit_outs) > 1:
        first_o_lbl, first_o_val = explicit_outs[0]
        for other_o_lbl, other_o_val in explicit_outs[1:]:
            if other_o_val != first_o_val:
                raise ActuatorRefusal(
                    (
                        f"Step {step_id!r} (abliterate) sets conflicting outputs: "
                        f"{first_o_lbl}={first_o_val!r} vs {other_o_lbl}={other_o_val!r}."
                    ),
                    code="compat_conflict",
                    facts={"step_id": step_id, "field_a": first_o_lbl, "field_b": other_o_lbl},
                )
    output_val = explicit_outs[0][1] if explicit_outs else "merged"
    section_payload: dict[str, Any] = {**raw_surg, "engine": section_engine, "mode": mode_val}
    for s_key in (
        "trials",
        "rank",
        "biproject",
        "norm_preserve",
        "heal",
        "heal_steps",
        "topic_pos",
        "topic_neg",
        "protect",
        "eval_topic",
        "topic_scorer",
        "gate_behavior",
    ):
        if s_key not in section_payload and step_config.get(s_key) is not None:
            section_payload[s_key] = step_config[s_key]
    if explicit_outs or section_engine != "heretic":
        section_payload["output"] = output_val
    else:
        section_payload.pop("output", None)
    try:
        validated = SurgerySection.model_validate(section_payload)
    except (ValidationError, ValueError, TypeError) as exc:
        raise ActuatorRefusal(
            f"Step {step_id!r} (abliterate) invalid surgery configuration: {exc}",
            code="abliterate_invalid_config",
            facts={"step_id": step_id},
        ) from exc
    return {
        "method": method_name,
        "engine": validated.engine,
        "mode": validated.mode,
        "output": "merged" if validated.engine == "heretic" else output_val,
        "section_payload": section_payload,
        "section": validated,
        "explicit_trials": "trials" in raw_surg or step_config.get("trials") is not None,
        "explicit_rank": "rank" in raw_surg or step_config.get("rank") is not None,
    }
