"""Promoted Stage 4-7 contract validators: rotate, prune_moe, quantize, eval, and export."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat._artifacts import (
    _is_quantized_local_artifact,
    _resolve_export_selected_outputs,
    _resolve_mlx_config_dir_for_compat,
)
from actuator.recipes.compat.rules_compose import normalize_quantize_step_config
from actuator.recipes.compat.rules_pipeline import (
    _PTQ_EXPORT_FORMATS,
    _add_hf,
    _PipelineView,
    _StepView,
)
from actuator.recipes.compat.rules_transform import validate_block
from actuator.recipes.compat.traits import ModelTraits, _as_float
from actuator.recipes.contracts import HarnessCompatFinding
from actuator.recipes.hardware import Machine
from actuator.recipes.stages import parse_step_input_ref

_ALLOWED_STAGE7_FORMATS = frozenset(
    {
        "",
        "passthrough",
        "adapter",
        "merged",
        "gguf",
        "vllm",
        "mlx",
        "torchao",
        "bundle",
        "cartridge_bundle",
    }
)


def _check_rotate_prune_step(
    step: _StepView,
    traits: Any,
    s_model: str,
    st: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    if step.kind == "rotate":
        raw_rots = step.config.get("rotations")
        if raw_rots is not None:
            items = (
                [p.strip().lower() for p in raw_rots.split(",") if p.strip()]
                if isinstance(raw_rots, str)
                else (
                    [str(p).strip().lower() for p in raw_rots if str(p).strip()]
                    if isinstance(raw_rots, (list, tuple))
                    else []
                )
            )
            if not items or any(r not in ("r1", "r2") for r in items):
                _add_hf(
                    findings,
                    "incompatible",
                    "rotate_invalid_config",
                    "rotate",
                    "rotations",
                    (
                        f"`rotate` ({step.step_id!r}) rotations must be a non-empty subset of "
                        f"['r1', 'r2'], got {raw_rots!r}."
                    ),
                    remedy="Set `rotations: ['r1', 'r2']`, `['r1']`, or `['r2']`.",
                    stage_ids=(step.step_id,),
                )
        tt = str(step.config.get("transform_type") or "hadamard").strip().lower()
        if tt not in ("hadamard", "random-hadamard"):
            _add_hf(
                findings,
                "incompatible",
                "rotate_invalid_config",
                "rotate",
                "transform_type",
                (
                    f"`rotate` ({step.step_id!r}) transform_type must be 'hadamard' or "
                    f"'random-hadamard', got {step.config.get('transform_type')!r}."
                ),
                remedy="Use `transform_type: hadamard` or `random-hadamard`.",
                stage_ids=(step.step_id,),
            )
        raw_bs = step.config.get("block_size", "auto")
        bs_val: int | str = "auto"
        bs_ok = isinstance(raw_bs, str) and raw_bs.strip().lower() == "auto"
        if (
            not bs_ok
            and not isinstance(raw_bs, bool)
            and (isinstance(raw_bs, int) or (isinstance(raw_bs, str) and raw_bs.strip().isdigit()))
        ):
            bs_val = int(raw_bs)
            bs_ok = bs_val > 0
        if not bs_ok:
            _add_hf(
                findings,
                "incompatible",
                "rotate_invalid_config",
                "rotate",
                "block_size",
                (
                    f"`rotate` ({step.step_id!r}) block_size must be 'auto' or a positive "
                    f"integer, got {raw_bs!r}."
                ),
                remedy="Set `block_size: auto` or a positive integer.",
                stage_ids=(step.step_id,),
            )
        elif tt == "random-hadamard" and (
            bs_val == "auto" or (isinstance(bs_val, int) and (bs_val & (bs_val - 1)) == 0)
        ):
            _add_hf(
                findings,
                "incompatible",
                "rotate_invalid_config",
                "rotate",
                "transform_type",
                (
                    f"`rotate` ({step.step_id!r}) `transform_type: random-hadamard` requires "
                    "a non-power-of-2 `block_size`."
                ),
                remedy="Use `transform_type: hadamard` or a non-power-of-2 `block_size`.",
                stage_ids=(step.step_id,),
            )
        if step.config.get("strip_quantization_config") is False:
            _add_hf(
                findings,
                "incompatible",
                "rotate_invalid_config",
                "rotate",
                "strip_quantization_config",
                f"`rotate` ({step.step_id!r}) does not support `strip_quantization_config: false`.",
                remedy="Set `strip_quantization_config: true`.",
                stage_ids=(step.step_id,),
            )
    else:
        quant = (
            str(step.recipe_body.get("quantization") or step.config.get("quantization") or "")
            .strip()
            .lower()
        )
        if traits.is_moe is False:
            _add_hf(
                findings,
                "incompatible",
                "prune_moe_requires_moe",
                "prune_moe",
                "model_traits",
                (
                    f"`prune_moe` ({step.step_id!r}) requires a Mixture-of-Experts model, but "
                    "the target model is dense."
                ),
                remedy="Remove `prune_moe` for dense models.",
                stage_ids=(step.step_id,),
            )
        if quant or traits.is_quantized or st["weight_state"] == "quantized":
            ql = quant or traits.quant_detail or "quantized"
            _add_hf(
                findings,
                "incompatible",
                "prune_on_quantized_weights",
                "prune_moe",
                f"quantized:{ql}",
                (
                    f"`prune_moe` ({step.step_id!r}) requires 16-bit HF weights and cannot "
                    f"run on pre-quantized weights ({ql})."
                ),
                remedy="Run `prune_moe` on 16-bit weights ahead of PTQ quantization.",
                stage_ids=(step.step_id,),
                spec_label="Ordered",
            )
        pm = step.config.get("method")
        if pm is not None and str(pm).strip().lower() != "reap":
            _add_hf(
                findings,
                "incompatible",
                "prune_moe_invalid_config",
                "prune_moe",
                "method",
                f"`prune_moe` ({step.step_id!r}) only supports `method: reap`, got {pm!r}.",
                remedy="Set `method: reap`.",
                stage_ids=(step.step_id,),
            )
        kr = step.config.get("keep_ratio")
        if kr is not None and (
            isinstance(kr, bool)
            or not isinstance(kr, (int, float))
            or not math.isfinite(float(kr))
            or not (0.0 < float(kr) < 1.0)
        ):
            _add_hf(
                findings,
                "incompatible",
                "prune_moe_invalid_config",
                "prune_moe",
                "keep_ratio",
                (
                    f"`prune_moe` ({step.step_id!r}) keep_ratio must be strictly between 0 "
                    f"and 1, got {kr!r}."
                ),
                remedy="Choose a keep_ratio such as 0.75.",
                stage_ids=(step.step_id,),
            )
        cs = step.config.get("calibration_samples")
        if cs is not None and (isinstance(cs, bool) or not isinstance(cs, int) or cs <= 0):
            _add_hf(
                findings,
                "incompatible",
                "prune_moe_invalid_config",
                "prune_moe",
                "calibration_samples",
                (
                    f"`prune_moe` ({step.step_id!r}) calibration_samples must be a positive "
                    f"integer, got {cs!r}."
                ),
                remedy="Set `calibration_samples` to a positive integer.",
                stage_ids=(step.step_id,),
            )
    st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
        "16bit",
        None,
        "16bit",
    )
    if s_model:
        st["latest_16bit"] = s_model


def _check_quantize_step(
    step: _StepView,
    pipeline: _PipelineView,
    traits: Any,
    s_model: str,
    st: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    from actuator.actuators.quantize import TORCHAO_SCHEMES, TORCHAO_UNSUPPORTED

    fmt = str(step.config.get("format") or "gguf").strip().lower()
    try:
        fmt, q_opts = normalize_quantize_step_config(
            step.step_id, step.config, step_kind="quantize"
        )
    except ActuatorRefusal as exc:
        _add_hf(
            findings,
            "incompatible",
            str(exc.code or "quantize_incompatible_options"),
            "quantize",
            f"format:{fmt}",
            str(exc),
            remedy="Use only options supported by the chosen `format` without conflicting aliases.",
            stage_ids=(step.step_id,),
        )
        q_opts = None
    if q_opts is not None and fmt == "torchao":
        sch = str(q_opts.get("scheme") or "int4").strip().lower()
        if sch in TORCHAO_UNSUPPORTED or sch == "mxfp4":
            why = (
                "mxfp4 is QAT-only and is not exportable by TorchAO PTQ"
                if sch == "mxfp4"
                else TORCHAO_UNSUPPORTED[sch]
            )
            _add_hf(
                findings,
                "incompatible",
                "torchao_scheme_unsupported",
                "quantize",
                f"torchao:{sch}",
                f"TorchAO scheme {sch!r} on step {step.step_id!r} cannot be exported ({why}).",
                remedy=f"Choose one of {sorted(TORCHAO_SCHEMES)}.",
                stage_ids=(step.step_id,),
            )
        elif sch not in TORCHAO_SCHEMES:
            _add_hf(
                findings,
                "incompatible",
                "torchao_scheme_unknown",
                "quantize",
                f"torchao:{sch}",
                f"Unknown TorchAO scheme {sch!r} on step {step.step_id!r}.",
                remedy=f"Choose one of {sorted(TORCHAO_SCHEMES)}.",
                stage_ids=(step.step_id,),
            )
    elif q_opts is not None and fmt == "vllm":
        vsch = str(q_opts.get("scheme") or "FP8_DYNAMIC").strip().upper()
        vopts = {
            "scheme": vsch,
            "pre_transform": q_opts.get("pre_transform") or "none",
            "algorithm": q_opts.get("algorithm") or "rtn",
            "fp4": bool(q_opts.get("fp4", False)),
            **({"kv_quant": q_opts["kv_quant"]} if q_opts.get("kv_quant") is not None else {}),
        }
        vrep = validate_block(
            "export-vllm",
            ModelTraits(
                source=s_model or pipeline.model or "<pipeline>",
                is_moe=bool(traits.is_moe),
                artifact_kind="hf-16bit",
                config_loaded=False,
            ),
            options=vopts,
            machine=Machine("cuda", (96.0,), ("GPU-0",), (96.0,), ((12, 0),)),
            host_os="linux",
            host_arch="x86_64",
            require_data=False,
            allow_unavailable=True,
        )
        for iss in vrep.issues:
            if iss.state == "incompatible" and iss.code not in (
                "offline_missing",
                "hardware_host_unsupported",
                "sm_unsupported",
                "requires_cuda",
            ):
                _add_hf(
                    findings,
                    "incompatible",
                    "vllm_scheme_unknown" if iss.code == "vllm_unknown_scheme" else iss.code,
                    "quantize",
                    f"vllm:{vsch}",
                    f"Step {step.step_id!r} (quantize/vllm): {iss.message}",
                    remedy=iss.remedy,
                    stage_ids=(step.step_id,),
                )
    elif q_opts is not None and fmt == "mlx":
        _check_quantize_mlx_opts(step, traits, s_model, q_opts, findings)
    st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
        "quantized",
        None,
        "quantized",
    )


def _check_quantize_mlx_opts(
    step: _StepView,
    traits: Any,
    s_model: str,
    q_opts: Mapping[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    from actuator.actuators._mlx_compress import (
        MLX_AWQ_MODEL_TYPES,
        MLX_METHODS,
        validate_mlx_options,
    )

    raw_qb = q_opts.get("q_bits")
    raw_qgs = q_opts.get("q_group_size")
    if raw_qb is not None and (isinstance(raw_qb, bool) or not isinstance(raw_qb, int)):
        _add_hf(
            findings,
            "incompatible",
            "mlx_invalid_q_bits",
            "quantize",
            "q_bits",
            f"MLX `quantize` ({step.step_id!r}) q_bits must be an integer, got {raw_qb!r}.",
            remedy="Set `q_bits` to an integer (e.g. 4, 5, 6, or 8).",
            stage_ids=(step.step_id,),
        )
        return
    if raw_qgs is not None and (isinstance(raw_qgs, bool) or not isinstance(raw_qgs, int)):
        _add_hf(
            findings,
            "incompatible",
            "mlx_invalid_group_size",
            "quantize",
            "q_group_size",
            (
                f"MLX `quantize` ({step.step_id!r}) q_group_size must be a positive integer, "
                f"got {raw_qgs!r}."
            ),
            remedy="Set `q_group_size` to 32, 64, or 128.",
            stage_ids=(step.step_id,),
        )
        return
    mm = str(q_opts.get("mlx_method") or "convert").strip().lower()
    qm = str(q_opts.get("q_mode") or "affine").strip().lower()
    bpw = _as_float(q_opts.get("target_bpw"))
    mlx_dir = _resolve_mlx_config_dir_for_compat(s_model)
    kw: dict[str, Any] = {
        "q_mode": qm,
        "q_group_size": raw_qgs,
        "quant_predicate": q_opts.get("quant_predicate"),
        "offline": False,
    }
    if raw_qb is not None:
        kw["q_bits"] = raw_qb
    try:
        if (
            mm == "awq"
            and mlx_dir is None
            and not (s_model and Path(s_model).expanduser().exists())
        ):
            if traits.model_type and traits.model_type not in MLX_AWQ_MODEL_TYPES:
                raise ActuatorRefusal(
                    f"--mlx-method awq does not support model_type {traits.model_type!r}.",
                    code="model_unsupported",
                )
            validate_mlx_options(Path("."), method="convert", **kw)
            if qm != "affine":
                raise ActuatorRefusal(
                    f"--mlx-method awq only supports q_mode='affine', not q_mode={qm!r}."
                )
            if q_opts.get("quant_predicate") is not None:
                raise ActuatorRefusal("--quant-predicate cannot be combined with --mlx-method awq.")
        else:
            validate_mlx_options(
                mlx_dir if mlx_dir is not None else Path(s_model or "."),
                method=mm,
                target_bpw=bpw,
                **kw,
            )
    except ActuatorRefusal as exc:
        code = (
            "mlx_invalid_method"
            if mm not in MLX_METHODS
            else (
                "mlx_invalid_q_bits"
                if ("q_bits" in str(exc) or "bit" in str(exc).lower())
                else "mlx_invalid_config"
            )
        )
        _add_hf(
            findings,
            "incompatible",
            code,
            "quantize",
            "mlx",
            f"MLX `quantize` ({step.step_id!r}): {exc}",
            remedy=f"Use supported MLX options (mlx_method in {list(MLX_METHODS)}).",
            stage_ids=(step.step_id,),
        )


def _check_eval_step(
    step: _StepView,
    traits: Any,
    s_model: str,
    st: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    if step.kind in ("eval_safety", "eval_epistemic"):
        from actuator.eval.providers import validate_judge_against_policy

        exp_q = False
        exp_non_q = False
        if step.config.get("model"):
            if traits.is_quantized or _is_quantized_local_artifact(step.config["model"]):
                exp_q = True
            else:
                exp_non_q = True
        for k, ref in step.inputs.items():
            p = parse_step_input_ref(ref, known_step_ids=st["known_ids"])
            if p is None:
                continue
            if p[0] == "step":
                an = str(p[2] or "").strip().lower().replace("-", "_")
                fst = st["emitted_state"].get(p[1])
                if an in _PTQ_EXPORT_FORMATS or fst == "quantized":
                    exp_q = True
                elif an in ("merged", "adapter") or fst in ("16bit", "adapter"):
                    exp_non_q = True
            elif k in ("model", "merged", "adapter", "source", "input"):
                if _is_quantized_local_artifact(str(p[1])):
                    exp_q = True
                else:
                    exp_non_q = True
        if exp_q or (st["weight_state"] == "quantized" and not exp_non_q):
            _add_hf(
                findings,
                "incompatible",
                f"{step.kind}_on_quantized_weights",
                step.kind,
                "quantize",
                (
                    f"`{step.kind}` ({step.step_id!r}) requires 16-bit HF weights or a PEFT "
                    "adapter and cannot evaluate quantized checkpoints directly."
                ),
                remedy=f"Place `{step.kind}` before `quantize`, or wire a 16-bit/adapter input.",
                stage_ids=(step.step_id,),
                spec_label="Ordered",
            )
        rj = step.config.get("judge") or step.config.get("verdict_judge")
        if isinstance(rj, str):
            jc = rj.strip()
            if (
                jc
                and (jc.lower() not in ("rule-based", "rule_based", "none", "heuristic"))
                and (s_model)
            ):
                try:
                    validate_judge_against_policy(
                        jc,
                        s_model,
                        allow_smaller_judge=True,
                        context=f"step {step.step_id!r} ({step.kind})",
                    )
                except ActuatorRefusal as exc:
                    _add_hf(
                        findings,
                        "incompatible",
                        f"{step.kind}_same_family_judge",
                        step.kind,
                        "policy_model",
                        str(exc),
                        remedy="Pick a judge from a different model family or leave `judge` unset.",
                        stage_ids=(step.step_id,),
                    )
        return
    rt = step.config.get("runtime")
    if rt is not None and str(rt).strip().lower() not in (
        "auto",
        "gguf",
        "vllm",
        "mlx",
        "torchao",
    ):
        _add_hf(
            findings,
            "incompatible",
            "eval_quantized_invalid_runtime",
            "eval_quantized",
            f"runtime:{rt}",
            (
                f"`eval_quantized` ({step.step_id!r}) runtime must be one of 'auto', 'gguf', "
                f"'vllm', 'mlx', 'torchao', got {rt!r}."
            ),
            remedy="Set `runtime: auto` or a supported quantized runtime.",
            stage_ids=(step.step_id,),
        )
    if (
        not st["has_any_quantize"]
        and not step.inputs
        and not step.config.get("model")
        and not traits.is_quantized
    ):
        _add_hf(
            findings,
            "incompatible",
            "eval_quantized_missing_quantize",
            "eval_quantized",
            "pipeline",
            (
                f"`eval_quantized` ({step.step_id!r}) requires an upstream Stage 5 `quantize` "
                "step or an explicit quantized model input."
            ),
            remedy="Add a Stage 5 `quantize` step before `eval_quantized`.",
            stage_ids=(step.step_id,),
        )


def _check_export_step(
    step: _StepView,
    prior: Sequence[_StepView],
    pipeline: _PipelineView,
    st: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    exp_fmt = str(step.config.get("format") or "").strip().lower()
    prior_ids = {p.step_id for p in prior}
    if exp_fmt not in _ALLOWED_STAGE7_FORMATS:
        _add_hf(
            findings,
            "incompatible",
            "export_unknown_format",
            "export",
            f"format:{exp_fmt}",
            f"Stage 7 `export` ({step.step_id!r}) received unsupported format {exp_fmt!r}.",
            remedy=(
                "Set `format` to 'passthrough', 'adapter', or 'merged', or use Stage 5 `quantize`."
            ),
            stage_ids=(step.step_id,),
        )
        return
    if exp_fmt in _PTQ_EXPORT_FORMATS:
        if pipeline.is_multi_step:
            _add_hf(
                findings,
                "degraded",
                "export_ptq_format_use_quantize",
                "export",
                "quantize",
                (
                    f"Stage 7 `export` ({step.step_id!r}) with `format: {exp_fmt}` should use "
                    "Stage 5 `quantize` instead."
                ),
                remedy=f"Use a Stage 5 `quantize` step with `format: {exp_fmt}`.",
                stage_ids=(step.step_id,),
                overridable=True,
            )
        _check_export_input_match(
            step,
            prior_ids,
            st["step_outputs"],
            exp_fmt,
            {"merged"},
            "unmerged_adapter_before_stage45",
            findings,
        )
        st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
            "quantized",
            None,
            "quantized",
        )
    elif exp_fmt == "merged":
        _check_export_input_match(
            step,
            prior_ids,
            st["step_outputs"],
            "merged",
            {"merged", "adapter", "lora_gguf"},
            "incompatible_step_input",
            findings,
        )
        st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
            "16bit",
            None,
            "16bit",
        )
    elif exp_fmt == "adapter":
        _check_export_input_match(
            step,
            prior_ids,
            st["step_outputs"],
            "adapter",
            {"adapter"},
            "incompatible_step_input",
            findings,
        )
        st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
            "adapter",
            step,
            "adapter",
        )
    else:
        for ref in step.inputs.values():
            p = parse_step_input_ref(ref, known_step_ids=prior_ids)
            if p is not None and p[0] == "step" and p[1] in st["step_outputs"]:
                eff = _resolve_export_selected_outputs(
                    st["step_outputs"][p[1]], str(p[2] or "").strip().lower().replace("-", "_")
                )
                if "merged" in eff and "adapter" not in eff:
                    st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
                        "16bit",
                        None,
                        "16bit",
                    )
                elif "adapter" in eff or "lora_gguf" in eff:
                    st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
                        "adapter",
                        step,
                        "adapter",
                    )
                elif eff & _PTQ_EXPORT_FORMATS:
                    st["weight_state"], st["last_adapter"], st["emitted_state"][step.step_id] = (
                        "quantized",
                        None,
                        "quantized",
                    )
                break


def _check_eval_and_export_step(
    step: _StepView,
    prior: Sequence[_StepView],
    pipeline: _PipelineView,
    traits: Any,
    s_model: str,
    st: dict[str, Any],
    findings: list[HarnessCompatFinding],
) -> None:
    if step.kind in ("eval_safety", "eval_epistemic", "eval_quantized"):
        _check_eval_step(step, traits, s_model, st, findings)
    else:
        _check_export_step(step, prior, pipeline, st, findings)


def _check_export_input_match(
    step: _StepView,
    prior_ids: set[str],
    step_outputs: Mapping[str, frozenset[str]],
    fmt: str,
    required_any: set[str],
    adapter_err_code: str,
    findings: list[HarnessCompatFinding],
) -> None:
    for in_k, ref in step.inputs.items():
        p = parse_step_input_ref(ref, known_step_ids=prior_ids)
        if p is None or p[0] != "step" or p[1] not in step_outputs:
            continue
        em = step_outputs[p[1]]
        an = str(p[2] or "").strip().lower().replace("-", "_")
        if an and an not in em:
            continue
        eff = _resolve_export_selected_outputs(em, an)
        if not (eff & required_any):
            code = (
                adapter_err_code
                if (fmt in _PTQ_EXPORT_FORMATS and bool(eff & {"adapter", "lora_gguf"}))
                else "incompatible_step_input"
            )
            _add_hf(
                findings,
                "incompatible",
                code,
                "export",
                f"inputs.{in_k}",
                (
                    f"Stage 7 `export` ({step.step_id!r}, format={fmt!r}) requires one of "
                    f"{sorted(required_any)}, but selected output {sorted(eff)} from step "
                    f"{p[1]!r} is incompatible."
                ),
                remedy="Wire a matching artifact or use `format: passthrough`.",
                stage_ids=(p[1], step.step_id),
            )
