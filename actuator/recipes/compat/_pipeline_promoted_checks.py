"""Hardware kernel, chunked KL, QAT/PTQ pairing, adapter synthesis, and task-set checks."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.compat._artifacts import _read_local_artifact_acl_scope
from actuator.recipes.compat.rules_compose import _normalize_modules_to_save
from actuator.recipes.compat.rules_pipeline import (
    _DYNAMIC_DATASET_PLACEHOLDERS,
    _ON_POLICY_RL_KINDS,
    _TRAINING_KINDS,
    _VERIFIER_PREP_KINDS,
    _add_hf,
    _effective_step_acl,
    _export_format_of,
    _PipelineView,
    _step_bits,
    _step_explicit_harness,
    _step_harnesses,
    _step_has_ptq_export,
    _step_model,
    _step_modifies_weights,
    _step_quant_spec,
    _step_sources,
    _StepView,
)
from actuator.recipes.compat.traits import (
    _as_float,
    _as_mapping,
    _first_present,
    _HardwareInfo,
)
from actuator.recipes.contracts import HarnessCompatFinding
from actuator.recipes.stages import is_local_mlx_harness_step, parse_step_input_ref

_HARNESS_ROLLOUT_KINDS: frozenset[str] = frozenset(
    {"qualify", "harness_refine", "coopt", "eval_harness", "harness_adapter"}
)


def _check_hardware_distill_vllm(
    step: _StepView,
    hw: _HardwareInfo | None,
    eff_kind: str | None,
    host_lbl: str,
    sources: Sequence[Mapping[str, Any]],
    findings: list[HarnessCompatFinding],
) -> None:
    body = step.recipe_body
    tr = _as_mapping(body.get("training"))
    tf = _as_mapping(body.get("transform"))
    ta = _as_mapping(body.get("trainer_args"))
    vllm_m = str(tr.get("vllm_mode") or step.config.get("vllm_mode") or "").strip().lower()
    is_mg_distill = step.kind == "mopd" or (
        step.kind == "distill"
        and (
            _first_present(sources, ("async_distill",))[1] is True
            or str(step.config.get("mode") or tr.get("mode") or "").strip().lower()
            in ("mopd", "async", "async_distill")
            or str(step.config.get("trainer") or tr.get("trainer") or "").strip().lower()
            in ("mopd", "async_distill", "asyncdistillationtrainer")
            or vllm_m == "async"
        )
    )
    if is_mg_distill:
        ext_u = str(
            ta.get("vllm_server_base_url") or step.config.get("vllm_server_base_url") or ""
        ).strip()
        min_g = (
            1
            if (
                (
                    bool(ext_u)
                    and bool(
                        tf.get("teacher_server_urls") or step.config.get("teacher_server_urls")
                    )
                )
                or bool(
                    os.environ.get("ACTUATOR_TRAINING_STAGE")
                    and os.environ.get("ACTUATOR_VLLM_SERVER")
                )
            )
            else 2
        )
        if eff_kind in ("cpu", "mps") or (
            hw is not None
            and hw.kind == "cuda"
            and hw.gpu_count is not None
            and hw.gpu_count < min_g
        ):
            _add_hf(
                findings,
                "incompatible",
                "multi_gpu_distill_requires_two_gpus",
                "mopd" if step.kind == "mopd" else "async_distill",
                f"hardware:{host_lbl}",
                (
                    f"Multi-server on-policy distillation ({step.kind}) requires at least "
                    f"{min_g} NVIDIA CUDA GPU(s); target host is {host_lbl}."
                ),
                remedy="Run on 2+ CUDA GPUs or switch to single-GPU distill.",
                stage_ids=(step.step_id,),
            )
    exec_m = (
        str(step.config.get("execution_mode") or tf.get("execution_mode") or "").strip().lower()
    )
    has_ext = bool(
        tr.get("vllm_server_base_url")
        or ta.get("vllm_server_base_url")
        or step.config.get("vllm_server_base_url")
        or body.get("vllm_server_base_url")
        or os.environ.get("ACTUATOR_VLLM_SERVER")
    )
    if (
        not is_mg_distill
        and not has_ext
        and (exec_m == "shared_vllm_async" or vllm_m == "async")
        and hw is not None
        and hw.kind == "cuda"
        and hw.gpu_count is not None
        and hw.gpu_count < 2
    ):
        _add_hf(
            findings,
            "incompatible",
            "async_vllm_requires_two_gpus",
            exec_m or "vllm_mode:async",
            f"hardware:{host_lbl}",
            (
                f"Step {step.step_id!r} ({step.kind}) requests {exec_m or 'vllm_mode: async'} "
                "without external vllm_server_base_url, requiring 2+ CUDA GPUs; host has "
                f"{hw.gpu_count}."
            ),
            remedy=(
                "Switch to sleep_wake_1gpu with vllm_mode: server, pass "
                "vllm_server_base_url, or use 2+ GPUs."
            ),
            stage_ids=(step.step_id,),
        )


def _check_hardware_kernels(
    step: _StepView,
    pipeline: _PipelineView,
    hw: _HardwareInfo | None,
    findings: list[HarnessCompatFinding],
) -> None:
    """Validate hardware-specific kernels (NVFP4/MXFP4, FP8, MLX, CUDA-only engines, multi-GPU distill/async vLLM)."""
    body = step.recipe_body
    tr = _as_mapping(step.recipe_body.get("training"))
    exp = _as_mapping(step.recipe_body.get("export"))
    sources = _step_sources(step, pipeline)
    decl_dev = str(tr.get("device") or step.config.get("device") or "").strip().lower() or None
    eff_kind = hw.kind if (hw is not None and hw.kind is not None) else decl_dev
    host_lbl = hw.label if hw is not None else (decl_dev or "unknown")
    engine = str(tr.get("engine") or step.config.get("engine") or "").strip().lower() or None
    quant = str(body.get("quantization") or step.config.get("quantization") or "").strip().lower()
    exp_fmt = _export_format_of(step)
    tokens = {
        quant,
        str(tr.get("qat_scheme") or step.config.get("qat_scheme") or "").strip().lower(),
        exp_fmt,
        _step_quant_spec(step),
        str(step.config.get("kv_quant") or exp.get("kv_quant") or body.get("kv_quant") or "")
        .strip()
        .lower(),
        str(step.config.get("kernel") or tr.get("kernel") or "").strip().lower(),
        str(step.config.get("method") or "").strip().lower(),
    }
    if any(t and ("nvfp4" in t or "mxfp4" in t) for t in tokens) and (
        eff_kind in ("cpu", "mps")
        or (
            hw is not None
            and hw.kind == "cuda"
            and (
                hw.has_nvfp4 is False
                or (
                    hw.compute_capability is not None
                    and hw.compute_capability < (12, 0)
                    and hw.has_nvfp4 is not True
                )
            )
        )
    ):
        _add_hf(
            findings,
            "incompatible",
            "hardware_kernel_unsupported",
            "nvfp4",
            f"hardware:{host_lbl}",
            (
                "NVFP4/MXFP4 kernels require a Blackwell NVIDIA GPU (compute capability "
                f"12.0+); target host is {host_lbl}."
            ),
            remedy="Use portable int4/nf4/GGUF quantization or run on Blackwell.",
            stage_ids=(step.step_id,),
        )
    if any(t and any(m in t for m in ("fp8", "float8", "e4m3")) for t in tokens) and (
        eff_kind in ("cpu", "mps")
        or (
            hw is not None
            and hw.kind == "cuda"
            and (
                hw.has_fp8 is False
                or (
                    hw.compute_capability is not None
                    and hw.compute_capability < (8, 9)
                    and hw.has_fp8 is not True
                )
            )
        )
    ):
        _add_hf(
            findings,
            "incompatible",
            "hardware_kernel_unsupported",
            "fp8",
            f"hardware:{host_lbl}",
            (
                "FP8 kernels require an NVIDIA GPU with compute capability 8.9+; target host "
                f"is {host_lbl}."
            ),
            remedy="Use bfloat16, q8_0, or int4/GGUF, or run on SM 8.9+.",
            stage_ids=(step.step_id,),
        )
    if (
        (engine == "mlx" or quant == "affine4" or exp_fmt == "mlx")
        and eff_kind is not None
        and eff_kind != "mps"
    ):
        _add_hf(
            findings,
            "incompatible",
            "hardware_kernel_unsupported",
            "mlx",
            f"hardware:{host_lbl}",
            f"MLX execution/export requires an Apple Silicon Mac (mps); target host is {host_lbl}.",
            remedy="Run MLX steps on Apple Silicon or switch to engine='actuator'.",
            stage_ids=(step.step_id,),
        )
    if eff_kind in ("cpu", "mps") and (quant == "nf4" or engine == "unsloth"):
        bad = "unsloth" if engine == "unsloth" else "nf4"
        _add_hf(
            findings,
            "incompatible",
            "hardware_kernel_unsupported",
            bad,
            f"hardware:{host_lbl}",
            f"CUDA-only setting {bad!r} cannot run on {host_lbl}.",
            remedy=(
                "Switch to engine='mlx' and quantization='affine4' on Apple Silicon, or "
                "disable on CPU."
            ),
            stage_ids=(step.step_id,),
        )
    is_h_rl = (
        step.kind == "harness_adapter"
        or (step.kind == "grpo" and bool(_step_harnesses(step, pipeline)))
        or (step.kind == "coopt" and _step_modifies_weights(step))
    )
    is_local_mlx = is_local_mlx_harness_step(
        {"kind": step.kind, "config": step.config, "recipe": body}, top_harness=pipeline.harness
    )
    if is_h_rl and not is_local_mlx and engine == "mlx":
        _add_hf(
            findings,
            "incompatible",
            "mlx_harness_unsupported",
            step.kind,
            "engine:mlx",
            (
                f"Harness weight-training step {step.kind!r} cannot run on the MLX engine "
                "with Harbor containers, co-optimization, or vLLM."
            ),
            remedy=(
                "Use non-container local MLX harness_adapter, frozen-weight harness_refine, "
                "or CUDA engine='actuator'."
            ),
            stage_ids=(step.step_id,),
        )
    if is_h_rl and not is_local_mlx and eff_kind in ("cpu", "mps"):
        _add_hf(
            findings,
            "incompatible",
            "cuda_harness_grpo_requires_cuda",
            step.kind,
            f"hardware:{eff_kind}",
            (
                f"Harness weight-training step {step.kind!r} requires an NVIDIA CUDA host; "
                f"current host is {eff_kind}."
            ),
            remedy=(
                "Run frozen-weight harness_refine, local non-container MLX harness_adapter, "
                "or run on CUDA."
            ),
            stage_ids=(step.step_id,),
        )
    _check_hardware_distill_vllm(step, hw, eff_kind, host_lbl, sources, findings)


def _check_chunked_kl_fallback(
    step: _StepView,
    pipeline: _PipelineView,
    hw: _HardwareInfo | None,
    findings: list[HarnessCompatFinding],
) -> None:
    body = step.recipe_body
    tr = _as_mapping(step.recipe_body.get("training"))
    ta = _as_mapping(body.get("trainer_args"))
    ea = _as_mapping(body.get("engine_args"))
    ctrl = _as_mapping(body.get("control") or step.config.get("control"))
    if (
        step.config.get("chunked_kl") is False
        or tr.get("chunked_kl") is False
        or ea.get("chunked_kl") is False
    ):
        return
    exp_ch = any(
        m.get(k) is True
        for m, k in (
            (step.config, "chunked_kl"),
            (step.config, "fused_kl"),
            (tr, "chunked_kl"),
            (ea, "chunked_kl"),
            (ctrl, "chunked_kl"),
            (ctrl, "fused_kl"),
        )
    )
    pres = (
        _as_mapping(ctrl.get("preserve") or ctrl.get("preserve_kl"))
        if (ctrl and ctrl.get("enabled") is not False)
        else {}
    )
    coef = _as_float(pres["kl_coef"] if "kl_coef" in pres else pres.get("beta"))
    if not exp_ch and not (
        (coef is not None and coef > 0.0) or bool(_as_mapping(ctrl.get("adaptive_kl")))
    ):
        return
    eff_k = (
        hw.kind
        if (hw is not None and hw.kind is not None)
        else (str(tr.get("device") or step.config.get("device") or "").strip().lower() or None)
    )
    dtype = str(tr.get("dtype") or step.config.get("dtype") or "").strip().lower()
    lora_v = body.get("lora") if "lora" in body else step.config.get("lora")
    mts = _normalize_modules_to_save(
        _as_mapping(body.get("lora_args") or step.config.get("lora_args"))
    ) or _normalize_modules_to_save(step.config)
    reasons = [
        lbl
        for cond, lbl in (
            (eff_k == "cpu", "CPU device"),
            (eff_k == "mps", "MPS (Apple Silicon) device"),
            (dtype in ("float16", "fp16") or ta.get("fp16") is True, "fp16 GradScaler"),
            (
                bool(
                    step.config.get("trainable_lm_head") is True
                    or tr.get("trainable_lm_head") is True
                    or "lm_head" in mts
                    or (
                        step.kind in _TRAINING_KINDS
                        and lora_v is None
                        and bool(body.get("transform") or body.get("training") or "lora" in body)
                    )
                ),
                "trainable lm_head",
            ),
        )
        if cond
    ]
    if reasons:
        _add_hf(
            findings,
            "degraded",
            "chunked_kl_eager_fallback",
            "chunked_kl",
            ", ".join(reasons),
            (
                f"Chunked fused adaptive KL cannot run with {', '.join(reasons)}; falling "
                "back safely to eager PreservationAnchor."
            ),
            remedy=(
                "Use CUDA with bfloat16 and LoRA (frozen lm_head), or accept the eager fallback."
            ),
            stage_ids=(step.step_id,),
            overridable=True,
            spec_label="Degraded (Safe Fallback)",
        )


def _check_sub4bit_qat_and_ptq(
    enabled_steps: Sequence[_StepView],
    pipeline: _PipelineView,
    findings: list[HarnessCompatFinding],
) -> None:
    qat_grid: tuple[str, float, str] | None = None
    has_qat = False
    for s in enabled_steps:
        qs = (
            str(
                _as_mapping(s.recipe_body.get("training")).get("qat_scheme")
                or s.config.get("qat_scheme")
                or ""
            )
            .strip()
            .lower()
        )
        b = _step_bits(s)
        if s.kind == "qat" or bool(qs):
            has_qat = True
            if (b is not None and math.isclose(b, 1.58, abs_tol=0.05)) or any(
                t in qs for t in ("1.58", "tq1", "tq2", "bitnet")
            ):
                qat_grid = (s.step_id, 1.58, qs or "1.58-bit")
            elif (b is not None and math.isclose(b, 2.0, abs_tol=0.05)) or any(
                t in qs for t in ("2bit", "2-bit", "int2", "iq2", "q2_k")
            ):
                qat_grid = (s.step_id, 2.0, qs or "2-bit")
    for s in enabled_steps:
        if not _step_has_ptq_export(s):
            continue
        exp = _as_mapping(s.recipe_body.get("export"))
        qspec = _step_quant_spec(s)
        efmt = _export_format_of(s)
        ebits = _step_bits(s) if s.kind in ("quantize", "export") else _as_float(exp.get("bits"))
        blk_b = s.kind if s.kind in ("quantize", "export") else "export"
        if qat_grid is not None and (qspec or ebits is not None or efmt == "mlx"):
            qid, qbits, qlbl = qat_grid
            sids = (qid, s.step_id) if qid != s.step_id else (s.step_id,)
            comb = f"{efmt}:{qspec}" if qspec else efmt
            is_158 = math.isclose(qbits, 1.58, abs_tol=0.05)
            matched = (
                (
                    qspec.startswith(("tq1", "tq2", "1.58"))
                    or (efmt == "mlx" and (ebits == 2.0 or "2bit" in qspec))
                    or (ebits is not None and ebits <= 2.0)
                )
                if is_158
                else (
                    qspec.startswith(("tq2", "iq2", "q2_", "2bit", "2-bit", "int2"))
                    or (efmt == "mlx" and (ebits == 2.0 or "2bit" in qspec))
                    or (ebits is not None and math.isclose(ebits, 2.0, abs_tol=0.05))
                )
            )
            if not matched and (qspec or ebits is not None):
                _add_hf(
                    findings,
                    "degraded",
                    "sub4bit_qat_export_grid_mismatch",
                    "qat",
                    blk_b,
                    (
                        f"Sub-4-bit recovery QAT ({qlbl}) is paired with mismatched export "
                        f"format/grid {comb or f'{ebits:g}-bit'!r}."
                    ),
                    remedy=(
                        "Match the export grid ("
                        f"{'tq2_0, tq1_0, or mlx 2-bit' if is_158 else 'tq2_0, iq2_*, q2_k, or mlx 2-bit'}"
                        ")."
                    ),
                    stage_ids=sids,
                    overridable=True,
                    spec_label="Paired",
                )
            elif matched:
                _add_hf(
                    findings,
                    "compatible",
                    "sub4bit_qat_export_grid_matched",
                    "qat",
                    blk_b,
                    (
                        f"Sub-4-bit QAT ({qlbl}) matches target export grid "
                        f"{comb or f'{ebits:g}-bit'!r}."
                    ),
                    stage_ids=sids,
                    spec_label="Paired",
                )
        if (
            qspec.startswith(("iq2", "iq1", "tq", "q2_"))
            or qspec in ("2bit", "2-bit", "int2", "1.58bit", "1.58-bit")
            or (ebits is not None and ebits < 3.0)
        ):
            if not any(
                (
                    s.config.get("imatrix"),
                    exp.get("imatrix"),
                    s.recipe_body.get("imatrix"),
                    s.config.get("calibration_mode"),
                    exp.get("calibration_mode"),
                    s.config.get("target_vram"),
                    exp.get("target_vram"),
                    s.config.get("from_qat"),
                    s.config.get("recovery_qat"),
                    has_qat,
                )
            ):
                _add_hf(
                    findings,
                    "degraded",
                    "sub3bit_ptq_without_calibration",
                    blk_b,
                    "imatrix",
                    (
                        f"Sub-3-bit uniform PTQ ({qspec or f'{ebits:g}-bit'}) without "
                        "--imatrix calibration or recovery QAT degrades agent and reasoning "
                        "quality."
                    ),
                    remedy=(
                        "Add --imatrix --calibration-mode assistant-only, --target-vram, or "
                        "recovery QAT."
                    ),
                    stage_ids=(s.step_id,),
                    overridable=True,
                    spec_label="Degraded (Caveat)",
                )


def _load_json_map(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return dict(doc) if isinstance(doc, Mapping) else None
    except (OSError, ValueError):
        return None


def _synth_adapter_from_step(
    src: _StepView, label: str, pipeline: _PipelineView, *, allow_rs: bool
) -> dict[str, Any]:
    body = src.recipe_body
    b_lora = _as_mapping(src.recipe_body.get("lora"))
    c_lora = _as_mapping(src.config.get("lora"))
    has_bl = "lora" in body and body.get("lora") is not None
    la = _as_mapping(
        body.get("lora_args")
        if ("lora_args" in body and body.get("lora_args") is not None)
        else src.config.get("lora_args")
    )
    tr = _as_mapping(body.get("training"))
    if (
        src.kind == "harness_adapter"
        and str(src.config.get("engine") or tr.get("engine") or "").strip().lower() == "mlx"
    ):
        eff_r = next(
            (
                v
                for v in (src.config.get("lora_rank"), b_lora.get("r"), c_lora.get("r"))
                if v is not None
            ),
            16,
        )
    elif has_bl:
        eff_r = b_lora.get("r") if b_lora.get("r") is not None else 16
    elif isinstance(src.config.get("lora"), Mapping):
        eff_r = next(
            (v for v in (c_lora.get("r"), src.config.get("lora_rank")) if v is not None), 16
        )
    else:
        eff_r = src.config.get("lora_rank") if src.config.get("lora_rank") is not None else 16
    eff_l = b_lora if has_bl else c_lora
    entry: dict[str, Any] = {
        "name": label,
        "base_model": _step_model(src, pipeline),
        "acl_scope": _effective_step_acl(src, pipeline) or "org",
        "r": eff_r,
        "use_rslora": bool(
            la.get("use_rslora") or eff_l.get("use_rslora") or src.config.get("use_rslora")
        ),
        "rslora_rescaled": bool(
            la.get("rslora_rescaled")
            or eff_l.get("rslora_rescaled")
            or src.config.get("rslora_rescaled")
            or allow_rs
        ),
        "use_dora": bool(la.get("use_dora") or eff_l.get("use_dora") or src.config.get("use_dora")),
        "modules_to_save": la.get("modules_to_save")
        or eff_l.get("modules_to_save")
        or src.config.get("modules_to_save"),
    }
    rev = src.config.get("revision") or _as_mapping(body.get("model_args")).get("revision")
    if (rev) is not None and str(rev).strip():
        entry["revision"] = str(rev).strip()
    for k, v in (
        ("quantization", body.get("quantization")),
        ("quantization", src.config.get("quantization")),
        ("dtype", tr.get("dtype")),
        ("dtype", src.config.get("dtype")),
    ):
        if v is not None:
            entry[k] = v
            break
    return entry


def _synth_adapter_from_path(
    p_obj: Path, label: str, pipeline: _PipelineView, *, fb_acl: str, allow_rs: bool
) -> dict[str, Any]:
    p = p_obj.expanduser()
    cfg = _load_json_map(p / "adapter_config.json")
    if cfg is None:
        return {
            "name": label,
            "path": str(p),
            "acl_scope": _read_local_artifact_acl_scope(p) or fb_acl,
            **({"base_model": pipeline.model} if pipeline.model else {}),
        }
    comp = _load_json_map(p / "adapter_composition.json")
    rec = _load_json_map(p / "receipt.json") or _load_json_map(p.parent / "receipt.json")
    raw_acl = (
        cfg.get("acl_scope")
        or (comp.get("acl_scope") if comp else None)
        or _read_local_artifact_acl_scope(p)
        or fb_acl
    )
    entry: dict[str, Any] = {
        "name": label,
        "path": str(p),
        "acl_scope": str(raw_acl).strip() or fb_acl,
        "use_rslora": bool(cfg.get("use_rslora", False)),
        "rslora_rescaled": bool(cfg.get("rslora_rescaled") or allow_rs),
        "use_dora": bool(cfg.get("use_dora", False)),
        "modules_to_save": cfg.get("modules_to_save"),
    }
    if cfg.get("base_model_name_or_path"):
        entry["base_model_name_or_path"] = cfg["base_model_name_or_path"]
    elif cfg.get("model") or pipeline.model:
        entry["base_model"] = cfg.get("model") or pipeline.model
    if cfg.get("revision") is not None and str(cfg["revision"]).strip():
        entry["revision"] = str(cfg["revision"]).strip()
    rv = (
        cfg.get("r")
        if cfg.get("r") is not None
        else (
            cfg.get("lora_rank")
            if cfg.get("lora_rank") is not None
            else (
                _as_mapping(cfg.get("lora_parameters")).get("rank")
                if isinstance(cfg.get("lora_parameters"), Mapping)
                else None
            )
        )
    )
    if rv is not None:
        entry["r"] = rv
    if cfg.get("target_modules") is not None:
        entry["target_modules"] = cfg["target_modules"]
    pk = next(
        (k for k in ("precision_lineage", "quantization", "dtype") if cfg.get(k) is not None),
        None,
    )
    if pk:
        entry[pk] = cfg[pk]
    elif comp and comp.get("precision_lineage") is not None:
        entry["precision_lineage"] = comp["precision_lineage"]
    elif rec:
        for sk in ("run", "recipe"):
            sec = rec.get(sk)
            if isinstance(sec, Mapping):
                if sec.get("quantization") is not None:
                    entry["quantization"] = sec["quantization"]
                    break
                dt = sec.get("dtype") or (_as_mapping(sec.get("training")).get("dtype"))
                if (dt) is not None:
                    entry["dtype"] = dt
                    break
    return entry


def _synthesize_pipeline_adapters(
    compose_step: _StepView, enabled_steps: Sequence[_StepView], pipeline: _PipelineView
) -> list[dict[str, Any]]:
    raw_ad = compose_step.config.get("adapters")
    if (
        isinstance(raw_ad, Sequence)
        and not isinstance(raw_ad, (str, bytes))
        and raw_ad
        and all(isinstance(x, Mapping) and "from_step" not in x for x in raw_ad)
    ):
        return [dict(x) for x in raw_ad]
    prior = [
        s
        for s in enabled_steps[
            : next(
                (i for i, s in enumerate(enabled_steps) if s.step_id == compose_step.step_id),
                len(enabled_steps),
            )
        ]
    ]
    by_id = {s.step_id: s for s in prior}
    known = {s.step_id for s in prior}
    non_roles = frozenset({"qualified_split", "split", "dataset", "data"})
    non_arts = frozenset(
        {
            "qualified_split",
            "acl_filtered_dataset",
            "company_brain_dataset",
            "synthesized_tasks",
            "traces",
        }
    )
    allow_rs = bool(compose_step.config.get("allow_rslora_rescale", False))
    fb_acl = _effective_step_acl(compose_step, pipeline) or "org"
    inferred: list[dict[str, Any]] = []
    for k, ref in compose_step.inputs.items():
        if str(k).strip().lower().replace("-", "_") in non_roles:
            continue
        p = parse_step_input_ref(ref, known_step_ids=known)
        if p is None:
            continue
        if (
            p[0] == "step"
            and str(p[2] or "").strip().lower().replace("-", "_") not in non_arts
            and p[1] in by_id
        ):
            inferred.append(
                _synth_adapter_from_step(by_id[p[1]], f"{k}:{p[1]}", pipeline, allow_rs=allow_rs)
            )
        elif p[0] == "path":
            inferred.append(
                _synth_adapter_from_path(
                    p[1], f"{k}:{p[2]}", pipeline, fb_acl=fb_acl, allow_rs=allow_rs
                )
            )
    if not inferred and isinstance(raw_ad, Sequence) and not isinstance(raw_ad, (str, bytes)):
        for idx, item in enumerate(raw_ad):
            if isinstance(item, Mapping) and "from_step" not in item:
                inferred.append(dict(item))
            else:
                p = parse_step_input_ref(item, known_step_ids=known)
                if p is not None:
                    if (
                        p[0] == "step"
                        and str(p[2] or "").strip().lower().replace("-", "_") not in non_arts
                        and p[1] in by_id
                    ):
                        inferred.append(
                            _synth_adapter_from_step(
                                by_id[p[1]], f"adapters[{idx}]:{p[1]}", pipeline, allow_rs=allow_rs
                            )
                        )
                    elif p[0] == "path":
                        inferred.append(
                            _synth_adapter_from_path(
                                p[1],
                                f"adapters[{idx}]:{p[2]}",
                                pipeline,
                                fb_acl=fb_acl,
                                allow_rs=allow_rs,
                            )
                        )
    return inferred


def _check_harness_task_sets(
    enabled_steps: Sequence[_StepView],
    pipeline: _PipelineView,
    findings: list[HarnessCompatFinding],
) -> None:
    from actuator.harness.qualify import MIN_SPLIT_FAMILIES, describe_family_key
    from actuator.harness.task_sets import OFFLINE_TASK_SET, scan_harbor_task_set

    if not any(
        s.kind in _HARNESS_ROLLOUT_KINDS
        or (s.kind in _ON_POLICY_RL_KINDS and _step_explicit_harness(s, pipeline))
        for s in enabled_steps
    ):
        return
    specs: dict[str, list[str]] = {}
    qualified: set[str] = set()
    for s in enabled_steps:
        if s.kind == "task_synth":
            continue
        found: list[str] = []
        if s.kind in _VERIFIER_PREP_KINDS:
            raw = str(s.config.get("dataset") or "").strip()
            if (
                raw
                and raw not in _DYNAMIC_DATASET_PLACEHOLDERS
                and not raw.startswith(("vf:", "env:"))
            ):
                found.append(raw if raw.startswith("harbor:") else f"harbor:{raw}")
                if s.kind == "qualify":
                    qualified.add(found[-1])
        tf = _as_mapping(s.recipe_body.get("transform"))
        for k in ("environment", "dataset"):
            raw = str(tf.get(k) or s.config.get(k) or "").strip()
            if raw.startswith("harbor:") and raw not in _DYNAMIC_DATASET_PLACEHOLDERS:
                found.append(raw)
        for sp in dict.fromkeys(found):
            specs.setdefault(sp, []).append(s.step_id)
    rem_off = f'Use an offline task set (network_mode = "no-network"), such as {OFFLINE_TASK_SET}.'
    for sp, sids in specs.items():
        try:
            scan = scan_harbor_task_set(sp)
        except ActuatorRefusal as exc:
            _add_hf(
                findings,
                "incompatible",
                "task_set_unreadable",
                "harness",
                "dataset",
                str(exc),
                remedy="Check the task set name and revision.",
                stage_ids=tuple(sids),
            )
            continue
        if scan.internet_tasks:
            tid, rsn = scan.internet_tasks[0]
            if scan.offline_count == 0:
                _add_hf(
                    findings,
                    "incompatible",
                    "task_set_needs_internet",
                    "harness",
                    "dataset",
                    (
                        f"Task set {sp!r} cannot run here: all {scan.n_tasks} tasks declare "
                        f"internet access (task {tid!r}: {rsn})."
                    ),
                    remedy=rem_off,
                    stage_ids=tuple(sids),
                )
                continue
            _add_hf(
                findings,
                "degraded",
                "task_set_internet_tasks_left_out",
                "harness",
                "dataset",
                (
                    f"{len(scan.internet_tasks)} of {scan.n_tasks} tasks in {sp!r} declare "
                    f"internet access (task {tid!r}: {rsn}) and are left out; "
                    f"{scan.offline_count} tasks remain."
                ),
                remedy="No action needed if remaining tasks suffice.",
                stage_ids=tuple(sids),
            )
        if sp in qualified and scan.n_families < MIN_SPLIT_FAMILIES:
            _add_hf(
                findings,
                "incompatible",
                "too_few_task_families",
                "qualify",
                "dataset",
                (
                    f"Task set {sp!r} has {scan.offline_count} tasks in only {scan.n_families}"
                    f" family/families (grouped by {describe_family_key(scan.family_key)}), "
                    f"below minimum {MIN_SPLIT_FAMILIES}."
                ),
                remedy=(
                    f"Use a task set with >= {MIN_SPLIT_FAMILIES} families. "
                    f"{rem_off if scan.internet_tasks else ''}"
                ).strip(),
                stage_ids=tuple(sids),
            )
