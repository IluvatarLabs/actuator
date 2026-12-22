"""Structural transform, conversion, recovery, and kernel-opt blocks: merge_base, convert, rotate, prune_moe, recover_eora, kernel_opt."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.audit.evidence import digest_file, write_with_digest
from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import (
    STAGE_RECEIPT_FILE,
    STAGE_RECEIPT_SCHEMA,
    FlowError,
    _compute_artifact_digest,
    _extract_pinned_base_ref,
)
from actuator.recipes.stages import StepSpec, parse_step_input_ref


def _validate_stage_options(
    state: StepRunState, block_name: str, opts: Mapping[str, Any], *, step_id: str
) -> None:
    """Run ``compat.validate_block`` option checks without fabricating a fake virtual machine."""
    from actuator.recipes import compat

    rep = compat.validate_block(
        block_name,
        compat.ModelTraits(
            source=str(state.pipeline.model or step_id),
            artifact_kind="hf-16bit",
            config_loaded=False,
        ),
        options=dict(opts),
        machine=None,
        require_data=False,
        allow_unavailable=True,
    )
    for issue in rep.issues:
        if issue.state != "incompatible" or issue.code in (
            "offline_missing",
            "hardware_host_unsupported",
            "sm_unsupported",
            "requires_cuda",
        ):
            continue
        raise ActuatorRefusal(
            f"Step {step_id!r} ({block_name}): {issue.message}",
            code=issue.code,
            facts={"step_id": step_id, "block": block_name, **dict(issue.facts)},
        )


def _resolve_merge_adapter_input(
    state: StepRunState, step: StepSpec, prev_ids: set[str]
) -> tuple[Path, str | None, bool, bool]:
    ad_src: Path | None = None
    src_step_id: str | None = None
    is_ext = False
    used_implicit = False
    if step.inputs:
        allowed = {"adapter", "model", "source", "input"}
        for in_k, ref in step.inputs.items():
            p = parse_step_input_ref(ref, known_step_ids=prev_ids)
            if p is None:
                raise FlowError(
                    f"Step {step.id!r} (merge_base) input {in_k!r} is invalid: {ref!r}."
                )
            kn = str(in_k).strip().lower().replace("-", "_")
            an = str(p[2] or "").strip().lower().replace("-", "_") if p[0] == "step" else ""
            if kn not in allowed and an != "adapter":
                raise ActuatorRefusal(
                    f"Step {step.id!r} (merge_base) declares unconsumed input key {in_k!r}.",
                    code="unconsumed_step_input",
                    facts={"step_id": step.id, "input": in_k},
                )
            if ad_src is not None:
                raise ActuatorRefusal(
                    f"Step {step.id!r} (merge_base) accepts at most one adapter input.",
                    code="unconsumed_step_input",
                    facts={"step_id": step.id},
                )
            ad_src = Path(
                state.resolve_parsed_ref(
                    step, in_k, ref, prefer_objects=False, expected_artifact="adapter"
                )
            )
            if p[0] == "step":
                src_step_id = p[1]
            else:
                is_ext = True
    elif step.config.get("model"):
        ad_src = Path(str(step.config["model"])).expanduser()
        is_ext = True
    else:
        ad_src = state.latest_adapter_path
        used_implicit = ad_src is not None
    if ad_src is None:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (merge_base) has no upstream LoRA adapter or explicit "
                "input to merge."
            ),
            code="merge_base_missing_adapter",
        )
    return ad_src, src_step_id, is_ext, used_implicit


def run_merge_base(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.actuators import quantize

    raw_method = step.config.get("method") or step.config.get("mode")
    if raw_method is not None and str(raw_method).strip().lower() not in ("", "adapter"):
        raise ActuatorRefusal(
            f"Step {step.id!r} (merge_base) only supports method='adapter', got {raw_method!r}.",
            code="merge_base_invalid_method",
        )
    prev_ids = state.prev_step_ids()
    ad_src, src_step_id, is_ext, used_imp = _resolve_merge_adapter_input(state, step, prev_ids)
    acls = state.collect_input_acl_sources(step, prev_ids)
    if used_imp and state.latest_adapter_acl:
        acls.append(("latest_adapter", state.latest_adapter_acl))
    else:
        if (not step.inputs) and (step.config.get("model")):
            s = state.read_artifact_acl(ad_src)
            if s:
                acls.append((f"model:{ad_src}", s))
    eff_acl = state.enforce_consumed_acls(
        step,
        str(step.config.get("target_acl_scope") or state.pipeline.effective_acl_scope(step)),
        acls,
    )
    if state.pipeline_ctx.behavioral_baseline is None:
        state.pipeline_ctx.capture_initial_baseline(
            _extract_pinned_base_ref(adapter_dir=ad_src, fallback_model=state.pipeline.model)
        )
    src_rec = (
        None
        if is_ext
        else state.pipeline_ctx.lookup_artifact(step_id=src_step_id, kind="adapter", path=ad_src)
    )
    origin_run = (
        src_rec.originating_run_dir
        if (src_rec and src_rec.originating_run_known)
        else (ad_src.parent if (ad_src.parent / "receipt.json").is_file() else None)
    )
    checked = quantize.run_adapter(ad_src, export_anyway=state.export_anyway)
    run_d, cur_ad = (checked[0], checked[1]) if checked is not None else (origin_run, ad_src)
    merged_path = Path(quantize.merged(run_d, cur_ad, step_dir / "model"))
    state.record_weight_artifact(
        step, merged_path, "merged", acl_scope=eff_acl, training_run_dir=origin_run
    )
    state.complete_step(
        step,
        step_dir,
        artifact_kind="merged",
        artifact_path=merged_path,
        metrics={
            "source_adapter": str(ad_src),
            "reference_16bit": state.pipeline_ctx.reference_16bit,
        },
        detail=str(merged_path),
    )


def run_convert(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    """RADLADS dense-to-hybrid Gated DeltaNet conversion block."""
    from actuator.actuators import quantize
    from actuator.doors import convert_cli, data_file
    from actuator.doors.convert import PRESETS, ConvertConfig

    src_16, is_ext, src_rec = state.resolve_16bit_model(step)
    prev_ids = state.prev_step_ids()
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not is_ext and not step.inputs and state.latest_16bit_acl:
        acls.append(("latest_16bit", state.latest_16bit_acl))
    eff_acl = state.enforce_consumed_acls(step, state.pipeline.effective_acl_scope(step), acls)
    state.pipeline_ctx.capture_initial_baseline(src_16)
    raw_model = str(src_16).strip()
    model_ref = (
        str(quantize.resolve_model_source(raw_model, export_anyway=state.export_anyway))
        if (Path(raw_model).expanduser().exists() or not quantize.is_hub_repo_id(raw_model))
        else raw_model
    )
    preset = str(step.config.get("preset") or "balanced").strip().lower()
    if preset not in PRESETS:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (convert) unknown preset {preset!r}; expected one of "
                f"{sorted(PRESETS)}."
            ),
            code="compat_conflict",
        )
    preset_cfg = PRESETS[preset]
    eval_raw = step.config.get("eval_data") or state.eval_data
    resolved_eval = data_file(eval_raw)
    dtype_raw = str(step.config.get("dtype") or "auto").strip().lower()
    dev_raw = str(step.config.get("device") or "auto").strip().lower()
    cfg = ConvertConfig(
        model=model_ref,
        out=step_dir,
        preset=preset,
        distill_data=step.config.get("web_data") or "fineweb",
        chat_data=step.config.get("chat_data") or "tulu",
        data=resolved_eval,
        full_attn_ratio=0.25
        if step.config.get("full_attn_ratio") is None
        else float(step.config["full_attn_ratio"]),
        full_attn_layers=step.config.get("full_attn_layers"),
        stage1_tokens=preset_cfg["stage1_tokens"]
        if step.config.get("stage1_tokens") is None
        else int(step.config["stage1_tokens"]),
        stage1_seq_len=preset_cfg["stage1_seq_len"],
        stage1_batch=preset_cfg["stage1_batch"],
        stage2_tokens=preset_cfg["stage2_tokens"]
        if step.config.get("stage2_tokens") is None
        else int(step.config["stage2_tokens"]),
        stage2_seq_len=preset_cfg["stage2_seq_len"],
        stage2_batch=preset_cfg["stage2_batch"],
        stage2_mode=str(step.config.get("stage2_mode") or "kl"),
        chat_tokens=preset_cfg["chat_tokens"]
        if step.config.get("chat_tokens") is None
        else int(step.config["chat_tokens"]),
        chat_seq_len=preset_cfg["chat_seq_len"],
        chat_batch=preset_cfg["chat_batch"],
        dtype="bf16" if dtype_raw == "auto" else dtype_raw,
        device=None if dev_raw == "auto" else dev_raw,
    )
    cfg.validate()
    ns = argparse.Namespace(
        model=model_ref,
        distill_data=cfg.distill_data,
        chat_data=cfg.chat_data,
        skip_chat_check=bool(step.config.get("skip_chat_check", False)),
        skip_niah=bool(step.config.get("skip_niah", False)),
        skip_judge=bool(step.config.get("skip_judge", False)),
    )
    convert_cli._leak_check(ns, resolved_eval)
    started_at = datetime.now(UTC).isoformat()
    with convert_cli._only_run(step_dir):
        rc = convert_cli._convert_and_check(ns, step_dir, cfg, resolved_eval)
    if rc >= 128:
        raise ActuatorRefusal(
            (
                f"Conversion step {step.id!r} in {step_dir} was interrupted; checkpoint saved "
                f"in {step_dir / 'checkpoint'}."
            )
        )
    manifest = convert_cli._read(step_dir / "convert_manifest.json") or {}
    gates = convert_cli._read(step_dir / "gates.json") or {}
    model_dir = step_dir / "model"
    if not (model_dir / "config.json").is_file() and manifest.get("output_model_dir"):
        model_dir = Path(str(manifest["output_model_dir"]))
    blocked = [str(item) for item in (gates.get("blocked") or ())]
    is_blocked = bool(blocked) or quantize._conversion_blocked(step_dir)
    transfer = manifest.get("transfer") if isinstance(manifest.get("transfer"), Mapping) else {}
    meta: dict[str, Any] = {
        "preset": preset,
        "output_model_type": str(transfer.get("target_model_type") or "qwen3_5_text"),
        "kv_cache_reduction_factor": manifest.get("kv_cache_reduction_factor"),
        "full_attention_interval": transfer.get("full_attention_interval"),
        "gate_status": "blocked" if is_blocked else "passed",
        "blocked": blocked,
        "held": bool(is_blocked),
        "gates_file": str(step_dir / "gates.json"),
        "manifest_file": str(step_dir / "convert_manifest.json"),
    }
    if is_blocked and not state.export_anyway:
        held_rec = {
            "schema": STAGE_RECEIPT_SCHEMA,
            "stage_id": step.id,
            "kind": "convert",
            "input_artifact": src_16,
            "output_artifact": str(model_dir),
            "artifact_kind": "hf-16bit",
            "artifact_digest": _compute_artifact_digest(str(model_dir), step_dir),
            "held": True,
            "reference_16bit": str(model_dir),
            "behavioral_baseline": state.pipeline_ctx.behavioral_baseline,
            "started_at": started_at,
            "finished_at": datetime.now(UTC).isoformat(),
            "metadata": meta,
            **(
                {"gates_sha256": digest_file(step_dir / "gates.json")}
                if (step_dir / "gates.json").is_file()
                else {}
            ),
        }
        write_with_digest(
            step_dir / STAGE_RECEIPT_FILE,
            (json.dumps(held_rec, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        quantize.refuse_held(step_dir, model_dir, export_anyway=False)
    origin = (
        None
        if is_ext
        else (
            src_rec.originating_run_dir
            if (src_rec and src_rec.originating_run_known)
            else state.pipeline_ctx.latest_training_run_dir
        )
    )
    state.record_weight_artifact(
        step, model_dir, "merged", acl_scope=eff_acl, training_run_dir=origin
    )
    state.complete_step(
        step,
        step_dir,
        artifact_kind="merged",
        artifact_path=model_dir,
        metrics=meta,
        detail=str(model_dir),
    )


def run_rotate(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.actuators import quantize

    src_16, is_ext, src_rec = state.resolve_16bit_model(step)
    prev_ids = state.prev_step_ids()
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not is_ext and not step.inputs and state.latest_16bit_acl:
        acls.append(("latest_16bit", state.latest_16bit_acl))
    eff_acl = state.enforce_consumed_acls(step, state.pipeline.effective_acl_scope(step), acls)
    state.pipeline_ctx.capture_initial_baseline(src_16)
    rotations = tuple(step.config.get("rotations") or ("R1", "R2"))
    transform_type = str(step.config.get("transform_type") or "hadamard").strip().lower()
    raw_bs = step.config.get("block_size", "auto")
    block_size: Any = (
        int(raw_bs.strip()) if isinstance(raw_bs, str) and raw_bs.strip().isdigit() else raw_bs
    )
    strip_q = bool(step.config.get("strip_quantization_config", True))
    if not strip_q:
        raise ActuatorRefusal(
            "`rotate.strip_quantization_config: false` is not supported.",
            code="compat_conflict",
            facts={"strip_quantization_config": False},
        )
    if transform_type == "random-hadamard" and (
        block_size == "auto"
        or (isinstance(block_size, int) and block_size > 0 and (block_size & (block_size - 1)) == 0)
    ):
        raise ActuatorRefusal(
            "`rotate.transform_type: random-hadamard` requires a non-power-of-2 `block_size`.",
            code="compat_conflict",
            facts={"transform_type": transform_type, "block_size": block_size},
        )
    _validate_stage_options(
        state,
        "rotate",
        {
            "rotations": rotations,
            "transform_type": transform_type,
            "block_size": block_size,
            "strip_quantization_config": strip_q,
        },
        step_id=step.id,
    )
    model_path = quantize.resolve_model_source(src_16, export_anyway=state.export_anyway)
    exported = quantize.rotate(
        model_path,
        step_dir / "model",
        rotations=rotations,
        block_size=None if block_size == "auto" else int(block_size),
    )
    rot_path = Path(exported.path)
    origin = (
        None
        if is_ext
        else (
            src_rec.originating_run_dir
            if (src_rec and src_rec.originating_run_known)
            else state.pipeline_ctx.latest_training_run_dir
        )
    )
    state.record_weight_artifact(
        step, rot_path, "merged", acl_scope=eff_acl, training_run_dir=origin
    )
    meta = {
        "rotations": list(rotations),
        "transform_type": transform_type,
        "block_size": block_size,
        "strip_quantization_config": strip_q,
    }
    state.complete_step(
        step,
        step_dir,
        artifact_kind="merged",
        artifact_path=rot_path,
        metrics=meta,
        detail=str(rot_path),
    )


def _norm_model_ref(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    p = Path(text).expanduser()
    try:
        return str(p.resolve()) if p.exists() else text
    except OSError:
        return text


def _step_input_pre_prune(
    ps: StepSpec,
    prior_ids: set[str],
    step_pre: Mapping[str, str],
    path_pre: Mapping[str, str],
    latest_pre: str | None,
) -> str | None:
    parsed_in = [
        p
        for k, v in ps.inputs.items()
        if (p := parse_step_input_ref(v, known_step_ids=prior_ids)) is not None
        and (
            str(k).strip().lower().replace("-", "_")
            in ("model", "merged", "source", "input", "adapter")
            or (p[0] == "step" and str(p[2] or "").lower() in ("merged", "adapter"))
        )
    ]
    if parsed_in:
        for p in parsed_in:
            if p[0] == "step" and p[1] in step_pre:
                return step_pre[p[1]]
            if p[0] == "path":
                hit = path_pre.get(_norm_model_ref(p[1]))
                if hit:
                    return hit
        return None
    cfg_m = str(
        ps.config.get("model")
        or (ps.recipe.get("model") if isinstance(ps.recipe, Mapping) else "")
        or ""
    ).strip()
    return path_pre.get(_norm_model_ref(cfg_m)) if cfg_m else latest_pre


def _pre_prune_lineage(state: StepRunState) -> tuple[dict[str, str], dict[str, str]]:
    res_by_id = {r.step_id: r for r in state.step_results}
    step_pre = {}
    path_pre = {}
    prior_ids = set()
    latest_pre = None
    for ps in state.enabled_steps[: state.step_idx]:
        pr = res_by_id.get(ps.id)
        if pr is None:
            prior_ids.add(ps.id)
            continue
        inherited = _step_input_pre_prune(ps, prior_ids, step_pre, path_pre, latest_pre)
        if ps.kind == "prune_moe":
            pre_ref = (
                inherited
                or str((pr.metrics or {}).get("pre_prune_reference") or "").strip()
                or (str(state.pipeline_ctx.pre_prune_reference or "").strip() or None)
            )
            if pre_ref:
                step_pre[ps.id] = pre_ref
                for raw_p in (pr.artifact_path, (pr.metrics or {}).get("pruned_output")):
                    if raw_p:
                        path_pre[_norm_model_ref(raw_p)] = pre_ref
            latest_pre = pre_ref
        elif pr.artifact_kind in ("merged", "adapter") and pr.artifact_path:
            if (inherited is None) and (ps.kind == "merge_base"):
                src_ad = (pr.metrics or {}).get("source_adapter")
                if src_ad:
                    inherited = path_pre.get(_norm_model_ref(src_ad))
            if inherited:
                step_pre[ps.id] = path_pre[_norm_model_ref(pr.artifact_path)] = inherited
            latest_pre = inherited
        elif ps.kind == "quantize" and pr.artifact_path and inherited:
            step_pre[ps.id] = path_pre[_norm_model_ref(pr.artifact_path)] = inherited
        prior_ids.add(ps.id)
    return step_pre, path_pre


def run_prune_moe(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.actuators import quantize

    src_16, is_ext, src_rec = state.resolve_16bit_model(step)
    prev_ids = state.prev_step_ids()
    cal_in = state.resolve_step_dataset_input(step, prev_ids, allow_calibration=True)
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not is_ext and not step.inputs and state.latest_16bit_acl:
        acls.append(("latest_16bit", state.latest_16bit_acl))
    eff_acl = state.enforce_consumed_acls(step, state.pipeline.effective_acl_scope(step), acls)
    state.pipeline_ctx.capture_initial_baseline(src_16)
    method = str(step.config.get("method") or "reap").strip().lower()
    keep_ratio = float(step.config.get("keep_ratio", 0.75))
    cal_samples = int(step.config.get("calibration_samples", 512))
    raw_cal = (
        str(cal_in)
        if cal_in is not None
        else (step.config.get("calibration_data") or state.calibration_data)
    )
    cal_file = state.resolve_data_file_spec(raw_cal, step_id=step.id, field_name="calibration_data")
    origin = (
        None
        if is_ext
        else (
            src_rec.originating_run_dir
            if (src_rec and src_rec.originating_run_known)
            else state.pipeline_ctx.latest_training_run_dir
        )
    )
    if (cal_file is None) and (origin is not None):
        tr_rows = quantize.training_rows(origin)
        if tr_rows is not None:
            cal_file = str(tr_rows)
    _validate_stage_options(
        state,
        "prune",
        {
            "method": method,
            "keep_ratio": keep_ratio,
            "calibration_samples": cal_samples,
            **({"calibration_data": cal_file} if cal_file else {}),
        },
        step_id=step.id,
    )
    _, path_pre = _pre_prune_lineage(state)
    step_pre_prune = path_pre.get(_norm_model_ref(src_16)) or src_16
    if state.pipeline_ctx.pre_prune_reference is None:
        state.pipeline_ctx.pre_prune_reference = step_pre_prune
    model_path = quantize.resolve_model_source(src_16, export_anyway=state.export_anyway)
    exported = quantize.prune(
        model_path,
        step_dir / "model",
        method=method,
        keep_ratio=keep_ratio,
        calibration_data=cal_file,
        calibration_samples=cal_samples,
    )
    pruned_p = Path(exported.path)
    state.record_weight_artifact(
        step, pruned_p, "merged", acl_scope=eff_acl, training_run_dir=origin
    )
    meta = {
        "method": method,
        "keep_ratio": keep_ratio,
        "calibration_samples": cal_samples,
        "pre_prune_reference": step_pre_prune,
        "pruned_output": _norm_model_ref(pruned_p),
    }
    state.complete_step(
        step,
        step_dir,
        artifact_kind="merged",
        artifact_path=pruned_p,
        metrics=meta,
        detail=str(pruned_p),
    )


def run_recover_eora(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    """EoRA quantization error recovery adapter block resolving target-specific provenance."""
    from actuator.actuators import quantize
    from actuator.compress.eora import recover_eora

    prev_ids = state.prev_step_ids()
    sel_step_id: str | None = None
    q_target: Path | None = None
    is_ext = False
    for in_k, ref in step.inputs.items():
        p = parse_step_input_ref(ref, known_step_ids=prev_ids)
        if p is None:
            raise FlowError(f"Step {step.id!r} (recover_eora) input {in_k!r} is invalid: {ref!r}.")
        kn = str(in_k).strip().lower().replace("-", "_")
        if kn in ("calibration_data", "dataset", "data"):
            continue
        if kn in ("model", "vllm", "quantized", "source", "input") or (
            p[0] == "step" and str(p[2] or "").strip().lower() == "vllm"
        ):
            q_target = Path(
                state.resolve_parsed_ref(
                    step, in_k, ref, prefer_objects=False, expected_artifact="vllm"
                )
            )
            sel_step_id, is_ext = (p[1], False) if p[0] == "step" else (None, True)
            break
    if q_target is None:
        if step.config.get("model"):
            q_target = Path(str(step.config["model"])).expanduser()
            is_ext = True
        else:
            q_target = state.pipeline_ctx.latest_quantized_artifact
    if q_target is None:
        raise ActuatorRefusal(
            f"Step {step.id!r} (recover_eora) requires an upstream quantized artifact.",
            code="compat_conflict",
            facts={"step_id": step.id},
        )
    q_prov = state.pipeline_ctx.lookup_quantized_provenance(
        step_id=sel_step_id, artifact_path=q_target
    )
    raw_against = str(step.config.get("against") or "").strip()
    if raw_against.startswith("$"):
        raw_against = str(
            state.resolve_parsed_ref(
                step, "against", raw_against, prefer_objects=False, expected_artifact="merged"
            )
        )
    if raw_against:
        ref_16 = raw_against
    elif not is_ext and q_prov is not None and q_prov.source_reference_16bit:
        ref_16 = q_prov.source_reference_16bit
    else:
        raise ActuatorRefusal(
            (
                f"Step {step.id!r} (recover_eora) targets an external or untracked quantized "
                f"artifact ({q_target}) and requires explicit `config.against` naming its "
                "16-bit HF reference model."
            ),
            code="compat_conflict",
            facts={"step_id": step.id, "quantized_target": str(q_target)},
        )
    q_run = (
        (Path(q_prov.training_run_dir) if q_prov.training_run_dir else None)
        if (q_prov and q_prov.originating_run_dir_known)
        else (None if is_ext else state.pipeline_ctx.latest_training_run_dir)
    )
    cal_in = state.resolve_step_dataset_input(step, prev_ids, allow_calibration=True)
    cal_file = state.resolve_data_file_spec(
        str(cal_in) if cal_in else (step.config.get("calibration_data") or state.calibration_data),
        step_id=step.id,
        field_name="calibration_data",
    )
    if cal_file is None and q_prov and q_prov.calibration_data:
        cal_file = q_prov.calibration_data
    else:
        if (cal_file is None) and (q_run is not None):
            tr = quantize.training_rows(q_run)
            if tr is not None:
                cal_file = str(tr)
    method = str(step.config.get("method") or "eora").strip().lower()
    rank = int(step.config.get("rank", 64))
    tikhonov = float(step.config.get("tikhonov", 1e-4))
    out_ad = step_dir / "adapter"
    receipt = recover_eora(
        str(q_target),
        against=ref_16,
        out=out_ad,
        method=method,
        rank=rank,
        tikhonov=tikhonov,
        calibration_data=cal_file,
        max_samples=int(step.config.get("calibration_samples", 128)),
        max_seq_len=int(step.config.get("max_seq_len", 1024)),
        export_anyway=state.export_anyway,
    )
    ad_path = Path(str(receipt.get("adapter_path") or out_ad))
    eff_acl = state.enforce_consumed_acls(
        step,
        state.pipeline.effective_acl_scope(step),
        state.collect_input_acl_sources(step, prev_ids),
    )
    # Preserve reference_16bit (do NOT overwrite it!) while recording the recovered adapter.
    state.artifacts[(step.id, "adapter")] = ad_path
    state.latest_adapter_path = ad_path
    state.step_acl_scopes[step.id] = eff_acl
    state.pipeline_ctx.record_adapter(
        ad_path,
        step_id=step.id,
        training_run_dir=q_run,
        originating_run_known=True,
        acl_scope=eff_acl,
    )
    meta = {
        "method": method,
        "rank": rank,
        "tikhonov": tikhonov,
        "reference_16bit": ref_16,
        "quantized_source": str(q_target),
        "quantized_digest": receipt.get("quantized_digest"),
        "layers_recovered": receipt.get("layers_recovered"),
        "mean_error_reduction": receipt.get("mean_error_reduction"),
        "receipt_path": receipt.get("receipt_path"),
    }
    state.complete_step(
        step,
        step_dir,
        artifact_kind="adapter",
        artifact_path=ad_path,
        metrics=meta,
        detail=str(ad_path),
    )


def _run_multi_family_kernel_opt(
    step_dir: Path, families: list[str], raw_cand: str, opt_cfg: Mapping[str, Any]
) -> int:
    from actuator.kernels.cli import run_kernel_opt_cli

    cand_dir = Path(raw_cand).expanduser()
    cand_is_dir = cand_dir.is_dir()

    def _for_fam(fam: str) -> str:
        if raw_cand in ("builtin", "builtin:auto", "builtin:"):
            return f"builtin:{fam}"
        if cand_is_dir:
            fp = cand_dir / f"{fam}.py"
            if not fp.is_file():
                raise ActuatorRefusal(
                    f"Kernel candidate dir {cand_dir} is missing {fam}.py.",
                    code="kernel_opt_missing_candidate",
                )
            return str(fp)
        return raw_cand

    receipts = []
    fam_results = {}
    last_doc = {}
    kdir = step_dir / "kernels"
    kdir.mkdir(parents=True, exist_ok=True)
    for fam in families:
        fdir = step_dir / "families" / fam
        fdir.mkdir(parents=True, exist_ok=True)
        ns = argparse.Namespace(
            kernel_opt_action="optimize",
            op_family=fam,
            candidate=_for_fam(fam),
            out=str(fdir),
            **opt_cfg,
        )
        rc = run_kernel_opt_cli(ns)
        if rc != 0:
            return rc
        doc = json.loads((fdir / "kernel_opt_result.json").read_text(encoding="utf-8"))
        fam_results[fam], last_doc = doc, doc
        receipts.extend(doc.get("verification_receipts") or [])
        fpy = fdir / "kernels" / f"{fam}.py"
        if fpy.is_file():
            shutil.copyfile(fpy, kdir / f"{fam}.py")
    combined = {
        "model_id": opt_cfg["model_sha"],
        "gpu_arch": str(last_doc.get("gpu_arch") or opt_cfg["gpu_arch"]),
        "backend": opt_cfg["backend"],
        "op_family": families[0],
        "op_families": families,
        "optimization_class": last_doc.get("optimization_class") or "parity_preserving",
        "parity": last_doc.get("parity") or {"mode": "unverified", "status": "unverified"},
        "verification_receipts": receipts,
        "roofline": last_doc.get("roofline"),
        "roofline_measure_d2d": bool(opt_cfg["roofline"]),
        "roofline_measured_live": bool(last_doc.get("roofline_measured_live", False)),
        "families": fam_results,
    }
    (step_dir / "kernel_opt_result.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


def run_kernel_opt(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    from actuator.kernels.cli import resolve_kernel_backend, run_kernel_opt_cli
    from actuator.kernels.serving_kit import verify_serving_kit

    raw_action = str(step.config.get("action") or "").strip().lower()
    cand = step.config.get("candidate")
    raw_tf = step.config.get("target_families")
    tf_list = (
        [str(x).strip() for x in raw_tf if str(x).strip()]
        if isinstance(raw_tf, (list, tuple))
        else []
    )
    op_fam = step.config.get("op_family") or (tf_list[0] if tf_list else None)
    raw_fams = step.config.get("families")
    fams_str = (
        ",".join(str(x) for x in raw_fams if str(x).strip())
        if isinstance(raw_fams, (list, tuple))
        else raw_fams
    ) or (",".join(tf_list) if tf_list else None)
    raw_roof = step.config.get("roofline")
    measure_d2d = (
        bool(raw_roof.get("measure_d2d", False))
        if isinstance(raw_roof, Mapping)
        else bool(raw_roof)
    )
    backend = resolve_kernel_backend(str(step.config.get("backend") or "auto"))
    model_sha = str(step.config.get("model_sha") or state.pipeline.model or "default")
    gpu_arch = str(step.config.get("gpu_arch") or "sm_90")
    driver_ver = str(step.config.get("driver_ver") or "unknown")
    if raw_action == "export-kit":
        kit_src = state.resolve_artifact_path(step, "source") or (
            Path(str(step.config["source"])).expanduser() if step.config.get("source") else step_dir
        )
        action = "export-kit"
        rc = run_kernel_opt_cli(
            argparse.Namespace(
                kernel_opt_action="export-kit",
                source=str(kit_src),
                out=str(step_dir),
                dry_run=False,
                mode="default",
                extra_flag=(),
                gpu_arch=gpu_arch,
                parity_receipt=step.config.get("parity_receipt"),
            )
        )
    elif raw_action == "optimize" or (not raw_action and cand and (op_fam or tf_list)):
        action = "optimize"
        opt_cfg = {
            "model_sha": model_sha,
            "gpu_arch": gpu_arch,
            "driver_ver": driver_ver,
            "backend": backend,
            "max_seconds": float(step.config.get("max_seconds", 60.0)),
            "isolation": str(step.config.get("isolation") or "subprocess_local"),
            "negative_control": bool(step.config.get("negative_control", False)),
            "roofline": measure_d2d,
            "parity_receipt": step.config.get("parity_receipt"),
            "num_forks": 4
            if step.config.get("num_forks") is None
            else int(step.config["num_forks"]),
            "proposer_model": step.config.get("proposer_model"),
        }
        if len(tf_list) > 1 and not step.config.get("op_family"):
            rc = _run_multi_family_kernel_opt(step_dir, tf_list, str(cand), opt_cfg)
        else:
            cand_s = (
                f"builtin:{op_fam}"
                if str(cand).strip() in ("builtin", "builtin:auto", "builtin:")
                else str(cand or "")
            )
            rc = run_kernel_opt_cli(
                argparse.Namespace(
                    kernel_opt_action="optimize",
                    op_family=str(op_fam or ""),
                    candidate=cand_s,
                    out=str(step_dir),
                    **opt_cfg,
                )
            )
    elif raw_action == "bench" or (
        not raw_action and (step.config.get("candidates_dir") or step.config.get("list_tasks"))
    ):
        action = "bench"
        rc = run_kernel_opt_cli(
            argparse.Namespace(
                kernel_opt_action="bench",
                families=fams_str,
                list_tasks=bool(step.config.get("list_tasks", False)),
                candidates_dir=step.config.get("candidates_dir"),
                isolation=str(step.config.get("isolation") or "subprocess_local"),
                backend=backend,
                quick=bool(step.config.get("quick", False)),
                out=str(step_dir / "bench.json"),
            )
        )
    else:
        action = "profile"
        rc = run_kernel_opt_cli(
            argparse.Namespace(
                kernel_opt_action="profile",
                model=str(step.config.get("model") or state.pipeline.model or ""),
                proxy_log=step.config.get("proxy_log"),
                events_json=step.config.get("events_json"),
                hidden_size=int(step.config.get("hidden_size", 4096)),
                num_heads=int(step.config.get("num_heads", 32)),
                head_dim=int(step.config.get("head_dim", 128)),
                roofline=measure_d2d,
                device=int(step.config.get("device", 0)),
                out=str(step_dir / "profile.json"),
            )
        )
    failed = rc != 0
    k_kind = None
    k_path = step_dir
    if not failed:
        v_kit = next(
            (
                kc
                for kc in (step_dir / "serving-kit", step_dir)
                if (kc / "manifest.json").is_file() and verify_serving_kit(kc)[0]
            ),
            None,
        )
        if v_kit is None and action == "export-kit":
            failed = True
        elif v_kit is not None:
            k_kind = "serving_kit"
            k_path = v_kit
            state.artifacts[(step.id, "serving_kit")] = v_kit
        elif action == "bench" and (step_dir / "bench.json").is_file():
            k_path = step_dir / "bench.json"
        elif action == "profile" and (step_dir / "profile.json").is_file():
            k_path = step_dir / "profile.json"
        elif (step_dir / "kernel_opt_result.json").is_file():
            k_path = step_dir / "kernel_opt_result.json"
    metrics = {"exit_code": rc, "action": action, "backend": backend}
    if failed:
        state.fail_and_skip_remaining(
            step,
            step_dir,
            error=f"Kernel optimization step {step.id!r} failed (rc={rc}).",
            artifact_kind=k_kind,
            artifact_path=k_path,
            metrics=metrics,
        )
        return
    state.complete_step(
        step,
        step_dir,
        artifact_kind=k_kind,
        artifact_path=k_path,
        metrics=metrics,
        detail="kernel_opt",
    )
