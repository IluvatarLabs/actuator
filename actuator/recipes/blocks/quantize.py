"""Stage 5 post-training quantization block: GGUF, vLLM compressed-tensors, MLX, and TorchAO."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.blocks.transform import _validate_stage_options
from actuator.recipes.compat._artifacts import _resolve_mlx_config_dir_for_compat
from actuator.recipes.compat.rules_compose import normalize_quantize_step_config
from actuator.recipes.pipeline.runtime import StepRunState
from actuator.recipes.pipeline.types import _SEQ_KIND_TO_STEP_FORMAT, ArtifactRecord
from actuator.recipes.stages import StepSpec


def _push_ollama_models(out_gguf: Path, ollama_name: str, written: list[Any]) -> list[str]:
    from actuator.actuators import quantize

    names = quantize.ollama_names(ollama_name, [kind for kind, _, _ in written])
    ollama_bin = shutil.which("ollama")
    if ollama_bin is None:
        raise ActuatorRefusal(
            f"GGUF files are in {out_gguf}, but Ollama is not installed.", code="ollama_missing"
        )
    taken = quantize.ollama_taken(names)
    if taken is None:
        raise ActuatorRefusal(
            f"GGUF files are in {out_gguf}, but Ollama did not answer `ollama list`."
        )
    if taken:
        raise ActuatorRefusal(
            f"Ollama already has model(s) named {', '.join(taken)}.",
            code="ollama_name_taken",
            facts={"names": taken},
        )
    created_names: list[str] = []
    for (_, _, modelfile), name in zip(written, names, strict=True):
        res = subprocess.run(
            [ollama_bin, "create", name, "-f", str(modelfile)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
        )
        if res.returncode != 0:
            print(res.stdout, end="", file=sys.stderr)
            raise ActuatorRefusal(
                f"GGUF files are in {out_gguf}, but `ollama create {name}` exited {res.returncode}."
            )
        created_names.append(name)
    return created_names


def _run_gguf_quantize(
    state: StepRunState,
    step: StepSpec,
    step_dir: Path,
    *,
    model_path: Path,
    opts: Mapping[str, Any],
    cal_file: str | None,
    eval_file: str | None,
    train_run_dir: Path | None,
    has_downstream_qeval: bool,
) -> tuple[Path, str, dict[str, Any], str | None]:
    from actuator.actuators import quantize

    _validate_stage_options(state, "export-gguf", opts, step_id=step.id)
    raw_q = opts.get("quant")
    types = (
        (quantize.GGUF_DEFAULT,)
        if raw_q is None
        else (
            tuple(p.strip() for p in raw_q.split(",") if p.strip())
            if isinstance(raw_q, str)
            else tuple(raw_q)
        )
    )
    imatrix = bool(opts.get("imatrix", False))
    imatrix_path = opts.get("imatrix_path")
    if imatrix and not imatrix_path and cal_file is None:
        raise ActuatorRefusal(
            "Quantize step sets imatrix: true without calibration_data or imatrix_path.",
            code="calibration_data_missing",
        )
    target_vram = opts.get("target_vram")
    max_kld = opts.get("max_kld")
    ollama = opts.get("ollama")
    if ollama:
        quantize.refuse_without_ollama()
        quantize.refuse_taken_ollama(
            quantize.ollama_names(ollama, ("dynamic",) if (target_vram or max_kld) else types),
            replace=False,
        )
    pass_no_judge = bool(opts.get("no_judge", False)) or (has_downstream_qeval and max_kld is None)
    skip_final = has_downstream_qeval and not pass_no_judge
    cal_mode = str(opts.get("calibration_mode") or "full")
    trim_vocab = opts.get("trim_vocab")
    eff_cal = (
        cal_file
        if (trim_vocab is not None or (not imatrix_path and (imatrix or cal_mode != "full")))
        else None
    )
    out_gguf = step_dir / "gguf"
    written = quantize.gguf(
        model_path,
        out_gguf,
        types=types,
        converter=opts.get("converter"),
        judge_run=None if pass_no_judge else train_run_dir,
        target_vram=target_vram,
        max_kld=max_kld,
        context=opts.get("context"),
        kv_quant=str(opts["kv_quant"]) if opts.get("kv_quant") is not None else None,
        kv_quant_v=str(opts["kv_quant_v"]) if opts.get("kv_quant_v") is not None else None,
        cpu_moe=opts.get("cpu_moe"),
        calibration_mode=cal_mode,
        calibration_data=eff_cal,
        calibration_mix=0.3
        if opts.get("calibration_mix") is None
        else float(opts["calibration_mix"]),
        imatrix_path=imatrix_path,
        eval_data=None if pass_no_judge else eval_file,
        trim_vocab=trim_vocab,
        no_nextn=bool(opts.get("no_nextn", False)),
        mtp=bool(opts.get("mtp", False)),
        no_judge=pass_no_judge,
        skip_final_judge=skip_final,
    )
    ollama_created = _push_ollama_models(out_gguf, str(ollama), written) if ollama else []
    artifact = Path(written[0][1].path) if len(written) == 1 else out_gguf
    meta: dict[str, Any] = {"runtime": "gguf", "files": [str(a.path) for _, a, _ in written]}
    if eff_cal is not None:
        meta["calibration_data"] = str(eff_cal)
    if opts.get("text_only"):
        meta["text_only"] = True
    if trim_vocab is not None:
        meta["trim_vocab"] = trim_vocab
        vt_f = out_gguf / "vocab_trim_meta.json"
        if vt_f.is_file():
            try:
                loaded_vt = json.loads(vt_f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                loaded_vt = None
            if isinstance(loaded_vt, Mapping):
                vt_info = {k: v for k, v in loaded_vt.items() if k != "kept_token_ids"}
                vt_ids = (
                    [int(i) for i in loaded_vt["kept_token_ids"]]
                    if isinstance(loaded_vt.get("kept_token_ids"), list)
                    else None
                )
                meta["vocab_trim"] = vt_info
                state.pipeline_ctx.vocab_trim = vt_info
                state.pipeline_ctx.vocab_trim_keep_ids = vt_ids
    if ollama_created:
        meta["ollama_models"] = ollama_created
    return artifact, "gguf", meta, eff_cal


def _run_vllm_quantize(
    state: StepRunState,
    step: StepSpec,
    step_dir: Path,
    *,
    model_path: Path,
    opts: Mapping[str, Any],
    cal_file: str | None,
) -> tuple[Path, str, dict[str, Any], str | None]:
    from actuator.actuators import quantize

    scheme = opts.get("scheme")
    raw_q = opts.get("quant")
    if raw_q is not None:
        if not isinstance(raw_q, str) or not raw_q.strip():
            raise ActuatorRefusal(
                (
                    f"Quantize step {step.id!r} (vllm) requires a single scheme string for "
                    f"`quant`, got {raw_q!r}."
                ),
                code="compat_conflict",
            )
        if scheme is not None and str(scheme).strip().upper() != raw_q.strip().upper():
            raise ActuatorRefusal(
                (
                    f"Quantize step {step.id!r} (vllm) sets conflicting scheme={scheme!r} and "
                    f"quant={raw_q!r}."
                ),
                code="compat_conflict",
            )
        scheme = raw_q.strip().upper()
    eff_scheme = str(scheme or "FP8_DYNAMIC").strip().upper()
    pre_tf = str(opts.get("pre_transform") or "none")
    algo = str(opts.get("algorithm") or "rtn")
    _validate_stage_options(
        state,
        "export-vllm",
        {
            "scheme": eff_scheme,
            "pre_transform": pre_tf,
            "algorithm": algo,
            "fp4": bool(opts.get("fp4", False)),
            **({"kv_quant": opts["kv_quant"]} if opts.get("kv_quant") is not None else {}),
        },
        step_id=step.id,
    )
    exported = quantize.vllm(
        model_path,
        step_dir / "model",
        eff_scheme,
        pre_transform=pre_tf,
        algorithm=algo,
        kv_quant=str(opts["kv_quant"]) if opts.get("kv_quant") is not None else "none",
        calibration_mode=str(opts.get("calibration_mode") or "full"),
        calibration_data=cal_file,
        calibration_mix=0.3
        if opts.get("calibration_mix") is None
        else float(opts["calibration_mix"]),
    )
    meta = {
        "runtime": "vllm",
        "scheme": eff_scheme,
        "pre_transform": pre_tf,
        "algorithm": algo,
        **({"calibration_data": str(cal_file)} if cal_file else {}),
    }
    return Path(exported.path), "compressed-tensors", meta, cal_file


def _run_mlx_quantize(
    state: StepRunState,
    step: StepSpec,
    step_dir: Path,
    *,
    source_16bit: str,
    model_path: Path,
    opts: Mapping[str, Any],
    cal_file: str | None,
) -> tuple[Path, str, dict[str, Any], str | None]:
    from actuator.actuators import quantize
    from actuator.actuators._mlx_compress import validate_mlx_options

    raw_qb = opts.get("q_bits")
    if raw_qb is not None and (isinstance(raw_qb, bool) or not isinstance(raw_qb, int)):
        raise ActuatorRefusal(
            f"Step {step.id!r} (quantize/mlx) q_bits/bits must be an integer, got {raw_qb!r}.",
            code="mlx_invalid_q_bits",
        )
    mlx_method = str(opts.get("mlx_method") or "convert").strip().lower()
    q_mode = str(opts.get("q_mode") or "affine").strip().lower()
    cfg_dir = _resolve_mlx_config_dir_for_compat(source_16bit)
    if mlx_method == "awq" and cfg_dir is None and not Path(source_16bit).expanduser().exists():
        if q_mode != "affine":
            raise ActuatorRefusal(
                f"--mlx-method awq only supports q_mode='affine', got q_mode={q_mode!r}."
            )
        if opts.get("quant_predicate") is not None:
            raise ActuatorRefusal("--quant-predicate cannot be combined with --mlx-method awq.")
        val_dir = Path(".")
        val_method = "convert"
    else:
        val_dir = cfg_dir if cfg_dir is not None else Path(source_16bit)
        val_method = mlx_method
    val_kw: dict[str, Any] = {
        "method": val_method,
        "q_mode": q_mode,
        "q_group_size": opts.get("q_group_size"),
        "quant_predicate": opts.get("quant_predicate"),
        "target_bpw": opts.get("target_bpw"),
        "offline": False,
    }
    if raw_qb is not None:
        val_kw["q_bits"] = int(raw_qb)
    res_mlx = validate_mlx_options(val_dir, **val_kw)
    eff_cal = cal_file if mlx_method == "dwq" else opts.get("calibration_data")
    exported = quantize.mlx(
        model_path,
        step_dir / "model",
        q_bits=res_mlx.q_bits,
        method=mlx_method,
        q_mode=res_mlx.q_mode,
        q_group_size=res_mlx.q_group_size,
        quant_predicate=res_mlx.quant_predicate,
        target_bpw=opts.get("target_bpw"),
        dwq_cache_targets=bool(opts.get("dwq_cache_targets", False)),
        calibration_data=eff_cal,
        calibration_mode=str(opts.get("calibration_mode") or "full"),
        calibration_mix=0.3
        if opts.get("calibration_mix") is None
        else float(opts["calibration_mix"]),
        export_anyway=state.export_anyway,
    )
    q_path = Path(exported.path)
    if q_path.is_dir():
        cfg_p = q_path / "config.json"
        if cfg_p.is_file():
            try:
                q_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                q_cfg = {}
            if not (
                isinstance(q_cfg, Mapping)
                and (q_cfg.get("quantization") or q_cfg.get("quantization_config"))
            ):
                raise ActuatorRefusal(
                    f"Step {step.id!r} (quantize/mlx) wrote unquantized weights at {q_path}.",
                    code="mlx_unquantized_output",
                    facts={"step_id": step.id},
                )
    meta: dict[str, Any] = {
        "runtime": "mlx",
        "mlx_method": mlx_method,
        "q_bits": res_mlx.q_bits,
        "q_mode": res_mlx.q_mode,
        **({"calibration_data": str(eff_cal)} if eff_cal else {}),
        **({"target_bpw": opts["target_bpw"]} if opts.get("target_bpw") is not None else {}),
        **(
            {"measured_bpw": exported.metadata["measured_bpw"]}
            if "measured_bpw" in exported.metadata
            else {}
        ),
    }
    return q_path, "mlx", meta, str(eff_cal) if eff_cal else None


def _run_torchao_quantize(
    step: StepSpec, step_dir: Path, *, model_path: Path, opts: Mapping[str, Any]
) -> tuple[Path, str, dict[str, Any], str | None]:
    from actuator.actuators import quantize
    from actuator.actuators.quantize import TORCHAO_SCHEMES, TORCHAO_UNSUPPORTED

    scheme = str(opts.get("scheme") or opts.get("quant") or "int4").strip().lower()
    if scheme in TORCHAO_UNSUPPORTED or scheme == "mxfp4":
        raise ActuatorRefusal(
            (
                f"TorchAO scheme {scheme!r} on step {step.id!r} is not exportable (allowed: "
                f"{sorted(TORCHAO_SCHEMES)})."
            ),
            code="torchao_scheme_unsupported",
        )
    if scheme not in TORCHAO_SCHEMES:
        raise ActuatorRefusal(
            (
                f"Unknown TorchAO scheme {scheme!r} on step {step.id!r}; exportable schemes "
                f"are {sorted(TORCHAO_SCHEMES)}."
            ),
            code="torchao_scheme_unknown",
        )
    exported = quantize.torchao(
        model_path, step_dir / "model", scheme, as_trained=bool(opts.get("as_trained", False))
    )
    return Path(exported.path), "torchao", {"runtime": "torchao", "scheme": scheme}, None


def run_stage5_quantize(
    state: StepRunState,
    step: StepSpec,
    step_dir: Path,
    *,
    source_16bit: str,
    is_external: bool = False,
    source_record: ArtifactRecord | None = None,
    calibration_input_path: Path | None = None,
    fmt_override: str | None = None,
) -> tuple[Path, str, str, dict[str, Any], str | None, Path | None]:
    from actuator.actuators import quantize

    fmt, norm_opts = normalize_quantize_step_config(
        step.id, step.config, fmt_override=fmt_override, step_kind=step.kind
    )
    opts: dict[str, Any] = dict(norm_opts)
    if calibration_input_path is not None:
        if fmt == "torchao":
            raise ActuatorRefusal(
                (
                    f"Step {step.id!r} ({step.kind}, format='torchao') does not consume "
                    "calibration/dataset inputs."
                ),
                code="quantize_incompatible_options",
            )
        opts["calibration_data"] = str(calibration_input_path)
    raw_cal = opts.get("calibration_data") or state.calibration_data
    cal_file = state.resolve_data_file_spec(raw_cal, step_id=step.id, field_name="calibration_data")
    train_run_dir = (
        None
        if is_external
        else (
            source_record.originating_run_dir
            if (source_record and source_record.originating_run_known)
            else state.pipeline_ctx.latest_training_run_dir
        )
    )
    if (cal_file is None) and (train_run_dir is not None):
        tr_rows = quantize.training_rows(train_run_dir)
        if tr_rows is not None:
            cal_file = str(tr_rows)
    eval_file = state.resolve_data_file_spec(
        opts.get("eval_data") or state.eval_data, step_id=step.id, field_name="eval_data"
    )
    model_path = quantize.resolve_model_source(
        source_16bit, export_anyway=bool(opts.get("export_anyway", state.export_anyway))
    )
    has_qeval = any(
        later.kind == "eval_quantized" for later in state.enabled_steps[state.step_idx + 1 :]
    )
    if fmt == "gguf":
        q_p, seq_k, meta, eff_cal = _run_gguf_quantize(
            state,
            step,
            step_dir,
            model_path=model_path,
            opts=opts,
            cal_file=cal_file,
            eval_file=eval_file,
            train_run_dir=train_run_dir,
            has_downstream_qeval=has_qeval,
        )
    elif fmt == "vllm":
        q_p, seq_k, meta, eff_cal = _run_vllm_quantize(
            state, step, step_dir, model_path=model_path, opts=opts, cal_file=cal_file
        )
    elif fmt == "mlx":
        q_p, seq_k, meta, eff_cal = _run_mlx_quantize(
            state,
            step,
            step_dir,
            source_16bit=source_16bit,
            model_path=model_path,
            opts=opts,
            cal_file=cal_file,
        )
    else:
        q_p, seq_k, meta, eff_cal = _run_torchao_quantize(
            step, step_dir, model_path=model_path, opts=opts
        )
    return q_p, _SEQ_KIND_TO_STEP_FORMAT.get(seq_k, fmt), seq_k, meta, eff_cal, train_run_dir


def run_quantize(state: StepRunState, step: StepSpec, step_dir: Path) -> None:
    src_16, is_ext, src_rec = state.resolve_16bit_model(step)
    prev_ids = state.prev_step_ids()
    cal_in = state.resolve_step_dataset_input(step, prev_ids, allow_calibration=True)
    acls = state.collect_input_acl_sources(step, prev_ids)
    if not is_ext and not step.inputs and state.latest_16bit_acl:
        acls.append(("latest_16bit", state.latest_16bit_acl))
    eff_acl = state.enforce_consumed_acls(step, state.pipeline.effective_acl_scope(step), acls)
    state.pipeline_ctx.capture_initial_baseline(src_16)
    q_p, step_k, seq_k, meta, eff_cal, q_run = run_stage5_quantize(
        state,
        step,
        step_dir,
        source_16bit=src_16,
        is_external=is_ext,
        source_record=src_rec,
        calibration_input_path=cal_in,
    )
    state.record_quantized_artifact(
        step,
        q_p,
        step_k,
        runtime=str(step.config.get("format") or step_k).strip().lower(),
        seq_kind=seq_k,
        source_16bit=src_16,
        calibration_data=eff_cal,
        training_run_dir=q_run,
        acl_scope=eff_acl,
    )
    state.complete_step(
        step,
        step_dir,
        artifact_kind=step_k,
        artifact_path=q_p,
        metrics=meta,
        detail=f"{step_k}:{q_p}",
    )
