"""GGUF export, dynamic mixed-precision orchestration, MoE pruning, and vocab trimming."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators._quantize_gguf_dynamic import (
    _IMATRIX_CHARS as _IMATRIX_CHARS,
    _PROBE_CHARS as _PROBE_CHARS,
    _dynamic_plan,
    _judge_gguf_outputs,
    _mask_overrides_for_file,
    _measure_plan_kld as _measure_plan_kld,
    _probe_group_map as _probe_group_map,
    _probe_text as _probe_text,
    _verify_loaded_allocation_mask,
)
from actuator.actuators._quantize_gguf_prep import (
    GGUF_DIRECT,
    GGUF_UNQUANTIZED as GGUF_UNQUANTIZED,
    PROBE_CHUNKS as PROBE_CHUNKS,
    _GGUF_READY_OPTS as _GGUF_READY_OPTS,
    _NOMINAL_BITS as _NOMINAL_BITS,
    _TAIL as _TAIL,
    _converter as _converter,
    _gguf_share as _gguf_share,
    _gguf_tool_needs,
    _has_chat_template as _has_chat_template,
    _load_trim_texts,
    _model_traits_from_dir as _model_traits_from_dir,
    _needs_no_mtp,
    _parse_trim_vocab_spec,
    _preflight,
    _prepare_gguf_calibration,
    _prune_experts_stage,
    _resolve_run_train_rows,
    _show_tail,
    _start,
    _strip_zero_qwen35_output_biases,
    _tokenizer_size as _tokenizer_size,
    _validate_gguf_options,
    _validate_max_kld_prereqs,
    gguf_ready as gguf_ready,
    gguf_tools,
)
from actuator.actuators._quantize_source import (
    _refuse_unconvertible,
    refuse_dropped_output,
    trained_as_chat,
)
from actuator.actuators.export import ExportArtifact, ExportRefused, export_gguf
from actuator.errors import ActuatorRefusal

GGUF_TYPES: tuple[str, ...] = (
    "q1_0",
    "q2_0",
    "q4_0",
    "q4_1",
    "mxfp4_moe",
    "q5_0",
    "q5_1",
    "iq2_xxs",
    "iq2_xs",
    "iq2_s",
    "iq2_m",
    "iq1_s",
    "iq1_m",
    "tq1_0",
    "tq2_0",
    "q2_k",
    "q2_k_s",
    "iq3_xxs",
    "iq3_s",
    "iq3_m",
    "q3_k",
    "iq3_xs",
    "q3_k_s",
    "q3_k_m",
    "q3_k_l",
    "iq4_nl",
    "iq4_xs",
    "q4_k",
    "q4_k_s",
    "q4_k_m",
    "q5_k",
    "q5_k_s",
    "q5_k_m",
    "q6_k",
    "q8_0",
    "f16",
    "bf16",
    "f32",
)
GGUF_NOTES: dict[str, str] = {
    "q3_k": "the same type as q3_k_m",
    "q4_k": "the same type as q4_k_m",
    "q4_k_m": "mostly 4-bit; Actuator's default, and the smallest of q4_k_m, q5_k_m and q8_0",
    "q5_k": "the same type as q5_k_m",
    "q5_k_m": "mostly 5-bit: larger than q4_k_m, and closer to the original",
    "q8_0": (
        "mostly 8-bit: about half of f16's size, and the closest to the original of the "
        "quantized types"
    ),
    "f16": "16-bit, not quantized",
    "bf16": "16-bit, not quantized, in bfloat16",
    "f32": "32-bit, not quantized: about twice f16's size",
}
GGUF_DEFAULT = "q4_k_m"
EXPORT_LOG = ".export.log"


def _write_vocab_trim_meta(
    artifact_path: Path, parsed_trim: str | int, res: Any, keep_ids: Sequence[int]
) -> None:
    from actuator.compress.vocab_trim import write_vocab_trim_meta

    write_vocab_trim_meta(artifact_path, parsed_trim, res, keep_ids)


def _run_dynamic_export(
    ctx_in: Mapping[str, Any],
    *,
    opts: Mapping[str, Any],
    publish: Callable[..., None],
    run_quantize: Callable[..., None],
) -> tuple[dict[str, Any], Any, int | None]:
    from actuator.actuators import dynamic_gguf
    from actuator.eval.quantized import judge_export
    from actuator.recipes import hardware

    model = ctx_in["model"]
    base = ctx_in["base"]
    unpruned_base = ctx_in["unpruned_base"]
    matrix = ctx_in["matrix"]
    staging = ctx_in["staging"]
    tools = ctx_in["tools"]
    quantize = ctx_in["quantize"]
    exporter = ctx_in["exporter"]
    flags = ctx_in["flags"]
    effective_calibration = ctx_in["effective_calibration"]
    log = ctx_in["log"]
    say = ctx_in["say"]
    gguf_meta, base_tensors = dynamic_gguf.inspect_gguf_tensors(base, tools_dir=tools)
    target_vram = opts.get("target_vram")
    max_kld = opts.get("max_kld")
    ctx = int(opts["context"])
    eff_kv = opts.get("kv_quant") or "f16"
    kv_qv = opts.get("kv_quant_v")
    cpu_moe = opts.get("cpu_moe")
    cal_norm = str(opts["cal_norm"])
    alloc_mode = str(opts.get("alloc_mode", "imatrix"))
    host_ram = hardware.host_memory()
    resolved_cpu_moe: int | None = cpu_moe if isinstance(cpu_moe, int) else None

    if target_vram is not None and max_kld is None and cpu_moe in (None, 0) and kv_qv is None:
        mask = _dynamic_plan(
            base=base,
            matrix=matrix,
            staging=staging,
            tools=tools,
            quantize=quantize,
            opts={
                "prepared_calibration": effective_calibration,
                "target_vram": target_vram,
                "alloc_mode": alloc_mode,
                "calibration_mode": cal_norm,
                "context_length": ctx,
                "kv_quant": eff_kv,
            },
            log=log,
            say=say,
        )
        ov = _mask_overrides_for_file(mask)
        extra = (
            [
                "--tensor-type-file",
                dynamic_gguf.write_tensor_type_file(ov, staging / "tensor_types.txt").name,
            ]
            if ov
            else []
        )
        alloc_dict = {
            **mask.as_dict(),
            "llama_server_command": dynamic_gguf.build_llama_server_command(
                "model.gguf", context=ctx, kv_quant=eff_kv, cpu_moe_layers=0
            ),
        }
        publish(
            mask.base_quant,
            lambda _s, p, **_: run_quantize(
                mask.base_quant,
                p,
                extra_flags=extra,
                say_named=(
                    f"  quantizing mixed-precision layers (base {mask.base_quant}, llama-quantize)"
                ),
                say_plain="Quantizing mixed-precision layers ...",
            ),
            exporter,
            tensor_types=dict(mask.tensor_types),
        )
        return alloc_dict, mask, resolved_cpu_moe

    plan = None
    if target_vram is not None:
        plan = dynamic_gguf.plan_dynamic_allocation(
            gguf_meta,
            base_tensors,
            target_vram=target_vram,
            context=ctx,
            kv_quant=eff_kv,
            kv_quant_v=kv_qv,
            cpu_moe=cpu_moe,
            has_imatrix=matrix is not None,
            system_ram_bytes=host_ram,
            quantize_bin=quantize,
            base_gguf=base,
            imatrix_path=matrix,
            model_filename="model.gguf",
            alloc_mode=alloc_mode,
            calibration_mode=cal_norm,
        )
        resolved_cpu_moe = plan.cpu_moe_layers
    if max_kld is None:
        assert plan is not None
        tt_file = dynamic_gguf.write_tensor_type_file(
            plan.tensor_overrides, staging / "tensor_types.txt"
        )
        publish(
            plan.base_type,
            lambda _s, p, **_: run_quantize(
                plan.base_type,
                p,
                extra_flags=["--tensor-type-file", tt_file.name],
                say_named=f"  quantizing {plan.tier_name} ({plan.base_type}, llama-quantize)",
                say_plain=f"Shrinking it to {plan.tier_name} ...",
            ),
            exporter,
            tensor_types=plan.tensor_overrides,
        )
        return plan.as_dict(), plan, resolved_cpu_moe

    tiers = dynamic_gguf.DYNAMIC_TIERS
    if plan is not None:
        tn = [t.name for t in tiers]
        if plan.tier_name in tn:
            tiers = tiers[tn.index(plan.tier_name) :]
    trial_files: dict[tuple[str, tuple[tuple[str, str], ...]], Path] = {}
    best_key: list[tuple[str, tuple[tuple[str, str], ...]] | None] = [None]
    tidx = [0]

    def _judge_tier(base_type: str, overrides: dict[str, str]) -> float:
        tidx[0] += 1
        tdir = staging / f"kld-trial-{tidx[0]}"
        tdir.mkdir(parents=True, exist_ok=True)
        tt_p = dynamic_gguf.write_tensor_type_file(overrides, tdir / "tensor_types.txt")
        tgguf = tdir / f"trial-{base_type}.gguf"
        say(
            f"  quantizing KLD trial {tidx[0]} ({base_type}, llama-quantize)",
            f"Testing dynamic tier {tidx[0]} ({base_type}) ...",
        )
        _start(
            [
                str(quantize),
                *flags,
                "--tensor-type-file",
                str(tt_p),
                str(base),
                str(tgguf),
                base_type.upper(),
            ],
            log,
            staging,
        )
        doc = judge_export(
            opts.get("judge_run"),
            [tgguf],
            base=unpruned_base,
            speed=False,
            verbose=log is None,
            tools_dir=tools,
            log=log,
            data_file=opts.get("eval_data"),
            calibration_file=opts.get("calibration_data"),
            kv_quant=opts.get("kv_quant"),
            context=ctx,
            cpu_moe=resolved_cpu_moe,
            reference_model=model,
            out_dir=tdir,
        )
        kld_val = float(doc["files"][0]["kld_mean"])
        key = (base_type, tuple(sorted(overrides.items())))
        if kld_val <= max_kld:
            if best_key[0] is not None and best_key[0] != key and best_key[0] in trial_files:
                trial_files.pop(best_key[0]).unlink(missing_ok=True)
            trial_files[key], best_key[0] = tgguf, key
        else:
            tgguf.unlink(missing_ok=True)
        return kld_val

    kld_res = dynamic_gguf.select_by_max_kld(
        base_tensors,
        gguf_meta,
        max_kld=max_kld,
        judge_fn=_judge_tier,
        has_imatrix=matrix is not None,
        tiers=tiers,
    )
    ch = kld_res.selected
    ch_ov = dict(ch.tensor_overrides)
    cached = trial_files.get((ch.base_type, tuple(sorted(ch_ov.items()))))
    chosen_plan = dynamic_gguf.summarize_tier_allocation(
        gguf_meta,
        base_tensors,
        tier_name=ch.tier_name,
        base_type=ch.base_type,
        tensor_overrides=ch_ov,
        target_vram=target_vram,
        context=ctx,
        kv_quant=eff_kv,
        kv_quant_v=kv_qv,
        cpu_moe=cpu_moe,
        system_ram_bytes=host_ram,
        actual_total_bytes=cached.stat().st_size if (cached and cached.is_file()) else None,
        model_filename="model.gguf",
    )
    alloc_dict = {
        **chosen_plan.as_dict(),
        "tensor_overrides": ch_ov,
        "max_kld": max_kld,
        "selected_kld_mean": ch.kld_mean,
        "kld_trials": [
            {
                "tier_name": t.tier_name,
                "base_type": t.base_type,
                "kld_mean": t.kld_mean,
                "estimated_bytes": t.estimated_bytes,
            }
            for t in kld_res.trials
        ],
    }
    tt_win = dynamic_gguf.write_tensor_type_file(ch_ov, staging / "tensor_types.txt")
    publish(
        ch.base_type,
        lambda _s, p, **_: run_quantize(
            ch.base_type, p, extra_flags=["--tensor-type-file", tt_win.name], prebuilt=cached
        ),
        exporter,
        tensor_types=ch_ov,
    )
    return alloc_dict, chosen_plan, chosen_plan.cpu_moe_layers


def _kept(written: Sequence[tuple[str, ExportArtifact, Path]], out: Path) -> str:
    if not written:
        return "nothing was exported: "
    files = ", ".join(Path(a.path).name for _, a, _ in written)
    return f"{files} {'is' if len(written) == 1 else 'are'} written in {out}; the rest are not: "


_GGUF_OPTS = frozenset(
    {
        "converter",
        "calibration",
        "system",
        "judge_run",
        "log",
        "making",
        "target_vram",
        "max_kld",
        "alloc_mode",
        "allocation",
        "context",
        "context_length",
        "kv_quant",
        "kv_quant_v",
        "cpu_moe",
        "calibration_mode",
        "calibration_data",
        "calibration_mix",
        "imatrix_path",
        "eval_data",
        "no_nextn",
        "mtp",
        "no_judge",
        "skip_final_judge",
        "prune_experts",
        "trim_vocab",
        "allow_unverified",
        "allow_custom_runtime",
    }
)


def _setup_gguf_export(
    model: Path, out: Path, types: Sequence[str], opts: dict[str, Any]
) -> tuple[
    dict[str, Any],
    Any,
    Path | None,
    Sequence[str] | None,
    str | Path | None,
    list[str],
    Path,
    Path,
    Path,
    tuple[list[str], str, str],
]:
    from actuator.actuators import _calibration, dynamic_gguf

    eff_ctx = opts.get("context") if opts.get("context") is not None else opts.get("context_length")
    opts["judge_context"] = (
        eff_ctx
        if eff_ctx is not None
        else (
            4096
            if any(opts.get(k) is not None for k in ("target_vram", "max_kld", "allocation"))
            else None
        )
    )
    opts["context"] = 4096 if eff_ctx is None else int(eff_ctx)
    if opts.get("no_nextn") and opts.get("mtp"):
        raise ActuatorRefusal("--no-nextn and --mtp cannot both be set. Nothing was exported.")
    cal_norm = str(opts.get("calibration_mode", "full")).strip().lower()
    opts["cal_norm"] = cal_norm
    if opts.get("max_kld") is not None:
        _validate_max_kld_prereqs(
            float(opts["max_kld"]),
            no_judge=bool(opts.get("no_judge")),
            eval_data=opts.get("eval_data"),
            judge_run=opts.get("judge_run"),
        )
    _calibration.assert_disjoint_files(opts.get("calibration_data"), opts.get("eval_data"))
    if opts.get("calibration_data") is None and opts.get("eval_data") is not None:
        _calibration.assert_disjoint_files(
            _resolve_run_train_rows(opts.get("judge_run")), opts.get("eval_data")
        )
    _refuse_unconvertible(model)
    provided_imat = (
        Path(opts["imatrix_path"]).expanduser() if opts.get("imatrix_path") is not None else None
    )
    if provided_imat is not None and not provided_imat.is_file():
        raise ActuatorRefusal(
            f"Precomputed importance matrix not found at {provided_imat}. Nothing was exported.",
            code="calibration_data_missing",
            facts={"imatrix_path": str(provided_imat)},
        )
    has_imat = bool(
        provided_imat is not None
        or opts.get("calibration") is not None
        or opts.get("calibration_data") is not None
        or cal_norm != "full"
    )
    report, loaded_mask = _validate_gguf_options(
        model, types, has_imatrix=has_imat, opts={**opts, "context_length": opts["context"]}
    )
    for w in report.warnings:
        print(f"  warning: {w.message}", file=sys.stderr)
    eff_cal, masked_src = _prepare_gguf_calibration(model, cal_norm, opts)
    dyn_mode = opts.get("target_vram") is not None or opts.get("max_kld") is not None
    parsed_trim = _parse_trim_vocab_spec(opts.get("trim_vocab"))
    has_struct = any(x is not None for x in (loaded_mask, opts.get("prune_experts"), parsed_trim))
    use_masked = (provided_imat is None) and (cal_norm == "assistant-masked")
    direct, _, need_im = _gguf_tool_needs(
        types,
        dynamic=dyn_mode,
        imatrix=eff_cal is not None,
        masked_imatrix=use_masked,
        has_imatrix_file=provided_imat is not None,
        force_quantize=has_struct,
    )
    if opts.get("converter") is None:
        refuse_dropped_output(model)
    _preflight(
        model,
        out,
        types,
        direct,
        dynamic=bool(dyn_mode or loaded_mask is not None),
        max_kld=opts.get("max_kld") is not None,
    )
    need_ppl = (
        opts.get("max_kld") is not None
        or (
            opts.get("target_vram") is not None
            and opts.get("cpu_moe") in (None, 0)
            and opts.get("kv_quant_v") is None
        )
        or (opts.get("prune_experts") is not None and not opts.get("allow_unverified"))
    )
    tools, quantize, imatrix, conv = gguf_tools(
        types,
        converter=opts.get("converter"),
        imatrix=need_im,
        masked_imatrix=use_masked,
        has_imatrix_file=provided_imat is not None,
        dynamic=dyn_mode,
        verbose=opts.get("log") is None,
        force_quantize=has_struct,
        need_perplexity=need_ppl,
    )
    conv_flags: list[str] = []
    if opts.get("no_nextn") or opts.get("mtp"):
        c_arg = opts.get("converter")
        c_script = (
            Path(c_arg)
            if (c_arg and Path(c_arg).is_file())
            else (Path(conv[0][-1]) if (conv[0] and Path(conv[0][-1]).is_file()) else None)
        )
        if not dynamic_gguf.supports_mtp_flag(model, c_script, tools_dir=tools):
            flag = "--mtp" if opts.get("mtp") else "--no-nextn"
            raise ActuatorRefusal(
                f"{flag} is not supported for {model}. Nothing was exported.",
                facts={"flag": flag, "model": str(model)},
            )
        conv_flags.append("--mtp" if opts.get("mtp") else "--no-nextn")
    opts.update(
        {
            "direct": direct,
            "dyn_mode": dyn_mode,
            "parsed_trim": parsed_trim,
            "use_masked": use_masked,
        }
    )
    return (
        opts,
        loaded_mask,
        provided_imat,
        eff_cal,
        masked_src,
        conv_flags,
        tools,
        quantize,
        imatrix,
        conv,
    )


def gguf(
    model_dir: str | Path, out: str | Path, types: Sequence[str] = (GGUF_DEFAULT,), **options: Any
) -> list[tuple[str, ExportArtifact, Path]]:
    """Export ``model_dir`` to GGUF (uniform, dynamic mixed-precision, MoE-pruned, and/or vocab-trimmed)."""
    bad = sorted(set(options) - _GGUF_OPTS)
    if bad:
        raise TypeError(f"gguf() got unexpected keyword argument(s): {', '.join(bad)}")
    model = Path(model_dir)
    out = Path(out)
    (
        opts,
        loaded_mask,
        provided_imat,
        eff_cal,
        masked_src,
        conv_flags,
        tools,
        quantize,
        imatrix,
        (command, conv_name, needs),
    ) = _setup_gguf_export(model, out, types, dict(options))
    log = opts.get("log")
    system = opts.get("system")
    if opts.get("making") is not None:
        print(opts["making"], flush=True)
    made = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    if log is not None:
        log.write_text("", encoding="utf-8")
    one = bool(opts["dyn_mode"] or loaded_mask is not None or len(types) == 1)
    written: list[tuple[str, ExportArtifact, Path]] = []
    state: dict[str, Any] = {
        "parsed_trim": opts["parsed_trim"],
        "trim_keep_ids": None,
        "trim_texts": None,
        "trim_result": None,
        "allocation_dict": None,
        "prune_experts_info": None,
        "resolved_cpu_moe": opts.get("cpu_moe") if isinstance(opts.get("cpu_moe"), int) else None,
    }

    def say(named: str, plain: str) -> None:
        print(named if log is None else plain, flush=True)

    def publish(
        kind: str,
        fn: Callable[..., None],
        exporter: str,
        *,
        tensor_types: dict[str, str] | None = None,
    ) -> None:
        name = "model.gguf" if one else f"model-{kind}.gguf"
        art = export_gguf(
            model,
            out / name,
            converter=fn,
            tensor_types=tensor_types if tensor_types is not None else {"*": kind},
            converter_name=exporter,
        )
        mf = out / ("Modelfile" if one else f"Modelfile-{kind}")
        mf.write_text(
            f"FROM ./{name}\n" + (f'SYSTEM """{system}"""\n' if system else ""), encoding="utf-8"
        )
        written.append((kind, art, mf))
        if (
            state["parsed_trim"] is not None
            and state["trim_result"] is not None
            and state["trim_keep_ids"] is not None
        ):
            _write_vocab_trim_meta(
                Path(art.path), state["parsed_trim"], state["trim_result"], state["trim_keep_ids"]
            )

    def convert(path: Path, outtype: str) -> None:
        say(f"  converting {model} to GGUF ({conv_name})", "Converting your model to GGUF ...")
        extra = [
            *conv_flags,
            *(
                ["--no-mtp"]
                if opts.get("converter") is None
                and not opts.get("mtp")
                and "--no-mtp" not in conv_flags
                and _needs_no_mtp(model)
                else []
            ),
        ]
        _start([*command, str(model), "--outfile", str(path), "--outtype", outtype, *extra], log)
        _strip_zero_qwen35_output_biases(path)

    try:
        if opts["direct"]:
            publish(GGUF_DIRECT, lambda _s, p, **_: convert(p, GGUF_DIRECT), conv_name)
            return written
        with tempfile.TemporaryDirectory(prefix=".actuator-export-", dir=out) as work:
            staging = Path(work).absolute()
            base = staging / "16-bit.gguf"
            matrix = None
            convert(base, "auto")
            if provided_imat is not None:
                matrix = staging / "imatrix.gguf"
                shutil.copy2(provided_imat, matrix)
            elif opts["use_masked"]:
                from actuator.actuators import _calibration, dynamic_gguf

                matrix = staging / "imatrix.gguf"
                _, bt = dynamic_gguf.inspect_gguf_tensors(base, tools_dir=tools)
                jrun = opts.get("judge_run")
                assert masked_src is not None
                _calibration.write_masked_imatrix(
                    model,
                    masked_src,
                    matrix,
                    gguf_tensor_names={t.name for t in bt},
                    tools_dir=tools,
                    chat=trained_as_chat(jrun, masked_src)
                    if (jrun and (jrun / "receipt.json").is_file())
                    else None,
                )
            elif eff_cal is not None:
                text_f = staging / "calibration.txt"
                matrix = staging / "imatrix.gguf"
                text_f.write_text("\n".join(eff_cal), encoding="utf-8")
                _start(
                    [
                        str(imatrix),
                        "-m",
                        str(base),
                        "-f",
                        text_f.name,
                        "-o",
                        matrix.name,
                        "--chunks",
                        "32",
                        "--parse-special",
                        *(["--nextn"] if opts.get("mtp") else []),
                    ],
                    log,
                    staging,
                )

            unpruned_base = base
            if opts.get("prune_experts") is not None:
                base, matrix, state["prune_experts_info"] = _prune_experts_stage(
                    unpruned_base, matrix, staging, tools, log, say, opts
                )
            exporter = f"{conv_name}; {quantize}" + (
                f" --imatrix ({'assistant-masked' if opts['use_masked'] else imatrix})"
                if matrix
                else ""
            )
            flags = ["--imatrix", matrix.name] if matrix is not None else []
            mask_to_save = None

            def run_quantize(
                kind: str,
                dst: Path,
                *,
                extra_flags: Sequence[str] = (),
                prebuilt: Path | None = None,
                say_named: str | None = None,
                say_plain: str | None = None,
            ) -> None:
                dst_abs = Path(dst).absolute()
                target = (
                    (staging / f"pre-trim-{kind}.gguf")
                    if state["parsed_trim"] is not None
                    else dst_abs
                )
                try:
                    if prebuilt is not None and prebuilt.is_file():
                        shutil.copy2(prebuilt, target)
                    else:
                        if say_named and say_plain:
                            say(say_named, say_plain)
                        _start(
                            [
                                str(quantize),
                                *flags,
                                *extra_flags,
                                str(base),
                                str(target),
                                kind.upper(),
                            ],
                            log,
                            staging,
                        )
                    if state["parsed_trim"] is not None:
                        from actuator.compress import vocab_trim

                        if state["trim_keep_ids"] is None:
                            state["trim_texts"] = _load_trim_texts(
                                model,
                                opts.get("judge_run"),
                                eff_cal,
                                calibration_data=opts.get("calibration_data"),
                                cal_norm=opts["cal_norm"],
                                cal_mix=float(opts.get("calibration_mix", 0.3)),
                            )
                            state["trim_keep_ids"] = vocab_trim.resolve_trim_keep_ids(
                                target, state["parsed_trim"], state["trim_texts"], tools_dir=tools
                            )
                        state["trim_result"] = vocab_trim.trim_gguf_vocab(
                            target,
                            dst_abs,
                            state["trim_keep_ids"],
                            calibration_texts=state["trim_texts"],
                            tools_dir=tools,
                        )
                finally:
                    if state["parsed_trim"] is not None:
                        target.unlink(missing_ok=True)

            if loaded_mask is not None:
                from actuator.actuators import dynamic_gguf

                _verify_loaded_allocation_mask(
                    loaded_mask, base, pruned=opts.get("prune_experts") is not None
                )
                ov = _mask_overrides_for_file(loaded_mask)
                ex = (
                    [
                        "--tensor-type-file",
                        dynamic_gguf.write_tensor_type_file(ov, staging / "tensor_types.txt").name,
                    ]
                    if ov
                    else []
                )
                state["allocation_dict"] = loaded_mask.as_dict()
                publish(
                    loaded_mask.base_quant,
                    lambda _s, p, **_: run_quantize(loaded_mask.base_quant, p, extra_flags=ex),
                    exporter,
                    tensor_types=dict(loaded_mask.tensor_types),
                )
            elif opts["dyn_mode"]:
                dyn_ctx = {
                    "model": model,
                    "base": base,
                    "unpruned_base": unpruned_base,
                    "matrix": matrix,
                    "staging": staging,
                    "tools": tools,
                    "quantize": quantize,
                    "exporter": exporter,
                    "flags": flags,
                    "effective_calibration": eff_cal,
                    "log": log,
                    "say": say,
                }
                state["allocation_dict"], mask_to_save, state["resolved_cpu_moe"] = (
                    _run_dynamic_export(
                        dyn_ctx, opts=opts, publish=publish, run_quantize=run_quantize
                    )
                )
            else:
                for kind in types:
                    publish(
                        kind,
                        lambda _s, p, *, k=kind, **_: run_quantize(
                            k,
                            p,
                            say_named=f"  quantizing to {k} (llama-quantize)",
                            say_plain=f"Shrinking it to {k} ...",
                        ),
                        exporter,
                    )
            if mask_to_save is not None:
                from actuator.actuators import dynamic_gguf

                dynamic_gguf.save_allocation_mask(mask_to_save, out / "allocation-mask.json")
            _judge_gguf_outputs(
                model=model,
                out=out,
                written=written,
                unpruned_base=unpruned_base,
                staging=staging,
                tools=tools,
                log=log,
                opts=opts,
                state=state,
            )
    except ExportRefused as exc:
        if log is not None:
            _show_tail(log)
        raise ActuatorRefusal(
            f"{_kept(written, out)}{exc}" + (" (its output is above)" if log else "")
        ) from exc
    except subprocess.CalledProcessError as exc:
        prog = Path(str(exc.cmd[0])).name
        what = (
            (
                f"llama-quantize exited {exc.returncode} (its output is above). If it says "
                "the type needs an importance matrix, add --imatrix."
            )
            if prog == quantize.name
            else (
                (
                    f"llama-imatrix exited {exc.returncode} (its output is above). It needs "
                    "at least 1,024 tokens of training rows."
                )
                if prog == imatrix.name
                else (
                    f"the converter {conv_name} exited {exc.returncode} (its output is "
                    f"above). {needs}"
                ).rstrip()
            )
        )
        raise ActuatorRefusal(f"{_kept(written, out)}{what}") from exc
    finally:
        if made and not any(out.iterdir()):
            out.rmdir()
    return written
