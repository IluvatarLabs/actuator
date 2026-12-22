"""Dynamic mixed-precision GGUF allocation planning, KLD probing, and final output judging."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.actuators import _quantize_gguf_prep as _prep, _quantize_source as _qs
from actuator.actuators.export import ExportArtifact
from actuator.errors import ActuatorRefusal

_IMATRIX_CHARS = 32 * 512 * 6
_PROBE_CHARS = (_prep.PROBE_CHUNKS + 1) * 512 * 6


def _verify_loaded_allocation_mask(loaded_mask: Any, base: Path, *, pruned: bool) -> None:
    from actuator.actuators import dynamic_gguf

    base_inv = dynamic_gguf.read_gguf_inventory(base, compute_sha256=False)
    base_layout = dynamic_gguf.layout_sha256(base_inv)
    if (
        not pruned
        and getattr(loaded_mask, "layout_sha256", None)
        and base_layout != loaded_mask.layout_sha256
    ):
        raise ActuatorRefusal(
            (
                f"Allocation mask was built for model layout {loaded_mask.layout_sha256}, "
                f"which does not match this checkpoint ({base_layout})."
            ),
            code="allocation_source_mismatch",
            facts={
                "expected_layout_sha256": base_layout,
                "mask_layout_sha256": loaded_mask.layout_sha256,
            },
        )
    inv_names = {t.name for t in base_inv.tensors}
    missing = sorted(n for n in loaded_mask.tensor_type_overrides if n not in inv_names)
    if missing:
        raise ActuatorRefusal(
            (
                "Allocation mask overrides tensor(s) not present in this model: "
                f"{', '.join(missing[:5])}."
            ),
            code="allocation_source_mismatch",
            facts={"missing_tensors": missing},
        )


def _mask_overrides_for_file(mask: Any) -> dict[str, str]:
    from actuator.actuators import dynamic_gguf

    uniform_base = mask.base_quant.strip().lower() in dynamic_gguf._UNIFORM_BASE_QUANTS
    base_c = dynamic_gguf.canonical_tensor_type(mask.base_quant)
    overrides = {
        n: dynamic_gguf.canonical_tensor_type(q)
        for n, q in mask.tensor_type_overrides.items()
        if (not uniform_base) or dynamic_gguf.canonical_tensor_type(q) != base_c
    }
    if not uniform_base:
        for n, q in mask.tensor_types.items():
            if n not in overrides:
                c = dynamic_gguf.canonical_tensor_type(q)
                if (c not in ("f32", "f16", "bf16")) and (
                    dynamic_gguf.classify_tensor_role(n, 0) != "norm_or_fixed"
                ):
                    overrides[n] = c
    return overrides


def _probe_group_map(inventory: Any, *, max_depth_bands: int = 4) -> dict[str, list[str]]:
    from actuator.actuators import dynamic_gguf

    layer_re = re.compile(r"^blk\.(\d+)\.")
    n_layers = max(1, int(inventory.n_layers or 1))
    bands = max(1, min(int(max_depth_bands), n_layers))
    groups: dict[str, list[str]] = {}
    for t in inventory.tensors:
        role = (
            "norm_or_fixed"
            if len(t.dims) <= 1
            else dynamic_gguf.classify_tensor_role(t.name, inventory.n_layers)
        )
        if role == "norm_or_fixed":
            continue
        m = layer_re.match(t.name)
        gid = (
            f"band{min(bands - 1, (int(m.group(1)) * bands) // n_layers)}.{role}"
            if (m and role not in ("edge_layer", "moe_router", "shared_expert"))
            else role
        )
        groups.setdefault(gid, []).append(t.name)
    return groups


def _measure_plan_kld(
    plan: Any,
    *,
    base: Path,
    quantize: Path,
    perplexity: Path,
    logits_file: Path,
    matrix: Path | None,
    staging: Path,
    log: Path | None,
) -> float:
    from actuator.actuators import dynamic_gguf

    probe = staging / "kld-probe.gguf"
    tt_path = staging / "kld-probe-types.txt"
    flags = ["--imatrix", matrix.name] if matrix is not None else []
    overrides = _mask_overrides_for_file(plan)
    extra = ["--tensor-type-file", tt_path.name] if overrides else []
    if overrides:
        dynamic_gguf.write_tensor_type_file(overrides, tt_path)
    try:
        _prep._start(
            [str(quantize), *flags, *extra, str(base), str(probe), plan.base_quant.upper()],
            log,
            staging,
        )
        done = subprocess.run(
            [
                str(perplexity),
                "-m",
                str(probe),
                "--kl-divergence-base",
                str(logits_file),
                "--kl-divergence",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            cwd=staging,
        )
        if (
            done.returncode != 0
            or (m := re.search(r"Mean\s+KLD:\s*(-?[\d.]+)", f"{done.stdout}\n{done.stderr}"))
            is None
        ):
            raise ActuatorRefusal(
                (
                    "llama-perplexity failed while scoring candidate dynamic allocation "
                    f"(exit {done.returncode})."
                )
            )
        return float(m.group(1))
    finally:
        probe.unlink(missing_ok=True)
        tt_path.unlink(missing_ok=True)


def _probe_text(staging: Path, prepared_calibration: Sequence[str] | None) -> Path:
    from actuator.actuators import _calibration

    texts = [str(t) for t in (prepared_calibration or ()) if str(t).strip()]
    path = staging / "probe.txt"
    seen = 0
    start = len(texts)
    for idx, text in enumerate(texts):
        seen += len(text) + 1
        if seen > _IMATRIX_CHARS:
            start = idx + 1
            break
    unseen = texts[start:]
    if sum(len(t) + 1 for t in unseen) >= _PROBE_CHARS:
        path.write_text("\n".join(unseen), encoding="utf-8")
    elif texts:
        path.write_text("\n".join(texts), encoding="utf-8")
    else:
        path.write_text(
            "\n\n".join(list(_calibration.DEFAULT_GENERAL_CALIBRATION_TEXTS) * 6) + "\n",
            encoding="utf-8",
        )
    return path


def _dynamic_plan(
    *,
    base: Path,
    matrix: Path | None,
    staging: Path,
    tools: Path,
    quantize: Path,
    opts: Mapping[str, Any],
    log: Path | None,
    say: Callable[[str, str], None],
) -> Any:
    from actuator.actuators import dynamic_gguf

    inv = dynamic_gguf.read_gguf_inventory(base, compute_sha256=True)
    imat_stats = dynamic_gguf.read_imatrix_importance(matrix) if matrix is not None else None
    perplexity_bin = tools / "bin" / f"llama-perplexity{'.exe' if os.name == 'nt' else ''}"
    if not perplexity_bin.is_file():
        install, remedies = _qs._installer()
        raise ActuatorRefusal(
            (
                "nothing was exported: a mixed-precision GGUF is measured against the 16-bit "
                f"model with llama-perplexity (looked for {perplexity_bin}). {install}."
            ),
            code="export_tools_missing",
            facts=_qs.tools_facts("llama-perplexity", perplexity_bin),
            remedies=remedies,
        )
    presets = (
        *dynamic_gguf.PRESET_ANCHORS,
        *(dynamic_gguf.IMATRIX_PRESET_ANCHORS if matrix is not None else ()),
    )
    say(
        f"  listing llama.cpp's own mixtures ({len(presets)} types)",
        "Reading llama.cpp's own quantization mixtures ...",
    )
    preset_maps = dynamic_gguf.preset_type_maps(
        base, presets, quantize_bin=quantize, imatrix_path=matrix, cwd=staging, inventory=inv
    )
    probe_cal = _probe_text(staging, opts.get("prepared_calibration"))
    logits_file = staging / "probe.kld"
    _prep._start(
        [
            str(perplexity_bin),
            "-m",
            str(base),
            "-f",
            str(probe_cal),
            "-c",
            "512",
            "--chunks",
            str(_prep.PROBE_CHUNKS),
            "--kl-divergence-base",
            str(logits_file),
        ],
        log,
        staging,
    )
    target_vram = opts["target_vram"]
    target_b = dynamic_gguf.parse_byte_size(target_vram)
    common = {
        "context_length": int(opts["context_length"]),
        "kv_quant": str(opts["kv_quant"]).lower(),
        "calibration_mode": str(opts["calibration_mode"]).lower(),
        "runtime_overhead_bytes": dynamic_gguf.estimate_runtime_reserve_bytes(target_b),
    }
    if str(opts.get("alloc_mode", "imatrix")).strip().lower() == "kl-surrogate":
        groups = _probe_group_map(inv)
        solo_kl = dynamic_gguf.measure_solo_group_kls(
            inv,
            groups,
            ("q4_k_m", "q3_k_m", "q2_k"),
            base_gguf=base,
            calibration_file=probe_cal,
            imatrix_path=matrix,
            tools_dir=tools,
            chunks=_prep.PROBE_CHUNKS,
            work_dir=staging,
        )
        candidate = dynamic_gguf.allocate_kl_surrogate(
            inv,
            solo_kl,
            target_vram=target_vram,
            preset_maps=preset_maps,
            tensor_groups=groups,
            imatrix=imat_stats,
            **common,
        )
    else:
        candidate = dynamic_gguf.allocate_imatrix(
            inv, imat_stats, target_vram=target_vram, preset_maps=preset_maps, **common
        )
    anchored = dynamic_gguf.anchor_plan(
        inv,
        target_vram=target_vram,
        preset_maps=preset_maps,
        imatrix=imat_stats,
        alloc_mode=candidate.alloc_mode,
        **common,
    )
    if anchored is None or candidate.tensor_types == anchored[1].tensor_types:
        candidate.selection = {
            "anchor": anchored[0] if anchored else None,
            "chosen": "dynamic",
            "candidates": [],
        }
        return candidate
    preset, anchor = anchored
    d_kld = _measure_plan_kld(
        candidate,
        base=base,
        quantize=quantize,
        perplexity=perplexity_bin,
        logits_file=logits_file,
        matrix=matrix,
        staging=staging,
        log=log,
    )
    a_kld = _measure_plan_kld(
        anchor,
        base=base,
        quantize=quantize,
        perplexity=perplexity_bin,
        logits_file=logits_file,
        matrix=matrix,
        staging=staging,
        log=log,
    )
    chosen, label, kld = (candidate, "dynamic", d_kld) if d_kld < a_kld else (anchor, preset, a_kld)
    chosen.measured_kld = kld
    chosen.selection = {
        "anchor": preset,
        "probe": {
            "text": "calibration" if opts.get("prepared_calibration") else "general",
            "context": 512,
            "chunks": _prep.PROBE_CHUNKS,
        },
        "candidates": [
            {
                "label": "dynamic",
                "estimated_file_bytes": int(candidate.estimated_file_bytes),
                "probe_kld": d_kld,
            },
            {
                "label": preset,
                "estimated_file_bytes": int(anchor.estimated_file_bytes),
                "probe_kld": a_kld,
            },
        ],
        "chosen": label,
    }
    return chosen


def _judge_gguf_outputs(
    *,
    model: Path,
    out: Path,
    written: Sequence[tuple[str, ExportArtifact, Path]],
    unpruned_base: Path,
    staging: Path,
    tools: Path,
    log: Path | None,
    opts: Mapping[str, Any],
    state: Mapping[str, Any],
) -> None:
    from actuator.eval.quantized import judge_export

    judged = [Path(a.path) for kind, a, _ in written if kind not in _prep.GGUF_UNQUANTIZED]
    jrun = opts.get("judge_run")
    eff_run = jrun if (jrun is not None and (Path(jrun) / "receipt.json").is_file()) else None
    if (
        opts.get("skip_final_judge")
        or opts.get("no_judge")
        or not judged
        or (eff_run is None and opts.get("eval_data") is None)
    ):
        return
    judge_base = unpruned_base
    vocab_info = None
    parsed_trim = state.get("parsed_trim")
    if parsed_trim is not None:
        keep_ids = state.get("trim_keep_ids")
        if keep_ids is not None:
            from actuator.compress import vocab_trim

            trimmed_base = staging / "16-bit-trimmed.gguf"
            base_res = vocab_trim.trim_gguf_vocab(
                unpruned_base,
                trimmed_base,
                keep_ids,
                calibration_texts=state.get("trim_texts"),
                tools_dir=tools,
            )
            judge_base = trimmed_base
            sres = state.get("trim_result") or base_res
            orig_v = int(sres.original_vocab_size)
            new_v = int(sres.new_vocab_size)
            vocab_info = {
                "spec": parsed_trim,
                "original_vocab_size": orig_v,
                "trimmed_vocab_size": new_v,
                "tokens_dropped": orig_v - new_v,
                "tokens_dropped_fraction": round((orig_v - new_v) / max(orig_v, 1), 6),
                "merges_before": int(sres.merges_before),
                "merges_after": int(sres.merges_after),
                "tensors_trimmed": list(sres.tensors_trimmed),
                "parity_gate": sres.parity_gate,
                "tokenizer_family": sres.tokenizer_family,
            }
    extra: dict[str, Any] = {}
    for k, v in (
        ("allocation", state.get("allocation_dict")),
        ("kv_quant", opts.get("kv_quant")),
        ("context", opts.get("judge_context")),
        ("cpu_moe", state.get("resolved_cpu_moe")),
        ("data_file", opts.get("eval_data")),
        ("calibration_file", opts.get("calibration_data")),
        ("prune_experts", state.get("prune_experts_info")),
    ):
        if v is not None:
            extra[k] = v
    if eff_run is None:
        extra["reference_model"] = model
    if vocab_info is not None:
        extra.update(
            {
                "vocab_trim": vocab_info,
                "untrimmed_base": unpruned_base,
                "kept_token_ids": state.get("trim_keep_ids"),
            }
        )
    try:
        judge_export(
            eff_run, judged, base=judge_base, verbose=log is None, tools_dir=tools, log=log, **extra
        )
    except ActuatorRefusal as exc:
        if opts.get("eval_data") is not None:
            names = ", ".join(Path(a.path).name for _, a, _ in written)
            why = str(exc)
            raise ActuatorRefusal(
                (
                    f"{names} {'is' if len(written) == 1 else 'are'} written in {out}, but "
                    f"{why[:1].lower()}{why[1:]}"
                ),
                code=exc.code,
                facts={**exc.facts, "written": [str(a.path) for _, a, _ in written]},
                remedies=exc.remedies,
            ) from exc
        print(f"{'  ' if log is None else ''}{exc}", file=sys.stderr)
