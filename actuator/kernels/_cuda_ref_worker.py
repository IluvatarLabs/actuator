"""Trusted on-GPU CUDA reference evaluator and tensor comparator.

Spawned strictly AFTER the untrusted candidate worker exits (zero answer keys on
disk). Never compiles or executes untrusted candidate source. Invoked via
``python -P -m actuator.kernels._cuda_ref_worker <job.json>``.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

from actuator.kernels._worker import gen_gpu_tensor, make_proto_channel, norm_dt

_ELEM_BYTES: dict[str, int] = {
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
    "fp64": 8,
    "int8": 1,
    "int4": 1,
    "int32": 4,
    "int64": 8,
}
_INT_DTYPES = frozenset(("int8", "int4", "int32", "int64"))


def _verify_one_case(
    req: dict[str, Any], torch: Any, dev: Any, dt_map: dict[str, Any], ref_fn: Any
) -> dict[str, Any]:
    req_id = req.get("req_id", "")
    cid = req.get("case_id", "")
    specs = req["input_specs"]
    kinds = req.get("input_kinds") or ["float"] * len(specs)
    slot_u = req.get("slot_upper")
    seed = int(req["seed"])
    regime = str(req.get("regime") or "standard")
    n_out = int(req.get("num_outputs", 1))
    out_dts = req.get("output_dtypes") or [req.get("dtype", "fp32")] * n_out
    cand_paths = req["cand_paths"]
    prev_paths = req.get("prev_cand_paths")
    atol = float(req["atol"])
    rtol = float(req["rtol"])

    gpu_in = []
    total_bytes = 0
    for idx, (shp, dt) in enumerate(specs):
        t = gen_gpu_tensor(
            torch,
            dev,
            dt_map,
            shp,
            dt,
            seed + idx * 7919,
            regime,
            kinds[idx] if idx < len(kinds) else "float",
            slot_u,
        )
        gpu_in.append(t)
        total_bytes += int(t.numel()) * _ELEM_BYTES.get(norm_dt(dt), 2)

    with torch.no_grad():
        ref_out = ref_fn(*gpu_in)
    torch.cuda.synchronize()
    if n_out > 1:
        if not isinstance(ref_out, (tuple, list)) or len(ref_out) != n_out:
            raise ValueError(f"reference returned wrong output count for {cid}")
        ref_items = list(ref_out)
    else:
        ref_items = [ref_out]
    for oi, item in enumerate(ref_items):
        total_bytes += int(item.numel()) * _ELEM_BYTES.get(
            norm_dt(out_dts[oi] if oi < len(out_dts) else "fp32"), 2
        )

    c_max_abs = c_max_rel = 0.0
    c_min_margin: float | None = None
    passed = True
    err_cls = ""
    err_msg = "ok"
    for oi, (ref_t, cp) in enumerate(zip(ref_items, cand_paths)):
        cand_t = torch.load(cp, map_location=dev, weights_only=True)
        if list(ref_t.shape) != list(cand_t.shape):
            passed = False
            err_cls = "shape_mismatch"
            err_msg = f"{cid}[{oi}]: expected {tuple(ref_t.shape)}, got {tuple(cand_t.shape)}"
            break
        if prev_paths is not None:
            prev_t = torch.load(prev_paths[oi], map_location=dev, weights_only=True)
            if prev_t.dtype != cand_t.dtype or not bool(torch.equal(prev_t, cand_t)):
                passed = False
                err_cls = "non_deterministic"
                err_msg = f"bitwise mismatch on {cid}"
                break
        ref_f = ref_t.float()
        cand_f = cand_t.float()
        ref_fin = torch.isfinite(ref_f)
        cand_fin = torch.isfinite(cand_f)
        if bool((ref_fin & ~cand_fin).any().item()):
            passed = False
            err_cls = "non_finite_output"
            err_msg = f"{cid}[{oi}]: NaN/Inf where reference is finite"
            break
        if bool((torch.isnan(ref_f) != torch.isnan(cand_f)).any().item()) or bool(
            (torch.isinf(ref_f) & (~torch.isinf(cand_f) | ((ref_f > 0) != (cand_f > 0))))
            .any()
            .item()
        ):
            passed = False
            err_cls = "non_finite_mismatch"
            err_msg = f"{cid}[{oi}]: non-finite pattern mismatch"
            break

        out_dt = norm_dt(out_dts[oi] if oi < len(out_dts) else "fp32")
        is_int = out_dt in _INT_DTYPES
        o_atol, o_rtol = (0.0, 0.0) if is_int else (atol, rtol)
        if bool(ref_fin.any().item()):
            rf = ref_f[ref_fin]
            cf = cand_f[ref_fin]
            mag = rf.abs()
            abs_err = (cf - rf).abs()
            m_abs = float(abs_err.max().item())
            m_rel = float((abs_err / torch.clamp_min(mag, 1e-12)).max().item())
            max_mag = float(mag.max().item())
            c_max_abs = max(c_max_abs, m_abs) if math.isfinite(m_abs) else c_max_abs
            c_max_rel = max(c_max_rel, m_rel) if math.isfinite(m_rel) else c_max_rel
            eff_tol = o_atol + o_rtol * max_mag
            margin = (max_mag / eff_tol) if (eff_tol > 0.0 and max_mag > 0.0) else None
            if margin is not None:
                c_min_margin = margin if c_min_margin is None else min(c_min_margin, margin)
            if bool((abs_err > (o_atol + o_rtol * mag)).any().item()):
                passed = False
                err_cls = "numerical_mismatch"
                err_msg = f"{cid}[{oi}]: max_abs={m_abs:.6g} > atol={o_atol}, rtol={o_rtol}"
                break
            if (
                regime not in ("all_zeros", "near_zero")
                and not is_int
                and max_mag > 0.0
                and margin is not None
                and margin < 1.0
            ):
                passed = False
                err_cls = "insufficient_signal_margin"
                err_msg = f"{cid}[{oi}]: margin {margin:.4f}x < 1.0x"
                break

    return {
        "event": "verify_done",
        "ok": True,
        "req_id": req_id,
        "case_id": cid,
        "passed": passed,
        "max_abs_err": c_max_abs,
        "max_rel_err": c_max_rel,
        "signal_margin": c_min_margin,
        "error_class": err_cls,
        "error_message": err_msg,
        "bytes_touched": total_bytes,
    }


def run_trusted_cuda() -> None:
    send, exit_now = make_proto_channel()
    job_path = sys.argv[1]
    with open(job_path, encoding="utf-8") as fh:
        job = json.loads(fh.read())
    try:
        os.unlink(job_path)
    except OSError:
        pass

    try:
        import torch  # noqa: PLC0415
    except Exception as exc:
        send(
            {
                "event": "ready",
                "ok": False,
                "device": "cpu",
                "error_class": "cuda_unavailable",
                "error_message": f"{type(exc).__name__}: {exc}",
            }
        )
        exit_now(0)
    if not bool(torch.cuda.is_available()):
        send(
            {
                "event": "ready",
                "ok": False,
                "device": "cpu",
                "error_class": "cuda_unavailable",
                "error_message": "torch.cuda.is_available() is False",
            }
        )
        exit_now(0)

    dev_lbl = f"cuda:{int(torch.cuda.current_device())}"
    dev = torch.device(dev_lbl)
    dt_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
        "fp64": torch.float64,
        "int8": torch.int8,
        "int4": torch.int8,
        "int32": torch.int32,
        "int64": torch.int64,
    }
    ref_src = str(job.get("reference_source") or "")
    entry = str(job.get("entrypoint") or "run_kernel")
    if not ref_src.strip():
        send(
            {
                "event": "ready",
                "ok": False,
                "device": dev_lbl,
                "error_class": "missing_reference_source",
                "error_message": "cuda_torch requires reference_source",
            }
        )
        exit_now(0)
    ref_ns: dict[str, Any] = {"__name__": "__actuator_trusted_ref__"}
    try:
        exec(compile(ref_src, "<trusted_reference>", "exec"), ref_ns, ref_ns)
        ref_fn = ref_ns.get(entry)
        if not callable(ref_fn):
            raise ValueError(f"reference_source missing callable {entry!r}")
    except Exception as exc:
        send(
            {
                "event": "ready",
                "ok": False,
                "device": dev_lbl,
                "error_class": "reference_error",
                "error_message": f"{type(exc).__name__}: {exc}",
            }
        )
        exit_now(0)

    send({"event": "ready", "ok": True, "device": dev_lbl})
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd == "verify_case":
            try:
                send(_verify_one_case(req, torch, dev, dt_map, ref_fn))
            except Exception as exc:
                send(
                    {
                        "event": "verify_done",
                        "ok": False,
                        "req_id": req.get("req_id", ""),
                        "case_id": req.get("case_id", ""),
                        "passed": False,
                        "error_class": "verify_error",
                        "error_message": f"{req.get('case_id', '')}: {type(exc).__name__}: {exc}",
                    }
                )
    exit_now(0)


if __name__ == "__main__":
    run_trusted_cuda()
