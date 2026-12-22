"""Isolated child worker module for MLX/Metal kernel verification.

Invoked via ``python -P -m actuator.kernels._mlx_worker <job.json>``. Pure
stdlib at import time (lazy ``mlx.core``).
"""

from __future__ import annotations

import ast
import builtins as _builtins_mod
import importlib
import json
import struct
import sys
import time
from typing import Any

from actuator.kernels._worker import make_proto_channel, mix64_seed, norm_dt

_MXAR_MAGIC = b"MXAR"
_ITEMSIZE = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 1, "int32": 4, "int64": 8}


def generate_mlx_tensor(
    mx: Any,
    shape: Any,
    dtype_tag: str,
    seed_v: int,
    regime: str = "standard",
    kind: str = "float",
    slot_upper: int | None = None,
) -> Any:
    """Deterministically generate one typed MLX array on Metal from ``seed_v``."""
    dmap = {
        "fp16": mx.float16,
        "bf16": mx.bfloat16,
        "fp32": mx.float32,
        "int8": mx.int8,
        "int4": mx.int8,
        "int32": mx.int32,
        "int64": mx.int64,
    }
    dims = tuple(int(d) for d in shape)
    numel = 1
    for d in dims:
        numel *= d
    dt = norm_dt(dtype_tag)
    key = mx.random.key(int(seed_v) & 0x7FFFFFFF)
    mx_dt = dmap.get(dt, mx.float32)
    if kind == "slot_indices":
        return (
            mx.random.permutation(max(numel, int(slot_upper or numel)), key=key)[:numel]
            .reshape(dims)
            .astype(mx_dt)
        )
    if regime == "all_zeros":
        return mx.zeros(dims, dtype=mx_dt)
    if regime == "all_same":
        return mx.full(
            dims,
            (17 if dt == "int8" else 3)
            if dt in ("int8", "int4")
            else (0.05 if kind == "positive_scale" else 0.42),
            dtype=mx.int8 if dt in ("int8", "int4") else mx_dt,
        )
    base = mx.random.uniform(low=-1.0, high=1.0, shape=dims, dtype=mx.float32, key=key)
    if regime == "near_max":
        base = base * 512.0
    elif regime == "near_zero":
        base = base * 1e-3
    elif regime == "mixed_scale":
        idx = mx.arange(numel, dtype=mx.int32)
        base = base * mx.where((idx % 4) == 0, 128.0, mx.where((idx % 4) == 1, 1e-2, 1.0)).astype(
            mx.float32
        ).reshape(dims)
    else:
        base = base * 2.0
    if kind == "positive_scale":
        return (mx.abs(base) * 0.05 + 0.01).astype(mx_dt)
    if dt in ("int8", "int4"):
        lo, hi, sc = (-127.0, 127.0, 32.0) if dt == "int8" else (-8.0, 7.0, 3.5)
        return mx.clip(mx.round(base * sc), lo, hi).astype(mx.int8)
    return base.astype(mx_dt)


def generate_mlx_inputs(
    mx: Any, specs: Any, kinds: Any, slot_upper: int | None, regime: str, seed_v: int
) -> tuple[Any, ...]:
    """Generate and materialize a full input tuple for one MLX test case."""
    tensors = [
        generate_mlx_tensor(
            mx,
            shp,
            dt,
            mix64_seed(seed_v, i + 1),
            regime,
            kinds[i] if i < len(kinds) else "float",
            slot_upper,
        )
        for i, (shp, dt) in enumerate(specs)
    ]
    mx.eval(*tensors)
    return tuple(tensors)


def _check_mod(
    mod_name: str, allowed: frozenset[str], subroots: frozenset[str], prefixes: tuple[str, ...]
) -> str | None:
    mod = str(mod_name or "").strip()
    if not mod:
        return "empty import target"
    if any(mod == p or mod.startswith(p + ".") for p in prefixes):
        return f"forbidden MLX kernel module {mod!r}"
    parts = mod.split(".")
    if parts[0] == "mlx":
        return (
            f"disallowed MLX submodule {mod!r}"
            if (len(parts) >= 2 and f"{parts[0]}.{parts[1]}" not in subroots)
            else None
        )
    return None if parts[0] in allowed else f"disallowed kernel import {mod!r}"


def _load_sandboxed(job: dict[str, Any]) -> tuple[bool, Any, int, str, str]:
    src = str(job["source"])
    entry = str(job.get("entrypoint") or "run_kernel")
    allowed = frozenset(job["allowed_roots"])
    subroots = frozenset(job["mlx_safe_subroots"])
    prefixes = tuple(job["forbidden_prefixes"])
    forbidden = frozenset(job["forbidden_names"])
    try:
        tree = ast.parse(src, "<mlx_kernel_module>")
    except SyntaxError as exc:
        return False, None, 0, "compile_error", f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname and a.asname in forbidden:
                    return (
                        False,
                        None,
                        0,
                        "forbidden_kernel_construct",
                        f"forbidden import alias {a.asname!r}",
                    )
                err = _check_mod(a.name, allowed, subroots, prefixes)
                if err:
                    return False, None, 0, "forbidden_kernel_construct", err
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return (
                    False,
                    None,
                    0,
                    "forbidden_kernel_construct",
                    "relative imports are forbidden",
                )
            base = node.module or ""
            if base == "__future__":
                if any(a.name != "annotations" for a in node.names):
                    return (
                        False,
                        None,
                        0,
                        "forbidden_kernel_construct",
                        "only annotations future import allowed",
                    )
                continue
            err = _check_mod(base, allowed, subroots, prefixes)
            if err:
                return False, None, 0, "forbidden_kernel_construct", err
            for a in node.names:
                if (
                    (a.name == "*" and base.split(".", 1)[0] in ("mlx", "torch"))
                    or a.name in forbidden
                    or (a.asname and a.asname in forbidden)
                ):
                    return (
                        False,
                        None,
                        0,
                        "forbidden_kernel_construct",
                        f"forbidden imported name {a.name!r}",
                    )
                sub = _check_mod(
                    f"{base}.{a.name}" if base else a.name, allowed, subroots, prefixes
                )
                if sub:
                    return False, None, 0, "forbidden_kernel_construct", sub
        elif isinstance(node, ast.Name) and node.id in forbidden:
            return False, None, 0, "forbidden_kernel_construct", f"forbidden identifier {node.id!r}"
        elif isinstance(node, ast.Attribute) and node.attr in forbidden:
            return (
                False,
                None,
                0,
                "forbidden_kernel_construct",
                f"forbidden attribute {node.attr!r}",
            )

    real_imp = _builtins_mod.__import__

    def _safe_imp(
        name: str, globs: Any = None, locs: Any = None, fromlist: Any = (), level: int = 0
    ) -> Any:
        if level and level > 0:
            raise ImportError("relative imports are forbidden")
        ms = str(name or "")
        if ms == "__future__":
            if fromlist and all(str(x) == "annotations" for x in fromlist):
                return real_imp(name, globs, locs, fromlist, level)
            raise ImportError("only annotations future import allowed")
        err = _check_mod(ms, allowed, subroots, prefixes)
        if err:
            raise ImportError(err)
        for it in fromlist or ():
            s = str(it)
            if (s == "*" and ms.split(".", 1)[0] in ("mlx", "torch")) or s in forbidden:
                raise ImportError(f"forbidden imported name {s!r}")
            sub = _check_mod(f"{ms}.{s}", allowed, subroots, prefixes)
            if sub:
                raise ImportError(sub)
        return real_imp(name, globs, locs, fromlist, level)

    sb = {
        **{
            k: getattr(_builtins_mod, k)
            for k in job["safe_builtin_names"]
            if hasattr(_builtins_mod, k)
        },
        "__build_class__": _builtins_mod.__build_class__,
        "__import__": _safe_imp,
    }
    ns: dict[str, Any] = {"__builtins__": sb, "__name__": "__mlx_kernel__"}
    try:
        exec(compile(src, "<mlx_kernel_module>", "exec"), ns, ns)
    except SyntaxError as exc:
        return False, None, 0, "compile_error", f"SyntaxError: {exc}"
    except Exception as exc:
        return False, None, 0, "load_error", f"{type(exc).__name__}: {exc}"
    fn = ns.get(entry)
    rep = ns.get("REPLACED_COUNT", 0)
    if not callable(fn):
        return False, None, 0, "load_error", f"missing callable entrypoint {entry!r}"
    if isinstance(rep, bool) or not isinstance(rep, int):
        return False, None, 0, "load_error", f"REPLACED_COUNT must be int, got {rep!r}"
    return True, fn, int(rep), "", ""


def _unpack(p: dict[str, Any], raw: Any, n_out: int) -> tuple[Any, ...]:
    ac = p["array_cls"]
    if n_out == 1:
        if type(raw) is not ac:
            raise TypeError(f"expected mlx.core.array, got {type(raw).__name__!r}")
        return (raw,)
    if type(raw) not in (tuple, list) or len(raw) != n_out or any(type(x) is not ac for x in raw):
        raise TypeError(f"expected {n_out} mlx.core.array outputs")
    return tuple(raw)


def _write_mxar(p: dict[str, Any], path: str, arr: Any) -> list[int]:
    dt_tag = p["dt_to_tag"].get(arr.dtype)
    if dt_tag is None:
        arr = arr.astype(p["float32"])
        dt_tag = "fp32"
    shape = tuple(int(d) for d in arr.shape)
    raw = b""
    if arr.size:
        u8 = p["reshape"](arr, (-1,)).view(p["uint8"])
        p["eval"](u8)
        raw = bytes(memoryview(u8))
    dt_b = dt_tag.encode("utf-8")
    hdr = (
        _MXAR_MAGIC
        + struct.pack("<H", len(dt_b))
        + dt_b
        + struct.pack("<H", len(shape))
        + (struct.pack(f"<{len(shape)}q", *shape) if shape else b"")
        + struct.pack("<Q", len(raw))
    )
    with open(path, "wb") as fh:
        fh.write(hdr)
        if raw:
            fh.write(raw)
    return list(shape)


def _dispatch(
    req: dict[str, Any], fn: Any, knobs: dict[str, Any], p: dict[str, Any], st: dict[str, Any]
) -> dict[str, Any]:
    cmd = req.get("cmd")
    req_id = req.get("req_id", "")
    mx = p["mx"]
    set_dev = p["set_dev"]
    gpu = p["gpu"]
    mx_eval = p["eval"]
    if cmd == "run_stage_case":
        specs = req["input_specs"]
        kinds = req.get("input_kinds") or ["float"] * len(req["input_specs"])
        slot_u = req.get("slot_upper")
        reg = str(req.get("regime") or "standard")
        n_out = max(1, int(req.get("num_outputs", 1)))
        shps = []
        for ri, rs in enumerate(int(s) for s in req["seeds"]):
            set_dev(gpu)
            outs = _unpack(
                p, fn(*generate_mlx_inputs(mx, specs, kinds, slot_u, reg, rs), **knobs), n_out
            )
            mx_eval(*outs)
            shps.append(
                [_write_mxar(p, req["output_paths"][ri][oi], a) for oi, a in enumerate(outs)]
            )
        return {"event": "stage_done", "ok": True, "req_id": req_id, "shapes": shps}
    if cmd == "warmup_probe":
        specs = req["input_specs"]
        kinds = req.get("input_kinds") or ["float"] * len(req["input_specs"])
        slot_u = req.get("slot_upper")
        reg = str(req.get("regime") or "standard")
        ws = int(req["warmup_seed"])
        nr = max(1, int(req.get("n_reps", 4)))
        n_out = max(1, int(req.get("num_outputs", 1)))
        set_dev(gpu)
        for wi in range(3):
            mx_eval(
                *_unpack(
                    p,
                    fn(
                        *generate_mlx_inputs(mx, specs, kinds, slot_u, reg, mix64_seed(ws, wi + 1)),
                        **knobs,
                    ),
                    n_out,
                )
            )
        samples = []
        for pi in range(3):
            inps = [
                generate_mlx_inputs(
                    mx, specs, kinds, slot_u, reg, mix64_seed(ws, 50 + pi * 1009 + i)
                )
                for i in range(nr)
            ]
            t0 = p["perf_ns"]()
            outs = [_unpack(p, fn(*inp, **knobs), n_out) for inp in inps]
            mx_eval(*[a for tup in outs for a in tup])
            samples.append((p["perf_ns"]() - t0) / 1000.0)
        return {
            "event": "probe_done",
            "ok": True,
            "req_id": req_id,
            "fast_cycle_us": max(1.0, min(samples)),
        }
    if cmd == "prepare_timed":
        specs = req["input_specs"]
        kinds = req.get("input_kinds") or ["float"] * len(req["input_specs"])
        slot_u = req.get("slot_upper")
        reg = str(req.get("regime") or "standard")
        seed = int(req["seed"])
        ws = int(req["warmup_seed"])
        nr = max(1, int(req.get("n_reps", 4)))
        n_out = max(1, int(req.get("num_outputs", 1)))
        set_dev(gpu)
        mx_eval(
            *_unpack(p, fn(*generate_mlx_inputs(mx, specs, kinds, slot_u, reg, ws), **knobs), n_out)
        )
        rep_b = sum(eval_numel(shp) * _ITEMSIZE.get(norm_dt(dt), 4) for shp, dt in specs)
        kc = max(
            1,
            min(
                max(1, int(req.get("k_cycles", 1))), max(1, st["pool_limit"] // max(1, rep_b * nr))
            ),
        )
        chk = int(req.get("check_cycle", 0)) % kc
        chk_in = [
            generate_mlx_inputs(mx, specs, kinds, slot_u, reg, mix64_seed(seed, r))
            for r in range(nr)
        ]
        st.update(
            cycles=[
                chk_in
                if c == chk
                else [
                    generate_mlx_inputs(
                        mx, specs, kinds, slot_u, reg, mix64_seed(seed, (c + 1) * 10007 + r)
                    )
                    for r in range(nr)
                ]
                for c in range(kc)
            ],
            check_cycle=chk,
            num_outputs=n_out,
            n_reps=nr,
            k_cycles=kc,
            saved=None,
        )
        return {
            "event": "prepared",
            "ok": True,
            "req_id": req_id,
            "k_cycles": kc,
            "fresh_inputs_per_cycle": True,
        }
    if cmd == "exec_timed":
        if st["cycles"] is None:
            raise ValueError("exec_timed called without prepare_timed")
        cycles = st["cycles"]
        chk = st["check_cycle"]
        n_out = st["num_outputs"]
        kc = st["k_cycles"]
        nr = st["n_reps"]
        save_o = bool(req.get("save_outputs", True))
        st["cycles"] = None
        set_dev(gpu)
        saved_l = None
        t0 = p["perf_ns"]()
        for c in range(kc):
            co = [_unpack(p, fn(*inp, **knobs), n_out) for inp in cycles[c]]
            mx_eval(*[a for tup in co for a in tup])
            if save_o and c == chk:
                saved_l = co
        tot_us = (p["perf_ns"]() - t0) / 1000.0
        st["saved"] = saved_l
        calls = kc * nr
        return {
            "event": "timed_done",
            "ok": True,
            "req_id": req_id,
            "total_bracket_us": tot_us,
            "mean_call_us": tot_us / float(calls),
            "k_cycles": kc,
            "total_calls": calls,
        }
    if cmd == "dump_timed":
        if st["saved"] is None:
            raise ValueError("dump_timed called with no saved outputs")
        shps = [
            [_write_mxar(p, req["output_paths"][r][oi], a) for oi, a in enumerate(outs)]
            for r, outs in enumerate(st["saved"])
        ]
        st["saved"] = None
        return {"event": "dump_done", "ok": True, "req_id": req_id, "shapes": shps}
    raise ValueError(f"unknown MLX worker command {cmd!r}")


def eval_numel(shp: Any) -> int:
    n = 1
    for d in shp:
        n *= int(d)
    return n


def run_worker() -> None:
    send, exit_now = make_proto_channel()
    if len(sys.argv) < 2:
        send(
            {
                "event": "ready",
                "compiled": False,
                "error_class": "internal_error",
                "error_message": "missing job path",
            }
        )
        exit_now(1)
    with open(sys.argv[1], encoding="utf-8") as fh:
        job = json.loads(fh.read())
    try:
        mx = importlib.import_module("mlx.core")
        if not bool(getattr(getattr(mx, "metal", None), "is_available", lambda: False)()):
            raise RuntimeError("mlx.core.metal.is_available() is False")
    except Exception as exc:
        send(
            {
                "event": "ready",
                "compiled": False,
                "error_class": "mlx_unavailable",
                "error_message": f"{type(exc).__name__}: {exc}",
            }
        )
        exit_now(0)
    mx.set_default_device(mx.gpu)
    prims = {
        "mx": mx,
        "gpu": mx.gpu,
        "set_dev": mx.set_default_device,
        "eval": mx.eval,
        "array_cls": mx.array,
        "reshape": mx.reshape,
        "uint8": mx.uint8,
        "float32": mx.float32,
        "perf_ns": time.perf_counter_ns,
        "dt_to_tag": {
            mx.float32: "fp32",
            mx.float16: "fp16",
            mx.bfloat16: "bf16",
            mx.int8: "int8",
            mx.uint8: "uint8",
            mx.int16: "int16",
            mx.uint16: "uint16",
            mx.int32: "int32",
            mx.uint32: "uint32",
            mx.int64: "int64",
            mx.uint64: "uint64",
            mx.bool_: "bool",
        },
    }
    ok, fn, rep, e_cls, e_msg = _load_sandboxed(job)
    if not ok:
        send({"event": "ready", "compiled": False, "error_class": e_cls, "error_message": e_msg})
        exit_now(0)
    send({"event": "ready", "compiled": True, "replaced_count": rep})
    knobs = dict(job.get("knobs") or {})
    st: dict[str, Any] = {
        "pool_limit": int(job.get("distinct_pool_limit", 192 * 1024 * 1024)),
        "cycles": None,
        "check_cycle": 0,
        "num_outputs": 1,
        "n_reps": 1,
        "k_cycles": 1,
        "saved": None,
    }
    ev_map = {
        "run_stage_case": "stage_done",
        "warmup_probe": "probe_done",
        "prepare_timed": "prepared",
        "exec_timed": "timed_done",
        "dump_timed": "dump_done",
    }
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        try:
            send(_dispatch(req, fn, knobs, prims, st))
        except Exception as exc:
            st["cycles"] = st["saved"] = None
            send(
                {
                    "event": ev_map.get(str(cmd), "error"),
                    "ok": False,
                    "req_id": req.get("req_id", ""),
                    "error_class": "runtime_error",
                    "error_message": f"{type(exc).__name__}: {exc}",
                }
            )
    exit_now(0)


if __name__ == "__main__":
    run_worker()
