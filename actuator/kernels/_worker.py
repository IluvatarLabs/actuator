"""Standalone isolated worker for CPU/CUDA kernel verification (zero third-party/actuator imports)."""

from __future__ import annotations

import array
import ast
import builtins as _builtins_mod
import json
import math
import os
import struct
import sys
from typing import Any

ALLOWED_KERNEL_IMPORT_ROOTS: frozenset[str] = frozenset(
    "math cmath functools itertools operator typing torch triton numpy scipy".split()
)
FORBIDDEN_KERNEL_MODULE_PREFIXES: tuple[str, ...] = tuple(
    "torch._C torch.cuda.Event torch.cuda.event torch.cuda._utils".split()
)
FORBIDDEN_KERNEL_NAMES: frozenset[str] = frozenset(
    (
        "__builtins__ __subclasses__ __globals__ __closure__ __code__ __import__ __loader__"
        " __spec__ __bases__ __mro__ __class__ __dict__ __getattribute__ __setattr__ __delattr__"
        " __traceback__ f_locals f_globals f_back f_builtins f_code gi_frame cr_frame ag_frame"
        " tb_frame _getframe eval exec compile open getattr setattr delattr globals locals vars"
        " dir breakpoint input memoryview id data_ptr storage untyped_storage typed_storage _C"
        " Event"
    ).split()
)
SAFE_BUILTIN_NAMES: tuple[str, ...] = tuple(
    (
        "None True False Ellipsis NotImplemented bool int float complex str bytes bytearray list"
        " tuple dict set frozenset slice range object super property staticmethod classmethod"
        " type abs all any bin chr divmod enumerate filter format hash hex isinstance issubclass"
        " hasattr callable iter len map max min next oct ord pow print repr reversed round sorted"
        " sum zip Exception BaseException ArithmeticError AssertionError AttributeError"
        " BufferError EOFError FloatingPointError GeneratorExit ImportError IndexError KeyError"
        " LookupError MemoryError NameError NotImplementedError OSError OverflowError"
        " RecursionError ReferenceError RuntimeError StopAsyncIteration StopIteration SyntaxError"
        " SystemError TypeError UnboundLocalError UnicodeError ValueError ZeroDivisionError"
        " Warning UserWarning RuntimeWarning"
    ).split()
)


def norm_dt(dtype: str) -> str:
    dt = str(dtype or "fp32").strip().lower().removeprefix("torch.")
    return {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16", "float64": "fp64"}.get(dt, dt)


def mix64_seed(seed: int, rep: int) -> int:
    if rep == 0:
        return int(seed) & 0x7FFFFFFFFFFFFFFF
    x = (
        (int(seed) & 0xFFFFFFFFFFFFFFFF) + ((int(rep) + 1) * 0x9E3779B97F4A7C15)
    ) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF


def check_kernel_module_allowed(module_name: str) -> str | None:
    mod = str(module_name or "").strip()
    if not mod:
        return "empty import target"
    if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_KERNEL_MODULE_PREFIXES):
        return f"forbidden kernel module {mod!r}"
    if mod.split(".", 1)[0] not in ALLOWED_KERNEL_IMPORT_ROOTS:
        return (
            f"disallowed kernel import {mod!r} (allowed roots: "
            f"{sorted(ALLOWED_KERNEL_IMPORT_ROOTS)})"
        )
    return None


def validate_kernel_source_ast(source: str) -> tuple[bool, str, str]:
    """Static AST sandbox blocking non-kernel imports and frame/reflection escapes."""
    try:
        tree = ast.parse(source, filename="<kernel_module>")
    except SyntaxError as exc:
        return False, "compile_error", f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                err = check_kernel_module_allowed(a.name)
                if err:
                    return False, "forbidden_kernel_construct", err
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return (
                    False,
                    "forbidden_kernel_construct",
                    "relative imports are forbidden in kernel sandbox",
                )
            base = node.module or ""
            if base == "__future__":
                if any(a.name != "annotations" for a in node.names):
                    return (
                        False,
                        "forbidden_kernel_construct",
                        "only 'from __future__ import annotations' is permitted",
                    )
                continue
            err = check_kernel_module_allowed(base)
            if err:
                return False, "forbidden_kernel_construct", err
            for a in node.names:
                if (
                    a.name == "*" and (base == "torch.cuda" or base.startswith("torch.cuda."))
                ) or a.name in FORBIDDEN_KERNEL_NAMES:
                    return (
                        False,
                        "forbidden_kernel_construct",
                        f"forbidden imported name {a.name!r} from {base!r}",
                    )
                sub = check_kernel_module_allowed(f"{base}.{a.name}" if base else a.name)
                if sub:
                    return False, "forbidden_kernel_construct", sub
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_KERNEL_NAMES:
            return (
                False,
                "forbidden_kernel_construct",
                f"forbidden identifier {node.id!r} in kernel source",
            )
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_KERNEL_NAMES:
            return (
                False,
                "forbidden_kernel_construct",
                f"forbidden attribute {node.attr!r} in kernel source",
            )
    return True, "", ""


def cast_scalar(value: float | int, dtype: str) -> float | int:
    dt = norm_dt(dtype)
    if dt in ("int8", "int4", "int32", "int64"):
        iv = int(round(float(value)))
        return (
            max(-127, min(127, iv))
            if dt == "int8"
            else (max(-8, min(7, iv)) if dt == "int4" else iv)
        )
    v = float(value)
    if not math.isfinite(v):
        return v
    if dt == "fp16":
        return float(struct.unpack("<e", struct.pack("<e", max(-65504.0, min(65504.0, v))))[0])
    if dt == "bf16":
        (bits,) = struct.unpack("<I", struct.pack("<f", max(-3.38e38, min(3.38e38, v))))
        return float(
            struct.unpack(
                "<f", struct.pack("<I", (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000)
            )[0]
        )
    return (
        float(struct.unpack("<f", struct.pack("<f", max(-3.4e38, min(3.4e38, v))))[0])
        if dt == "fp32"
        else v
    )


def numel_shape(shape: Any) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def reshape_flat(flat: Any, shape: Any) -> Any:
    dims = [int(d) for d in shape]
    if not dims:
        return flat[0] if flat else 0.0
    if len(dims) == 1:
        return list(flat[: dims[0]])
    s = numel_shape(dims[1:])
    return [reshape_flat(flat[i * s : (i + 1) * s], dims[1:]) for i in range(dims[0])]


def gen_det_floats(size: int, seed: int, regime: str = "standard") -> list[float]:
    if size <= 0:
        return []
    if regime in ("all_zeros", "all_same"):
        return [0.0 if regime == "all_zeros" else 0.42] * size
    st = (int(seed) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF or 0xD1B54A32D192ED03
    inv = 1.0 / float(1 << 64)
    out: list[float] = []
    for idx in range(size):
        st ^= (st >> 12) & 0xFFFFFFFFFFFFFFFF
        st ^= (st << 25) & 0xFFFFFFFFFFFFFFFF
        st ^= (st >> 27) & 0xFFFFFFFFFFFFFFFF
        c = (((st * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) * inv) * 2.0 - 1.0
        scale = (
            512.0
            if regime == "near_max"
            else (
                1e-3
                if regime == "near_zero"
                else (
                    (128.0 if idx % 4 == 0 else (1e-2 if idx % 4 == 1 else 1.0))
                    if regime == "mixed_scale"
                    else 2.0
                )
            )
        )
        out.append(c * scale)
    return out


def gen_py_tensor(
    shape: Any,
    dtype_tag: str,
    seed: int,
    regime: str = "standard",
    kind: str = "float",
    slot_upper: int | None = None,
) -> tuple[Any, list[float]]:
    n = numel_shape(shape)
    dt = norm_dt(dtype_tag)
    if kind == "slot_indices":
        upper = max(n, int(slot_upper or n))
        st = (int(seed) ^ 0xA24BAED4963EE407) & 0xFFFFFFFFFFFFFFFF
        pool = list(range(max(n, int(slot_upper or n))))
        for i in range(n):
            st ^= (st >> 12) & 0xFFFFFFFFFFFFFFFF
            st ^= (st << 25) & 0xFFFFFFFFFFFFFFFF
            st ^= (st >> 27) & 0xFFFFFFFFFFFFFFFF
            j = i + (int((st * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) % (upper - i))
            pool[i], pool[j] = pool[j], pool[i]
        vals: list[float | int] = [int(pool[i]) for i in range(n)]
    elif kind == "positive_scale":
        vals = [
            cast_scalar(0.0 if regime == "all_zeros" else abs(v) * 0.05 + 0.01, dt)
            for v in gen_det_floats(n, seed, regime)
        ]
    elif dt in ("int8", "int4"):
        lo, hi, sc, same = (-127, 127, 32.0, 17) if dt == "int8" else (-8, 7, 3.5, 3)
        vals = (
            [0] * n
            if regime == "all_zeros"
            else (
                [same] * n
                if regime == "all_same"
                else [int(max(lo, min(hi, round(v * sc)))) for v in gen_det_floats(n, seed, regime)]
            )
        )
    else:
        vals = [cast_scalar(v, dt) for v in gen_det_floats(n, seed, regime)]
    return reshape_flat(vals, shape), [float(v) for v in vals]


def write_f64(path: Any, values: Any) -> None:
    buf = array.array("d", (float(v) for v in values))
    if sys.byteorder != "little":
        buf.byteswap()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(buf)))
        buf.tofile(fh)


def gen_gpu_tensor(
    t_mod: Any,
    dev: Any,
    dt_map: dict[str, Any],
    shape: Any,
    dtype_tag: str,
    seed: int,
    regime: str,
    kind: str,
    slot_upper: Any,
) -> Any:
    dt_key = norm_dt(dtype_tag)
    dims = tuple(int(d) for d in shape)
    t_dt = dt_map.get(dt_key, dt_map["fp32"])
    numel = numel_shape(dims)
    gen = t_mod.Generator(device=dev)
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    if kind == "slot_indices":
        return (
            t_mod.randperm(max(numel, int(slot_upper or numel)), generator=gen, device=dev)[:numel]
            .reshape(dims)
            .to(t_dt)
        )
    if regime == "all_zeros":
        return t_mod.zeros(dims, dtype=t_dt, device=dev)
    if regime == "all_same":
        if dt_key in ("int8", "int4"):
            return t_mod.full(dims, 17 if dt_key == "int8" else 3, dtype=dt_map["int8"], device=dev)
        return t_mod.full(dims, 0.05 if kind == "positive_scale" else 0.42, dtype=t_dt, device=dev)
    base = t_mod.rand(dims, generator=gen, device=dev, dtype=dt_map["fp32"]) * 2.0 - 1.0
    if regime == "near_max":
        base = base * 512.0
    elif regime == "near_zero":
        base = base * 1e-3
    elif regime == "mixed_scale":
        idx = t_mod.arange(numel, device=dev)
        sc = t_mod.ones(numel, device=dev, dtype=dt_map["fp32"])
        sc[idx % 4 == 0], sc[idx % 4 == 1] = 128.0, 1e-2
        base = base * sc.reshape(dims)
    else:
        base = base * 2.0
    if kind == "positive_scale":
        return (base.abs() * 0.05 + 0.01).to(t_dt)
    if dt_key in ("int8", "int4"):
        lo, hi, m = (-127, 127, 32.0) if dt_key == "int8" else (-8, 7, 3.5)
        return t_mod.clamp(t_mod.round(base * m), lo, hi).to(dt_map["int8"])
    return base.to(t_dt)


def make_proto_channel() -> tuple[Any, Any]:
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    os_write = os.write
    os_close = os.close
    os_exit = os._exit

    def _send(payload: dict[str, Any]) -> None:
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        view = memoryview(raw)
        w = 0
        while w < len(raw):
            n = os_write(proto_fd, view[w:])
            if n <= 0:
                raise OSError("short write on protocol fd")
            w += n

    def _exit_now(code: int = 0) -> None:
        try:
            os_close(proto_fd)
        except OSError:
            pass
        os_exit(code)

    return _send, _exit_now


def _capture_cuda_state() -> tuple[dict[str, Any] | None, str]:
    try:
        import torch as _t  # noqa: PLC0415
    except Exception as exc:
        return None, f"backend='cuda_torch' failed to import torch: {type(exc).__name__}: {exc}"
    if not bool(_t.cuda.is_available()):
        return None, "backend='cuda_torch' requires an available CUDA GPU; refusing CPU fallback."
    dev_lbl = f"cuda:{int(_t.cuda.current_device())}"
    dev = _t.device(dev_lbl)
    c_mod = getattr(_t, "_C", None)
    ev_base = getattr(c_mod, "_CudaEventBase", None)
    ev_cls = _t.cuda.Event
    return {
        "torch": _t,
        "device_label": dev_lbl,
        "dev": dev,
        "cuda_sync": getattr(c_mod, "_cuda_synchronize", None) or _t.cuda.synchronize,
        "ev_rec": getattr(ev_base, "record", None) or ev_cls.record,
        "ev_elap": getattr(ev_base, "elapsed_time", None) or ev_cls.elapsed_time,
        "ev_sync": getattr(ev_base, "synchronize", None) or ev_cls.synchronize,
        "stream": _t.cuda.current_stream(dev),
        "set_stream": _t.cuda.set_stream,
        "s_ev": ev_cls(enable_timing=True),
        "e_ev": ev_cls(enable_timing=True),
        "l2_zero": _t.empty(16 * 1024 * 1024, dtype=_t.int32, device=dev).zero_,
        "clk_a": _t.randn((1024, 1024), dtype=_t.float16, device=dev),
        "clk_b": _t.randn((1024, 1024), dtype=_t.float16, device=dev),
        "matmul": _t.matmul,
        "save": _t.save,
        "tensor_cls": _t.Tensor,
        "dt_map": {
            "fp16": _t.float16,
            "bf16": _t.bfloat16,
            "fp32": _t.float32,
            "fp64": _t.float64,
            "int8": _t.int8,
            "int4": _t.int8,
            "int32": _t.int32,
            "int64": _t.int64,
        },
    }, ""


def _build_safe_builtins() -> dict[str, Any]:
    real_imp = _builtins_mod.__import__

    def _safe_imp(
        name: str, globs: Any = None, locs: Any = None, fromlist: Any = (), level: int = 0
    ) -> Any:
        if level and level > 0:
            raise ImportError("relative imports are forbidden in kernel sandbox")
        ms = str(name or "")
        if ms == "__future__":
            if fromlist and all(str(x) == "annotations" for x in fromlist):
                return real_imp(name, globs, locs, fromlist, level)
            raise ImportError("only 'from __future__ import annotations' is allowed")
        err = check_kernel_module_allowed(ms)
        if err:
            raise ImportError(err)
        for it in fromlist or ():
            s = str(it)
            if (
                s == "*" and (ms == "torch.cuda" or ms.startswith("torch.cuda."))
            ) or s in FORBIDDEN_KERNEL_NAMES:
                raise ImportError(f"forbidden imported name {s!r}")
            sub = check_kernel_module_allowed(f"{ms}.{s}")
            if sub:
                raise ImportError(sub)
        return real_imp(name, globs, locs, fromlist, level)

    return {
        **{k: getattr(_builtins_mod, k) for k in SAFE_BUILTIN_NAMES if hasattr(_builtins_mod, k)},
        "__build_class__": _builtins_mod.__build_class__,
        "__import__": _safe_imp,
    }


def _gen_gpu_tuple(
    cu: dict[str, Any], specs: Any, kinds: Any, seed: int, regime: str, slot_u: Any
) -> list[Any]:
    return [
        gen_gpu_tensor(
            cu["torch"],
            cu["dev"],
            cu["dt_map"],
            shp,
            dt,
            seed + i * 7919,
            regime,
            kinds[i] if i < len(kinds) else "float",
            slot_u,
        )
        for i, (shp, dt) in enumerate(specs)
    ]


def _gen_py_tuple(specs: Any, kinds: Any, seed: int, regime: str, slot_u: Any) -> list[Any]:
    return [
        gen_py_tensor(
            shp, dt, seed + i * 7919, regime, kinds[i] if i < len(kinds) else "float", slot_u
        )[0]
        for i, (shp, dt) in enumerate(specs)
    ]


def _pump_clock(cu: dict[str, Any], target_ms: float) -> None:
    warmed = 0.0
    iters = 0
    while warmed < target_ms and iters < 400:
        cu["set_stream"](cu["stream"])
        cu["ev_rec"](cu["s_ev"], cu["stream"])
        for _ in range(4):
            _ = cu["matmul"](cu["clk_a"], cu["clk_b"])
        cu["set_stream"](cu["stream"])
        cu["ev_rec"](cu["e_ev"], cu["stream"])
        cu["ev_sync"](cu["e_ev"])
        warmed += float(cu["ev_elap"](cu["s_ev"], cu["e_ev"]))
        iters += 1
    cu["cuda_sync"]()


def _cuda_warmup_3(
    cu: dict[str, Any],
    fn: Any,
    knobs: dict[str, Any],
    specs: Any,
    kinds: Any,
    seed: int,
    regime: str,
    slot_u: Any,
    clock_ms: float,
) -> None:
    for wi in range(3):
        cu["set_stream"](cu["stream"])
        _ = fn(
            *_gen_gpu_tuple(cu, specs, kinds, mix64_seed(seed, 0x10000 + wi), regime, slot_u),
            **knobs,
        )
        cu["cuda_sync"]()
    _pump_clock(cu, clock_ms)


def _clone_gpu(cu: dict[str, Any], res: Any) -> Any:
    tc = cu["tensor_cls"]
    return (
        res.detach().clone()
        if type(res) is tc
        else (
            [x.detach().clone() if type(x) is tc else x for x in res]
            if type(res) in (tuple, list)
            else res
        )
    )


def _concrete_shape_flat(obj: Any) -> tuple[list[int], list[float]]:
    t = type(obj)
    if t in (list, tuple):
        if not obj:
            return [0], []
        shp0, _ = _concrete_shape_flat(obj[0])
        flat: list[float] = []
        for it in obj:
            _, fi = _concrete_shape_flat(it)
            flat.extend(fi)
        return [len(obj)] + shp0, flat
    if t in (float, int):
        return [], [float(obj)]
    raise TypeError(f"non-concrete output type {t.__name__!r}")


def _handle_cuda_run_batch(
    req: dict[str, Any], fn: Any, knobs: dict[str, Any], cu: dict[str, Any], st: dict[str, Any]
) -> tuple[list[Any], dict[str, Any]]:
    specs = req["input_specs"]
    kinds = req.get("input_kinds") or ["float"] * len(req["input_specs"])
    slot_u = req.get("slot_upper")
    regime = str(req.get("regime") or "standard")
    seed = int(req["seed"])
    n_reps = max(1, int(req.get("n_reps", 1)))
    is_timed = bool(req.get("timed", False))
    if is_timed and not st["clock_warmed"]:
        _cuda_warmup_3(cu, fn, knobs, specs, kinds, seed, regime, slot_u, 150.0)
        st["clock_warmed"] = True
    fresh = [
        _gen_gpu_tuple(cu, specs, kinds, mix64_seed(seed, r), regime, slot_u) for r in range(n_reps)
    ]
    if not is_timed:
        outs = []
        for inp in fresh:
            cu["set_stream"](cu["stream"])
            outs.append(_clone_gpu(cu, fn(*inp, **knobs)))
            cu["cuda_sync"]()
        return outs, {}
    rep_b = sum(int(t.numel()) * int(t.element_size()) for t in fresh[0]) if fresh else 1
    k_cyc = max(
        1,
        min(
            256,
            max(1, (128 * 1024 * 1024) // max(1, rep_b * n_reps)),
            int(req.get("k_cycles") or 1),
        ),
    )
    chk = int(req.get("check_cycle", k_cyc - 1)) % k_cyc
    cycles = [
        fresh
        if c == chk
        else [
            _gen_gpu_tuple(cu, specs, kinds, mix64_seed(seed, (c + 1) * 10007 + r), regime, slot_u)
            for r in range(n_reps)
        ]
        for c in range(k_cyc)
    ]
    final_outs: list[Any] = [None] * n_reps
    cu["set_stream"](cu["stream"])
    cu["l2_zero"]()
    cu["l2_zero"]()
    cu["ev_rec"](cu["s_ev"], cu["stream"])
    for c in range(k_cyc):
        for r in range(n_reps):
            res = fn(*cycles[c][r], **knobs)
            if c == chk:
                final_outs[r] = res
    cu["set_stream"](cu["stream"])
    cu["ev_rec"](cu["e_ev"], cu["stream"])
    cu["ev_sync"](cu["e_ev"])
    bus = float(cu["ev_elap"](cu["s_ev"], cu["e_ev"])) * 1000.0
    outs = [_clone_gpu(cu, res) for res in final_outs]
    cu["cuda_sync"]()
    tot = n_reps * k_cyc
    return outs, {
        "event_median_us": bus / float(tot),
        "event_total_us": bus,
        "k_cycles": k_cyc,
        "total_calls": tot,
        "l2_flushed": True,
        "fresh_inputs_per_cycle": True,
    }


def _handle_dump(
    req: dict[str, Any], backend: str, cu: dict[str, Any] | None, st: dict[str, Any]
) -> dict[str, Any]:
    cid = req.get("case_id", "")
    if st["last_cid"] != cid or st["last_outs"] is None:
        raise ValueError(f"dump_output case mismatch: {cid!r} != {st['last_cid']!r}")
    n_out = int(req.get("num_outputs", st["last_n_out"]))
    rep_paths = (
        [list(p) for p in req["rep_output_paths"]]
        if "rep_output_paths" in req
        else [list(req["output_paths"])]
    )
    if len(rep_paths) != len(st["last_outs"]):
        raise ValueError(
            f"expected {len(st['last_outs'])} repeat path groups, got {len(rep_paths)}"
        )
    rep_shapes = []
    for rep_res, out_paths in zip(st["last_outs"], rep_paths):
        if len(out_paths) != n_out:
            raise ValueError(f"expected {n_out} output paths, got {len(out_paths)}")
        if n_out > 1 and (type(rep_res) not in (tuple, list) or len(rep_res) != n_out):
            raise TypeError(f"expected tuple/list of {n_out} outputs, got {type(rep_res).__name__}")
        items = list(rep_res) if n_out > 1 else [rep_res]
        shps = []
        for item, out_p in zip(items, out_paths):
            if backend == "cuda_torch" and cu is not None:
                if type(item) is not cu["tensor_cls"] or not bool(item.is_cuda):
                    raise TypeError(
                        f"expected concrete CUDA torch.Tensor, got {type(item).__name__}"
                    )
                shps.append([int(d) for d in item.shape])
                cu["save"](item.detach().cpu(), out_p)
            else:
                shp, flat = _concrete_shape_flat(item)
                shps.append(shp)
                write_f64(out_p, flat)
        rep_shapes.append(shps)
    st["last_outs"] = st["last_cid"] = None
    return {
        "event": "dump_done",
        "ok": True,
        "req_id": req.get("req_id", ""),
        "case_id": cid,
        "rep_shapes": rep_shapes,
        "shapes": rep_shapes[-1] if rep_shapes else [],
    }


def _dispatch_cmd(
    req: dict[str, Any],
    fn: Any,
    knobs: dict[str, Any],
    backend: str,
    cu: dict[str, Any] | None,
    st: dict[str, Any],
) -> dict[str, Any]:
    cmd = req.get("cmd")
    req_id = req.get("req_id", "")
    cid = req.get("case_id", "")
    if cmd == "prepare_batch":
        specs = req["input_specs"]
        kinds = req.get("input_kinds") or ["float"] * len(req["input_specs"])
        st["prep_in"] = [
            _gen_py_tuple(
                specs,
                kinds,
                mix64_seed(int(req["seed"]), r),
                str(req.get("regime") or "standard"),
                req.get("slot_upper"),
            )
            for r in range(max(1, int(req.get("n_reps", 1))))
        ]
        st["prep_cid"], st["prep_n_out"] = cid, max(1, int(req.get("num_outputs", 1)))
        return {"event": "prepared", "ok": True, "req_id": req_id, "case_id": cid}
    if cmd == "exec_prepared":
        if st["prep_in"] is None or st["prep_cid"] != cid:
            raise ValueError(f"exec_prepared mismatch: {cid!r} != {st['prep_cid']!r}")
        inps, st["prep_in"], st["prep_cid"] = st["prep_in"], None, None
        st["last_outs"], st["last_cid"], st["last_n_out"] = (
            [fn(*ri, **knobs) for ri in inps],
            cid,
            int(req.get("num_outputs", st["prep_n_out"])),
        )
        return {"event": "batch_done", "ok": True, "req_id": req_id, "case_id": cid}
    if cmd == "lock_clock":
        if backend == "cuda_torch" and cu is not None:
            _pump_clock(cu, float(req.get("clock_ms", 15.0)))
            st["clock_warmed"] = True
        return {"event": "lock_done", "ok": True, "req_id": req_id, "case_id": cid}
    if cmd == "warmup_kernel":
        est_us = 0.0
        if backend == "cuda_torch" and cu is not None:
            specs = req["input_specs"]
            kinds = req.get("input_kinds") or ["float"] * len(req["input_specs"])
            slot_u = req.get("slot_upper")
            regime = str(req.get("regime") or "standard")
            wb = int(req["seed"])
            _cuda_warmup_3(
                cu, fn, knobs, specs, kinds, wb, regime, slot_u, float(req.get("clock_ms", 150.0))
            )
            st["clock_warmed"] = True
            p0 = _gen_gpu_tuple(cu, specs, kinds, mix64_seed(wb, 0x20000), regime, slot_u)
            pc = max(
                1,
                min(
                    8,
                    (64 * 1024 * 1024)
                    // max(1, sum(int(t.numel()) * int(t.element_size()) for t in p0)),
                ),
            )
            p_in = [p0] + [
                _gen_gpu_tuple(cu, specs, kinds, mix64_seed(wb, 0x20000 + i * 1009), regime, slot_u)
                for i in range(1, pc)
            ]
            cu["set_stream"](cu["stream"])
            cu["l2_zero"]()
            cu["l2_zero"]()
            cu["ev_rec"](cu["s_ev"], cu["stream"])
            for pi in p_in:
                _ = fn(*pi, **knobs)
            cu["set_stream"](cu["stream"])
            cu["ev_rec"](cu["e_ev"], cu["stream"])
            cu["ev_sync"](cu["e_ev"])
            est_us = (float(cu["ev_elap"](cu["s_ev"], cu["e_ev"])) * 1000.0) / float(pc)
            cu["cuda_sync"]()
        return {
            "event": "warmup_done",
            "ok": True,
            "req_id": req_id,
            "case_id": cid,
            "est_us": est_us,
        }
    if cmd == "run_batch":
        if backend == "cuda_torch" and cu is not None:
            outs, extra = _handle_cuda_run_batch(req, fn, knobs, cu, st)
        else:
            specs = req["input_specs"]
            kinds = req.get("input_kinds") or ["float"] * len(req["input_specs"])
            outs = [
                fn(
                    *_gen_py_tuple(
                        specs,
                        kinds,
                        mix64_seed(int(req["seed"]), r),
                        str(req.get("regime") or "standard"),
                        req.get("slot_upper"),
                    ),
                    **knobs,
                )
                for r in range(max(1, int(req.get("n_reps", 1))))
            ]
            extra = {}
        st["last_outs"], st["last_cid"], st["last_n_out"] = (
            outs,
            cid,
            max(1, int(req.get("num_outputs", 1))),
        )
        return {"event": "batch_done", "ok": True, "req_id": req_id, "case_id": cid, **extra}
    if cmd == "dump_output":
        return _handle_dump(req, backend, cu, st)
    return {
        "event": "error",
        "ok": False,
        "req_id": req_id,
        "case_id": cid,
        "error_class": "protocol_violation",
        "error_message": f"unknown command {cmd!r}",
    }


def run_worker() -> None:
    send, exit_now = make_proto_channel()
    job_path = sys.argv[1]
    cand_py = os.path.join(os.path.dirname(os.path.abspath(job_path)), "cand_module.py")
    with open(job_path, encoding="utf-8") as fh:
        job = json.loads(fh.read())
    try:
        os.unlink(job_path)
    except OSError:
        pass
    if os.name == "posix" and job.get("cpu_limit_s"):
        try:
            import resource  # noqa: PLC0415

            soft = max(1, int(job["cpu_limit_s"]))
            resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 2))
        except (OSError, ValueError):
            pass

    backend = str(job.get("backend") or "python_array")
    cu = None
    dev_lbl = "cpu"
    if backend == "cuda_torch":
        cu, err = _capture_cuda_state()
        if cu is None:
            send(
                {
                    "event": "ready",
                    "compiled": False,
                    "device": "cpu",
                    "error_class": "cuda_unavailable",
                    "error_message": err,
                }
            )
            exit_now(0)
        dev_lbl = cu["device_label"]

    src = str(job["source"])
    entry = str(job.get("entrypoint") or "run_kernel")
    knobs = dict(job.get("knobs") or {})
    ok_ast, e_cls, e_msg = validate_kernel_source_ast(src)
    if not ok_ast:
        send(
            {
                "event": "ready",
                "compiled": False,
                "device": dev_lbl,
                "error_class": e_cls,
                "error_message": e_msg,
            }
        )
        exit_now(0)
    try:
        with open(cand_py, "w", encoding="utf-8") as cf:
            cf.write(src)
        ns: dict[str, Any] = {
            "__name__": "__actuator_kernel__",
            "__file__": cand_py,
            "__builtins__": _build_safe_builtins(),
        }
        exec(compile(src, cand_py, "exec"), ns, ns)
    except Exception as exc:
        send(
            {
                "event": "ready",
                "compiled": False,
                "device": dev_lbl,
                "error_class": "compile_error",
                "error_message": f"{type(exc).__name__}: {exc}",
            }
        )
        exit_now(0)
    fn = ns.get(entry)
    if not callable(fn):
        send(
            {
                "event": "ready",
                "compiled": False,
                "device": dev_lbl,
                "error_class": "missing_entrypoint",
                "error_message": f"missing callable {entry!r}",
            }
        )
        exit_now(0)

    send(
        {
            "event": "ready",
            "compiled": True,
            "replaced_count": int(ns.get("REPLACED_COUNT", 1)),
            "device": dev_lbl,
        }
    )
    st: dict[str, Any] = {
        "last_outs": None,
        "last_cid": None,
        "last_n_out": 1,
        "prep_in": None,
        "prep_cid": None,
        "prep_n_out": 1,
        "clock_warmed": False,
    }
    ev_map = {
        "prepare_batch": "prepared",
        "exec_prepared": "batch_done",
        "lock_clock": "lock_done",
        "warmup_kernel": "warmup_done",
        "run_batch": "batch_done",
        "dump_output": "dump_done",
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
            send(_dispatch_cmd(req, fn, knobs, backend, cu, st))
        except TypeError as exc:
            st["last_outs"] = st["last_cid"] = None
            send(
                {
                    "event": ev_map.get(str(cmd), "error"),
                    "ok": False,
                    "req_id": req.get("req_id", ""),
                    "case_id": req.get("case_id", ""),
                    "error_class": "non_concrete_output"
                    if cmd == "dump_output"
                    else "runtime_error",
                    "error_message": f"{req.get('case_id', '')}: {exc}",
                }
            )
        except Exception as exc:
            st["last_outs"] = st["last_cid"] = st["prep_in"] = st["prep_cid"] = None
            send(
                {
                    "event": ev_map.get(str(cmd), "error"),
                    "ok": False,
                    "req_id": req.get("req_id", ""),
                    "case_id": req.get("case_id", ""),
                    "error_class": "runtime_error",
                    "error_message": f"{req.get('case_id', '')}: {type(exc).__name__}: {exc}",
                }
            )
    exit_now(0)


if __name__ == "__main__":
    run_worker()
