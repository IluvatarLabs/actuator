"""Apple Silicon MLX/Metal kernel verification and roofline backend.

Pure stdlib at import time; runs candidate and baseline kernels in isolated
subprocesses via ``python -P -m actuator.kernels._mlx_worker``.
"""

from __future__ import annotations

import ast
import copy
import ctypes
import hashlib
import importlib
import logging
import math
import platform
import secrets
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.kernels._mlx_worker import generate_mlx_inputs
from actuator.kernels._worker import SAFE_BUILTIN_NAMES
from actuator.kernels.roofline import (
    DTYPE_ITEMSIZE_BYTES,
    GpuClockSnapshot,
    PhysicalFloorCheck,
    RooflineMeasurement,
    check_physical_floor,
    compute_bytes_touched,
    compute_min_possible_us,
)
from actuator.kernels.verifier import (
    ALLOWED_KERNEL_IMPORT_ROOTS,
    FORBIDDEN_KERNEL_NAMES,
    ISOLATION_SUBPROCESS_LOCAL,
    STAGE_NAMES,
    KnobSpec,
    StageResult,
    TimingResult,
    VerificationReceipt,
    _mix64_seed,
    _normalize_dtype_tag,
    _WorkerSession,
    compare_buffers_strict,
    get_tolerances,
    validate_kernel_source_ast,
    validate_knobs,
)
from actuator.probes.envs.kernel_bench import (
    KERNEL_BENCH_FAMILIES,
    KernelTaskSpec,
    build_family_case_specs,
    build_kernel_bench_catalog,
)

__all__ = [
    "ALLOWED_MLX_IMPORT_ROOTS",
    "FORBIDDEN_MLX_MODULE_PREFIXES",
    "FORBIDDEN_MLX_NAMES",
    "MLX_BACKEND_NAME",
    "MLX_DEVICE_LABEL",
    "MetalDeviceInfo",
    "MetalRooflineSnapshot",
    "build_synthetic_metal_roofline",
    "measure_metal_roofline",
    "query_metal_device_info",
    "reference_mlx_op",
    "reference_mlx_source",
    "validate_mlx_kernel_source_ast",
    "verify_mlx_kernel",
    "verify_mlx_negative_control",
]

_LOG = logging.getLogger(__name__)
MLX_BACKEND_NAME = "mlx_metal"
MLX_DEVICE_LABEL = "mps"
ALLOWED_MLX_IMPORT_ROOTS: frozenset[str] = ALLOWED_KERNEL_IMPORT_ROOTS | frozenset({"mlx"})
FORBIDDEN_MLX_MODULE_PREFIXES: tuple[str, ...] = (
    "mlx.core.metal",
    "mlx.metal",
    "mlx.distributed",
    "mlx.extension",
)
FORBIDDEN_MLX_NAMES: frozenset[str] = frozenset(
    {
        "id",
        "set_default_device",
        "set_default_stream",
        "set_cache_limit",
        "clear_cache",
        "set_wired_limit",
        "set_memory_limit",
        "reset_peak_memory",
        "save",
        "load",
        "savez",
        "savez_compressed",
        "save_safetensors",
        "save_gguf",
        "export_function",
        "import_function",
        "metal",
        "open",
    }
)
_ALL_FORBIDDEN_MLX_NAMES: frozenset[str] = FORBIDDEN_KERNEL_NAMES | FORBIDDEN_MLX_NAMES
_MLX_ARRAY_MAGIC = b"MXAR"
_MLX_SLC_BYTES_THRESHOLD = 48 * 1024 * 1024
_MLX_DISTINCT_CYCLE_POOL_BYTES = 1024 * 1024 * 1024
_MLX_SAFE_SUBROOTS: frozenset[str] = frozenset({"mlx", "mlx.core", "mlx.nn", "mlx.utils"})
_MLX_TIMED_N_REPS = 6
_MLX_MIN_BRACKET_US = 2000.0
_MLX_TARGET_BRACKET_US = 3500.0
_MLX_MAX_BRACKET_CYCLES = 2048
_INT_DTYPES = frozenset({"int8", "int4", "int32", "int64"})
_APPLE_BW_HINTS = (("ultra", 800.0), ("max", 400.0), ("pro", 273.0))
_MLX_ENV_KEYS = ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "METAL_DEVICE_WRAPPER_TYPE")


@dataclass(frozen=True)
class MetalDeviceInfo:
    device_name: str = ""
    architecture: str = ""
    cpu_brand: str = ""
    unified_memory_bytes: int = 0
    recommended_working_set_bytes: int = 0
    max_buffer_length_bytes: int = 0
    has_unified_memory: bool = False
    metal_device_queried: bool = False
    sysctl_queried: bool = False
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetalRooflineSnapshot:
    device_name: str
    architecture: str
    cpu_brand: str
    unified_memory_bytes: int
    recommended_working_set_bytes: int
    max_buffer_length_bytes: int
    has_unified_memory: bool
    metal_device_queried: bool
    sysctl_queried: bool
    theoretical_bw_gbps: float | None
    sustained_copy_bw_gbps: float
    sustained_triad_bw_gbps: float
    effective_sustained_bw_gbps: float
    copy_bytes: int
    triad_bytes: int
    measured_at: str = ""
    mode: str = "live_mlx_metal"
    notes: str = ""

    @property
    def sustained_bw_bytes_per_s(self) -> float:
        return self.effective_sustained_bw_gbps * 1e9

    @property
    def theoretical_bw_bytes_per_s(self) -> float | None:
        return None if self.theoretical_bw_gbps is None else self.theoretical_bw_gbps * 1e9

    def physical_floor_us(self, bytes_touched: int) -> float:
        return compute_min_possible_us(bytes_touched, self.sustained_bw_bytes_per_s)

    def check_floor(
        self, *, measured_us: float, bytes_touched: int, tolerance_ratio: float = 1.0
    ) -> PhysicalFloorCheck:
        return check_physical_floor(
            measured_us=measured_us,
            bytes_touched=bytes_touched,
            sustained_bw_bytes_per_s=self.sustained_bw_bytes_per_s,
            theoretical_bw_bytes_per_s=self.theoretical_bw_bytes_per_s,
            tolerance_ratio=tolerance_ratio,
        )

    def to_roofline_measurement(self) -> RooflineMeasurement:
        return RooflineMeasurement(
            0,
            self.device_name or self.cpu_brand or "Apple Silicon Metal",
            self.architecture or "metal",
            "metal",
            self.theoretical_bw_gbps,
            self.sustained_copy_bw_gbps,
            self.sustained_triad_bw_gbps,
            self.effective_sustained_bw_gbps,
            self.copy_bytes,
            self.triad_bytes,
            GpuClockSnapshot(
                gpu_name=self.device_name or self.cpu_brand,
                driver_version="metal",
                available=self.metal_device_queried,
            ),
            self.measured_at,
            self.mode,
            self.notes,
        )

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "sustained_bw_bytes_per_s": self.sustained_bw_bytes_per_s}


def _require_mlx_metal() -> Any:
    try:
        mx = importlib.import_module("mlx.core")
    except Exception as exc:
        raise ActuatorRefusal(
            f"MLX/Metal backend requires `mlx` on Apple Silicon ({type(exc).__name__}: {exc}).",
            code="mlx_unavailable",
            facts={"backend": MLX_BACKEND_NAME, "reason": "mlx_not_installed"},
            remedies=({"command": 'pip install "actuator-train[mlx]"'},),
        ) from exc
    if not bool(getattr(getattr(mx, "metal", None), "is_available", lambda: False)()):
        raise ActuatorRefusal(
            "MLX/Metal backend requires an active Apple Silicon Metal GPU; refusing CPU fallback.",
            code="mlx_unavailable",
            facts={"backend": MLX_BACKEND_NAME, "reason": "metal_gpu_unavailable"},
        )
    return mx


def _sysctl_str(key: str) -> str:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, timeout=3.0, check=False
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return ""


def _query_metal_ctypes() -> dict[str, Any]:
    if platform.system() != "Darwin":
        return {"ok": False, "error": "Metal framework is available only on macOS."}
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes, objc.sel_registerName.restype = (
            [ctypes.c_char_p],
            ctypes.c_void_p,
        )
        dev = metal.MTLCreateSystemDefaultDevice()
        if not dev:
            return {"ok": False, "error": "MTLCreateSystemDefaultDevice returned NULL."}
        s_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        s_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        s_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        s_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        ns = s_ptr(dev, objc.sel_registerName(b"name"))
        raw = s_cstr(ns, objc.sel_registerName(b"UTF8String")) if ns else b""
        return {
            "ok": True,
            "device_name": raw.decode("utf-8", errors="replace") if raw else "",
            "recommended_working_set_bytes": int(
                s_u64(dev, objc.sel_registerName(b"recommendedMaxWorkingSetSize"))
            ),
            "max_buffer_length_bytes": int(s_u64(dev, objc.sel_registerName(b"maxBufferLength"))),
            "has_unified_memory": bool(s_bool(dev, objc.sel_registerName(b"hasUnifiedMemory"))),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def query_metal_device_info() -> MetalDeviceInfo:
    ci = _query_metal_ctypes()
    mem_s = _sysctl_str("hw.memsize")
    brand = _sysctl_str("machdep.cpu.brand_string")
    unified = int(mem_s) if mem_s.isdigit() else 0
    arch = ""
    name = str(ci.get("device_name") or "")
    rws = int(ci.get("recommended_working_set_bytes") or 0)
    mbuf = int(ci.get("max_buffer_length_bytes") or 0)
    try:
        mx = importlib.import_module("mlx.core")
        fn = getattr(mx, "device_info", None)
        if callable(fn):
            mi = fn()
            if isinstance(mi, Mapping):
                arch = str(mi.get("architecture") or arch)
                name = name or str(mi.get("device_name") or "")
                unified = unified or int(mi.get("memory_size") or 0)
                rws = rws or int(mi.get("max_recommended_working_set_size") or 0)
                mbuf = mbuf or int(mi.get("max_buffer_length") or 0)
    except Exception as exc:
        _LOG.debug("Optional mlx.core.device_info lookup skipped: %s", exc)
    return MetalDeviceInfo(
        name or brand,
        arch,
        brand,
        unified,
        rws,
        mbuf,
        bool(ci.get("has_unified_memory")) or (unified > 0 and platform.machine() == "arm64"),
        bool(ci.get("ok")),
        bool(mem_s or brand),
        "" if ci.get("ok") else str(ci.get("error") or ""),
    )


def build_synthetic_metal_roofline(
    *,
    device_name: str = "Synthetic Apple Silicon Metal",
    architecture: str = "applegpu_synthetic",
    unified_memory_bytes: int = 32 * (1 << 30),
    sustained_copy_bw_gbps: float = 200.0,
    sustained_triad_bw_gbps: float = 190.0,
    theoretical_bw_gbps: float = 273.0,
    notes: str = "synthetic Metal roofline profile for offline validation",
) -> MetalRooflineSnapshot:
    return MetalRooflineSnapshot(
        device_name,
        architecture,
        device_name,
        int(unified_memory_bytes),
        int(unified_memory_bytes * 0.75),
        int(unified_memory_bytes * 0.5),
        True,
        False,
        False,
        float(theoretical_bw_gbps),
        float(sustained_copy_bw_gbps),
        float(sustained_triad_bw_gbps),
        max(float(sustained_copy_bw_gbps), float(sustained_triad_bw_gbps)),
        1 << 27,
        1 << 26,
        datetime.now(UTC).isoformat(),
        "synthetic_mlx_metal",
        notes,
    )


def _time_mlx_bw(
    mx: Any, fn: Callable[[], Any], moved: int, warmup: int, iters: int, batch: int
) -> float:
    for _ in range(max(1, warmup)):
        mx.eval(*[fn() for _ in range(batch)])
    ts = []
    for _ in range(max(3, iters)):
        t0 = time.perf_counter_ns()
        mx.eval(*[fn() for _ in range(batch)])
        ts.append(((time.perf_counter_ns() - t0) * 1e-9) / batch)
    ts.sort()
    return (moved / ts[len(ts) // 2]) / 1e9 if ts[len(ts) // 2] > 0.0 else 0.0


def measure_metal_roofline(
    *,
    copy_bytes: int = 1 << 27,
    triad_bytes: int = 1 << 26,
    warmup: int = 3,
    iters: int = 8,
    batch: int = 4,
) -> MetalRooflineSnapshot:
    mx = _require_mlx_metal()
    dev = query_metal_device_info()
    eb = max(1, int(batch))
    ce = max(1024, int(copy_bytes) // 4)
    te = max(1024, int(triad_bytes) // 4)
    src = mx.ones((ce,), dtype=mx.float32)
    mx.eval(src)
    c_gbps = _time_mlx_bw(mx, lambda s=src: mx.add(s, 0.0), 2 * ce * 4, warmup, iters, eb)
    del src
    b = mx.ones((te,), dtype=mx.float32)
    c = mx.full((te,), 2.0, dtype=mx.float32)
    mx.eval(b, c)
    t_gbps = _time_mlx_bw(mx, lambda b=b, c=c: b + 3.0 * c, 3 * te * 4, warmup, iters, eb)
    del b, c
    low = (dev.device_name or dev.cpu_brand).lower()
    theo = next((g for n, g in _APPLE_BW_HINTS if n in low), 100.0 if "apple m" in low else None)
    return MetalRooflineSnapshot(
        dev.device_name or "Apple Silicon Metal",
        dev.architecture or "metal",
        dev.cpu_brand,
        dev.unified_memory_bytes,
        dev.recommended_working_set_bytes,
        dev.max_buffer_length_bytes,
        dev.has_unified_memory,
        dev.metal_device_queried,
        dev.sysctl_queried,
        theo,
        round(c_gbps, 3),
        round(t_gbps, 3),
        round(max(c_gbps, t_gbps), 3),
        ce * 4,
        te * 4,
        datetime.now(UTC).isoformat(),
        "live_mlx_metal",
        "live synchronized Apple Silicon MLX unified-memory roofline",
    )


def _check_mlx_mod(mod_name: str) -> str | None:
    mod = str(mod_name or "").strip()
    if not mod:
        return "empty import target"
    if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_MLX_MODULE_PREFIXES):
        return f"forbidden MLX kernel module {mod!r}"
    parts = mod.split(".")
    if parts[0] == "mlx":
        return (
            f"disallowed MLX submodule {mod!r}"
            if (len(parts) >= 2 and f"{parts[0]}.{parts[1]}" not in _MLX_SAFE_SUBROOTS)
            else None
        )
    return None if parts[0] in ALLOWED_MLX_IMPORT_ROOTS else f"disallowed kernel import {mod!r}"


class _StripSafeMlxImports(ast.NodeTransformer):
    def visit_Import(self, node: ast.Import) -> ast.AST:
        kept = [a for a in node.names if a.name.split(".", 1)[0] != "mlx"]
        return ast.copy_location(ast.Import(names=kept) if kept else ast.Pass(), node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        return (
            ast.copy_location(ast.Pass(), node)
            if ((not node.level) and (node.module or "").split(".", 1)[0] == "mlx")
            else node
        )


def validate_mlx_kernel_source_ast(source: str) -> tuple[bool, str, str]:
    try:
        tree = ast.parse(source, filename="<mlx_kernel_module>")
    except SyntaxError as exc:
        return False, "compile_error", f"SyntaxError: {exc}"
    has_mlx = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname and a.asname in _ALL_FORBIDDEN_MLX_NAMES:
                    return (
                        False,
                        "forbidden_kernel_construct",
                        f"forbidden import alias {a.asname!r}",
                    )
                if a.name.split(".", 1)[0] == "mlx":
                    has_mlx = True
                    err = _check_mlx_mod(a.name)
                    if err:
                        return False, "forbidden_kernel_construct", err
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level and node.level > 0:
                return False, "forbidden_kernel_construct", "relative imports are forbidden"
            if base.split(".", 1)[0] == "mlx":
                has_mlx = True
                err = _check_mlx_mod(base)
                if err:
                    return False, "forbidden_kernel_construct", err
                for a in node.names:
                    if (
                        a.name == "*"
                        or a.name in _ALL_FORBIDDEN_MLX_NAMES
                        or (a.asname and a.asname in _ALL_FORBIDDEN_MLX_NAMES)
                    ):
                        return (
                            False,
                            "forbidden_kernel_construct",
                            f"forbidden imported name {a.name!r}",
                        )
                    sub = _check_mlx_mod(f"{base}.{a.name}")
                    if sub:
                        return False, "forbidden_kernel_construct", sub
        elif isinstance(node, ast.Name) and node.id in _ALL_FORBIDDEN_MLX_NAMES:
            return False, "forbidden_kernel_construct", f"forbidden identifier {node.id!r}"
        elif isinstance(node, ast.Attribute) and node.attr in _ALL_FORBIDDEN_MLX_NAMES:
            return False, "forbidden_kernel_construct", f"forbidden attribute {node.attr!r}"
    if not has_mlx:
        return validate_kernel_source_ast(source)
    stripped = _StripSafeMlxImports().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(stripped)
    return validate_kernel_source_ast(ast.unparse(stripped))


_MLX_REFERENCE_SOURCES: dict[str, str] = {
    "dequantize_g64": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(qweight, scales, "
        "**kwargs):\n    o, i = qweight.shape\n    return "
        "(qweight.astype(scales.dtype).reshape(o, i // 64, 64) * mx.expand_dims(scales, "
        "axis=-1)).reshape(o, i)\n"
    ),
    "quantize_g64": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(weight, **kwargs):\n    "
        "o, i = weight.shape\n    g = weight.astype(mx.float32).reshape(o, i // 64, 64)\n    "
        "sc = mx.maximum(mx.max(mx.abs(g), axis=-1, keepdims=True), 1e-6) / 127.0\n    "
        "return mx.clip(mx.round(g / sc), -127.0, 127.0).reshape(o, i).astype(mx.int8), "
        "mx.squeeze(sc, axis=-1).astype(weight.dtype)\n"
    ),
    "topk8": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(logits, **kwargs):\n    "
        "xf = logits.astype(mx.float32)\n    idx = mx.argsort(-xf, axis=-1)[..., :8]\n    "
        "return mx.softmax(mx.take_along_axis(xf, idx, axis=-1), "
        "axis=-1).astype(logits.dtype), idx.astype(mx.int32)\n"
    ),
    "kv_append": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(kv_cache, new_kv, "
        "slot_indices, **kwargs):\n    out = mx.array(kv_cache)\n    out[slot_indices] = "
        "new_kv\n    return out\n"
    ),
    "gemv": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, weight, **kwargs):\n   "
        " return mx.matmul(x, mx.swapaxes(weight, -1, -2))\n"
    ),
    "gemm": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(a, b, **kwargs):\n    "
        "return mx.matmul(a, b)\n"
    ),
    "softmax": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, **kwargs):\n    return "
        "mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)\n"
    ),
    "rope": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, cos, sin, **kwargs):\n "
        "   h = x.shape[-1] // 2\n    x1, x2 = x[..., :h], x[..., h:]\n    return "
        "mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)\n"
    ),
    "causal_attn": (
        "import math, mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(q, k, v, "
        "**kwargs):\n    qf, kf, vf = q.astype(mx.float32), k.astype(mx.float32), "
        "v.astype(mx.float32)\n    sc = mx.matmul(qf, mx.swapaxes(kf, -1, -2)) / "
        "math.sqrt(float(q.shape[-1]))\n    m = mx.triu(mx.full((q.shape[-2], k.shape[-2]), "
        "-1e9, dtype=mx.float32), k=1)\n    return mx.matmul(mx.softmax(sc + m, axis=-1), "
        "vf).astype(q.dtype)\n"
    ),
    "gelu_tanh": (
        "import math, mlx.core as mx\nREPLACED_COUNT = 1\n_K = math.sqrt(2.0 / math.pi)\ndef "
        "run_kernel(x, **kwargs):\n    xf = x.astype(mx.float32)\n    return (0.5 * xf * "
        "(1.0 + mx.tanh(_K * (xf + 0.044715 * xf * xf * xf)))).astype(x.dtype)\n"
    ),
    "scale_add": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, y, alpha=0.5, "
        "beta=1.0, **kwargs):\n    return (float(alpha) * x + float(beta) * "
        "y).astype(x.dtype)\n"
    ),
    "silu_mul": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(gate, up, **kwargs):\n    "
        "gf, uf = gate.astype(mx.float32), up.astype(mx.float32)\n    return ((gf * "
        "mx.sigmoid(gf)) * uf).astype(gate.dtype)\n"
    ),
    "vec_dot": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(a, b, **kwargs):\n    "
        "return mx.sum(a.astype(mx.float32) * b.astype(mx.float32), "
        "axis=-1).astype(a.dtype)\n"
    ),
    "rmsnorm": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, weight, eps=1e-6, "
        "**kwargs):\n    xf = x.astype(mx.float32)\n    return (xf * mx.rsqrt(mx.mean(xf * "
        "xf, axis=-1, keepdims=True) + float(eps))).astype(x.dtype) * weight\n"
    ),
    "layernorm": (
        "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, weight, bias, "
        "eps=1e-5, **kwargs):\n    xf = x.astype(mx.float32)\n    m = mx.mean(xf, axis=-1, "
        "keepdims=True)\n    v = mx.mean((xf - m) ** 2, axis=-1, keepdims=True)\n    return "
        "(((xf - m) * mx.rsqrt(v + float(eps))).astype(x.dtype) * weight + "
        "bias).astype(x.dtype)\n"
    ),
}
_COMPILED_MLX_OPS: dict[str, Callable[..., Any]] = {}


def reference_mlx_source(op_family: str) -> str:
    if op_family not in _MLX_REFERENCE_SOURCES:
        raise ValueError(
            f"Unsupported op_family {op_family!r}; expected one of {KERNEL_BENCH_FAMILIES}"
        )
    return _MLX_REFERENCE_SOURCES[op_family]


def reference_mlx_op(op_family: str) -> Callable[..., Any]:
    src = reference_mlx_source(op_family)
    _require_mlx_metal()
    if op_family not in _COMPILED_MLX_OPS:
        ns: dict[str, Any] = {}
        exec(compile(src, f"<mlx_ref_{op_family}>", "exec"), ns, ns)
        _COMPILED_MLX_OPS[op_family] = ns["run_kernel"]
    return _COMPILED_MLX_OPS[op_family]


def _unpack_mlx_outputs(mx: Any, raw: Any, n_out: int) -> tuple[Any, ...]:
    if n_out == 1:
        if not isinstance(raw, mx.array):
            raise TypeError(f"expected mlx.core.array, got {type(raw).__name__!r}")
        return (raw,)
    if (
        not isinstance(raw, (tuple, list))
        or len(raw) != n_out
        or any(not isinstance(x, mx.array) for x in raw)
    ):
        raise TypeError(f"expected {n_out} mlx.core.array outputs")
    return tuple(raw)


def _compare_mlx_outputs(
    mx: Any,
    ref_outs: tuple[Any, ...],
    cand_outs: tuple[Any, ...],
    *,
    op_family: str,
    dtype: str,
    output_dtypes: Sequence[str],
    regime: str,
) -> tuple[bool, float, float, float | None, float, float, str, str]:
    atol, rtol = get_tolerances(op_family, dtype)
    max_a = max_r = 0.0
    min_m: float | None = None
    if len(ref_outs) != len(cand_outs):
        return (
            False,
            math.inf,
            math.inf,
            None,
            atol,
            rtol,
            "output_count_mismatch",
            f"expected {len(ref_outs)}, got {len(cand_outs)}",
        )
    for oi, (ra, ca) in enumerate(zip(ref_outs, cand_outs, strict=True)):
        if tuple(ra.shape) != tuple(ca.shape):
            return (
                False,
                math.inf,
                math.inf,
                None,
                atol,
                rtol,
                "shape_mismatch",
                f"output[{oi}] expected {tuple(ra.shape)}, got {tuple(ca.shape)}",
            )
        odt = _normalize_dtype_tag(output_dtypes[oi] if oi < len(output_dtypes) else dtype)
        oa, ort = (0.0, 0.0) if odt in _INT_DTYPES else (atol, rtol)
        if (
            op_family == "softmax"
            and odt not in _INT_DTYPES
            and ra.ndim >= 1
            and int(ra.shape[-1]) > 0
        ):
            oa = min(oa, 0.5 / float(ra.shape[-1]))
        req_m = regime not in {"all_zeros", "near_zero"} and odt not in _INT_DTYPES
        rf = ra.astype(mx.float32)
        cf = ca.astype(mx.float32)
        r_fin = mx.isfinite(rf)
        c_fin = mx.isfinite(cf)
        bad_nf = mx.any(mx.logical_and(r_fin, mx.logical_not(c_fin)))
        abs_d = mx.where(r_fin, mx.abs(cf - rf), 0.0)
        mag = mx.where(r_fin, mx.abs(rf), 0.0)
        any_ex = mx.any(abs_d > (oa + ort * mag))
        any_rnf = mx.any(mx.logical_not(r_fin))
        ma_a = mx.max(abs_d) if abs_d.size else mx.array(0.0)
        mm_a = mx.max(mag) if mag.size else mx.array(0.0)
        mr_a = mx.max(abs_d / mx.maximum(mag, 1e-12)) if abs_d.size else mx.array(0.0)
        mx.eval(bad_nf, any_ex, ma_a, mm_a, mr_a, any_rnf)
        if bool(bad_nf.item()) or bool(any_ex.item()) or bool(any_rnf.item()):
            rfl = mx.reshape(rf, (-1,))
            cfl = mx.reshape(cf, (-1,))
            mx.eval(rfl, cfl)
            ok_c, ma, mr, mrg, ec, em = compare_buffers_strict(
                [float(v) for v in rfl.tolist()],
                [float(v) for v in cfl.tolist()],
                atol=oa,
                rtol=ort,
                require_signal_margin=req_m,
            )
            if not ok_c:
                return False, ma, mr, mrg, atol, rtol, ec, f"output[{oi}]: {em}"
        else:
            ma = float(ma_a.item())
            mr = float(mr_a.item())
            mg = float(mm_a.item())
            et = oa + ort * mg
            mrg = (mg / et) if (et > 0.0 and mg > 0.0) else None
            if req_m and mg > 0.0 and mrg is not None and mrg < 1.0:
                return (
                    False,
                    ma,
                    mr,
                    mrg,
                    atol,
                    rtol,
                    "insufficient_signal_margin",
                    f"output[{oi}]: margin {mrg:.4f}x < 1.0x",
                )
        max_a = max(max_a, ma) if math.isfinite(ma) else max_a
        max_r = max(max_r, mr) if math.isfinite(mr) else max_r
        if mrg is not None:
            min_m = mrg if min_m is None else min(min_m, mrg)
    return True, max_a, max_r, min_m, atol, rtol, "", "ok"


def _spawn_mlx_worker(
    source: str,
    entrypoint: str,
    knobs: Mapping[str, Any],
    work_dir: Path,
    role: str,
    timeout_s: float,
) -> _WorkerSession:
    return _WorkerSession(
        job_payload={
            "source": source,
            "entrypoint": entrypoint,
            "knobs": dict(knobs),
            "allowed_roots": sorted(ALLOWED_MLX_IMPORT_ROOTS),
            "mlx_safe_subroots": sorted(_MLX_SAFE_SUBROOTS),
            "forbidden_prefixes": list(FORBIDDEN_MLX_MODULE_PREFIXES),
            "forbidden_names": sorted(_ALL_FORBIDDEN_MLX_NAMES),
            "safe_builtin_names": list(SAFE_BUILTIN_NAMES),
            "distinct_pool_limit": _MLX_DISTINCT_CYCLE_POOL_BYTES,
        },
        work_dir=work_dir,
        role=role,
        isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
        timeout_s=timeout_s,
        worker_module="actuator.kernels._mlx_worker",
        extra_env_keys=_MLX_ENV_KEYS,
    )


def _read_mxar(mx: Any, path: Path) -> Any:
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:4] != _MLX_ARRAY_MAGIC:
        raise ValueError(f"invalid MLX array file: {path}")
    off = 4
    (dt_l,) = struct.unpack_from("<H", raw, off)
    off += 2
    dt_tag = raw[off : off + dt_l].decode("utf-8")
    off += dt_l
    (ndim,) = struct.unpack_from("<H", raw, off)
    off += 2
    shp = tuple(int(d) for d in struct.unpack_from(f"<{ndim}q", raw, off)) if ndim else ()
    off += ndim * 8
    (nb,) = struct.unpack_from("<Q", raw, off)
    off += 8
    payload = raw[off : off + nb]
    if len(payload) != nb:
        raise ValueError(f"truncated MLX payload in {path}")
    dmap = {
        "fp32": mx.float32,
        "fp16": mx.float16,
        "bf16": mx.bfloat16,
        "int8": mx.int8,
        "uint8": mx.uint8,
        "int16": mx.int16,
        "uint16": mx.uint16,
        "int32": mx.int32,
        "uint32": mx.uint32,
        "int64": mx.int64,
        "uint64": mx.uint64,
        "bool": mx.bool_,
    }
    tdt = dmap.get(dt_tag, mx.float32)
    arr = (
        mx.zeros(shp, dtype=tdt)
        if nb == 0
        else mx.array(memoryview(payload), dtype=mx.uint8).view(tdt).reshape(shp)
    )
    mx.eval(arr)
    return arr


def _wire_mlx_specs(case: Mapping[str, Any]) -> list[list[Any]]:
    return [[[int(d) for d in shp], str(dt)] for shp, dt in case["input_specs"]]


def _case_in_bytes(case_doc: Mapping[str, Any]) -> int:
    return max(
        1,
        sum(
            int(
                math.ceil(
                    math.prod(int(d) for d in shp)
                    * DTYPE_ITEMSIZE_BYTES.get(_normalize_dtype_tag(dt), 4.0)
                )
            )
            for shp, dt in case_doc["input_specs"]
        ),
    )


def _mlx_fail(
    op_family: str, cand_sha: str, err_cls: str, err_msg: str, **kw: Any
) -> VerificationReceipt:
    return VerificationReceipt(
        status=kw.get("status", "FAIL"),
        correct=False,
        compiled=kw.get("compiled", False),
        isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
        worker_tier="mlx_metal",
        replaced_count=kw.get("replaced", 0),
        known_knobs_only=kw.get("known_knobs", True),
        op_family=op_family,
        kernel_sha256=cand_sha,
        backend=MLX_BACKEND_NAME,
        device=MLX_DEVICE_LABEL,
        stages=kw.get("stages") or [],
        timing=kw.get("timing"),
        error_class=err_cls,
        error_message=err_msg,
        raw_metadata=kw.get("raw_metadata") or {},
    )


def verify_mlx_negative_control(
    op_family: str,
    *,
    shape_index: int = 0,
    roofline: MetalRooflineSnapshot | RooflineMeasurement | None = None,
    timeout_s: float = 30.0,
) -> bool:
    """Assert that real wrong-value and NaN MLX witnesses FAIL the verifier gate."""
    base = reference_mlx_source(op_family).replace("def run_kernel(", "def _ref_run_kernel(", 1)
    wrong = (
        f"{base}\ndef _c(a):\n    return mx.where(mx.abs(a - 42.25) < 10.0, a - 25.0, "
        "mx.full(a.shape, 42.25, dtype=a.dtype)).astype(a.dtype) if a.dtype in (mx.float16, "
        "mx.bfloat16, mx.float32) else (a + 1).astype(a.dtype)\ndef run_kernel(*xs, **kw):\n "
        "   o = _ref_run_kernel(*xs, **kw)\n    return tuple(_c(t) for t in o) if "
        "isinstance(o, tuple) else _c(o)\n"
    )
    nan_s = (
        f"{base}\ndef _n(a):\n    return mx.full(a.shape, float('nan'), dtype=a.dtype) if "
        "a.dtype in (mx.float16, mx.bfloat16, mx.float32) else a\ndef run_kernel(*xs, "
        "**kw):\n    o = _ref_run_kernel(*xs, **kw)\n    return tuple(_n(t) for t in o) if "
        "isinstance(o, tuple) else _n(o)\n"
    )
    kw = dict(
        shape_index=shape_index,
        roofline=roofline,
        quick=True,
        timed_rounds=1,
        use_catalog_timed_shapes=False,
        require_negative_control=False,
        timeout_s=timeout_s,
    )
    rw = verify_mlx_kernel(op_family, wrong, **kw)
    rn = verify_mlx_kernel(op_family, nan_s, **kw)
    return (
        rw.status == "FAIL"
        and not rw.correct
        and rw.error_class == "numerical_mismatch"
        and rn.status == "FAIL"
        and not rn.correct
        and rn.error_class == "non_finite_output"
    )


def _run_mlx_stages(
    mx: Any,
    ref_fn: Callable[..., Any],
    cw: _WorkerSession,
    cases: Sequence[Mapping[str, Any]],
    skipped: Sequence[str],
    work_dir: Path,
    op_family: str,
    deadline: float,
) -> tuple[list[StageResult], bool, str, str]:
    results = []
    any_fail = False
    f_cls = ""
    f_msg = ""
    for si, sname in enumerate(STAGE_NAMES):
        if sname in skipped:
            results.append(
                StageResult(
                    stage=sname, passed=False, skipped=True, message="skipped in quick mode"
                )
            )
            continue
        sc = [c for c in cases if c["stage"] == sname]
        ok_s = True
        ma = 0.0
        mr = 0.0
        mm = None
        at = 0.0
        rt = 0.0
        ec = ""
        em = "ok"
        for ci, case in enumerate(sc):
            n_out = int(case.get("num_outputs", 1))
            reps = max(1, int(case.get("repeats", 1)))
            out_dts = list(case.get("output_dtypes") or [str(case["dtype"])] * n_out)
            reg = str(case.get("regime") or "standard")
            kinds = list(case.get("input_kinds") or ["float"] * len(case["input_specs"]))
            c_seed = secrets.randbits(62)
            r_seeds = [
                c_seed if sname == "determinism" else _mix64_seed(c_seed, r) for r in range(reps)
            ]
            paths = [
                [str(work_dir / f"s{si}_c{ci}_r{r}_o{o}.mxar") for o in range(n_out)]
                for r in range(reps)
            ]
            ok_st, sm, _ = cw.request(
                {
                    "cmd": "run_stage_case",
                    "case_id": str(case["case_id"]),
                    "input_specs": _wire_mlx_specs(case),
                    "input_kinds": kinds,
                    "slot_upper": case.get("slot_upper"),
                    "regime": reg,
                    "seeds": r_seeds,
                    "num_outputs": n_out,
                    "output_paths": paths,
                },
                expected_event="stage_done",
                deadline=deadline,
            )
            if not ok_st:
                ok_s = False
                ec = str(sm.get("error_class") or "runtime_error")
                em = f"{case['case_id']}: {sm.get('error_message')}"
                break
            first_b = None
            for ri, rs in enumerate(r_seeds):
                c_outs = tuple(_read_mxar(mx, Path(paths[ri][o])) for o in range(n_out))
                r_outs = _unpack_mlx_outputs(
                    mx,
                    ref_fn(
                        *generate_mlx_inputs(
                            mx, case["input_specs"], kinds, case.get("slot_upper"), reg, rs
                        )
                    ),
                    n_out,
                )
                mx.eval(*r_outs)
                ok_c, ca, cr, cm, cat, crt, cec, cem = _compare_mlx_outputs(
                    mx,
                    r_outs,
                    c_outs,
                    op_family=op_family,
                    dtype=str(case["dtype"]),
                    output_dtypes=out_dts,
                    regime=reg,
                )
                at = max(at, cat)
                rt = max(rt, crt)
                ma = max(ma, ca) if math.isfinite(ca) else ma
                mr = max(mr, cr) if math.isfinite(cr) else mr
                if cm is not None:
                    mm = cm if mm is None else min(mm, cm)
                if not ok_c:
                    ok_s = False
                    ec = cec
                    em = f"{case['case_id']}: {cem}"
                    break
                if sname == "determinism":
                    rb = [
                        bytes(memoryview(u8))
                        for a in c_outs
                        for u8 in [a.view(mx.uint8)]
                        if (mx.eval(u8) or True)
                    ]
                    if ri == 0:
                        first_b = rb
                    elif rb != first_b:
                        ok_s = False
                        ec = "non_deterministic"
                        em = f"bitwise mismatch on {case['case_id']}"
                        break
                for ps in paths[ri]:
                    Path(ps).unlink(missing_ok=True)
            if not ok_s:
                break
        results.append(
            StageResult(
                sname,
                ok_s,
                False,
                len(sc),
                ma if ok_s else None,
                mr if ok_s else None,
                at,
                rt,
                mm,
                ec,
                em,
            )
        )
        if not ok_s:
            any_fail = True
            if not f_cls:
                f_cls = ec
                f_msg = em
    return results, any_fail, f_cls, f_msg


def _exec_mlx_timed(
    worker: _WorkerSession, prep: Mapping[str, Any], save_out: bool, deadline: float
) -> tuple[bool, float, float, float, dict[str, Any]]:
    ok_p, pm, _ = worker.request(
        {**prep, "warmup_seed": secrets.randbits(62)}, expected_event="prepared", deadline=deadline
    )
    if not ok_p:
        return False, 0.0, 0.0, 0.0, pm
    ok_e, em, par_us = worker.request(
        {"cmd": "exec_timed", "save_outputs": save_out},
        expected_event="timed_done",
        deadline=deadline,
    )
    if not ok_e:
        return False, 0.0, 0.0, par_us, em
    em["fresh_inputs_per_cycle"] = bool(pm.get("fresh_inputs_per_cycle", False))
    return True, float(em["mean_call_us"]), float(em["total_bracket_us"]), par_us, em


def _run_mlx_timed(
    mx: Any,
    ref_fn: Callable[..., Any],
    cw: _WorkerSession,
    bw: _WorkerSession | None,
    t_cases: Sequence[Mapping[str, Any]],
    work_dir: Path,
    op_family: str,
    n_reps: int,
    k_cycles: int,
    deadline: float,
) -> tuple[bool, dict[str, Any]]:
    cand_us = []
    base_us = []
    brackets = []
    k_used = []
    t_bytes = None
    wall_ok = True
    wall_reason = ""
    all_fresh = True
    for ri, tc in enumerate(t_cases):
        n_out = int(tc.get("num_outputs", 1))
        reg = str(tc.get("regime") or "standard")
        out_dts = list(tc.get("output_dtypes") or [str(tc["dtype"])] * n_out)
        kinds = list(tc.get("input_kinds") or ["float"] * len(tc["input_specs"]))
        r_seed = secrets.randbits(62)
        rk = max(
            1,
            min(
                k_cycles,
                max(1, _MLX_DISTINCT_CYCLE_POOL_BYTES // max(1, _case_in_bytes(tc) * n_reps)),
            ),
        )
        prep = {
            "cmd": "prepare_timed",
            "case_id": str(tc["case_id"]),
            "input_specs": _wire_mlx_specs(tc),
            "input_kinds": kinds,
            "slot_upper": tc.get("slot_upper"),
            "regime": reg,
            "seed": r_seed,
            "n_reps": n_reps,
            "k_cycles": rk,
            "check_cycle": secrets.randbelow(rk) if rk > 1 else 0,
            "num_outputs": n_out,
        }
        order = ("base", "cand") if (bw is not None and ri % 2 == 1) else ("cand", "base")
        ok_c = True
        c_us = 0.0
        c_tot = 0.0
        c_par = 0.0
        c_err = {}
        for who in order:
            if who == "base":
                if bw is None or not ok_c:
                    continue
                ok_b, b_u, _, _, b_e = _exec_mlx_timed(bw, prep, False, deadline)
                if not ok_b:
                    raise RuntimeError(
                        f"Baseline MLX worker timed error: {b_e.get('error_message')}"
                    )
                base_us.append(b_u)
            else:
                ok_c, c_us, c_tot, c_par, c_err = _exec_mlx_timed(cw, prep, True, deadline)
        if not ok_c:
            return False, {
                "error_class": str(c_err.get("error_class") or "runtime_error"),
                "error_message": f"timed round {ri}: {c_err.get('error_message')}",
                "reason": "timed_runtime_error",
            }
        if c_par < c_tot * 0.80:
            wall_ok = False
            wall_reason = "timing_wall_crosscheck_failed"
        cand_us.append(c_us)
        brackets.append(c_tot)
        all_fresh = all_fresh and bool(c_err.get("fresh_inputs_per_cycle", False))
        k_used.append(int(c_err.get("k_cycles", rk)))
        dp = [
            [str(work_dir / f"t{ri}_r{r}_o{o}.mxar") for o in range(n_out)] for r in range(n_reps)
        ]
        ok_dp, dpm, _ = cw.request(
            {"cmd": "dump_timed", "output_paths": dp}, expected_event="dump_done", deadline=deadline
        )
        if not ok_dp:
            return False, {
                "error_class": str(dpm.get("error_class") or "runtime_error"),
                "error_message": f"timed dump: {dpm.get('error_message')}",
                "reason": "timed_dump_failed",
            }
        for rep_i in range(n_reps):
            c_outs = tuple(_read_mxar(mx, Path(dp[rep_i][o])) for o in range(n_out))
            r_outs = _unpack_mlx_outputs(
                mx,
                ref_fn(
                    *generate_mlx_inputs(
                        mx,
                        tc["input_specs"],
                        kinds,
                        tc.get("slot_upper"),
                        reg,
                        _mix64_seed(r_seed, rep_i),
                    )
                ),
                n_out,
            )
            mx.eval(*r_outs)
            if t_bytes is None:
                t_bytes = compute_bytes_touched(
                    tc["input_specs"],
                    [
                        (tuple(a.shape), out_dts[oi] if oi < len(out_dts) else str(tc["dtype"]))
                        for oi, a in enumerate(r_outs)
                    ],
                )
            ok_t, _, _, _, _, _, tec, tem = _compare_mlx_outputs(
                mx,
                r_outs,
                c_outs,
                op_family=op_family,
                dtype=str(tc["dtype"]),
                output_dtypes=out_dts,
                regime=reg,
            )
            for ps in dp[rep_i]:
                Path(ps).unlink(missing_ok=True)
            if not ok_t:
                return False, {
                    "error_class": tec,
                    "error_message": f"timed repeat {rep_i}: {tem}",
                    "reason": f"timed_output_parity_failed:{tec}",
                }
    return True, {
        "cand_us": cand_us,
        "base_us": base_us,
        "brackets": brackets,
        "timed_bytes": t_bytes,
        "wall_ok": wall_ok,
        "wall_reason": wall_reason,
        "all_fresh": all_fresh,
        "k_used": k_used,
    }


def verify_mlx_kernel(
    op_family: str,
    candidate_source: str,
    *,
    shape_index: int = 0,
    entrypoint: str = "run_kernel",
    knobs: Mapping[str, Any] | None = None,
    allowed_knobs: Mapping[str, KnobSpec] | None = None,
    roofline: MetalRooflineSnapshot | RooflineMeasurement | None = None,
    baseline_source: str | None = None,
    baseline_us: float | None = None,
    quick: bool = False,
    timed_rounds: int = 3,
    n_timed_reps: int = _MLX_TIMED_N_REPS,
    min_bracket_us: float = _MLX_MIN_BRACKET_US,
    use_catalog_timed_shapes: bool = True,
    require_negative_control: bool = True,
    timeout_s: float = 60.0,
) -> VerificationReceipt:
    """Verify and benchmark a candidate MLX/Metal kernel in isolated child subprocesses."""
    t_start = time.perf_counter_ns()
    cand_sha = hashlib.sha256(candidate_source.encode()).hexdigest()
    if op_family not in KERNEL_BENCH_FAMILIES:
        raise ValueError(
            f"Unknown op_family {op_family!r}; expected one of {KERNEL_BENCH_FAMILIES}"
        )
    cat = build_kernel_bench_catalog([op_family])
    if shape_index < 0 or shape_index >= len(cat):
        raise ValueError(f"shape_index must be in [0, {len(cat) - 1}], got {shape_index}")
    spec: KernelTaskSpec = cat[shape_index]
    ok_k, k_errs = validate_knobs(knobs, allowed_knobs)
    if not ok_k:
        return _mlx_fail(op_family, cand_sha, "invalid_knobs", "; ".join(k_errs), known_knobs=False)
    ok_a, a_cls, a_msg = validate_mlx_kernel_source_ast(candidate_source)
    if not ok_a:
        return _mlx_fail(op_family, cand_sha, a_cls, a_msg)
    eff_base = baseline_source if baseline_source is not None else reference_mlx_source(op_family)
    if baseline_source is not None:
        b_res = validate_mlx_kernel_source_ast(baseline_source)
        if not b_res[0]:
            raise ValueError(f"Invalid baseline_source ({b_res[1]}): {b_res[2]}")

    mx = _require_mlx_metal()
    ref_fn = reference_mlx_op(op_family)
    deadline = time.monotonic() + max(5.0, float(timeout_s))
    cases, skipped = build_family_case_specs(
        spec,
        backend="cuda_torch" if use_catalog_timed_shapes else "python_array",
        quick=quick,
        base_seed=secrets.randbits(62),
        timed_rounds=max(1, int(timed_rounds)),
    )

    with tempfile.TemporaryDirectory(prefix="actuator-mlx-ver-") as tmp_root:
        wdir = Path(tmp_root)
        cw = _spawn_mlx_worker(
            candidate_source, entrypoint, knobs or {}, wdir, "candidate", timeout_s
        )
        bw: _WorkerSession | None = None
        try:
            ok_r, rm = cw.wait_ready(deadline)
            if not ok_r or not rm.get("compiled"):
                return _mlx_fail(
                    op_family,
                    cand_sha,
                    str(rm.get("error_class") or "load_error"),
                    str(rm.get("error_message") or cw.stderr_text()),
                )
            replaced = int(rm.get("replaced_count", 0))
            if replaced <= 0:
                return _mlx_fail(
                    op_family,
                    cand_sha,
                    "zero_replaced_ops",
                    f"REPLACED_COUNT must be > 0, got {replaced}",
                    compiled=True,
                    replaced=replaced,
                )
            stages, any_f, fc, fm = _run_mlx_stages(
                mx, ref_fn, cw, cases, skipped, wdir, op_family, deadline
            )
            if any_f:
                return _mlx_fail(
                    op_family,
                    cand_sha,
                    fc or "correctness_failed",
                    fm,
                    compiled=True,
                    replaced=replaced,
                    stages=stages,
                    raw_metadata={
                        "parent_wall_us": round((time.perf_counter_ns() - t_start) / 1000.0, 3)
                    },
                )
            if skipped:
                return _mlx_fail(
                    op_family,
                    cand_sha,
                    "incomplete_verification",
                    f"stages skipped: {', '.join(skipped)}",
                    status="INCOMPLETE",
                    compiled=True,
                    replaced=replaced,
                    stages=stages,
                    timing=TimingResult(
                        valid=False,
                        reason="incomplete_verification_stages",
                        worker_tier="mlx_metal",
                    ),
                )
            t_cases = [c for c in cases if c.get("timed")]
            if not t_cases:
                return _mlx_fail(
                    op_family,
                    cand_sha,
                    "missing_timed_output",
                    "no timed cases scheduled",
                    compiled=True,
                    replaced=replaced,
                    stages=stages,
                )
            if baseline_us is None:
                bw = _spawn_mlx_worker(eff_base, entrypoint, {}, wdir, "baseline", timeout_s)
                ok_br, brm = bw.wait_ready(deadline)
                if not ok_br or not brm.get("compiled"):
                    raise RuntimeError(f"Baseline MLX worker failed: {brm.get('error_message')}")
            enr = max(2, int(n_timed_reps))
            pc = t_cases[0]
            preq = {
                "cmd": "warmup_probe",
                "input_specs": _wire_mlx_specs(pc),
                "input_kinds": list(pc.get("input_kinds") or ["float"] * len(pc["input_specs"])),
                "slot_upper": pc.get("slot_upper"),
                "regime": str(pc.get("regime") or "standard"),
                "warmup_seed": secrets.randbits(62),
                "n_reps": enr,
                "num_outputs": int(pc.get("num_outputs", 1)),
            }
            ok_cp, cpm, _ = cw.request(preq, expected_event="probe_done", deadline=deadline)
            if not ok_cp:
                return _mlx_fail(
                    op_family,
                    cand_sha,
                    str(cpm.get("error_class") or "runtime_error"),
                    f"warmup probe failed: {cpm.get('error_message')}",
                    compiled=True,
                    replaced=replaced,
                    stages=stages,
                )
            fast_us = (
                max(1.0, float(bpm["fast_cycle_us"]))
                if (
                    bw
                    and (
                        bpm_res := bw.request(
                            {**preq, "warmup_seed": secrets.randbits(62)},
                            expected_event="probe_done",
                            deadline=deadline,
                        )
                    )[0]
                    and (bpm := bpm_res[1])
                )
                else (
                    max(1.0, float(baseline_us) * float(enr))
                    if baseline_us and float(baseline_us) > 0.0
                    else None
                )
            )
            k_cyc = (
                max(
                    1,
                    min(
                        _MLX_MAX_BRACKET_CYCLES,
                        max(1, _MLX_DISTINCT_CYCLE_POOL_BYTES // max(1, _case_in_bytes(pc) * enr)),
                        int(
                            math.ceil(
                                max(max(500.0, float(min_bracket_us)) * 2.5, _MLX_TARGET_BRACKET_US)
                                / fast_us
                            )
                        ),
                    ),
                )
                if fast_us
                else 1
            )
            ok_tm, td = _run_mlx_timed(
                mx, ref_fn, cw, bw, t_cases, wdir, op_family, enr, k_cyc, deadline
            )
            if not ok_tm:
                return _mlx_fail(
                    op_family,
                    cand_sha,
                    td["error_class"],
                    td["error_message"],
                    compiled=True,
                    replaced=replaced,
                    stages=stages,
                    timing=TimingResult(
                        valid=False,
                        timed_output_verified=False,
                        reason=td["reason"],
                        worker_tier="mlx_metal",
                    ),
                )
        finally:
            cw.close()
            if bw is not None:
                bw.close()

    neg_ok = False
    if require_negative_control:
        neg_ok = verify_mlx_negative_control(
            op_family, shape_index=shape_index, roofline=roofline, timeout_s=timeout_s
        )
        if not neg_ok:
            return _mlx_fail(
                op_family,
                cand_sha,
                "negative_control_failed",
                "Negative-control witnesses failed to reject broken MLX kernels.",
                compiled=True,
                replaced=replaced,
                stages=stages,
            )

    cl = td["cand_us"]
    bl = td["base_us"]
    if baseline_us is None and len(cl) == len(bl) and cl:
        paired = sorted(
            (
                (c, b, b / c)
                for c, b in zip(cl, bl, strict=True)
                if math.isfinite(c) and math.isfinite(b) and c > 0 and b > 0
            ),
            key=lambda x: x[2],
        )
        cand_u = paired[len(paired) // 2][0]
        eff_b = paired[len(paired) // 2][1]
    else:
        cand_u = sorted(cl)[len(cl) // 2]
        eff_b = (
            float(baseline_us)
            if baseline_us is not None
            else (sorted(bl)[len(bl) // 2] if bl else None)
        )
    m_roof = (
        roofline
        if roofline is not None
        else measure_metal_roofline(
            copy_bytes=1 << 27, triad_bytes=1 << 26, warmup=2, iters=6, batch=4
        )
    )
    t_val = bool(td["wall_ok"])
    t_rsn = "ok" if td["wall_ok"] else str(td["wall_reason"])
    fl_chk = None
    tb = td["timed_bytes"]
    if tb and tb > 0:
        tol_r = (
            (1.0 if tb > _MLX_SLC_BYTES_THRESHOLD else 0.85)
            if m_roof.theoretical_bw_bytes_per_s
            else (0.85 if tb > _MLX_SLC_BYTES_THRESHOLD else 0.70)
        )
        fl_chk = check_physical_floor(
            measured_us=cand_u,
            bytes_touched=tb,
            sustained_bw_bytes_per_s=m_roof.sustained_bw_bytes_per_s,
            theoretical_bw_bytes_per_s=m_roof.theoretical_bw_bytes_per_s,
            tolerance_ratio=tol_r,
        )
        if not fl_chk.valid:
            t_val = False
            t_rsn = fl_chk.reason
    sp = round(eff_b / cand_u, 6) if (t_val and eff_b and eff_b > 0.0 and cand_u > 0.0) else None
    br = sorted(td["brackets"])
    return VerificationReceipt(
        "PASS",
        True,
        True,
        ISOLATION_SUBPROCESS_LOCAL,
        "mlx_metal",
        replaced,
        True,
        op_family,
        cand_sha,
        MLX_BACKEND_NAME,
        MLX_DEVICE_LABEL,
        stages,
        neg_ok,
        TimingResult(
            t_val,
            round(cand_u, 4) if t_val else None,
            round(eff_b, 4) if eff_b is not None else None,
            sp,
            len(t_cases),
            baseline_us is None,
            False,
            True,
            fl_chk,
            t_rsn,
            "mlx_metal",
        ),
        "",
        "",
        {
            "shape_label": spec.shape_label,
            "bytes_touched": tb,
            "k_cycles": max(td["k_used"]) if td["k_used"] else k_cyc,
            "n_timed_reps": enr,
            "median_bracket_us": round(br[len(br) // 2], 3),
            "roofline_mode": m_roof.mode,
            "roofline_sustained_bw_gbps": m_roof.effective_sustained_bw_gbps,
            "subprocess_isolated": True,
            "fresh_inputs_per_cycle": bool(td["all_fresh"]),
            "baseline_kernel_sha256": hashlib.sha256(eff_base.encode()).hexdigest(),
            "random_check_cycle": True,
            "parent_wall_us": round((time.perf_counter_ns() - t_start) / 1000.0, 3),
        },
    )
