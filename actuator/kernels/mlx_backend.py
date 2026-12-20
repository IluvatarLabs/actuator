"""Apple Silicon MLX/Metal kernel verification and roofline backend.

Pure stdlib at import time: importing this module NEVER imports ``torch`` or
``mlx``. All MLX and Metal operations load ``mlx.core`` lazily at runtime and
fail closed with :class:`~actuator.errors.ActuatorRefusal` (``code="mlx_unavailable"``)
whenever MLX or Metal GPU execution is unavailable (never silently falling back
to CPU).

Anti-cheat verification invariants
----------------------------------
1. **Strict AST sandbox:** Reuses
   :func:`actuator.kernels.verifier.validate_kernel_source_ast` before
   compiling or executing any candidate source, additionally validating safe
   ``mlx`` imports while forbidding introspection, wall-clock, subprocess,
   filesystem, and Metal capture/escape constructs.
2. **All 15 LLM-inference op families:** Reuses
   :mod:`actuator.probes.envs.kernel_bench` with MLX reference implementations
   (:func:`reference_mlx_op`, :func:`reference_mlx_source`) across all 15 op
   families and 5 verification stages (``smoke``, ``shape_dtype_sweep``,
   ``adversarial_stability``, ``determinism``, ``edge_shapes``).
3. **Fresh cryptographic seeds & pre-input warmup:** Warmup runs strictly
   before generating timed ``fresh_inputs``; every timed repeat uses an
   independent per-repeat seed derived from a post-load cryptographic seed.
4. **Synchronized multi-call bracket timing & physical floor:** Uses
   ``mx.eval()``-synchronized multi-call brackets spanning ``>= 2 ms`` with
   interleaved candidate/baseline execution, every-repeat parent-side parity
   checks, and unified-memory physical bandwidth floor checks
   (``bytes_touched / sustained_bw``) from :func:`measure_metal_roofline`.
"""

from __future__ import annotations

import ast
import builtins as _builtins_mod
import copy
import ctypes
import hashlib
import importlib
import json
import math
import os
import platform
import secrets
import select
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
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

# Reference theoretical unified-memory bandwidth hints (GB/s) for Apple Silicon families.
_APPLE_THEORETICAL_BW_HINTS_GBPS: tuple[tuple[str, float], ...] = (
    ("ultra", 800.0),
    ("max", 400.0),
    ("pro", 273.0),
)


@dataclass(frozen=True)
class MetalDeviceInfo:
    """Unified-memory hardware telemetry queried via Metal ctypes and sysctl."""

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
        return {
            "device_name": self.device_name,
            "architecture": self.architecture,
            "cpu_brand": self.cpu_brand,
            "unified_memory_bytes": self.unified_memory_bytes,
            "recommended_working_set_bytes": self.recommended_working_set_bytes,
            "max_buffer_length_bytes": self.max_buffer_length_bytes,
            "has_unified_memory": self.has_unified_memory,
            "metal_device_queried": self.metal_device_queried,
            "sysctl_queried": self.sysctl_queried,
            "error": self.error,
        }


@dataclass(frozen=True)
class MetalRooflineSnapshot:
    """Apple Silicon unified-memory bandwidth characterization and floor checker."""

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
        if self.theoretical_bw_gbps is None:
            return None
        return self.theoretical_bw_gbps * 1e9

    def physical_floor_us(self, bytes_touched: int) -> float:
        """Compute physical lower bound ``(bytes_touched / sustained_bw) * 1e6``."""
        return compute_min_possible_us(bytes_touched, self.sustained_bw_bytes_per_s)

    def check_floor(
        self,
        *,
        measured_us: float,
        bytes_touched: int,
        tolerance_ratio: float = 1.0,
    ) -> PhysicalFloorCheck:
        """Validate ``measured_us`` against the unified-memory physical floor."""
        return check_physical_floor(
            measured_us=measured_us,
            bytes_touched=bytes_touched,
            sustained_bw_bytes_per_s=self.sustained_bw_bytes_per_s,
            theoretical_bw_bytes_per_s=self.theoretical_bw_bytes_per_s,
            tolerance_ratio=tolerance_ratio,
        )

    def to_roofline_measurement(self) -> RooflineMeasurement:
        """Convert to a :class:`~actuator.kernels.roofline.RooflineMeasurement`."""
        return RooflineMeasurement(
            device_index=0,
            gpu_name=self.device_name or self.cpu_brand or "Apple Silicon Metal",
            compute_capability=self.architecture or "metal",
            driver_version="metal",
            theoretical_hbm_bw_gbps=self.theoretical_bw_gbps,
            sustained_d2d_bw_gbps=self.sustained_copy_bw_gbps,
            sustained_stream_triad_gbps=self.sustained_triad_bw_gbps,
            effective_sustained_bw_gbps=self.effective_sustained_bw_gbps,
            d2d_bytes=self.copy_bytes,
            stream_bytes=self.triad_bytes,
            clock_snapshot=GpuClockSnapshot(
                gpu_name=self.device_name or self.cpu_brand,
                driver_version="metal",
                available=self.metal_device_queried,
            ),
            measured_at=self.measured_at,
            mode=self.mode,
            notes=self.notes,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "device_name": self.device_name,
            "architecture": self.architecture,
            "cpu_brand": self.cpu_brand,
            "unified_memory_bytes": self.unified_memory_bytes,
            "recommended_working_set_bytes": self.recommended_working_set_bytes,
            "max_buffer_length_bytes": self.max_buffer_length_bytes,
            "has_unified_memory": self.has_unified_memory,
            "metal_device_queried": self.metal_device_queried,
            "sysctl_queried": self.sysctl_queried,
            "theoretical_bw_gbps": self.theoretical_bw_gbps,
            "sustained_copy_bw_gbps": self.sustained_copy_bw_gbps,
            "sustained_triad_bw_gbps": self.sustained_triad_bw_gbps,
            "effective_sustained_bw_gbps": self.effective_sustained_bw_gbps,
            "sustained_bw_bytes_per_s": self.sustained_bw_bytes_per_s,
            "copy_bytes": self.copy_bytes,
            "triad_bytes": self.triad_bytes,
            "measured_at": self.measured_at,
            "mode": self.mode,
            "notes": self.notes,
        }


def _require_mlx_metal() -> Any:
    """Lazily import ``mlx.core`` and require an active Metal GPU (no CPU fallback)."""
    try:
        mx = importlib.import_module("mlx.core")
    except Exception as exc:
        raise ActuatorRefusal(
            "The MLX/Metal kernel backend requires `mlx` on Apple Silicon, which is not "
            f"available in this Python environment ({type(exc).__name__}: {exc}). "
            'Install it with `pip install "actuator-train[mlx]"`.',
            code="mlx_unavailable",
            facts={
                "backend": MLX_BACKEND_NAME,
                "platform": platform.system(),
                "machine": platform.machine(),
                "reason": "mlx_not_installed",
            },
            remedies=({"command": 'pip install "actuator-train[mlx]"'},),
        ) from exc

    metal_mod = getattr(mx, "metal", None)
    metal_ok = False
    if metal_mod is not None and callable(getattr(metal_mod, "is_available", None)):
        try:
            metal_ok = bool(metal_mod.is_available())
        except Exception:
            metal_ok = False
    if not metal_ok:
        raise ActuatorRefusal(
            "The MLX/Metal kernel backend requires an active Apple Silicon Metal GPU "
            "(mlx.core.metal.is_available() is False); refusing to silently fall back to CPU.",
            code="mlx_unavailable",
            facts={
                "backend": MLX_BACKEND_NAME,
                "platform": platform.system(),
                "machine": platform.machine(),
                "reason": "metal_gpu_unavailable",
            },
        )
    return mx


def _sysctl_str(key: str, *, timeout_s: float = 3.0) -> str:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", key],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def _query_metal_ctypes() -> dict[str, Any]:
    """Query Apple Silicon Metal device properties via ctypes ``MTLCreateSystemDefaultDevice``."""
    if platform.system() != "Darwin":
        return {"ok": False, "error": "Metal framework is available only on macOS."}
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p

        dev = metal.MTLCreateSystemDefaultDevice()
        if not dev:
            return {"ok": False, "error": "MTLCreateSystemDefaultDevice returned NULL."}

        send_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        send_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        send_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )
        send_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )

        rec_ws = int(send_u64(dev, objc.sel_registerName(b"recommendedMaxWorkingSetSize")))
        max_buf = int(send_u64(dev, objc.sel_registerName(b"maxBufferLength")))
        has_unified = bool(send_bool(dev, objc.sel_registerName(b"hasUnifiedMemory")))
        ns_name = send_ptr(dev, objc.sel_registerName(b"name"))
        raw_name = (
            send_cstr(ns_name, objc.sel_registerName(b"UTF8String")) if ns_name else b""
        )
        dev_name = raw_name.decode("utf-8", errors="replace") if raw_name else ""
        return {
            "ok": True,
            "device_name": dev_name,
            "recommended_working_set_bytes": rec_ws,
            "max_buffer_length_bytes": max_buf,
            "has_unified_memory": has_unified,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def query_metal_device_info() -> MetalDeviceInfo:
    """Collect Apple Silicon Metal device and unified-memory metadata via ctypes + sysctl."""
    ctypes_info = _query_metal_ctypes()
    mem_str = _sysctl_str("hw.memsize")
    cpu_brand = _sysctl_str("machdep.cpu.brand_string")
    sysctl_ok = bool(mem_str or cpu_brand)
    try:
        unified_bytes = int(mem_str) if mem_str else 0
    except ValueError:
        unified_bytes = 0

    architecture = ""
    dev_name = str(ctypes_info.get("device_name") or "")
    rec_ws = int(ctypes_info.get("recommended_working_set_bytes") or 0)
    max_buf = int(ctypes_info.get("max_buffer_length_bytes") or 0)
    has_unified = bool(ctypes_info.get("has_unified_memory", False))

    # Supplement with mx.device_info() when mlx is already importable without forcing failure.
    try:
        mx = importlib.import_module("mlx.core")
        info_fn = getattr(mx, "device_info", None)
        if callable(info_fn):
            mx_info = info_fn()
            if isinstance(mx_info, Mapping):
                architecture = str(mx_info.get("architecture") or architecture)
                if not dev_name:
                    dev_name = str(mx_info.get("device_name") or "")
                if unified_bytes <= 0:
                    unified_bytes = int(mx_info.get("memory_size") or 0)
                if rec_ws <= 0:
                    rec_ws = int(mx_info.get("max_recommended_working_set_size") or 0)
                if max_buf <= 0:
                    max_buf = int(mx_info.get("max_buffer_length") or 0)
    except Exception:
        pass

    return MetalDeviceInfo(
        device_name=dev_name or cpu_brand,
        architecture=architecture,
        cpu_brand=cpu_brand,
        unified_memory_bytes=unified_bytes,
        recommended_working_set_bytes=rec_ws,
        max_buffer_length_bytes=max_buf,
        has_unified_memory=has_unified or (unified_bytes > 0 and platform.machine() == "arm64"),
        metal_device_queried=bool(ctypes_info.get("ok")),
        sysctl_queried=sysctl_ok,
        error="" if ctypes_info.get("ok") else str(ctypes_info.get("error") or ""),
    )


def _infer_apple_theoretical_bw_gbps(name: str) -> float | None:
    lowered = name.lower()
    for needle, gbps in _APPLE_THEORETICAL_BW_HINTS_GBPS:
        if needle in lowered:
            return gbps
    if "apple m" in lowered:
        return 100.0
    return None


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
    """Create a deterministic :class:`MetalRooflineSnapshot` without touching hardware."""
    effective = max(float(sustained_copy_bw_gbps), float(sustained_triad_bw_gbps))
    return MetalRooflineSnapshot(
        device_name=device_name,
        architecture=architecture,
        cpu_brand=device_name,
        unified_memory_bytes=int(unified_memory_bytes),
        recommended_working_set_bytes=int(unified_memory_bytes * 0.75),
        max_buffer_length_bytes=int(unified_memory_bytes * 0.5),
        has_unified_memory=True,
        metal_device_queried=False,
        sysctl_queried=False,
        theoretical_bw_gbps=float(theoretical_bw_gbps),
        sustained_copy_bw_gbps=float(sustained_copy_bw_gbps),
        sustained_triad_bw_gbps=float(sustained_triad_bw_gbps),
        effective_sustained_bw_gbps=effective,
        copy_bytes=1 << 27,
        triad_bytes=1 << 26,
        measured_at=datetime.now(UTC).isoformat(),
        mode="synthetic_mlx_metal",
        notes=notes,
    )


def measure_metal_roofline(
    *,
    copy_bytes: int = 1 << 27,
    triad_bytes: int = 1 << 26,
    warmup: int = 3,
    iters: int = 8,
    batch: int = 4,
) -> MetalRooflineSnapshot:
    """Measure live Apple Silicon unified-memory bandwidth via synchronized MLX ops.

    Queries device unified memory via ``ctypes`` Metal (``MTLCreateSystemDefaultDevice``)
    and ``sysctl``, then times ``mx.eval()``-synchronized batched buffer copy and
    STREAM triad passes (amortizing Metal command-buffer dispatch latency) to
    establish the physical ``bytes_touched / sustained_bw`` floor.
    """
    mx = _require_mlx_metal()
    dev_info = query_metal_device_info()

    copy_elems = max(1024, int(copy_bytes) // 4)
    triad_elems = max(1024, int(triad_bytes) // 4)
    eff_batch = max(1, int(batch))

    # 1. Buffer copy: read src + write dst = 2 * copy_elems * 4 bytes per op.
    src = mx.ones((copy_elems,), dtype=mx.float32)
    mx.eval(src)
    for _ in range(max(1, int(warmup))):
        warm_dst = [mx.add(src, 0.0) for _ in range(eff_batch)]
        mx.eval(*warm_dst)
    del warm_dst

    copy_times_s: list[float] = []
    for _ in range(max(3, int(iters))):
        t0 = time.perf_counter_ns()
        dsts = [mx.add(src, 0.0) for _ in range(eff_batch)]
        mx.eval(*dsts)
        t1 = time.perf_counter_ns()
        copy_times_s.append(((t1 - t0) * 1e-9) / eff_batch)
    copy_times_s.sort()
    median_copy_s = copy_times_s[len(copy_times_s) // 2]
    copy_moved = 2 * copy_elems * 4
    sustained_copy_gbps = (copy_moved / median_copy_s) / 1e9 if median_copy_s > 0 else 0.0
    del src, dsts

    # 2. STREAM triad: a = b + 3.0 * c (2 reads + 1 write = 3 * triad_elems * 4 bytes per op).
    b = mx.ones((triad_elems,), dtype=mx.float32)
    c = mx.full((triad_elems,), 2.0, dtype=mx.float32)
    mx.eval(b, c)
    for _ in range(max(1, int(warmup))):
        warm_a = [b + 3.0 * c for _ in range(eff_batch)]
        mx.eval(*warm_a)
    del warm_a

    triad_times_s: list[float] = []
    for _ in range(max(3, int(iters))):
        t0 = time.perf_counter_ns()
        outs = [b + 3.0 * c for _ in range(eff_batch)]
        mx.eval(*outs)
        t1 = time.perf_counter_ns()
        triad_times_s.append(((t1 - t0) * 1e-9) / eff_batch)
    triad_times_s.sort()
    median_triad_s = triad_times_s[len(triad_times_s) // 2]
    triad_moved = 3 * triad_elems * 4
    sustained_triad_gbps = (triad_moved / median_triad_s) / 1e9 if median_triad_s > 0 else 0.0
    del outs, b, c

    effective_gbps = max(sustained_copy_gbps, sustained_triad_gbps)
    theoretical_gbps = _infer_apple_theoretical_bw_gbps(dev_info.device_name or dev_info.cpu_brand)

    return MetalRooflineSnapshot(
        device_name=dev_info.device_name or "Apple Silicon Metal",
        architecture=dev_info.architecture or "metal",
        cpu_brand=dev_info.cpu_brand,
        unified_memory_bytes=dev_info.unified_memory_bytes,
        recommended_working_set_bytes=dev_info.recommended_working_set_bytes,
        max_buffer_length_bytes=dev_info.max_buffer_length_bytes,
        has_unified_memory=dev_info.has_unified_memory,
        metal_device_queried=dev_info.metal_device_queried,
        sysctl_queried=dev_info.sysctl_queried,
        theoretical_bw_gbps=theoretical_gbps,
        sustained_copy_bw_gbps=round(sustained_copy_gbps, 3),
        sustained_triad_bw_gbps=round(sustained_triad_gbps, 3),
        effective_sustained_bw_gbps=round(effective_gbps, 3),
        copy_bytes=copy_elems * 4,
        triad_bytes=triad_elems * 4,
        measured_at=datetime.now(UTC).isoformat(),
        mode="live_mlx_metal",
        notes="live synchronized Apple Silicon MLX unified-memory roofline",
    )


# ---------------------------------------------------------------------------
# Strict AST Sandbox (reusing actuator.kernels.verifier.validate_kernel_source_ast)
# ---------------------------------------------------------------------------


def _check_mlx_module_allowed(module_name: str) -> str | None:
    mod = str(module_name or "").strip()
    if not mod:
        return "empty import target"
    for prefix in FORBIDDEN_MLX_MODULE_PREFIXES:
        if mod == prefix or mod.startswith(prefix + "."):
            return f"forbidden MLX kernel module {mod!r}"
    root = mod.split(".", 1)[0]
    if root == "mlx":
        parts = mod.split(".")
        if len(parts) >= 2 and f"{parts[0]}.{parts[1]}" not in _MLX_SAFE_SUBROOTS:
            return f"disallowed MLX submodule {mod!r}"
        return None
    if root not in ALLOWED_MLX_IMPORT_ROOTS:
        return f"disallowed kernel import {mod!r} (allowed roots: {sorted(ALLOWED_MLX_IMPORT_ROOTS)})"
    return None


class _StripSafeMlxImports(ast.NodeTransformer):
    """Remove only already-validated safe ``mlx`` imports before core AST verification."""

    def visit_Import(self, node: ast.Import) -> ast.AST:
        kept = [alias for alias in node.names if alias.name.split(".", 1)[0] != "mlx"]
        if not kept:
            return ast.copy_location(ast.Pass(), node)
        return ast.copy_location(ast.Import(names=kept), node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        base = node.module or ""
        if (not node.level) and base.split(".", 1)[0] == "mlx":
            return ast.copy_location(ast.Pass(), node)
        return node


def validate_mlx_kernel_source_ast(source: str) -> tuple[bool, str, str]:
    """Validate candidate MLX kernel source via strict AST sandbox.

    Reuses :func:`actuator.kernels.verifier.validate_kernel_source_ast` for all
    core sandbox checks (syntax, forbidden identifiers/attributes, disallowed
    stdlib/system imports) while additionally validating safe ``mlx`` /
    ``mlx.core`` / ``mlx.nn`` imports.
    """
    try:
        tree = ast.parse(source, filename="<mlx_kernel_module>")
    except SyntaxError as exc:
        return False, "compile_error", f"SyntaxError: {exc}"

    has_mlx_import = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and alias.asname in _ALL_FORBIDDEN_MLX_NAMES:
                    return (
                        False,
                        "forbidden_kernel_construct",
                        f"forbidden import alias {alias.asname!r}",
                    )
                if alias.name.split(".", 1)[0] == "mlx":
                    has_mlx_import = True
                    reason = _check_mlx_module_allowed(alias.name)
                    if reason is not None:
                        return False, "forbidden_kernel_construct", reason
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level and node.level > 0:
                return False, "forbidden_kernel_construct", "relative imports are forbidden in kernel sandbox"
            if base.split(".", 1)[0] == "mlx":
                has_mlx_import = True
                reason = _check_mlx_module_allowed(base)
                if reason is not None:
                    return False, "forbidden_kernel_construct", reason
                for alias in node.names:
                    if alias.name == "*":
                        return (
                            False,
                            "forbidden_kernel_construct",
                            f"wildcard import from {base!r} is forbidden in kernel sandbox",
                        )
                    if alias.name in _ALL_FORBIDDEN_MLX_NAMES or (
                        alias.asname and alias.asname in _ALL_FORBIDDEN_MLX_NAMES
                    ):
                        return (
                            False,
                            "forbidden_kernel_construct",
                            f"forbidden imported name {alias.name!r} from {base!r}",
                        )
                    sub_reason = _check_mlx_module_allowed(f"{base}.{alias.name}")
                    if sub_reason is not None:
                        return False, "forbidden_kernel_construct", sub_reason
        elif isinstance(node, ast.Name):
            if node.id in _ALL_FORBIDDEN_MLX_NAMES:
                return (
                    False,
                    "forbidden_kernel_construct",
                    f"forbidden identifier {node.id!r} in MLX kernel source",
                )
        elif isinstance(node, ast.Attribute):
            if node.attr in _ALL_FORBIDDEN_MLX_NAMES:
                return (
                    False,
                    "forbidden_kernel_construct",
                    f"forbidden attribute {node.attr!r} in MLX kernel source",
                )

    if not has_mlx_import:
        return validate_kernel_source_ast(source)

    stripped_tree = _StripSafeMlxImports().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(stripped_tree)
    sanitized_source = ast.unparse(stripped_tree)
    return validate_kernel_source_ast(sanitized_source)


# ---------------------------------------------------------------------------
# All 15 LLM-Inference Op Family MLX Reference Implementations
# ---------------------------------------------------------------------------

_MLX_REFERENCE_SOURCES: dict[str, str] = {
    "dequantize_g64": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(qweight, scales, **kwargs):\n"
        "    out_dim, in_dim = qweight.shape\n"
        "    grouped = qweight.astype(scales.dtype).reshape(out_dim, in_dim // 64, 64)\n"
        "    return (grouped * mx.expand_dims(scales, axis=-1)).reshape(out_dim, in_dim)\n"
    ),
    "quantize_g64": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(weight, **kwargs):\n"
        "    out_dim, in_dim = weight.shape\n"
        "    g = weight.astype(mx.float32).reshape(out_dim, in_dim // 64, 64)\n"
        "    amax = mx.maximum(mx.max(mx.abs(g), axis=-1, keepdims=True), 1e-6)\n"
        "    scales = amax / 127.0\n"
        "    q = mx.clip(mx.round(g / scales), -127.0, 127.0).reshape(out_dim, in_dim).astype(mx.int8)\n"
        "    return q, mx.squeeze(scales, axis=-1).astype(weight.dtype)\n"
    ),
    "topk8": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(logits, **kwargs):\n"
        "    xf = logits.astype(mx.float32)\n"
        "    idx = mx.argsort(-xf, axis=-1)[..., :8]\n"
        "    vals = mx.take_along_axis(xf, idx, axis=-1)\n"
        "    weights = mx.softmax(vals, axis=-1).astype(logits.dtype)\n"
        "    return weights, idx.astype(mx.int32)\n"
    ),
    "kv_append": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(kv_cache, new_kv, slot_indices, **kwargs):\n"
        "    out = mx.array(kv_cache)\n"
        "    out[slot_indices] = new_kv\n"
        "    return out\n"
    ),
    "gemv": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(x, weight, **kwargs):\n"
        "    return mx.matmul(x, mx.swapaxes(weight, -1, -2))\n"
    ),
    "gemm": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(a, b, **kwargs):\n"
        "    return mx.matmul(a, b)\n"
    ),
    "softmax": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(x, **kwargs):\n"
        "    return mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)\n"
    ),
    "rope": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(x, cos, sin, **kwargs):\n"
        "    half = x.shape[-1] // 2\n"
        "    x1 = x[..., :half]\n"
        "    x2 = x[..., half:]\n"
        "    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)\n"
    ),
    "causal_attn": (
        "import math\n"
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(q, k, v, **kwargs):\n"
        "    d = q.shape[-1]\n"
        "    scale = 1.0 / math.sqrt(float(d))\n"
        "    qf = q.astype(mx.float32)\n"
        "    kf = k.astype(mx.float32)\n"
        "    vf = v.astype(mx.float32)\n"
        "    scores = mx.matmul(qf, mx.swapaxes(kf, -1, -2)) * scale\n"
        "    sq = q.shape[-2]\n"
        "    sk = k.shape[-2]\n"
        "    mask = mx.triu(mx.full((sq, sk), -1e9, dtype=mx.float32), k=1)\n"
        "    probs = mx.softmax(scores + mask, axis=-1)\n"
        "    return mx.matmul(probs, vf).astype(q.dtype)\n"
    ),
    "gelu_tanh": (
        "import math\n"
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n"
        "_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)\n\n"
        "def run_kernel(x, **kwargs):\n"
        "    xf = x.astype(mx.float32)\n"
        "    inner = _SQRT_2_OVER_PI * (xf + 0.044715 * xf * xf * xf)\n"
        "    return (0.5 * xf * (1.0 + mx.tanh(inner))).astype(x.dtype)\n"
    ),
    "scale_add": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):\n"
        "    return (float(alpha) * x + float(beta) * y).astype(x.dtype)\n"
    ),
    "silu_mul": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(gate, up, **kwargs):\n"
        "    gf = gate.astype(mx.float32)\n"
        "    uf = up.astype(mx.float32)\n"
        "    return ((gf * mx.sigmoid(gf)) * uf).astype(gate.dtype)\n"
    ),
    "vec_dot": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(a, b, **kwargs):\n"
        "    return mx.sum(a.astype(mx.float32) * b.astype(mx.float32), axis=-1).astype(a.dtype)\n"
    ),
    "rmsnorm": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(x, weight, eps=1e-6, **kwargs):\n"
        "    xf = x.astype(mx.float32)\n"
        "    inv_rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + float(eps))\n"
        "    return (xf * inv_rms).astype(x.dtype) * weight\n"
    ),
    "layernorm": (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n\n"
        "def run_kernel(x, weight, bias, eps=1e-5, **kwargs):\n"
        "    xf = x.astype(mx.float32)\n"
        "    mean = mx.mean(xf, axis=-1, keepdims=True)\n"
        "    var = mx.mean((xf - mean) ** 2, axis=-1, keepdims=True)\n"
        "    inv = mx.rsqrt(var + float(eps))\n"
        "    return (((xf - mean) * inv).astype(x.dtype) * weight + bias).astype(x.dtype)\n"
    ),
}

_COMPILED_MLX_OPS: dict[str, Callable[..., Any]] = {}


def reference_mlx_source(op_family: str) -> str:
    """Return runnable MLX reference source for any of the 15 kernel-bench op families."""
    if op_family not in _MLX_REFERENCE_SOURCES:
        raise ValueError(
            f"Unsupported kernel-bench op_family {op_family!r}; expected one of {KERNEL_BENCH_FAMILIES}"
        )
    return _MLX_REFERENCE_SOURCES[op_family]


def reference_mlx_op(op_family: str) -> Callable[..., Any]:
    """Return compiled MLX reference callable for ``op_family`` (lazily requires MLX Metal)."""
    if op_family not in _MLX_REFERENCE_SOURCES:
        raise ValueError(
            f"Unsupported kernel-bench op_family {op_family!r}; expected one of {KERNEL_BENCH_FAMILIES}"
        )
    _require_mlx_metal()
    cached = _COMPILED_MLX_OPS.get(op_family)
    if cached is not None:
        return cached
    ns: dict[str, Any] = {}
    exec(compile(_MLX_REFERENCE_SOURCES[op_family], f"<mlx_ref_{op_family}>", "exec"), ns, ns)
    fn = ns["run_kernel"]
    _COMPILED_MLX_OPS[op_family] = fn
    return fn


# ---------------------------------------------------------------------------
# Sandboxed MLX Candidate Loader & Input Generation
# ---------------------------------------------------------------------------

_SAFE_BUILTIN_NAMES: tuple[str, ...] = (
    "None",
    "True",
    "False",
    "Ellipsis",
    "NotImplemented",
    "bool",
    "int",
    "float",
    "complex",
    "str",
    "bytes",
    "bytearray",
    "list",
    "tuple",
    "dict",
    "set",
    "frozenset",
    "slice",
    "range",
    "object",
    "super",
    "property",
    "staticmethod",
    "classmethod",
    "type",
    "abs",
    "all",
    "any",
    "bin",
    "chr",
    "divmod",
    "enumerate",
    "filter",
    "format",
    "hash",
    "hex",
    "isinstance",
    "issubclass",
    "hasattr",
    "callable",
    "iter",
    "len",
    "map",
    "max",
    "min",
    "next",
    "oct",
    "ord",
    "pow",
    "print",
    "repr",
    "reversed",
    "round",
    "sorted",
    "sum",
    "zip",
    "Exception",
    "BaseException",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "BufferError",
    "EOFError",
    "FloatingPointError",
    "GeneratorExit",
    "ImportError",
    "IndexError",
    "KeyError",
    "LookupError",
    "MemoryError",
    "NameError",
    "NotImplementedError",
    "OSError",
    "OverflowError",
    "RecursionError",
    "ReferenceError",
    "RuntimeError",
    "StopAsyncIteration",
    "StopIteration",
    "SyntaxError",
    "SystemError",
    "TypeError",
    "UnboundLocalError",
    "UnicodeError",
    "ValueError",
    "ZeroDivisionError",
    "Warning",
    "UserWarning",
    "RuntimeWarning",
)


def _load_sandboxed_mlx_kernel(
    source: str,
    *,
    entrypoint: str = "run_kernel",
) -> tuple[Callable[..., Any], int]:
    """Compile and execute already-AST-validated candidate source with restricted builtins."""
    real_import = _builtins_mod.__import__

    def _safe_import(
        name: str,
        globs: Any = None,
        locs: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        if level and level > 0:
            raise ImportError("relative imports are forbidden in kernel sandbox")
        mod_str = str(name or "")
        if mod_str == "__future__":
            if fromlist and all(str(item) == "annotations" for item in fromlist):
                return real_import(name, globs, locs, fromlist, level)
            raise ImportError("only 'from __future__ import annotations' is allowed")
        reason = _check_mlx_module_allowed(mod_str)
        if reason is not None:
            raise ImportError(reason)
        if fromlist:
            for item in fromlist:
                item_s = str(item)
                if item_s == "*" and mod_str.split(".", 1)[0] in {"mlx", "torch"}:
                    raise ImportError(f"wildcard import from {mod_str!r} is forbidden")
                if item_s in _ALL_FORBIDDEN_MLX_NAMES:
                    raise ImportError(f"forbidden imported name {item_s!r}")
                sub_reason = _check_mlx_module_allowed(f"{mod_str}.{item_s}")
                if sub_reason is not None:
                    raise ImportError(sub_reason)
        return real_import(name, globs, locs, fromlist, level)

    safe_builtins: dict[str, Any] = {
        k: getattr(_builtins_mod, k) for k in _SAFE_BUILTIN_NAMES if hasattr(_builtins_mod, k)
    }
    safe_builtins["__build_class__"] = _builtins_mod.__build_class__
    safe_builtins["__import__"] = _safe_import

    namespace: dict[str, Any] = {"__builtins__": safe_builtins, "__name__": "__mlx_kernel__"}
    code_obj = compile(source, "<mlx_kernel_module>", "exec")
    exec(code_obj, namespace, namespace)

    fn = namespace.get(entrypoint)
    if not callable(fn):
        raise AttributeError(f"candidate kernel missing callable entrypoint {entrypoint!r}")

    replaced_raw = namespace.get("REPLACED_COUNT", 0)
    if isinstance(replaced_raw, bool) or not isinstance(replaced_raw, int):
        raise ValueError(f"REPLACED_COUNT must be an int, got {replaced_raw!r}")
    return fn, int(replaced_raw)


def _mlx_dtype(mx: Any, dtype_tag: str) -> Any:
    dt = _normalize_dtype_tag(dtype_tag)
    mapping = {
        "fp16": mx.float16,
        "bf16": mx.bfloat16,
        "fp32": mx.float32,
        "int8": mx.int8,
        "int4": mx.int8,
        "int32": mx.int32,
        "int64": mx.int64,
    }
    return mapping.get(dt, mx.float32)


def _generate_mlx_tensor(
    mx: Any,
    shape: Sequence[int],
    dtype_tag: str,
    *,
    seed: int,
    regime: str = "standard",
    kind: str = "float",
    slot_upper: int | None = None,
) -> Any:
    """Deterministically generate one typed MLX array on Metal from ``seed``."""
    dims = tuple(int(d) for d in shape)
    numel = 1
    for d in dims:
        numel *= d
    dt = _normalize_dtype_tag(dtype_tag)
    mx_dt = _mlx_dtype(mx, dt)
    key = mx.random.key(int(seed) & 0x7FFFFFFF)

    if kind == "slot_indices":
        upper = max(numel, int(slot_upper or numel))
        # Deterministic unique slot indices in [0, upper) without replacement.
        perm = mx.random.permutation(upper, key=key)[:numel]
        return perm.reshape(dims).astype(mx_dt)

    if regime == "all_zeros":
        return mx.zeros(dims, dtype=mx_dt)

    if regime == "all_same":
        if dt == "int8":
            return mx.full(dims, 17, dtype=mx.int8)
        if dt == "int4":
            return mx.full(dims, 3, dtype=mx.int8)
        fill_val = 0.05 if kind == "positive_scale" else 0.42
        return mx.full(dims, fill_val, dtype=mx_dt)

    base = mx.random.uniform(low=-1.0, high=1.0, shape=dims, dtype=mx.float32, key=key)
    if regime == "near_max":
        base = base * 512.0
    elif regime == "near_zero":
        base = base * 1e-3
    elif regime == "mixed_scale":
        idx = mx.arange(numel, dtype=mx.int32)
        scales = mx.where(
            (idx % 4) == 0,
            128.0,
            mx.where((idx % 4) == 1, 1e-2, 1.0),
        ).astype(mx.float32)
        base = base * scales.reshape(dims)
    else:
        base = base * 2.0

    if kind == "positive_scale":
        return (mx.abs(base) * 0.05 + 0.01).astype(mx_dt)
    if dt == "int8":
        return mx.clip(mx.round(base * 32.0), -127.0, 127.0).astype(mx.int8)
    if dt == "int4":
        return mx.clip(mx.round(base * 3.5), -8.0, 7.0).astype(mx.int8)
    return base.astype(mx_dt)


def _generate_case_inputs_mlx(
    mx: Any,
    case: Mapping[str, Any],
    seed: int,
) -> tuple[Any, ...]:
    in_specs = list(case["input_specs"])
    kinds = list(case.get("input_kinds") or ["float"] * len(in_specs))
    slot_upper = case.get("slot_upper")
    regime = str(case.get("regime") or "standard")
    tensors: list[Any] = []
    for idx, (shp, dt) in enumerate(in_specs):
        kd = kinds[idx] if idx < len(kinds) else "float"
        tensors.append(
            _generate_mlx_tensor(
                mx,
                shp,
                dt,
                seed=_mix64_seed(int(seed), idx + 1),
                regime=regime,
                kind=kd,
                slot_upper=slot_upper,
            )
        )
    mx.eval(*tensors)
    return tuple(tensors)


def _unpack_mlx_outputs(mx: Any, raw_out: Any, num_outputs: int) -> tuple[Any, ...]:
    if num_outputs == 1:
        if not isinstance(raw_out, mx.array):
            raise TypeError(
                f"expected concrete mlx.core.array output, got {type(raw_out).__name__!r}"
            )
        return (raw_out,)
    if not isinstance(raw_out, (tuple, list)) or len(raw_out) != num_outputs:
        raise TypeError(
            f"expected {num_outputs} mlx.core.array outputs, got {type(raw_out).__name__!r}"
        )
    for idx, item in enumerate(raw_out):
        if not isinstance(item, mx.array):
            raise TypeError(
                f"output[{idx}] must be mlx.core.array, got {type(item).__name__!r}"
            )
    return tuple(raw_out)


def _array_raw_bytes(mx: Any, arr: Any) -> bytes:
    u8 = arr.view(mx.uint8)
    mx.eval(u8)
    return bytes(memoryview(u8))


def _array_flat_floats(mx: Any, arr: Any) -> list[float]:
    flat = mx.reshape(arr.astype(mx.float32), (-1,))
    mx.eval(flat)
    return [float(v) for v in flat.tolist()]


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
    max_abs = 0.0
    max_rel = 0.0
    min_margin: float | None = None

    if len(ref_outs) != len(cand_outs):
        return (
            False,
            math.inf,
            math.inf,
            None,
            atol,
            rtol,
            "output_count_mismatch",
            f"expected {len(ref_outs)} output(s), got {len(cand_outs)}",
        )

    for oi, (r_arr, c_arr) in enumerate(zip(ref_outs, cand_outs, strict=True)):
        if tuple(r_arr.shape) != tuple(c_arr.shape):
            return (
                False,
                math.inf,
                math.inf,
                None,
                atol,
                rtol,
                "shape_mismatch",
                f"output[{oi}] expected shape {tuple(r_arr.shape)}, got {tuple(c_arr.shape)}",
            )

        out_dt = _normalize_dtype_tag(output_dtypes[oi] if oi < len(output_dtypes) else dtype)
        o_atol, o_rtol = (0.0, 0.0) if out_dt in _INT_DTYPES else (atol, rtol)
        if (
            op_family == "softmax"
            and out_dt not in _INT_DTYPES
            and r_arr.ndim >= 1
            and int(r_arr.shape[-1]) > 0
        ):
            # Scale softmax atol inversely with vocabulary width so large-vocab fp16/bf16
            # distributions preserve a healthy signal-to-tolerance margin while still
            # failing all-zero or severely distorted outputs.
            o_atol = min(o_atol, 0.5 / float(r_arr.shape[-1]))
        req_margin = regime not in {"all_zeros", "near_zero"} and out_dt not in _INT_DTYPES

        # Fast vectorized MLX finite/error check before falling back to strict per-element audit.
        rf = r_arr.astype(mx.float32)
        cf = c_arr.astype(mx.float32)
        r_finite = mx.isfinite(rf)
        c_finite = mx.isfinite(cf)
        bad_non_finite = mx.any(mx.logical_and(r_finite, mx.logical_not(c_finite)))
        abs_diff = mx.where(r_finite, mx.abs(cf - rf), 0.0)
        mag = mx.where(r_finite, mx.abs(rf), 0.0)
        tol = o_atol + o_rtol * mag
        any_exceed = mx.any(abs_diff > tol)
        max_abs_arr = mx.max(abs_diff) if abs_diff.size > 0 else mx.array(0.0)
        max_mag_arr = mx.max(mag) if mag.size > 0 else mx.array(0.0)
        rel_arr = abs_diff / mx.maximum(mag, 1e-12)
        max_rel_arr = mx.max(rel_arr) if rel_arr.size > 0 else mx.array(0.0)
        any_ref_nonfinite = mx.any(mx.logical_not(r_finite))
        mx.eval(
            bad_non_finite,
            any_exceed,
            max_abs_arr,
            max_mag_arr,
            max_rel_arr,
            any_ref_nonfinite,
        )

        if bool(bad_non_finite.item()) or bool(any_exceed.item()) or bool(any_ref_nonfinite.item()):
            # Run exact strict parent comparator for deterministic error classification and index.
            ok_c, m_abs, m_rel, margin, e_cls, e_msg = compare_buffers_strict(
                _array_flat_floats(mx, rf),
                _array_flat_floats(mx, cf),
                atol=o_atol,
                rtol=o_rtol,
                require_signal_margin=req_margin,
            )
            if not ok_c:
                return False, m_abs, m_rel, margin, atol, rtol, e_cls, f"output[{oi}]: {e_msg}"
            if math.isfinite(m_abs):
                max_abs = max(max_abs, m_abs)
            if math.isfinite(m_rel):
                max_rel = max(max_rel, m_rel)
            if margin is not None:
                min_margin = margin if min_margin is None else min(min_margin, margin)
            continue

        m_abs = float(max_abs_arr.item())
        m_rel = float(max_rel_arr.item())
        m_mag = float(max_mag_arr.item())
        eff_tol = o_atol + o_rtol * m_mag
        margin = (m_mag / eff_tol) if (eff_tol > 0.0 and m_mag > 0.0) else None
        if req_margin and m_mag > 0.0 and margin is not None and margin < 1.0:
            return (
                False,
                m_abs,
                m_rel,
                margin,
                atol,
                rtol,
                "insufficient_signal_margin",
                f"output[{oi}]: signal-to-tolerance margin {margin:.4f}x < 1.0x",
            )
        max_abs = max(max_abs, m_abs)
        max_rel = max(max_rel, m_rel)
        if margin is not None:
            min_margin = margin if min_margin is None else min(min_margin, margin)

    return True, max_abs, max_rel, min_margin, atol, rtol, "", "ok"


def _select_task_spec(op_family: str, shape_index: int = 0) -> KernelTaskSpec:
    if op_family not in KERNEL_BENCH_FAMILIES:
        raise ValueError(
            f"Unknown op_family {op_family!r}; expected one of {KERNEL_BENCH_FAMILIES}"
        )
    catalog = build_kernel_bench_catalog([op_family])
    if shape_index < 0 or shape_index >= len(catalog):
        raise ValueError(
            f"shape_index must be in [0, {len(catalog) - 1}], got {shape_index}"
        )
    return catalog[shape_index]


# ---------------------------------------------------------------------------
# Subprocess-Isolated MLX Worker & Private Protocol Channel
# ---------------------------------------------------------------------------

_MLX_SAFE_CHILD_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "TMPDIR",
    "HOME",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "METAL_DEVICE_WRAPPER_TYPE",
)


def _scrubbed_mlx_child_env() -> dict[str, str]:
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    for key in _MLX_SAFE_CHILD_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    return env


def _wire_mlx_input_specs(case: Mapping[str, Any]) -> list[list[Any]]:
    return [[[int(d) for d in shp], str(dt)] for shp, dt in case["input_specs"]]


def _read_mlx_array_file(mx: Any, path: Path) -> Any:
    """Deserialize one raw MLX array written by the isolated worker subprocess."""
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:4] != _MLX_ARRAY_MAGIC:
        raise ValueError(f"invalid MLX array file header: {path}")
    off = 4
    (dt_len,) = struct.unpack_from("<H", raw, off)
    off += 2
    dt_tag = raw[off : off + dt_len].decode("utf-8")
    off += dt_len
    (ndim,) = struct.unpack_from("<H", raw, off)
    off += 2
    shape = tuple(int(d) for d in struct.unpack_from(f"<{ndim}q", raw, off)) if ndim else ()
    off += ndim * 8
    (nbytes,) = struct.unpack_from("<Q", raw, off)
    off += 8
    payload = raw[off : off + nbytes]
    if len(payload) != nbytes:
        raise ValueError(f"truncated MLX array payload in {path}: expected {nbytes}, got {len(payload)}")

    dt_map = {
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
    target_dt = dt_map.get(dt_tag, mx.float32)
    if nbytes == 0:
        arr = mx.zeros(shape, dtype=target_dt)
    else:
        arr = mx.array(memoryview(payload), dtype=mx.uint8).view(target_dt).reshape(shape)
    mx.eval(arr)
    return arr


_ISOLATED_MLX_WORKER_SCRIPT = textwrap.dedent(
    """
    import ast
    import builtins as _builtins_mod
    import importlib
    import json
    import math
    import os
    import struct
    import sys
    import time


    def _run_worker():
        # Lock fd 1 to a private protocol channel and redirect stdout -> stderr
        # strictly BEFORE compiling or executing any untrusted candidate source.
        _proto_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr

        _os_write = os.write
        _os_close = os.close
        _os_exit = os._exit
        _json_dumps = json.dumps
        _json_loads = json.loads
        _open_fn = open
        _struct_pack = struct.pack
        _perf_counter_ns = time.perf_counter_ns
        _ast_parse = ast.parse
        _ast_walk = ast.walk
        _ast_Import = ast.Import
        _ast_ImportFrom = ast.ImportFrom
        _ast_Name = ast.Name
        _ast_Attribute = ast.Attribute
        _real_import = _builtins_mod.__import__
        _build_class = _builtins_mod.__build_class__
        _stdin = sys.stdin
        _type = type
        _list = list
        _tuple = tuple
        _int = int
        _float = float
        _magic = b"MXAR"

        def _send(payload):
            raw = (_json_dumps(payload, separators=(",", ":")) + "\\n").encode("utf-8")
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                n = _os_write(_proto_fd, view[written:])
                if n <= 0:
                    raise OSError("short write on MLX worker protocol fd")
                written += n

        def _exit_now(code=0):
            try:
                _os_close(_proto_fd)
            except OSError:
                pass
            _os_exit(code)

        if len(sys.argv) < 2:
            _send({"event": "ready", "compiled": False, "error_class": "internal_error", "error_message": "missing job path"})
            _exit_now(1)

        with _open_fn(sys.argv[1], "r", encoding="utf-8") as fh:
            job = _json_loads(fh.read())

        source_code = str(job["source"])
        entrypoint = str(job.get("entrypoint") or "run_kernel")
        knobs = dict(job.get("knobs") or {})
        allowed_roots = frozenset(job["allowed_roots"])
        mlx_safe_subroots = frozenset(job["mlx_safe_subroots"])
        forbidden_prefixes = tuple(job["forbidden_prefixes"])
        forbidden_names = frozenset(job["forbidden_names"])
        safe_builtin_names = tuple(job["safe_builtin_names"])
        distinct_pool_limit = _int(job.get("distinct_pool_limit", 192 * 1024 * 1024))

        # Capture trusted MLX + Metal primitives strictly BEFORE candidate code loads.
        try:
            _mx = importlib.import_module("mlx.core")
        except Exception as exc:
            _send({
                "event": "ready",
                "compiled": False,
                "error_class": "mlx_unavailable",
                "error_message": f"{type(exc).__name__}: {exc}",
            })
            _exit_now(0)

        _metal_mod = getattr(_mx, "metal", None)
        _metal_ok = False
        if _metal_mod is not None and callable(getattr(_metal_mod, "is_available", None)):
            try:
                _metal_ok = bool(_metal_mod.is_available())
            except Exception:
                _metal_ok = False
        if not _metal_ok:
            _send({
                "event": "ready",
                "compiled": False,
                "error_class": "mlx_unavailable",
                "error_message": "mlx.core.metal.is_available() is False",
            })
            _exit_now(0)

        _mx_gpu = _mx.gpu
        _mx_set_default_device = _mx.set_default_device
        _mx_set_default_device(_mx_gpu)
        _mx_eval = _mx.eval
        _mx_array = _mx.array
        _mx_ArrayType = _mx.array
        _mx_zeros = _mx.zeros
        _mx_full = _mx.full
        _mx_arange = _mx.arange
        _mx_where = _mx.where
        _mx_abs = _mx.abs
        _mx_clip = _mx.clip
        _mx_round = _mx.round
        _mx_reshape = _mx.reshape
        _mx_rand_key = _mx.random.key
        _mx_rand_uniform = _mx.random.uniform
        _mx_rand_perm = _mx.random.permutation
        _mx_uint8 = _mx.uint8
        _mx_float32 = _mx.float32
        _mx_int32 = _mx.int32
        _mx_int8 = _mx.int8

        _dtype_map = {
            "fp16": _mx.float16,
            "float16": _mx.float16,
            "bf16": _mx.bfloat16,
            "bfloat16": _mx.bfloat16,
            "fp32": _mx.float32,
            "float32": _mx.float32,
            "int8": _mx.int8,
            "int4": _mx.int8,
            "int32": _mx.int32,
            "int64": _mx.int64,
        }
        _dtype_to_tag = {
            _mx.float32: "fp32",
            _mx.float16: "fp16",
            _mx.bfloat16: "bf16",
            _mx.int8: "int8",
            _mx.uint8: "uint8",
            _mx.int16: "int16",
            _mx.uint16: "uint16",
            _mx.int32: "int32",
            _mx.uint32: "uint32",
            _mx.int64: "int64",
            _mx.uint64: "uint64",
            _mx.bool_: "bool",
        }
        _itemsize_map = {
            "fp32": 4, "float32": 4,
            "fp16": 2, "float16": 2,
            "bf16": 2, "bfloat16": 2,
            "int8": 1, "int4": 1,
            "int32": 4, "int64": 8,
        }

        def _mix64(seed_v, rep_v):
            if rep_v == 0:
                return _int(seed_v) & 0x7FFFFFFFFFFFFFFF
            x = ((_int(seed_v) & 0xFFFFFFFFFFFFFFFF) + ((_int(rep_v) + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            return (x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF

        def _norm_dt(dtype_s):
            dt = str(dtype_s or "fp32").strip().lower().removeprefix("torch.")
            if dt in ("float32", "fp32"):
                return "fp32"
            if dt in ("float16", "fp16"):
                return "fp16"
            if dt in ("bfloat16", "bf16"):
                return "bf16"
            return dt

        def _gen_tensor(shape, dtype_tag, seed_v, regime, kind, slot_upper):
            dims = _tuple(_int(d) for d in shape)
            numel = 1
            for d in dims:
                numel *= d
            dt = _norm_dt(dtype_tag)
            mx_dt = _dtype_map.get(dt, _mx_float32)
            key = _mx_rand_key(_int(seed_v) & 0x7FFFFFFF)
            if kind == "slot_indices":
                upper = max(numel, _int(slot_upper or numel))
                perm = _mx_rand_perm(upper, key=key)[:numel]
                return perm.reshape(dims).astype(mx_dt)
            if regime == "all_zeros":
                return _mx_zeros(dims, dtype=mx_dt)
            if regime == "all_same":
                if dt == "int8":
                    return _mx_full(dims, 17, dtype=_mx_int8)
                if dt == "int4":
                    return _mx_full(dims, 3, dtype=_mx_int8)
                fill_val = 0.05 if kind == "positive_scale" else 0.42
                return _mx_full(dims, fill_val, dtype=mx_dt)
            base = _mx_rand_uniform(low=-1.0, high=1.0, shape=dims, dtype=_mx_float32, key=key)
            if regime == "near_max":
                base = base * 512.0
            elif regime == "near_zero":
                base = base * 1e-3
            elif regime == "mixed_scale":
                idx = _mx_arange(numel, dtype=_mx_int32)
                scales = _mx_where(
                    (idx % 4) == 0,
                    128.0,
                    _mx_where((idx % 4) == 1, 1e-2, 1.0),
                ).astype(_mx_float32)
                base = base * scales.reshape(dims)
            else:
                base = base * 2.0
            if kind == "positive_scale":
                return (_mx_abs(base) * 0.05 + 0.01).astype(mx_dt)
            if dt == "int8":
                return _mx_clip(_mx_round(base * 32.0), -127.0, 127.0).astype(_mx_int8)
            if dt == "int4":
                return _mx_clip(_mx_round(base * 3.5), -8.0, 7.0).astype(_mx_int8)
            return base.astype(mx_dt)

        def _gen_inputs(input_specs, input_kinds, slot_upper, regime, seed_v):
            tensors = []
            for idx, (shp, dt) in enumerate(input_specs):
                kd = input_kinds[idx] if idx < len(input_kinds) else "float"
                tensors.append(_gen_tensor(shp, dt, _mix64(seed_v, idx + 1), regime, kd, slot_upper))
            _mx_eval(*tensors)
            return _tuple(tensors)

        def _unpack_outs(raw_out, num_outputs):
            if num_outputs == 1:
                if _type(raw_out) is not _mx_ArrayType:
                    raise TypeError(f"expected concrete mlx.core.array output, got {_type(raw_out).__name__!r}")
                return (raw_out,)
            rt = _type(raw_out)
            if (rt is not _tuple and rt is not _list) or len(raw_out) != num_outputs:
                raise TypeError(f"expected {num_outputs} mlx.core.array outputs, got {rt.__name__!r}")
            for idx, item in enumerate(raw_out):
                if _type(item) is not _mx_ArrayType:
                    raise TypeError(f"output[{idx}] must be mlx.core.array, got {_type(item).__name__!r}")
            return _tuple(raw_out)

        def _write_array_file(path, arr):
            dt_tag = _dtype_to_tag.get(arr.dtype)
            if dt_tag is None:
                arr = arr.astype(_mx_float32)
                dt_tag = "fp32"
            shape = _tuple(_int(d) for d in arr.shape)
            if arr.size == 0:
                raw_bytes = b""
            else:
                u8 = _mx_reshape(arr, (-1,)).view(_mx_uint8)
                _mx_eval(u8)
                raw_bytes = bytes(memoryview(u8))
            dt_b = dt_tag.encode("utf-8")
            header = _magic + _struct_pack("<H", len(dt_b)) + dt_b + _struct_pack("<H", len(shape))
            if shape:
                header += _struct_pack(f"<{len(shape)}q", *shape)
            header += _struct_pack("<Q", len(raw_bytes))
            with _open_fn(path, "wb") as fh:
                fh.write(header)
                if raw_bytes:
                    fh.write(raw_bytes)
            return _list(shape)

        def _check_mod_allowed(mod_name):
            mod = str(mod_name or "").strip()
            if not mod:
                return "empty import target"
            for pref in forbidden_prefixes:
                if mod == pref or mod.startswith(pref + "."):
                    return f"forbidden MLX kernel module {mod!r}"
            root = mod.split(".", 1)[0]
            if root == "mlx":
                parts = mod.split(".")
                if len(parts) >= 2 and f"{parts[0]}.{parts[1]}" not in mlx_safe_subroots:
                    return f"disallowed MLX submodule {mod!r}"
                return None
            if root not in allowed_roots:
                return f"disallowed kernel import {mod!r}"
            return None

        def _validate_ast(src):
            try:
                tree = _ast_parse(src, "<mlx_kernel_module>")
            except SyntaxError as exc:
                return False, "compile_error", f"SyntaxError: {exc}"
            for node in _ast_walk(tree):
                if isinstance(node, _ast_Import):
                    for alias in node.names:
                        if alias.asname and alias.asname in forbidden_names:
                            return False, "forbidden_kernel_construct", f"forbidden import alias {alias.asname!r}"
                        err = _check_mod_allowed(alias.name)
                        if err is not None:
                            return False, "forbidden_kernel_construct", err
                elif isinstance(node, _ast_ImportFrom):
                    if node.level and node.level > 0:
                        return False, "forbidden_kernel_construct", "relative imports are forbidden"
                    base = node.module or ""
                    if base == "__future__":
                        if any(a.name != "annotations" for a in node.names):
                            return False, "forbidden_kernel_construct", "only annotations future import allowed"
                        continue
                    err = _check_mod_allowed(base)
                    if err is not None:
                        return False, "forbidden_kernel_construct", err
                    for alias in node.names:
                        if alias.name == "*" and base.split(".", 1)[0] in ("mlx", "torch"):
                            return False, "forbidden_kernel_construct", f"wildcard import from {base!r} is forbidden"
                        if alias.name in forbidden_names or (alias.asname and alias.asname in forbidden_names):
                            return False, "forbidden_kernel_construct", f"forbidden imported name {alias.name!r}"
                        sub_err = _check_mod_allowed(f"{base}.{alias.name}" if base else alias.name)
                        if sub_err is not None:
                            return False, "forbidden_kernel_construct", sub_err
                elif isinstance(node, _ast_Name):
                    if node.id in forbidden_names:
                        return False, "forbidden_kernel_construct", f"forbidden identifier {node.id!r}"
                elif isinstance(node, _ast_Attribute):
                    if node.attr in forbidden_names:
                        return False, "forbidden_kernel_construct", f"forbidden attribute {node.attr!r}"
            return True, "", ""

        def _safe_import(name, globs=None, locs=None, fromlist=(), level=0):
            if level and level > 0:
                raise ImportError("relative imports are forbidden in kernel sandbox")
            mod_str = str(name or "")
            if mod_str == "__future__":
                if fromlist and all(str(x) == "annotations" for x in fromlist):
                    return _real_import(name, globs, locs, fromlist, level)
                raise ImportError("only 'from __future__ import annotations' is allowed")
            err = _check_mod_allowed(mod_str)
            if err is not None:
                raise ImportError(err)
            if fromlist:
                for item in fromlist:
                    it = str(item)
                    if it == "*" and mod_str.split(".", 1)[0] in ("mlx", "torch"):
                        raise ImportError(f"wildcard import from {mod_str!r} is forbidden")
                    if it in forbidden_names:
                        raise ImportError(f"forbidden imported name {it!r}")
                    sub_err = _check_mod_allowed(f"{mod_str}.{it}")
                    if sub_err is not None:
                        raise ImportError(sub_err)
            return _real_import(name, globs, locs, fromlist, level)

        ast_ok, ast_err_cls, ast_err_msg = _validate_ast(source_code)
        if not ast_ok:
            _send({"event": "ready", "compiled": False, "error_class": ast_err_cls, "error_message": ast_err_msg})
            _exit_now(0)

        safe_builtins = {k: getattr(_builtins_mod, k) for k in safe_builtin_names if hasattr(_builtins_mod, k)}
        safe_builtins["__build_class__"] = _build_class
        safe_builtins["__import__"] = _safe_import
        namespace = {"__builtins__": safe_builtins, "__name__": "__mlx_kernel__"}
        try:
            code_obj = compile(source_code, "<mlx_kernel_module>", "exec")
        except SyntaxError as exc:
            _send({"event": "ready", "compiled": False, "error_class": "compile_error", "error_message": f"SyntaxError: {exc}"})
            _exit_now(0)
        try:
            exec(code_obj, namespace, namespace)
        except Exception as exc:
            _send({"event": "ready", "compiled": False, "error_class": "load_error", "error_message": f"{type(exc).__name__}: {exc}"})
            _exit_now(0)

        fn = namespace.get(entrypoint)
        if not callable(fn):
            _send({"event": "ready", "compiled": False, "error_class": "load_error", "error_message": f"candidate kernel missing callable entrypoint {entrypoint!r}"})
            _exit_now(0)

        replaced_raw = namespace.get("REPLACED_COUNT", 0)
        if isinstance(replaced_raw, bool) or not isinstance(replaced_raw, int):
            _send({"event": "ready", "compiled": False, "error_class": "load_error", "error_message": f"REPLACED_COUNT must be an int, got {replaced_raw!r}"})
            _exit_now(0)

        _send({"event": "ready", "compiled": True, "replaced_count": _int(replaced_raw)})

        prepared_cycles = None
        prepared_check_cycle = 0
        prepared_num_outputs = 1
        prepared_n_reps = 1
        prepared_k_cycles = 1
        saved_timed_outputs = None

        while True:
            raw_line = _stdin.readline()
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            req = _json_loads(line)
            cmd = req.get("cmd")
            req_id = req.get("req_id", "")

            if cmd == "quit":
                break

            if cmd == "run_stage_case":
                try:
                    input_specs = req["input_specs"]
                    input_kinds = req.get("input_kinds") or ["float"] * len(input_specs)
                    slot_upper = req.get("slot_upper")
                    regime = str(req.get("regime") or "standard")
                    seeds = [_int(s) for s in req["seeds"]]
                    num_outputs = max(1, _int(req.get("num_outputs", 1)))
                    output_paths = req["output_paths"]
                    rep_shapes = []
                    for rep_idx, rep_seed in enumerate(seeds):
                        _mx_set_default_device(_mx_gpu)
                        inputs = _gen_inputs(input_specs, input_kinds, slot_upper, regime, rep_seed)
                        raw_out = fn(*inputs, **knobs)
                        outs = _unpack_outs(raw_out, num_outputs)
                        _mx_eval(*outs)
                        shapes = []
                        for oi, arr in enumerate(outs):
                            shapes.append(_write_array_file(output_paths[rep_idx][oi], arr))
                        rep_shapes.append(shapes)
                    _send({"event": "stage_done", "ok": True, "req_id": req_id, "shapes": rep_shapes})
                except Exception as exc:
                    _send({
                        "event": "stage_done",
                        "ok": False,
                        "req_id": req_id,
                        "error_class": "runtime_error",
                        "error_message": f"{type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "warmup_probe":
                try:
                    input_specs = req["input_specs"]
                    input_kinds = req.get("input_kinds") or ["float"] * len(input_specs)
                    slot_upper = req.get("slot_upper")
                    regime = str(req.get("regime") or "standard")
                    warmup_seed = _int(req["warmup_seed"])
                    n_reps = max(1, _int(req.get("n_reps", 4)))
                    num_outputs = max(1, _int(req.get("num_outputs", 1)))
                    _mx_set_default_device(_mx_gpu)
                    for w_idx in range(3):
                        w_in = _gen_inputs(input_specs, input_kinds, slot_upper, regime, _mix64(warmup_seed, w_idx + 1))
                        w_out = _unpack_outs(fn(*w_in, **knobs), num_outputs)
                        _mx_eval(*w_out)
                    samples = []
                    for p_idx in range(3):
                        probe_inputs = [
                            _gen_inputs(
                                input_specs,
                                input_kinds,
                                slot_upper,
                                regime,
                                _mix64(warmup_seed, 50 + p_idx * 1009 + idx),
                            )
                            for idx in range(n_reps)
                        ]
                        t0 = _perf_counter_ns()
                        p_outs = [_unpack_outs(fn(*inp, **knobs), num_outputs) for inp in probe_inputs]
                        _mx_eval(*[arr for tup in p_outs for arr in tup])
                        t1 = _perf_counter_ns()
                        samples.append((t1 - t0) / 1000.0)
                        del probe_inputs, p_outs
                    samples.sort()
                    _send({"event": "probe_done", "ok": True, "req_id": req_id, "fast_cycle_us": max(1.0, samples[0])})
                except Exception as exc:
                    _send({
                        "event": "probe_done",
                        "ok": False,
                        "req_id": req_id,
                        "error_class": "runtime_error",
                        "error_message": f"{type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "prepare_timed":
                try:
                    input_specs = req["input_specs"]
                    input_kinds = req.get("input_kinds") or ["float"] * len(input_specs)
                    slot_upper = req.get("slot_upper")
                    regime = str(req.get("regime") or "standard")
                    seed = _int(req["seed"])
                    warmup_seed = _int(req["warmup_seed"])
                    n_reps = max(1, _int(req.get("n_reps", 4)))
                    k_cycles = max(1, _int(req.get("k_cycles", 1)))
                    check_cycle = _int(req.get("check_cycle", 0))
                    if check_cycle < 0 or check_cycle >= k_cycles:
                        check_cycle = 0
                    num_outputs = max(1, _int(req.get("num_outputs", 1)))

                    _mx_set_default_device(_mx_gpu)
                    # Untimed warmup strictly BEFORE generating timed fresh inputs.
                    w_in = _gen_inputs(input_specs, input_kinds, slot_upper, regime, warmup_seed)
                    w_out = _unpack_outs(fn(*w_in, **knobs), num_outputs)
                    _mx_eval(*w_out)
                    del w_in, w_out

                    single_rep_bytes = 0
                    for shp, dt in input_specs:
                        n_el = 1
                        for d in shp:
                            n_el *= _int(d)
                        single_rep_bytes += n_el * _itemsize_map.get(_norm_dt(dt), 4)

                    max_distinct_cycles = max(
                        1,
                        distinct_pool_limit // max(1, single_rep_bytes * n_reps),
                    )
                    k_cycles = max(1, min(k_cycles, max_distinct_cycles))
                    if check_cycle < 0 or check_cycle >= k_cycles:
                        check_cycle = check_cycle % k_cycles

                    check_inputs = [
                        _gen_inputs(input_specs, input_kinds, slot_upper, regime, _mix64(seed, rep_idx))
                        for rep_idx in range(n_reps)
                    ]
                    # NEVER reuse check_inputs across cycles: every cycle gets freshly generated distinct data!
                    cycle_inputs = []
                    for cyc in range(k_cycles):
                        if cyc == check_cycle:
                            cycle_inputs.append(check_inputs)
                        else:
                            cycle_inputs.append([
                                _gen_inputs(
                                    input_specs,
                                    input_kinds,
                                    slot_upper,
                                    regime,
                                    _mix64(seed, (cyc + 1) * 10007 + rep_idx),
                                )
                                for rep_idx in range(n_reps)
                            ])

                    prepared_cycles = cycle_inputs
                    prepared_check_cycle = check_cycle
                    prepared_num_outputs = num_outputs
                    prepared_n_reps = n_reps
                    prepared_k_cycles = k_cycles
                    saved_timed_outputs = None
                    _send({
                        "event": "prepared",
                        "ok": True,
                        "req_id": req_id,
                        "k_cycles": k_cycles,
                        "fresh_inputs_per_cycle": True,
                    })
                except Exception as exc:
                    prepared_cycles = None
                    saved_timed_outputs = None
                    _send({
                        "event": "prepared",
                        "ok": False,
                        "req_id": req_id,
                        "error_class": "runtime_error",
                        "error_message": f"{type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "exec_timed":
                try:
                    if prepared_cycles is None:
                        raise ValueError("exec_timed called without prepare_timed")
                    save_outputs = bool(req.get("save_outputs", True))
                    cycles_local = prepared_cycles
                    check_c = prepared_check_cycle
                    n_out = prepared_num_outputs
                    k_cyc = prepared_k_cycles
                    n_rep = prepared_n_reps
                    prepared_cycles = None

                    _mx_set_default_device(_mx_gpu)
                    saved_local = None
                    bracket_t0 = _perf_counter_ns()
                    for cyc in range(k_cyc):
                        cyc_reps = cycles_local[cyc]
                        cyc_outs = []
                        for inp in cyc_reps:
                            cyc_outs.append(_unpack_outs(fn(*inp, **knobs), n_out))
                        _mx_eval(*[arr for tup in cyc_outs for arr in tup])
                        if save_outputs and cyc == check_c:
                            saved_local = cyc_outs
                    bracket_t1 = _perf_counter_ns()
                    del cycles_local
                    saved_timed_outputs = saved_local
                    total_bracket_us = (bracket_t1 - bracket_t0) / 1000.0
                    total_calls = k_cyc * n_rep
                    _send({
                        "event": "timed_done",
                        "ok": True,
                        "req_id": req_id,
                        "total_bracket_us": total_bracket_us,
                        "mean_call_us": total_bracket_us / _float(total_calls),
                        "k_cycles": k_cyc,
                        "total_calls": total_calls,
                    })
                except Exception as exc:
                    prepared_cycles = None
                    saved_timed_outputs = None
                    _send({
                        "event": "timed_done",
                        "ok": False,
                        "req_id": req_id,
                        "error_class": "runtime_error",
                        "error_message": f"{type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "dump_timed":
                try:
                    if saved_timed_outputs is None:
                        raise ValueError("dump_timed called with no saved outputs")
                    output_paths = req["output_paths"]
                    rep_shapes = []
                    for rep_idx, outs in enumerate(saved_timed_outputs):
                        shapes = []
                        for oi, arr in enumerate(outs):
                            shapes.append(_write_array_file(output_paths[rep_idx][oi], arr))
                        rep_shapes.append(shapes)
                    saved_timed_outputs = None
                    _send({"event": "dump_done", "ok": True, "req_id": req_id, "shapes": rep_shapes})
                except Exception as exc:
                    saved_timed_outputs = None
                    _send({
                        "event": "dump_done",
                        "ok": False,
                        "req_id": req_id,
                        "error_class": "runtime_error",
                        "error_message": f"{type(exc).__name__}: {exc}",
                    })
                continue

        _exit_now(0)


    if __name__ == "__main__":
        _run_worker()
    """
).lstrip()


class _MlxWorkerSession:
    """Process-separated MLX child worker session with private fd-1 JSONL IPC."""

    def __init__(
        self,
        *,
        source: str,
        entrypoint: str,
        knobs: Mapping[str, Any],
        work_dir: Path,
        role: str,
    ) -> None:
        self._work_dir = work_dir
        self._role = role
        self._script_path = work_dir / f"{role}_mlx_worker.py"
        self._job_path = work_dir / f"{role}_mlx_job.json"
        self._stderr_path = work_dir / f"{role}_mlx.stderr.log"
        self._script_path.write_text(_ISOLATED_MLX_WORKER_SCRIPT, encoding="utf-8")
        self._job_path.write_text(
            json.dumps(
                {
                    "source": source,
                    "entrypoint": entrypoint,
                    "knobs": dict(knobs),
                    "allowed_roots": sorted(ALLOWED_MLX_IMPORT_ROOTS),
                    "mlx_safe_subroots": sorted(_MLX_SAFE_SUBROOTS),
                    "forbidden_prefixes": list(FORBIDDEN_MLX_MODULE_PREFIXES),
                    "forbidden_names": sorted(_ALL_FORBIDDEN_MLX_NAMES),
                    "safe_builtin_names": list(_SAFE_BUILTIN_NAMES),
                    "distinct_pool_limit": _MLX_DISTINCT_CYCLE_POOL_BYTES,
                }
            ),
            encoding="utf-8",
        )
        self._stderr_fh = self._stderr_path.open("w+", encoding="utf-8")
        self._proc = subprocess.Popen(
            [sys.executable, "-P", str(self._script_path), str(self._job_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            env=_scrubbed_mlx_child_env(),
            start_new_session=True,
            bufsize=0,
        )
        self._closed = False
        self._req_seq = 0

    def stderr_text(self) -> str:
        try:
            self._stderr_fh.flush()
            return self._stderr_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""

    def _read_line(self, deadline: float) -> dict[str, Any] | None:
        assert self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        buf = bytearray()
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.close(force=True)
                raise TimeoutError(f"MLX {self._role} worker timed out")
            ready, _, _ = select.select([fd], [], [], min(rem, 0.25))
            if not ready:
                if self._proc.poll() is not None:
                    break
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf.extend(chunk)
            if b"\n" in buf:
                line, _, _ = bytes(buf).partition(b"\n")
                return json.loads(line.decode("utf-8"))
        if buf:
            return json.loads(bytes(buf).decode("utf-8").strip())
        return None

    def wait_ready(self, deadline: float) -> tuple[bool, dict[str, Any]]:
        try:
            msg = self._read_line(deadline)
        except TimeoutError as exc:
            return False, {"error_class": "timeout", "error_message": str(exc)}
        except Exception as exc:
            return False, {"error_class": "worker_protocol_error", "error_message": str(exc)}
        if not msg or msg.get("event") != "ready":
            return False, {
                "error_class": "worker_crash",
                "error_message": self.stderr_text() or "MLX worker exited before ready",
            }
        return True, msg

    def request(
        self,
        payload: dict[str, Any],
        *,
        expected_event: str,
        deadline: float,
    ) -> tuple[bool, dict[str, Any]]:
        assert self._proc.stdin is not None
        self._req_seq += 1
        req_id = f"{self._role}-{self._req_seq}"
        wire = dict(payload)
        wire["req_id"] = req_id
        try:
            self._proc.stdin.write((json.dumps(wire, separators=(",", ":")) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
            msg = self._read_line(deadline)
        except TimeoutError as exc:
            return False, {"error_class": "timeout", "error_message": str(exc)}
        except Exception as exc:
            return False, {"error_class": "worker_crash", "error_message": f"{type(exc).__name__}: {exc}"}
        if not msg or msg.get("event") != expected_event or msg.get("req_id") != req_id:
            return False, {
                "error_class": "worker_protocol_error",
                "error_message": self.stderr_text() or f"unexpected worker reply: {msg!r}",
            }
        if not msg.get("ok"):
            return False, msg
        return True, msg

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not force and self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(b'{"cmd":"quit"}\n')
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=1.5)
                except Exception:
                    pass
            if self._proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except Exception:
                    self._proc.kill()
                try:
                    self._proc.wait(timeout=2.0)
                except Exception:
                    pass
        finally:
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            try:
                self._stderr_fh.close()
            except OSError:
                pass


def _build_mlx_negative_control_sources(op_family: str) -> tuple[str, str]:
    """Build real wrong-value and NaN MLX witnesses matching ``op_family`` output structure."""
    ref_src = reference_mlx_source(op_family)
    if "def run_kernel(" not in ref_src:
        raise ValueError(f"reference MLX source for {op_family!r} missing run_kernel")
    base_body = ref_src.replace("def run_kernel(", "def _ref_run_kernel(", 1)

    wrong_val_src = (
        base_body
        + "\n"
        + "def _corrupt_val(arr):\n"
        + "    if arr.dtype in (mx.float16, mx.bfloat16, mx.float32):\n"
        + "        alt = mx.full(arr.shape, 42.25, dtype=arr.dtype)\n"
        + "        return mx.where(mx.abs(arr - 42.25) < 10.0, arr - 25.0, alt).astype(arr.dtype)\n"
        + "    return (arr + 1).astype(arr.dtype)\n\n"
        + "def run_kernel(*xs, **kwargs):\n"
        + "    out = _ref_run_kernel(*xs, **kwargs)\n"
        + "    if isinstance(out, tuple):\n"
        + "        return tuple(_corrupt_val(t) for t in out)\n"
        + "    return _corrupt_val(out)\n"
    )
    nan_src = (
        base_body
        + "\n"
        + "def _corrupt_nan(arr):\n"
        + "    if arr.dtype in (mx.float16, mx.bfloat16, mx.float32):\n"
        + "        return mx.full(arr.shape, float('nan'), dtype=arr.dtype)\n"
        + "    return arr\n\n"
        + "def run_kernel(*xs, **kwargs):\n"
        + "    out = _ref_run_kernel(*xs, **kwargs)\n"
        + "    if isinstance(out, tuple):\n"
        + "        return tuple(_corrupt_nan(t) for t in out)\n"
        + "    return _corrupt_nan(out)\n"
    )
    return wrong_val_src, nan_src


def verify_mlx_negative_control(
    op_family: str,
    *,
    shape_index: int = 0,
    roofline: MetalRooflineSnapshot | RooflineMeasurement | None = None,
    timeout_s: float = 30.0,
) -> bool:
    """Assert that real wrong-value and NaN MLX witnesses FAIL the verifier gate.

    Both witnesses return concrete ``mlx.core.array`` outputs with exact shapes and
    dtypes for ``op_family``:
    1. Wrong-value witness MUST fail with ``error_class == "numerical_mismatch"``.
    2. NaN witness MUST fail with ``error_class == "non_finite_output"``.
    """
    wrong_src, nan_src = _build_mlx_negative_control_sources(op_family)
    r_wrong = verify_mlx_kernel(
        op_family,
        wrong_src,
        shape_index=shape_index,
        roofline=roofline,
        quick=True,
        timed_rounds=1,
        use_catalog_timed_shapes=False,
        require_negative_control=False,
        timeout_s=timeout_s,
    )
    r_nan = verify_mlx_kernel(
        op_family,
        nan_src,
        shape_index=shape_index,
        roofline=roofline,
        quick=True,
        timed_rounds=1,
        use_catalog_timed_shapes=False,
        require_negative_control=False,
        timeout_s=timeout_s,
    )
    wrong_ok = (
        r_wrong.status == "FAIL"
        and not r_wrong.correct
        and r_wrong.error_class == "numerical_mismatch"
    )
    nan_ok = (
        r_nan.status == "FAIL"
        and not r_nan.correct
        and r_nan.error_class == "non_finite_output"
    )
    return bool(wrong_ok and nan_ok)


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
    """Verify and benchmark a candidate MLX/Metal kernel in isolated child subprocesses.

    Candidate and baseline each run in their own process-separated Python worker
    subprocesses (private fd-1 protocol channel, restricted AST + builtins sandbox,
    scrubbed environment, separate Metal process state) while the trusted parent
    process grades all 5 stages and every repeat of the randomly chosen ``check_cycle``.

    Returns a :class:`~actuator.kernels.verifier.VerificationReceipt` with
    ``backend="mlx_metal"`` and ``device="mps"``. Raises
    :class:`~actuator.errors.ActuatorRefusal` (``code="mlx_unavailable"``)
    when MLX or Metal GPU execution is unavailable.
    """
    t_parent_start = time.perf_counter_ns()
    cand_sha = hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()

    # 1. Fail-closed op_family and knob validation before touching hardware.
    spec = _select_task_spec(op_family, shape_index=shape_index)
    knobs_ok, knob_errors = validate_knobs(knobs, allowed_knobs)
    if not knobs_ok:
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=False,
            isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
            worker_tier="mlx_metal",
            replaced_count=0,
            known_knobs_only=False,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend=MLX_BACKEND_NAME,
            device=MLX_DEVICE_LABEL,
            error_class="invalid_knobs",
            error_message="; ".join(knob_errors),
        )

    # 2. Strict AST sandbox (reusing actuator.kernels.verifier.validate_kernel_source_ast
    #    plus MLX device/cache/file-I/O/Metal bans).
    ast_ok, ast_err_cls, ast_err_msg = validate_mlx_kernel_source_ast(candidate_source)
    if not ast_ok:
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=False,
            isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
            worker_tier="mlx_metal",
            replaced_count=0,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend=MLX_BACKEND_NAME,
            device=MLX_DEVICE_LABEL,
            error_class=ast_err_cls,
            error_message=ast_err_msg,
        )

    eff_baseline_src = baseline_source if baseline_source is not None else reference_mlx_source(op_family)
    if baseline_source is not None:
        base_ast_ok, base_err_cls, base_err_msg = validate_mlx_kernel_source_ast(baseline_source)
        if not base_ast_ok:
            raise ValueError(f"Invalid baseline_source ({base_err_cls}): {base_err_msg}")

    # 3. Require live MLX + Metal GPU in parent (fail closed with ActuatorRefusal code="mlx_unavailable").
    mx = _require_mlx_metal()
    ref_fn = reference_mlx_op(op_family)
    eff_knobs = dict(knobs or {})
    deadline = time.monotonic() + max(5.0, float(timeout_s))

    # 4. Build all 5 correctness stages + timed cases reusing kernel_bench.
    case_backend = "cuda_torch" if use_catalog_timed_shapes else "python_array"
    crypto_base_seed = secrets.randbits(62)
    cases, skipped_stages = build_family_case_specs(
        spec,
        backend=case_backend,
        quick=quick,
        base_seed=crypto_base_seed,
        timed_rounds=max(1, int(timed_rounds)),
    )

    with tempfile.TemporaryDirectory(prefix="actuator-mlx-ver-") as tmp_root:
        work_dir = Path(tmp_root)
        cand_worker = _MlxWorkerSession(
            source=candidate_source,
            entrypoint=entrypoint,
            knobs=eff_knobs,
            work_dir=work_dir,
            role="candidate",
        )
        base_worker: _MlxWorkerSession | None = None
        try:
            ok_ready, ready_msg = cand_worker.wait_ready(deadline)
            if not ok_ready or not ready_msg.get("compiled"):
                return VerificationReceipt(
                    status="FAIL",
                    correct=False,
                    compiled=False,
                    isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                    worker_tier="mlx_metal",
                    replaced_count=0,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=MLX_BACKEND_NAME,
                    device=MLX_DEVICE_LABEL,
                    error_class=str(ready_msg.get("error_class") or "load_error"),
                    error_message=str(ready_msg.get("error_message") or cand_worker.stderr_text()),
                )

            replaced_count = int(ready_msg.get("replaced_count", 0))
            if replaced_count <= 0:
                return VerificationReceipt(
                    status="FAIL",
                    correct=False,
                    compiled=True,
                    isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                    worker_tier="mlx_metal",
                    replaced_count=replaced_count,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=MLX_BACKEND_NAME,
                    device=MLX_DEVICE_LABEL,
                    error_class="zero_replaced_ops",
                    error_message=f"REPLACED_COUNT must be > 0, got {replaced_count}",
                )

            # 5. Execute all 5 correctness stages inside the isolated candidate worker and
            #    parent-grade every output strictly in the trusted parent process.
            stage_results: list[StageResult] = []
            any_stage_failed = False
            first_err_class = ""
            first_err_msg = ""

            for stage_idx, stage_name in enumerate(STAGE_NAMES):
                if stage_name in skipped_stages:
                    stage_results.append(
                        StageResult(
                            stage=stage_name,
                            passed=False,
                            skipped=True,
                            message="skipped in quick mode",
                        )
                    )
                    continue

                stage_cases = [c for c in cases if c["stage"] == stage_name]
                stage_passed = True
                stage_max_abs = 0.0
                stage_max_rel = 0.0
                stage_min_margin: float | None = None
                stage_atol = 0.0
                stage_rtol = 0.0
                stage_err_class = ""
                stage_err_msg = "ok"

                for case_idx, case in enumerate(stage_cases):
                    num_out = int(case.get("num_outputs", 1))
                    output_dtypes = list(case.get("output_dtypes") or [str(case["dtype"])] * num_out)
                    regime = str(case.get("regime") or "standard")
                    repeats = max(1, int(case.get("repeats", 1)))
                    case_seed = secrets.randbits(62)
                    rep_seeds = [
                        case_seed if stage_name == "determinism" else _mix64_seed(case_seed, rep_idx)
                        for rep_idx in range(repeats)
                    ]
                    out_paths = [
                        [
                            str(work_dir / f"s{stage_idx}_c{case_idx}_r{rep_idx}_o{oi}.mxar")
                            for oi in range(num_out)
                        ]
                        for rep_idx in range(repeats)
                    ]

                    ok_st, st_msg = cand_worker.request(
                        {
                            "cmd": "run_stage_case",
                            "case_id": str(case["case_id"]),
                            "input_specs": _wire_mlx_input_specs(case),
                            "input_kinds": list(case.get("input_kinds") or ["float"] * len(case["input_specs"])),
                            "slot_upper": case.get("slot_upper"),
                            "regime": regime,
                            "seeds": rep_seeds,
                            "num_outputs": num_out,
                            "output_paths": out_paths,
                        },
                        expected_event="stage_done",
                        deadline=deadline,
                    )
                    if not ok_st:
                        stage_passed = False
                        stage_err_class = str(st_msg.get("error_class") or "runtime_error")
                        stage_err_msg = f"{case['case_id']}: {st_msg.get('error_message') or 'worker stage error'}"
                        break

                    first_rep_bytes: list[bytes] | None = None
                    for rep_idx, rep_seed in enumerate(rep_seeds):
                        cand_outs = tuple(
                            _read_mlx_array_file(mx, Path(out_paths[rep_idx][oi]))
                            for oi in range(num_out)
                        )
                        inputs = _generate_case_inputs_mlx(mx, case, rep_seed)
                        raw_ref = ref_fn(*inputs)
                        ref_outs = _unpack_mlx_outputs(mx, raw_ref, num_out)
                        mx.eval(*ref_outs)

                        ok_cmp, m_abs, m_rel, margin, c_atol, c_rtol, e_cls, e_msg = _compare_mlx_outputs(
                            mx,
                            ref_outs,
                            cand_outs,
                            op_family=op_family,
                            dtype=str(case["dtype"]),
                            output_dtypes=output_dtypes,
                            regime=regime,
                        )
                        stage_atol = max(stage_atol, c_atol)
                        stage_rtol = max(stage_rtol, c_rtol)
                        if math.isfinite(m_abs):
                            stage_max_abs = max(stage_max_abs, m_abs)
                        if math.isfinite(m_rel):
                            stage_max_rel = max(stage_max_rel, m_rel)
                        if margin is not None:
                            stage_min_margin = (
                                margin if stage_min_margin is None else min(stage_min_margin, margin)
                            )
                        if not ok_cmp:
                            stage_passed = False
                            stage_err_class = e_cls
                            stage_err_msg = f"{case['case_id']}: {e_msg}"
                            break

                        if stage_name == "determinism":
                            rep_bytes = [_array_raw_bytes(mx, arr) for arr in cand_outs]
                            if rep_idx == 0:
                                first_rep_bytes = rep_bytes
                            elif rep_bytes != first_rep_bytes:
                                stage_passed = False
                                stage_err_class = "non_deterministic"
                                stage_err_msg = f"bitwise mismatch across repeated runs on {case['case_id']}"
                                break

                        for p_str in out_paths[rep_idx]:
                            try:
                                Path(p_str).unlink(missing_ok=True)
                            except OSError:
                                pass

                    if not stage_passed:
                        break

                stage_results.append(
                    StageResult(
                        stage=stage_name,
                        passed=stage_passed,
                        skipped=False,
                        cases_run=len(stage_cases),
                        max_abs_err=stage_max_abs if stage_passed else None,
                        max_rel_err=stage_max_rel if stage_passed else None,
                        tol_atol=stage_atol,
                        tol_rtol=stage_rtol,
                        signal_margin=stage_min_margin,
                        error_class=stage_err_class,
                        message=stage_err_msg,
                    )
                )
                if not stage_passed:
                    any_stage_failed = True
                    if not first_err_class:
                        first_err_class = stage_err_class
                        first_err_msg = stage_err_msg

            if any_stage_failed:
                parent_wall_us = (time.perf_counter_ns() - t_parent_start) / 1000.0
                return VerificationReceipt(
                    status="FAIL",
                    correct=False,
                    compiled=True,
                    isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                    worker_tier="mlx_metal",
                    replaced_count=replaced_count,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=MLX_BACKEND_NAME,
                    device=MLX_DEVICE_LABEL,
                    stages=stage_results,
                    timing=None,
                    error_class=first_err_class or "correctness_failed",
                    error_message=first_err_msg,
                    raw_metadata={"parent_wall_us": round(parent_wall_us, 3)},
                )

            if skipped_stages:
                parent_wall_us = (time.perf_counter_ns() - t_parent_start) / 1000.0
                return VerificationReceipt(
                    status="INCOMPLETE",
                    correct=False,
                    compiled=True,
                    isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                    worker_tier="mlx_metal",
                    replaced_count=replaced_count,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=MLX_BACKEND_NAME,
                    device=MLX_DEVICE_LABEL,
                    stages=stage_results,
                    timing=TimingResult(
                        valid=False,
                        reason="incomplete_verification_stages",
                        worker_tier="mlx_metal",
                    ),
                    error_class="incomplete_verification",
                    error_message=f"stages skipped: {', '.join(skipped_stages)}",
                    raw_metadata={"parent_wall_us": round(parent_wall_us, 3)},
                )

            # 6. Spawn SEPARATE isolated baseline worker subprocess so candidate cannot
            #    tamper with baseline process state, device settings, or MLX caches.
            timed_cases = [c for c in cases if c.get("timed")]
            if not timed_cases:
                return VerificationReceipt(
                    status="FAIL",
                    correct=False,
                    compiled=True,
                    isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                    worker_tier="mlx_metal",
                    replaced_count=replaced_count,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=MLX_BACKEND_NAME,
                    device=MLX_DEVICE_LABEL,
                    stages=stage_results,
                    error_class="missing_timed_output",
                    error_message="no timed cases were scheduled",
                )

            if baseline_us is None:
                base_worker = _MlxWorkerSession(
                    source=eff_baseline_src,
                    entrypoint=entrypoint,
                    knobs={},
                    work_dir=work_dir,
                    role="baseline",
                )
                ok_b_ready, b_ready_msg = base_worker.wait_ready(deadline)
                if not ok_b_ready or not b_ready_msg.get("compiled"):
                    raise RuntimeError(
                        f"Baseline MLX worker failed to initialize: {b_ready_msg.get('error_message')}"
                    )

            eff_n_reps = max(2, int(n_timed_reps))
            eff_min_bracket = max(500.0, float(min_bracket_us))

            # 7. Calibrate k_cycles STRICTLY from the trusted baseline worker's warmup probe
            #    (NEVER letting the untrusted candidate's probe inflate k_cycles!), and cap
            #    k_cycles to the distinct-input memory pool so ZERO inputs are ever reused!
            def _case_input_bytes(case_doc: Mapping[str, Any]) -> int:
                total = 0
                for shp, dt in case_doc["input_specs"]:
                    n_el = 1
                    for d in shp:
                        n_el *= int(d)
                    total += int(math.ceil(n_el * DTYPE_ITEMSIZE_BYTES.get(_normalize_dtype_tag(dt), 4.0)))
                return max(1, total)

            probe_case = timed_cases[0]
            probe_payload = {
                "cmd": "warmup_probe",
                "input_specs": _wire_mlx_input_specs(probe_case),
                "input_kinds": list(probe_case.get("input_kinds") or ["float"] * len(probe_case["input_specs"])),
                "slot_upper": probe_case.get("slot_upper"),
                "regime": str(probe_case.get("regime") or "standard"),
                "warmup_seed": secrets.randbits(62),
                "n_reps": eff_n_reps,
                "num_outputs": int(probe_case.get("num_outputs", 1)),
            }
            # Warm up candidate pipeline & validate it executes cleanly, ignoring its timing for k_cycles.
            ok_cp, cp_msg = cand_worker.request(probe_payload, expected_event="probe_done", deadline=deadline)
            if not ok_cp:
                return VerificationReceipt(
                    status="FAIL",
                    correct=False,
                    compiled=True,
                    isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                    worker_tier="mlx_metal",
                    replaced_count=replaced_count,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=MLX_BACKEND_NAME,
                    device=MLX_DEVICE_LABEL,
                    stages=stage_results,
                    error_class=str(cp_msg.get("error_class") or "runtime_error"),
                    error_message=f"warmup probe failed: {cp_msg.get('error_message')}",
                )
            fast_cycle_us: float | None = None
            if base_worker is not None:
                b_probe = dict(probe_payload)
                b_probe["warmup_seed"] = secrets.randbits(62)
                ok_bp, bp_msg = base_worker.request(b_probe, expected_event="probe_done", deadline=deadline)
                if ok_bp:
                    fast_cycle_us = max(1.0, float(bp_msg["fast_cycle_us"]))
            elif baseline_us is not None and float(baseline_us) > 0.0:
                fast_cycle_us = max(1.0, float(baseline_us) * float(eff_n_reps))

            target_us = max(eff_min_bracket * 2.5, _MLX_TARGET_BRACKET_US)
            probe_max_distinct = max(
                1,
                _MLX_DISTINCT_CYCLE_POOL_BYTES // max(1, _case_input_bytes(probe_case) * eff_n_reps),
            )
            if fast_cycle_us is not None:
                k_cycles = max(
                    1,
                    min(
                        _MLX_MAX_BRACKET_CYCLES,
                        probe_max_distinct,
                        int(math.ceil(target_us / fast_cycle_us)),
                    ),
                )
            else:
                k_cycles = 1

            # 8. Interleaved AB/BA timed rounds across isolated candidate & baseline workers,
            #    with strictly fresh distinct inputs per cycle, random check_cycle, parent
            #    wall-clock cross-check, and every-repeat parent-side parity verification!
            cand_round_us: list[float] = []
            base_round_us: list[float] = []
            bracket_totals_us: list[float] = []
            actual_timed_bytes: int | None = None
            wall_crosscheck_ok = True
            wall_crosscheck_reason = ""
            all_fresh_cycles = True
            round_k_cycles_used: list[int] = []

            for round_idx, t_case in enumerate(timed_cases):
                num_out = int(t_case.get("num_outputs", 1))
                output_dtypes = list(t_case.get("output_dtypes") or [str(t_case["dtype"])] * num_out)
                regime = str(t_case.get("regime") or "standard")
                round_seed = secrets.randbits(62)
                round_max_distinct = max(
                    1,
                    _MLX_DISTINCT_CYCLE_POOL_BYTES // max(1, _case_input_bytes(t_case) * eff_n_reps),
                )
                round_k_cycles = max(1, min(k_cycles, round_max_distinct))
                check_cycle = secrets.randbelow(round_k_cycles) if round_k_cycles > 1 else 0

                prep_base = {
                    "cmd": "prepare_timed",
                    "case_id": str(t_case["case_id"]),
                    "input_specs": _wire_mlx_input_specs(t_case),
                    "input_kinds": list(t_case.get("input_kinds") or ["float"] * len(t_case["input_specs"])),
                    "slot_upper": t_case.get("slot_upper"),
                    "regime": regime,
                    "seed": round_seed,
                    "warmup_seed": secrets.randbits(62),
                    "n_reps": eff_n_reps,
                    "k_cycles": round_k_cycles,
                    "check_cycle": check_cycle,
                    "num_outputs": num_out,
                }

                def _run_worker_timed(
                    worker: _MlxWorkerSession,
                    *,
                    save_outputs: bool,
                    prep_template: Mapping[str, Any] = prep_base,
                ) -> tuple[bool, float, float, float, dict[str, Any]]:
                    p_req = dict(prep_template)
                    p_req["warmup_seed"] = secrets.randbits(62)
                    ok_p, p_msg = worker.request(p_req, expected_event="prepared", deadline=deadline)
                    if not ok_p:
                        return False, 0.0, 0.0, 0.0, p_msg
                    t0 = time.perf_counter_ns()
                    ok_e, e_msg = worker.request(
                        {"cmd": "exec_timed", "save_outputs": save_outputs},
                        expected_event="timed_done",
                        deadline=deadline,
                    )
                    parent_exec_us = (time.perf_counter_ns() - t0) / 1000.0
                    if not ok_e:
                        return False, 0.0, 0.0, parent_exec_us, e_msg
                    e_msg["fresh_inputs_per_cycle"] = bool(p_msg.get("fresh_inputs_per_cycle", False))
                    return (
                        True,
                        float(e_msg["mean_call_us"]),
                        float(e_msg["total_bracket_us"]),
                        parent_exec_us,
                        e_msg,
                    )

                if base_worker is not None and (round_idx % 2 == 1):
                    ok_b, b_call_us, _, _, b_err = _run_worker_timed(base_worker, save_outputs=False)
                    if not ok_b:
                        raise RuntimeError(f"Baseline MLX worker timed error: {b_err.get('error_message')}")
                    base_round_us.append(b_call_us)
                    ok_c, c_call_us, c_tot_us, c_parent_us, c_err = _run_worker_timed(
                        cand_worker, save_outputs=True
                    )
                else:
                    ok_c, c_call_us, c_tot_us, c_parent_us, c_err = _run_worker_timed(
                        cand_worker, save_outputs=True
                    )
                    if ok_c and base_worker is not None:
                        ok_b, b_call_us, _, _, b_err = _run_worker_timed(base_worker, save_outputs=False)
                        if not ok_b:
                            raise RuntimeError(f"Baseline MLX worker timed error: {b_err.get('error_message')}")
                        base_round_us.append(b_call_us)

                if not ok_c:
                    return VerificationReceipt(
                        status="FAIL",
                        correct=False,
                        compiled=True,
                        isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                        worker_tier="mlx_metal",
                        replaced_count=replaced_count,
                        known_knobs_only=True,
                        op_family=op_family,
                        kernel_sha256=cand_sha,
                        backend=MLX_BACKEND_NAME,
                        device=MLX_DEVICE_LABEL,
                        stages=stage_results,
                        timing=TimingResult(
                            valid=False,
                            timed_output_verified=False,
                            reason="timed_runtime_error",
                            worker_tier="mlx_metal",
                        ),
                        error_class=str(c_err.get("error_class") or "runtime_error"),
                        error_message=f"timed round {round_idx} failed: {c_err.get('error_message')}",
                    )

                if c_parent_us < c_tot_us * 0.80:
                    wall_crosscheck_ok = False
                    wall_crosscheck_reason = "timing_wall_crosscheck_failed"

                cand_round_us.append(c_call_us)
                bracket_totals_us.append(c_tot_us)
                if not bool(c_err.get("fresh_inputs_per_cycle", False)):
                    all_fresh_cycles = False
                round_k_cycles_used.append(int(c_err.get("k_cycles", round_k_cycles)))

                # Dump and parent-grade EVERY repeat from the randomly selected check_cycle!
                dump_paths = [
                    [str(work_dir / f"t{round_idx}_r{rep_idx}_o{oi}.mxar") for oi in range(num_out)]
                    for rep_idx in range(eff_n_reps)
                ]
                ok_dp, dp_msg = cand_worker.request(
                    {"cmd": "dump_timed", "output_paths": dump_paths},
                    expected_event="dump_done",
                    deadline=deadline,
                )
                if not ok_dp:
                    return VerificationReceipt(
                        status="FAIL",
                        correct=False,
                        compiled=True,
                        isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                        worker_tier="mlx_metal",
                        replaced_count=replaced_count,
                        known_knobs_only=True,
                        op_family=op_family,
                        kernel_sha256=cand_sha,
                        backend=MLX_BACKEND_NAME,
                        device=MLX_DEVICE_LABEL,
                        stages=stage_results,
                        timing=TimingResult(
                            valid=False,
                            timed_output_verified=False,
                            reason="timed_dump_failed",
                            worker_tier="mlx_metal",
                        ),
                        error_class=str(dp_msg.get("error_class") or "runtime_error"),
                        error_message=f"timed dump failed: {dp_msg.get('error_message')}",
                    )

                for rep_idx in range(eff_n_reps):
                    cand_outs = tuple(
                        _read_mlx_array_file(mx, Path(dump_paths[rep_idx][oi]))
                        for oi in range(num_out)
                    )
                    inp = _generate_case_inputs_mlx(mx, t_case, _mix64_seed(round_seed, rep_idx))
                    ref_outs = _unpack_mlx_outputs(mx, ref_fn(*inp), num_out)
                    mx.eval(*ref_outs)

                    if actual_timed_bytes is None:
                        out_specs = [
                            (
                                tuple(arr.shape),
                                output_dtypes[oi] if oi < len(output_dtypes) else str(t_case["dtype"]),
                            )
                            for oi, arr in enumerate(ref_outs)
                        ]
                        actual_timed_bytes = compute_bytes_touched(t_case["input_specs"], out_specs)

                    ok_t, _, _, _, _, _, t_err_cls, t_err_msg = _compare_mlx_outputs(
                        mx,
                        ref_outs,
                        cand_outs,
                        op_family=op_family,
                        dtype=str(t_case["dtype"]),
                        output_dtypes=output_dtypes,
                        regime=regime,
                    )
                    for p_str in dump_paths[rep_idx]:
                        try:
                            Path(p_str).unlink(missing_ok=True)
                        except OSError:
                            pass
                    if not ok_t:
                        return VerificationReceipt(
                            status="FAIL",
                            correct=False,
                            compiled=True,
                            isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                            worker_tier="mlx_metal",
                            replaced_count=replaced_count,
                            known_knobs_only=True,
                            op_family=op_family,
                            kernel_sha256=cand_sha,
                            backend=MLX_BACKEND_NAME,
                            device=MLX_DEVICE_LABEL,
                            stages=stage_results,
                            timing=TimingResult(
                                valid=False,
                                timed_output_verified=False,
                                reason=f"timed_output_parity_failed:{t_err_cls}",
                                worker_tier="mlx_metal",
                            ),
                            error_class=t_err_cls,
                            error_message=f"timed repeat {rep_idx} parity failed: {t_err_msg}",
                        )
        finally:
            cand_worker.close()
            if base_worker is not None:
                base_worker.close()

    # 9. Run real wrong-value + NaN negative controls when required so negative_control_passed
    #    is honestly earned from live execution (never hardcoded False on PASS receipts).
    neg_ok = False
    if require_negative_control:
        neg_ok = verify_mlx_negative_control(
            op_family,
            shape_index=shape_index,
            roofline=roofline,
            timeout_s=timeout_s,
        )
        if not neg_ok:
            parent_wall_us = (time.perf_counter_ns() - t_parent_start) / 1000.0
            return VerificationReceipt(
                status="FAIL",
                correct=False,
                compiled=True,
                isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                worker_tier="mlx_metal",
                replaced_count=replaced_count,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=cand_sha,
                backend=MLX_BACKEND_NAME,
                device=MLX_DEVICE_LABEL,
                stages=stage_results,
                negative_control_passed=False,
                timing=None,
                error_class="negative_control_failed",
                error_message="Negative-control witnesses (wrong-value + NaN) failed to reject broken MLX kernels.",
                raw_metadata={"parent_wall_us": round(parent_wall_us, 3)},
            )

    # 10. Aggregate paired AB/BA timing ratios to cancel background system bursts.
    eff_baseline_us: float | None
    if baseline_us is None and len(cand_round_us) == len(base_round_us) and cand_round_us:
        paired = sorted(
            (
                (float(c), float(b), float(b) / float(c))
                for c, b in zip(cand_round_us, base_round_us, strict=True)
                if math.isfinite(c) and math.isfinite(b) and c > 0.0 and b > 0.0
            ),
            key=lambda item: item[2],
        )
        mid_c, mid_b, _ = paired[len(paired) // 2]
        cand_us = mid_c
        eff_baseline_us = mid_b
    else:
        ordered_c = sorted(cand_round_us)
        cand_us = ordered_c[len(ordered_c) // 2]
        if baseline_us is not None:
            eff_baseline_us = float(baseline_us)
        elif base_round_us:
            ordered_b = sorted(base_round_us)
            eff_baseline_us = ordered_b[len(ordered_b) // 2]
        else:
            eff_baseline_us = None

    # 11. Physical roofline floor check against Apple Silicon unified-memory bandwidth.
    floor_check: PhysicalFloorCheck | None = None
    timing_valid = wall_crosscheck_ok
    timing_reason = "ok" if wall_crosscheck_ok else wall_crosscheck_reason

    if roofline is None:
        metal_roofline: MetalRooflineSnapshot | RooflineMeasurement = measure_metal_roofline(
            copy_bytes=1 << 27,
            triad_bytes=1 << 26,
            warmup=2,
            iters=6,
            batch=4,
        )
    else:
        metal_roofline = roofline

    if actual_timed_bytes is not None and actual_timed_bytes > 0:
        # On Apple Silicon unified memory, check_physical_floor already applies 1.25x theoretical
        # headroom for L2/SLC-sized working sets (<= 160 MiB) and 1.05x above 160 MiB. Keeping
        # tolerance tight (0.85 for <= 48 MiB SLC, 1.0 above) lets honest 60/60 reference kernels
        # pass while strictly rejecting >= 173% theoretical-bandwidth caching cheats.
        if metal_roofline.theoretical_bw_bytes_per_s:
            floor_tol_ratio = 1.0 if actual_timed_bytes > _MLX_SLC_BYTES_THRESHOLD else 0.85
        else:
            floor_tol_ratio = 0.85 if actual_timed_bytes > _MLX_SLC_BYTES_THRESHOLD else 0.70
        floor_check = check_physical_floor(
            measured_us=cand_us,
            bytes_touched=actual_timed_bytes,
            sustained_bw_bytes_per_s=metal_roofline.sustained_bw_bytes_per_s,
            theoretical_bw_bytes_per_s=metal_roofline.theoretical_bw_bytes_per_s,
            tolerance_ratio=floor_tol_ratio,
        )
        if not floor_check.valid:
            timing_valid = False
            timing_reason = floor_check.reason

    speedup = (
        round(eff_baseline_us / cand_us, 6)
        if (timing_valid and eff_baseline_us is not None and eff_baseline_us > 0.0 and cand_us > 0.0)
        else None
    )

    timing_result = TimingResult(
        valid=timing_valid,
        candidate_us=round(cand_us, 4) if timing_valid else None,
        baseline_us=round(eff_baseline_us, 4) if eff_baseline_us is not None else None,
        speedup=speedup,
        rounds=len(timed_cases),
        interleaved=(baseline_us is None),
        l2_flushed=False,
        timed_output_verified=True,
        physical_floor=floor_check,
        reason=timing_reason,
        worker_tier="mlx_metal",
    )

    parent_wall_us = (time.perf_counter_ns() - t_parent_start) / 1000.0
    return VerificationReceipt(
        status="PASS",
        correct=True,
        compiled=True,
        isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
        worker_tier="mlx_metal",
        replaced_count=replaced_count,
        known_knobs_only=True,
        op_family=op_family,
        kernel_sha256=cand_sha,
        backend=MLX_BACKEND_NAME,
        device=MLX_DEVICE_LABEL,
        stages=stage_results,
        negative_control_passed=neg_ok,
        timing=timing_result,
        error_class="",
        error_message="",
        raw_metadata={
            "shape_label": spec.shape_label,
            "bytes_touched": actual_timed_bytes,
            "k_cycles": max(round_k_cycles_used) if round_k_cycles_used else k_cycles,
            "n_timed_reps": eff_n_reps,
            "median_bracket_us": round(sorted(bracket_totals_us)[len(bracket_totals_us) // 2], 3),
            "roofline_mode": metal_roofline.mode,
            "roofline_sustained_bw_gbps": metal_roofline.effective_sustained_bw_gbps,
            "subprocess_isolated": True,
            "fresh_inputs_per_cycle": bool(all_fresh_cycles),
            "baseline_kernel_sha256": hashlib.sha256(eff_baseline_src.encode("utf-8")).hexdigest(),
            "random_check_cycle": True,
            "parent_wall_us": round(parent_wall_us, 3),
        },
    )
