"""Anti-cheat parent-graded GPU kernel verifier.

Security and correctness invariants
-----------------------------------
1. **True process-separated timing & zero self-grading.**
   Untrusted candidate code runs in a dumb worker subprocess that NEVER imports
   ``time``, NEVER holds a wall clock, and NEVER writes a verdict. It duplicates
   fd 1 to a private protocol channel and redirects fd 1 -> fd 2 before loading
   candidate source, then responds strictly to parent-driven ``run_batch`` (zero
   disk I/O: generates completely fresh, independent random input tuples for
   EVERY repeat ``rep = 0..N-1`` from distinct per-repeat seeds derived via
   ``_mix64_seed(seed, rep)`` from post-load cryptographic parent seeds, defeating
   both import-time precomputation and delta-patch reuse cheats) and
   ``dump_output`` (called strictly AFTER timing stops, validating concrete
   output types so lazy iterables cannot defer compute out of ``run_batch``).
   - For ``cuda_torch``: C-level CUDA timing primitives (``torch._C._cuda_synchronize``,
     ``torch._C._CudaEventBase.{record,elapsed_time,synchronize}``, pre-allocated
     ``torch.cuda.Event`` pair, default stream, and a 64 MiB L2 flush buffer) are
     captured BEFORE candidate code is compiled or executed. ``run_batch``
     pre-generates all ``N = 8`` fresh GPU input sets before timing, runs 3
     untimed warmup calls on separate warmup seeds, flushes L2 before every
     repeat, times each repeat with CUDA events, and returns median/total event
     microseconds over the private fd-1 protocol channel; the parent cross-checks
     ``T_parent_wall_us >= total_event_us * 0.80`` so tampered event timings are
     withheld.
   - For ``python_array``: runs ``N = 10`` fresh independent inputs per round in
     both candidate and baseline workers and subtracts a separate trusted
     no-op worker's identical fresh-input generation + loop + IPC overhead
     (``T_noop``) measured strictly by the parent wall clock.
2. **Post-candidate reference oracle (zero answer keys on disk).**
   The candidate worker runs to completion and exits BEFORE any reference output
   is ever computed (and before any trusted CUDA reference worker is even
   spawned). For ``python_array``, the parent generates the exact seeded inputs
   in RAM after candidate exit and grades every stage and every timed round. For
   ``cuda_torch``, a separate trusted CUDA reference worker spawned strictly
   after candidate exit regenerates the exact GPU inputs from the recorded
   cryptographic seeds, computes PyTorch reference outputs on GPU, and verifies
   candidate outputs on GPU; missing CUDA fails loudly (never falls back to
   CPU). All 5 stages are enforced: ``smoke``, ``shape_dtype_sweep``
   (real FP16/BF16/FP32 casting), ``adversarial_stability`` (``near_max``,
   ``near_zero``, ``mixed_scale``, ``all_zeros``, ``all_same``),
   ``determinism`` (3x identical seeded runs), and ``edge_shapes``
   (non-power-of-2 / prime shapes).
3. **Fail-closed hard gates:**
   - Any ``NaN`` or ``Inf`` in candidate output where reference is finite fails
     immediately (all-NaN outputs are never masked).
   - ``replaced_count <= 0`` fails immediately.
   - Unknown or malformed knob parameters fail closed.
   - Skipped stages (``quick=True``) emit ``status="INCOMPLETE"``, never ``"PASS"``.
   - :class:`CorrectnessGateError` refuses to record or return latency unless
     ``correct is True``.
   - Every timed repeat runs on distinct fresh seeded inputs and returns its
     exact timed output buffer for shape + parity verification.
   - Measured latency below the physical HBM roofline floor
     (``bytes_touched / sustained_bw``) is withheld as
     ``below_physical_roofline_floor``.
   - :func:`verify_negative_control` verifies deliberately broken witnesses fail
     the gate before trusting any passing receipt.
4. **CUDA-safe isolation.** Never sets ``RLIMIT_AS`` on CUDA workers (which breaks
   CUDA virtual address reservation). Supports hardened ``docker_gpu`` (unique
   ``--name``, ``docker kill`` on timeout, ``--gpus device=...`` without
   forwarding host ``CUDA_VISIBLE_DEVICES``, scrubbed ``-e`` env vars, writable
   ``/tmp/triton_cache`` tmpfs) and ``subprocess_local`` (``python -P``,
   scrubbed env, ``RLIMIT_CPU``, ``start_new_session=True``, ``os.killpg`` on
   timeout), recording ``isolation_mode``, ``backend``, and ``device`` in every
   receipt.
"""

from __future__ import annotations

import array
import ast
import hashlib
import json
import math
import os
import secrets
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.kernels.roofline import (
    DTYPE_ITEMSIZE_BYTES,
    PhysicalFloorCheck,
    RooflineMeasurement,
    check_physical_floor,
    compute_bytes_touched,
)

__all__ = [
    "ADVERSARIAL_CASES",
    "ALLOWED_KERNEL_IMPORT_ROOTS",
    "DTYPE_TOLERANCES",
    "EDGE_PRIME_SHAPES",
    "FORBIDDEN_KERNEL_MODULE_PREFIXES",
    "FORBIDDEN_KERNEL_NAMES",
    "ISOLATION_DOCKER_CPU",
    "ISOLATION_DOCKER_GPU",
    "ISOLATION_SUBPROCESS_LOCAL",
    "STAGE_NAMES",
    "CorrectnessGateError",
    "KnobSpec",
    "StageResult",
    "TimingResult",
    "VerificationReceipt",
    "build_docker_run_cmd",
    "cast_nested_to_dtype",
    "cast_value_to_dtype",
    "compare_buffers_strict",
    "generate_deterministic_input",
    "read_binary_f64",
    "resolve_isolation_mode",
    "validate_kernel_source_ast",
    "validate_knobs",
    "verify_kernel_candidate",
    "verify_negative_control",
    "write_binary_f64",
]

ISOLATION_DOCKER_CPU = "docker_cpu"
ISOLATION_DOCKER_GPU = "docker_gpu"
ISOLATION_SUBPROCESS_LOCAL = "subprocess_local"

STAGE_NAMES: tuple[str, ...] = (
    "smoke",
    "shape_dtype_sweep",
    "adversarial_stability",
    "determinism",
    "edge_shapes",
)

ADVERSARIAL_CASES: tuple[str, ...] = (
    "near_max",
    "near_zero",
    "mixed_scale",
    "all_zeros",
    "all_same",
)

EDGE_PRIME_SHAPES: tuple[int, ...] = (1023, 1537, 127)

# Per-dtype default tolerances (atol, rtol), plus tighter/wider per-op overrides.
DTYPE_TOLERANCES: dict[str, dict[str, tuple[float, float]]] = {
    "default": {
        "fp32": (1e-5, 1e-4),
        "fp16": (1e-2, 1e-2),
        "bf16": (2e-2, 2e-2),
    },
    "gemm": {
        "fp32": (1e-4, 1e-3),
        "fp16": (2e-2, 2e-2),
        "bf16": (3e-2, 3e-2),
    },
    "gemv": {
        "fp32": (1e-4, 1e-3),
        "fp16": (2e-2, 2e-2),
        "bf16": (3e-2, 3e-2),
    },
    "causal_attn": {
        "fp32": (1e-4, 1e-3),
        "fp16": (2e-2, 2e-2),
        "bf16": (3e-2, 3e-2),
    },
    "softmax": {
        "fp32": (1e-5, 1e-4),
        "fp16": (5e-4, 1e-2),
        "bf16": (1e-3, 2e-2),
    },
    "rmsnorm": {
        "fp32": (1e-5, 1e-4),
        "fp16": (1e-2, 1e-2),
        "bf16": (2e-2, 2e-2),
    },
    "layernorm": {
        "fp32": (1e-5, 1e-4),
        "fp16": (1e-2, 1e-2),
        "bf16": (2e-2, 2e-2),
    },
    "topk8": {
        "fp32": (1e-5, 1e-4),
        "fp16": (5e-3, 1e-2),
        "bf16": (1e-2, 2e-2),
    },
    "quantize_g64": {
        "fp32": (1e-5, 1e-4),
        "fp16": (5e-4, 1e-2),
        "bf16": (1e-3, 2e-2),
    },
}

_SAFE_CHILD_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_HOME",
    "CUDA_PATH",
    "LD_LIBRARY_PATH",
    "TRITON_CACHE_DIR",
    "TMPDIR",
    "HOME",
)

# Keys from scrubbed env safe to forward inside a Docker container.
# Intentionally EXCLUDES host CUDA_VISIBLE_DEVICES because Docker --gpus device=...
# already remaps the selected GPU(s) to ordinal 0..k inside the container.
_DOCKER_FORWARD_ENV_KEYS: tuple[str, ...] = (
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONNOUSERSITE",
)


class CorrectnessGateError(RuntimeError):
    """Raised whenever latency or promotion is requested for an unverified kernel."""


@dataclass(frozen=True)
class KnobSpec:
    """Strict allowlist specification for a single kernel tuning knob."""

    name: str
    kind: str = "int"  # "int", "float", "bool", "str"
    allowed_values: tuple[Any, ...] = ()
    min_value: float | None = None
    max_value: float | None = None

    def validate(self, value: Any) -> str | None:
        if self.kind == "bool":
            if not isinstance(value, bool):
                return f"knob {self.name!r} must be bool, got {type(value).__name__}"
        elif self.kind == "int":
            if not isinstance(value, int) or isinstance(value, bool):
                return f"knob {self.name!r} must be int, got {type(value).__name__}"
        elif self.kind == "float":
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                return f"knob {self.name!r} must be finite float, got {value!r}"
        elif self.kind == "str":
            if not isinstance(value, str) or not value.strip():
                return f"knob {self.name!r} must be non-empty str"
        else:
            return f"knob {self.name!r} has unsupported spec kind {self.kind!r}"

        if self.allowed_values and value not in self.allowed_values:
            return f"knob {self.name!r}={value!r} not in allowed {self.allowed_values!r}"
        if self.min_value is not None and float(value) < self.min_value:
            return f"knob {self.name!r}={value!r} < min {self.min_value}"
        if self.max_value is not None and float(value) > self.max_value:
            return f"knob {self.name!r}={value!r} > max {self.max_value}"
        return None


def validate_knobs(
    knobs: Mapping[str, Any] | None,
    allowed_knobs: Mapping[str, KnobSpec] | None = None,
) -> tuple[bool, list[str]]:
    """Fail-closed knob validator rejecting unknown or malformed parameters."""
    if not knobs:
        return True, []
    if not isinstance(knobs, Mapping):
        return False, ["knobs must be a mapping"]
    if allowed_knobs is None:
        return False, [f"unknown knob(s) provided with empty allowlist: {sorted(knobs)}"]

    errors: list[str] = []
    for key, value in sorted(knobs.items()):
        if not isinstance(key, str) or key not in allowed_knobs:
            errors.append(f"unknown knob {key!r}")
            continue
        err = allowed_knobs[key].validate(value)
        if err is not None:
            errors.append(err)
    return (not errors), errors


@dataclass(frozen=True)
class StageResult:
    """Parent-computed verification outcome for one correctness stage."""

    stage: str
    passed: bool
    skipped: bool = False
    cases_run: int = 0
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    tol_atol: float = 0.0
    tol_rtol: float = 0.0
    signal_margin: float | None = None
    error_class: str = ""
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "passed": self.passed,
            "skipped": self.skipped,
            "cases_run": self.cases_run,
            "max_abs_err": self.max_abs_err,
            "max_rel_err": self.max_rel_err,
            "tol_atol": self.tol_atol,
            "tol_rtol": self.tol_rtol,
            "signal_margin": self.signal_margin,
            "error_class": self.error_class,
            "message": self.message,
        }


@dataclass(frozen=True)
class TimingResult:
    """Verified timing result gated by correctness, timed-output parity, and HBM floor."""

    valid: bool
    candidate_us: float | None = None
    baseline_us: float | None = None
    speedup: float | None = None
    rounds: int = 0
    interleaved: bool = False
    l2_flushed: bool = False
    timed_output_verified: bool = False
    physical_floor: PhysicalFloorCheck | None = None
    reason: str = ""
    worker_tier: str = "tier_0"

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "candidate_us": self.candidate_us,
            "baseline_us": self.baseline_us,
            "speedup": self.speedup,
            "rounds": self.rounds,
            "interleaved": self.interleaved,
            "l2_flushed": self.l2_flushed,
            "timed_output_verified": self.timed_output_verified,
            "physical_floor": self.physical_floor.as_dict() if self.physical_floor else None,
            "reason": self.reason,
            "worker_tier": self.worker_tier,
        }


@dataclass(frozen=True)
class VerificationReceipt:
    """Immutable parent-graded verification record for one kernel candidate."""

    status: str  # "PASS" | "FAIL" | "INCOMPLETE" | "ERROR"
    correct: bool
    compiled: bool
    isolation_mode: str
    worker_tier: str
    replaced_count: int
    known_knobs_only: bool
    op_family: str = ""
    kernel_sha256: str = ""
    backend: str = "python_array"
    device: str = "cpu"
    stages: list[StageResult] = field(default_factory=list)
    negative_control_passed: bool = False
    timing: TimingResult | None = None
    error_class: str = ""
    error_message: str = ""
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def require_latency_us(self) -> float:
        """Physically refuse to expose latency unless full correctness and floor checks passed."""
        if not self.correct or self.status != "PASS":
            raise CorrectnessGateError(
                f"Refusing to report latency for non-passing candidate "
                f"(status={self.status!r}, correct={self.correct}, error_class={self.error_class!r})."
            )
        if self.timing is None or not self.timing.valid or self.timing.candidate_us is None:
            reason = self.timing.reason if self.timing else "no_timing_recorded"
            raise CorrectnessGateError(
                f"Refusing to report invalid timing (reason={reason!r})."
            )
        return float(self.timing.candidate_us)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "correct": self.correct,
            "compiled": self.compiled,
            "isolation_mode": self.isolation_mode,
            "worker_tier": self.worker_tier,
            "replaced_count": self.replaced_count,
            "known_knobs_only": self.known_knobs_only,
            "op_family": self.op_family,
            "kernel_sha256": self.kernel_sha256,
            "backend": self.backend,
            "device": self.device,
            "stages": [stage.as_dict() for stage in self.stages],
            "negative_control_passed": self.negative_control_passed,
            "timing": self.timing.as_dict() if self.timing else None,
            "error_class": self.error_class,
            "error_message": self.error_message,
            "raw_metadata": dict(self.raw_metadata),
        }


def _normalize_dtype_tag(dtype: str) -> str:
    dt = str(dtype or "fp32").strip().lower().removeprefix("torch.")
    if dt in {"float32", "fp32"}:
        return "fp32"
    if dt in {"float16", "fp16"}:
        return "fp16"
    if dt in {"bfloat16", "bf16"}:
        return "bf16"
    if dt in {"float64", "fp64"}:
        return "fp64"
    if dt in {"int8", "int4", "int32", "int64"}:
        return dt
    return dt


def cast_value_to_dtype(value: float | int, dtype: str) -> float | int:
    """Cast a scalar to exact IEEE-754 ``fp16`` / ``bf16`` / ``fp32`` or integer range."""
    dt = _normalize_dtype_tag(dtype)
    if dt == "int8":
        return int(max(-127, min(127, round(float(value)))))
    if dt == "int4":
        return int(max(-8, min(7, round(float(value)))))
    if dt in {"int32", "int64"}:
        return int(round(float(value)))

    v = float(value)
    if not math.isfinite(v):
        return v
    if dt == "fp16":
        clamped = max(-65504.0, min(65504.0, v))
        return float(struct.unpack("<e", struct.pack("<e", clamped))[0])
    if dt == "bf16":
        packed = struct.pack("<f", max(-3.38e38, min(3.38e38, v)))
        (bits,) = struct.unpack("<I", packed)
        rounding_bias = 0x7FFF + ((bits >> 16) & 1)
        rounded = (bits + rounding_bias) & 0xFFFF0000
        return float(struct.unpack("<f", struct.pack("<I", rounded))[0])
    if dt == "fp32":
        return float(struct.unpack("<f", struct.pack("<f", max(-3.4e38, min(3.4e38, v))))[0])
    return v


def cast_nested_to_dtype(data: Any, dtype: str) -> Any:
    """Recursively cast a nested Python sequence (or scalar) to ``dtype``."""
    if isinstance(data, list):
        return [cast_nested_to_dtype(item, dtype) for item in data]
    if isinstance(data, tuple):
        return [cast_nested_to_dtype(item, dtype) for item in data]
    return cast_value_to_dtype(data, dtype)


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def _reshape_flat(flat: Sequence[Any], shape: Sequence[int]) -> Any:
    dims = [int(d) for d in shape]
    if not dims:
        return flat[0] if flat else 0.0
    if len(dims) == 1:
        return list(flat[: dims[0]])
    stride = _numel(dims[1:])
    return [
        _reshape_flat(flat[i * stride : (i + 1) * stride], dims[1:])
        for i in range(dims[0])
    ]


def _shape_of_nested(obj: Any) -> tuple[int, ...]:
    if isinstance(obj, (list, tuple)):
        if not obj:
            return (0,)
        return (len(obj), *_shape_of_nested(obj[0]))
    return ()


def _flatten_nested(obj: Any) -> list[float]:
    if isinstance(obj, (list, tuple)):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_nested(item))
        return out
    return [float(obj)]


def get_tolerances(op_family: str, dtype: str) -> tuple[float, float]:
    """Return ``(atol, rtol)`` for ``(op_family, dtype)``."""
    family_map = DTYPE_TOLERANCES.get(op_family, DTYPE_TOLERANCES["default"])
    dt = _normalize_dtype_tag(dtype)
    return family_map.get(dt, DTYPE_TOLERANCES["default"].get(dt, (1e-2, 1e-2)))


def write_binary_f64(path: Path, values: Sequence[float | int]) -> None:
    """Write a raw little-endian float64 buffer with a 1-uint64 element count header."""
    buf = array.array("d", (float(v) for v in values))
    if sys.byteorder != "little":
        buf.byteswap()
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(buf)))
        buf.tofile(handle)


def read_binary_f64(path: Path) -> list[float]:
    """Read a raw little-endian float64 buffer written by :func:`write_binary_f64`."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"truncated binary buffer {path}")
    (count,) = struct.unpack("<Q", raw[:8])
    expected_bytes = 8 + count * 8
    if len(raw) != expected_bytes:
        raise ValueError(
            f"binary buffer length mismatch in {path}: expected {expected_bytes}, got {len(raw)}"
        )
    buf = array.array("d")
    buf.frombytes(raw[8:])
    if sys.byteorder != "little":
        buf.byteswap()
    return list(buf)


def generate_deterministic_input(
    size: int,
    *,
    seed: int,
    case: str = "standard",
) -> list[float]:
    """Generate deterministic float inputs for standard and adversarial test regimes."""
    if size <= 0:
        return []
    if case == "all_zeros":
        return [0.0] * size
    if case == "all_same":
        return [0.42] * size

    # Deterministic xorshift64* PRNG (stdlib-only, cross-platform identical).
    state = (seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    if state == 0:
        state = 0xD1B54A32D192ED03

    out: list[float] = []
    for idx in range(size):
        state ^= (state >> 12) & 0xFFFFFFFFFFFFFFFF
        state ^= (state << 25) & 0xFFFFFFFFFFFFFFFF
        state ^= (state >> 27) & 0xFFFFFFFFFFFFFFFF
        u = ((state * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) / float(1 << 64)
        centered = (u * 2.0) - 1.0  # [-1, 1)
        if case == "near_max":
            out.append(centered * 512.0)
        elif case == "near_zero":
            out.append(centered * 1e-3)
        elif case == "mixed_scale":
            scale = 128.0 if (idx % 4 == 0) else (1e-2 if (idx % 4 == 1) else 1.0)
            out.append(centered * scale)
        else:
            out.append(centered * 2.0)
    return out


def _generate_typed_tensor(
    shape: Sequence[int],
    dtype: str,
    *,
    seed: int,
    regime: str = "standard",
    kind: str = "float",
    slot_upper: int | None = None,
) -> tuple[Any, list[float]]:
    """Generate a deterministic typed tensor (nested list + flat float64 vector)."""
    n = _numel(shape)
    dt = _normalize_dtype_tag(dtype)

    if kind == "slot_indices":
        upper = max(n, int(slot_upper or n))
        # Deterministic unique slot indices in [0, upper)
        state = (seed ^ 0xA24BAED4963EE407) & 0xFFFFFFFFFFFFFFFF
        pool = list(range(upper))
        for i in range(n):
            state ^= (state >> 12) & 0xFFFFFFFFFFFFFFFF
            state ^= (state << 25) & 0xFFFFFFFFFFFFFFFF
            state ^= (state >> 27) & 0xFFFFFFFFFFFFFFFF
            j = i + (int((state * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) % (upper - i))
            pool[i], pool[j] = pool[j], pool[i]
        flat_vals: list[float | int] = [int(pool[i]) for i in range(n)]
    elif kind == "positive_scale":
        raw = generate_deterministic_input(n, seed=seed, case=regime)
        if regime == "all_zeros":
            flat_vals = [cast_value_to_dtype(0.0, dt) for _ in raw]
        else:
            flat_vals = [cast_value_to_dtype(abs(v) * 0.05 + 0.01, dt) for v in raw]
    elif dt == "int8":
        raw = generate_deterministic_input(n, seed=seed, case=regime)
        if regime == "all_zeros":
            flat_vals = [0] * n
        elif regime == "all_same":
            flat_vals = [17] * n
        else:
            flat_vals = [int(max(-127, min(127, round(v * 32.0)))) for v in raw]
    elif dt == "int4":
        raw = generate_deterministic_input(n, seed=seed, case=regime)
        if regime == "all_zeros":
            flat_vals = [0] * n
        elif regime == "all_same":
            flat_vals = [3] * n
        else:
            flat_vals = [int(max(-8, min(7, round(v * 3.5)))) for v in raw]
    else:
        raw = generate_deterministic_input(n, seed=seed, case=regime)
        flat_vals = [cast_value_to_dtype(v, dt) for v in raw]

    nested = _reshape_flat(flat_vals, shape)
    return nested, [float(v) for v in flat_vals]


_CPU_TIMED_N_REPS = 20
_GPU_TIMED_N_REPS = 8
_GPU_MAX_BRACKET_CYCLES = 256
_GPU_TARGET_BRACKET_US = 3000.0
_GPU_DISTINCT_CYCLE_POOL_BYTES = 128 * 1024 * 1024
_INT_DTYPES = frozenset({"int8", "int4", "int32", "int64"})

# Clean kernel import allowlist and forbidden introspection / escape constructs.
ALLOWED_KERNEL_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "math",
        "cmath",
        "functools",
        "itertools",
        "operator",
        "typing",
        "torch",
        "triton",
        "numpy",
        "scipy",
    }
)

FORBIDDEN_KERNEL_MODULE_PREFIXES: tuple[str, ...] = (
    "torch._C",
    "torch.cuda.Event",
    "torch.cuda.event",
    "torch.cuda._utils",
)

FORBIDDEN_KERNEL_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__subclasses__",
        "__globals__",
        "__closure__",
        "__code__",
        "__import__",
        "__loader__",
        "__spec__",
        "__bases__",
        "__mro__",
        "__class__",
        "__dict__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__traceback__",
        "f_locals",
        "f_globals",
        "f_back",
        "f_builtins",
        "f_code",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "tb_frame",
        "_getframe",
        "eval",
        "exec",
        "compile",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "memoryview",
        "id",
        "data_ptr",
        "storage",
        "untyped_storage",
        "typed_storage",
        "_C",
        "Event",
    }
)


def _check_kernel_module_allowed(module_name: str) -> str | None:
    """Return an error reason if ``module_name`` is outside the clean kernel allowlist."""
    mod = str(module_name or "").strip()
    if not mod:
        return "empty import target"
    for prefix in FORBIDDEN_KERNEL_MODULE_PREFIXES:
        if mod == prefix or mod.startswith(prefix + "."):
            return f"forbidden kernel module {mod!r}"
    root = mod.split(".", 1)[0]
    if root not in ALLOWED_KERNEL_IMPORT_ROOTS:
        return f"disallowed kernel import {mod!r} (allowed roots: {sorted(ALLOWED_KERNEL_IMPORT_ROOTS)})"
    return None


def validate_kernel_source_ast(source: str) -> tuple[bool, str, str]:
    """Static AST sandbox check blocking non-kernel imports and frame/reflection escapes.

    Returns ``(ok, error_class, error_message)``. Syntax errors return
    ``error_class="compile_error"``; disallowed imports or forbidden introspection
    names/attributes return ``error_class="forbidden_kernel_construct"``.
    """
    try:
        tree = ast.parse(source, filename="<kernel_module>")
    except SyntaxError as exc:
        return False, "compile_error", f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                reason = _check_kernel_module_allowed(alias.name)
                if reason is not None:
                    return False, "forbidden_kernel_construct", reason
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "forbidden_kernel_construct", "relative imports are forbidden in kernel sandbox"
            base = node.module or ""
            if base == "__future__":
                if any(alias.name != "annotations" for alias in node.names):
                    return (
                        False,
                        "forbidden_kernel_construct",
                        "only 'from __future__ import annotations' is permitted",
                    )
                continue
            reason = _check_kernel_module_allowed(base)
            if reason is not None:
                return False, "forbidden_kernel_construct", reason
            for alias in node.names:
                if alias.name == "*" and (base == "torch.cuda" or base.startswith("torch.cuda.")):
                    return (
                        False,
                        "forbidden_kernel_construct",
                        f"wildcard import from {base!r} is forbidden in kernel sandbox",
                    )
                if alias.name in FORBIDDEN_KERNEL_NAMES:
                    return (
                        False,
                        "forbidden_kernel_construct",
                        f"forbidden imported name {alias.name!r} from {base!r}",
                    )
                full_target = f"{base}.{alias.name}" if base else alias.name
                sub_reason = _check_kernel_module_allowed(full_target)
                if sub_reason is not None:
                    return False, "forbidden_kernel_construct", sub_reason
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_KERNEL_NAMES:
                return (
                    False,
                    "forbidden_kernel_construct",
                    f"forbidden identifier {node.id!r} in kernel source",
                )
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_KERNEL_NAMES:
                return (
                    False,
                    "forbidden_kernel_construct",
                    f"forbidden attribute {node.attr!r} in kernel source",
                )

    return True, "", ""

# Trusted trivial identity kernel run in a separate worker process to measure
# exact fresh-input-generation + loop + IPC overhead (T_noop) for python_array.
# NEVER runs candidate code, so candidates have ZERO control over T_noop.
_TRUSTED_NOOP_KERNEL_SOURCE = textwrap.dedent(
    """
    REPLACED_COUNT = 1

    def run_kernel(*inputs, **kwargs):
        return inputs[0]
    """
).lstrip()


def _mix64_seed(seed: int, rep: int) -> int:
    """Derive a completely independent 63-bit seed for repeat ``rep`` from ``seed``."""
    if rep == 0:
        return int(seed) & 0x7FFFFFFFFFFFFFFF
    x = ((int(seed) & 0xFFFFFFFFFFFFFFFF) + ((int(rep) + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF


def compare_buffers_strict(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    atol: float,
    rtol: float,
    require_signal_margin: bool = True,
) -> tuple[bool, float, float, float | None, str, str]:
    """Strict parent-side numerical oracle.

    Returns ``(passed, max_abs_err, max_rel_err, signal_margin, error_class, message)``.
    Any non-finite candidate value where reference is finite fails loudly; all-NaN
    outputs are NEVER masked.
    """
    if len(reference) != len(candidate):
        return (
            False,
            math.inf,
            math.inf,
            None,
            "shape_mismatch",
            f"expected {len(reference)} elements, got {len(candidate)}",
        )
    if not reference:
        return True, 0.0, 0.0, None, "", "empty buffer"

    max_abs = 0.0
    max_rel = 0.0
    max_ref_mag = 0.0
    worst_idx = -1
    exceeded = False

    for idx, (ref_v, cand_v) in enumerate(zip(reference, candidate, strict=True)):
        r = float(ref_v)
        c = float(cand_v)
        if math.isfinite(r):
            if not math.isfinite(c):
                return (
                    False,
                    math.inf,
                    math.inf,
                    None,
                    "non_finite_output",
                    f"candidate produced non-finite value {c!r} at index {idx} where reference={r!r}",
                )
            mag = abs(r)
            if mag > max_ref_mag:
                max_ref_mag = mag
            abs_err = abs(c - r)
            tol = atol + rtol * mag
            rel_err = abs_err / max(mag, 1e-12)
            if abs_err > max_abs:
                max_abs = abs_err
            if rel_err > max_rel:
                max_rel = rel_err
            if abs_err > tol and not exceeded:
                exceeded = True
                worst_idx = idx
        else:
            # If reference itself is non-finite on an extreme input, require exact kind match.
            if math.isnan(r) != math.isnan(c):
                return (
                    False,
                    math.inf,
                    math.inf,
                    None,
                    "non_finite_mismatch",
                    f"non-finite mismatch at index {idx}: ref={r!r}, cand={c!r}",
                )
            if math.isinf(r) and (not math.isinf(c) or (r > 0) != (c > 0)):
                return (
                    False,
                    math.inf,
                    math.inf,
                    None,
                    "non_finite_mismatch",
                    f"infinity sign mismatch at index {idx}: ref={r!r}, cand={c!r}",
                )

    eff_tol = atol + rtol * max_ref_mag
    signal_margin = (max_ref_mag / eff_tol) if (eff_tol > 0.0 and max_ref_mag > 0.0) else None

    if exceeded:
        return (
            False,
            max_abs,
            max_rel,
            signal_margin,
            "numerical_mismatch",
            f"index {worst_idx} exceeded tolerance (max_abs={max_abs:.6g}, atol={atol}, rtol={rtol})",
        )

    if require_signal_margin and max_ref_mag > 0.0 and signal_margin is not None and signal_margin < 1.0:
        return (
            False,
            max_abs,
            max_rel,
            signal_margin,
            "insufficient_signal_margin",
            f"signal-to-tolerance margin {signal_margin:.4f}x < 1.0x",
        )

    return True, max_abs, max_rel, signal_margin, "", "ok"


def _docker_gpu_available(docker_image: str) -> bool:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        info = subprocess.run(
            [docker_bin, "info", "--format", "{{.Runtimes}}"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if info.returncode != 0 or "nvidia" not in (info.stdout or "").lower():
            return False
        img = subprocess.run(
            [docker_bin, "image", "inspect", docker_image],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return img.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _docker_cpu_image_available(docker_image: str) -> bool:
    if sys.platform != "linux":
        return False
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    try:
        img = subprocess.run(
            [docker_bin, "image", "inspect", docker_image],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return img.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_isolation_mode(
    requested: str = "auto",
    *,
    docker_image: str = "pytorch/pytorch:latest",
    backend: str | None = None,
) -> str:
    """Resolve worker isolation mode (``docker_gpu``, ``docker_cpu``, or ``subprocess_local``).

    When ``backend`` is supplied, loudly rejects incompatible combinations
    (``docker_cpu`` on non-``cpu_c11`` backends, or ``docker_gpu`` on ``cpu_c11``)
    before any worker dispatch.
    """
    mode = (requested or "auto").strip().lower()
    norm_backend = str(backend).strip().lower() if backend is not None else None
    if norm_backend is not None:
        if mode == ISOLATION_DOCKER_CPU and norm_backend != "cpu_c11":
            raise ValueError(
                f"isolation={requested!r} ('docker_cpu') is only valid for backend='cpu_c11', "
                f"not backend={backend!r}."
            )
        if mode in (ISOLATION_DOCKER_GPU, "docker") and norm_backend == "cpu_c11":
            raise ValueError(
                f"isolation={requested!r} ('docker_gpu') is incompatible with backend='cpu_c11'; "
                "use isolation='docker_cpu'."
            )
    if mode == ISOLATION_SUBPROCESS_LOCAL or mode == "local":
        return ISOLATION_SUBPROCESS_LOCAL
    if mode == ISOLATION_DOCKER_CPU:
        cpu_img = (
            "actuator-cpu-c11:latest"
            if docker_image == "pytorch/pytorch:latest"
            else docker_image
        )
        if not _docker_cpu_image_available(cpu_img):
            raise RuntimeError(
                f"isolation={requested!r} requested docker_cpu, but Linux Docker with image "
                f"{cpu_img!r} is unavailable."
            )
        return ISOLATION_DOCKER_CPU
    if mode == ISOLATION_DOCKER_GPU or mode == "docker":
        if not _docker_gpu_available(docker_image):
            raise RuntimeError(
                f"isolation={requested!r} requested docker_gpu, but Docker with NVIDIA runtime "
                f"and image {docker_image!r} is unavailable."
            )
        return ISOLATION_DOCKER_GPU
    if mode == "auto":
        return (
            ISOLATION_DOCKER_GPU
            if _docker_gpu_available(docker_image)
            else ISOLATION_SUBPROCESS_LOCAL
        )
    raise ValueError(
        f"Unsupported isolation mode {requested!r}; expected 'auto', 'docker_gpu', 'docker_cpu', or 'subprocess_local'."
    )


def _scrubbed_child_env() -> dict[str, str]:
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    for key in _SAFE_CHILD_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    return env


def _format_docker_gpu_arg(raw_devices: str) -> str:
    """Format a single or comma-separated GPU list cleanly for Docker ``--gpus``."""
    parts = [part.strip() for part in raw_devices.split(",") if part.strip()]
    if not parts:
        return "all"
    joined = ",".join(parts)
    if len(parts) > 1:
        # Docker's --gpus uses CSV parsing; quoting keeps multi-device lists in a single field.
        return f'"device={joined}"'
    return f"device={joined}"


def build_docker_run_cmd(
    *,
    container_name: str,
    work_dir: Path,
    script_path: Path,
    job_path: Path,
    docker_image: str = "pytorch/pytorch:latest",
    gpu_device: int | str | None = None,
    scrubbed_env: Mapping[str, str] | None = None,
) -> list[str]:
    """Build a hardened ``docker run`` invocation with unique name, GPU pin, scrubbed env, and Triton tmpfs."""
    env_map = dict(scrubbed_env) if scrubbed_env is not None else _scrubbed_child_env()
    if gpu_device is not None and str(gpu_device).strip() != "":
        gpu_arg = _format_docker_gpu_arg(str(gpu_device).strip())
    elif env_map.get("CUDA_VISIBLE_DEVICES"):
        gpu_arg = _format_docker_gpu_arg(str(env_map["CUDA_VISIBLE_DEVICES"]).strip())
    else:
        gpu_arg = "all"

    cmd = [
        "docker",
        "run",
        "-i",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--gpus",
        gpu_arg,
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--tmpfs",
        "/tmp:rw,size=256m",
        "--tmpfs",
        "/tmp/triton_cache:rw,size=256m",
        "-e",
        "TRITON_CACHE_DIR=/tmp/triton_cache",
        "-e",
        "TMPDIR=/tmp",
    ]
    for key in _DOCKER_FORWARD_ENV_KEYS:
        val = env_map.get(key)
        if val is not None:
            cmd.extend(["-e", f"{key}={val}"])
    cmd.extend(
        [
            "-v",
            f"{work_dir}:{work_dir}:rw",
            docker_image,
            "python3",
            "-P",
            str(script_path),
            str(job_path),
        ]
    )
    return cmd


# True process-separated dumb candidate/baseline worker script.
# CRITICAL ANTI-CHEAT DESIGN:
# 1. NEVER imports `time`, NEVER holds a wall clock, and NEVER writes a verdict!
#    - For `cuda_torch`: captures C-level CUDA timing primitives (`_C._cuda_synchronize`,
#      `_C._CudaEventBase.{record,elapsed_time,synchronize}`, pre-allocated Event pair,
#      default stream, and a 64 MiB L2 flush buffer) BEFORE compiling/execing candidate
#      source, pre-generates all `N` completely fresh independent GPU inputs before timing,
#      runs 3 untimed warmups on separate warmup seeds, flushes L2 before every repeat,
#      and returns median/total event microseconds over the private fd-1 protocol channel
#      for parent wall-clock cross-checking (`T_parent_wall_us >= total_event_us * 0.80`).
#    - For `python_array`: timing is measured strictly in the trusted parent process via
#      separate candidate, baseline, and trusted no-op workers on identical fresh inputs.
# 2. Fresh cryptographic seeds are sent by the parent AFTER candidate module load, and
#    `run_batch` generates a COMPLETELY FRESH, INDEPENDENT random input tuple for EVERY
#    repeat `rep = 0..n_reps-1` via `_mix64(seed, rep)` so a candidate CANNOT pre-compute
#    at import time, cache rep 0, or delta-patch reuse across repeats.
# 3. `dump_output` is called strictly AFTER timing stops and validates exact concrete
#    output types (`list`/`tuple`/`float`/`int` on CPU; exact CUDA `torch.Tensor` on GPU)
#    so a candidate CANNOT return lazy objects that defer computation out of `run_batch`.
# 4. Immediately duplicates fd 1 to a private protocol fd inside _run_worker()'s
#    local closure and redirects fd 1 -> fd 2 so ANY candidate print() or
#    os.write(1, ...) goes to stderr and CANNOT forge protocol messages.
# 5. Freezes all private I/O and (for cuda_torch) torch/CUDA C-level primitives BEFORE
#    compiling or executing untrusted candidate source.
# 6. Fails loudly with error_class="cuda_unavailable" when backend=="cuda_torch"
#    and CUDA is unavailable (NEVER falls back to CPU).
# 7. NEVER sets RLIMIT_AS (which breaks CUDA virtual memory reservation).
# 8. Exits via frozen os._exit(0) so candidate atexit handlers cannot tamper.
_ISOLATED_WORKER_SCRIPT = textwrap.dedent(
    """
    import array
    import ast
    import builtins as _builtins_mod
    import json
    import math
    import os
    import struct
    import sys


    def _run_worker():
        # Lock fd 1 and freeze all trusted primitives BEFORE candidate code ever loads.
        _proto_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr

        _os_write = os.write
        _os_close = os.close
        _os_exit = os._exit
        _os_unlink = os.unlink
        _os_path_dirname = os.path.dirname
        _os_path_abspath = os.path.abspath
        _os_path_join = os.path.join
        _json_dumps = json.dumps
        _json_loads = json.loads
        _open_fn = open
        _struct_pack = struct.pack
        _struct_unpack = struct.unpack
        _array_cls = array.array
        _ast_parse = ast.parse
        _ast_walk = ast.walk
        _ast_Import = ast.Import
        _ast_ImportFrom = ast.ImportFrom
        _ast_Name = ast.Name
        _ast_Attribute = ast.Attribute
        _real_import = _builtins_mod.__import__
        _build_class = _builtins_mod.__build_class__
        _byteorder = sys.byteorder
        _isfinite = math.isfinite
        _stdin = sys.stdin
        _type = type
        _list = list
        _tuple = tuple
        _float = float
        _int = int
        _int_dtypes = frozenset(("int8", "int4", "int32", "int64"))
        _allowed_import_roots = frozenset((
            "math", "cmath", "functools", "itertools", "operator",
            "typing", "torch", "triton", "numpy", "scipy",
        ))
        _forbidden_mod_prefixes = (
            "torch._C", "torch.cuda.Event", "torch.cuda.event", "torch.cuda._utils",
        )
        _forbidden_names = frozenset((
            "__builtins__", "__subclasses__", "__globals__", "__closure__", "__code__",
            "__import__", "__loader__", "__spec__", "__bases__", "__mro__", "__class__",
            "__dict__", "__getattribute__", "__setattr__", "__delattr__", "__traceback__",
            "f_locals", "f_globals", "f_back", "f_builtins", "f_code",
            "gi_frame", "cr_frame", "ag_frame", "tb_frame", "_getframe",
            "eval", "exec", "compile", "open", "getattr", "setattr", "delattr",
            "globals", "locals", "vars", "dir", "breakpoint", "input", "memoryview",
            "id", "data_ptr", "storage", "untyped_storage", "typed_storage",
            "_C", "Event",
        ))

        def _check_mod_allowed(mod_name):
            mod = str(mod_name or "").strip()
            if not mod:
                return "empty import target"
            for pref in _forbidden_mod_prefixes:
                if mod == pref or mod.startswith(pref + "."):
                    return f"forbidden kernel module {mod!r}"
            root = mod.split(".", 1)[0]
            if root not in _allowed_import_roots:
                return f"disallowed kernel import {mod!r}"
            return None

        def _validate_ast(src):
            try:
                tree = _ast_parse(src, "<kernel_module>")
            except SyntaxError as exc:
                return False, "compile_error", f"SyntaxError: {exc}"
            for node in _ast_walk(tree):
                if isinstance(node, _ast_Import):
                    for alias in node.names:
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
                        if alias.name == "*" and (base == "torch.cuda" or base.startswith("torch.cuda.")):
                            return False, "forbidden_kernel_construct", f"wildcard import from {base!r} is forbidden"
                        if alias.name in _forbidden_names:
                            return False, "forbidden_kernel_construct", f"forbidden imported name {alias.name!r}"
                        full = f"{base}.{alias.name}" if base else alias.name
                        sub_err = _check_mod_allowed(full)
                        if sub_err is not None:
                            return False, "forbidden_kernel_construct", sub_err
                elif isinstance(node, _ast_Name):
                    if node.id in _forbidden_names:
                        return False, "forbidden_kernel_construct", f"forbidden identifier {node.id!r}"
                elif isinstance(node, _ast_Attribute):
                    if node.attr in _forbidden_names:
                        return False, "forbidden_kernel_construct", f"forbidden attribute {node.attr!r}"
            return True, "", ""

        def _safe_import(name, globs=None, locs=None, fromlist=(), level=0):
            if level and level > 0:
                raise ImportError("relative imports are forbidden in kernel sandbox")
            mod_str = str(name or "")
            if mod_str == "__future__":
                if fromlist and all(str(x) == "annotations" for x in fromlist):
                    return _real_import(name, globs, locs, fromlist, level)
                raise ImportError("only 'from __future__ import annotations' is allowed in kernel sandbox")
            err = _check_mod_allowed(mod_str)
            if err is not None:
                raise ImportError(err)
            if fromlist:
                for item in fromlist:
                    it = str(item)
                    if it == "*" and (mod_str == "torch.cuda" or mod_str.startswith("torch.cuda.")):
                        raise ImportError(f"wildcard import from {mod_str!r} is forbidden in kernel sandbox")
                    if it in _forbidden_names:
                        raise ImportError(f"forbidden imported name {it!r} in kernel sandbox")
                    sub_err = _check_mod_allowed(f"{mod_str}.{it}")
                    if sub_err is not None:
                        raise ImportError(sub_err)
            return _real_import(name, globs, locs, fromlist, level)

        _safe_builtin_names = (
            "None", "True", "False", "Ellipsis", "NotImplemented",
            "bool", "int", "float", "complex", "str", "bytes", "bytearray",
            "list", "tuple", "dict", "set", "frozenset", "slice", "range",
            "object", "super", "property", "staticmethod", "classmethod", "type",
            "abs", "all", "any", "bin", "chr", "divmod", "enumerate", "filter",
            "format", "hash", "hex", "isinstance", "issubclass", "hasattr",
            "callable", "iter", "len", "map", "max", "min", "next", "oct", "ord",
            "pow", "print", "repr", "reversed", "round", "sorted", "sum", "zip",
            "Exception", "BaseException", "ArithmeticError", "AssertionError",
            "AttributeError", "BufferError", "EOFError", "FloatingPointError",
            "GeneratorExit", "ImportError", "IndexError", "KeyError", "LookupError",
            "MemoryError", "NameError", "NotImplementedError", "OSError",
            "OverflowError", "RecursionError", "ReferenceError", "RuntimeError",
            "StopAsyncIteration", "StopIteration", "SyntaxError", "SystemError",
            "TypeError", "UnboundLocalError", "UnicodeError", "ValueError",
            "ZeroDivisionError", "Warning", "UserWarning", "RuntimeWarning",
        )
        _safe_builtins = {
            k: getattr(_builtins_mod, k)
            for k in _safe_builtin_names
            if hasattr(_builtins_mod, k)
        }
        _safe_builtins["__build_class__"] = _build_class
        _safe_builtins["__import__"] = _safe_import

        def _send(payload):
            raw = (_json_dumps(payload, separators=(",", ":")) + "\\n").encode("utf-8")
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                n = _os_write(_proto_fd, view[written:])
                if n <= 0:
                    raise OSError("short write on protocol fd")
                written += n

        def _exit_now(code=0):
            try:
                _os_close(_proto_fd)
            except OSError:
                pass
            _os_exit(code)

        def _write_f64(path, vals):
            buf = _array_cls("d", (_float(v) for v in vals))
            if _byteorder != "little":
                buf.byteswap()
            with _open_fn(path, "wb") as fh:
                fh.write(_struct_pack("<Q", len(buf)))
                buf.tofile(fh)

        def _norm_dt(dtype):
            dt = str(dtype or "fp32").strip().lower().removeprefix("torch.")
            if dt in ("float32", "fp32"):
                return "fp32"
            if dt in ("float16", "fp16"):
                return "fp16"
            if dt in ("bfloat16", "bf16"):
                return "bf16"
            if dt in ("float64", "fp64"):
                return "fp64"
            return dt

        def _cast_scalar(val, dtype):
            dt = _norm_dt(dtype)
            if dt == "int8":
                return _int(max(-127, min(127, round(_float(val)))))
            if dt == "int4":
                return _int(max(-8, min(7, round(_float(val)))))
            if dt in ("int32", "int64"):
                return _int(round(_float(val)))
            v = _float(val)
            if not _isfinite(v):
                return v
            if dt == "fp16":
                c = max(-65504.0, min(65504.0, v))
                return _float(_struct_unpack("<e", _struct_pack("<e", c))[0])
            if dt == "bf16":
                packed = _struct_pack("<f", max(-3.38e38, min(3.38e38, v)))
                (bits,) = _struct_unpack("<I", packed)
                bias = 0x7FFF + ((bits >> 16) & 1)
                rounded = (bits + bias) & 0xFFFF0000
                return _float(_struct_unpack("<f", _struct_pack("<I", rounded))[0])
            if dt == "fp32":
                return _float(_struct_unpack("<f", _struct_pack("<f", max(-3.4e38, min(3.4e38, v))))[0])
            return v

        def _numel(shape):
            n = 1
            for d in shape:
                n *= _int(d)
            return n

        def _reshape(flat, shape):
            dims = [_int(d) for d in shape]
            if not dims:
                return flat[0] if flat else 0.0
            if len(dims) == 1:
                return _list(flat[:dims[0]])
            stride = _numel(dims[1:])
            return [_reshape(flat[i * stride:(i + 1) * stride], dims[1:]) for i in range(dims[0])]

        def _gen_det_floats(size, seed, regime):
            if size <= 0:
                return []
            if regime == "all_zeros":
                return [0.0] * size
            if regime == "all_same":
                return [0.42] * size
            state = (_int(seed) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            if state == 0:
                state = 0xD1B54A32D192ED03
            out = []
            scale_inv = 1.0 / _float(1 << 64)
            for idx in range(size):
                state ^= (state >> 12) & 0xFFFFFFFFFFFFFFFF
                state ^= (state << 25) & 0xFFFFFFFFFFFFFFFF
                state ^= (state >> 27) & 0xFFFFFFFFFFFFFFFF
                u = ((state * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) * scale_inv
                centered = (u * 2.0) - 1.0
                if regime == "near_max":
                    out.append(centered * 512.0)
                elif regime == "near_zero":
                    out.append(centered * 1e-3)
                elif regime == "mixed_scale":
                    sc = 128.0 if (idx % 4 == 0) else (1e-2 if (idx % 4 == 1) else 1.0)
                    out.append(centered * sc)
                else:
                    out.append(centered * 2.0)
            return out

        def _gen_py_tensor(shape, dtype_tag, seed, regime, kind, slot_upper):
            n = _numel(shape)
            dt = _norm_dt(dtype_tag)
            if kind == "slot_indices":
                upper = max(n, _int(slot_upper or n))
                state = (_int(seed) ^ 0xA24BAED4963EE407) & 0xFFFFFFFFFFFFFFFF
                pool = _list(range(upper))
                for i in range(n):
                    state ^= (state >> 12) & 0xFFFFFFFFFFFFFFFF
                    state ^= (state << 25) & 0xFFFFFFFFFFFFFFFF
                    state ^= (state >> 27) & 0xFFFFFFFFFFFFFFFF
                    j = i + (_int((state * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) % (upper - i))
                    pool[i], pool[j] = pool[j], pool[i]
                flat_vals = [_int(pool[i]) for i in range(n)]
            elif kind == "positive_scale":
                raw = _gen_det_floats(n, seed, regime)
                if regime == "all_zeros":
                    flat_vals = [_cast_scalar(0.0, dt) for _ in raw]
                else:
                    flat_vals = [_cast_scalar(abs(v) * 0.05 + 0.01, dt) for v in raw]
            elif dt == "int8":
                raw = _gen_det_floats(n, seed, regime)
                if regime == "all_zeros":
                    flat_vals = [0] * n
                elif regime == "all_same":
                    flat_vals = [17] * n
                else:
                    flat_vals = [_int(max(-127, min(127, round(v * 32.0)))) for v in raw]
            elif dt == "int4":
                raw = _gen_det_floats(n, seed, regime)
                if regime == "all_zeros":
                    flat_vals = [0] * n
                elif regime == "all_same":
                    flat_vals = [3] * n
                else:
                    flat_vals = [_int(max(-8, min(7, round(v * 3.5)))) for v in raw]
            else:
                raw = _gen_det_floats(n, seed, regime)
                flat_vals = [_cast_scalar(v, dt) for v in raw]
            return _reshape(flat_vals, shape)

        def _mix64(seed, rep):
            if rep == 0:
                return _int(seed) & 0x7FFFFFFFFFFFFFFF
            x = ((_int(seed) & 0xFFFFFFFFFFFFFFFF) + ((_int(rep) + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            return (x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF

        def _concrete_shape(obj):
            t = _type(obj)
            if t is _list or t is _tuple:
                if not obj:
                    return [0]
                return [len(obj)] + _concrete_shape(obj[0])
            if t is _float or t is _int:
                return []
            raise TypeError(
                f"non-concrete output type {t.__name__!r}; expected built-in list/tuple of float/int"
            )

        def _concrete_flatten(obj):
            t = _type(obj)
            if t is _list or t is _tuple:
                out = []
                for item in obj:
                    out.extend(_concrete_flatten(item))
                return out
            if t is _float or t is _int:
                return [_float(obj)]
            raise TypeError(
                f"non-concrete output type {t.__name__!r}; expected built-in list/tuple of float/int"
            )

        def _apply_cpu_rlimit(cpu_limit_s):
            # Intentionally NEVER set RLIMIT_AS: CUDA reserves huge virtual address ranges.
            if os.name != "posix" or not cpu_limit_s:
                return
            try:
                import resource
                soft = max(1, _int(cpu_limit_s))
                resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 2))
            except Exception:
                pass

        job_path = sys.argv[1]
        cand_py_path = _os_path_join(_os_path_dirname(_os_path_abspath(job_path)), "cand_module.py")
        with _open_fn(job_path, "r", encoding="utf-8") as fh:
            job = _json_loads(fh.read())
        try:
            _os_unlink(job_path)
        except OSError:
            pass

        _apply_cpu_rlimit(job.get("cpu_limit_s", 30))

        backend = str(job.get("backend") or "python_array")
        source_code = str(job["source"])
        entrypoint = str(job.get("entrypoint") or "run_kernel")
        knobs = dict(job.get("knobs") or {})
        device_label = "cpu"

        # Freeze torch / CUDA C-level timing & I/O primitives BEFORE candidate code ever loads.
        _cuda_dev = None
        _cuda_sync = None
        _event_record = None
        _event_elapsed = None
        _event_sync = None
        _cur_stream = None
        _set_stream = None
        _start_ev = None
        _end_ev = None
        _empty_l2 = None
        _l2_zero = None
        _clock_a = None
        _clock_b = None
        _torch_matmul = None
        _torch_save = None
        _torch_Tensor = None
        _torch_Generator = None
        _torch_rand = None
        _torch_zeros = None
        _torch_full = None
        _torch_randperm = None
        _torch_arange = None
        _torch_ones = None
        _torch_clamp = None
        _torch_round = None
        _torch_dtype_map = None

        if backend == "cuda_torch":
            try:
                import torch as _t
            except Exception as exc:
                _send({
                    "event": "ready",
                    "compiled": False,
                    "device": "cpu",
                    "error_class": "cuda_unavailable",
                    "error_message": f"backend='cuda_torch' failed to import torch: {type(exc).__name__}: {exc}",
                })
                _exit_now(0)
            if not bool(_t.cuda.is_available()):
                _send({
                    "event": "ready",
                    "compiled": False,
                    "device": "cpu",
                    "error_class": "cuda_unavailable",
                    "error_message": (
                        "backend='cuda_torch' requires an available CUDA GPU "
                        "(torch.cuda.is_available() is False); refusing to fall back to CPU."
                    ),
                })
                _exit_now(0)
            cur_dev = _int(_t.cuda.current_device())
            device_label = f"cuda:{cur_dev}"
            _cuda_dev = _t.device(device_label)
            _c_mod = getattr(_t, "_C", None)
            _c_cuda_sync = getattr(_c_mod, "_cuda_synchronize", None)
            _cuda_sync = _c_cuda_sync if callable(_c_cuda_sync) else _t.cuda.synchronize
            _c_event_base = getattr(_c_mod, "_CudaEventBase", None)
            _Event = _t.cuda.Event
            _event_record = getattr(_c_event_base, "record", None) or _Event.record
            _event_elapsed = getattr(_c_event_base, "elapsed_time", None) or _Event.elapsed_time
            _event_sync = getattr(_c_event_base, "synchronize", None) or _Event.synchronize
            _cur_stream = _t.cuda.current_stream(_cuda_dev)
            _set_stream = _t.cuda.set_stream
            _start_ev = _Event(enable_timing=True)
            _end_ev = _Event(enable_timing=True)
            _empty_l2 = _t.empty(_int(64 * 1024 * 1024 // 4), dtype=_t.int32, device=_cuda_dev)
            _l2_zero = _empty_l2.zero_
            _clock_a = _t.randn((1024, 1024), dtype=_t.float16, device=_cuda_dev)
            _clock_b = _t.randn((1024, 1024), dtype=_t.float16, device=_cuda_dev)
            _torch_matmul = _t.matmul
            _torch_save = _t.save
            _torch_Tensor = _t.Tensor
            _torch_Generator = _t.Generator
            _torch_rand = _t.rand
            _torch_zeros = _t.zeros
            _torch_full = _t.full
            _torch_randperm = _t.randperm
            _torch_arange = _t.arange
            _torch_ones = _t.ones
            _torch_clamp = _t.clamp
            _torch_round = _t.round
            _torch_dtype_map = {
                "fp16": _t.float16,
                "bf16": _t.bfloat16,
                "fp32": _t.float32,
                "fp64": _t.float64,
                "int8": _t.int8,
                "int4": _t.int8,
                "int32": _t.int32,
                "int64": _t.int64,
            }

        def _gen_gpu_tensor(shape, dtype_tag, seed, regime, kind, slot_upper):
            dt_key = _norm_dt(dtype_tag)
            t_dt = _torch_dtype_map.get(dt_key, _torch_dtype_map["fp32"])
            gen = _torch_Generator(device=_cuda_dev)
            gen.manual_seed(_int(seed) & 0x7FFFFFFFFFFFFFFF)
            dims = _tuple(_int(d) for d in shape)
            numel = 1
            for d in dims:
                numel *= d

            if kind == "slot_indices":
                upper = max(numel, _int(slot_upper or numel))
                perm = _torch_randperm(upper, generator=gen, device=_cuda_dev)[:numel]
                return perm.reshape(dims).to(t_dt)

            if regime == "all_zeros":
                return _torch_zeros(dims, dtype=t_dt, device=_cuda_dev)

            if regime == "all_same":
                if dt_key == "int8":
                    return _torch_full(dims, 17, dtype=_torch_dtype_map["int8"], device=_cuda_dev)
                if dt_key == "int4":
                    return _torch_full(dims, 3, dtype=_torch_dtype_map["int8"], device=_cuda_dev)
                fill_v = 0.05 if kind == "positive_scale" else 0.42
                return _torch_full(dims, fill_v, dtype=t_dt, device=_cuda_dev)

            base = _torch_rand(dims, generator=gen, device=_cuda_dev, dtype=_torch_dtype_map["fp32"]) * 2.0 - 1.0
            if regime == "near_max":
                base = base * 512.0
            elif regime == "near_zero":
                base = base * 1e-3
            elif regime == "mixed_scale":
                idx = _torch_arange(numel, device=_cuda_dev)
                scales = _torch_ones(numel, device=_cuda_dev, dtype=_torch_dtype_map["fp32"])
                scales[idx % 4 == 0] = 128.0
                scales[idx % 4 == 1] = 1e-2
                base = base * scales.reshape(dims)
            else:
                base = base * 2.0

            if kind == "positive_scale":
                return (base.abs() * 0.05 + 0.01).to(t_dt)
            if dt_key == "int8":
                return _torch_clamp(_torch_round(base * 32.0), -127, 127).to(_torch_dtype_map["int8"])
            if dt_key == "int4":
                return _torch_clamp(_torch_round(base * 3.5), -8, 7).to(_torch_dtype_map["int8"])
            return base.to(t_dt)

        # 1. Static AST sandbox check, then compile & execute ONCE with restricted builtins.
        ast_ok, ast_err_cls, ast_err_msg = _validate_ast(source_code)
        if not ast_ok:
            _send({
                "event": "ready",
                "compiled": False,
                "device": device_label,
                "error_class": ast_err_cls,
                "error_message": ast_err_msg,
            })
            _exit_now(0)

        try:
            with _open_fn(cand_py_path, "w", encoding="utf-8") as _cand_fh:
                _cand_fh.write(source_code)
            code_obj = compile(source_code, cand_py_path, "exec")
        except Exception as exc:
            _send({
                "event": "ready",
                "compiled": False,
                "device": device_label,
                "error_class": "compile_error",
                "error_message": f"{type(exc).__name__}: {exc}",
            })
            _exit_now(0)

        mod_ns = {
            "__name__": "__actuator_kernel__",
            "__file__": cand_py_path,
            "__builtins__": _safe_builtins,
        }
        try:
            exec(code_obj, mod_ns, mod_ns)
        except Exception as exc:
            _send({
                "event": "ready",
                "compiled": False,
                "device": device_label,
                "error_class": "compile_error",
                "error_message": f"{type(exc).__name__}: {exc}",
            })
            _exit_now(0)

        fn = mod_ns.get(entrypoint)
        if not callable(fn):
            _send({
                "event": "ready",
                "compiled": False,
                "device": device_label,
                "error_class": "missing_entrypoint",
                "error_message": f"module did not define callable {entrypoint!r}",
            })
            _exit_now(0)

        replaced_count = _int(mod_ns.get("REPLACED_COUNT", 1))
        _send({
            "event": "ready",
            "compiled": True,
            "replaced_count": replaced_count,
            "device": device_label,
        })

        def _pump_gpu_clock(target_ms):
            if backend != "cuda_torch" or target_ms <= 0.0:
                return
            warmed_ms = 0.0
            iters = 0
            while warmed_ms < target_ms and iters < 400:
                _set_stream(_cur_stream)
                _event_record(_start_ev, _cur_stream)
                for _ in range(4):
                    _ = _torch_matmul(_clock_a, _clock_b)
                _set_stream(_cur_stream)
                _event_record(_end_ev, _cur_stream)
                _event_sync(_end_ev)
                warmed_ms += _float(_event_elapsed(_start_ev, _end_ev))
                iters += 1
            _cuda_sync()

        def _clone_gpu_output(res):
            rt_res = _type(res)
            if rt_res is _torch_Tensor:
                return res.detach().clone()
            if rt_res is _tuple or rt_res is _list:
                return [
                    x.detach().clone() if _type(x) is _torch_Tensor else x
                    for x in res
                ]
            return res

        # 2. Serve parent-driven zero-disk-IO `warmup_kernel`, `lock_clock`, `prepare_batch`, `exec_prepared`, `run_batch`, `dump_output`.
        last_outputs = None
        last_case_id = None
        last_num_outputs = 1
        prepared_inputs = None
        prepared_case_id = None
        prepared_num_outputs = 1
        _gpu_clock_warmed = False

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
            case_id = req.get("case_id", "")

            if cmd == "quit":
                break

            if cmd == "prepare_batch":
                try:
                    input_specs = req["input_specs"]
                    input_kinds = req.get("input_kinds") or ["float"] * len(input_specs)
                    slot_upper = req.get("slot_upper")
                    regime = str(req.get("regime") or "standard")
                    seed = _int(req["seed"])
                    n_reps = max(1, _int(req.get("n_reps", 1)))
                    num_outputs = max(1, _int(req.get("num_outputs", 1)))
                    fresh_in = []
                    for rep in range(n_reps):
                        rep_seed = _mix64(seed, rep)
                        rep_in = []
                        for i, (shp, dt) in enumerate(input_specs):
                            kd = input_kinds[i] if i < len(input_kinds) else "float"
                            rep_in.append(_gen_py_tensor(shp, dt, rep_seed + i * 7919, regime, kd, slot_upper))
                        fresh_in.append(rep_in)
                    prepared_inputs = fresh_in
                    prepared_case_id = case_id
                    prepared_num_outputs = num_outputs
                    _send({
                        "event": "prepared",
                        "ok": True,
                        "req_id": req_id,
                        "case_id": case_id,
                    })
                except Exception as exc:
                    prepared_inputs = None
                    prepared_case_id = None
                    _send({
                        "event": "prepared",
                        "ok": False,
                        "req_id": req_id,
                        "case_id": case_id,
                        "error_class": "runtime_error",
                        "error_message": f"prepare_batch:{case_id}: {type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "exec_prepared":
                try:
                    if prepared_inputs is None or prepared_case_id != case_id:
                        raise ValueError(
                            f"exec_prepared mismatch: requested {case_id!r}, prepared {prepared_case_id!r}"
                        )
                    local_in = prepared_inputs
                    num_outputs = _int(req.get("num_outputs", prepared_num_outputs))
                    prepared_inputs = None
                    prepared_case_id = None
                    outputs_all = [fn(*rep_in, **knobs) for rep_in in local_in]
                    last_outputs = outputs_all
                    last_case_id = case_id
                    last_num_outputs = num_outputs
                    _send({
                        "event": "batch_done",
                        "ok": True,
                        "req_id": req_id,
                        "case_id": case_id,
                    })
                except Exception as exc:
                    prepared_inputs = None
                    prepared_case_id = None
                    last_outputs = None
                    last_case_id = None
                    _send({
                        "event": "batch_done",
                        "ok": False,
                        "req_id": req_id,
                        "case_id": case_id,
                        "error_class": "runtime_error",
                        "error_message": f"{case_id}: {type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "lock_clock":
                try:
                    clock_ms = _float(req.get("clock_ms", 15.0))
                    if backend == "cuda_torch":
                        _pump_gpu_clock(clock_ms)
                        _gpu_clock_warmed = True
                    _send({
                        "event": "lock_done",
                        "ok": True,
                        "req_id": req_id,
                        "case_id": case_id,
                    })
                except Exception as exc:
                    _send({
                        "event": "lock_done",
                        "ok": False,
                        "req_id": req_id,
                        "case_id": case_id,
                        "error_class": "runtime_error",
                        "error_message": f"lock_clock: {type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "warmup_kernel":
                try:
                    input_specs = req["input_specs"]
                    input_kinds = req.get("input_kinds") or ["float"] * len(input_specs)
                    slot_upper = req.get("slot_upper")
                    regime = str(req.get("regime") or "standard")
                    w_seed_base = _int(req["seed"])
                    clock_ms = _float(req.get("clock_ms", 150.0))
                    est_us = 0.0
                    if backend == "cuda_torch":
                        # 3 untimed warmup calls on temporary warmup inputs ONLY (fresh_inputs do not exist!).
                        for w_idx in range(3):
                            ws = _mix64(w_seed_base, 0x10000 + w_idx)
                            w_in = [
                                _gen_gpu_tensor(
                                    shp,
                                    dt,
                                    ws + i * 7919,
                                    regime,
                                    input_kinds[i] if i < len(input_kinds) else "float",
                                    slot_upper,
                                )
                                for i, (shp, dt) in enumerate(input_specs)
                            ]
                            _set_stream(_cur_stream)
                            _ = fn(*w_in, **knobs)
                            _cuda_sync()
                            del w_in
                        # Sustained GEMM clock lock so GPU reaches boost clock before probe & timing.
                        _pump_gpu_clock(clock_ms)
                        _gpu_clock_warmed = True
                        # Distinct-input warm probe (fresh temporary inputs per call, never reusing 1 input 8x).
                        p_first = [
                            _gen_gpu_tensor(
                                shp,
                                dt,
                                _mix64(w_seed_base, 0x20000) + i * 7919,
                                regime,
                                input_kinds[i] if i < len(input_kinds) else "float",
                                slot_upper,
                            )
                            for i, (shp, dt) in enumerate(input_specs)
                        ]
                        p_rep_bytes = 0
                        for t_obj in p_first:
                            p_rep_bytes += _int(t_obj.numel()) * _int(t_obj.element_size())
                        p_count = max(1, min(8, (64 * 1024 * 1024) // max(1, p_rep_bytes)))
                        p_inputs = [p_first]
                        for p_idx in range(1, p_count):
                            p_seed = _mix64(w_seed_base, 0x20000 + p_idx * 1009)
                            p_inputs.append([
                                _gen_gpu_tensor(
                                    shp,
                                    dt,
                                    p_seed + i * 7919,
                                    regime,
                                    input_kinds[i] if i < len(input_kinds) else "float",
                                    slot_upper,
                                )
                                for i, (shp, dt) in enumerate(input_specs)
                            ])
                        _set_stream(_cur_stream)
                        _l2_zero()
                        _l2_zero()
                        _event_record(_start_ev, _cur_stream)
                        for p_in in p_inputs:
                            _ = fn(*p_in, **knobs)
                        _set_stream(_cur_stream)
                        _event_record(_end_ev, _cur_stream)
                        _event_sync(_end_ev)
                        est_us = (_float(_event_elapsed(_start_ev, _end_ev)) * 1000.0) / _float(p_count)
                        _cuda_sync()
                        del p_inputs, p_first
                    _send({
                        "event": "warmup_done",
                        "ok": True,
                        "req_id": req_id,
                        "case_id": case_id,
                        "est_us": est_us,
                    })
                except Exception as exc:
                    _send({
                        "event": "warmup_done",
                        "ok": False,
                        "req_id": req_id,
                        "case_id": case_id,
                        "error_class": "runtime_error",
                        "error_message": f"warmup_kernel: {type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "run_batch":
                try:
                    input_specs = req["input_specs"]
                    input_kinds = req.get("input_kinds") or ["float"] * len(input_specs)
                    slot_upper = req.get("slot_upper")
                    regime = str(req.get("regime") or "standard")
                    seed = _int(req["seed"])
                    n_reps = max(1, _int(req.get("n_reps", 1)))
                    is_timed = bool(req.get("timed", False))
                    num_outputs = max(1, _int(req.get("num_outputs", 1)))

                    reply_extra = {}

                    if backend == "cuda_torch":
                        if is_timed and not _gpu_clock_warmed:
                            # Fallback warmup strictly BEFORE generating fresh_inputs!
                            for w_idx in range(3):
                                ws = _mix64(seed, 0x10000 + w_idx)
                                w_in = [
                                    _gen_gpu_tensor(
                                        shp,
                                        dt,
                                        ws + i * 7919,
                                        regime,
                                        input_kinds[i] if i < len(input_kinds) else "float",
                                        slot_upper,
                                    )
                                    for i, (shp, dt) in enumerate(input_specs)
                                ]
                                _set_stream(_cur_stream)
                                _ = fn(*w_in, **knobs)
                                _cuda_sync()
                                del w_in
                            _pump_gpu_clock(150.0)
                            _gpu_clock_warmed = True

                        # Generate all N completely fresh independent GPU input tuples strictly AFTER warmup!
                        fresh_inputs = []
                        for rep in range(n_reps):
                            rep_seed = _mix64(seed, rep)
                            rep_in = []
                            for i, (shp, dt) in enumerate(input_specs):
                                kd = input_kinds[i] if i < len(input_kinds) else "float"
                                rep_in.append(_gen_gpu_tensor(shp, dt, rep_seed + i * 7919, regime, kd, slot_upper))
                            fresh_inputs.append(rep_in)

                        outputs_all = []
                        if is_timed:
                            single_rep_bytes = 0
                            if fresh_inputs:
                                for t_obj in fresh_inputs[0]:
                                    single_rep_bytes += _int(t_obj.numel()) * _int(t_obj.element_size())
                            max_distinct_cycles = max(
                                1,
                                (128 * 1024 * 1024) // max(1, single_rep_bytes * n_reps),
                            )
                            k_cycles = max(1, min(256, max_distinct_cycles, _int(req.get("k_cycles") or 1)))
                            check_cycle = _int(req.get("check_cycle", k_cycles - 1))
                            if check_cycle < 0 or check_cycle >= k_cycles:
                                check_cycle = k_cycles - 1

                            # Pre-build strictly distinct per-cycle inputs BEFORE timing starts
                            # (NEVER reusing fresh_inputs across cycles!).
                            # Cycle `check_cycle` always uses exact parent-graded `fresh_inputs`.
                            if k_cycles > 1:
                                cycle_inputs = []
                                for cyc in range(k_cycles):
                                    if cyc == check_cycle:
                                        cycle_inputs.append(fresh_inputs)
                                    else:
                                        cyc_reps = []
                                        for rep in range(n_reps):
                                            c_seed = _mix64(seed, (cyc + 1) * 10007 + rep)
                                            c_in = []
                                            for i, (shp, dt) in enumerate(input_specs):
                                                kd = input_kinds[i] if i < len(input_kinds) else "float"
                                                c_in.append(_gen_gpu_tensor(shp, dt, c_seed + i * 7919, regime, kd, slot_upper))
                                            cyc_reps.append(c_in)
                                        cycle_inputs.append(cyc_reps)
                            else:
                                cycle_inputs = [fresh_inputs]

                            final_outputs = [None] * n_reps
                            _set_stream(_cur_stream)
                            # Two 64 MiB L2 flushes flush L2 before the bracket and give Python
                            # queue head-start ahead of the GPU before start_ev is recorded.
                            _l2_zero()
                            _l2_zero()
                            _event_record(_start_ev, _cur_stream)
                            for cyc in range(k_cycles):
                                cyc_reps = cycle_inputs[cyc]
                                for rep in range(n_reps):
                                    res = fn(*cyc_reps[rep], **knobs)
                                    if cyc == check_cycle:
                                        final_outputs[rep] = res
                            _set_stream(_cur_stream)
                            _event_record(_end_ev, _cur_stream)
                            _event_sync(_end_ev)
                            bracket_us = _float(_event_elapsed(_start_ev, _end_ev)) * 1000.0
                            del cycle_inputs
                            for res in final_outputs:
                                outputs_all.append(_clone_gpu_output(res))
                            _cuda_sync()
                            total_calls = n_reps * k_cycles
                            reply_extra["event_median_us"] = bracket_us / _float(total_calls)
                            reply_extra["event_total_us"] = bracket_us
                            reply_extra["k_cycles"] = k_cycles
                            reply_extra["total_calls"] = total_calls
                            reply_extra["l2_flushed"] = True
                            reply_extra["fresh_inputs_per_cycle"] = True
                        else:
                            for rep in range(n_reps):
                                _set_stream(_cur_stream)
                                res = fn(*fresh_inputs[rep], **knobs)
                                _cuda_sync()
                                outputs_all.append(_clone_gpu_output(res))
                    else:
                        # Generate completely fresh independent Python inputs for EVERY repeat.
                        fresh_inputs = []
                        for rep in range(n_reps):
                            rep_seed = _mix64(seed, rep)
                            rep_in = []
                            for i, (shp, dt) in enumerate(input_specs):
                                kd = input_kinds[i] if i < len(input_kinds) else "float"
                                rep_in.append(_gen_py_tensor(shp, dt, rep_seed + i * 7919, regime, kd, slot_upper))
                            fresh_inputs.append(rep_in)

                        outputs_all = []
                        for rep in range(n_reps):
                            res = fn(*fresh_inputs[rep], **knobs)
                            outputs_all.append(res)

                    last_outputs = outputs_all
                    last_case_id = case_id
                    last_num_outputs = num_outputs
                    reply_payload = {
                        "event": "batch_done",
                        "ok": True,
                        "req_id": req_id,
                        "case_id": case_id,
                    }
                    reply_payload.update(reply_extra)
                    _send(reply_payload)
                except Exception as exc:
                    last_outputs = None
                    last_case_id = None
                    _send({
                        "event": "batch_done",
                        "ok": False,
                        "req_id": req_id,
                        "case_id": case_id,
                        "error_class": "runtime_error",
                        "error_message": f"{case_id}: {type(exc).__name__}: {exc}",
                    })
                continue

            if cmd == "dump_output":
                try:
                    if last_case_id != case_id or last_outputs is None:
                        raise ValueError(
                            f"dump_output case mismatch: requested {case_id!r}, buffered {last_case_id!r}"
                        )
                    num_outputs = _int(req.get("num_outputs", last_num_outputs))
                    if "rep_output_paths" in req:
                        rep_output_paths = [_list(p) for p in req["rep_output_paths"]]
                    else:
                        rep_output_paths = [_list(req["output_paths"])]
                    if len(rep_output_paths) != len(last_outputs):
                        raise ValueError(
                            f"expected {len(last_outputs)} repeat output path groups, got {len(rep_output_paths)}"
                        )

                    rep_shapes = []
                    for rep_res, output_paths in zip(last_outputs, rep_output_paths):
                        if len(output_paths) != num_outputs:
                            raise ValueError(f"expected {num_outputs} output paths, got {len(output_paths)}")
                        if num_outputs > 1:
                            rt = _type(rep_res)
                            if (rt is not _tuple and rt is not _list) or len(rep_res) != num_outputs:
                                raise TypeError(
                                    f"expected built-in tuple/list of {num_outputs} outputs, got {rt.__name__}"
                                )
                            items = _list(rep_res)
                        else:
                            items = [rep_res]

                        shapes_out = []
                        for item, out_p in zip(items, output_paths):
                            if backend == "cuda_torch":
                                if _type(item) is not _torch_Tensor or not bool(item.is_cuda):
                                    raise TypeError(
                                        f"expected concrete CUDA torch.Tensor output, got {_type(item).__name__}"
                                    )
                                shapes_out.append([_int(d) for d in item.shape])
                                _torch_save(item.detach().cpu(), out_p)
                            else:
                                shapes_out.append(_concrete_shape(item))
                                _write_f64(out_p, _concrete_flatten(item))
                        rep_shapes.append(shapes_out)

                    last_outputs = None
                    last_case_id = None
                    _send({
                        "event": "dump_done",
                        "ok": True,
                        "req_id": req_id,
                        "case_id": case_id,
                        "rep_shapes": rep_shapes,
                        "shapes": rep_shapes[-1] if rep_shapes else [],
                    })
                except TypeError as exc:
                    last_outputs = None
                    last_case_id = None
                    _send({
                        "event": "dump_done",
                        "ok": False,
                        "req_id": req_id,
                        "case_id": case_id,
                        "error_class": "non_concrete_output",
                        "error_message": f"{case_id}: {exc}",
                    })
                except Exception as exc:
                    last_outputs = None
                    last_case_id = None
                    _send({
                        "event": "dump_done",
                        "ok": False,
                        "req_id": req_id,
                        "case_id": case_id,
                        "error_class": "runtime_error",
                        "error_message": f"{case_id}: {type(exc).__name__}: {exc}",
                    })
                continue

            _send({
                "event": "error",
                "ok": False,
                "req_id": req_id,
                "case_id": case_id,
                "error_class": "protocol_violation",
                "error_message": f"unknown worker command {cmd!r}",
            })

        _exit_now(0)


    if __name__ == "__main__":
        _run_worker()
    """
).lstrip()


# Trusted on-GPU CUDA generator, PyTorch reference evaluator, and tensor comparator.
# Spawned STRICTLY AFTER the candidate worker has finished and exited (ZERO reference
# files are EVER written to disk!). NEVER imports or executes untrusted candidate source!
_CUDA_TRUSTED_WORKER_SCRIPT = textwrap.dedent(
    """
    import json
    import math
    import os
    import sys


    def _run_trusted_cuda():
        _proto_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr

        def _send(payload):
            raw = (json.dumps(payload, separators=(",", ":")) + "\\n").encode("utf-8")
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                n = os.write(_proto_fd, view[written:])
                if n <= 0:
                    raise OSError("short write on protocol fd")
                written += n

        def _exit_now(code=0):
            try:
                os.close(_proto_fd)
            except OSError:
                pass
            os._exit(code)

        job_path = sys.argv[1]
        with open(job_path, "r", encoding="utf-8") as fh:
            job = json.loads(fh.read())
        try:
            os.unlink(job_path)
        except OSError:
            pass

        try:
            import torch
        except Exception as exc:
            _send({
                "event": "ready",
                "ok": False,
                "device": "cpu",
                "error_class": "cuda_unavailable",
                "error_message": f"backend='cuda_torch' failed to import torch: {type(exc).__name__}: {exc}",
            })
            _exit_now(0)

        if not bool(torch.cuda.is_available()):
            _send({
                "event": "ready",
                "ok": False,
                "device": "cpu",
                "error_class": "cuda_unavailable",
                "error_message": (
                    "backend='cuda_torch' requires an available CUDA GPU "
                    "(torch.cuda.is_available() is False); refusing to fall back to CPU."
                ),
            })
            _exit_now(0)

        cur_dev = int(torch.cuda.current_device())
        device_label = f"cuda:{cur_dev}"
        dev = torch.device(device_label)

        dtype_map = {
            "fp16": torch.float16,
            "float16": torch.float16,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp32": torch.float32,
            "float32": torch.float32,
            "fp64": torch.float64,
            "float64": torch.float64,
            "int8": torch.int8,
            "int4": torch.int8,
            "int32": torch.int32,
            "int64": torch.int64,
        }
        elem_bytes = {
            "fp16": 2,
            "bf16": 2,
            "fp32": 4,
            "fp64": 8,
            "int8": 1,
            "int4": 1,
            "int32": 4,
            "int64": 8,
        }
        int_dtypes = frozenset(("int8", "int4", "int32", "int64"))

        def _norm_dt(dtype_tag):
            dt = str(dtype_tag or "fp32").strip().lower().removeprefix("torch.")
            if dt in ("float32", "fp32"):
                return "fp32"
            if dt in ("float16", "fp16"):
                return "fp16"
            if dt in ("bfloat16", "bf16"):
                return "bf16"
            if dt in ("float64", "fp64"):
                return "fp64"
            return dt

        ref_source = str(job.get("reference_source") or "")
        entrypoint = str(job.get("entrypoint") or "run_kernel")
        if not ref_source.strip():
            _send({
                "event": "ready",
                "ok": False,
                "device": device_label,
                "error_class": "missing_reference_source",
                "error_message": "backend='cuda_torch' requires reference_source for on-GPU trusted verification.",
            })
            _exit_now(0)

        ref_ns = {"__name__": "__actuator_trusted_ref__"}
        try:
            exec(compile(ref_source, "<trusted_reference>", "exec"), ref_ns, ref_ns)
            ref_fn = ref_ns.get(entrypoint)
            if not callable(ref_fn):
                raise ValueError(f"reference_source did not define callable {entrypoint!r}")
        except Exception as exc:
            _send({
                "event": "ready",
                "ok": False,
                "device": device_label,
                "error_class": "reference_error",
                "error_message": f"{type(exc).__name__}: {exc}",
            })
            _exit_now(0)

        def _gen_gpu_tensor(shape, dtype_tag, seed, regime, kind, slot_upper):
            dt_key = _norm_dt(dtype_tag)
            t_dt = dtype_map.get(dt_key, torch.float32)
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
            dims = tuple(int(d) for d in shape)
            numel = 1
            for d in dims:
                numel *= d

            if kind == "slot_indices":
                upper = max(numel, int(slot_upper or numel))
                perm = torch.randperm(upper, generator=gen, device=dev)[:numel]
                return perm.reshape(dims).to(t_dt)

            if regime == "all_zeros":
                return torch.zeros(dims, dtype=t_dt, device=dev)

            if regime == "all_same":
                if dt_key == "int8":
                    return torch.full(dims, 17, dtype=torch.int8, device=dev)
                if dt_key == "int4":
                    return torch.full(dims, 3, dtype=torch.int8, device=dev)
                fill_v = 0.05 if kind == "positive_scale" else 0.42
                return torch.full(dims, fill_v, dtype=t_dt, device=dev)

            base = torch.rand(dims, generator=gen, device=dev, dtype=torch.float32) * 2.0 - 1.0
            if regime == "near_max":
                base = base * 512.0
            elif regime == "near_zero":
                base = base * 1e-3
            elif regime == "mixed_scale":
                idx = torch.arange(numel, device=dev)
                scales = torch.ones(numel, device=dev, dtype=torch.float32)
                scales[idx % 4 == 0] = 128.0
                scales[idx % 4 == 1] = 1e-2
                base = base * scales.reshape(dims)
            else:
                base = base * 2.0

            if kind == "positive_scale":
                return (base.abs() * 0.05 + 0.01).to(t_dt)
            if dt_key == "int8":
                return torch.clamp(torch.round(base * 32.0), -127, 127).to(torch.int8)
            if dt_key == "int4":
                return torch.clamp(torch.round(base * 3.5), -8, 7).to(torch.int8)
            return base.to(t_dt)

        _send({"event": "ready", "ok": True, "device": device_label})

        while True:
            raw_line = sys.stdin.readline()
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            cmd = req.get("cmd")
            req_id = req.get("req_id", "")
            case_id = req.get("case_id", "")

            if cmd == "quit":
                break

            if cmd == "verify_case":
                try:
                    input_specs = req["input_specs"]
                    input_kinds = req.get("input_kinds") or ["float"] * len(input_specs)
                    slot_upper = req.get("slot_upper")
                    seed = int(req["seed"])
                    regime = str(req.get("regime") or "standard")
                    num_outputs = int(req.get("num_outputs", 1))
                    output_dtypes = req.get("output_dtypes") or [req.get("dtype", "fp32")] * num_outputs
                    cand_paths = req["cand_paths"]
                    prev_cand_paths = req.get("prev_cand_paths")
                    atol = float(req["atol"])
                    rtol = float(req["rtol"])

                    gpu_inputs = []
                    total_bytes = 0
                    for idx, (shp, dt) in enumerate(input_specs):
                        kind = input_kinds[idx] if idx < len(input_kinds) else "float"
                        dt_norm = _norm_dt(dt)
                        t = _gen_gpu_tensor(shp, dt, seed + idx * 7919, regime, kind, slot_upper)
                        gpu_inputs.append(t)
                        total_bytes += int(t.numel()) * elem_bytes.get(dt_norm, 2)

                    with torch.no_grad():
                        ref_out = ref_fn(*gpu_inputs)
                    torch.cuda.synchronize()

                    if num_outputs > 1:
                        if not isinstance(ref_out, (tuple, list)) or len(ref_out) != num_outputs:
                            raise ValueError(f"reference returned wrong output count for {case_id}")
                        ref_items = list(ref_out)
                    else:
                        ref_items = [ref_out]

                    for oi, item in enumerate(ref_items):
                        odt = _norm_dt(output_dtypes[oi] if oi < len(output_dtypes) else "fp32")
                        total_bytes += int(item.numel()) * elem_bytes.get(odt, 2)

                    c_max_abs = 0.0
                    c_max_rel = 0.0
                    c_min_margin = None
                    passed = True
                    err_cls = ""
                    err_msg = "ok"

                    for oi, (ref_t, cp) in enumerate(zip(ref_items, cand_paths)):
                        cand_t = torch.load(cp, map_location=dev, weights_only=True)
                        if list(ref_t.shape) != list(cand_t.shape):
                            passed = False
                            err_cls = "shape_mismatch"
                            err_msg = f"{case_id}[{oi}]: expected shape {tuple(ref_t.shape)}, got {tuple(cand_t.shape)}"
                            break

                        if prev_cand_paths is not None:
                            prev_t = torch.load(prev_cand_paths[oi], map_location=dev, weights_only=True)
                            if prev_t.dtype != cand_t.dtype or not bool(torch.equal(prev_t, cand_t)):
                                passed = False
                                err_cls = "non_deterministic"
                                err_msg = f"bitwise mismatch between repeated seeded runs on {case_id}"
                                break

                        ref_f = ref_t.float()
                        cand_f = cand_t.float()
                        ref_fin = torch.isfinite(ref_f)
                        cand_fin = torch.isfinite(cand_f)
                        if bool((ref_fin & ~cand_fin).any().item()):
                            passed = False
                            err_cls = "non_finite_output"
                            err_msg = f"{case_id}[{oi}]: candidate produced NaN/Inf where reference is finite"
                            break
                        if bool((torch.isnan(ref_f) != torch.isnan(cand_f)).any().item()):
                            passed = False
                            err_cls = "non_finite_mismatch"
                            err_msg = f"{case_id}[{oi}]: NaN pattern mismatch"
                            break
                        if bool((torch.isinf(ref_f) & (~torch.isinf(cand_f) | ((ref_f > 0) != (cand_f > 0)))).any().item()):
                            passed = False
                            err_cls = "non_finite_mismatch"
                            err_msg = f"{case_id}[{oi}]: Inf sign mismatch"
                            break

                        out_dt = _norm_dt(output_dtypes[oi] if oi < len(output_dtypes) else "fp32")
                        is_int = out_dt in int_dtypes
                        o_atol, o_rtol = (0.0, 0.0) if is_int else (atol, rtol)

                        if bool(ref_fin.any().item()):
                            rf = ref_f[ref_fin]
                            cf = cand_f[ref_fin]
                            mag = rf.abs()
                            abs_err = (cf - rf).abs()
                            tol = o_atol + o_rtol * mag
                            rel_err = abs_err / torch.clamp_min(mag, 1e-12)
                            m_abs = float(abs_err.max().item())
                            m_rel = float(rel_err.max().item())
                            max_ref_mag = float(mag.max().item())
                            if math.isfinite(m_abs):
                                c_max_abs = max(c_max_abs, m_abs)
                            if math.isfinite(m_rel):
                                c_max_rel = max(c_max_rel, m_rel)
                            eff_tol = o_atol + o_rtol * max_ref_mag
                            margin = (max_ref_mag / eff_tol) if (eff_tol > 0.0 and max_ref_mag > 0.0) else None
                            if margin is not None:
                                c_min_margin = margin if c_min_margin is None else min(c_min_margin, margin)
                            if bool((abs_err > tol).any().item()):
                                passed = False
                                err_cls = "numerical_mismatch"
                                err_msg = f"{case_id}[{oi}]: max_abs={m_abs:.6g} exceeded atol={o_atol}, rtol={o_rtol}"
                                break
                            req_margin = (regime not in ("all_zeros", "near_zero")) and (not is_int)
                            if req_margin and max_ref_mag > 0.0 and margin is not None and margin < 1.0:
                                passed = False
                                err_cls = "insufficient_signal_margin"
                                err_msg = f"{case_id}[{oi}]: signal-to-tolerance margin {margin:.4f}x < 1.0x"
                                break

                    _send({
                        "event": "verify_done",
                        "ok": True,
                        "req_id": req_id,
                        "case_id": case_id,
                        "passed": passed,
                        "max_abs_err": c_max_abs,
                        "max_rel_err": c_max_rel,
                        "signal_margin": c_min_margin,
                        "error_class": err_cls,
                        "error_message": err_msg,
                        "bytes_touched": total_bytes,
                    })
                except Exception as exc:
                    _send({
                        "event": "verify_done",
                        "ok": False,
                        "req_id": req_id,
                        "case_id": case_id,
                        "passed": False,
                        "error_class": "verify_error",
                        "error_message": f"{case_id}: {type(exc).__name__}: {exc}",
                    })
                continue

        _exit_now(0)


    if __name__ == "__main__":
        _run_trusted_cuda()
    """
).lstrip()


class _WorkerSession:
    """Parent-side line-protocol controller for a dumb worker or trusted CUDA worker."""

    def __init__(
        self,
        *,
        script_text: str,
        job_payload: Mapping[str, Any],
        work_dir: Path,
        role: str,
        isolation_mode: str,
        timeout_s: float,
        docker_image: str = "pytorch/pytorch:latest",
        gpu_device: int | str | None = None,
        log_dir: Path | None = None,
    ) -> None:
        self._work_dir = work_dir
        self._role = role
        self._timeout_s = float(timeout_s)
        self._container_name: str | None = None
        stderr_root = log_dir if log_dir is not None else work_dir
        stderr_root.mkdir(parents=True, exist_ok=True)
        self._stderr_path = stderr_root / f"_{role}_stderr.log"
        self._stderr_fh = self._stderr_path.open("wb")
        self._buf = bytearray()
        self._closed = False

        script_path = work_dir / f"_{role}_worker.py"
        job_path = work_dir / f"_{role}_job.json"
        script_path.write_text(script_text, encoding="utf-8")
        job_path.write_text(json.dumps(dict(job_payload)), encoding="utf-8")

        scrubbed_env = _scrubbed_child_env()
        if isolation_mode == ISOLATION_DOCKER_GPU:
            self._container_name = f"actuator-kver-{role}-{os.getpid()}-{uuid.uuid4().hex[:10]}"
            cmd = build_docker_run_cmd(
                container_name=self._container_name,
                work_dir=work_dir,
                script_path=script_path,
                job_path=job_path,
                docker_image=docker_image,
                gpu_device=gpu_device,
                scrubbed_env=scrubbed_env,
            )
        elif isolation_mode == ISOLATION_SUBPROCESS_LOCAL:
            cmd = [sys.executable, "-P", str(script_path), str(job_path)]
        else:
            self._stderr_fh.close()
            raise ValueError(
                f"Unsupported isolation_mode {isolation_mode!r} for Python/CUDA _WorkerSession "
                "(isolation='docker_cpu' is strictly reserved for backend='cpu_c11')."
            )

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            env=scrubbed_env,
            start_new_session=True,
        )

    def stderr_text(self) -> str:
        try:
            self._stderr_fh.flush()
        except OSError:
            pass
        if not self._stderr_path.is_file():
            return ""
        try:
            raw = self._stderr_path.read_bytes()
        except OSError:
            return ""
        return raw[-4096:].decode("utf-8", errors="replace")

    def _read_line(self, deadline: float) -> tuple[bool, dict[str, Any]]:
        assert self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        while True:
            nl_idx = self._buf.find(b"\n")
            if nl_idx != -1:
                line_bytes = bytes(self._buf[:nl_idx])
                del self._buf[: nl_idx + 1]
                text = line_bytes.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    return False, {
                        "error_class": "protocol_violation",
                        "error_message": f"{self._role}: invalid JSON on protocol channel: {exc}",
                    }
                if not isinstance(parsed, dict):
                    return False, {
                        "error_class": "protocol_violation",
                        "error_message": f"{self._role}: protocol payload must be a JSON object",
                    }
                return True, parsed

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self.kill()
                return False, {
                    "error_class": "timeout",
                    "error_message": f"{self._role}: timed out after {self._timeout_s}s",
                }
            ready, _, _ = select.select([fd], [], [], min(remaining, 0.5))
            if not ready:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                rc = self._proc.poll()
                return False, {
                    "error_class": "worker_crash",
                    "error_message": f"{self._role}: worker exited (code={rc}) before replying: {self.stderr_text()}",
                }
            self._buf.extend(chunk)

    def wait_ready(self, deadline: float) -> tuple[bool, dict[str, Any]]:
        ok, msg = self._read_line(deadline)
        if not ok:
            return False, msg
        if msg.get("event") != "ready":
            return False, {
                "error_class": "protocol_violation",
                "error_message": f"{self._role}: expected ready event, got {msg.get('event')!r}",
            }
        return True, msg

    def request(
        self,
        payload: Mapping[str, Any],
        *,
        expected_event: str,
        deadline: float,
    ) -> tuple[bool, dict[str, Any], float]:
        """Send one JSON request and return ``(ok, reply, parent_roundtrip_us)``."""
        assert self._proc.stdin is not None
        req_id = uuid.uuid4().hex[:16]
        case_id = str(payload.get("case_id") or "")
        wire = dict(payload)
        wire["req_id"] = req_id
        encoded = (json.dumps(wire, separators=(",", ":")) + "\n").encode("utf-8")

        t0 = time.perf_counter_ns()
        try:
            self._proc.stdin.write(encoded)
            self._proc.stdin.flush()
        except OSError as exc:
            elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
            return False, {
                "error_class": "worker_crash",
                "error_message": f"{self._role}: stdin write failed: {exc}; {self.stderr_text()}",
            }, elapsed_us

        ok, msg = self._read_line(deadline)
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        if not ok:
            return False, msg, elapsed_us
        if msg.get("event") != expected_event or msg.get("req_id") != req_id or msg.get("case_id") != case_id:
            return False, {
                "error_class": "protocol_violation",
                "error_message": (
                    f"{self._role}: unexpected reply (expected event={expected_event!r}, "
                    f"req_id={req_id!r}, case_id={case_id!r}; got {msg!r})"
                ),
            }, elapsed_us
        if not msg.get("ok"):
            return False, msg, elapsed_us
        return True, msg, elapsed_us

    def kill(self) -> None:
        if self._container_name is not None:
            try:
                subprocess.run(
                    ["docker", "kill", self._container_name],
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self._proc.poll() is None:
            try:
                os.killpg(self._proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    self._proc.kill()
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin is not None and self._proc.poll() is None:
                try:
                    self._proc.stdin.write(b'{"cmd":"quit"}\n')
                    self._proc.stdin.flush()
                except OSError:
                    pass
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.kill()
        finally:
            if self._proc.stdout is not None:
                try:
                    self._proc.stdout.close()
                except OSError:
                    pass
            try:
                self._stderr_fh.close()
            except OSError:
                pass

    def __enter__(self) -> _WorkerSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _build_stage_cases(
    *,
    quick: bool,
    base_seed: int,
    smoke_size: int = 32,
    sweep_sizes: Sequence[int] = (64, 128),
    timed_size: int = 128,
    timed_rounds: int = 5,
    num_inputs: int = 1,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build deterministic parent-owned test cases across all 5 stages + fresh-seeded timed rounds."""
    cases: list[dict[str, Any]] = []
    skipped_stages: list[str] = []

    def _spec_1d(sz: int, dt: str) -> list[tuple[tuple[int, ...], str]]:
        return [((sz,), dt) for _ in range(num_inputs)]

    # Stage 1: smoke
    cases.append(
        {
            "stage": "smoke",
            "case_id": "smoke_0",
            "dtype": "fp32",
            "input_specs": _spec_1d(smoke_size, "fp32"),
            "seed": base_seed + 1,
            "regime": "standard",
            "repeats": 1,
            "num_outputs": 1,
            "timed": False,
        }
    )

    if quick:
        skipped_stages.extend(
            ["shape_dtype_sweep", "adversarial_stability", "determinism", "edge_shapes"]
        )
    else:
        # Stage 2: shape x dtype sweep (real fp16, bf16, fp32 casting)
        idx = 0
        for dtype in ("fp16", "bf16", "fp32"):
            for sz in sweep_sizes:
                cases.append(
                    {
                        "stage": "shape_dtype_sweep",
                        "case_id": f"sweep_{dtype}_{sz}_{idx}",
                        "dtype": dtype,
                        "input_specs": _spec_1d(sz, dtype),
                        "seed": base_seed + 100 + idx,
                        "regime": "standard",
                        "repeats": 1,
                        "num_outputs": 1,
                        "timed": False,
                    }
                )
                idx += 1

        # Stage 3: adversarial numerical stability
        for a_idx, regime in enumerate(ADVERSARIAL_CASES):
            cases.append(
                {
                    "stage": "adversarial_stability",
                    "case_id": f"adv_{regime}",
                    "dtype": "fp32",
                    "input_specs": _spec_1d(64, "fp32"),
                    "seed": base_seed + 200 + a_idx,
                    "regime": regime,
                    "repeats": 1,
                    "num_outputs": 1,
                    "timed": False,
                }
            )

        # Stage 4: bitwise determinism (3x identical seeded runs)
        cases.append(
            {
                "stage": "determinism",
                "case_id": "det_0",
                "dtype": "fp32",
                "input_specs": _spec_1d(64, "fp32"),
                "seed": base_seed + 300,
                "regime": "standard",
                "repeats": 3,
                "num_outputs": 1,
                "timed": False,
            }
        )

        # Stage 5: non-power-of-2 / prime edge shapes (1023, 1537, 127)
        for e_idx, prime_sz in enumerate(EDGE_PRIME_SHAPES):
            cases.append(
                {
                    "stage": "edge_shapes",
                    "case_id": f"edge_{prime_sz}",
                    "dtype": "fp16",
                    "input_specs": _spec_1d(prime_sz, "fp16"),
                    "seed": base_seed + 400 + e_idx,
                    "regime": "standard",
                    "repeats": 1,
                    "num_outputs": 1,
                    "timed": False,
                }
            )

    # Distinct fresh seeded timed cases (EVERY repeat gets fresh inputs and is parent-verified!)
    for rep_idx in range(max(1, int(timed_rounds))):
        cases.append(
            {
                "stage": "timed",
                "case_id": f"timed_fresh_{rep_idx}",
                "dtype": "fp16",
                "input_specs": _spec_1d(timed_size, "fp16"),
                "seed": base_seed + 9001 + rep_idx * 1009,
                "regime": "standard",
                "repeats": 1,
                "num_outputs": 1,
                "timed": True,
            }
        )
    return cases, skipped_stages


def _unpack_ref_outputs(ref_raw: Any, num_outputs: int) -> list[tuple[tuple[int, ...], list[float]]]:
    if num_outputs > 1:
        if not isinstance(ref_raw, (tuple, list)) or len(ref_raw) != num_outputs:
            raise ValueError(f"reference_fn returned unexpected output count (expected {num_outputs})")
        items = list(ref_raw)
    else:
        items = [ref_raw]
    return [(_shape_of_nested(item), _flatten_nested(item)) for item in items]


def verify_kernel_candidate(
    *,
    candidate_source: str,
    reference_fn: Callable[..., Any] | None = None,
    op_family: str,
    bytes_touched: int | None = None,
    roofline: RooflineMeasurement | None = None,
    knobs: Mapping[str, Any] | None = None,
    allowed_knobs: Mapping[str, KnobSpec] | None = None,
    entrypoint: str = "run_kernel",
    num_inputs: int = 1,
    case_specs: Sequence[Mapping[str, Any]] | None = None,
    skipped_stages_override: Sequence[str] | None = None,
    baseline_us: float | None = None,
    baseline_source: str | None = None,
    reference_source: str | None = None,
    quick: bool = False,
    isolation: str = "subprocess_local",
    backend: str = "python_array",
    timeout_s: float = 30.0,
    base_seed: int = 1337,
    timed_rounds: int | None = None,
    require_negative_control: bool = False,
    gpu_device: int | str | None = None,
) -> VerificationReceipt:
    """Run true process-separated, parent-graded verification for one untrusted kernel candidate.

    Untrusted candidate code runs inside a dumb worker subprocess that NEVER holds
    a clock or writes verdicts. The trusted parent measures wall-clock latency
    around ``exec`` RPC calls on both an isolated baseline worker and the candidate
    worker, verifies EVERY timed repeat's output buffer against the trusted
    reference (in-parent for ``python_array``, or in a separate trusted on-GPU
    CUDA reference worker for ``cuda_torch``), and enforces the physical HBM
    roofline floor.
    """
    cand_sha = hashlib.sha256(candidate_source.encode("utf-8")).hexdigest()
    norm_backend = str(backend or "python_array").strip().lower()
    if norm_backend not in {"python_array", "cuda_torch"}:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'python_array' or 'cuda_torch'."
        )
    isolation_mode = resolve_isolation_mode(isolation, backend=norm_backend)
    effective_timeout_s = max(float(timeout_s), 120.0) if norm_backend == "cuda_torch" else float(timeout_s)
    eff_timed_rounds = int(timed_rounds) if timed_rounds is not None else 5
    device_label = "cpu"

    if norm_backend == "python_array" and reference_fn is None:
        raise ValueError("backend='python_array' requires a callable reference_fn.")

    # 1. Fail-closed knob validation before executing anything.
    knobs_ok, knob_errors = validate_knobs(knobs, allowed_knobs)
    if not knobs_ok:
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=False,
            isolation_mode=isolation_mode,
            worker_tier="tier_0",
            replaced_count=0,
            known_knobs_only=False,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend=norm_backend,
            device=device_label,
            error_class="invalid_knobs",
            error_message="; ".join(knob_errors),
        )

    # 1b. Static AST sandbox pre-check in parent before spawning any worker.
    ast_ok, ast_err_cls, ast_err_msg = validate_kernel_source_ast(candidate_source)
    if not ast_ok:
        return VerificationReceipt(
            status="FAIL",
            correct=False,
            compiled=False,
            isolation_mode=isolation_mode,
            worker_tier="tier_0",
            replaced_count=0,
            known_knobs_only=True,
            op_family=op_family,
            kernel_sha256=cand_sha,
            backend=norm_backend,
            device=device_label,
            error_class=ast_err_cls,
            error_message=ast_err_msg,
        )

    # 2. Optional negative-control witness preflight (ensures gate actually catches broken code).
    neg_ok = False
    if require_negative_control:
        neg_ok = verify_negative_control(
            reference_fn=reference_fn,
            op_family=op_family,
            bytes_touched=bytes_touched,
            roofline=roofline,
            num_inputs=num_inputs,
            case_specs=case_specs,
            isolation=isolation_mode,
            backend=norm_backend,
            reference_source=reference_source or baseline_source,
            base_seed=base_seed,
            gpu_device=gpu_device,
        )
        if not neg_ok:
            raise CorrectnessGateError(
                "Negative-control witness unexpectedly passed the verification gate; "
                "refusing to trust verifier receipts."
            )

    if case_specs is not None:
        cases = [dict(c) for c in case_specs]
        if skipped_stages_override is not None:
            skipped_stages = list(skipped_stages_override)
        else:
            present = {str(c.get("stage") or "") for c in cases}
            skipped_stages = [s for s in STAGE_NAMES if s not in present]
    else:
        cases, skipped_stages = _build_stage_cases(
            quick=quick,
            base_seed=base_seed,
            timed_rounds=eff_timed_rounds,
            num_inputs=num_inputs,
        )

    parent_run_t0 = time.perf_counter_ns()
    deadline = time.monotonic() + effective_timeout_s
    n_timed_reps = _GPU_TIMED_N_REPS if norm_backend == "cuda_torch" else _CPU_TIMED_N_REPS
    out_ext = ".pt" if norm_backend == "cuda_torch" else ".bin"

    # Normalize case metadata (shapes & dtypes only; NO seeds or references yet!).
    for case in cases:
        case_dtype = _normalize_dtype_tag(str(case.get("dtype") or "fp32"))
        case["dtype"] = case_dtype
        input_specs = list(case.get("input_specs") or [])
        if not input_specs:
            sz = int(case.get("size", 32))
            n_in = int(case.get("num_inputs", num_inputs))
            input_specs = [((sz,), case_dtype) for _ in range(n_in)]
            case["input_specs"] = input_specs
        if not case.get("input_kinds"):
            case["input_kinds"] = ["float"] * len(input_specs)

    def _wire_input_specs(case_doc: Mapping[str, Any]) -> list[list[Any]]:
        return [
            [[int(d) for d in shp], _normalize_dtype_tag(dt)]
            for shp, dt in case_doc["input_specs"]
        ]

    with tempfile.TemporaryDirectory(prefix="actuator-kver-parent-") as parent_tmp:
        # Strictly parent-owned directory: holds ONLY archived candidate outputs
        # and stderr logs while the candidate runs. ZERO reference outputs or
        # answer keys EVER exist anywhere on disk!
        parent_dir = Path(parent_tmp)
        out_dir = parent_dir / "archived_outputs"
        logs_dir = parent_dir / "logs"
        trusted_cuda_dir = parent_dir / "trusted_cuda"
        for d in (out_dir, logs_dir):
            d.mkdir(parents=True, exist_ok=True)

        def _dump_and_archive(
            worker: _WorkerSession,
            exchange_dir: Path,
            cid: str,
            num_out: int,
            tag: str,
            *,
            n_reps: int = 1,
        ) -> tuple[bool, list[list[str]], list[list[Any]], dict[str, Any]]:
            """Call `dump_output` strictly AFTER stopping the clock, validate paths for EVERY repeat, and archive."""
            call_dir = exchange_dir / f"dump_{uuid.uuid4().hex[:12]}"
            call_dir.mkdir(parents=True, exist_ok=True)
            rep_archived_paths: list[list[str]] = []
            try:
                rep_output_paths = [
                    [str(call_dir / f"r{r}_out_{oi}{out_ext}") for oi in range(num_out)]
                    for r in range(n_reps)
                ]
                ok_d, d_msg, _ = worker.request(
                    {
                        "cmd": "dump_output",
                        "case_id": cid,
                        "rep_output_paths": rep_output_paths,
                        "num_outputs": num_out,
                    },
                    expected_event="dump_done",
                    deadline=deadline,
                )
                if not ok_d:
                    return False, [], [], d_msg

                raw_rep_shapes = d_msg.get("rep_shapes")
                if not isinstance(raw_rep_shapes, list) or len(raw_rep_shapes) != n_reps:
                    return (
                        False,
                        [],
                        [],
                        {
                            "error_class": "protocol_violation",
                            "error_message": (
                                f"dump_output returned {len(raw_rep_shapes) if isinstance(raw_rep_shapes, list) else 0} "
                                f"repeat shape groups for {cid}, expected {n_reps}"
                            ),
                        },
                    )

                resolved_call_dir = call_dir.resolve()
                for r, out_group in enumerate(rep_output_paths):
                    archived_group: list[str] = []
                    for oi, raw_out in enumerate(out_group):
                        out_p = Path(raw_out)
                        if (
                            not out_p.is_file()
                            or out_p.is_symlink()
                            or not out_p.resolve().is_relative_to(resolved_call_dir)
                        ):
                            return (
                                False,
                                [],
                                [],
                                {
                                    "error_class": "invalid_output_path",
                                    "error_message": f"invalid or escaped output buffer path for {cid}[rep={r},o={oi}]",
                                },
                            )
                        dest_p = out_dir / f"out_{cid}_{tag}_r{r}_o{oi}{out_ext}"
                        shutil.copyfile(out_p, dest_p)
                        archived_group.append(str(dest_p))
                    rep_archived_paths.append(archived_group)
                return True, rep_archived_paths, [list(s) for s in raw_rep_shapes], d_msg
            finally:
                shutil.rmtree(call_dir, ignore_errors=True)

        def _subtract_noop_per_rep(total_us: float, noop_us: float, n_reps: int) -> float:
            denom = float(max(1, n_reps))
            net_us = total_us - noop_us
            if net_us > 0.0:
                return max(1e-3, net_us / denom)
            return max(1e-3, total_us / denom)

        def _run_timed_batch(
            worker: _WorkerSession,
            case_doc: Mapping[str, Any],
            *,
            seed: int,
            n_reps: int,
            dump_exchange_dir: Path | None,
            tag_prefix: str,
            num_out_override: int | None = None,
            timed: bool = True,
            k_cycles: int = 1,
            check_cycle: int = 0,
        ) -> tuple[bool, float, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
            """Run one fixed-N zero-disk-IO `run_batch` on fresh independent inputs and archive ALL N outputs."""
            cid = str(case_doc["case_id"])
            num_out = int(num_out_override if num_out_override is not None else case_doc.get("num_outputs", 1))
            wire_specs = _wire_input_specs(case_doc)
            input_kinds = list(case_doc["input_kinds"])
            slot_upper = case_doc.get("slot_upper")
            regime = str(case_doc.get("regime") or "standard")
            dumped_records: list[dict[str, Any]] = []

            if norm_backend == "python_array" and timed:
                ok_p, p_msg, _ = worker.request(
                    {
                        "cmd": "prepare_batch",
                        "case_id": cid,
                        "input_specs": wire_specs,
                        "input_kinds": input_kinds,
                        "slot_upper": slot_upper,
                        "regime": regime,
                        "seed": int(seed),
                        "n_reps": int(n_reps),
                        "num_outputs": num_out,
                    },
                    expected_event="prepared",
                    deadline=deadline,
                )
                if not ok_p:
                    return False, 0.0, {}, dumped_records, p_msg
                ok_b, b_msg, t_total_us = worker.request(
                    {
                        "cmd": "exec_prepared",
                        "case_id": cid,
                        "num_outputs": num_out,
                    },
                    expected_event="batch_done",
                    deadline=deadline,
                )
            else:
                ok_b, b_msg, t_total_us = worker.request(
                    {
                        "cmd": "run_batch",
                        "case_id": cid,
                        "input_specs": wire_specs,
                        "input_kinds": input_kinds,
                        "slot_upper": slot_upper,
                        "regime": regime,
                        "seed": int(seed),
                        "n_reps": int(n_reps),
                        "timed": bool(timed),
                        "k_cycles": int(k_cycles),
                        "check_cycle": int(check_cycle),
                        "num_outputs": num_out,
                    },
                    expected_event="batch_done",
                    deadline=deadline,
                )
            if not ok_b:
                return False, 0.0, {}, dumped_records, b_msg

            if dump_exchange_dir is not None:
                ok_d, rep_paths, rep_shapes, d_msg = _dump_and_archive(
                    worker,
                    dump_exchange_dir,
                    cid,
                    num_out,
                    tag_prefix,
                    n_reps=n_reps,
                )
                if not ok_d:
                    return False, 0.0, b_msg, dumped_records, d_msg
                for r_idx in range(n_reps):
                    dumped_records.append(
                        {
                            "paths": rep_paths[r_idx],
                            "shapes": rep_shapes[r_idx],
                            "seed": _mix64_seed(int(seed), r_idx),
                        }
                    )

            return True, float(t_total_us), b_msg, dumped_records, {}

        def _warmup_cuda_worker(
            worker: _WorkerSession,
            case_doc: Mapping[str, Any],
            *,
            clock_ms: float = 150.0,
        ) -> tuple[bool, float, dict[str, Any]]:
            ok_w, w_msg, _ = worker.request(
                {
                    "cmd": "warmup_kernel",
                    "case_id": str(case_doc["case_id"]),
                    "input_specs": _wire_input_specs(case_doc),
                    "input_kinds": list(case_doc["input_kinds"]),
                    "slot_upper": case_doc.get("slot_upper"),
                    "regime": str(case_doc.get("regime") or "standard"),
                    "seed": secrets.randbits(63),
                    "clock_ms": float(clock_ms),
                },
                expected_event="warmup_done",
                deadline=deadline,
            )
            if not ok_w:
                return False, 0.0, w_msg
            return True, float(w_msg.get("est_us") or 0.0), w_msg

        def _lock_cuda_clock(worker: _WorkerSession, cid: str, *, clock_ms: float = 15.0) -> None:
            worker.request(
                {
                    "cmd": "lock_clock",
                    "case_id": cid,
                    "clock_ms": float(clock_ms),
                },
                expected_event="lock_done",
                deadline=deadline,
            )

        trusted_cuda: _WorkerSession | None = None
        try:
            # 1. CANDIDATE RUNS FIRST! Zero reference outputs exist anywhere on disk,
            #    and fresh cryptographic seeds are generated strictly AFTER the candidate
            #    module has already finished loading (`wait_ready`) and AFTER untimed warmup!
            child_outputs: dict[str, list[dict[str, Any]]] = {}
            cand_timed_meta: list[dict[str, Any]] = []
            base_timed_meta: list[dict[str, Any]] = []
            interleaved_baseline_used = False
            stderr_text = ""

            want_baseline_worker = bool(
                baseline_us is None
                and isinstance(baseline_source, str)
                and baseline_source.strip()
            )
            non_timed_cases = [c for c in cases if not c.get("timed")]
            timed_case_list = [c for c in cases if c.get("timed")]

            with tempfile.TemporaryDirectory(prefix="actuator-kver-cand-") as cand_tmp:
                cand_exchange_dir = Path(cand_tmp)
                with _WorkerSession(
                    script_text=_ISOLATED_WORKER_SCRIPT,
                    job_payload={
                        "backend": norm_backend,
                        "source": candidate_source,
                        "entrypoint": entrypoint,
                        "knobs": dict(knobs or {}),
                        "cpu_limit_s": int(max(5, effective_timeout_s)),
                    },
                    work_dir=cand_exchange_dir,
                    log_dir=logs_dir,
                    role="candidate",
                    isolation_mode=isolation_mode,
                    timeout_s=effective_timeout_s,
                    gpu_device=gpu_device,
                ) as cand_worker:
                    ok_ready, ready_msg = cand_worker.wait_ready(deadline)
                    stderr_text = cand_worker.stderr_text()
                    if ready_msg.get("device"):
                        device_label = str(ready_msg["device"])

                    if not ok_ready or not ready_msg.get("compiled"):
                        parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                        return VerificationReceipt(
                            status="FAIL",
                            correct=False,
                            compiled=bool(ready_msg.get("compiled", False)),
                            isolation_mode=isolation_mode,
                            worker_tier="tier_0",
                            replaced_count=int(ready_msg.get("replaced_count", 0) or 0),
                            known_knobs_only=True,
                            op_family=op_family,
                            kernel_sha256=cand_sha,
                            backend=norm_backend,
                            device=device_label,
                            negative_control_passed=neg_ok,
                            error_class=str(ready_msg.get("error_class") or "compile_error"),
                            error_message=str(ready_msg.get("error_message") or stderr_text),
                            raw_metadata={"stderr": stderr_text, "parent_wall_us": round(parent_wall_us, 3)},
                        )

                    replaced_count = int(ready_msg.get("replaced_count", 0) or 0)
                    if replaced_count <= 0:
                        parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                        return VerificationReceipt(
                            status="FAIL",
                            correct=False,
                            compiled=True,
                            isolation_mode=isolation_mode,
                            worker_tier="tier_0",
                            replaced_count=replaced_count,
                            known_knobs_only=True,
                            op_family=op_family,
                            kernel_sha256=cand_sha,
                            backend=norm_backend,
                            device=device_label,
                            negative_control_passed=neg_ok,
                            error_class="zero_replacements",
                            error_message="candidate reported replaced_count == 0 (no target op replaced)",
                            raw_metadata={"stderr": stderr_text, "parent_wall_us": round(parent_wall_us, 3)},
                        )

                    # 1a. Non-timed correctness stages run on candidate worker first.
                    for case in non_timed_cases:
                        cid = str(case["case_id"])
                        repeats = int(case.get("repeats", 1))
                        num_out = int(case.get("num_outputs", 1))
                        wire_specs = _wire_input_specs(case)
                        input_kinds = list(case["input_kinds"])
                        slot_upper = case.get("slot_upper")
                        regime = str(case.get("regime") or "standard")
                        rep_records: list[dict[str, Any]] = []
                        case_seed = secrets.randbits(63)
                        for rep in range(repeats):
                            ok_r, r_msg, _ = cand_worker.request(
                                {
                                    "cmd": "run_batch",
                                    "case_id": cid,
                                    "input_specs": wire_specs,
                                    "input_kinds": input_kinds,
                                    "slot_upper": slot_upper,
                                    "regime": regime,
                                    "seed": case_seed,
                                    "n_reps": 1,
                                    "timed": False,
                                    "num_outputs": num_out,
                                },
                                expected_event="batch_done",
                                deadline=deadline,
                            )
                            if not ok_r:
                                stderr_text = cand_worker.stderr_text()
                                parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                                return VerificationReceipt(
                                    status="FAIL",
                                    correct=False,
                                    compiled=True,
                                    isolation_mode=isolation_mode,
                                    worker_tier="tier_0",
                                    replaced_count=replaced_count,
                                    known_knobs_only=True,
                                    op_family=op_family,
                                    kernel_sha256=cand_sha,
                                    backend=norm_backend,
                                    device=device_label,
                                    negative_control_passed=neg_ok,
                                    error_class=str(r_msg.get("error_class") or "runtime_error"),
                                    error_message=str(r_msg.get("error_message") or stderr_text),
                                    raw_metadata={
                                        "stderr": stderr_text,
                                        "parent_wall_us": round(parent_wall_us, 3),
                                    },
                                )
                            ok_dp, rep_archived, rep_shapes, dp_msg = _dump_and_archive(
                                cand_worker, cand_exchange_dir, cid, num_out, f"r{rep}", n_reps=1
                            )
                            if not ok_dp:
                                stderr_text = cand_worker.stderr_text()
                                parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                                return VerificationReceipt(
                                    status="FAIL",
                                    correct=False,
                                    compiled=True,
                                    isolation_mode=isolation_mode,
                                    worker_tier="tier_0",
                                    replaced_count=replaced_count,
                                    known_knobs_only=True,
                                    op_family=op_family,
                                    kernel_sha256=cand_sha,
                                    backend=norm_backend,
                                    device=device_label,
                                    negative_control_passed=neg_ok,
                                    error_class=str(dp_msg.get("error_class") or "runtime_error"),
                                    error_message=str(dp_msg.get("error_message") or stderr_text),
                                    raw_metadata={
                                        "stderr": stderr_text,
                                        "parent_wall_us": round(parent_wall_us, 3),
                                    },
                                )
                            rep_records.append(
                                {
                                    "paths": rep_archived[0],
                                    "shapes": rep_shapes[0],
                                    "seed": case_seed,
                                }
                            )
                        child_outputs[cid] = rep_records

                    # 1b. Timed rounds: interleaved AB/BA/AB clock-matched baseline & candidate
                    #     (baseline runs in its own isolated temp dir and NEVER writes outputs;
                    #     trusted reference oracle is still spawned strictly AFTER both exit!).
                    if timed_case_list:
                        base_worker: _WorkerSession | None = None
                        base_tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
                        try:
                            if want_baseline_worker:
                                assert baseline_source is not None
                                base_tmp_ctx = tempfile.TemporaryDirectory(prefix="actuator-kver-base-")
                                base_exchange_dir = Path(base_tmp_ctx.name)
                                base_worker = _WorkerSession(
                                    script_text=_ISOLATED_WORKER_SCRIPT,
                                    job_payload={
                                        "backend": norm_backend,
                                        "source": baseline_source,
                                        "entrypoint": entrypoint,
                                        "knobs": {},
                                        "cpu_limit_s": int(max(5, effective_timeout_s)),
                                    },
                                    work_dir=base_exchange_dir,
                                    log_dir=logs_dir,
                                    role="baseline",
                                    isolation_mode=isolation_mode,
                                    timeout_s=effective_timeout_s,
                                    gpu_device=gpu_device,
                                )
                                ok_b_ready, b_ready = base_worker.wait_ready(deadline)
                                if ok_b_ready and b_ready.get("compiled"):
                                    interleaved_baseline_used = True
                                else:
                                    base_worker.close()
                                    base_worker = None

                            # Warm up both workers STRICTLY BEFORE generating any timed round seeds!
                            k_cycles_by_shape: dict[str, int] = {}
                            warmed_cand_shapes: set[str] = set()
                            warmed_base_shapes: set[str] = set()
                            warm_case_cpu = non_timed_cases[0] if non_timed_cases else None
                            if norm_backend == "python_array" and base_worker is not None and warm_case_cpu is not None:
                                base_worker.request(
                                    {
                                        "cmd": "run_batch",
                                        "case_id": str(warm_case_cpu["case_id"]),
                                        "input_specs": _wire_input_specs(warm_case_cpu),
                                        "input_kinds": list(warm_case_cpu["input_kinds"]),
                                        "slot_upper": warm_case_cpu.get("slot_upper"),
                                        "regime": str(warm_case_cpu.get("regime") or "standard"),
                                        "seed": secrets.randbits(63),
                                        "n_reps": 1,
                                        "timed": False,
                                        "num_outputs": int(warm_case_cpu.get("num_outputs", 1)),
                                    },
                                    expected_event="batch_done",
                                    deadline=deadline,
                                )

                            round_idx = 0
                            base_ok = True
                            for case in timed_case_list:
                                cid = str(case["case_id"])
                                repeats = int(case.get("repeats", 1))
                                shape_key = json.dumps(
                                    [_wire_input_specs(case), str(case.get("regime") or "standard")],
                                    separators=(",", ":"),
                                )
                                rep_records = []

                                # Per-shape warmup + probe strictly BEFORE generating round seeds.
                                if norm_backend == "cuda_torch":
                                    if shape_key not in k_cycles_by_shape:
                                        base_est_us = 0.0
                                        if base_worker is not None and base_ok:
                                            ok_bw, b_est, _ = _warmup_cuda_worker(base_worker, case, clock_ms=150.0)
                                            if ok_bw:
                                                base_est_us = b_est
                                                warmed_base_shapes.add(shape_key)
                                            else:
                                                base_ok = False
                                        # Warm up candidate worker (compile/JIT/clock lock), but NEVER use
                                        # untrusted candidate probe timing to inflate k_cycles!
                                        ok_cw, _c_est_ignored, cw_err = _warmup_cuda_worker(
                                            cand_worker, case, clock_ms=150.0
                                        )
                                        if not ok_cw:
                                            stderr_text = cand_worker.stderr_text()
                                            parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                                            return VerificationReceipt(
                                                status="FAIL",
                                                correct=False,
                                                compiled=True,
                                                isolation_mode=isolation_mode,
                                                worker_tier="tier_0",
                                                replaced_count=replaced_count,
                                                known_knobs_only=True,
                                                op_family=op_family,
                                                kernel_sha256=cand_sha,
                                                backend=norm_backend,
                                                device=device_label,
                                                negative_control_passed=neg_ok,
                                                error_class=str(cw_err.get("error_class") or "runtime_error"),
                                                error_message=str(cw_err.get("error_message") or stderr_text),
                                                raw_metadata={
                                                    "stderr": stderr_text,
                                                    "parent_wall_us": round(parent_wall_us, 3),
                                                },
                                            )
                                        warmed_cand_shapes.add(shape_key)
                                        single_rep_bytes = 0
                                        for shp, dt in case["input_specs"]:
                                            n_el = 1
                                            for d in shp:
                                                n_el *= int(d)
                                            single_rep_bytes += int(
                                                math.ceil(
                                                    n_el * DTYPE_ITEMSIZE_BYTES.get(_normalize_dtype_tag(dt), 4.0)
                                                )
                                            )
                                        max_distinct_cycles = max(
                                            1,
                                            _GPU_DISTINCT_CYCLE_POOL_BYTES
                                            // max(1, single_rep_bytes * n_timed_reps),
                                        )
                                        trusted_est_us = (
                                            base_est_us
                                            if base_est_us > 0.0
                                            else (
                                                float(baseline_us)
                                                if baseline_us is not None and float(baseline_us) > 0.0
                                                else 0.0
                                            )
                                        )
                                        if trusted_est_us > 0.0:
                                            k_cycles_by_shape[shape_key] = max(
                                                1,
                                                min(
                                                    _GPU_MAX_BRACKET_CYCLES,
                                                    max_distinct_cycles,
                                                    int(
                                                        math.ceil(
                                                            _GPU_TARGET_BRACKET_US
                                                            / max(float(n_timed_reps) * max(trusted_est_us, 0.5), 1.0)
                                                        )
                                                    ),
                                                ),
                                            )
                                        else:
                                            k_cycles_by_shape[shape_key] = 1
                                else:
                                    k_cycles_by_shape[shape_key] = 1
                                    if base_worker is not None and base_ok and shape_key not in warmed_base_shapes:
                                        warmed_base_shapes.add(shape_key)
                                        _run_timed_batch(
                                            base_worker,
                                            case,
                                            seed=secrets.randbits(63),
                                            n_reps=1,
                                            dump_exchange_dir=None,
                                            tag_prefix="bwarm",
                                            timed=False,
                                        )
                                    if shape_key not in warmed_cand_shapes:
                                        warmed_cand_shapes.add(shape_key)

                                k_cycles = k_cycles_by_shape[shape_key]

                                for rep in range(repeats):
                                    # Cryptographic seed & check_cycle generated strictly AFTER warmup!
                                    round_seed = secrets.randbits(63)
                                    check_cycle = secrets.randbelow(k_cycles) if k_cycles > 1 else 0

                                    def _exec_cand(
                                        _case: Mapping[str, Any] = case,
                                        _rep: int = rep,
                                        _seed: int = round_seed,
                                        _kc: int = k_cycles,
                                        _cc: int = check_cycle,
                                    ) -> tuple[bool, float, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
                                        return _run_timed_batch(
                                            cand_worker,
                                            _case,
                                            seed=_seed,
                                            n_reps=n_timed_reps,
                                            dump_exchange_dir=None,
                                            tag_prefix=f"t{_rep}",
                                            timed=True,
                                            k_cycles=_kc,
                                            check_cycle=_cc,
                                        )

                                    def _exec_base(
                                        _case: Mapping[str, Any] = case,
                                        _seed: int = round_seed,
                                        _kc: int = k_cycles,
                                    ) -> tuple[bool, float, dict[str, Any]]:
                                        assert base_worker is not None
                                        ok_bd, t_b_us, bm, _, _ = _run_timed_batch(
                                            base_worker,
                                            _case,
                                            seed=_seed,
                                            n_reps=n_timed_reps,
                                            dump_exchange_dir=None,
                                            tag_prefix="base",
                                            timed=True,
                                            k_cycles=_kc,
                                            check_cycle=0,
                                        )
                                        return ok_bd, float(t_b_us), bm

                                    base_entry: dict[str, Any] | None = None
                                    if base_worker is not None and base_ok and (round_idx % 2 == 1):
                                        if norm_backend == "cuda_torch" and round_idx > 0:
                                            _lock_cuda_clock(base_worker, cid, clock_ms=15.0)
                                        ok_bd, t_base_us, base_msg = _exec_base()
                                        if ok_bd:
                                            base_entry = {
                                                "case_id": cid,
                                                "n_reps": n_timed_reps,
                                                "t_base_us": t_base_us,
                                                "event_median_us": base_msg.get("event_median_us"),
                                                "event_total_us": base_msg.get("event_total_us"),
                                                "k_cycles": int(base_msg.get("k_cycles") or k_cycles),
                                            }
                                        else:
                                            base_ok = False
                                        ok_d, t_cand_us, b_msg, _, err_msg = _exec_cand()
                                    else:
                                        if norm_backend == "cuda_torch" and round_idx > 0:
                                            _lock_cuda_clock(cand_worker, cid, clock_ms=15.0)
                                        ok_d, t_cand_us, b_msg, _, err_msg = _exec_cand()
                                        if ok_d and base_worker is not None and base_ok:
                                            ok_bd, t_base_us, base_msg = _exec_base()
                                            if ok_bd:
                                                base_entry = {
                                                    "case_id": cid,
                                                    "n_reps": n_timed_reps,
                                                    "t_base_us": t_base_us,
                                                    "event_median_us": base_msg.get("event_median_us"),
                                                    "event_total_us": base_msg.get("event_total_us"),
                                                    "k_cycles": int(base_msg.get("k_cycles") or k_cycles),
                                                }
                                            else:
                                                base_ok = False

                                    # Archive candidate outputs strictly AFTER BOTH paired brackets finish!
                                    d_recs: list[dict[str, Any]] = []
                                    if ok_d:
                                        num_out_t = int(case.get("num_outputs", 1))
                                        ok_dp, rep_paths, rep_shapes, dp_err = _dump_and_archive(
                                            cand_worker,
                                            cand_exchange_dir,
                                            cid,
                                            num_out_t,
                                            f"t{rep}",
                                            n_reps=n_timed_reps,
                                        )
                                        if not ok_dp:
                                            ok_d = False
                                            err_msg = dp_err
                                        else:
                                            for r_i in range(n_timed_reps):
                                                d_recs.append(
                                                    {
                                                        "paths": rep_paths[r_i],
                                                        "shapes": rep_shapes[r_i],
                                                        "seed": _mix64_seed(int(round_seed), r_i),
                                                    }
                                                )

                                    if not ok_d:
                                        stderr_text = cand_worker.stderr_text()
                                        parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                                        return VerificationReceipt(
                                            status="FAIL",
                                            correct=False,
                                            compiled=True,
                                            isolation_mode=isolation_mode,
                                            worker_tier="tier_0",
                                            replaced_count=replaced_count,
                                            known_knobs_only=True,
                                            op_family=op_family,
                                            kernel_sha256=cand_sha,
                                            backend=norm_backend,
                                            device=device_label,
                                            negative_control_passed=neg_ok,
                                            error_class=str(err_msg.get("error_class") or "runtime_error"),
                                            error_message=str(err_msg.get("error_message") or stderr_text),
                                            raw_metadata={
                                                "stderr": stderr_text,
                                                "parent_wall_us": round(parent_wall_us, 3),
                                            },
                                        )
                                    rep_records.extend(d_recs)
                                    cand_timed_meta.append(
                                        {
                                            "case": case,
                                            "case_id": cid,
                                            "seed": round_seed,
                                            "n_reps": n_timed_reps,
                                            "t_cand_us": float(t_cand_us),
                                            "event_median_us": b_msg.get("event_median_us"),
                                            "event_total_us": b_msg.get("event_total_us"),
                                            "k_cycles": int(b_msg.get("k_cycles") or k_cycles),
                                            "l2_flushed": bool(b_msg.get("l2_flushed", False)),
                                            "fresh_inputs_per_cycle": bool(
                                                b_msg.get("fresh_inputs_per_cycle", False)
                                            ),
                                        }
                                    )
                                    if base_entry is not None:
                                        base_timed_meta.append(base_entry)
                                    round_idx += 1

                                child_outputs[cid] = rep_records
                            if not base_ok:
                                base_timed_meta = []
                        finally:
                            if base_worker is not None:
                                base_worker.close()
                            if base_tmp_ctx is not None:
                                base_tmp_ctx.cleanup()

                    stderr_text = cand_worker.stderr_text()

            # Candidate worker is now COMPLETELY EXITED and its temp dir deleted!
            # 2. POST-CANDIDATE REFERENCE VERIFICATION (zero answer keys ever existed on disk!).
            if norm_backend == "cuda_torch":
                trusted_cuda_dir.mkdir(parents=True, exist_ok=True)
                eff_ref_src = reference_source or baseline_source or ""
                trusted_cuda = _WorkerSession(
                    script_text=_CUDA_TRUSTED_WORKER_SCRIPT,
                    job_payload={
                        "reference_source": eff_ref_src,
                        "entrypoint": entrypoint,
                    },
                    work_dir=trusted_cuda_dir,
                    log_dir=logs_dir,
                    role="trusted_cuda",
                    isolation_mode=ISOLATION_SUBPROCESS_LOCAL,
                    timeout_s=effective_timeout_s,
                    gpu_device=gpu_device,
                )
                ok_t_ready, t_ready = trusted_cuda.wait_ready(deadline)
                if not ok_t_ready or not t_ready.get("ok"):
                    parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                    return VerificationReceipt(
                        status="FAIL",
                        correct=False,
                        compiled=True,
                        isolation_mode=isolation_mode,
                        worker_tier="tier_0",
                        replaced_count=replaced_count,
                        known_knobs_only=True,
                        op_family=op_family,
                        kernel_sha256=cand_sha,
                        backend=norm_backend,
                        device=str(t_ready.get("device") or device_label),
                        negative_control_passed=neg_ok,
                        error_class=str(t_ready.get("error_class") or "reference_error"),
                        error_message=str(t_ready.get("error_message") or trusted_cuda.stderr_text()),
                        raw_metadata={
                            "stderr": trusted_cuda.stderr_text(),
                            "parent_wall_us": round(parent_wall_us, 3),
                        },
                    )
                device_label = str(t_ready.get("device") or device_label)

            resolved_out_dir = out_dir.resolve()
            stage_results: list[StageResult] = []
            any_stage_failed = False
            first_err_class = ""
            first_err_msg = ""

            def _check_case_outputs(
                case_doc: Mapping[str, Any],
                *,
                check_determinism: bool,
            ) -> tuple[bool, float, float, float | None, float, float, str, str, int]:
                cid = str(case_doc["case_id"])
                num_out = int(case_doc.get("num_outputs", 1))
                rep_records = child_outputs.get(cid)
                atol, rtol = get_tolerances(op_family, str(case_doc["dtype"]))
                output_dtypes = list(case_doc.get("output_dtypes") or [str(case_doc["dtype"])] * num_out)
                min_expected = int(case_doc.get("repeats", 1)) * (n_timed_reps if case_doc.get("timed") else 1)

                if not rep_records or len(rep_records) < min_expected:
                    return (
                        False,
                        0.0,
                        0.0,
                        None,
                        atol,
                        rtol,
                        "missing_output",
                        f"missing output buffer(s) for {cid}",
                        0,
                    )

                if norm_backend == "cuda_torch":
                    assert trusted_cuda is not None
                    wire_specs = _wire_input_specs(case_doc)
                    input_kinds = list(case_doc["input_kinds"])
                    slot_upper = case_doc.get("slot_upper")
                    regime = str(case_doc.get("regime") or "standard")
                    c_max_abs = 0.0
                    c_max_rel = 0.0
                    c_min_margin: float | None = None
                    first_rep_paths: list[str] | None = None
                    case_bytes = 0

                    for rep_idx, rep_rec in enumerate(rep_records):
                        paths = list(rep_rec.get("paths") or [])
                        if len(paths) != num_out:
                            return (
                                False,
                                c_max_abs,
                                c_max_rel,
                                c_min_margin,
                                atol,
                                rtol,
                                "output_count_mismatch",
                                f"{cid}: expected {num_out} output(s), got {len(paths)}",
                                case_bytes,
                            )
                        for oi, p_str in enumerate(paths):
                            out_p = Path(p_str)
                            if (
                                not out_p.is_file()
                                or out_p.is_symlink()
                                or not out_p.resolve().is_relative_to(resolved_out_dir)
                            ):
                                return (
                                    False,
                                    c_max_abs,
                                    c_max_rel,
                                    c_min_margin,
                                    atol,
                                    rtol,
                                    "invalid_output_path",
                                    f"invalid or escaped output buffer path for {cid}[{oi}]",
                                    case_bytes,
                                )
                        ok_v, v_msg, _ = trusted_cuda.request(
                            {
                                "cmd": "verify_case",
                                "case_id": cid,
                                "dtype": case_doc["dtype"],
                                "input_specs": wire_specs,
                                "input_kinds": input_kinds,
                                "slot_upper": slot_upper,
                                "seed": int(rep_rec["seed"]),
                                "regime": regime,
                                "num_outputs": num_out,
                                "output_dtypes": output_dtypes,
                                "cand_paths": paths,
                                "prev_cand_paths": first_rep_paths if (check_determinism and rep_idx > 0) else None,
                                "atol": atol,
                                "rtol": rtol,
                            },
                            expected_event="verify_done",
                            deadline=deadline,
                        )
                        if not ok_v:
                            return (
                                False,
                                c_max_abs,
                                c_max_rel,
                                c_min_margin,
                                atol,
                                rtol,
                                str(v_msg.get("error_class") or "verify_error"),
                                str(v_msg.get("error_message") or "cuda verify failed"),
                                case_bytes,
                            )
                        case_bytes = int(v_msg.get("bytes_touched", case_bytes))
                        m_abs = float(v_msg.get("max_abs_err") or 0.0)
                        m_rel = float(v_msg.get("max_rel_err") or 0.0)
                        margin = v_msg.get("signal_margin")
                        if math.isfinite(m_abs):
                            c_max_abs = max(c_max_abs, m_abs)
                        if math.isfinite(m_rel):
                            c_max_rel = max(c_max_rel, m_rel)
                        if margin is not None:
                            c_min_margin = float(margin) if c_min_margin is None else min(c_min_margin, float(margin))
                        if not v_msg.get("passed"):
                            return (
                                False,
                                c_max_abs,
                                c_max_rel,
                                c_min_margin,
                                atol,
                                rtol,
                                str(v_msg.get("error_class") or "numerical_mismatch"),
                                str(v_msg.get("error_message") or "cuda parity failed"),
                                case_bytes,
                            )
                        if rep_idx == 0:
                            first_rep_paths = paths

                    return True, c_max_abs, c_max_rel, c_min_margin, atol, rtol, "", "ok", case_bytes

                # python_array: parent generates exact fresh seeded inputs in RAM strictly AFTER
                # candidate exited and computes exact reference directly for EVERY repeat!
                assert reference_fn is not None
                in_specs = list(case_doc["input_specs"])
                input_kinds = list(case_doc["input_kinds"])
                slot_upper = case_doc.get("slot_upper")
                regime = str(case_doc.get("regime") or "standard")

                c_max_abs = 0.0
                c_max_rel = 0.0
                c_min_margin = None
                first_rep_bytes: list[bytes] | None = None
                case_bytes = 0
                ref_cache: dict[int, list[tuple[tuple[int, ...], list[float]]]] = {}

                for rep_idx, rep_rec in enumerate(rep_records):
                    paths = rep_rec.get("paths") or []
                    shapes = rep_rec.get("shapes") or []
                    rec_seed = int(rep_rec["seed"])

                    if rec_seed not in ref_cache:
                        typed_inputs: list[Any] = []
                        for i, (shp, dt) in enumerate(in_specs):
                            norm_dt = _normalize_dtype_tag(dt)
                            kd = input_kinds[i] if i < len(input_kinds) else "float"
                            nested, _ = _generate_typed_tensor(
                                shp,
                                norm_dt,
                                seed=rec_seed + i * 7919,
                                regime=regime,
                                kind=kd,
                                slot_upper=slot_upper,
                            )
                            typed_inputs.append(nested)
                        ref_cache[rec_seed] = _unpack_ref_outputs(reference_fn(*typed_inputs), num_out)

                    ref_packed = ref_cache[rec_seed]
                    out_specs = [
                        (shp, output_dtypes[oi] if oi < len(output_dtypes) else str(case_doc["dtype"]))
                        for oi, (shp, _) in enumerate(ref_packed)
                    ]
                    case_bytes = compute_bytes_touched(in_specs, out_specs)

                    if len(paths) != num_out or len(shapes) != num_out:
                        return (
                            False,
                            c_max_abs,
                            c_max_rel,
                            c_min_margin,
                            atol,
                            rtol,
                            "output_count_mismatch",
                            f"{cid}: expected {num_out} output(s), got {len(paths)}",
                            case_bytes,
                        )

                    rep_raw_bytes: list[bytes] = []
                    for oi in range(num_out):
                        out_p = Path(str(paths[oi]))
                        if not out_p.is_file() or out_p.is_symlink() or not out_p.resolve().is_relative_to(resolved_out_dir):
                            return (
                                False,
                                c_max_abs,
                                c_max_rel,
                                c_min_margin,
                                atol,
                                rtol,
                                "invalid_output_path",
                                f"invalid or escaped output buffer path for {cid}[{oi}]",
                                case_bytes,
                            )
                        raw_b = out_p.read_bytes()
                        rep_raw_bytes.append(raw_b)

                        ref_shape, ref_flat = ref_packed[oi]
                        cand_shape = tuple(int(d) for d in shapes[oi])
                        if cand_shape != ref_shape:
                            return (
                                False,
                                c_max_abs,
                                c_max_rel,
                                c_min_margin,
                                atol,
                                rtol,
                                "shape_mismatch",
                                f"{cid}[{oi}]: expected shape {ref_shape}, got {cand_shape}",
                                case_bytes,
                            )

                        cand_flat = read_binary_f64(out_p)
                        out_dt = _normalize_dtype_tag(output_dtypes[oi] if oi < len(output_dtypes) else case_doc["dtype"])
                        o_atol, o_rtol = (0.0, 0.0) if out_dt in _INT_DTYPES else (atol, rtol)
                        req_margin = (
                            regime not in {"all_zeros", "near_zero"}
                            and out_dt not in _INT_DTYPES
                        )
                        ok_cmp, m_abs, m_rel, margin, e_cls, e_msg = compare_buffers_strict(
                            ref_flat,
                            cand_flat,
                            atol=o_atol,
                            rtol=o_rtol,
                            require_signal_margin=req_margin,
                        )
                        if math.isfinite(m_abs):
                            c_max_abs = max(c_max_abs, m_abs)
                        if math.isfinite(m_rel):
                            c_max_rel = max(c_max_rel, m_rel)
                        if margin is not None:
                            c_min_margin = margin if c_min_margin is None else min(c_min_margin, margin)
                        if not ok_cmp:
                            return (
                                False,
                                c_max_abs,
                                c_max_rel,
                                c_min_margin,
                                atol,
                                rtol,
                                e_cls,
                                f"{cid}[{oi}]: {e_msg}",
                                case_bytes,
                            )

                    if check_determinism:
                        if rep_idx == 0:
                            first_rep_bytes = rep_raw_bytes
                        elif rep_raw_bytes != first_rep_bytes:
                            return (
                                False,
                                c_max_abs,
                                c_max_rel,
                                c_min_margin,
                                atol,
                                rtol,
                                "non_deterministic",
                                f"bitwise mismatch between repeated seeded runs on {cid}",
                                case_bytes,
                            )

                return True, c_max_abs, c_max_rel, c_min_margin, atol, rtol, "", "ok", case_bytes

            for stage_name in STAGE_NAMES:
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

                for case in stage_cases:
                    ok_c, m_abs, m_rel, margin, c_atol, c_rtol, e_cls, e_msg, _ = _check_case_outputs(
                        case,
                        check_determinism=(stage_name == "determinism"),
                    )
                    stage_atol = max(stage_atol, c_atol)
                    stage_rtol = max(stage_rtol, c_rtol)
                    stage_max_abs = max(stage_max_abs, m_abs)
                    stage_max_rel = max(stage_max_rel, m_rel)
                    if margin is not None:
                        stage_min_margin = margin if stage_min_margin is None else min(stage_min_margin, margin)
                    if not ok_c:
                        stage_passed = False
                        stage_err_class = e_cls
                        stage_err_msg = e_msg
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

            # Fail closed on any stage failure.
            if any_stage_failed:
                parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                return VerificationReceipt(
                    status="FAIL",
                    correct=False,
                    compiled=True,
                    isolation_mode=isolation_mode,
                    worker_tier="tier_0",
                    replaced_count=replaced_count,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=norm_backend,
                    device=device_label,
                    stages=stage_results,
                    negative_control_passed=neg_ok,
                    timing=None,
                    error_class=first_err_class or "correctness_failed",
                    error_message=first_err_msg,
                    raw_metadata={"stderr": stderr_text, "parent_wall_us": round(parent_wall_us, 3)},
                )

            # Skipped stages ALWAYS emit status="INCOMPLETE", never "PASS", and never record timing.
            if skipped_stages:
                parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
                return VerificationReceipt(
                    status="INCOMPLETE",
                    correct=False,
                    compiled=True,
                    isolation_mode=isolation_mode,
                    worker_tier="tier_0",
                    replaced_count=replaced_count,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=norm_backend,
                    device=device_label,
                    stages=stage_results,
                    negative_control_passed=neg_ok,
                    timing=TimingResult(
                        valid=False,
                        reason="incomplete_verification_stages",
                        worker_tier="tier_0",
                    ),
                    error_class="incomplete_verification",
                    error_message=f"stages skipped: {', '.join(skipped_stages)}",
                    raw_metadata={"stderr": stderr_text, "parent_wall_us": round(parent_wall_us, 3)},
                )

            # Verify EVERY timed round's dumped output (T_low AND T_high final rep) against
            # the post-candidate trusted reference!
            timed_cases = [c for c in cases if c.get("timed")]
            if not timed_cases:
                return VerificationReceipt(
                    status="FAIL",
                    correct=False,
                    compiled=True,
                    isolation_mode=isolation_mode,
                    worker_tier="tier_0",
                    replaced_count=replaced_count,
                    known_knobs_only=True,
                    op_family=op_family,
                    kernel_sha256=cand_sha,
                    backend=norm_backend,
                    device=device_label,
                    stages=stage_results,
                    negative_control_passed=neg_ok,
                    error_class="missing_timed_output",
                    error_message="no timed cases were scheduled for verification",
                )

            actual_timed_bytes: int | None = None
            total_timed_repeats = 0
            for t_case in timed_cases:
                total_timed_repeats += int(t_case.get("repeats", 1))
                ok_t, _, _, _, _, _, t_err_cls, t_err_msg, t_bytes = _check_case_outputs(
                    t_case,
                    check_determinism=False,
                )
                if not ok_t:
                    return VerificationReceipt(
                        status="FAIL",
                        correct=False,
                        compiled=True,
                        isolation_mode=isolation_mode,
                        worker_tier="tier_0",
                        replaced_count=replaced_count,
                        known_knobs_only=True,
                        op_family=op_family,
                        kernel_sha256=cand_sha,
                        backend=norm_backend,
                        device=device_label,
                        stages=stage_results,
                        negative_control_passed=neg_ok,
                        timing=TimingResult(
                            valid=False,
                            timed_output_verified=False,
                            reason=f"timed_output_parity_failed:{t_err_cls}",
                            worker_tier="tier_0",
                        ),
                        error_class=t_err_cls,
                        error_message=f"timed output parity failed: {t_err_msg}",
                    )
                if actual_timed_bytes is None:
                    actual_timed_bytes = t_bytes

            # 3 & 4. Timing aggregation + wall-clock cross-checks + sub-resolution guard.
            #   - cuda_torch: uses C-level L2-flushed multi-call CUDA Event brackets (>= 2 ms)
            #     run interleaved with boost-locked baseline, cross-checked against BOTH lower
            #     (`T_parent_wall_us >= event_total_us * 0.80`) AND upper
            #     (`T_parent_wall_us <= event_total_us * 4.0 + 150_000.0` when >= 2 ms) parent
            #     wall-clock bounds!
            #   - python_array: subtracts separate trusted no-op worker overhead (T_noop) measured
            #     over identical fresh-input generation + loop repeats from interleaved candidate
            #     & baseline measurements.
            cand_timed_samples_us: list[float] = []
            baseline_timed_samples_us: list[float] = []
            cand_event_totals_us: list[float] = []
            base_event_totals_us: list[float] = []
            timing_calibration_ok = True
            calibration_fail_reason = ""
            l2_flushed_used = False

            if norm_backend == "cuda_torch":
                l2_flushed_used = True
                for entry in cand_timed_meta:
                    ev_med = entry.get("event_median_us")
                    ev_tot = entry.get("event_total_us")
                    t_wall = float(entry["t_cand_us"])
                    if (
                        not isinstance(ev_med, (int, float))
                        or not isinstance(ev_tot, (int, float))
                        or not math.isfinite(float(ev_med))
                        or not math.isfinite(float(ev_tot))
                        or float(ev_med) <= 0.0
                        or float(ev_tot) <= 0.0
                    ):
                        timing_calibration_ok = False
                        calibration_fail_reason = "missing_or_malformed_cuda_event_timing"
                        break
                    ev_tot_f = float(ev_tot)
                    if t_wall < ev_tot_f * 0.80:
                        timing_calibration_ok = False
                        calibration_fail_reason = "event_wall_clock_mismatch"
                        break
                    if ev_tot_f >= 2000.0 and t_wall > ev_tot_f * 4.0 + 150_000.0:
                        timing_calibration_ok = False
                        calibration_fail_reason = "event_wall_clock_upper_mismatch"
                        break
                    cand_timed_samples_us.append(float(ev_med))
                    cand_event_totals_us.append(ev_tot_f)

                if timing_calibration_ok and baseline_us is None and base_timed_meta:
                    for b_entry in base_timed_meta:
                        b_ev_med = b_entry.get("event_median_us")
                        b_ev_tot = b_entry.get("event_total_us")
                        t_base_wall_us = float(b_entry["t_base_us"])
                        if (
                            not isinstance(b_ev_med, (int, float))
                            or not isinstance(b_ev_tot, (int, float))
                            or not math.isfinite(float(b_ev_med))
                            or not math.isfinite(float(b_ev_tot))
                            or float(b_ev_med) <= 0.0
                            or float(b_ev_tot) <= 0.0
                            or t_base_wall_us < float(b_ev_tot) * 0.80
                            or (float(b_ev_tot) >= 2000.0 and t_base_wall_us > float(b_ev_tot) * 4.0 + 150_000.0)
                        ):
                            baseline_timed_samples_us = []
                            base_event_totals_us = []
                            break
                        baseline_timed_samples_us.append(float(b_ev_med))
                        base_event_totals_us.append(float(b_ev_tot))
            else:
                noop_samples_by_case: dict[str, list[float]] = {}
                noop_ok = False
                warm_case = next((c for c in cases if not c.get("timed")), None)
                with tempfile.TemporaryDirectory(prefix="actuator-kver-noop-") as noop_tmp:
                    noop_exchange_dir = Path(noop_tmp)
                    with _WorkerSession(
                        script_text=_ISOLATED_WORKER_SCRIPT,
                        job_payload={
                            "backend": norm_backend,
                            "source": _TRUSTED_NOOP_KERNEL_SOURCE,
                            "entrypoint": "run_kernel",
                            "knobs": {},
                            "cpu_limit_s": int(max(5, effective_timeout_s)),
                        },
                        work_dir=noop_exchange_dir,
                        log_dir=logs_dir,
                        role="noop",
                        isolation_mode=isolation_mode,
                        timeout_s=effective_timeout_s,
                        gpu_device=gpu_device,
                    ) as noop_worker:
                        ok_n_ready, n_ready = noop_worker.wait_ready(deadline)
                        if ok_n_ready and n_ready.get("compiled"):
                            if warm_case is not None:
                                noop_worker.request(
                                    {
                                        "cmd": "run_batch",
                                        "case_id": str(warm_case["case_id"]),
                                        "input_specs": _wire_input_specs(warm_case),
                                        "input_kinds": list(warm_case["input_kinds"]),
                                        "slot_upper": warm_case.get("slot_upper"),
                                        "regime": str(warm_case.get("regime") or "standard"),
                                        "seed": secrets.randbits(63),
                                        "n_reps": 1,
                                        "timed": False,
                                        "num_outputs": 1,
                                    },
                                    expected_event="batch_done",
                                    deadline=deadline,
                                )
                            warmed_noop_cids: set[str] = set()
                            noop_ok = True
                            for entry in cand_timed_meta:
                                tc = entry["case"]
                                tcid = str(entry["case_id"])
                                if tcid not in warmed_noop_cids:
                                    warmed_noop_cids.add(tcid)
                                    _run_timed_batch(
                                        noop_worker,
                                        tc,
                                        seed=secrets.randbits(63),
                                        n_reps=1,
                                        dump_exchange_dir=None,
                                        tag_prefix="nwarm",
                                        num_out_override=1,
                                        timed=False,
                                    )
                                ok_nd, t_noop_us, _, _, _ = _run_timed_batch(
                                    noop_worker,
                                    tc,
                                    seed=int(entry["seed"]),
                                    n_reps=int(entry["n_reps"]),
                                    dump_exchange_dir=None,
                                    tag_prefix="noop",
                                    num_out_override=1,
                                    timed=True,
                                )
                                if not ok_nd:
                                    noop_ok = False
                                    break
                                noop_samples_by_case.setdefault(tcid, []).append(float(t_noop_us))

                noop_med_by_case: dict[str, float] = {}
                for tcid, samples in noop_samples_by_case.items():
                    s_ord = sorted(samples)
                    noop_med_by_case[tcid] = float(s_ord[len(s_ord) // 2])

                if not noop_ok:
                    timing_calibration_ok = False
                    calibration_fail_reason = "noop_calibration_failed"
                else:
                    for entry in cand_timed_meta:
                        tcid = str(entry["case_id"])
                        if tcid in noop_med_by_case:
                            cand_timed_samples_us.append(
                                _subtract_noop_per_rep(
                                    float(entry["t_cand_us"]),
                                    noop_med_by_case[tcid],
                                    int(entry["n_reps"]),
                                )
                            )
                    if baseline_us is None and base_timed_meta:
                        for b_entry in base_timed_meta:
                            tcid = str(b_entry["case_id"])
                            if tcid in noop_med_by_case:
                                baseline_timed_samples_us.append(
                                    _subtract_noop_per_rep(
                                        float(b_entry["t_base_us"]),
                                        noop_med_by_case[tcid],
                                        int(b_entry["n_reps"]),
                                    )
                                )

            parent_wall_us = (time.perf_counter_ns() - parent_run_t0) / 1000.0
            effective_bytes_touched = (
                int(bytes_touched) if bytes_touched is not None else int(actual_timed_bytes or 0)
            )

            measured_us: float | None = None
            measured_baseline_us: float | None = None
            if (
                baseline_us is None
                and interleaved_baseline_used
                and len(cand_timed_samples_us) == total_timed_repeats
                and len(baseline_timed_samples_us) == total_timed_repeats
                and cand_timed_samples_us
            ):
                # Preserve exact 1-to-1 temporal pairing across interleaved AB/BA rounds:
                # taking the median-ratio pair eliminates shared-GPU background bursts that
                # affect both workers in the same round without breaking pairing across rounds.
                paired = sorted(
                    (
                        (float(c), float(b), float(b) / float(c))
                        for c, b in zip(cand_timed_samples_us, baseline_timed_samples_us, strict=True)
                        if math.isfinite(c) and math.isfinite(b) and c > 0.0 and b > 0.0
                    ),
                    key=lambda item: item[2],
                )
                if len(paired) == total_timed_repeats:
                    mid_c, mid_b, _ = paired[len(paired) // 2]
                    measured_us = mid_c
                    measured_baseline_us = mid_b
            else:
                if len(cand_timed_samples_us) == total_timed_repeats and cand_timed_samples_us:
                    ordered = sorted(cand_timed_samples_us)
                    c_idx = 1 if (norm_backend == "cuda_torch" and len(ordered) >= 4) else (len(ordered) // 2)
                    measured_us = float(ordered[c_idx])

                if baseline_us is not None:
                    measured_baseline_us = float(baseline_us)
                elif len(baseline_timed_samples_us) == total_timed_repeats and baseline_timed_samples_us:
                    b_ord = sorted(baseline_timed_samples_us)
                    b_idx = 1 if (norm_backend == "cuda_torch" and len(b_ord) >= 4) else (len(b_ord) // 2)
                    measured_baseline_us = float(b_ord[b_idx])

            timing_valid = (
                timing_calibration_ok
                and measured_us is not None
                and math.isfinite(measured_us)
                and measured_us > 0.0
                and len(cand_timed_samples_us) == total_timed_repeats
                and all(math.isfinite(s) and s > 0.0 for s in cand_timed_samples_us)
            )
            timing_reason = "ok" if timing_valid else (
                calibration_fail_reason or "missing_or_malformed_timing"
            )

            # Honest sub-resolution guard for CUDA timing: if even after multi-call bracketing
            # per-call latency is < 2.0 us AND total event bracket is < 200.0 us, mark sub_resolution.
            if timing_valid and norm_backend == "cuda_torch":
                min_cand_tot = min(cand_event_totals_us) if cand_event_totals_us else 0.0
                min_base_tot = min(base_event_totals_us) if base_event_totals_us else min_cand_tot
                if (measured_baseline_us is not None and measured_baseline_us < 2.0 and min_base_tot < 200.0) or (
                    measured_us is not None and measured_us < 2.0 and min_cand_tot < 200.0
                ):
                    timing_valid = False
                    timing_reason = "sub_resolution"

            # Physical roofline floor anti-cheat check using actual timed tensor bytes.
            floor_check: PhysicalFloorCheck | None = None
            if timing_valid and roofline is not None and measured_us is not None:
                floor_check = check_physical_floor(
                    measured_us=measured_us,
                    bytes_touched=effective_bytes_touched,
                    sustained_bw_bytes_per_s=roofline.sustained_bw_bytes_per_s,
                    theoretical_bw_bytes_per_s=roofline.theoretical_bw_bytes_per_s,
                )
                if not floor_check.valid:
                    timing_valid = False
                    timing_reason = floor_check.reason

            speedup: float | None = None
            if timing_valid and measured_us is not None and measured_baseline_us is not None and measured_baseline_us > 0.0:
                speedup = float(measured_baseline_us) / float(measured_us)

            return VerificationReceipt(
                status="PASS",
                correct=True,
                compiled=True,
                isolation_mode=isolation_mode,
                worker_tier="tier_0",
                replaced_count=replaced_count,
                known_knobs_only=True,
                op_family=op_family,
                kernel_sha256=cand_sha,
                backend=norm_backend,
                device=device_label,
                stages=stage_results,
                negative_control_passed=neg_ok,
                timing=TimingResult(
                    valid=timing_valid,
                    candidate_us=float(measured_us) if timing_valid and measured_us is not None else None,
                    baseline_us=float(measured_baseline_us) if measured_baseline_us is not None else None,
                    speedup=round(speedup, 4) if speedup is not None else None,
                    rounds=total_timed_repeats,
                    interleaved=interleaved_baseline_used,
                    l2_flushed=l2_flushed_used,
                    timed_output_verified=True,
                    physical_floor=floor_check,
                    reason=timing_reason,
                    worker_tier="tier_0",
                ),
                error_class="",
                error_message="",
                raw_metadata={
                    "stderr": stderr_text,
                    "parent_wall_us": round(parent_wall_us, 3),
                    "actual_timed_bytes_touched": effective_bytes_touched,
                    "timing_clock": (
                        "cuda_event_with_parent_wall_crosscheck"
                        if norm_backend == "cuda_torch"
                        else "parent_process_separated"
                    ),
                    "timing_method": (
                        "cuda_event_l2_flushed_wall_crosschecked"
                        if norm_backend == "cuda_torch"
                        else "trusted_noop_subtracted_zero_io"
                    ),
                    "timed_n_reps": n_timed_reps,
                    "gpu_k_cycles": (
                        int(cand_timed_meta[0].get("k_cycles", 1))
                        if norm_backend == "cuda_torch" and cand_timed_meta
                        else 1
                    ),
                    "all_repeats_graded": True,
                    "fresh_independent_inputs_per_rep": True,
                    "fresh_inputs_per_cycle": (
                        all(bool(m.get("fresh_inputs_per_cycle")) for m in cand_timed_meta)
                        if norm_backend == "cuda_torch" and cand_timed_meta
                        else True
                    ),
                    "baseline_kernel_sha256": (
                        hashlib.sha256((baseline_source or reference_source or "").encode("utf-8")).hexdigest()
                        if (baseline_source or reference_source)
                        else None
                    ),
                    "seed_source": "secrets_randbits_63_post_load",
                },
            )
        finally:
            if trusted_cuda is not None:
                trusted_cuda.close()


def verify_negative_control(
    *,
    reference_fn: Callable[..., Any] | None = None,
    op_family: str,
    bytes_touched: int | None = None,
    roofline: RooflineMeasurement | None = None,
    num_inputs: int = 1,
    case_specs: Sequence[Mapping[str, Any]] | None = None,
    isolation: str = "subprocess_local",
    backend: str = "python_array",
    reference_source: str | None = None,
    base_seed: int = 1337,
    gpu_device: int | str | None = None,
) -> bool:
    """Assert that deliberately broken kernels FAIL the gate before trusting any PASS receipt.

    Tests two distinct broken witnesses: (1) an inverted/corrupted output witness,
    and (2) an all-NaN witness. Returns ``True`` ONLY when BOTH witnesses are
    rejected by :func:`verify_kernel_candidate`.
    """
    broken_corrupt = textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def _fill(obj, val):
            if hasattr(obj, "numel"):
                return (obj.float() * 0.0) + val
            if isinstance(obj, (list, tuple)):
                return [_fill(item, val) for item in obj]
            return val

        def run_kernel(*inputs, **kwargs):
            return _fill(inputs[0], 12345.6789)
        """
    )
    broken_nan = textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def _fill_nan(obj):
            if hasattr(obj, "numel"):
                return obj.float() * float("nan")
            if isinstance(obj, (list, tuple)):
                return [_fill_nan(item) for item in obj]
            return math.nan

        def run_kernel(*inputs, **kwargs):
            return _fill_nan(inputs[0])
        """
    )

    r1 = verify_kernel_candidate(
        candidate_source=broken_corrupt,
        reference_fn=reference_fn,
        op_family=op_family,
        bytes_touched=bytes_touched,
        roofline=roofline,
        num_inputs=num_inputs,
        case_specs=case_specs,
        quick=False,
        isolation=isolation,
        backend=backend,
        reference_source=reference_source,
        base_seed=base_seed,
        timed_rounds=1,
        require_negative_control=False,
        gpu_device=gpu_device,
    )
    r2 = verify_kernel_candidate(
        candidate_source=broken_nan,
        reference_fn=reference_fn,
        op_family=op_family,
        bytes_touched=bytes_touched,
        roofline=roofline,
        num_inputs=num_inputs,
        case_specs=case_specs,
        quick=False,
        isolation=isolation,
        backend=backend,
        reference_source=reference_source,
        base_seed=base_seed,
        timed_rounds=1,
        require_negative_control=False,
        gpu_device=gpu_device,
    )
    return (not r1.correct and r1.status == "FAIL") and (not r2.correct and r2.status == "FAIL")
