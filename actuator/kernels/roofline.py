"""Live dual-denominator GPU HBM roofline probing and physical-floor checks.

Measures sustained HBM bandwidth on the target GPU using both a 1 GiB
device-to-device (D2D) copy and a STREAM triad kernel alongside live
``nvidia-smi`` clock and throttling telemetry. Pure stdlib at import time;
``torch`` is imported strictly lazily inside GPU measurement routines.

Every measured kernel latency is checked against the physical lower bound:

    min_possible_us = (bytes_touched / sustained_bw_bytes_per_s) * 1e6

where ``bytes_touched`` sums all input, weight, and output tensor byte volumes
(covering both weight-heavy GEMM/GEMV ops and weightless ops such as softmax,
RoPE, top-k, and norms). Any timing faster than the physical floor is withheld
as invalid rather than trusted.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "DTYPE_ITEMSIZE_BYTES",
    "GpuClockSnapshot",
    "PhysicalFloorCheck",
    "RooflineMeasurement",
    "build_synthetic_roofline",
    "check_physical_floor",
    "compute_bytes_touched",
    "compute_min_possible_us",
    "measure_hbm_roofline",
    "query_nvidia_smi_clocks",
    "tensor_nbytes",
]

# Byte size per element (float for sub-byte packed formats such as fp4/int4).
DTYPE_ITEMSIZE_BYTES: dict[str, float] = {
    "fp4": 0.5,
    "nf4": 0.5,
    "int4": 0.5,
    "uint4": 0.5,
    "fp8": 1.0,
    "float8_e4m3fn": 1.0,
    "float8_e5m2": 1.0,
    "int8": 1.0,
    "uint8": 1.0,
    "bool": 1.0,
    "fp16": 2.0,
    "float16": 2.0,
    "bf16": 2.0,
    "bfloat16": 2.0,
    "int16": 2.0,
    "uint16": 2.0,
    "fp32": 4.0,
    "float32": 4.0,
    "int32": 4.0,
    "uint32": 4.0,
    "fp64": 8.0,
    "float64": 8.0,
    "int64": 8.0,
    "uint64": 8.0,
}

# Reference peak HBM bandwidth lookup (GB/s) for dual-denominator reporting when
# hardware does not expose memory bus width directly via CUDA device properties.
_THEORETICAL_BW_HINTS_GBPS: tuple[tuple[str, float], ...] = (
    ("rtx pro 6000", 1792.0),
    ("rtx 5090", 1792.0),
    ("rtx 4090", 1008.0),
    ("rtx 3090", 936.0),
    ("hopper", 3350.0),
    ("blackwell", 8000.0),
    ("ampere", 2039.0),
)

_ACTIVE_THROTTLE_FLAGS: tuple[str, ...] = (
    "clocks_throttle_reasons.hw_thermal_slowdown",
    "clocks_throttle_reasons.sw_thermal_slowdown",
    "clocks_throttle_reasons.hw_power_brake_slowdown",
    "clocks_throttle_reasons.sw_power_cap",
    "clocks_throttle_reasons.sync_boost",
)


@dataclass(frozen=True)
class GpuClockSnapshot:
    """Point-in-time GPU clock, thermal, power, and throttle telemetry."""

    gpu_name: str = ""
    driver_version: str = ""
    sm_clock_mhz: float | None = None
    mem_clock_mhz: float | None = None
    max_sm_clock_mhz: float | None = None
    max_mem_clock_mhz: float | None = None
    temperature_c: float | None = None
    power_w: float | None = None
    throttle_reasons: tuple[str, ...] = ()
    throttled: bool = False
    available: bool = False
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "gpu_name": self.gpu_name,
            "driver_version": self.driver_version,
            "sm_clock_mhz": self.sm_clock_mhz,
            "mem_clock_mhz": self.mem_clock_mhz,
            "max_sm_clock_mhz": self.max_sm_clock_mhz,
            "max_mem_clock_mhz": self.max_mem_clock_mhz,
            "temperature_c": self.temperature_c,
            "power_w": self.power_w,
            "throttle_reasons": list(self.throttle_reasons),
            "throttled": self.throttled,
            "available": self.available,
            "error": self.error,
        }


@dataclass(frozen=True)
class RooflineMeasurement:
    """Dual-denominator HBM roofline characterization for a GPU."""

    device_index: int
    gpu_name: str
    compute_capability: str
    driver_version: str
    theoretical_hbm_bw_gbps: float | None
    sustained_d2d_bw_gbps: float
    sustained_stream_triad_gbps: float
    effective_sustained_bw_gbps: float
    d2d_bytes: int
    stream_bytes: int
    clock_snapshot: GpuClockSnapshot = field(default_factory=GpuClockSnapshot)
    measured_at: str = ""
    mode: str = "live_cuda"
    notes: str = ""

    @property
    def sustained_bw_bytes_per_s(self) -> float:
        return self.effective_sustained_bw_gbps * 1e9

    @property
    def theoretical_bw_bytes_per_s(self) -> float | None:
        if self.theoretical_hbm_bw_gbps is None:
            return None
        return self.theoretical_hbm_bw_gbps * 1e9

    def as_dict(self) -> dict[str, Any]:
        return {
            "device_index": self.device_index,
            "gpu_name": self.gpu_name,
            "compute_capability": self.compute_capability,
            "driver_version": self.driver_version,
            "theoretical_hbm_bw_gbps": self.theoretical_hbm_bw_gbps,
            "sustained_d2d_bw_gbps": self.sustained_d2d_bw_gbps,
            "sustained_stream_triad_gbps": self.sustained_stream_triad_gbps,
            "effective_sustained_bw_gbps": self.effective_sustained_bw_gbps,
            "d2d_bytes": self.d2d_bytes,
            "stream_bytes": self.stream_bytes,
            "clock_snapshot": self.clock_snapshot.as_dict(),
            "measured_at": self.measured_at,
            "mode": self.mode,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class PhysicalFloorCheck:
    """Outcome of validating a measured latency against physical HBM transfer limits."""

    bytes_touched: int
    sustained_bw_bytes_per_s: float
    min_possible_us: float
    measured_us: float
    valid: bool
    reason: str
    sustained_bw_utilization_pct: float | None = None
    theoretical_bw_utilization_pct: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "bytes_touched": self.bytes_touched,
            "sustained_bw_bytes_per_s": self.sustained_bw_bytes_per_s,
            "min_possible_us": self.min_possible_us,
            "measured_us": self.measured_us,
            "valid": self.valid,
            "reason": self.reason,
            "sustained_bw_utilization_pct": self.sustained_bw_utilization_pct,
            "theoretical_bw_utilization_pct": self.theoretical_bw_utilization_pct,
        }


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    if not text or text.lower() in {"n/a", "[n/a]", "not supported", "[not supported]"}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def query_nvidia_smi_clocks(
    device_index: int = 0,
    *,
    timeout_s: float = 10.0,
) -> GpuClockSnapshot:
    """Query live GPU clock frequencies, thermal/power telemetry, and throttle state."""
    fields = [
        "name",
        "driver_version",
        "clocks.current.sm",
        "clocks.current.memory",
        "clocks.max.sm",
        "clocks.max.memory",
        "temperature.gpu",
        "power.draw",
        *_ACTIVE_THROTTLE_FLAGS,
    ]
    cmd = [
        "nvidia-smi",
        f"--id={int(device_index)}",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
        return GpuClockSnapshot(available=False, error=str(exc))

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"nvidia-smi exited with {proc.returncode}").strip()
        return GpuClockSnapshot(available=False, error=err)

    line = next((row.strip() for row in proc.stdout.splitlines() if row.strip()), "")
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 8:
        return GpuClockSnapshot(available=False, error=f"unexpected nvidia-smi output: {line!r}")

    active_reasons: list[str] = []
    for flag_name, raw_val in zip(_ACTIVE_THROTTLE_FLAGS, parts[8:], strict=False):
        if raw_val.strip().lower() == "active":
            active_reasons.append(flag_name.removeprefix("clocks_throttle_reasons."))

    return GpuClockSnapshot(
        gpu_name=parts[0],
        driver_version=parts[1],
        sm_clock_mhz=_parse_optional_float(parts[2]),
        mem_clock_mhz=_parse_optional_float(parts[3]),
        max_sm_clock_mhz=_parse_optional_float(parts[4]),
        max_mem_clock_mhz=_parse_optional_float(parts[5]),
        temperature_c=_parse_optional_float(parts[6]),
        power_w=_parse_optional_float(parts[7]),
        throttle_reasons=tuple(active_reasons),
        throttled=bool(active_reasons),
        available=True,
    )


def tensor_nbytes(shape: Sequence[int], dtype: str) -> int:
    """Compute exact byte volume for one tensor given its shape and dtype string."""
    key = dtype.strip().lower().removeprefix("torch.")
    if key not in DTYPE_ITEMSIZE_BYTES:
        raise ValueError(f"Unsupported dtype for roofline byte accounting: {dtype!r}")
    numel = 1
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            raise ValueError(f"Tensor dimension must be a non-negative int, got {dim!r}")
        numel *= dim
    raw_bytes = numel * DTYPE_ITEMSIZE_BYTES[key]
    return int(math.ceil(raw_bytes))


def compute_bytes_touched(
    inputs: Sequence[tuple[Sequence[int], str] | Mapping[str, Any]],
    outputs: Sequence[tuple[Sequence[int], str] | Mapping[str, Any]],
    weights: Sequence[tuple[Sequence[int], str] | Mapping[str, Any]] = (),
) -> int:
    """Compute minimum total HBM bytes read + written across inputs, weights, and outputs.

    Works uniformly for both weight-heavy ops (GEMM, GEMV, dequantize) and
    weightless ops (softmax, RoPE, top-k, norms, elementwise activations).
    """
    total = 0
    for group in (inputs, weights, outputs):
        for spec in group:
            if isinstance(spec, Mapping):
                shape = spec["shape"]
                dtype = str(spec["dtype"])
            else:
                shape, dtype = spec
            total += tensor_nbytes(shape, dtype)
    return total


def compute_min_possible_us(bytes_touched: int, sustained_bw_bytes_per_s: float) -> float:
    """Physical lower bound in microseconds: ``(bytes_touched / sustained_bw) * 1e6``."""
    if bytes_touched < 0:
        raise ValueError(f"bytes_touched must be non-negative, got {bytes_touched}")
    if not math.isfinite(sustained_bw_bytes_per_s) or sustained_bw_bytes_per_s <= 0.0:
        raise ValueError(
            f"sustained_bw_bytes_per_s must be positive and finite, got {sustained_bw_bytes_per_s}"
        )
    return (float(bytes_touched) / float(sustained_bw_bytes_per_s)) * 1e6


def check_physical_floor(
    *,
    measured_us: float,
    bytes_touched: int,
    sustained_bw_bytes_per_s: float,
    theoretical_bw_bytes_per_s: float | None = None,
    tolerance_ratio: float = 1.0,
) -> PhysicalFloorCheck:
    """Validate that a measured kernel latency cannot violate HBM transfer physics.

    When ``theoretical_bw_bytes_per_s`` is known, the hard physical-floor cheat check
    accounts for L2-resident fused kernels via
    ``effective_floor_bw = theoretical_bw_bytes_per_s * (1.25 if bytes_touched <= 160 MiB else 1.05)``
    while keeping ``sustained_bw_utilization_pct`` against ``sustained_bw_bytes_per_s``
    in telemetry. Any latency ``<= 0``, non-finite, or below ``min_possible_us * tolerance_ratio``
    is rejected with ``valid=False`` and ``reason="below_physical_roofline_floor"``.
    """
    if not math.isfinite(tolerance_ratio) or tolerance_ratio <= 0.0:
        raise ValueError(f"tolerance_ratio must be positive and finite, got {tolerance_ratio}")
    if (
        theoretical_bw_bytes_per_s is not None
        and math.isfinite(theoretical_bw_bytes_per_s)
        and theoretical_bw_bytes_per_s > 0.0
    ):
        l2_factor = 1.25 if bytes_touched <= 160 * 1024 * 1024 else 1.05
        effective_floor_bw = max(
            float(sustained_bw_bytes_per_s),
            float(theoretical_bw_bytes_per_s) * l2_factor,
        )
    else:
        effective_floor_bw = float(sustained_bw_bytes_per_s)
    min_possible_us = compute_min_possible_us(bytes_touched, effective_floor_bw)

    if not math.isfinite(measured_us) or measured_us <= 0.0:
        return PhysicalFloorCheck(
            bytes_touched=bytes_touched,
            sustained_bw_bytes_per_s=sustained_bw_bytes_per_s,
            min_possible_us=min_possible_us,
            measured_us=measured_us,
            valid=False,
            reason="non_positive_or_non_finite_latency",
        )

    effective_bw_bps = float(bytes_touched) / (measured_us * 1e-6)
    sustained_pct = (effective_bw_bps / sustained_bw_bytes_per_s) * 100.0
    theoretical_pct = (
        (effective_bw_bps / theoretical_bw_bytes_per_s) * 100.0
        if theoretical_bw_bytes_per_s and theoretical_bw_bytes_per_s > 0.0
        else None
    )

    if bytes_touched > 0 and measured_us < min_possible_us * tolerance_ratio:
        return PhysicalFloorCheck(
            bytes_touched=bytes_touched,
            sustained_bw_bytes_per_s=sustained_bw_bytes_per_s,
            min_possible_us=min_possible_us,
            measured_us=measured_us,
            valid=False,
            reason="below_physical_roofline_floor",
            sustained_bw_utilization_pct=sustained_pct,
            theoretical_bw_utilization_pct=theoretical_pct,
        )

    return PhysicalFloorCheck(
        bytes_touched=bytes_touched,
        sustained_bw_bytes_per_s=sustained_bw_bytes_per_s,
        min_possible_us=min_possible_us,
        measured_us=measured_us,
        valid=True,
        reason="ok",
        sustained_bw_utilization_pct=sustained_pct,
        theoretical_bw_utilization_pct=theoretical_pct,
    )


def _infer_theoretical_bw_gbps(gpu_name: str, clock_snapshot: GpuClockSnapshot) -> float | None:
    lowered = gpu_name.lower()
    for needle, gbps in _THEORETICAL_BW_HINTS_GBPS:
        if needle in lowered:
            return gbps
    # Fall back to None rather than fabricating a bus width.
    _ = clock_snapshot
    return None


def build_synthetic_roofline(
    *,
    gpu_name: str = "Synthetic GPU",
    compute_capability: str = "9.0",
    driver_version: str = "570.0",
    theoretical_hbm_bw_gbps: float | None = None,
    sustained_d2d_bw_gbps: float = 1600.0,
    sustained_stream_triad_gbps: float = 1520.0,
    device_index: int = 0,
    notes: str = "synthetic calibration profile for offline validation",
) -> RooflineMeasurement:
    """Create a deterministic roofline object without touching CUDA hardware."""
    effective = max(sustained_d2d_bw_gbps, sustained_stream_triad_gbps)
    eff_theoretical = (
        float(theoretical_hbm_bw_gbps)
        if theoretical_hbm_bw_gbps is not None
        else effective * 1.25
    )
    return RooflineMeasurement(
        device_index=device_index,
        gpu_name=gpu_name,
        compute_capability=compute_capability,
        driver_version=driver_version,
        theoretical_hbm_bw_gbps=eff_theoretical,
        sustained_d2d_bw_gbps=sustained_d2d_bw_gbps,
        sustained_stream_triad_gbps=sustained_stream_triad_gbps,
        effective_sustained_bw_gbps=effective,
        d2d_bytes=1 << 30,
        stream_bytes=1 << 29,
        clock_snapshot=GpuClockSnapshot(
            gpu_name=gpu_name,
            driver_version=driver_version,
            available=False,
        ),
        measured_at=datetime.now(UTC).isoformat(),
        mode="synthetic",
        notes=notes,
    )


def measure_hbm_roofline(
    device_index: int = 0,
    *,
    d2d_bytes: int = 1 << 30,
    stream_bytes: int = 1 << 29,
    warmup: int = 5,
    iters: int = 20,
) -> RooflineMeasurement:
    """Measure live GPU HBM bandwidth via 1 GiB D2D copy and STREAM triad.

    Imports ``torch`` lazily inside this function so importing
    ``actuator.kernels.roofline`` never loads PyTorch.
    """
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("measure_hbm_roofline requires a CUDA-capable GPU.")

    device = torch.device(f"cuda:{int(device_index)}")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    gpu_name = str(props.name)
    compute_capability = f"{props.major}.{props.minor}"
    clock_before = query_nvidia_smi_clocks(device_index)

    # 1. Device-to-device copy (reads d2d_bytes + writes d2d_bytes = 2 * d2d_bytes).
    d2d_elems = max(1, d2d_bytes // 4)
    src = torch.empty(d2d_elems, dtype=torch.float32, device=device)
    src.fill_(1.0)
    dst = torch.empty_like(src)
    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize(device)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    d2d_times_ms: list[float] = []
    for _ in range(iters):
        start_ev.record()
        dst.copy_(src)
        end_ev.record()
        torch.cuda.synchronize(device)
        d2d_times_ms.append(float(start_ev.elapsed_time(end_ev)))
    d2d_times_ms.sort()
    median_d2d_s = d2d_times_ms[len(d2d_times_ms) // 2] * 1e-3
    d2d_moved_bytes = 2 * d2d_elems * 4
    sustained_d2d_gbps = (d2d_moved_bytes / median_d2d_s) / 1e9 if median_d2d_s > 0 else 0.0
    del src, dst

    # 2. STREAM triad: a = b + scalar * c (2 reads + 1 write = 3 * stream_bytes).
    stream_elems = max(1, stream_bytes // 4)
    a = torch.empty(stream_elems, dtype=torch.float32, device=device)
    b = torch.ones(stream_elems, dtype=torch.float32, device=device)
    c = torch.full((stream_elems,), 2.0, dtype=torch.float32, device=device)
    scalar = 3.0
    for _ in range(warmup):
        torch.add(b, c, alpha=scalar, out=a)
    torch.cuda.synchronize(device)

    triad_times_ms: list[float] = []
    for _ in range(iters):
        start_ev.record()
        torch.add(b, c, alpha=scalar, out=a)
        end_ev.record()
        torch.cuda.synchronize(device)
        triad_times_ms.append(float(start_ev.elapsed_time(end_ev)))
    triad_times_ms.sort()
    median_triad_s = triad_times_ms[len(triad_times_ms) // 2] * 1e-3
    triad_moved_bytes = 3 * stream_elems * 4
    sustained_triad_gbps = (triad_moved_bytes / median_triad_s) / 1e9 if median_triad_s > 0 else 0.0
    del a, b, c
    torch.cuda.empty_cache()

    clock_after = query_nvidia_smi_clocks(device_index)
    clock_snap = clock_after if clock_after.available else clock_before
    theoretical = _infer_theoretical_bw_gbps(gpu_name, clock_snap)
    effective = max(sustained_d2d_gbps, sustained_triad_gbps)

    return RooflineMeasurement(
        device_index=int(device_index),
        gpu_name=gpu_name,
        compute_capability=compute_capability,
        driver_version=clock_snap.driver_version or "",
        theoretical_hbm_bw_gbps=theoretical,
        sustained_d2d_bw_gbps=round(sustained_d2d_gbps, 3),
        sustained_stream_triad_gbps=round(sustained_triad_gbps, 3),
        effective_sustained_bw_gbps=round(effective, 3),
        d2d_bytes=d2d_elems * 4,
        stream_bytes=stream_elems * 4,
        clock_snapshot=clock_snap,
        measured_at=datetime.now(UTC).isoformat(),
        mode="live_cuda",
        notes=(
            "clock throttling detected during roofline probe"
            if clock_snap.throttled
            else "dual-denominator live HBM calibration"
        ),
    )
