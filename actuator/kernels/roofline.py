"""Live dual-denominator GPU HBM roofline probing and physical-floor checks.

Measures sustained HBM bandwidth on the target GPU using a 1 GiB copy and a
STREAM triad kernel alongside live ``nvidia-smi`` clock telemetry. Pure stdlib
at import time; ``torch`` is imported strictly lazily inside GPU probes.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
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
        d = asdict(self)
        d["throttle_reasons"] = list(self.throttle_reasons)
        return d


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
        return None if self.theoretical_hbm_bw_gbps is None else self.theoretical_hbm_bw_gbps * 1e9

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["clock_snapshot"] = self.clock_snapshot.as_dict()
        return d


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
        return asdict(self)


def _parse_optional_float(raw: str) -> float | None:
    text = raw.strip()
    if not text or text.lower() in {"n/a", "[n/a]", "not supported", "[not supported]"}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def query_nvidia_smi_clocks(device_index: int = 0, *, timeout_s: float = 10.0) -> GpuClockSnapshot:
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired) as exc:
        return GpuClockSnapshot(available=False, error=str(exc))
    if proc.returncode != 0:
        return GpuClockSnapshot(
            available=False, error=(proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        )
    line = next((row.strip() for row in proc.stdout.splitlines() if row.strip()), "")
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 8:
        return GpuClockSnapshot(available=False, error=f"unexpected nvidia-smi output: {line!r}")
    reasons = tuple(
        f.removeprefix("clocks_throttle_reasons.")
        for f, rv in zip(_ACTIVE_THROTTLE_FLAGS, parts[8:], strict=False)
        if rv.strip().lower() == "active"
    )
    return GpuClockSnapshot(
        gpu_name=parts[0],
        driver_version=parts[1],
        sm_clock_mhz=_parse_optional_float(parts[2]),
        mem_clock_mhz=_parse_optional_float(parts[3]),
        max_sm_clock_mhz=_parse_optional_float(parts[4]),
        max_mem_clock_mhz=_parse_optional_float(parts[5]),
        temperature_c=_parse_optional_float(parts[6]),
        power_w=_parse_optional_float(parts[7]),
        throttle_reasons=reasons,
        throttled=bool(reasons),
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
    return int(math.ceil(numel * DTYPE_ITEMSIZE_BYTES[key]))


def compute_bytes_touched(
    inputs: Sequence[tuple[Sequence[int], str] | Mapping[str, Any]],
    outputs: Sequence[tuple[Sequence[int], str] | Mapping[str, Any]],
    weights: Sequence[tuple[Sequence[int], str] | Mapping[str, Any]] = (),
) -> int:
    """Compute minimum total HBM bytes read + written across inputs, weights, and outputs."""
    total = 0
    for group in (inputs, weights, outputs):
        for spec in group:
            shape, dtype = (
                (spec["shape"], str(spec["dtype"])) if isinstance(spec, Mapping) else spec
            )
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
    """Validate that a measured kernel latency cannot violate HBM transfer physics."""
    if not math.isfinite(tolerance_ratio) or tolerance_ratio <= 0.0:
        raise ValueError(f"tolerance_ratio must be positive and finite, got {tolerance_ratio}")
    if (
        theoretical_bw_bytes_per_s is not None
        and math.isfinite(theoretical_bw_bytes_per_s)
        and theoretical_bw_bytes_per_s > 0.0
    ):
        l2_factor = 1.25 if bytes_touched <= 160 * 1024 * 1024 else 1.05
        floor_bw = max(
            float(sustained_bw_bytes_per_s), float(theoretical_bw_bytes_per_s) * l2_factor
        )
    else:
        floor_bw = float(sustained_bw_bytes_per_s)
    min_us = compute_min_possible_us(bytes_touched, floor_bw)
    if not math.isfinite(measured_us) or measured_us <= 0.0:
        return PhysicalFloorCheck(
            bytes_touched,
            sustained_bw_bytes_per_s,
            min_us,
            measured_us,
            False,
            "non_positive_or_non_finite_latency",
        )
    eff_bw = float(bytes_touched) / (measured_us * 1e-6)
    sust_pct = (eff_bw / sustained_bw_bytes_per_s) * 100.0
    theo_pct = (
        (eff_bw / theoretical_bw_bytes_per_s) * 100.0
        if theoretical_bw_bytes_per_s and theoretical_bw_bytes_per_s > 0.0
        else None
    )
    below = bytes_touched > 0 and measured_us < min_us * tolerance_ratio
    return PhysicalFloorCheck(
        bytes_touched,
        sustained_bw_bytes_per_s,
        min_us,
        measured_us,
        not below,
        "below_physical_roofline_floor" if below else "ok",
        sust_pct,
        theo_pct,
    )


def _infer_theoretical_bw_gbps(gpu_name: str) -> float | None:
    low = gpu_name.lower()
    return next((gbps for needle, gbps in _THEORETICAL_BW_HINTS_GBPS if needle in low), None)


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
    theo = (
        float(theoretical_hbm_bw_gbps) if theoretical_hbm_bw_gbps is not None else effective * 1.25
    )
    return RooflineMeasurement(
        device_index,
        gpu_name,
        compute_capability,
        driver_version,
        theo,
        sustained_d2d_bw_gbps,
        sustained_stream_triad_gbps,
        effective,
        1 << 30,
        1 << 29,
        GpuClockSnapshot(gpu_name=gpu_name, driver_version=driver_version),
        datetime.now(UTC).isoformat(),
        "synthetic",
        notes,
    )


def _time_cuda_op_gbps(
    torch_mod: Any, device: Any, fn: Callable[[], Any], moved_bytes: int, warmup: int, iters: int
) -> float:
    for _ in range(warmup):
        fn()
    torch_mod.cuda.synchronize(device)
    s_ev = torch_mod.cuda.Event(enable_timing=True)
    e_ev = torch_mod.cuda.Event(enable_timing=True)
    times_ms = []
    for _ in range(iters):
        s_ev.record()
        fn()
        e_ev.record()
        torch_mod.cuda.synchronize(device)
        times_ms.append(float(s_ev.elapsed_time(e_ev)))
    times_ms.sort()
    med_s = times_ms[len(times_ms) // 2] * 1e-3
    return (moved_bytes / med_s) / 1e9 if med_s > 0.0 else 0.0


def measure_hbm_roofline(
    device_index: int = 0,
    *,
    d2d_bytes: int = 1 << 30,
    stream_bytes: int = 1 << 29,
    warmup: int = 5,
    iters: int = 20,
) -> RooflineMeasurement:
    """Measure live GPU HBM bandwidth via 1 GiB copy and STREAM triad (lazy torch)."""
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("measure_hbm_roofline requires a CUDA-capable GPU.")
    device = torch.device(f"cuda:{int(device_index)}")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    gpu_name = str(props.name)
    clock_before = query_nvidia_smi_clocks(device_index)

    d2d_elems = max(1, d2d_bytes // 4)
    src = torch.ones(d2d_elems, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    d2d_gbps = _time_cuda_op_gbps(
        torch, device, lambda d=dst, s=src: d.copy_(s), 2 * d2d_elems * 4, warmup, iters
    )
    del src, dst

    s_elems = max(1, stream_bytes // 4)
    a = torch.empty(s_elems, dtype=torch.float32, device=device)
    b = torch.ones(s_elems, dtype=torch.float32, device=device)
    c = torch.full((s_elems,), 2.0, dtype=torch.float32, device=device)
    triad_gbps = _time_cuda_op_gbps(
        torch,
        device,
        lambda a=a, b=b, c=c: torch.add(b, c, alpha=3.0, out=a),
        3 * s_elems * 4,
        warmup,
        iters,
    )
    del a, b, c
    torch.cuda.empty_cache()

    clock_after = query_nvidia_smi_clocks(device_index)
    clock_snap = clock_after if clock_after.available else clock_before
    return RooflineMeasurement(
        int(device_index),
        gpu_name,
        f"{props.major}.{props.minor}",
        clock_snap.driver_version or "",
        _infer_theoretical_bw_gbps(gpu_name),
        round(d2d_gbps, 3),
        round(triad_gbps, 3),
        round(max(d2d_gbps, triad_gbps), 3),
        d2d_elems * 4,
        s_elems * 4,
        clock_snap,
        datetime.now(UTC).isoformat(),
        "live_cuda",
        "clock throttling detected during roofline probe"
        if clock_snap.throttled
        else "dual-denominator live HBM calibration",
    )
