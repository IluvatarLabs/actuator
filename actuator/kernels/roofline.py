"""Live memory bandwidth (CUDA HBM or Metal unified memory) and the latency floor it implies."""

from __future__ import annotations

import math
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

_ITEM_BYTES: dict[float, tuple[str, ...]] = {
    0.5: ("fp4", "nf4", "int4", "uint4"),
    1.0: ("fp8", "float8_e4m3fn", "float8_e5m2", "int8", "uint8", "bool"),
    2.0: ("fp16", "float16", "bf16", "bfloat16", "int16", "uint16"),
    4.0: ("fp32", "float32", "int32", "uint32"),
    8.0: ("fp64", "float64", "int64", "uint64"),
}
_THROTTLE_REASONS = (
    "hw_thermal_slowdown",
    "sw_thermal_slowdown",
    "hw_power_brake_slowdown",
    "sw_power_cap",
    "sync_boost",
)
_SMI_NUMBERS = "clocks.current.sm,clocks.current.memory,clocks.max.sm,clocks.max.memory"
# Published peak GB/s by a part of the GPU's name.
_PEAK_GBPS = (
    ("rtx pro 6000", 1792.0),
    ("rtx 5090", 1792.0),
    ("rtx 4090", 1008.0),
    ("rtx 3090", 936.0),
    ("hopper", 3350.0),
    ("blackwell", 8000.0),
    ("ampere", 2039.0),
)
_APPLE_GBPS = (("ultra", 800.0), ("max", 400.0), ("pro", 273.0), ("apple m", 100.0))


@dataclass(frozen=True)
class GpuClockSnapshot:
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


@dataclass(frozen=True)
class PhysicalFloorCheck:
    bytes_touched: int
    sustained_bw_bytes_per_s: float
    min_possible_us: float
    measured_us: float
    valid: bool
    reason: str
    sustained_bw_utilization_pct: float | None = None
    theoretical_bw_utilization_pct: float | None = None


@dataclass(frozen=True)
class RooflineMeasurement:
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
        return {**asdict(self), "sustained_bw_bytes_per_s": self.sustained_bw_bytes_per_s}


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def query_nvidia_smi_clocks(device_index: int = 0) -> GpuClockSnapshot:
    flags = ",".join(f"clocks_throttle_reasons.{r}" for r in _THROTTLE_REASONS)
    query = f"name,driver_version,{_SMI_NUMBERS},temperature.gpu,power.draw,{flags}"
    cmd = ["nvidia-smi", f"--id={device_index}", f"--query-gpu={query}"]
    cmd.append("--format=csv,noheader,nounits")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return GpuClockSnapshot(error=str(exc))
    parts = [p.strip() for p in proc.stdout.partition("\n")[0].split(",")]
    if proc.returncode != 0 or len(parts) < 8:
        said = (proc.stderr or proc.stdout).strip()
        return GpuClockSnapshot(error=said or f"exit {proc.returncode}")
    active = tuple(r for r, v in zip(_THROTTLE_REASONS, parts[8:]) if v.lower() == "active")
    numbers = [_number(p) for p in parts[2:8]]
    return GpuClockSnapshot(parts[0], parts[1], *numbers, active, bool(active), True)


def compute_bytes_touched(
    inputs: Sequence[tuple[Sequence[int], str]],
    outputs: Sequence[tuple[Sequence[int], str]],
    weights: Sequence[tuple[Sequence[int], str]] = (),
) -> int:
    """The bytes a kernel must read and write, from the shape and dtype of each tensor."""
    total = 0
    for shape, dtype in (*inputs, *weights, *outputs):
        name = dtype.strip().lower().removeprefix("torch.")
        size = next((size for size, names in _ITEM_BYTES.items() if name in names), None)
        if size is None:
            raise ValueError(f"Unsupported dtype for roofline byte accounting: {dtype!r}")
        total += math.ceil(math.prod(shape) * size)
    return total


def check_physical_floor(
    *,
    measured_us: float,
    bytes_touched: int,
    sustained_bw_bytes_per_s: float,
    theoretical_bw_bytes_per_s: float | None = None,
    tolerance_ratio: float = 1.0,
) -> PhysicalFloorCheck:
    """Refuse a latency faster than the memory bus could move the bytes the kernel must touch."""
    best_bw = float(sustained_bw_bytes_per_s)
    if theoretical_bw_bytes_per_s:
        cache_headroom = 1.25 if bytes_touched <= 160 * 1024 * 1024 else 1.05
        best_bw = max(best_bw, theoretical_bw_bytes_per_s * cache_headroom)
    min_us = bytes_touched / best_bw * 1e6
    below = measured_us < min_us * tolerance_ratio
    pct = bytes_touched / (measured_us * 1e-6) * 100.0
    return PhysicalFloorCheck(
        bytes_touched,
        sustained_bw_bytes_per_s,
        min_us,
        measured_us,
        not below,
        "below_physical_roofline_floor" if below else "ok",
        pct / sustained_bw_bytes_per_s,
        pct / theoretical_bw_bytes_per_s if theoretical_bw_bytes_per_s else None,
    )


def _median_gbps(step: Callable[[], float], moved: int, warmup: int, iters: int) -> float:
    """GB/s at the median of ``iters`` ``step`` calls (each returns its seconds) after ``warmup``."""
    seconds = sorted([step() for _ in range(warmup + iters)][warmup:])
    return moved / seconds[len(seconds) // 2] / 1e9


def _cuda_probe(device_index: int) -> dict[str, Any]:
    """1 GiB device copy and 512 MiB STREAM triad, timed by CUDA events."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("measure_roofline requires a CUDA-capable GPU.")
    dev = torch.device(f"cuda:{int(device_index)}")
    torch.cuda.set_device(dev)
    props = torch.cuda.get_device_properties(dev)
    src = torch.ones((1 << 30) // 4, device=dev)
    dst = torch.empty_like(src)
    half = src.numel() // 2
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def gbps(fn: Callable[[], Any], moved: int) -> float:
        def step() -> float:
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize(dev)
            return start.elapsed_time(end) * 1e-3

        return _median_gbps(step, moved, 5, 20)

    copy = gbps(lambda: dst.copy_(src), 2 * src.nbytes)
    triad = gbps(lambda: torch.add(src[:half], src[half:], alpha=3.0, out=dst[:half]), 3 * half * 4)
    torch.cuda.empty_cache()
    snap = query_nvidia_smi_clocks(device_index)
    throttled = "clock throttling detected during roofline probe"
    return {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "driver_version": snap.driver_version,
        "clock_snapshot": snap,
        "notes": throttled if snap.throttled else "dual-denominator live HBM calibration",
        "sustained_d2d_bw_gbps": copy,
        "sustained_stream_triad_gbps": triad,
        "d2d_bytes": 1 << 30,
        "stream_bytes": 1 << 29,
    }


def _metal_probe(quick: bool) -> dict[str, Any]:
    """128 MiB copy and 64 MiB STREAM triad in unified memory, synchronized by ``mx.eval``."""
    from actuator.kernels.mlx_backend import _require_mlx_metal

    mx = _require_mlx_metal()
    info = mx.device_info()
    name = str(info.get("device_name") or "Apple Silicon Metal")
    src = mx.ones(((1 << 27) // 4,))
    b = mx.ones(((1 << 26) // 4,))
    c = mx.full(b.shape, 2.0)
    mx.eval(src, b, c)

    def gbps(fn: Callable[[], Any], moved: int) -> float:
        def step() -> float:
            began = time.perf_counter()
            mx.eval(*[fn() for _ in range(4)])
            return (time.perf_counter() - began) / 4

        return _median_gbps(step, moved, *((2, 6) if quick else (3, 8)))

    return {
        "gpu_name": name,
        "compute_capability": str(info.get("architecture") or "metal"),
        "driver_version": "metal",
        "clock_snapshot": GpuClockSnapshot(name, "metal", available=True),
        "notes": "live synchronized Apple Silicon MLX unified-memory roofline",
        "mode": "live_mlx_metal",
        "sustained_d2d_bw_gbps": gbps(lambda: mx.add(src, 0.0), 2 * src.nbytes),
        "sustained_stream_triad_gbps": gbps(lambda: b + 3.0 * c, 3 * b.nbytes),
        "d2d_bytes": src.nbytes,
        "stream_bytes": b.nbytes,
    }


def measure_roofline(
    backend: str = "cuda_torch", device_index: int = 0, *, quick: bool = False
) -> RooflineMeasurement:
    """Live sustained memory bandwidth, the larger of a synchronized copy and a STREAM triad, beside
    the bus's published peak: CUDA HBM (lazy torch) or Apple Silicon unified memory (lazy MLX)."""
    metal = backend == "mlx_metal"
    found = _metal_probe(quick) if metal else _cuda_probe(device_index)
    rates = {k: round(v, 3) for k, v in found.items() if k.endswith("_gbps")}
    known = _APPLE_GBPS if metal else _PEAK_GBPS
    return RooflineMeasurement(
        device_index=device_index,
        theoretical_hbm_bw_gbps=next(
            (peak for part, peak in known if part in found["gpu_name"].lower()), None
        ),
        effective_sustained_bw_gbps=max(rates.values()),
        measured_at=datetime.now(UTC).isoformat(),
        **(found | rates),
    )
