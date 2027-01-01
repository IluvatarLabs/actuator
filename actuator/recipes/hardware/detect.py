"""This machine's GPUs and memory, read from the system's own tools (stdlib only, no torch)."""

from __future__ import annotations

import functools
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_GIB = 1024**3
MACHINES = {
    "cuda": "an NVIDIA GPU (cuda)",
    "mps": "an Apple Silicon Mac (mps)",
    "rocm": "an AMD GPU (rocm)",
    "xpu": "an Intel GPU (xpu)",
    "cpu": "the CPU (cpu)",
}
_METAL_READING = """\
import importlib.util
if importlib.util.find_spec("mlx") is not None:
    import mlx.core as mx
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    print(int(info["max_recommended_working_set_size"]))
else:
    import torch
    print(int(torch.mps.recommended_max_memory()))
"""
_PLACEMENT_READING = """\
import json
from transformers.integrations.accelerate import get_max_memory
memory = get_max_memory()
gpus = sum(int(free * 0.9) for device, free in memory.items() if isinstance(device, int))
print(json.dumps([gpus, memory.get("cpu", 0)]))
"""
_CGROUPS = (
    ("memory.max", "memory.current"),
    ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
)
_Card = tuple[str, float | None, tuple[int, int] | None]


def home() -> Path:
    declared = os.environ.get("ACTUATOR_HOME")
    return Path(declared).expanduser() if declared else Path.home() / "Actuator"


@dataclass(frozen=True)
class Machine:
    """``cuda``, ``mps`` or ``cpu``, and each visible card's memory and compute capability."""

    kind: str
    gpu_memory_gib: tuple[float, ...] = ()
    gpu_ids: tuple[str, ...] = ()
    card_memory_gib: tuple[float | None, ...] = ()
    card_compute_cap: tuple[tuple[int, int] | None, ...] = ()

    @property
    def compute_caps(self) -> tuple[tuple[int, int], ...]:
        return tuple(cap for cap in self.card_compute_cap if cap is not None)

    @property
    def has_unknown_compute_cap(self) -> bool:
        return self.kind == "cuda" and len(self.compute_caps) < max(
            len(self.gpu_ids), len(self.card_compute_cap), 1
        )


def _run(command: Sequence[str], timeout: float | None = 10, **options: Any) -> str | None:
    """What ``command`` prints, or ``None`` when it is missing, fails or hangs."""
    if shutil.which(command[0]) is None:
        return None
    try:
        return subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=timeout, **options
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _json(said: str | None) -> Any:
    """``said`` as JSON, or its last line when a tool printed something before it."""
    for text in (said or "", (said or "").strip().rpartition("\n")[2]):
        try:
            return json.loads(text)
        except ValueError:
            continue
    return None


def vram_limit_gib(declared: float | None = None) -> float | None:
    """The memory cap per GPU: the recipe's, else ``ACTUATOR_VRAM_LIMIT_GB``."""
    for raw in (declared, os.environ.get("ACTUATOR_VRAM_LIMIT_GB", "").strip() or None):
        try:
            limit = float(raw) if raw is not None and not isinstance(raw, bool) else 0.0
        except (TypeError, ValueError):
            continue
        if limit > 0.0 and math.isfinite(limit):
            return limit
    return None


def _windows_memory() -> tuple[int, int] | None:
    if os.name != "nt":
        return None
    import ctypes

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    status = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None or not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
    except (AttributeError, OSError):
        return None
    total = int(status.ullTotalPhys)
    avail = int(status.ullAvailPhys)
    return (total, avail) if total > 0 else None


def host_memory() -> int | None:
    if os.name == "nt":
        mem = _windows_memory()
        return mem[0] if mem is not None else None
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    return total if total > 0 else None


def mac_available_memory() -> int | None:
    """What macOS can hand out now: its free, inactive and speculative pages."""
    said = _run(["vm_stat"]) if sys.platform == "darwin" else None
    pages = dict(re.findall(r"^Pages (free|inactive|speculative):\s+(\d+)\.?$", said or "", re.M))
    if "free" not in pages:
        return None
    size = re.search(r"page size of (\d+) bytes", said or "")
    unit = int(size.group(1)) if size else os.sysconf("SC_PAGE_SIZE")
    return unit * sum(map(int, pages.values())) or None


@functools.cache
def _metal_working_set() -> int:
    said = _run([sys.executable, "-c", _METAL_READING], timeout=120)
    if said is None or not said.split()[-1:]:
        raise LookupError("Metal did not say how much memory it may use")
    return int(said.split()[-1])


def mac_room() -> int | None:
    """What this Mac's graphics may use now: Metal's working set, or less when memory is short."""
    try:
        whole = _metal_working_set()
    except (LookupError, ValueError):
        return None
    return min(whole, mac_available_memory() or whole)


def _whole_number(path: str) -> int | None:
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def host_free() -> int | None:
    """The host memory free now, within any container's own limit."""
    if sys.platform == "darwin":
        return mac_available_memory()
    if os.name == "nt":
        mem = _windows_memory()
        if mem is not None:
            return mem[1]
    readings: list[int] = []
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        found = re.search(r"^MemAvailable:\s+(\d+)", meminfo, re.M)
        readings += [int(found.group(1)) * 1024] if found else []
    except OSError:
        pass
    for limit_file, used_file in _CGROUPS:
        limit = _whole_number(f"/sys/fs/cgroup/{limit_file}")
        used = _whole_number(f"/sys/fs/cgroup/{used_file}")
        if limit is not None and used is not None and 0 < limit < 1 << 60:
            readings.append(max(0, limit - used))
    if not readings:
        try:
            import psutil

            readings.append(int(psutil.virtual_memory().available))
        except (ImportError, OSError, RuntimeError):
            return None
    return min(readings)


def spill_bound(sizes: Sequence[float]) -> float:
    """The largest model transformers loads onto these GPUs before it spills to host memory."""
    return max(sizes[0], 0.9 * sum(sizes))


def placement_memory(cards: Sequence[str]) -> tuple[int, int] | None:
    """The GPU and host bytes transformers would load a model into on ``cards`` right now."""
    if not cards:
        return None
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(cards)}
    said = _json(_run([sys.executable, "-c", _PLACEMENT_READING], timeout=None, env=env))
    return (int(said[0]), int(said[1])) if isinstance(said, list) else None


@functools.cache
def processor_bfloat16() -> bool:
    """Whether this processor computes bfloat16 in hardware (Intel AMX)."""
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return re.search(r"^flags\s*:.*\bamx_bf16\b", text, re.M) is not None


@functools.cache
def detect() -> Machine:
    """The machine this process runs on, read once."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        total = host_memory()
        return Machine("mps", (round(total / _GIB, 1),) if total else ())
    listed = None
    for columns in ("index,uuid,memory.total,compute_cap", "index,uuid,memory.total"):
        query = ["nvidia-smi", f"--query-gpu={columns}", "--format=csv,noheader,nounits"]
        listed = _run(query, timeout=60) if listed is None else listed
    if listed is None:
        return Machine("cpu")
    cards: list[_Card] = []
    for line in listed.splitlines():
        _, card, total, capability, *_ = [f.strip() for f in f"{line},,,".split(",")]
        gib = round(float(total) / 1024, 1) if total.replace(".", "", 1).isdigit() else None
        found = re.fullmatch(r"(\d+)\.(\d+)", capability)
        if card:
            cards.append((card, gib, (int(found[1]), int(found[2])) if found else None))
    visible = _visible(cards, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not visible:
        return Machine("cpu")
    cap = vram_limit_gib()
    sizes = tuple(gib if gib is None or cap is None else min(gib, cap) for _, gib, _ in visible)
    return Machine(
        "cuda",
        tuple(size for size in sizes if size is not None),
        tuple(card for card, _, _ in visible),
        sizes,
        tuple(capability for _, _, capability in visible),
    )


def _visible(cards: list[_Card], declared: str | None) -> list[_Card]:
    """``cards`` as PyTorch selects them from ``CUDA_VISIBLE_DEVICES``."""
    if declared is None:
        return list(cards)
    parts = declared.split(",")
    if declared.startswith("MIG-"):
        return [] if len(set(parts)) < len(parts) else [(card, None, None) for card in parts]
    chosen: list[int] = []
    for part in parts:
        if declared.startswith("GPU-"):
            matches = [i for i, (uuid, _, _) in enumerate(cards) if uuid.startswith(part)]
            index = matches[0] if part.startswith("GPU-") and len(matches) == 1 else -1
        else:
            number = re.match(r"[+-]?\d+", part.strip())
            index = int(number.group()) if number else -1
        if not 0 <= index < len(cards):
            break
        if index in chosen:
            return []
        chosen.append(index)
    return [cards[index] for index in chosen]


@functools.cache
def _has_gpu(kind: str) -> bool:
    if kind == "xpu":
        found = _json(_run(["xpu-smi", "discovery", "--json"]))
        return isinstance(found, dict) and bool(found.get("device_list"))
    listed = _json(_run(["amd-smi", "list", "--json"]))
    if isinstance(listed, list) and listed:
        return True
    found = _json(_run(["rocm-smi", "--showid", "--json"]))
    return isinstance(found, dict) and any(key.startswith("card") for key in found)


def other_gpu_accelerator() -> str | None:
    """``rocm`` or ``xpu`` when an AMD or Intel GPU is visible, else ``None``."""
    selectors = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    if all(os.environ.get(name) != "" for name in selectors) and _has_gpu("rocm"):
        return "rocm"
    return "xpu" if os.environ.get("ZE_AFFINITY_MASK") != "" and _has_gpu("xpu") else None


def cards(machine: Machine, gpus: int = 1, *, limit_gb: float | None = None) -> list[int | None]:
    """The bytes of each GPU a run trains on, under any cap; a Mac's are what its graphics may use."""
    if machine.kind == "mps" and machine == detect():
        return [mac_room()]
    cap = vram_limit_gib(limit_gb) or math.inf
    sizes = (machine.card_memory_gib or machine.gpu_memory_gib)[: max(gpus, 1)]
    return [None if size is None else int(min(size, cap) * _GIB) for size in sizes]
