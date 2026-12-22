"""Hardware detection, VRAM limits, and macOS unified-memory probing (pure stdlib, zero torch)."""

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
_WORDS = {
    "cuda": "an NVIDIA GPU (cuda)",
    "mps": "an Apple Silicon Mac (mps)",
    "cpu": "the CPU (cpu)",
}
_VM_STAT_PAGE_SIZE = re.compile(r"page size of (\d+) bytes")
_MAC_ROOM: list[int] = []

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


def home() -> Path:
    """Per-user Actuator folder: ``ACTUATOR_HOME`` when set, else ``~/Actuator``."""
    declared = os.environ.get("ACTUATOR_HOME")
    return Path(declared).expanduser() if declared else Path.home() / "Actuator"


@dataclass(frozen=True)
class GPU:
    """One visible NVIDIA GPU with UUID/MIG id, optional memory (GiB), and compute cap."""

    id: str
    memory_gib: float | None = None
    compute_cap: tuple[int, int] | None = None

    @property
    def compute_cap_sm(self) -> int | None:
        return None if self.compute_cap is None else self.compute_cap[0] * 10 + self.compute_cap[1]


@dataclass(frozen=True)
class Machine:
    """Detected device class (``cuda``, ``mps``, ``cpu``) and visible GPU metadata."""

    kind: str
    gpu_memory_gib: tuple[float, ...] = ()
    gpu_ids: tuple[str, ...] = ()
    card_memory_gib: tuple[float | None, ...] = ()
    card_compute_cap: tuple[tuple[int, int] | None, ...] = ()

    @property
    def compute_caps(self) -> tuple[tuple[int, int], ...]:
        return tuple(cap for cap in self.card_compute_cap if cap is not None)

    @property
    def compute_caps_sm(self) -> tuple[int, ...]:
        return tuple(major * 10 + minor for major, minor in self.compute_caps)

    @property
    def has_unknown_compute_cap(self) -> bool:
        if self.kind != "cuda":
            return False
        return (
            not self.card_compute_cap
            or (bool(self.gpu_ids) and len(self.card_compute_cap) < len(self.gpu_ids))
            or any(cap is None for cap in self.card_compute_cap)
        )

    @property
    def min_compute_cap_sm(self) -> int | None:
        caps = () if self.has_unknown_compute_cap else self.compute_caps_sm
        return min(caps) if caps else None

    @property
    def max_compute_cap_sm(self) -> int | None:
        caps = self.compute_caps_sm
        return max(caps) if caps else None

    @property
    def gpus(self) -> tuple[GPU, ...]:
        return tuple(
            GPU(
                id=self.gpu_ids[i],
                memory_gib=self.card_memory_gib[i] if i < len(self.card_memory_gib) else None,
                compute_cap=self.card_compute_cap[i] if i < len(self.card_compute_cap) else None,
            )
            for i in range(len(self.gpu_ids))
        )


def _positive_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if (val > 0.0 and math.isfinite(val)) else None


def vram_limit_gib(declared: float | None = None) -> float | None:
    """Resolve effective per-GPU VRAM cap in GiB from ``declared`` or ``ACTUATOR_VRAM_LIMIT_GB``."""
    val = _positive_finite_float(declared)
    if val is not None:
        return val
    raw = os.environ.get("ACTUATOR_VRAM_LIMIT_GB", "").strip()
    return _positive_finite_float(raw) if raw else None


def apply_vram_cap_gib(gib: float | None, limit_gib: float | None = None) -> float | None:
    """Cap ``gib`` by :func:`vram_limit_gib` when set."""
    if gib is None:
        return None
    cap = vram_limit_gib(limit_gib)
    return min(gib, cap) if cap is not None else gib


def host_memory() -> int | None:
    """Total physical host memory in bytes, or ``None`` when POSIX sysconf keys are absent."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):
        return None
    return total if total > 0 else None


def _parse_vm_stat_available(output: str) -> int | None:
    """Parse live available macOS memory in bytes from ``vm_stat`` output."""
    match = _VM_STAT_PAGE_SIZE.search(output)
    if match is not None:
        page_size = int(match.group(1))
    else:
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError):
            return None
    if page_size <= 0:
        return None
    counts: dict[str, int] = {}
    for line in output.splitlines():
        if ":" in line:
            key, raw_val = line.split(":", 1)
            cleaned = raw_val.strip().rstrip(".")
            if cleaned.isdigit():
                counts[key.strip()] = int(cleaned)
    if "Pages free" not in counts:
        return None
    total = (
        counts["Pages free"] + counts.get("Pages inactive", 0) + counts.get("Pages speculative", 0)
    ) * page_size
    return total if total > 0 else None


def mac_available_memory() -> int | None:
    """Live available macOS memory in bytes via ``vm_stat`` (never cached)."""
    if sys.platform != "darwin":
        return None
    try:
        done = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return _parse_vm_stat_available(done.stdout)


def mac_room() -> int | None:
    """Usable Apple Silicon graphics memory in bytes: min(Metal working set, live vm_stat RAM)."""
    if not _MAC_ROOM:
        try:
            done = subprocess.run(
                [sys.executable, "-c", _METAL_READING],
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            _MAC_ROOM.append(int(done.stdout.split()[-1]))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None
    avail = mac_available_memory()
    return min(_MAC_ROOM[0], avail) if avail is not None else _MAC_ROOM[0]


def spill_bound(sizes: Sequence[float]) -> float:
    """Max model load held on GPUs before spilling to host RAM: max(first GPU, 90% of all GPUs)."""
    return max(sizes[0], 0.9 * sum(sizes))


def placement_memory(cards: Sequence[str]) -> tuple[int, int] | None:
    """Query transformers' ``get_max_memory()`` for ``cards`` in a clean subprocess (in bytes)."""
    if not cards:
        return None
    try:
        done = subprocess.run(
            [sys.executable, "-c", _PLACEMENT_READING],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(cards)},
        )
        gpus, host = json.loads(done.stdout.splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, IndexError):
        return None
    return int(gpus), int(host)


@functools.cache
def processor_bfloat16() -> bool:
    """True on Linux CPUs exposing Intel AMX ``amx_bf16`` in ``/proc/cpuinfo``."""
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name.strip() == "flags":
            return "amx_bf16" in value.split()
    return False


def _parse_compute_cap(raw: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"(\d+)\.(\d+)", raw.strip())
    return (int(match.group(1)), int(match.group(2))) if match is not None else None


@functools.cache
def detect() -> Machine:
    """Detect device class, GPU memory, and CUDA compute capability once per process."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        total = host_memory()
        return Machine("mps", (round(total / _GIB, 1),) if total else ())
    listed: str | None = None
    for columns in ("index,uuid,memory.total,compute_cap", "index,uuid,memory.total"):
        try:
            listed = subprocess.run(
                ["nvidia-smi", f"--query-gpu={columns}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            ).stdout
            break
        except subprocess.CalledProcessError:
            if columns == "index,uuid,memory.total":
                return Machine("cpu")
        except (OSError, subprocess.SubprocessError):
            return Machine("cpu")
    if listed is None:
        return Machine("cpu")
    cards: list[tuple[str, float | None, tuple[int, int] | None]] = []
    for line in listed.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3:
            gib = (
                round(float(fields[2]) / 1024, 1)
                if fields[2].replace(".", "", 1).isdigit()
                else None
            )
            cards.append(
                (fields[1], gib, _parse_compute_cap(fields[3]) if len(fields) >= 4 else None)
            )
    visible = _visible(cards, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not visible:
        return Machine("cpu")
    env_cap = vram_limit_gib()
    capped = [
        (card, min(gib, env_cap) if (gib is not None and env_cap is not None) else gib, cap)
        for card, gib, cap in visible
    ]
    return Machine(
        "cuda",
        tuple(gib for _, gib, _ in capped if gib is not None),
        tuple(card for card, _, _ in capped),
        tuple(gib for _, gib, _ in capped),
        tuple(cap for _, _, cap in capped),
    )


def _run_json_cmd(cmd: Sequence[str]) -> Any:
    if not shutil.which(cmd[0]):
        return None
    try:
        return json.loads(
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10).stdout
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


@functools.cache
def _probe_other_gpu(kind: str) -> bool:
    """Check for AMD ROCm or Intel XPU accelerators via vendor CLI tools without torch."""
    if kind == "rocm":
        data = _run_json_cmd(["amd-smi", "list", "--json"])
        if isinstance(data, list) and data:
            return True
        data = _run_json_cmd(["rocm-smi", "--showid", "--json"])
        return isinstance(data, dict) and any(k.startswith("card") for k in data)
    if kind == "xpu":
        data = _run_json_cmd(["xpu-smi", "discovery", "--json"])
        return isinstance(data, dict) and bool(data.get("device_list"))
    return False


def other_gpu_accelerator() -> str | None:
    """Visible non-NVIDIA, non-Apple GPU accelerator (``'rocm'`` or ``'xpu'``), or ``None``."""
    rocm_hidden = any(
        os.environ.get(var) == ""
        for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    )
    if not rocm_hidden and _probe_other_gpu("rocm"):
        return "rocm"
    return "xpu" if (os.environ.get("ZE_AFFINITY_MASK") != "" and _probe_other_gpu("xpu")) else None


def _visible(
    cards: list[tuple[str, float | None, tuple[int, int] | None]], declared: str | None
) -> list[tuple[str, float | None, tuple[int, int] | None]]:
    """Filter ``cards`` by ``CUDA_VISIBLE_DEVICES`` following PyTorch's selection rules."""
    if declared is None:
        return list(cards)
    if declared.startswith("MIG-"):
        ids = declared.split(",")
        return [] if len(set(ids)) < len(ids) else [(card, None, None) for card in ids]
    chosen: list[int] = []
    for part in declared.split(","):
        if declared.startswith("GPU-"):
            matches = [i for i, (uuid, _, _) in enumerate(cards) if uuid.startswith(part)]
            index = matches[0] if part.startswith("GPU-") and len(matches) == 1 else -1
        else:
            number = re.match(r"[+-]?\d+", part.strip())
            index = int(number.group()) if number else -1
        if index < 0 or index >= len(cards):
            break
        if index in chosen:
            return []
        chosen.append(index)
    return [cards[index] for index in chosen]


def training_cards(
    machine: Machine, processes: int, *, vram_limit_gb: float | None = None
) -> list[float | None]:
    """Memory (GiB) of the first ``processes`` training cards, capped by ``vram_limit_gb``."""
    cards = list(machine.card_memory_gib or machine.gpu_memory_gib)
    cap = vram_limit_gib(vram_limit_gb)
    if cap is not None:
        cards = [min(c, cap) if c is not None else None for c in cards]
    return cards[: max(processes, 1)]
