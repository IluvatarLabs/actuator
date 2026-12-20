"""This machine's hardware, and the choices that follow from it: which listed models fit
(:func:`fits`), the default model, whether vLLM's copy of the model fits beside training, and
whether a ``--gpus N`` launch holds the whole model on each GPU. :func:`home` is the per-user
folder the CLI and the app share.

One library answer for every surface: ``actuator train`` and the Job API's model list both call
:func:`detect` and :func:`default_model`, so the device class and the default are decided here
and nowhere else (everything the app does exists in CLI or library form).

Stdlib at import, and no torch at all: the device class is read the way the vendors' own tools
report it. An NVIDIA machine is one where a GPU ``nvidia-smi --query-gpu=index,uuid,memory.total
--format=csv,noheader,nounits`` lists (the driver's own query; ``cli/launch.py`` reads the same
columns) is visible to the run: ``CUDA_VISIBLE_DEVICES`` is read by torch's own rule, which the run
trains by (torch 2.13.0 ``torch/cuda/__init__.py:860-929`` and ``:1032-1060``; restated here because
this tier has no torch), so an empty value means no CUDA device and a list counts only those cards.
An Apple Silicon Mac is ``platform``'s Darwin on arm64, its GPU memory the machine's unified memory
(``os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")``, which equals ``sysctl
hw.memsize``); anything else trains on the CPU. The one reading only torch can make, what the
measurements' placement may fill, is asked in a process of its own (:func:`placement_memory`).

The memory facts are the estimate's own (:mod:`actuator.recipes.memory`, imported inside the
functions that use it): each GPU's share of the training of the recipe being written
(``memory.share``, the one figure the launcher reads too), the measurements' whole load, and the
parameter count of its model.
"""

from __future__ import annotations

import functools
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

__all__ = [
    "Fit",
    "GPU",
    "Machine",
    "colocated_share",
    "cuda_only_recipe_refusal",
    "default_model",
    "detect",
    "fits",
    "hardware_recipe_refusal",
    "home",
    "host_memory",
    "judge",
    "mac_room",
    "other_gpu_accelerator",
    "placement_memory",
    "recipe_hardware_requirement",
    "training_cards",
    "vllm_4bit_unavailable",
    "vllm_fits",
    "vllm_harness_fits",
]

_GIB = 1024**3
_WORDS = {
    "cuda": "an NVIDIA GPU (cuda)",
    "mps": "an Apple Silicon Mac (mps)",
    "cpu": "the CPU (cpu)",
}

TRL_VLLM_SHARE = 0.3
"""TRL 1.14.2's ``GRPOConfig.vllm_gpu_memory_utilization`` default (``grpo_config.py:651-652``):
the share of the training GPU its colocated vLLM engine takes. That engine loads its own copy of
the weights by name (``trl/generation/vllm_generation.py:347-361``), 4-bit when the policy is."""
UNSLOTH_VLLM_SHARE = 0.5
"""Unsloth's ``FastLanguageModel.from_pretrained(gpu_memory_utilization=0.5)`` default:
the share its vLLM engine, holding the weights the policy
trains on, takes on the unsloth engine (``adapters/trl/unsloth.py`` passes
``trainer_args.vllm_gpu_memory_utilization`` in its place when set)."""
SERVER_VLLM_SHARE = 0.80
"""Default GPU memory share ``cli/launch._vllm_server`` passes to vLLM via
``--gpu-memory-utilization`` (leaving headroom below vLLM's 0.90 default for NCCL weight
updates on dedicated rollout GPUs; ``trainer_args.vllm_gpu_memory_utilization`` overrides it
when set)."""


def home() -> Path:
    """The per-user folder Actuator keeps its runs in, the one the CLI and the app share:
    ``ACTUATOR_HOME`` when set, else ``~/Actuator``."""
    declared = os.environ.get("ACTUATOR_HOME")
    return Path(declared).expanduser() if declared else Path.home() / "Actuator"


@dataclass(frozen=True)
class GPU:
    """One visible NVIDIA GPU: its driver UUID (or MIG id), total memory in GiB when reported,
    and CUDA compute capability ``(major, minor)`` when reported (e.g. ``(8, 6)`` for SM 86,
    ``(12, 0)`` for SM 120)."""

    id: str
    memory_gib: float | None = None
    compute_cap: tuple[int, int] | None = None

    @property
    def compute_cap_sm(self) -> int | None:
        """Integer SM version (``major * 10 + minor``, e.g. ``86`` or ``120``), or ``None``."""
        if self.compute_cap is None:
            return None
        return self.compute_cap[0] * 10 + self.compute_cap[1]


@dataclass(frozen=True)
class Machine:
    """``kind``: ``cuda``, ``mps`` or ``cpu``. ``gpu_memory_gib``: each visible NVIDIA GPU's total
    memory where the driver reports it, or an Apple Silicon Mac's unified memory; empty where
    neither is known. ``gpu_ids``: each visible NVIDIA GPU's id, in ``CUDA_VISIBLE_DEVICES``' order
    (its ``GPU-`` UUID from nvidia-smi; a ``MIG-`` entry's own id), the first being the card a
    one-process run is pinned to (``cli/launch.pin_one_card``). ``card_memory_gib``: parallel to
    ``gpu_ids``, ``None`` where the driver does not report the card's memory (a MIG slice, an
    ``[N/A]`` board). ``card_compute_cap``: parallel to ``gpu_ids``, each card's ``(major, minor)``
    compute capability or ``None`` when unreported. On Apple Silicon and the CPU these card tuples
    are empty."""

    kind: str
    gpu_memory_gib: tuple[float, ...] = ()
    gpu_ids: tuple[str, ...] = ()
    card_memory_gib: tuple[float | None, ...] = ()
    card_compute_cap: tuple[tuple[int, int] | None, ...] = ()

    @property
    def compute_caps(self) -> tuple[tuple[int, int], ...]:
        """Reported ``(major, minor)`` compute capabilities across visible CUDA GPUs."""
        return tuple(cap for cap in self.card_compute_cap if cap is not None)

    @property
    def compute_caps_sm(self) -> tuple[int, ...]:
        """Reported integer SM versions (``major * 10 + minor``) across visible CUDA GPUs."""
        return tuple(major * 10 + minor for major, minor in self.compute_caps)

    @property
    def has_unknown_compute_cap(self) -> bool:
        """True on a CUDA machine when any visible GPU's compute capability was not reported."""
        if self.kind != "cuda":
            return False
        if not self.card_compute_cap:
            return True
        if self.gpu_ids and len(self.card_compute_cap) < len(self.gpu_ids):
            return True
        return any(cap is None for cap in self.card_compute_cap)

    @property
    def min_compute_cap_sm(self) -> int | None:
        """Lowest SM version across ALL visible CUDA GPUs, or ``None`` if any visible GPU's
        compute capability is unknown (never silently drops unknown cards)."""
        if self.has_unknown_compute_cap:
            return None
        caps = self.compute_caps_sm
        return min(caps) if caps else None

    @property
    def max_compute_cap_sm(self) -> int | None:
        """Highest reported SM version across visible CUDA GPUs, or ``None`` if unknown."""
        caps = self.compute_caps_sm
        return max(caps) if caps else None

    @property
    def gpus(self) -> tuple[GPU, ...]:
        """Structured per-GPU view parallel to ``gpu_ids``."""
        count = len(self.gpu_ids)
        return tuple(
            GPU(
                id=self.gpu_ids[i],
                memory_gib=self.card_memory_gib[i] if i < len(self.card_memory_gib) else None,
                compute_cap=self.card_compute_cap[i] if i < len(self.card_compute_cap) else None,
            )
            for i in range(count)
        )


def vram_limit_gib(declared: float | None = None) -> float | None:
    """Resolve effective per-GPU VRAM cap in GiB from ``declared`` or ``ACTUATOR_VRAM_LIMIT_GB``."""
    if declared is not None and not isinstance(declared, bool):
        try:
            val = float(declared)
            if val > 0.0 and val == val and val != float("inf"):
                return val
        except (TypeError, ValueError):
            pass
    raw = os.environ.get("ACTUATOR_VRAM_LIMIT_GB", "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0.0 and val == val and val != float("inf"):
                return val
        except ValueError:
            pass
    return None


def apply_vram_cap_gib(gib: float | None, limit_gib: float | None = None) -> float | None:
    """Cap ``gib`` by :func:`vram_limit_gib` when set."""
    if gib is None:
        return None
    cap = vram_limit_gib(limit_gib)
    return min(gib, cap) if cap is not None else gib


def host_memory() -> int | None:
    """This computer's memory in bytes, ``os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")``
    (an Apple Silicon Mac's unified memory, as ``sysctl hw.memsize`` reports it); ``None`` where
    the POSIX names are absent. It is an Apple Silicon Mac's GPU memory (:func:`detect`) and the
    bound of ``cli/launch._refuse_whole_loads``' check that a model held whole in this computer's
    memory (an FSDP2 launch's load, a templated spill) fits it at all. The measurements' bound is
    another reading, :func:`placement_memory`'s."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):  # the names are POSIX's; absent, the memory is unknown
        return None
    return total if total > 0 else None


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
_MAC_ROOM: list[int] = []


def mac_room() -> int | None:
    """The memory, in bytes, an Apple Silicon Mac lets its graphics work in: Metal's recommended
    working set (``recommendedMaxWorkingSetSize``, about three quarters of the unified memory),
    which mlx-lm's training sets as its wired limit (mlx-lm 0.32.2 ``tuner/trainer.py:231``,
    ``utils.py:74-83``) and PyTorch reads as ``torch.mps.recommended_max_memory``; past it the Mac
    pages memory out and training crawls (mlx-lm warns at 90% of it, ``generate.py:254-263``). The
    room a plan is judged against on a Mac (``cli/launch._check_fit``, :func:`_mps_fit`). Read in a
    process of its own (``recipes/`` imports neither library), of mlx where the engine installed
    it, else of torch, and kept once read; ``None`` where neither is here."""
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
    return _MAC_ROOM[0]


_PLACEMENT_READING = """\
import json
from transformers.integrations.accelerate import get_max_memory
memory = get_max_memory()
gpus = sum(int(free * 0.9) for device, free in memory.items() if isinstance(device, int))
print(json.dumps([gpus, memory.get("cpu", 0)]))
"""


def spill_bound(sizes: Sequence[float]) -> float:
    """The most the measurement holds on the GPUs before part of the model waits in this computer's
    memory, in the units of ``sizes`` (each GPU's memory): ``adapters/trl/measure._load`` first
    loads the whole model onto the first GPU with no working room (``.to(device)``), and only one
    that does not fit there is placed by ``_spread`` across the GPUs with a tenth of each kept free
    (its ``max_memory``). So the first GPU, or 90% of all of them, whichever is more:
    on one GPU, the card. The one rule the launch's spill line and its host check, ``train``'s
    4-bit step and :func:`fits` all read."""
    return max(sizes[0], 0.9 * sum(sizes))


def placement_memory(cards: Sequence[str]) -> tuple[int, int] | None:
    """What the measurements' placement may fill, in bytes: the free memory of ``cards`` (GPU ids,
    as :class:`Machine` lists them) together, and the part of this computer's memory it may use.
    The measurements place the model by transformers' own ``device_map="auto"`` with the
    ``max_memory`` ``adapters/trl/measure._spread`` gives it, and this is that
    rule's own reading, asked of the library function it calls: transformers 5.15.1
    ``integrations/accelerate.get_max_memory`` (``:200-235``), each GPU's free memory (accelerate
    1.14.0 ``utils/modeling.py:815-818``) less the tenth ``_spread`` keeps free as working room on
    every GPU (transformers' own one-GPU rule, ``get_balanced_memory``, ``:281-292``), and 90% of
    this computer's available memory (``:826``; transformers ``:232-233``). The room the map keeps
    for its largest layer on its main devices (``infer_auto_device_map``, ``:719-724``) is not taken
    off here, so a model within that margin of the bound is refused by the measurement after the
    download, not here. Asked in a process of its own that sees only ``cards``: the call
    starts CUDA on every GPU it sees (``modeling.py:817``), and a CUDA context in this process
    would hold memory on those GPUs while the run trains (accelerate reads the GPUs through
    ``nvidia-smi`` so as not to start CUDA, ``accelerate/utils/environment.py:166-168``). ``None``
    where it cannot be read: no card given, torch or transformers absent, or that process
    failing."""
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
    """Whether PyTorch computes bfloat16 fast on this computer's processor: one with Intel AMX's
    bfloat16 instructions (``amx_bf16`` among ``/proc/cpuinfo``'s flags). There a default LoRA
    run already worked in the checkpoint's bfloat16 and trained no slower than in float32 (15
    steps in 69 s against 95 s in one pair of runs and 46 s against 48 s in another, on a shared
    machine: Qwen3-0.6B, 16 cores of a 56-core Xeon, torch 2.13.0) at half the weight memory, so
    ``schema.run_dtype`` leaves such a run as it was. ``False`` on every other processor, and
    where the flags cannot be read (macOS, Windows): float32 works on all of them, and bfloat16
    measured 9 times slower on a Ryzen 9 5900XT and 15 times on an Apple M5 Pro, which has ARM's
    BF16 instructions."""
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
    """Parse ``nvidia-smi``'s ``compute_cap`` field (for example ``8.6`` -> ``(8, 6)``,
    ``12.0`` -> ``(12, 0)``); return ``None`` for ``[N/A]`` or malformed values."""
    text = raw.strip()
    match = re.fullmatch(r"(\d+)\.(\d+)", text)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


@functools.cache
def detect() -> Machine:
    """This machine's device class, GPU memory, and CUDA compute capability (read once per process)."""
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
            continue
        except (OSError, subprocess.SubprocessError):  # no NVIDIA driver here, or it did not answer
            return Machine("cpu")
    if listed is None:
        return Machine("cpu")
    cards: list[tuple[str, float | None, tuple[int, int] | None]] = []
    for line in listed.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3:
            # A card whose total memory the driver reports as [N/A] (unified-memory boards) is a
            # GPU of unknown memory. Older drivers or 3-column outputs leave compute_cap as None.
            mib = fields[2]
            gib = round(float(mib) / 1024, 1) if mib.replace(".", "", 1).isdigit() else None
            cap = _parse_compute_cap(fields[3]) if len(fields) >= 4 else None
            cards.append((fields[1], gib, cap))
    visible = _visible(cards, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not visible:
        return Machine("cpu")
    env_cap = vram_limit_gib()
    capped = [
        (card, (min(gib, env_cap) if (gib is not None and env_cap is not None) else gib), cap)
        for card, gib, cap in visible
    ]
    return Machine(
        "cuda",
        tuple(gib for _, gib, _ in capped if gib is not None),
        tuple(card for card, _, _ in capped),
        tuple(gib for _, gib, _ in capped),
        tuple(cap for _, _, cap in capped),
    )


@functools.cache
def _probe_other_gpu(kind: str) -> bool:
    """Ask AMD ROCm (``amd-smi`` / ``rocm-smi``) or Intel XPU (``xpu-smi``) whether a compute
    GPU/APU is present, stdlib-only and without importing torch."""
    if kind == "rocm":
        if shutil.which("amd-smi"):
            try:
                out = subprocess.run(
                    ["amd-smi", "list", "--json"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                ).stdout
                data = json.loads(out)
                return isinstance(data, list) and len(data) > 0
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
        if shutil.which("rocm-smi"):
            try:
                out = subprocess.run(
                    ["rocm-smi", "--showid", "--json"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                ).stdout
                data = json.loads(out)
                return isinstance(data, dict) and any(k.startswith("card") for k in data)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
        return False
    if kind == "xpu" and shutil.which("xpu-smi"):
        try:
            out = subprocess.run(
                ["xpu-smi", "discovery", "--json"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout
            data = json.loads(out)
            return isinstance(data, dict) and bool(data.get("device_list"))
        except (OSError, subprocess.SubprocessError, ValueError):
            return False
    return False


def other_gpu_accelerator() -> str | None:
    """Non-NVIDIA, non-Apple GPU/APU compute accelerator visible to this process (``"rocm"`` or
    ``"xpu"``), or ``None``. Used so the CPU-only training warning does not falsely flag AMD ROCm
    or Intel XPU GPUs/APUs without changing :func:`detect`'s CUDA/MPS contract."""
    rocm_hidden = any(
        os.environ.get(var) == ""
        for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    )
    if not rocm_hidden and _probe_other_gpu("rocm"):
        return "rocm"
    if os.environ.get("ZE_AFFINITY_MASK") != "" and _probe_other_gpu("xpu"):
        return "xpu"
    return None


def _visible(
    cards: list[tuple[str, float | None, tuple[int, int] | None]], declared: str | None
) -> list[tuple[str, float | None, tuple[int, int] | None]]:
    """``(id, memory, compute_cap)`` of each card ``CUDA_VISIBLE_DEVICES`` leaves the run, by
    torch's rule: unset, every card; ``GPU-``/``MIG-`` ids matched by a unique UUID prefix (a MIG
    slice's memory and compute capability are unknown here); otherwise each entry's leading integer
    is an ordinal; an empty, negative, unmatched or out-of-range entry ends the list, and a
    repeated one leaves no device."""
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


def _listed() -> list[dict[str, Any]]:
    """``actuator/ui/models.json``'s entries (``id``, a pinned ``revision``, ``parameters``, the
    ``hardware`` classes each is offered on), the list the web app shows."""
    text = resources.files("actuator.ui").joinpath("models.json").read_text()
    return list(json.loads(text).get("models", ()))


def default_model(
    machine: Machine,
    document: Mapping[str, Any] | None = None,
    *,
    processes: int = 1,
    strict_eval: bool = False,
    plain: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """``(the models.json entry, why)``: the model ``train`` trains when no ``--model`` is given,
    and the one the web app preselects: the largest listed model that can train the examples
    (:func:`_trains`) whose fit (:func:`fits`) is ``fits`` by a whole figure, an estimate with
    its activations; never one whose fit rests on the floor alone, which stays listed with its
    fit for the user to choose. ``document`` is the recipe being written (its ``model`` is
    replaced by each candidate; its ``transform.kind`` says what the model must train as);
    ``None`` is LoRA SFT at ``train``'s defaults on text examples, the web app's train job (rows
    with images name their model: ``train`` refuses them without one). ``processes``: how many
    the run trains in (``train --gpus``; the server's train job, 1). ``strict_eval``: when True,
    also require a standalone 16-bit full-precision reload to fit (``--eval strict``); by
    default (False) evaluation runs in-process in loaded precision with zero extra VRAM.
    ``plain``: ``why`` in words for a person using the app (no flag, no ``owner/repo@revision``),
    else the command line's. Never raises: the entry is ``None`` only when the list names no
    model for this machine's class that can train the examples, and the reason then says so. On
    the CPU, and where none fits or none could be checked, the smallest such model, with the
    reason."""
    words = _WORDS[machine.kind]
    kind = ((document or {}).get("transform") or {}).get("kind")
    judged = [
        (row, whole)
        for row, whole in _fits(machine, document, processes, strict_eval=strict_eval)
        if _trains(row, kind)
    ]
    listed = [row for row, _whole in judged]
    here = {"mps": "this Mac", "cuda": "this computer's graphics card", "cpu": "this computer"}[
        machine.kind
    ]
    if not listed:
        return None, (
            "Actuator lists no model for this computer that can train these examples; choose one."
            if plain
            else f"Actuator lists no model for {words} that can train these examples; choose one "
            f"(--model owner/repo@revision, a Hugging Face model, pinned, or a local model "
            f"directory)"
        )
    entries = {entry["id"]: entry for entry in _candidates(machine)}
    smallest = entries[listed[-1]["id"]]
    other = "--model owner/repo@revision trains another"
    if machine.kind == "cpu":
        return smallest, (
            "The smallest model Actuator lists, since this computer trains on its processor."
            if plain
            else f"the smallest of the models Actuator lists for {words}; {other}"
        )
    for index, (row, whole) in enumerate(judged):
        if row["fit"] == "fits" and whole:
            if plain:
                return entries[row["id"]], (
                    f"The largest model Actuator lists whose training, by the memory estimate, "
                    f"fits {here} (about {row['peak_gib']:g} GiB)."
                )
            # Larger ones that fit on the floor alone, said, since the list shows them as fitting.
            floor = [r["id"] for r, w in judged[:index] if r["fit"] == "fits" and not w]
            passed = (
                f" ({', '.join(floor)}, larger, {'is' if len(floor) == 1 else 'are'} estimated "
                f"only before {'its' if len(floor) == 1 else 'their'} activations, so not chosen)"
                if floor else ""
            )
            return entries[row["id"]], (
                f"the largest of the models Actuator lists for {words} whose "
                f"{row['reason']}{passed}; {other}"
            )
    # What Low Memory makes fit, said only where true: a larger listed model (``listed`` runs
    # from the largest), or only this smallest one.
    larger_low = any(row["fit"] == "fits_low_memory" for row in listed[:-1])
    this_low = listed[-1]["fit"] == "fits_low_memory"
    if plain:
        return smallest, (
            f"The smallest model Actuator lists, since none is known to fit {here}"
            + (
                " (a larger one fits with Low Memory)."
                if larger_low
                else " (it fits with Low Memory)."
                if this_low
                else "."
            )
        )
    reasons = {row["reason"] for row in listed}
    said = (
        next(iter(reasons))
        if len(reasons) == 1
        else "; ".join(f"{row['id']}: {row['reason']}" for row in listed)
    )
    low = (
        "; --low-memory makes a larger one fit"
        if larger_low
        else "; --low-memory makes it fit"
        if this_low
        else ""
    )
    return smallest, (
        f"the smallest of the models Actuator lists for {words}: none is known to fit "
        f"({said}){low}; {other}"
    )


def _trains(row: Mapping[str, Any], kind: str | None) -> bool:
    """Whether the listed model of ``row`` can train examples by ``kind`` (``None``: SFT), as the
    run's own check before anything is spent asks it (``adapters/trl/appliance``,
    ``_refuse_quantized_base``): transformers' class for that kind takes the model's
    configuration (``adapters.loading.trains``). A vision-language model with no text-only class
    (``Qwen/Qwen2.5-VL-7B-Instruct``) cannot train text examples. Taken to train where that
    cannot be asked (its configuration not readable here, or transformers not installed): the
    run's own check reads it before anything is spent, and refuses it then."""
    from actuator.recipes import memory

    try:
        config = memory.read_config(_spec(row))
    except memory.Unavailable:
        return True
    from actuator.adapters.loading import trains

    return trains(config, kind) is not False


def fits(
    machine: Machine,
    document: Mapping[str, Any] | None = None,
    *,
    processes: int = 1,
    strict_eval: bool = False,
) -> list[dict[str, Any]]:
    """Every model ``actuator/ui/models.json`` lists for this machine's class, largest first,
    each ``{id, revision, fit, peak_gib, reason, downloaded}``: ``fit`` is ``fits``,
    ``fits_low_memory`` (only with ``--low-memory``'s levers), ``too_big`` or ``not_checked``,
    ``peak_gib`` the peak compared with one GPU, ``reason`` why, and ``downloaded`` whether that
    row's pinned revision's weight files are all in the Hugging Face cache.

    - ``cuda``: gates on each GPU's share of training + in-process fast-eval VRAM by default
      (``strict_eval=False``), so 7B/8B QLoRA fits comfortably on 8-16 GiB consumer GPUs.
      When ``strict_eval=True`` (``--eval strict``), also checks that a standalone 16-bit
      full-precision evaluation reload fits within :func:`spill_bound`.
    - ``mps``: the plan's unified-memory estimate against the Mac's memory, by :func:`judge`,
      the run's own check's rule (:func:`_mps_fit`).
    - ``cpu``: ``not_checked``: training on the CPU is slow, and its memory is not estimated.
    """
    return [row for row, _whole in _fits(machine, document, processes, strict_eval=strict_eval)]


@dataclass(frozen=True)
class Fit:
    """:func:`judge`'s answer: ``fit`` (``fits``, ``fits_low_memory``, ``too_big`` or
    ``not_checked``), ``here`` what each GPU (or the Mac) holds of the plan as written, and
    ``low`` the same under ``--low-memory``'s levers (``None`` where they change nothing), each a
    ``memory.Share``."""

    fit: str
    here: Any
    low: Any | None


def judge(
    config: Mapping[str, Any],
    s: Any,
    card: int,
    room: int,
    processes: int = 1,
    *,
    offload: bool = False,
) -> Fit:
    """The one memory rule a plan is judged by, here and before it starts
    (``cli/launch._check_fit``, the run's own check, which the plan preview asks): the
    estimate's share of each of ``processes`` GPUs whose smallest holds ``card`` bytes
    (``memory.share``), against ``room`` (the card, less a colocated vLLM's share; on a Mac its
    unified memory). ``fits`` where the share at the plan's batch is within it; ``not_checked``
    where the estimate counts no activations for the model and the least any batch needs
    (``Share.floor``) is within it, so whether the batch fits is found when training starts;
    otherwise ``fits_low_memory`` where ``--low-memory``'s levers bring a whole figure within it,
    else ``too_big``. ``s`` is the plan's ``memory.Settings`` as loaded (``memory.as_loaded``)."""
    from actuator.recipes import memory

    here = memory.share(memory.estimate(config, s), processes, card, offload=offload)
    low = (
        memory.share(
            memory.estimate(config, memory.low_memory(s)), processes, card, offload=offload
        )
        if memory.low_keys(s)
        else None
    )
    if here.need is not None and here.need <= room:
        fit = "fits"
    elif here.need is None and here.floor <= room:
        fit = "not_checked"
    elif low is not None and low.need is not None and low.need <= room:
        fit = "fits_low_memory"
    else:
        fit = "too_big"
    return Fit(fit, here, low)


def _spec(entry: Mapping[str, Any]) -> str:
    """The model an entry names, as the Hub reads it: ``id@revision``, or ``id`` without one."""
    return f"{entry['id']}@{entry['revision']}" if entry.get("revision") else str(entry["id"])


def _fits(
    machine: Machine,
    document: Mapping[str, Any] | None,
    processes: int,
    *,
    strict_eval: bool = False,
) -> list[tuple[dict[str, Any], bool]]:
    """:func:`fits`' rows, each with whether its figure is whole, an estimate with its activation
    term; ``False`` for one that rests on the floor alone or was not checked
    (:func:`default_model`'s rule)."""
    candidates = _candidates(machine)
    if machine.kind == "cpu":
        return [
            (_row(e, "not_checked", None, "training on the CPU, whose memory is not estimated"),
             False)
            for e in candidates
        ]
    if machine.kind == "cuda":
        cards = training_cards(machine, processes)
        memory_gib = None if not cards or None in cards else min(cards)
    else:
        memory_gib = min(machine.gpu_memory_gib, default=None)
    if memory_gib is None:
        return [
            (_row(e, "not_checked", None, "this machine did not report its GPU memory"), False)
            for e in candidates
        ]
    if machine.kind == "mps":
        # This Mac is judged against what Metal lets its graphics use; a Mac described to this
        # function (a test, another computer) against the memory described.
        graphics = mac_room() if machine == detect() else int(memory_gib * _GIB)
        return [_mps_fit(e, document, memory_gib, graphics) for e in candidates]
    return _cuda_fits(
        candidates,
        document,
        [c for c in cards if c is not None],
        processes,
        strict_eval=strict_eval,
    )


def _candidates(machine: Machine) -> list[dict[str, Any]]:
    """The models.json entries for this machine's class, largest first."""
    return sorted(
        (entry for entry in _listed() if machine.kind in entry.get("hardware", ())),
        key=lambda entry: entry.get("parameters", 0),
        reverse=True,
    )


def _row(entry: Mapping[str, Any], fit: str, peak: float | None, reason: str) -> dict[str, Any]:
    from actuator.recipes import memory

    return {
        "id": entry["id"],
        "revision": entry["revision"],
        "fit": fit,
        "peak_gib": None if peak is None else round(peak, 1),
        "reason": reason,
        "downloaded": memory.downloaded(_spec(entry)),
    }


def _mps_fit(
    entry: Mapping[str, Any],
    document: Mapping[str, Any] | None,
    memory_gib: float,
    graphics: int | None,
) -> tuple[dict[str, Any], bool]:
    """An entry on this Mac, by :func:`judge`, the rule the run's own check uses
    (``cli/launch._check_fit``): the estimate of the plan ``train`` writes with that model
    (``document``'s settings; ``None``, LoRA SFT at ``train``'s defaults on the mlx engine)
    against ``graphics``, the bytes the Mac lets its graphics use (:func:`mac_room`), at the batch
    as written, since ``train`` fits no batch on a Mac (``train._fit_memory``). A figure
    ``models.json`` lists for a model names no settings it was measured at, so it is never this
    plan's figure."""
    from actuator.recipes import memory

    if graphics is None:
        # The reading asks the training engine's libraries (`mac_room`: mlx, else torch); with
        # neither installed that, not the Mac, is why it has no answer.
        engine = any(importlib.util.find_spec(name) is not None for name in ("mlx", "torch"))
        why = (
            "this Mac did not say how much of its memory its graphics may use"
            if engine
            else "how much memory each model needs is known once the training engine is "
            "installed: the app's Training Engine, or pip install 'actuator-train[mlx]'"
        )
        return _row(entry, "not_checked", None, why), False
    try:
        settings = (
            memory.train_default_settings(engine="mlx", device="mps")
            if document is None
            else memory.settings_of(_parsed(document))
        )
        config = memory.read_config(_spec(entry))
        loaded = memory.as_loaded(config, settings)
        judged = judge(config, loaded, graphics, graphics)
    except memory.Unavailable as why:
        return _row(entry, "not_checked", None, f"no estimate ({why})"), False
    here, low = judged.here, judged.low
    figure = here.floor if here.need is None else here.need
    least = "at least " if here.need is None else ""
    said = (
        f"estimated unified-memory peak, {least}{figure / _GIB:.1f} GiB ({memory.basis(loaded)}"
        + ("; its activations are not counted" if here.need is None else "")
        + ")"
    )
    mac = (
        f"the {graphics / _GIB:.1f} GiB of its {memory_gib:.1f} GiB of unified memory this Mac "
        f"lets its graphics use"
    )
    if judged.fit == "fits":
        reason = f"{said}, fits {mac}"
    elif judged.fit == "not_checked":
        reason = f"{said}, within {mac}; whether its batch fits is found when training starts"
    elif judged.fit == "fits_low_memory" and low is not None and low.need is not None:
        reason = (
            f"{said}, does not fit {mac}; with --low-memory "
            f"({memory.basis(memory.low_memory(loaded))}) it is {low.need / _GIB:.1f} GiB, "
            f"which fits"
        )
    else:
        reason = f"{said}, does not fit {mac}"
    return _row(entry, judged.fit, figure / _GIB, reason), here.need is not None


def _explicit_batch(document: Mapping[str, Any] | None) -> bool:
    """Whether ``document`` explicitly declares ``per_device_train_batch_size``."""
    if not document:
        return False
    for section in ("training", "sft"):
        block = document.get(section)
        if isinstance(block, Mapping) and block.get("per_device_train_batch_size") is not None:
            return True
    return False


def _cuda_fits(
    candidates: list[dict[str, Any]],
    document: Mapping[str, Any] | None,
    cards: list[float],
    processes: int,
    *,
    strict_eval: bool = False,
) -> list[tuple[dict[str, Any], bool]]:
    from actuator.recipes import memory

    card_gib = min(cards)
    card = (
        f"the {card_gib:.1f} GiB of the GPU it trains on"
        if processes <= 1
        else f"the smallest of the {processes} GPUs it trains on, {card_gib:.1f} GiB"
    )
    hold = "the GPU holds" if processes <= 1 else f"the {processes} GPUs hold"
    if document is None:
        settings = memory.train_default_settings(strict_eval=strict_eval)
    else:
        try:
            # Judged on these CUDA cards, whatever machine asks (``device``).
            settings = memory.settings_of(
                _parsed(document), strict_eval=strict_eval, device="cuda"
            )
        except memory.Unavailable as why:
            return [
                (
                    _row(
                        e,
                        "not_checked",
                        None,
                        f"the memory estimate cannot be made for this recipe ({why})",
                    ),
                    False,
                )
                for e in candidates
            ]
    can_refit = (not _explicit_batch(document)) and memory.refittable(
        settings.kind, (document or {}).get("trainer_args")
    )
    share_frac, whose = colocated_share(document)
    room = card_gib * _GIB * (1 - share_frac)
    if share_frac:
        card += f", less the {share_frac:g} of it {whose}"
    per = " per GPU" if processes > 1 else ""

    def need(e: Any) -> int:
        """Each GPU's share at the run's batch, or with no activations where unestimated."""
        each = memory.share(e, processes, int(card_gib * _GIB))
        return each.floor if each.need is None else each.need

    def best_fit(config: Mapping[str, Any], s: Any, e: Any) -> tuple[Any, int]:
        """Try ``s`` directly; if it exceeds ``room`` and batch is auto-fitted, try divisors."""
        used = need(e)
        if used <= room or not can_refit:
            return s, used
        found = memory.fit_batch(config, s, processes, int(card_gib * _GIB), int(room))
        if found is None:
            return s, used
        fitted_s, _fitted_e, fitted_share = found
        return fitted_s, (fitted_share.floor if fitted_share.need is None else fitted_share.need)

    out = []
    whole: dict[str, bool] = {}  # by id: whether the estimate has its activation term
    for entry in candidates:
        try:
            config = memory.read_config(_spec(entry))
            loaded = memory.as_loaded(config, settings)  # a 4-bit checkpoint's own quantization
            e = memory.estimate(config, loaded)
            # Re-check colocated share with this candidate's config when vllm_weight_sharing: auto.
            cand_share_frac, cand_whose = (
                colocated_share(document, config=config)
                if ((document or {}).get("training") or {}).get("vllm_weight_sharing") == "auto"
                else (share_frac, whose)
            )
            cand_room = card_gib * _GIB * (1 - cand_share_frac)
            # vLLM's copy of the model, as vllm_fits counts it, must fit the share it is given.
            copy = memory.weights(config, quantization=loaded.quantization) if cand_share_frac else 0
        except memory.Unavailable as why:
            out.append(_row(entry, "not_checked", None, f"no estimate ({why})"))
            continue
        whole[entry["id"]] = e.activations is not None
        lowered = memory.low_memory(loaded)
        if cand_room == room:
            effective_s, training = best_fit(config, loaded, e)
        else:
            used_now = need(e)
            if used_now <= cand_room or not can_refit:
                effective_s, training = loaded, used_now
            else:
                found_now = memory.fit_batch(
                    config, loaded, processes, int(card_gib * _GIB), int(cand_room)
                )
                if found_now is None:
                    effective_s, training = loaded, used_now
                else:
                    effective_s = found_now[0]
                    training = (
                        found_now[2].floor if found_now[2].need is None else found_now[2].need
                    )
        strict_load = e.strict_scoring or e.scoring
        # By default (strict_eval=False), fast eval runs in-process in loaded precision with 0
        # extra VRAM; only strict_eval=True gates on a standalone 16-bit full-precision reload.
        if strict_eval:
            peak = (max(training, strict_load) if processes <= 1 else training) / _GIB
        else:
            peak = training / _GIB
        if copy > cand_share_frac * card_gib * _GIB:
            out.append(
                _row(
                    entry,
                    "too_big",
                    peak,
                    f"vLLM's copy of it needs {copy / _GIB:.1f} GiB for its weights, more than "
                    f"{cand_whose}: {cand_share_frac:g} of the GPU's {card_gib:.1f} GiB",
                )
            )
            continue
        least = "" if e.activations is not None else "at least "
        said = (
            f"estimated training peak, {least}{training / _GIB:.1f} GiB{per} "
            f"({memory.basis(effective_s)}"
            + ("" if e.activations is not None else "; its activations are not counted")
            + ")"
        )
        bound_gib = spill_bound(cards)
        also = ""
        if strict_eval:
            measuring = f"strict 16-bit evaluation loads {strict_load / _GIB:.1f} GiB"
            if strict_load > bound_gib * _GIB:
                out.append(
                    _row(
                        entry,
                        "too_big",
                        peak,
                        f"{said}; {measuring}, more than {hold} for it, {bound_gib:.1f} GiB",
                    )
                )
                continue
            also = f"; {measuring}, which {hold} ({bound_gib:.1f} GiB)" if processes > 1 else ""
        if training <= cand_room:
            out.append(_row(entry, "fits", peak, f"{said}, fits {card}{also}"))
            continue
        if lowered != loaded:
            low_e = memory.estimate(config, lowered)
            low_s, low = best_fit(config, lowered, low_e)
        else:
            low_s, low = effective_s, training
        if low <= cand_room:
            out.append(
                _row(
                    entry,
                    "fits_low_memory",
                    peak,
                    f"{said}, does not fit {card}; "
                    f"with --low-memory ({memory.basis(low_s)}) it is {low / _GIB:.1f} GiB{per}, "
                    f"which fits",
                )
            )
        else:
            out.append(
                _row(
                    entry,
                    "too_big",
                    peak,
                    f"{said}, does not fit {card}, nor with --low-memory ({low / _GIB:.1f} GiB)",
                )
            )
    return [(row, whole.get(row["id"], False)) for row in out]


def _valid_vllm_share(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    share = float(value)
    if not math.isfinite(share) or not (0.0 < share <= 1.0):
        return None
    return share


def colocated_share(
    document: Mapping[str, Any] | None,
    *,
    config: Mapping[str, Any] | None = None,
) -> tuple[float, str]:
    """The share of the training GPU a colocated vLLM engine takes, and whose default it is:
    ``0`` without one (no vLLM, ``vllm_weight_sharing: shared`` where weights are aliased and
    KV cache is time-multiplexed, ``sequential`` where vLLM runs time-sliced while the trainer is
    paused on CPU, or the GPU of its own ``server`` and ``async`` give it)."""
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm

    training = (document or {}).get("training") or {}
    if not is_colocated_vllm(training.get("use_vllm"), training.get("vllm_mode")):
        return 0.0, ""
    sharing = training.get("vllm_weight_sharing")
    if isinstance(sharing, str):
        sharing = sharing.strip().lower()
    if sharing == "shared":
        return 0.0, ""
    if sharing == "auto":
        from actuator.recipes.optimizers import resolve_vllm_weight_sharing_auto

        cfg = config
        if cfg is None:
            model = (document or {}).get("model")
            if isinstance(model, str) and model.strip():
                try:
                    from actuator.recipes import memory

                    cfg = memory.read_config(
                        model,
                        read_hub=False,
                        gguf_file=(document or {}).get("gguf_file"),
                    )
                except Exception:  # noqa: BLE001
                    cfg = None
        if resolve_vllm_weight_sharing_auto(cfg, document) == "shared":
            return 0.0, ""
    passed = _valid_vllm_share(
        ((document or {}).get("trainer_args") or {}).get("vllm_gpu_memory_utilization")
    )
    if training.get("engine") == "unsloth":
        return passed or UNSLOTH_VLLM_SHARE, (
            "the share Unsloth gives its vLLM engine (gpu_memory_utilization)"
        )
    return passed or TRL_VLLM_SHARE, (
        "the share TRL gives its colocated vLLM engine (vllm_gpu_memory_utilization)"
    )


def vllm_fits(machine: Machine, document: Mapping[str, Any], *, processes: int = 1) -> str | None:
    """Why vLLM's copy of the recipe's model does not fit the share of a GPU its engine gives
    vLLM, or ``None`` when it fits: the weights (the estimate's parameter count, in the
    checkpoint's precision, 4-bit linear layers under ``quantization: nf4``) against the share
    times the card: colocated, the smallest of the first ``processes`` cards (each training
    process holds a copy); in ``server`` and ``async`` mode, the last visible card, where
    ``cli/launch.py`` starts the server. The share is TRL's colocated default
    (:data:`TRL_VLLM_SHARE`), Unsloth's on the unsloth engine (:data:`UNSLOTH_VLLM_SHARE`),
    Actuator's server default (:data:`SERVER_VLLM_SHARE`), or
    ``trainer_args.vllm_gpu_memory_utilization`` when explicitly set. Nothing fits
    where the weights or a card's memory cannot be counted, nor a base held in bitsandbytes 4-bit
    (``memory.bitsandbytes_4bit``) where vLLM cannot take one (:func:`vllm_4bit_unavailable`)."""
    from actuator.adapters.trl.vllm_placement import (
        is_dedicated_vllm_server,
        is_sequential_vllm,
        uses_dedicated_vllm_memory_share,
    )
    from actuator.recipes import memory

    training = document.get("training") or {}
    vllm_mode = training.get("vllm_mode")
    server = is_dedicated_vllm_server(vllm_mode, use_vllm=True)
    sequential = is_sequential_vllm(vllm_mode, use_vllm=True)
    full_share = uses_dedicated_vllm_memory_share(vllm_mode, use_vllm=True)
    every = training_cards(machine, len(machine.gpu_ids) or len(machine.gpu_memory_gib))
    cards = every[-1:] if server else training_cards(machine, processes)
    if machine.kind != "cuda" or not cards or None in cards:
        return "this machine reports no memory for the NVIDIA GPU vLLM would use (nvidia-smi)"
    card_gib = min(cards)
    if full_share:
        passed = _valid_vllm_share(
            ((document or {}).get("trainer_args") or {}).get("vllm_gpu_memory_utilization")
        )
        if passed is not None:
            share, whose = (
                passed,
                "the share given to the vLLM server (trainer_args.vllm_gpu_memory_utilization)",
            )
        else:
            share, whose = (
                SERVER_VLLM_SHARE,
                (
                    "Actuator's default share for sequential stop-and-swap vLLM"
                    if sequential
                    else "Actuator's default share for the vLLM server GPU"
                ),
            )
    else:
        share, whose = colocated_share({**document, "training": {**training, "use_vllm": True}})
    model = str(document.get("model", ""))
    if training.get("experts_in_4bit") is True:
        return (
            "training.experts_in_4bit holds 3D MoE expert weights in 4-bit parametrized form, "
            "which vLLM weight sync cannot accept; GRPO samples with the model being trained "
            "instead (several times slower)"
        )
    try:
        config = memory.read_config(model)
        quantization = document.get("quantization") or memory.stored_quantization(config)
        weights = memory.weights(config, quantization=quantization)
    except memory.Unavailable as why:
        return f"the weights of {model} could not be counted to check they fit vLLM's share ({why})"
    held = memory.bitsandbytes_4bit(config, quantization)
    stored_q = memory.stored_quantization(config)
    transform = document.get("transform")
    transform_kind = (
        str(transform.get("kind") or "").strip().lower()
        if isinstance(transform, Mapping)
        else ""
    )
    disk_lora_sync = bool(
        (
            server
            and isinstance(transform, Mapping)
            and (
                transform.get("harness")
                or (transform_kind == "mopd" and document.get("lora") is not None)
            )
        )
        or (sequential and document.get("lora") is not None and not stored_q)
    )
    cannot = (
        vllm_4bit_unavailable(server=full_share, disk_lora_sync=disk_lora_sync) if held else None
    )
    if cannot:
        return (
            f"the base is held in 4 bits, and {cannot}; GRPO samples with the model being trained "
            f"instead (several times slower)"
        )
    if not full_share:
        from actuator.recipes.optimizers import resolve_vllm_weight_sharing_auto

        raw_sharing = training.get("vllm_weight_sharing")
        sharing_str = raw_sharing.strip().lower() if isinstance(raw_sharing, str) else None
        effective_sharing = (
            resolve_vllm_weight_sharing_auto(
                config,
                {**document, "training": {**training, "use_vllm": True}},
                gpus=processes,
            )
            if sharing_str == "auto"
            else sharing_str
        )
        if effective_sharing == "shared":
            if processes > 1:
                return (
                    f"training.vllm_weight_sharing: shared requires a single GPU, not {processes} "
                    "processes; use --gpus 1 or training.vllm_mode: async"
                )
            vram_cap = vram_limit_gib(training.get("vram_limit_gb"))
            effective_card_gib = min(card_gib, vram_cap) if vram_cap is not None else card_gib
            kv_floor = int(1.5 * _GIB)
            try:
                parsed = _parsed(document)
                s = memory.as_loaded(
                    config,
                    memory.settings_of(parsed, device="cuda", read_hub=False),
                )
                est = memory.estimate(config, s)
                shared_weights = est.weights
                persistent_other = est.frozen + est.optimizer + est.overhead
            except memory.Unavailable:
                shared_weights = weights
                persistent_other = memory.OVERHEAD
            rollout_need = shared_weights + persistent_other + kv_floor
            effective_room = effective_card_gib * _GIB
            if rollout_need <= effective_room:
                return None
            return (
                f"zero-copy shared vLLM for {model} needs {rollout_need / _GIB:.1f} GiB during "
                f"rollout ({shared_weights / _GIB:.1f} GiB weights + "
                f"{persistent_other / _GIB:.1f} GiB persistent state/overhead + "
                f"{kv_floor / _GIB:.1f} GiB KV cache floor), more than the GPU's "
                f"{effective_card_gib:.1f} GiB"
            )
    room = share * card_gib * _GIB
    if weights <= room:
        return None
    return (
        f"vLLM's copy of {model} needs {weights / _GIB:.1f} GiB for its weights, more than "
        f"{whose}: {share:g} of the GPU's {card_gib:.1f} GiB is {room / _GIB:.1f} GiB; GRPO "
        f"samples with the model being trained instead (several times slower)"
    )


def vllm_harness_fits(
    machine: Machine,
    model_or_config: str | Mapping[str, Any],
    *,
    seq_len: int = 16384,
    lora_r: int = 16,
    max_loras: int = 2,
    min_concurrent_seqs: int = 2,
    quantization: str | None = None,
    dtype: str | None = None,
    gpu_memory_utilization: float = SERVER_VLLM_SHARE,
    graph_overhead_bytes: int | None = None,
    sleep_wake_1gpu: bool = False,
    read_hub: bool = True,
) -> str | None:
    """Why a vLLM harness rollout server does not fit on ``machine``, or ``None`` when it fits.

    Models base weights + LoRA adapter pool (``max_loras * lora_bytes * 1.25``) +
    CUDA graph overhead + KV cache (``min_concurrent_seqs * seq_len * kv_bytes_per_tok``)
    via :func:`actuator.recipes.memory.estimate_harness_memory`, plus 1x 24 GB
    sleep-level-2 context ceilings when ``sleep_wake_1gpu=True``.
    """
    from actuator.recipes import memory

    if machine.kind != "cuda":
        return "vLLM harness rollout serving requires an NVIDIA CUDA GPU"
    every = training_cards(machine, len(machine.gpu_ids) or len(machine.gpu_memory_gib))
    cards = every[:1] if (sleep_wake_1gpu or len(every) <= 1) else every[-1:]
    if not cards or None in cards:
        return "this machine reports no memory for the NVIDIA GPU vLLM would use (nvidia-smi)"
    card_gib = float(cards[0])
    util = _valid_vllm_share(gpu_memory_utilization)
    if util is None:
        return f"invalid gpu_memory_utilization={gpu_memory_utilization!r}; expected (0, 1]"

    try:
        config = (
            dict(model_or_config)
            if isinstance(model_or_config, Mapping)
            else memory.read_config(str(model_or_config), read_hub=read_hub)
        )
        kwargs: dict[str, Any] = {
            "seq_len": seq_len,
            "lora_r": lora_r,
            "max_loras": max_loras,
            "min_concurrent_seqs": min_concurrent_seqs,
            "quantization": quantization,
            "dtype": dtype,
        }
        if graph_overhead_bytes is not None:
            kwargs["graph_overhead_bytes"] = graph_overhead_bytes
        est = memory.estimate_harness_memory(config, **kwargs)
    except (memory.Unavailable, ValueError) as why:
        return f"vLLM harness memory could not be estimated ({why})"

    if sleep_wake_1gpu and card_gib <= 26.0 and est.exceeds_1gpu_24g_ceiling:
        return (
            f"requested seq_len={seq_len} exceeds the 1x 24 GB sleep-level-2 ceiling "
            f"({est.recommended_max_seq_len_1gpu_24g} tokens) for this model size; "
            f"lower max_length to <= {est.recommended_max_seq_len_1gpu_24g} or use 2 GPUs"
        )

    room = int(util * card_gib * _GIB)
    if est.vllm_total_bytes <= room:
        return None
    return (
        f"vLLM harness server needs {est.vllm_total_bytes / _GIB:.1f} GiB "
        f"(weights {est.base_weights_bytes / _GIB:.1f} + LoRA pool {est.lora_pool_bytes / _GIB:.2f} "
        f"+ graph {est.graph_overhead_bytes / _GIB:.1f} + KV cache {est.kv_cache_bytes / _GIB:.1f} GiB "
        f"for {min_concurrent_seqs}x{seq_len} tokens), exceeding {util:g} of the {card_gib:.1f} GiB GPU "
        f"({room / _GIB:.1f} GiB)"
    )


def vllm_4bit_unavailable(*, server: bool, disk_lora_sync: bool = False) -> str | None:
    """Why vLLM here cannot generate from a base held in bitsandbytes 4-bit, or ``None``.

    Colocated (TRL and Unsloth engines alike), vLLM loads it with its ``bitsandbytes``
    quantization, which vLLM >= 0.28 moved out of core into the separate ``vllm-bnb-plugin``
    package; this check verifies the installed vLLM version and whether that plugin is present.
    Returns ``None`` when vLLM is not installed. In server mode and ``async`` with default
    full-weight NCCL sync (``disk_lora_sync=False``), the server holds the checkpoint in full
    precision while PEFT leaves merged 4-bit weights in 4 bits, which TRL's weight sync cannot
    stream into a full-precision server. When ``disk_lora_sync=True`` (``--enable-lora`` disk
    hot-reload for harness adapters), float16/bfloat16 LoRA adapters load cleanly onto the
    server without full-weight NCCL sync."""
    if server:
        if disk_lora_sync:
            return None
        return (
            "vLLM's server holds the model in full precision, while TRL's weight sync would send "
            "it each weight in 4 bits, the adapter merged in"
        )
    try:
        served = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None
    major, _, rest = served.partition(".")
    minor = rest.partition(".")[0]
    older = major.isdigit() and minor.isdigit() and (int(major), int(minor)) < (0, 28)
    if older or importlib.util.find_spec("vllm_bnb_plugin"):
        return None
    return (
        f"vLLM {served} loads bitsandbytes 4-bit weights only through its separate "
        "vllm-bnb-plugin package, which is not installed"
    )


def training_cards(
    machine: Machine, processes: int, *, vram_limit_gb: float | None = None
) -> list[float | None]:
    """The memory of the cards a run of ``processes`` trains on: the first of ``card_memory_gib``
    (``gpu_memory_gib`` for a machine described without the per-card list), capped by
    ``vram_limit_gb`` / ``ACTUATOR_VRAM_LIMIT_GB`` when set."""
    cards = list(machine.card_memory_gib or machine.gpu_memory_gib)
    cap = vram_limit_gib(vram_limit_gb)
    if cap is not None:
        cards = [min(c, cap) if c is not None else None for c in cards]
    return cards[: max(processes, 1)]


def _parsed(document: Mapping[str, Any]) -> Any:
    """The document as the recipe it validates to, for the estimate's settings; a document that
    does not validate gives no estimate (its own validation refuses it, with its reasons)."""
    from actuator.recipes import memory
    from actuator.recipes.schema import RecipeValidationError, parse_recipe

    try:
        return parse_recipe(document)
    except RecipeValidationError as exc:
        raise memory.Unavailable(f"the recipe does not validate: {exc}") from None


def _is_cuda_only_optim(optim: str) -> bool:
    """Whether ``optim`` names a bitsandbytes or registered CUDA-only optimizer."""
    from actuator.recipes.optimizers import get_custom_optimizer

    spec = get_custom_optimizer(optim)
    if spec is not None and spec.cuda_only:
        return True
    low = optim.strip().lower()
    if not low:
        return False
    return (
        low.startswith("paged_")
        or "_bnb" in low
        or low.endswith(("_8bit", "_4bit"))
        or low in {"bnb_8bit", "lion_8bit", "adamw_8bit"}
    )


def _extract_single_hardware_fields(recipe: Any) -> dict[str, Any]:
    """Read hardware-relevant recipe keys from a single-stage recipe or mapping."""
    from actuator.recipes.schema import (
        is_gguf_source,
        offload_layers_active,
        vllm_weight_sharing_active,
    )
    from actuator.recipes.stages import is_local_mlx_harness_recipe

    if not isinstance(recipe, Mapping) and hasattr(recipe, "recipe") and not hasattr(recipe, "steps"):
        recipe = recipe.recipe
    is_local_mlx = is_local_mlx_harness_recipe(recipe)
    if isinstance(recipe, Mapping):
        training = recipe.get("training")
        training_map = training if isinstance(training, Mapping) else {}
        trainer_args = recipe.get("trainer_args")
        trainer_args_map = trainer_args if isinstance(trainer_args, Mapping) else {}
        model_val = recipe.get("model")
        gguf_file_val = recipe.get("gguf_file")
        engram_val = training_map.get("engram_offload")
        transform = recipe.get("transform")
        transform_map = transform if isinstance(transform, Mapping) else {}
        transform_kind = str(transform_map.get("kind") or "").strip().lower()
        es_cfg = transform_map.get("es")
        es_map = es_cfg if isinstance(es_cfg, Mapping) else {}
        has_harness = bool(str(transform_map.get("harness") or "").strip())
        mopd_ext_or_partitioned = (
            transform_kind == "mopd"
            and (
                (
                    bool(str(trainer_args_map.get("vllm_server_base_url") or "").strip())
                    and bool(transform_map.get("teacher_server_urls"))
                )
                or bool(
                    os.environ.get("ACTUATOR_TRAINING_STAGE")
                    and os.environ.get("ACTUATOR_VLLM_SERVER")
                )
            )
        )
        return {
            "quantization": recipe.get("quantization"),
            "engine": training_map.get("engine"),
            "device": training_map.get("device"),
            "padding_free": bool(training_map.get("padding_free")),
            "expandable_segments": bool(training_map.get("expandable_segments")),
            "use_liger_kernel": bool(training_map.get("use_liger_kernel")),
            "activation_offloading": bool(training_map.get("activation_offloading")),
            "experts_in_4bit": training_map.get("experts_in_4bit") is True,
            "ple_cpu_offload": training_map.get("ple_cpu_offload") is True,
            "cpu_offload_activations": training_map.get("cpu_offload_activations") is True,
            "offload_layers": offload_layers_active(training_map.get("offload_layers")),
            "engram_offload": engram_val in ("gpu", "ram", "ssd"),
            "gguf_packed": (
                training_map.get("gguf_packed") is True
                or (
                    training_map.get("gguf_packed") is not False
                    and is_gguf_source(
                        str(model_val) if model_val is not None else None,
                        str(gguf_file_val) if gguf_file_val is not None else None,
                    )
                )
            ),
            "use_vllm": bool(training_map.get("use_vllm"))
            or training_map.get("vllm_mode") is not None
            or vllm_weight_sharing_active(training_map.get("vllm_weight_sharing"))
            or transform_kind == "mopd",
            "requires_two_cuda_gpus": transform_kind == "mopd" and not mopd_ext_or_partitioned,
            "es_rollout_backend": es_map.get("rollout_backend"),
            "optim": str(training_map.get("optim") or ""),
            "fsdp": bool(training_map.get("fsdp")) or bool(trainer_args_map.get("fsdp")),
            "harness_cuda_steps": () if (not has_harness or is_local_mlx) else ("transform.harness",),
        }
    settings = getattr(recipe, "trainer_settings", None) or getattr(recipe, "training", None)
    trainer_args = getattr(recipe, "trainer_args", None)
    trainer_args_map = trainer_args if isinstance(trainer_args, Mapping) else {}
    engram_val = getattr(settings, "engram_offload", None)
    gguf_packed_val = getattr(settings, "gguf_packed", "auto")
    transform_obj = getattr(recipe, "transform", None)
    transform_kind = str(getattr(transform_obj, "kind", None) or "").strip().lower()
    es_cfg = getattr(transform_obj, "es", None)
    has_harness = bool(str(getattr(transform_obj, "harness", None) or "").strip())
    mopd_ext_or_partitioned = (
        transform_kind == "mopd"
        and (
            (
                bool(str(trainer_args_map.get("vllm_server_base_url") or "").strip())
                and bool(getattr(transform_obj, "teacher_server_urls", None))
            )
            or bool(
                os.environ.get("ACTUATOR_TRAINING_STAGE")
                and os.environ.get("ACTUATOR_VLLM_SERVER")
            )
        )
    )
    return {
        "quantization": getattr(recipe, "quantization", None),
        "engine": getattr(settings, "engine", None),
        "device": getattr(settings, "device", None),
        "padding_free": bool(getattr(settings, "padding_free", False)),
        "expandable_segments": bool(getattr(settings, "expandable_segments", False)),
        "use_liger_kernel": bool(getattr(settings, "use_liger_kernel", False)),
        "activation_offloading": bool(getattr(settings, "activation_offloading", False)),
        "experts_in_4bit": getattr(settings, "experts_in_4bit", None) is True,
        "ple_cpu_offload": getattr(settings, "ple_cpu_offload", None) is True,
        "cpu_offload_activations": getattr(settings, "cpu_offload_activations", False) is True,
        "offload_layers": offload_layers_active(getattr(settings, "offload_layers", None)),
        "engram_offload": engram_val in ("gpu", "ram", "ssd"),
        "gguf_packed": (
            gguf_packed_val is True
            or (
                gguf_packed_val is not False
                and is_gguf_source(
                    getattr(recipe, "model", None),
                    getattr(recipe, "gguf_file", None),
                )
            )
        ),
        "use_vllm": bool(getattr(settings, "use_vllm", False))
        or getattr(settings, "vllm_mode", None) is not None
        or vllm_weight_sharing_active(getattr(settings, "vllm_weight_sharing", None))
        or transform_kind == "mopd",
        "requires_two_cuda_gpus": transform_kind == "mopd" and not mopd_ext_or_partitioned,
        "es_rollout_backend": getattr(es_cfg, "rollout_backend", None),
        "optim": str(getattr(settings, "optim", None) or ""),
        "fsdp": bool(getattr(settings, "fsdp", False)) or bool(trainer_args_map.get("fsdp")),
        "harness_cuda_steps": () if (not has_harness or is_local_mlx) else ("transform.harness",),
    }


def _extract_hardware_fields(recipe: Any) -> dict[str, Any]:
    """Read hardware-relevant recipe keys from an ``ApplianceRecipe``, ``PipelineRecipe``,
    or raw YAML mapping (stdlib-only, zero torch import).

    For multi-step ``PipelineRecipe`` documents (``steps:``), inspects every enabled step's
    ``recipe`` and ``config`` blocks (recognizing ``harness_adapter``, weight-training ``coopt``,
    ``nf4``, ``use_vllm``, ``vllm_mode``, CUDA kernels/optimizers, and MLX settings) while
    keeping frozen-weight ``harness_refine`` pipelines available on macOS and CPU hosts.
    """
    if not isinstance(recipe, Mapping) and hasattr(recipe, "recipe") and not hasattr(recipe, "steps"):
        recipe = recipe.recipe

    raw_steps: Sequence[Any] | None = None
    if isinstance(recipe, Mapping) and isinstance(recipe.get("steps"), Sequence) and not isinstance(
        recipe.get("steps"), (str, bytes)
    ):
        raw_steps = recipe["steps"]
    elif not isinstance(recipe, Mapping) and hasattr(recipe, "steps"):
        candidate_steps = getattr(recipe, "steps", None)
        if isinstance(candidate_steps, Sequence) and not isinstance(candidate_steps, (str, bytes)):
            raw_steps = candidate_steps

    if raw_steps is None:
        return _extract_single_hardware_fields(recipe)

    from actuator.recipes.schema import offload_layers_active

    merged: dict[str, Any] = {
        "quantization": None,
        "engine": None,
        "device": None,
        "padding_free": False,
        "expandable_segments": False,
        "use_liger_kernel": False,
        "activation_offloading": False,
        "experts_in_4bit": False,
        "ple_cpu_offload": False,
        "cpu_offload_activations": False,
        "offload_layers": False,
        "engram_offload": False,
        "gguf_packed": False,
        "use_vllm": False,
        "requires_two_cuda_gpus": False,
        "es_rollout_backend": None,
        "optim": "",
        "fsdp": False,
    }
    harness_cuda_steps: list[str] = []

    for step in raw_steps:
        if isinstance(step, Mapping):
            if step.get("enabled", True) is False:
                continue
            kind = str(step.get("kind") or "").strip().lower()
            step_recipe = step.get("recipe")
            step_config = step.get("config")
        else:
            if getattr(step, "enabled", True) is False:
                continue
            kind = str(getattr(step, "kind", "") or "").strip().lower()
            step_recipe = getattr(step, "recipe", None)
            step_config = getattr(step, "config", None)

        cfg_map = step_config if isinstance(step_config, Mapping) else {}
        sub_fields = (
            _extract_single_hardware_fields(step_recipe)
            if isinstance(step_recipe, Mapping) or (step_recipe is not None and not isinstance(step_recipe, (str, bytes)))
            else None
        )

        step_quant = (sub_fields["quantization"] if sub_fields else None) or cfg_map.get("quantization")
        if step_quant == "nf4":
            merged["quantization"] = "nf4"
        elif step_quant is not None and merged["quantization"] is None:
            merged["quantization"] = step_quant

        step_engine = (sub_fields["engine"] if sub_fields else None) or cfg_map.get("engine")
        if step_engine == "unsloth":
            merged["engine"] = "unsloth"
        elif step_engine == "mlx" and merged["engine"] != "unsloth":
            merged["engine"] = "mlx"
        elif step_engine is not None and merged["engine"] is None:
            merged["engine"] = step_engine

        step_device = (sub_fields["device"] if sub_fields else None) or cfg_map.get("device")
        if step_device == "cuda":
            merged["device"] = "cuda"
        elif step_device is not None and merged["device"] is None:
            merged["device"] = step_device

        for flag in (
            "padding_free",
            "expandable_segments",
            "use_liger_kernel",
            "activation_offloading",
            "experts_in_4bit",
            "ple_cpu_offload",
            "cpu_offload_activations",
            "fsdp",
        ):
            if (sub_fields and sub_fields[flag]) or cfg_map.get(flag) is True:
                merged[flag] = True

        if (sub_fields and sub_fields["offload_layers"]) or offload_layers_active(
            cfg_map.get("offload_layers")
        ):
            merged["offload_layers"] = True
        if (sub_fields and sub_fields["engram_offload"]) or cfg_map.get("engram_offload") in (
            "gpu",
            "ram",
            "ssd",
        ):
            merged["engram_offload"] = True
        if (sub_fields and sub_fields["gguf_packed"]) or cfg_map.get("gguf_packed") is True:
            merged["gguf_packed"] = True

        exec_mode = str(cfg_map.get("execution_mode") or "").strip().lower()
        step_mopd = (
            kind == "mopd"
            or bool(sub_fields and sub_fields.get("requires_two_cuda_gpus"))
            or (
                kind == "distill"
                and (
                    cfg_map.get("async_distill") is True
                    or str(cfg_map.get("vllm_mode") or "").strip().lower() == "async"
                )
            )
        )
        if step_mopd:
            merged["requires_two_cuda_gpus"] = True
        step_vllm = (
            step_mopd
            or bool(sub_fields and sub_fields["use_vllm"])
            or bool(cfg_map.get("use_vllm"))
            or cfg_map.get("vllm_mode") is not None
            or cfg_map.get("vllm_sleep_level") is not None
            or exec_mode in ("sleep_wake_1gpu", "shared_vllm_async")
        )
        if step_vllm:
            merged["use_vllm"] = True

        step_es_backend = (sub_fields.get("es_rollout_backend") if sub_fields else None) or cfg_map.get("es_rollout_backend")
        if step_es_backend == "vllm":
            merged["es_rollout_backend"] = "vllm"
        elif step_es_backend == "mlx" and merged["es_rollout_backend"] != "vllm":
            merged["es_rollout_backend"] = "mlx"
        elif step_es_backend is not None and merged["es_rollout_backend"] is None:
            merged["es_rollout_backend"] = step_es_backend

        step_optim = (sub_fields["optim"] if sub_fields else "") or str(cfg_map.get("optim") or "")
        if _is_cuda_only_optim(step_optim) or (step_optim and not merged["optim"]):
            merged["optim"] = step_optim

        # Harness weight-training blocks require CUDA except strictly non-container local MLX
        # harness-adapter RL (no harbor:, no Docker/Podman sandbox, no vLLM).
        from actuator.recipes.stages import is_local_mlx_harness_step

        weights_frozen = bool(cfg_map.get("weights_frozen") is True)
        wt = cfg_map.get("weight_train")
        weight_train_off = wt is False or (
            isinstance(wt, str) and wt.strip().lower() in ("off", "false", "none")
        )
        sub_has_harness = bool(sub_fields and sub_fields.get("harness_cuda_steps"))
        cfg_has_harness = bool(
            str(cfg_map.get("harness") or "").strip() or cfg_map.get("harnesses")
        )
        is_local_mlx = is_local_mlx_harness_step(step)
        is_cuda_harness_step = (
            not weights_frozen
            and not is_local_mlx
            and (
                kind == "harness_adapter"
                or (kind == "coopt" and not weight_train_off)
                or (kind == "grpo" and (sub_has_harness or cfg_has_harness))
            )
        )
        if is_cuda_harness_step and kind not in harness_cuda_steps:
            harness_cuda_steps.append(kind)

    merged["harness_cuda_steps"] = tuple(harness_cuda_steps)
    return merged


def _cuda_only_settings(recipe: Any) -> list[str]:
    """List exact CUDA-only settings declared by ``recipe`` (matching engine preflight checks)."""
    fields = _extract_hardware_fields(recipe)
    engine = fields["engine"]
    quantization = fields["quantization"]
    harness_labels = [
        k if "." in k else f"steps.{k}" for k in fields.get("harness_cuda_steps", ())
    ]
    if engine == "mlx":
        # MLX safely ignores CUDA-only knobs like expandable_segments/padding_free (MLX_IGNORED_KEYS);
        # hard CUDA-only features (including CUDA-only optimizers and external-harness GRPO/coopt
        # weight steps) never run on MLX.
        out = [
            label
            for label, active in (
                ("quantization: nf4", quantization == "nf4"),
                ("training.device: cuda", fields["device"] == "cuda"),
                ("training.cpu_offload_activations", fields["cpu_offload_activations"]),
                ("training.use_vllm", fields["use_vllm"]),
                ("transform.kind: mopd (>=2 CUDA GPUs)", bool(fields.get("requires_two_cuda_gpus"))),
                ("transform.es.rollout_backend: vllm", fields["es_rollout_backend"] == "vllm"),
            )
            if active
        ]
        if _is_cuda_only_optim(fields["optim"]):
            out.append(f"training.optim: {fields['optim']}")
        out.extend(harness_labels)
        return out
    cuda_only = [
        label
        for label, active in (
            ("training.engine: unsloth", engine == "unsloth"),
            ("quantization: nf4", quantization == "nf4"),
            ("training.device: cuda", fields["device"] == "cuda"),
            ("training.experts_in_4bit", fields["experts_in_4bit"]),
            ("training.ple_cpu_offload", fields["ple_cpu_offload"]),
            ("training.cpu_offload_activations", fields["cpu_offload_activations"]),
            ("training.offload_layers", fields["offload_layers"]),
            ("training.engram_offload", fields["engram_offload"]),
            ("training.gguf_packed", fields["gguf_packed"]),
            ("training.use_liger_kernel", fields["use_liger_kernel"]),
            ("training.padding_free", fields["padding_free"]),
            ("training.activation_offloading", fields["activation_offloading"]),
            ("training.expandable_segments", fields["expandable_segments"]),
            ("training.use_vllm", fields["use_vllm"]),
            ("transform.kind: mopd (>=2 CUDA GPUs)", bool(fields.get("requires_two_cuda_gpus"))),
            ("transform.es.rollout_backend: vllm", fields["es_rollout_backend"] == "vllm"),
            ("fsdp", fields["fsdp"]),
        )
        if active
    ]
    cuda_only.extend(harness_labels)
    if _is_cuda_only_optim(fields["optim"]):
        cuda_only.append(f"training.optim: {fields['optim']}")
    return cuda_only


def recipe_hardware_requirement(recipe: Any) -> str | None:
    """Return a plain-English hardware requirement label when ``recipe`` cannot run on this
    machine, or ``None`` when its declared hardware settings match this machine.

    Pure stdlib (zero torch import). Returns ``"Needs an NVIDIA graphics card"`` on non-CUDA
    hosts when the recipe requires CUDA settings, ``"Needs an Apple silicon Mac"`` on non-Apple
    Silicon hosts when the recipe requests the MLX engine, ``"Needs a Linux computer with
    Docker"`` for a recipe that runs agent tasks where Actuator does not run their containers
    (``stages.agent_tasks_refusal``), or ``None`` otherwise."""
    from actuator.recipes.stages import agent_tasks_refusal

    if agent_tasks_refusal(recipe) is not None:
        return "Needs a Linux computer with Docker"
    fields = _extract_hardware_fields(recipe)
    machine = detect()
    if fields.get("requires_two_cuda_gpus"):
        cuda_gpus = len(machine.gpu_ids or machine.gpu_memory_gib) if machine.kind == "cuda" else 0
        if machine.kind != "cuda" or cuda_gpus < 2:
            return "Needs 2 or more NVIDIA graphics cards"
    if (
        fields["engine"] == "mlx"
        or fields["quantization"] == "affine4"
        or fields["es_rollout_backend"] == "mlx"
    ):
        if machine.kind != "mps":
            return "Needs an Apple silicon Mac"
        if _cuda_only_settings(recipe):
            return "Needs an NVIDIA graphics card"
        return None
    if machine.kind != "cuda" and _cuda_only_settings(recipe):
        return "Needs an NVIDIA graphics card"
    return None


def cuda_only_recipe_refusal(recipe: Any) -> Any | None:
    """Return an :class:`~actuator.errors.ActuatorRefusal` naming the exact CUDA-only settings
    when ``recipe`` cannot run on this non-CUDA machine, or ``None`` when runnable.

    Pure stdlib (zero torch import) so ``actuator validate`` and ``--dry-run`` refuse CUDA-only
    recipes up front on Macs and CPU machines without loading PyTorch."""
    machine = detect()
    if machine.kind == "cuda":
        return None
    cuda_only = _cuda_only_settings(recipe)
    if not cuda_only:
        return None
    from actuator.errors import ActuatorRefusal

    here = _WORDS.get(machine.kind, machine.kind)
    names = ", ".join(cuda_only)
    tip = (
        " On an Apple Silicon Mac, use an MLX recipe (such as sft/apple-silicon-mlx-qwen3-4b) "
        "or switch those CUDA-only settings off."
        if machine.kind == "mps"
        else " Switch those CUDA-only settings off, or run on a machine with an NVIDIA GPU."
    )
    return ActuatorRefusal(
        f"This recipe requires an NVIDIA graphics card ({names}), and this computer is {here}."
        f"{tip} Nothing was run."
    )


def hardware_recipe_refusal(recipe: Any) -> Any | None:
    """Return an :class:`~actuator.errors.ActuatorRefusal` when ``recipe`` requires hardware this
    computer does not have (agent tasks where Actuator does not run their containers, first:
    ``stages.agent_tasks_refusal``; Apple Silicon MLX on a non-Apple-Silicon machine; or CUDA-only
    settings on a non-CUDA machine), or ``None`` when runnable.

    Pure stdlib (zero torch import) so ``actuator validate``, ``POST /v0/validate``, and
    ``--dry-run`` refuse mismatched hardware recipes symmetrically on Mac, Linux, and Windows."""
    from actuator.recipes.stages import agent_tasks_refusal

    platform_refusal = agent_tasks_refusal(recipe)
    if platform_refusal is not None:
        return platform_refusal
    fields = _extract_hardware_fields(recipe)
    machine = detect()
    if fields.get("requires_two_cuda_gpus"):
        cuda_gpus = len(machine.gpu_ids or machine.gpu_memory_gib) if machine.kind == "cuda" else 0
        if machine.kind != "cuda" or cuda_gpus < 2:
            from actuator.errors import ActuatorRefusal

            here = _WORDS.get(machine.kind, machine.kind)
            return ActuatorRefusal(
                f"This recipe requires 2 or more NVIDIA graphics cards (transform.kind: mopd), "
                f"and this computer has {cuda_gpus} CUDA GPU(s) ({here}). Run on a host with "
                "2+ NVIDIA GPUs or switch to single-GPU on-policy distill. Nothing was run."
            )
    if (
        fields["engine"] == "mlx"
        or fields["quantization"] == "affine4"
        or fields["es_rollout_backend"] == "mlx"
    ) and machine.kind != "mps":
        from actuator.errors import ActuatorRefusal

        needs = []
        if fields["engine"] == "mlx":
            needs.append("training.engine: mlx")
        if fields["quantization"] == "affine4":
            needs.append("quantization: affine4")
        if fields["es_rollout_backend"] == "mlx":
            needs.append("transform.es.rollout_backend: mlx")
        here = _WORDS.get(machine.kind, machine.kind)
        return ActuatorRefusal(
            f"This recipe requires an Apple Silicon Mac ({', '.join(needs)}), and this computer "
            f"is {here}. Train on Actuator's own engine (training.engine: actuator) instead. "
            "Nothing was run."
        )
    return cuda_only_recipe_refusal(recipe)
