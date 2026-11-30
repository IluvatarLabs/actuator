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
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

__all__ = [
    "Machine",
    "colocated_share",
    "default_model",
    "detect",
    "fits",
    "home",
    "host_memory",
    "placement_memory",
    "training_cards",
    "vllm_fits",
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
"""Unsloth 2026.10.8's ``FastLanguageModel.from_pretrained(gpu_memory_utilization=0.5)``:
the share its vLLM engine, holding the weights the policy
trains on, takes on the unsloth engine (``adapters/trl/unsloth.py`` passes
``trainer_args.vllm_gpu_memory_utilization`` in its place when set)."""
SERVER_VLLM_SHARE = 0.92
"""vLLM 0.30.0's own ``CacheConfig.gpu_memory_utilization`` default (``vllm/config/cache.py:103``):
the server mode's GPU, where ``cli/launch.py`` starts vLLM with no share of its own."""


def home() -> Path:
    """The per-user folder Actuator keeps its runs in, the one the CLI and the app share:
    ``ACTUATOR_HOME`` when set, else ``~/Actuator``."""
    declared = os.environ.get("ACTUATOR_HOME")
    return Path(declared).expanduser() if declared else Path.home() / "Actuator"


@dataclass(frozen=True)
class Machine:
    """``kind``: ``cuda``, ``mps`` or ``cpu``. ``gpu_memory_gib``: each visible NVIDIA GPU's total
    memory where the driver reports it, or an Apple Silicon Mac's unified memory; empty where
    neither is known. ``gpu_ids``: each visible NVIDIA GPU's id, in ``CUDA_VISIBLE_DEVICES``' order
    (its ``GPU-`` UUID from nvidia-smi; a ``MIG-`` entry's own id), the first being the card a
    one-process run is pinned to (``cli/launch.pin_one_card``). ``card_memory_gib``: parallel to
    ``gpu_ids``, ``None`` where the driver does not report the card's memory (a MIG slice, an
    ``[N/A]`` board). On Apple Silicon and the CPU both are empty."""

    kind: str
    gpu_memory_gib: tuple[float, ...] = ()
    gpu_ids: tuple[str, ...] = ()
    card_memory_gib: tuple[float | None, ...] = ()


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
def detect() -> Machine:
    """This machine's device class and GPU memory (read once per process)."""
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        total = host_memory()
        return Machine("mps", (round(total / _GIB, 1),) if total else ())
    try:
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):  # no NVIDIA driver here, or it did not answer
        return Machine("cpu")
    cards = []  # (uuid, total memory in GiB) in the driver's order
    for line in listed.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3:
            # A card whose total memory the driver reports as [N/A] (unified-memory boards) is a
            # GPU of unknown memory.
            mib = fields[2]
            gib = round(float(mib) / 1024, 1) if mib.replace(".", "", 1).isdigit() else None
            cards.append((fields[1], gib))
    visible = _visible(cards, os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not visible:
        return Machine("cpu")
    return Machine(
        "cuda",
        tuple(gib for _, gib in visible if gib is not None),
        tuple(card for card, _ in visible),
        tuple(gib for _, gib in visible),
    )


def _visible(
    cards: list[tuple[str, float | None]], declared: str | None
) -> list[tuple[str, float | None]]:
    """``(id, memory)`` of each card ``CUDA_VISIBLE_DEVICES`` leaves the run, by torch's rule:
    unset, every card; ``GPU-``/``MIG-`` ids matched by a unique UUID prefix (a MIG slice's memory
    is unknown here); otherwise each entry's leading integer is an ordinal; an empty, negative,
    unmatched or out-of-range entry ends the list, and a repeated one leaves no device."""
    if declared is None:
        return list(cards)
    if declared.startswith("MIG-"):
        ids = declared.split(",")
        return [] if len(set(ids)) < len(ids) else [(card, None) for card in ids]
    chosen: list[int] = []
    for part in declared.split(","):
        if declared.startswith("GPU-"):
            matches = [i for i, (uuid, _) in enumerate(cards) if uuid.startswith(part)]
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
    machine: Machine, document: Mapping[str, Any] | None = None, *, processes: int = 1
) -> tuple[dict[str, Any] | None, str]:
    """``(the models.json entry, why)``: the model ``train`` trains when no ``--model`` is given,
    and the one the web app preselects: the largest listed model whose fit (:func:`fits`) is
    ``fits`` by a whole figure, an estimate with its activations or a measured peak; never one
    whose fit rests on the floor alone (a model whose layer the estimate does not inventory,
    whose figure is a lower bound), which stays listed with its fit for the user to choose.
    ``document`` is the recipe being written (its ``model`` is replaced by each
    candidate); ``None`` is LoRA SFT at ``train``'s defaults, the web app's train job.
    ``processes``: how many the run trains in (``train --gpus``; the server's train job, 1).
    Never raises: the entry is ``None`` only when the list names no model for this machine's
    class, and the reason then says so. On the CPU, and where none fits or none could be
    checked, the smallest listed model, with the reason."""
    words = _WORDS[machine.kind]
    judged = _fits(machine, document, processes)
    listed = [row for row, _whole in judged]
    if not listed:
        return None, (
            f"Actuator lists no model for {words}; choose one (--model "
            f"owner/repo@revision, a Hugging Face model, pinned, or a local model directory)"
        )
    entries = {entry["id"]: entry for entry in _candidates(machine)}
    smallest = entries[listed[-1]["id"]]
    other = "--model owner/repo@revision trains another"
    if machine.kind == "cpu":
        return smallest, f"the smallest of the models Actuator lists for {words}; {other}"
    for index, (row, whole) in enumerate(judged):
        if row["fit"] == "fits" and whole:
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
    reasons = {row["reason"] for row in listed}
    said = (
        next(iter(reasons))
        if len(reasons) == 1
        else "; ".join(f"{row['id']}: {row['reason']}" for row in listed)
    )
    low = (
        "; --low-memory makes a larger one fit"
        if any(row["fit"] == "fits_low_memory" for row in listed)
        else ""
    )
    return smallest, (
        f"the smallest of the models Actuator lists for {words}: none is known to fit "
        f"({said}){low}; {other}"
    )


def fits(
    machine: Machine, document: Mapping[str, Any] | None = None, *, processes: int = 1
) -> list[dict[str, Any]]:
    """Every model ``actuator/ui/models.json`` lists for this machine's class, largest first,
    each ``{id, revision, fit, peak_gib, reason, downloaded}``: ``fit`` is ``fits``,
    ``fits_low_memory`` (only with the named recipe ``low-memory``'s levers), ``too_big`` or
    ``not_checked``, ``peak_gib`` the peak compared with one GPU (on one GPU the larger of the
    training and the measurement, on several each GPU's share of the training; ``None`` where none
    was), ``reason`` why, in words (LM Studio's per-model fit labels are the convention), and
    ``downloaded`` whether that row's pinned revision's weight files are all in the Hugging Face
    cache, read through huggingface_hub's cache API and never by a size
    (:func:`actuator.recipes.memory.downloaded`). The rows :func:`default_model` picks from, by a
    whole figure only.
    ``document`` and ``processes`` as there.

    - ``cuda``: each GPU's share of the training for the recipe being written, on the route the
      launch takes (:func:`actuator.recipes.memory.share`: the whole training term on one GPU
      and under DDP, the shards and what FSDP2 holds whole under FSDP2, under
      ``--gpus N``), against the smallest of the GPUs it trains on less the share of the GPU a
      colocated vLLM engine takes; the measurements' whole load against the GPUs' total (when
      Actuator picks the model it picks the fast path, never the measurement held partly in this
      computer's memory, ``cli/launch.py``); and vLLM's copy of the model against vLLM's share
      (``too_big`` where it does not fit, as :func:`vllm_fits` counts it). For a model whose
      layer the estimate does not inventory, the training share's floor, the weights, states and
      gradients with no activations (``Share.floor``), is what is compared, and ``train`` writes
      the method's least per-device batch for it. Where the estimate cannot be made,
      ``not_checked`` with its reason.
    - ``mps``: the entry's measured peak on Apple Silicon (``peak_memory_gib``) against the
      Mac's unified memory, plus, for DPO and GRPO on the mlx engine, the second copy of the
      base mlx-lm-lora holds as the reference (4-bit under ``quantization: affine4``);
      an entry with no measurement is ``not_checked``.
    - ``cpu``: ``not_checked``: training on the CPU is slow, and its memory is not estimated.
    """
    return [row for row, _whole in _fits(machine, document, processes)]


def _fits(
    machine: Machine, document: Mapping[str, Any] | None, processes: int
) -> list[tuple[dict[str, Any], bool]]:
    """:func:`fits`' rows, each with whether its figure is whole: a measured peak, or an estimate
    with its activation term; ``False`` for one that rests on the floor alone or was not checked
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
    if machine.kind == "mps":  # a measured peak, or not checked
        return [(_mps_fit(e, document, memory_gib), True) for e in candidates]
    return _cuda_fits(candidates, document, [c for c in cards if c is not None], processes)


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
        "downloaded": memory.downloaded(f"{entry['id']}@{entry['revision']}"),
    }


def _mps_fit(
    entry: Mapping[str, Any], document: Mapping[str, Any] | None, memory_gib: float
) -> dict[str, Any]:
    from actuator.recipes import memory

    peak = entry.get("peak_memory_gib")
    if not isinstance(peak, int | float):
        return _row(entry, "not_checked", None, "it has no measured peak on Apple Silicon")
    where = entry.get("measured_on", "on Apple Silicon")
    training = (document or {}).get("training") or {}
    kind = ((document or {}).get("transform") or {}).get("kind")
    plus = ""
    if training.get("engine") == "mlx" and kind in ("dpo", "grpo"):
        quantization = (document or {}).get("quantization")
        try:
            copy = (
                memory.weights(
                    memory.read_config(f"{entry['id']}@{entry['revision']}"),
                    quantization=quantization,
                )
                / _GIB
            )
        except memory.Unavailable as why:
            return _row(
                entry, "not_checked", None, f"its reference copy could not be counted ({why})"
            )
        peak += copy
        plus = f" plus the {copy:.1f} GiB reference copy of the base mlx-lm-lora's {kind} holds"
    measured = f"measured peak of a run ({entry['peak_memory_gib']:.1f} GiB, {where}){plus}"
    if peak <= memory_gib:
        return _row(
            entry,
            "fits",
            peak,
            f"{measured} fits this Mac's {memory_gib:.1f} GiB of unified memory",
        )
    return _row(
        entry,
        "too_big",
        peak,
        f"{measured} does not fit this Mac's {memory_gib:.1f} GiB of unified memory",
    )


def _cuda_fits(
    candidates: list[dict[str, Any]],
    document: Mapping[str, Any] | None,
    cards: list[float],
    processes: int,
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
        settings = memory.train_default_settings()
    else:
        try:
            settings = memory.settings_of(_parsed(document))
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
    share, whose = colocated_share(document)
    room = card_gib * _GIB * (1 - share)
    if share:
        card += f", less the {share:g} of it {whose}"
    per = " per GPU" if processes > 1 else ""

    def need(e: Any) -> int:
        """Each GPU's share at the run's batch, or with no activations where the estimate has no
        activation term."""
        each = memory.share(e, processes, int(card_gib * _GIB))
        return each.floor if each.need is None else each.need

    out = []
    whole: dict[str, bool] = {}  # by id: whether the estimate has its activation term
    for entry in candidates:
        try:
            config = memory.read_config(f"{entry['id']}@{entry['revision']}")
            loaded = memory.as_loaded(config, settings)  # a 4-bit checkpoint's own quantization
            e = memory.estimate(config, loaded)
            # vLLM's copy of the model, as vllm_fits counts it, must fit the share it is given.
            copy = memory.weights(config, quantization=loaded.quantization) if share else 0
        except memory.Unavailable as why:
            out.append(_row(entry, "not_checked", None, f"no estimate ({why})"))
            continue
        whole[entry["id"]] = e.activations is not None
        lowered = memory.low_memory(loaded)
        training = need(e)
        # The peak compared with one GPU: on one GPU the measurement's load is compared with it
        # too; on several the measurement is spread across them.
        peak = (max(training, e.scoring) if processes <= 1 else training) / _GIB
        if copy > share * card_gib * _GIB:
            out.append(
                _row(
                    entry,
                    "too_big",
                    peak,
                    f"vLLM's copy of it needs {copy / _GIB:.1f} GiB for its weights, more than "
                    f"{whose}: {share:g} of the GPU's {card_gib:.1f} GiB",
                )
            )
            continue
        least = "" if e.activations is not None else "at least "
        said = (
            f"estimated training peak, {least}{training / _GIB:.1f} GiB{per} "
            f"({memory.basis(loaded)}"
            + ("" if e.activations is not None else "; its activations are not counted")
            + ")"
        )
        measuring = f"measuring it loads {e.scoring / _GIB:.1f} GiB"
        bound_gib = spill_bound(cards)  # where it would spill: the pick takes the fast path
        if e.scoring > bound_gib * _GIB:  # --low-memory leaves the 16-bit measurement as it is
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
        if training <= room:
            out.append(_row(entry, "fits", peak, f"{said}, fits {card}{also}"))
            continue
        low = need(memory.estimate(config, lowered)) if lowered != loaded else training
        if low <= room:
            out.append(
                _row(
                    entry,
                    "fits_low_memory",
                    peak,
                    f"{said}, does not fit {card}; "
                    f"with --low-memory it is {low / _GIB:.1f} GiB{per}, which fits",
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


def colocated_share(document: Mapping[str, Any] | None) -> tuple[float, str]:
    """The share of the training GPU a colocated vLLM engine takes, and whose default it is:
    ``0`` without one (no vLLM, or the GPU of its own ``server`` and ``async`` give it)."""
    training = (document or {}).get("training") or {}
    if not training.get("use_vllm") or training.get("vllm_mode") in ("server", "async"):
        return 0.0, ""
    passed = ((document or {}).get("trainer_args") or {}).get("vllm_gpu_memory_utilization")
    if not (isinstance(passed, int | float) and 0 < passed <= 1):  # TRL's config refuses others
        passed = None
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
    (:data:`TRL_VLLM_SHARE`), Unsloth's on the unsloth engine (:data:`UNSLOTH_VLLM_SHARE`), vLLM's
    own on the server's card (:data:`SERVER_VLLM_SHARE`), or
    ``trainer_args.vllm_gpu_memory_utilization`` where it sets the colocated one. Nothing fits
    where the weights or a card's memory cannot be counted."""
    from actuator.recipes import memory

    training = document.get("training") or {}
    server = training.get("vllm_mode") in ("server", "async")
    every = training_cards(machine, len(machine.gpu_ids) or len(machine.gpu_memory_gib))
    cards = every[-1:] if server else training_cards(machine, processes)
    if machine.kind != "cuda" or not cards or None in cards:
        return "this machine reports no memory for the NVIDIA GPU vLLM would use (nvidia-smi)"
    card_gib = min(cards)
    if server:
        share, whose = SERVER_VLLM_SHARE, "vLLM's own default share of the server's GPU"
    else:
        share, whose = colocated_share({**document, "training": {**training, "use_vllm": True}})
    model = str(document.get("model", ""))
    try:
        config = memory.read_config(model)
        weights = memory.weights(
            config,
            quantization=document.get("quantization") or memory.stored_quantization(config),
        )
    except memory.Unavailable as why:
        return f"the weights of {model} could not be counted to check they fit vLLM's share ({why})"
    room = share * card_gib * _GIB
    if weights <= room:
        return None
    return (
        f"vLLM's copy of {model} needs {weights / _GIB:.1f} GiB for its weights, more than "
        f"{whose}: {share:g} of the GPU's {card_gib:.1f} GiB is {room / _GIB:.1f} GiB; GRPO "
        f"samples with the model being trained instead (several times slower)"
    )


def training_cards(machine: Machine, processes: int) -> list[float | None]:
    """The memory of the cards a run of ``processes`` trains on: the first of ``card_memory_gib``
    (``gpu_memory_gib`` for a machine described without the per-card list)."""
    cards = list(machine.card_memory_gib or machine.gpu_memory_gib)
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
