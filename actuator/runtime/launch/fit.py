"""Pre-download GPU and host memory fit checks for single-GPU, multi-GPU, and Mac runs."""

from __future__ import annotations

import contextlib
import importlib.util
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import lm_eval_task
from actuator.io.checkpoints import is_fsdp_checkpoint
from actuator.recipes import compat, hardware, memory
from actuator.recipes.pipeline import _scoring_numerics, is_packed_gguf
from actuator.recipes.schema import HEADS, flags, offload_layers_active
from actuator.runtime._process import visible_gpus
from actuator.runtime.vllm_server import serves, sleeps_on_one_card

Card = tuple[str, int | None]
_GIB = 1024**3
_SMALLER = {"choose": "model"}
_BATCH = ("training.per_device_train_batch_size", "training.gradient_accumulation_steps")
_WAYS: dict[str, tuple[str, str, dict[str, Any] | None]] = {
    "batch": ("", "", {}),
    "low-memory": ("--low-memory", "", {"recipe": "low-memory"}),
    "checkpointing": ("--gradient-checkpointing", "", {}),
    "attention": ("--lora-targets for the attention layers alone", "", {}),
    "lora": (
        "LoRA (a `lora:` section, or no --full-finetuning)",
        " and trains an adapter instead of every weight",
        {"set": {"full_finetuning": False}},
    ),
    "bfloat16": (
        "`training.dtype: bfloat16` and `training.device: cuda`",
        " but rounds away most small updates at a low learning rate",
        None,
    ),
    "offload-layers": ("--offload-layers auto", "", {}),
    "--fsdp-offload": (
        "--fsdp-offload",
        " on each GPU and keeps the parameters in CPU memory",
        None,
    ),
}


def _gib(size: int) -> str:
    return f"{size / _GIB:.1f} GiB"


def _oom(
    msg: str, *remedies: Mapping[str, Any], device: str | None = None, **sizes: int
) -> ActuatorRefusal:
    facts: dict[str, Any] = ({"device": device} if device else {}) | {
        f"{k}_gib": round(v / _GIB, 1) for k, v in sizes.items()
    }
    return ActuatorRefusal(
        f"{msg} Nothing was run.",
        code="out_of_memory",
        facts=facts,
        remedies=remedies or (_SMALLER,),
    )


def _refuse_count(needed: int, asked: str, cards: Sequence[Card]) -> None:
    if needed > len(cards):
        verb = "are" if len(cards) > 1 else "is"
        raise ActuatorRefusal(
            f"This run needs {needed} GPUs ({asked}), but {len(cards) or 'none'} {verb} visible "
            "here. Ask for fewer, or make more visible (CUDA_VISIBLE_DEVICES). Nothing was run."
        )


def check_gpus(gpus: int | None) -> None:
    count = 1 if gpus is None else gpus
    if count < 1:
        raise ActuatorRefusal(
            f"--gpus {gpus}: give the number of GPUs to train on, 1 or more. Nothing was run."
        )
    if count > 1:
        _refuse_count(count, f"--gpus {count}", visible_gpus())


def takes_offload(recipe: Any, gpus: int) -> bool:
    return not compat.check(recipe, gpus=gpus, offload=True, looks_up=False).blocking


def cards_for(recipe: Any, gpus: int) -> list[Card]:
    served = serves(recipe)
    if gpus == 1 and not served:
        return []
    cards = visible_gpus()
    mopd = recipe.transform.kind == "mopd"
    if served and not mopd and sleeps_on_one_card(recipe, cards, gpus):
        _refuse_count(gpus, "1 shared by the trainer and vLLM, which take turns on it", cards)
    elif served:
        beside = (
            "the student's and teachers' vLLM servers"
            if mopd
            else f"the vLLM server that writes the answers (vllm_mode: {recipe.trainer_settings.vllm_mode})"
        )
        _refuse_count(gpus + 1, f"{gpus} to train on and at least 1 for {beside}", cards)
    return cards


@dataclass
class Fitting:
    recipe: Any
    found: hardware.Fit
    train_on: list[Card]
    offload: bool = False
    read_hub: bool = True
    shared: bool = False
    why: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> dict[str, Any]:
        found = self.found
        peak = found.here and not self.offload
        way = next((w for w in (() if found.fits else found.ways()) if w.name == "batch"), None)
        smaller = f"; {way.batch} at a time takes {way.size}, which fits" if way else ""
        return {
            "fit": found.verdict,
            "peak_gib": round(found.here.need / _GIB, 1) if peak else None,
            "memory_gib": None if found.card is None else round(found.card / _GIB, 1),
            "reason": f"{found.told[:1].upper()}{found.told[1:]}{smaller}.",
            "basis": "estimated" if peak else None,
        }

    def accelerate_config(self) -> Path:
        trl = importlib.util.find_spec("trl")
        if trl is None or not importlib.util.find_spec("accelerate"):
            raise engine.missing("--gpus needs accelerate and TRL's launch configs", "trl", "cuda")
        mode = "FSDP2" if self.shared else "DDP"
        print(f"Training on {len(self.train_on)} GPUs ({mode}): {self.why}.", flush=True)
        root = Path(next(iter(trl.submodule_search_locations or ())))
        return root / "accelerate_configs" / ("fsdp2.yaml" if self.shared else "multi_gpu.yaml")


def judge(
    recipe: Any, cards: Sequence[Card], gpus: int, *, offload: bool = False, read_hub: bool = True
) -> Fitting:
    resumed = recipe.trainer_settings.resume_from_checkpoint
    sharded = Path(resumed) if resumed and is_fsdp_checkpoint(Path(resumed)) else None
    if gpus < 2 and sharded:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {sharded} is an FSDP checkpoint, which resumes only "
            "under FSDP on 2 or more GPUs. Pass --gpus 2 (or more), or remove resume_from_checkpoint "
            "to start fresh. Nothing was run."
        )
    apart = serves(recipe) and not sleeps_on_one_card(recipe, cards, gpus)
    found = hardware.fit(recipe, gpus=gpus, offload=offload, read_hub=read_hub)
    judged = Fitting(recipe, found, list(cards[:-1] if apart else cards)[:gpus], offload, read_hub)
    if gpus > 1:
        if found.offload:
            judged.shared = True
            judged.why = "the GPUs share the model and keep its parameters in CPU memory"
        elif sharded is not None:
            judged.shared = True
            judged.why = f"{sharded.name} is an FSDP checkpoint, so the GPUs share the model"
        elif found.here is None:
            judged.why = f"each GPU holds the whole model (no memory estimate: {found.reason})"
        else:
            takes = f"training takes {memory.share(found.estimate, found.gpus, None).size}"
            card = f"the smallest GPU's {_gib(found.card)}"
            judged.shared = found.shared
            judged.why = (
                f"{takes}, more than {card}, so the GPUs share the model, {found.here.size} on each"
                if found.shared
                else f"{takes}, within {card}, so each GPU holds the whole model"
            )
    if found.here is None:
        if found.card is not None and found.gpus == 1:
            judged.notes.append(
                f"The memory was not checked: {found.reason}. Proceeding as written."
            )
    elif found.here.floor > found.room:
        step = (
            memory.outside(found.run)
            if found.estimate.after > found.estimate.floor and found.gpus == 1
            else "training"
        )
        ways = _ways(judged)
        then = (
            "; ".join([*(t for t, _ in ways), "or train a smaller model"])
            if ways
            else "Train a smaller model"
        )
        least = "" if offload else f" at least {_gib(found.here.floor)}"
        where = "in this Mac's memory" if found.mac else found.here.where
        sizes = {
            "memory" if found.mac else "gpu": found.card,
            **({} if offload else {"need": found.here.floor}),
        }
        raise _oom(
            f"By the memory estimate, {step} takes{least} {where}, "
            f"more than {found.against}, so this run would fail. {then}.",
            *(r for _, r in ways if r),
            _SMALLER,
            device="mps" if found.mac else "cuda",
            **sizes,
        )
    elif not found.fits:
        ways_txt = "; ".join(t for t, _ in _ways(judged)) or "no smaller batch fits"
        judged.notes.append(
            f"{found.told[:1].upper()}{found.told[1:]}, so it may run out of memory: {ways_txt}. Proceeding as written."
        )
    elif not found.here.counted and not recipe.trainer_args.get("auto_find_batch_size"):
        judged.notes.append(f"{found.told[:1].upper()}{found.told[1:]}. Proceeding as written.")
    judged.notes += _loads(judged, recipe, found.gpus, offload)
    if judged.shared and not offload:
        against = compat.check(recipe, gpus=gpus, shares=True, looks_up=False).blocking
        if against:
            raise ActuatorRefusal(
                f"On {gpus} GPUs, {judged.why}. {against[0].sentence} Nothing was run.",
                code=against[0].code,
            )
    return judged


def _ways(judged: Fitting) -> list[tuple[str, dict[str, Any] | None]]:
    found = judged.found
    ways = [(w, found.gpus, judged.offload) for w in found.ways()]
    if found.gpus > 1 and not judged.offload and takes_offload(judged.recipe, found.gpus):
        ways.append((found.way("--fsdp-offload", {}, offload=True), found.gpus, True))
    every = (
        []
        if found.mac or judged.offload
        else (visible_gpus()[:-1] if serves(judged.recipe) else visible_gpus())
    )
    sizes = [s for _, s in every if s is not None]
    if len(sizes) == len(every) > found.gpus:
        ways.append(
            (
                found.way(f"--gpus {len(every)}", {}, gpus=len(every), card=min(sizes)),
                len(every),
                False,
            )
        )
    told = []
    for way, gpus, offload in ways:
        if way is None:
            continue
        with contextlib.suppress(ActuatorRefusal):
            _loads(judged, judged.recipe.having(way.sets), gpus, offload)
            text, after, remedy = _WAYS.get(
                way.name, (f"{way.name} (FSDP2 shares the model)", "", None)
            )
            smaller = {p: way.sets[p] for p in _BATCH if p in way.sets}
            if smaller:
                asked = " ".join(f"{flags.flagged()[p].flag} {n}" for p, n in smaller.items())
                text = (
                    f"{text} with {asked}"
                    if text
                    else f"{asked} keeps the {math.prod(smaller.values()) * gpus} rows of a step and"
                )
            if remedy is not None:
                own = {} if way.name in ("low-memory", "lora") else way.sets
                merged = remedy | {"set": {**remedy.get("set", {}), **own, **smaller}}
                remedy = {k: v for k, v in merged.items() if v}
            told.append(
                (way.batch, f"{text} takes {'less' if offload else way.size}{after}", remedy)
            )
    return [(t, r) for _, t, r in sorted(told, key=lambda x: -x[0])]


def _loads(judged: Fitting, recipe: Any, gpus: int, offload: bool) -> list[str]:
    s = recipe.trainer_settings
    if (
        recipe.transform.kind in HEADS
        or importlib.util.find_spec("torch") is None
        or is_packed_gguf(recipe)
        or offload_layers_active(s.offload_layers)
    ):
        return []
    try:
        cfg = memory.read_config(recipe.model, read_hub=judged.read_hub, gguf_file=recipe.gguf_file)
        stored = memory.stored_quantization(cfg)
        quant = recipe.quantization or stored
        device, dtype = _scoring_numerics(recipe)
        base = s.dtype or (None if recipe.lora is not None else "float32")
        loaded = memory.weights(cfg, dtype=dtype)
        sharded = offload or (judged.shared and gpus > 1)
        built = memory.weights(cfg, dtype=base, quantization=quant, sharded=sharded)
        casts = base is not None and base != memory.checkpoint_dtype(cfg)
    except memory.Unavailable:
        return []
    loads: list[tuple[int, str, str]] = []
    if sharded and quant is None:
        copies = max(1, gpus - 1 + casts)
        loads.append(
            (
                built * copies,
                f"under FSDP2 every process but the first starts from a copy here ({copies} whole)",
                "train a LoRA adapter on a 4-bit base (`lora: {}` with `quantization: nf4`)",
            )
        )
    elif sharded:
        held = " and ".join(
            n
            for n, on in (
                ("training.select_best", s.select_best),
                ("training.save_steps", s.save_steps),
                ("--fsdp-offload", offload),
            )
            if on
        )
        if held:
            loads.append(
                (
                    built,
                    f"under `quantization: nf4`, {held} hold the 4-bit model here",
                    f"leave out {held}",
                )
            )
    note = None
    if recipe.eval.mode == "strict":
        cards = (
            (judged.train_on or visible_gpus()[:1])
            if gpus == judged.found.gpus
            else visible_gpus()[:gpus]
        )
        note = _measuring(recipe, cards, loaded + memory.OVERHEAD, on_card=device == "cuda")
    if note and s.chat_template is not None:
        loads.append(
            (
                loaded,
                "training.chat_template has the measurements load the model here to resize it",
                "leave out training.chat_template, or run on GPUs that hold the model",
            )
        )
    if stored is not None:
        loads.append(
            (
                loaded,
                "the checkpoint is stored in 4 bits, so the measurements dequantize it here",
                "train from the model's 16-bit checkpoint (with --low-memory)",
            )
        )
    host = hardware.host_memory()
    over = [item for item in loads if host is not None and item[0] > host]
    if over:
        said = "; ".join(f"{why}, about {_gib(sz)}" for sz, why, _ in over)
        ways = ", ".join(w for *_, w in over)
        raise _oom(
            f"This run would hold the whole model in this computer's memory, more than its "
            f"{_gib(host)}: {said}. Train a smaller model, {ways}, or run on a computer with more memory.",
            need=max(sz for sz, _, _ in over),
            host=host,
        )
    return [note] if note else []


def _measuring(recipe: Any, cards: Sequence[Card], size: int, *, on_card: bool) -> str | None:
    sizes = [s for _, s in cards]
    known = [s for s in sizes if s is not None]
    measures = f"Measuring the model before and after training takes about {_gib(size)}"
    if (
        recipe.eval.vllm
        and any(lm_eval_task(c.probe) for c in recipe.eval.checks)
        and sizes
        and sizes[0] is not None
        and size > sizes[0]
    ):
        raise _oom(
            f"{measures}, and eval.vllm does it on the first GPU alone, which has {_gib(sizes[0])}. "
            "Use a smaller model or a larger first GPU, or switch eval.vllm off so it can spread across the GPUs.",
            _SMALLER,
            {"set": {"eval.vllm": False}},
            device="cuda",
            need=size,
            gpu=sizes[0],
        )
    if not on_card or not known or known != sizes or size <= hardware.spill_bound(known):
        return None
    room = hardware.placement_memory([c for c, _ in cards])
    if room is not None and size > sum(room):
        raise _oom(
            f"{measures}, more than the {_gib(room[0])} free on the GPUs this run uses and "
            f"the {_gib(room[1])} it may fill of this computer's memory (90% of what is free) "
            "together, so the run could not be judged. Train a smaller model, run on more or larger "
            "GPUs (--gpus N), or free some of this computer's memory.",
            need=size,
            gpu_free=room[0],
            host=room[1],
        )
    return (
        f"{measures}, more than the GPUs this run uses can hold, so the rest sits in this "
        "computer's memory and the measurements run slower."
    )
