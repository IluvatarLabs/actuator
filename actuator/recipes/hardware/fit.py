"""Whether a run fits this computer's memory, and if not, what makes it fit."""

from __future__ import annotations

import contextlib
import importlib.util
import json
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, replace
from importlib import resources
from typing import Any, NamedTuple

from actuator.errors import ActuatorRefusal
from actuator.recipes import memory, named
from actuator.recipes.hardware.detect import MACHINES, Machine, cards, detect, spill_bound
from actuator.recipes.schema import ApplianceRecipe, parse_recipe

_GIB = 1024**3
_BATCH = "training.per_device_train_batch_size"
_STEPS = "training.gradient_accumulation_steps"
_CHECKPOINTS = "training.gradient_checkpointing"
_DTYPE = "training.dtype"
_OPTIM = "training.optim"
# What a vLLM engine takes of a GPU where nobody says: beside training, and on a GPU of its own.
TRL_VLLM_SHARE = 0.3
UNSLOTH_VLLM_SHARE = 0.5
SERVER_VLLM_SHARE = 0.80
_CACHE_BESIDE = int(1.5 * _GIB)
_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
_LATENT_ATTENTION = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")


class Way(NamedTuple):
    """One way to make a run fit: its settings by their places, and what it takes then."""

    name: str
    sets: dict[str, Any]
    size: str
    batch: int
    need: int


@dataclass(frozen=True)
class Fit:
    """How a run compares with the memory it has.

    ``verdict`` is ``fits``, ``fits_low_memory``, ``too_big`` or ``not_checked``, and ``reason`` says
    why nothing was compared, ``unknown`` why there is no estimate. ``room`` is what vLLM leaves of
    the smallest GPU's ``card``, and ``vllm`` why it cannot write the answers of this run here,
    where the recipe asks it to.
    """

    verdict: str
    reason: str = ""
    unknown: str = ""
    run: Any = None
    estimate: Any = None
    here: Any = None
    card: int | None = None
    vllm_share: float = 0.0
    vllm_whose: str = ""
    vllm: str = ""
    gpus: int = 1
    offload: bool = False
    mac: bool = False

    @property
    def room(self) -> int:
        return int((self.card or 0) * (1 - self.vllm_share))

    @property
    def fits(self) -> bool:
        return self.here is not None and self.here.need <= self.room

    @property
    def shared(self) -> bool:
        """Whether the GPUs share the model (FSDP2), and do not each hold it whole (DDP)."""
        return self.here is not None and self.here.route == "fsdp2"

    @property
    def against(self) -> str:
        """The memory it is held against, by name."""
        size = f"{self.card / _GIB:.1f} GiB"
        if self.mac:
            return f"the {size} of memory this Mac lets its graphics use"
        of = f"the smallest of the {self.gpus} GPUs" if self.gpus > 1 else "the GPU"
        left = f"the {1 - self.vllm_share:.0%} that {self.vllm_whose} leaves of "
        left = left if self.vllm_share else ""
        return f"{left}the {size} of {of} it trains on"

    @property
    def told(self) -> str:
        """``training takes about 9.1 GiB ..., within the 24.0 GiB of the GPU it trains on``."""
        if self.here is None:
            return self.reason
        where = "in this Mac's memory" if self.mac else self.here.where
        takes = "is spread over the GPUs and main memory"
        takes = takes if self.offload else f"takes {self.here.size} {where}"
        said = f"training {takes} by the memory estimate ({self.run.basis}), "
        said += f"{'within' if self.fits else 'more than'} {self.against}"
        if self.fits and not self.here.counted:
            said += "; what this model's activations take is found when training starts"
        return said

    def takes(self, sets: Mapping[str, Any]) -> bool:
        """Whether the rules let this recipe have ``sets`` too."""
        from actuator.recipes.compat import check

        known = {"gpus": self.gpus, "shares": self.shared, "offload": self.offload}
        now, then = (
            {finding.code for finding in check(recipe, looks_up=False, **known).blocking}
            for recipe in (self.run.recipe, self.run.recipe.having(sets))
        )
        return then <= now

    def levers(
        self,
        fixed: Collection[str] = (),
        takes: Callable[[Mapping[str, Any]], bool] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """What lowers the memory of the run, in the order in which it costs the least quality and
        speed: each with the settings that it changes, but for those in ``fixed``.

        ``takes`` says whether the recipe can have some settings; the rules do where it is left out.
        """
        run = self.run
        low = named.read("low-memory", run.s.engine)
        idle = [_OPTIM] * ("8bit" in run.optim) + ["quantization"] * bool(run.quantization)
        latent = (
            run.gguf and "deepseek" in str(run.gguf.get("arch") or run.model.model_type).lower()
        )
        streams = run.lora and not self.mac and self.gpus == 1
        found = {
            "checkpointing": {} if run.checkpoints else {_CHECKPOINTS: True},
            "low-memory": {path: value for path, value in low.items() if path not in idle},
            "attention": {"lora.targets": _LATENT_ATTENTION if latent else _ATTENTION},
            "lora": {} if run.lora else {"lora": {}, _DTYPE: None},
            "bfloat16": {_DTYPE: "bfloat16", "training.device": "cuda"},
            "offload-layers": {"training.offload_layers": "auto"} if streams else {},
        }
        if not run.gguf:
            del found["attention"]
        if run.lora or self.mac or run.dtype != "float32":
            del found["bfloat16"]
        works: dict[str, dict[str, Any]] = {}
        for name, sets in found.items():
            sets = {k: v for k, v in sets.items() if k not in fixed and run.recipe.setting(k) != v}
            alone = [{path: value} for path, value in sets.items()]
            for part in alone if name == "low-memory" else [sets]:
                with contextlib.suppress(ActuatorRefusal):
                    if part and (takes or self.takes)(part):
                        works.setdefault(name, {}).update(part)
        if "attention" in works:
            works["attention"].update(works.get("low-memory", {}))
        return works

    def _batches(self, fixed: Collection[str] = ()) -> list[int]:
        """The batches that divide the one asked for, the largest first.

        Where a run fits but for its activations, which are not known, that is only the smallest.
        """
        run = self.run
        args = run.recipe.trainer_args
        stays = {_BATCH, _STEPS} & {*fixed} or args.get("auto_find_batch_size")
        stays = stays or run.kind in ("embed", "rerank") or args.get("steps_per_generation")
        least = run.batch if stays else 2 if run.kind == "kto" else 1
        found = [n for n in range(run.batch, 0, -1) if run.batch % n == 0 and n >= least]
        return found[-1:] if self.fits and not self.here.counted else found

    def way(
        self, name: str, sets: Mapping[str, Any], fixed: Collection[str] = (), **on: Any
    ) -> Way | None:
        """The run with ``sets``, at the largest batch that fits, if any does.

        A smaller batch adds up more of them, so that each step still learns from as many rows.
        ``on`` are other ``gpus``, another ``card`` or ``offload``.
        """
        run = self.run
        where = {"gpus": self.gpus, "card": self.card, "offload": self.offload, **on}
        rows = run.batch * (run.s.gradient_accumulation_steps or 1) * self.gpus
        for batch in self._batches(fixed):
            smaller = {_BATCH: batch, _STEPS: max(1, rows // (batch * where["gpus"]))}
            changed = {**sets, **(smaller if batch < run.batch else {})}
            try:
                here = memory.share(memory.estimate(run.having(changed)), **where)
            except memory.Unavailable:
                return None
            if here.need <= int(where["card"] * (1 - self.vllm_share)):
                return Way(name, changed, here.size, batch, here.need)
        return None

    def ways(self, fixed: Collection[str] = (), **by: Any) -> Iterator[Way]:
        """What makes the run fit, the least cost in quality and speed first; see :meth:`levers`."""
        if self.here is None or (self.fits and self.here.counted):
            return
        levers = {} if self.fits else self.levers(fixed, **by)
        for name, sets in {"batch": {}, **levers}.items():
            way = self.way(name, sets, fixed)
            if way and way.sets:
                yield way


def fit(
    recipe: ApplianceRecipe,
    machine: Machine | None = None,
    *,
    gpus: int = 1,
    offload: bool = False,
    config: Mapping[str, Any] | None = None,
    **known: Any,
) -> Fit:
    """Whether ``recipe`` trains in the memory of ``machine``, or of this computer.

    ``known`` are ``strict``, for a strict check the recipe does not name, and ``read_hub``.
    """
    machine = machine or detect()
    s = recipe.trainer_settings
    mac = machine.kind == "mps"
    gpus = 1 if mac else gpus
    run = e = None
    silent = unknown = ""
    try:
        run = memory.load(recipe, config=config, device=machine.kind, **known)
        e = memory.estimate(run)
    except memory.Unavailable as why:
        unknown = str(why)
        silent = f"there is no memory estimate ({why})"
    found = Fit("not_checked", silent, unknown, run, e, gpus=gpus, offload=offload, mac=mac)
    target = s.device or ("mps" if s.engine == "mlx" else machine.kind)
    if target == "cpu" or target != machine.kind:
        why = (
            "training on the processor, whose memory is not checked"
            if target == "cpu"
            else f"training targets {target}, not this computer ({machine.kind})"
        )
        return replace(found, reason=why)
    sizes = cards(machine, gpus, limit_gb=s.vram_limit_gb)
    card = None if None in sizes else min(sizes, default=None)
    if card is None:
        silent = "this Mac did not say how much memory its graphics may use"
        if not mac:
            silent = "the graphics card did not say how much memory it has"
        elif not any(map(importlib.util.find_spec, ("mlx", "torch"))):
            silent = "the memory of this Mac's graphics is known once the training engine is here"
    if card is None or unknown:
        return replace(found, reason=silent, card=card, vllm=silent)
    vllm = {} if mac or not s.use_vllm else _vllm(run, e, machine, card, gpus)
    here = memory.share(e, gpus, card, offload=offload)
    found = replace(found, here=here, card=card, **vllm)
    if found.fits:
        return replace(found, verdict="fits" if here.counted else "not_checked")
    low = found.levers().get("low-memory")
    way = low and found.way("low-memory", low)
    fits_low = way and way.batch == run.batch
    return replace(found, verdict="fits_low_memory" if fits_low else "too_big")


def _vllm(run: Any, e: Any, machine: Machine, card: int, gpus: int) -> dict[str, Any]:
    """What the vLLM that writes a run's answers takes of the training GPU, and why it cannot."""
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm, is_dedicated_vllm_server
    from actuator.recipes.compat import sharing_for

    s = run.s
    said = run.recipe.trainer_args.get("vllm_gpu_memory_utilization")
    beside = is_colocated_vllm(s.use_vllm, s.vllm_mode)
    if beside and sharing_for(run.recipe, gpus=gpus) == "shared":
        need = e.weights + e.frozen + e.optimizer + e.overhead + _CACHE_BESIDE
        takes = f"training and vLLM need {need / _GIB:.1f} GiB with one copy of the weights"
        why = f"{takes}, more than the GPU's {card / _GIB:.1f} GiB"
        return {} if need <= card else {"vllm": why}
    unsloth = s.engine == "unsloth"
    share = said or (UNSLOTH_VLLM_SHARE if unsloth else TRL_VLLM_SHARE)
    found = {"vllm_share": share, "vllm_whose": "Unsloth's vLLM" if unsloth else "vLLM"}
    if not beside:
        found = {}
        share = said or SERVER_VLLM_SHARE
    if is_dedicated_vllm_server(s.vllm_mode):
        card = cards(machine, len(machine.gpu_ids) or gpus)[-1] or 0
    room = int(card * share)
    copy = memory.weights(run.config, quantization=run.quantization)
    if copy > room:
        takes = f"vLLM's copy of the model takes {copy / _GIB:.1f} GiB"
        found["vllm"] = f"{takes}, more than its {room / _GIB:.1f}"
    return found


# The models Actuator lists


def pinned(entry: Mapping[str, Any]) -> str:
    """The name of a listed model, with its revision."""
    return f"{entry['id']}@{entry['revision']}" if entry.get("revision") else str(entry["id"])


def listed(machine: Machine) -> list[dict[str, Any]]:
    """The models Actuator lists for a computer of this kind, the largest first."""
    raw = json.loads(resources.files("actuator.ui").joinpath("models.json").read_text())
    known = (e for e in raw.get("models", ()) if machine.kind in e.get("hardware", ()))
    return sorted(known, key=lambda e: e.get("parameters", 0), reverse=True)


def _usual(machine: Machine) -> ApplianceRecipe:
    engine = "mlx" if machine.kind == "mps" else "actuator"
    training = {"engine": engine, "per_device_train_batch_size": 1}
    said = {"transform": {"kind": "sft", "dataset": "yours"}, "lora": {}, "training": training}
    return parse_recipe({"model": "listed", "budget": {"steps": 1}, **said})


def fits(
    machine: Machine, recipe: ApplianceRecipe | None = None, *, gpus: int = 1, strict: bool = False
) -> list[dict[str, Any]]:
    """Every listed model, largest first, and whether ``recipe`` or a plain run trains it here."""
    recipe = recipe or _usual(machine)
    rows = []
    for entry in listed(machine):
        spec = pinned(entry)
        mine = recipe.model_copy(update={"model": spec})
        found = fit(mine, machine, gpus=gpus, strict=strict, read_hub=machine.kind != "cpu")
        verdict = found.verdict
        why = found.told
        if verdict in ("too_big", "fits_low_memory"):
            verdicts = {"batch": "fits", "low-memory": "fits_low_memory"}
            way = next((w for w in found.ways() if w.name in verdicts), None)
            verdict = verdicts.get(way and way.name)
            smaller = f" {way.batch} at a time" if way and way.batch < found.run.batch else ""
            how = "with Low Memory" if way and way.name == "low-memory" else "with"
            why += f"; {how}{smaller} it takes {way.size}" if way else ""
        if verdict is not None and strict and found.estimate:
            holds = spill_bound(cards(machine, gpus))
            if found.estimate.scoring > holds:
                verdict = None
                why = f"the strict check loads {found.estimate.scoring / _GIB:.1f} GiB in 16 bits"
        peak = found.here and round(found.here.need / _GIB, 1)
        row = {"id": entry["id"], "revision": entry["revision"], "fit": verdict or "too_big"}
        row |= {"peak_gib": peak, "reason": why, "downloaded": memory.downloaded(spec)}
        rows.append(row)
    return rows


def _trains(spec: str, method: str) -> bool:
    from actuator.adapters.loading import trains

    try:
        return trains(memory.read_config(spec), method) is not False
    except memory.Unavailable:
        return True


def default_model(
    machine: Machine, recipe: ApplianceRecipe | None = None, **asked: Any
) -> tuple[dict[str, Any] | None, str]:
    """The largest listed model that ``recipe`` or a plain run trains here, and why that one."""
    method = recipe.transform.kind if recipe else "sft"
    rows = [row for row in fits(machine, recipe, **asked) if _trains(pinned(row), method)]
    if not rows:
        return None, f"no model Actuator lists for {MACHINES[machine.kind]} trains these examples"
    entries = {entry["id"]: entry for entry in listed(machine)}
    found = next((row for row in rows if row["fit"] == "fits"), None)
    if found:
        gib = f" (about {found['peak_gib']:g} GiB)" if found["peak_gib"] else ""
        return entries[found["id"]], f"the largest listed model that fits here{gib}"
    last = rows[-1]
    why = "the smallest listed model, since this computer trains on its processor"
    if machine.kind != "cpu":
        low = any(row["fit"] == "fits_low_memory" for row in rows)
        more = "; a larger one fits with Low Memory (--low-memory)" if low else ""
        why = f"the smallest listed model, since none is known to fit ({last['reason']}){more}"
    return entries[last["id"]], why
