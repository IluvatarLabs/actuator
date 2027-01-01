"""What a run takes in memory: weights, adapters, optimizer, gradients and activations."""

from __future__ import annotations

import re
import textwrap
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from actuator.recipes.gguf_header import _GGUF_META
from actuator.recipes.memory.layout import (
    COUNTED,
    DTYPE_BYTES,
    Layout,
    layout,
)
from actuator.recipes.memory.lora_targets import (
    MLP_NAMES,
    experts_adapted,
    is_shared_backbone_targets,
    lora_targets,
)
from actuator.recipes.memory.settings import PAIRED, Load
from actuator.recipes.schema import offload_layers_active
from actuator.recipes.schema.fields import AFFINE_BITS
from actuator.recipes.traits import Unavailable, stored_as

GIB = 1024**3
NF4_BYTES = (4 + 8 / 64 + 32 / (64 * 256)) / 8
MXFP4_BYTES = 17 / 32
OVERHEAD = GIB
MLX_OVERHEAD = int(1.1 * GIB)
FUSE_SHARD = 5 * GIB
MPS_LEFT = 0.27
LOSS_CHUNK = 256
FSDP2_UNEXPLAINED = int(2.07 * GIB)
# Bytes for each score the loss of a method is worked out from. SimPO's were measured with TRL 1.14 on
# Qwen3-0.6B; ORPO's go through the same function, with the loss of the chosen answers beside it.
_LOGIT_BYTES = {
    "sft": 10,
    "simpo": 23,
    "orpo": 25,
    "distill": 40,
    "self_distill": 20,
    "sdpo": 20,
}
_LOGIT_BYTES_ON_A_MAC = {"orpo": 10}
_PLAIN_MLPS = ("fc1", "c_fc", "dense_h_to_4h")
_GATED_MLPS = ("gate_proj", "w1", "w3")


@dataclass(frozen=True)
class Estimate:
    """The bytes a run takes on one device, term by term.

    ``scoring`` is the peak of measuring the model and ``after`` the one of loading or saving it, both
    outside training. Of what several GPUs share, ``shards`` is divided among them and ``each`` stands
    on every one.
    """

    dtype: str
    weights: int
    frozen: int
    optimizer: int
    gradients: int
    activations: int | None
    overhead: int
    scoring: int
    after: int
    shards: int
    each: int
    host_ram: int = 0
    ssd_mmap: int = 0
    resident_layers: int = 0
    offloaded_layers: int = 0

    @property
    def floor(self) -> int:
        return self.weights + self.frozen + self.optimizer + self.gradients + self.overhead

    @property
    def training(self) -> int:
        """What training takes, or at least takes where the activations are not known."""
        return self.floor + (self.activations or 0)

    @property
    def peak(self) -> int:
        return max(self.training, self.scoring, self.after)


class Share(NamedTuple):
    """One GPU's part of a run. ``counted`` says whether the activations are in ``need``."""

    route: str
    need: int
    floor: int
    processes: int
    counted: bool

    @property
    def where(self) -> str:
        if self.route == "one":
            return "on the GPU"
        how = "DDP" if self.route == "ddp" else "FSDP2"
        return f"on each of the {self.processes} GPUs ({how})"

    @property
    def size(self) -> str:
        return f"{'about' if self.counted else 'at least'} {self.need / GIB:.1f} GiB"


def share(e: Estimate, gpus: int, card: int | None, *, offload: bool = False) -> Share:
    """One GPU's part of ``e``: all of it, or its FSDP2 shards when the whole does not fit."""
    counted = e.activations is not None
    if gpus <= 1:
        return Share("one", max(e.training, e.after), max(e.floor, e.after), 1, counted)
    if not offload and (card is None or e.training <= card):
        return Share("ddp", e.training, e.floor, gpus, counted)
    fixed = (0 if offload else e.shards // gpus) + e.each + FSDP2_UNEXPLAINED
    return Share("fsdp2", fixed + (e.activations or 0), fixed, gpus, counted)


# The model


def _weight_bytes(
    model: Layout,
    width: int,
    quantization: str | None,
    *,
    experts_4bit: bool | None = None,
    sharded: bool = False,
    packed: bool = False,
) -> int:
    """The linear layers at 4 bits when quantized, the routed experts as told, the rest whole."""
    held = 0 if quantization is None or model.mxfp4 else model.counts["linear"]
    experts = quantization is not None if experts_4bit is None else experts_4bit
    if experts and not model.stored4 and not sharded:
        held += model.counts["expert"]
    per = NF4_BYTES
    bits = AFFINE_BITS.get(quantization)
    if bits:  # and a scale and a shift for every 64 weights
        per = (bits + 2 * 16 / 64) / 8
    per = MXFP4_BYTES if packed else per
    return int(held * per + (model.parameters - held) * width)


def weights(
    config: Mapping[str, Any],
    *,
    quantization: str | None = None,
    dtype: str | None = None,
    sharded: bool = False,
    head: bool = True,
) -> int:
    """The bytes the checkpoint loads as; ``head=False`` leaves an output head out."""
    packed = config.get(_GGUF_META)
    if isinstance(packed, Mapping):
        return int(packed.get("total_bytes", 0))
    model = layout(config)
    if not head and COUNTED not in config:
        model = replace(model, parts=tuple(p for p in model.parts if p.name != "lm_head"))
    width = DTYPE_BYTES[dtype or model.dtype]
    return _weight_bytes(model, width, quantization, sharded=sharded)


def checkpoint_dtype(config: Mapping[str, Any]) -> str:
    return layout(config).dtype


def _base(run: Load, width: int) -> tuple[int, int]:
    """The bytes of the frozen or trained weights, whole on one GPU and as FSDP2 loads them."""
    model = run.model
    stored = stored_as(run.config)
    in_mlx = stored.method == "mlx"
    if not run.lora and (run.gguf or in_mlx or model.stored4):
        raise Unavailable("a checkpoint stored quantized trains LoRA adapters only (add lora: {})")
    if run.gguf:
        whole = int(run.gguf.get("total_bytes", 0))
        return whole, whole
    if in_mlx:
        held = model.counts["linear"] + model.counts["expert"]
        each = stored.bits / 8 + 4 / stored.group
        whole = int(held * each + (model.parameters - held) * width)
        return whole, whole
    how = {"experts_4bit": run.s.experts_in_4bit if run.lora else False}
    whole = _weight_bytes(model, width, run.quantization, **how, packed=_packs_experts(run))
    return whole, _weight_bytes(model, width, run.quantization, **how, sharded=True)


def _packs_experts(run: Load) -> bool:
    """Whether MXFP4 experts stay as they are stored under Actuator's own engine."""
    packs = run.model.mxfp4 and run.quantization == "nf4" and run.s.engine == "actuator"
    return packs and run.s.experts_in_4bit is not False


# What trains


def _adapter_features(run: Load) -> int:
    """The summed input and output widths of every module the adapter trains."""
    model = run.model
    lora = run.recipe.lora
    linear = [p for p in model.parts if p.kind == "linear"]
    if any(p.sides is None for p in linear):
        raise Unavailable(
            "the checkpoint stores its linear layers packed in bitsandbytes' 4 bits, which hides "
            "the shapes the adapter's size is counted from"
        )
    taken = lora_targets(
        {p.name for p in linear},
        lora.targets,
        model.model_type,
        model.architectures,
        router=run.kind == "grpo" and run.s.moe_router != "train",
    )
    total = sum(p.features for p in linear if p.name in taken)
    in_4bit = run.s.experts_in_4bit
    in_4bit = bool(run.quantization or run.gguf) if in_4bit is None else in_4bit
    held = in_4bit and not (model.stored4 or run.gguf)
    held = held and (not _packs_experts(run) or run.s.use_vllm)
    adapts = experts_adapted(lora.targets, lora.dropout, run.recipe.lora_args)
    if held or not adapts or is_shared_backbone_targets(lora.targets):
        return total
    wanted = MLP_NAMES if lora.targets == "all-linear" else MLP_NAMES & set(lora.targets)
    into = {"down_proj": {"down_proj"}, "gate_up_proj": MLP_NAMES - {"down_proj"}}
    for leaf, features in model.expert_features.items():
        if leaf in MLP_NAMES and wanted & into.get(leaf, {leaf, "gate_up_proj"}):
            total += features
    return total


def _saved_whole(run: Load) -> tuple[int, int]:
    """The parameters that train whole beside an adapter, and those untied from the embedding."""
    if not run.kept_whole:
        return 0, 0
    ends = "|".join(map(re.escape, run.kept_whole))
    modules = run.model.modules
    kept = {n: k for n, k in modules.items() if re.search(rf"(?:{ends})(?:\.|$)", n)}
    if run.kind == "reward":
        kept = {n: k for n, k in kept.items() if not n.endswith("lm_head")}
    unties = run.model.counts["tied"] and run.kind != "reward" and not run.gguf
    unties = unties and run.model.embedding in kept.values()
    return sum(kept.values()), run.model.embedding if unties else 0


def _graft_parameters(run: Load) -> int:
    leaves = {name.rpartition(".")[2] for name in run.model.modules}
    plain = leaves & {*_PLAIN_MLPS} and not leaves & {*_GATED_MLPS}
    return 2 * (2 if plain else 3) * run.model.layers * run.model.hidden * run.branch


def _actgra(run: Load) -> tuple[int, int]:
    """ActGRA's gradients and state: a rank-r projection of each linear layer's update."""
    rank = run.s.actgra_rank or 128
    norms = (2 * run.model.layers + 1) * run.model.hidden
    gradients = norms * 4
    state = norms * 12
    linear = 0
    for part in run.model.parts:
        if part.kind in ("linear", "expert") and part.sides:
            wide, out = part.sides
            r = min(rank, wide, out)
            linear += part.count
            gradients += part.times * out * r * 4
            state += part.times * (out * r * 2 + out * 4 + wide * r * 2)
    return gradients, state + int(linear * (1.0 if run.s.actgra_remainder_bits == 8 else 0.5))


def _activations(run: Load, width: int) -> tuple[int, int, int]:
    """Activation bytes at the peak, and its two contenders: one layer's work and the loss."""
    model = run.model
    flow = model.flow
    torch = not run.mlx
    quantized = bool(run.quantization or run.gguf)
    merges = run.lora and run.s.lora_merge_aware == "bf16" and torch
    tokens = run.batch * (2 if run.kind in PAIRED else 1) * run.s.max_length
    layer = 16 * model.hidden + 10 * flow.heads + 8 * flow.active + 4 * flow.per_layer_input
    layer = layer * width // 2
    layer += 4 * flow.adapted_in if run.lora and not quantized and width == 2 and torch else 0
    layer += flow.adapted_in * width if merges else 0
    working = layer * tokens
    working += model.largest * width if quantized and torch else 0
    working += model.largest * (width + 4) if merges else 0
    if run.kind == "reward" or run.streams_loss:
        loss = 0
    elif run.kind == "sft" and run.mlx:
        loss = min(tokens, LOSS_CHUNK) * model.vocab * max(width, 2) * 2
    elif run.takes_loss_in_parts:
        loss = 5 * LOSS_CHUNK * model.vocab * 4
    else:
        known = _LOGIT_BYTES_ON_A_MAC if run.mlx else _LOGIT_BYTES
        loss = known.get(run.kind, 8) * tokens * model.vocab
    streams = offload_layers_active(run.s.offload_layers) and not (run.branch or run.actgra)
    if run.s.activation_offloading or streams:
        return max(working, loss), working, loss
    if run.checkpoints:
        alive = model.layers * tokens * (model.hidden + flow.per_layer_input) * width
        return alive + max(working, loss), working, loss
    return model.layers * layer * tokens + loss, 0, loss


# Where it stands


@dataclass
class _Placed:
    gpu: int
    ram: int = 0
    ssd: int = 0
    resident: int = 0
    streamed: int = 0


def resident_layers(
    sizes: Sequence[int], asked: str | int, budget: int, forced: Collection[int] = ()
) -> set[int]:
    """Layer indices that stay on the GPU for the whole run."""
    everyone = set(range(len(sizes)))
    pinned = set(forced)
    if asked == "none" or (asked == "auto" and not pinned and 0 < budget and sum(sizes) <= budget):
        return everyone
    if isinstance(asked, int):
        last_first = sorted(everyone - pinned, reverse=True)
        return everyone - pinned - set(last_first[: max(0, asked - len(pinned))])
    room = budget - 2 * max(sizes, default=0)
    resident: set[int] = set()
    for i in sorted(everyone - pinned):
        if sizes[i] <= room:
            resident.add(i)
            room -= sizes[i]
    return resident


def _place(run: Load, fixed: int, layers: list[int], other: int) -> _Placed:
    """Put the frozen tables and the layers that do not fit the GPU in host memory, then disk."""
    from actuator.recipes import hardware

    tables = int(run.gguf.get("frozen_table_bytes", 0))
    streams = offload_layers_active(run.s.offload_layers)
    held = _Placed(fixed + sum(layers) + tables, resident=len(layers))
    if not streams and not tables:
        return held
    host = hardware.host_memory()
    card = next(iter(hardware.cards(hardware.detect(), 1, limit_gb=run.s.vram_limit_gb)), None)
    where = run.s.engram_offload or ("auto" if run.gguf else "gpu")
    if where == "auto":
        small = card is not None and tables <= int(card * 0.05)
        where = "gpu" if small else "ssd" if host is None or tables > host // 2 else "ram"
    if tables and where in ("ram", "ssd"):
        setattr(held, where, tables)
        held.gpu -= tables
    if not streams:
        return held
    fixed = held.gpu - sum(layers)
    budget = -1 if card is None else int(card * 0.90) - fixed - other
    kept = resident_layers(layers, run.s.offload_layers, budget)
    held.resident = len(kept)
    held.streamed = len(layers) - held.resident
    if held.streamed:
        away = sum(layers[i] for i in range(len(layers)) if i not in kept)
        ram = away if host is None else min(away, max(0, int(host * 0.75) - held.ram))
        held.ram += ram
        held.ssd += away - ram
        held.gpu = fixed + sum(layers[i] for i in kept) + 2 * max(layers)
    return held


def _outside(run: Load, *, base: int, whole: int, largest: int, width: int) -> tuple[int, int]:
    """The run's fixed overhead, and the peak of loading or scoring outside training on a Mac."""
    if run.mlx:
        after = whole + (min(whole, FUSE_SHARD) if run.fuses else 0) + MLX_OVERHEAD
        if run.scores_strictly:
            wider = DTYPE_BYTES["float32"] / width
            loaded = int(whole * wider)
            scored = loaded + int(largest * wider) + OVERHEAD + int(loaded * MPS_LEFT)
            after = max(after, scored)
        return MLX_OVERHEAD, after
    if (run.s.device or run.device) == "mps":
        overhead = OVERHEAD + int(base * MPS_LEFT)
        return overhead, base + largest + overhead
    return OVERHEAD, 0


def _layers(run: Load, base: int, width: int) -> tuple[int, list[int]]:
    """The bytes that belong to no layer, and those of each layer."""
    model = run.model
    if run.gguf:
        sizes = run.gguf.get("layer_bytes") or {}
        layers = [int(sizes.get(i, 0)) for i in range(model.layers)]
        return int(run.gguf.get("non_layer_bytes", 0)), layers
    ends = model.embedding * width * (1 if model.counts["tied"] else 2)
    layers = [(base - min(base, ends)) // model.layers] * model.layers
    return base - sum(layers), layers


def estimate(run: Load) -> Estimate:
    """What a run holds on one device, term by term."""
    model = run.model
    width = DTYPE_BYTES[run.dtype]
    base, sharded = _base(run, width)
    saved, untied = _saved_whole(run)
    unpacked = (run.quantization is not None and not model.mxfp4) or run.gguf
    if run.lora:
        trained = run.recipe.lora.r * _adapter_features(run)
        each = 4 if run.mlx or not unpacked else 2
    else:
        trained = _graft_parameters(run) if run.branch else model.parameters
        each = 4 if run.branch and run.dtype == "float16" and not run.mlx else width
    beside = trained if run.lora or run.branch else 0
    extra = beside * each + saved * width
    if run.actgra:
        gradients, optimizer = _actgra(run)
    else:
        gradients = trained * each * (2 if run.branch else 1) + saved * width
        optimizer = trained * 8 if run.branch else 2 * gradients
        if "8bit" in run.optim and not run.mlx and not run.branch:
            optimizer = 2 * (trained + saved)
    whole = base if run.gguf else model.parameters * width
    largest = max(model.modules.values()) * width
    overhead, after = _outside(run, base=base, whole=whole, largest=largest, width=width)
    fixed, layers = _layers(run, base, width)
    known = model.flow is not None
    activations, working, loss = _activations(run, width) if known else (0, 0, 0)
    placed = _place(run, fixed, layers, extra + gradients + optimizer + activations + overhead)

    # What FSDP2 gathers on every GPU: two layers at work, or the head beside one.
    rest = model.parameters - model.counts["linear"] - model.counts["expert"]
    unit = max(layers) if run.gguf else (sharded - rest * width) // model.layers
    unit += beside * each // model.layers
    head = model.embedding * width
    gathered = max(working + 2 * unit, loss + head + unit) - max(working, loss)
    reference = placed.gpu if run.keeps_reference else 0
    scored_first = run.kind == "dpo" and not run.lora and not run.keeps_reference
    strict = (placed.gpu if run.gguf else (model.parameters + untied) * width) + overhead
    others = run.teachers + reference
    return Estimate(
        dtype=run.dtype,
        weights=placed.gpu + extra,
        frozen=others + run.reward_models,
        optimizer=optimizer,
        gradients=gradients,
        activations=activations if known else None,
        overhead=overhead,
        scoring=strict if run.scores_strictly else (whole if run.mlx else placed.gpu) + overhead,
        after=after,
        shards=placed.gpu
        + extra
        + max(sharded - base, 0)
        + others
        + (placed.gpu if scored_first else 0)
        + optimizer
        + gradients,
        each=run.reward_models + overhead + gathered,
        host_ram=placed.ram,
        ssd_mmap=placed.ssd,
        resident_layers=placed.resident,
        offloaded_layers=placed.streamed,
    )


# In words


def outside(run: Load) -> str:
    """What holds the memory counted outside the training loop, in words."""
    if not run.mlx:
        return "loading the model, which is read on the CPU and moved to this Mac's GPU"
    bits = 32 if run.scores_strictly else 16
    if run.fuses:
        return f"merging the adapter into a 16-bit copy and scoring both models in {bits} bits"
    return f"scoring the model before and after training in {bits} bits"


def _terms(run: Load, e: Estimate) -> list[tuple[int, str]]:
    unit = "answer" if run.writes_answers else "example"
    beside = {"teacher": run.teachers, "reward model": run.reward_models}
    beside["original model"] = run.keeps_reference
    trains = "the model and its adapter" if run.lora else "the model"
    kept = f"the frozen {' and '.join(name for name, on in beside.items() if on)}"
    rows = [
        (e.weights, trains),
        (e.frozen, kept),
        (e.optimizer, "the optimizer"),
        (e.gradients, "gradients"),
        (e.activations or 0, f"activations, every {unit} at {run.s.max_length} tokens"),
        (e.overhead, "the runtime"),
    ]
    aside = {"main memory": e.host_ram, "the disk": e.ssd_mmap}
    rows += [(size, f"in {where}, streamed to the GPU") for where, size in aside.items()]
    outer = max(e.scoring, e.after)
    said = outside(run) if run.mlx or e.after else "scoring the saved 16-bit model"
    rows += [(outer, f"at another time: {said}")] if outer > e.training else []
    return [(size, words) for size, words in rows if size]


def summary(found: Any) -> dict[str, Any]:
    """The peak, what it is made of and what would lower it; or why there is no estimate.

    ``found`` is what :func:`~actuator.recipes.hardware.fit` says of the run.
    """
    run = found.run
    e = found.estimate
    if e is None:
        why = f"no estimate here: {found.unknown}"
        return {"peak_gib": None, "basis": why, "terms": [], "toggles": []}
    levers = found.levers()
    ways = [(k, v, {k: v}) for sets in levers.values() for k, v in sets.items()]
    toggles = [way for at, way in enumerate(ways) if way not in ways[:at]]
    low = levers.get("low-memory", {})
    if len(low) > 1:
        toggles.append(("recipe", "low-memory", low))
    peaks = [(k, v, estimate(run.having(sets)).peak) for k, v, sets in toggles]
    unknown = "" if e.activations is not None else ", without its activations, which are not known"
    return {
        "peak_gib": round(e.peak / GIB, 1),
        "basis": f"{run.basis} in {e.dtype}{unknown}",
        "terms": [{"gib": round(size / GIB, 1), "what": what} for size, what in _terms(run, e)],
        "toggles": [
            {"key": key, "value": value, "peak_gib": round(peak / GIB, 1)}
            for key, value, peak in peaks
            if peak < e.peak
        ],
        "host_ram_bytes": e.host_ram,
        "ssd_mmap_bytes": e.ssd_mmap,
        "resident_layers": e.resident_layers,
        "offloaded_layers": e.offloaded_layers,
    }


def describe(found: Any) -> str:
    """The estimate as the comment that ``actuator train --dry-run`` prints over a recipe."""
    told = summary(found)
    if told["peak_gib"] is None:
        said = [f"Memory: {told['basis']}. The run proceeds as written."]
    else:
        least = "at least" if "not known" in told["basis"] else "about"
        said = [
            f"Memory (an estimate, not a measurement): {least} {told['peak_gib']} GiB at its peak"
        ]
        said[0] += f", for {told['basis']}."
        said += [f"  {row['gib']:5.1f} GiB  {row['what']}" for row in told["terms"]]
        said += ["What would lower the peak:"] if told["toggles"] else []
        for row in told["toggles"]:
            asked = f"{row['key']}: {str(row['value']).lower()}"
            asked = f"all of these (--{row['value']})" if row["key"] == "recipe" else asked
            said.append(f"  {row['peak_gib']:5.1f} GiB  {asked}")
    lines = [line for text in said for line in textwrap.wrap(text, 96, drop_whitespace=False)]
    return "\n".join(f"# {line}" for line in lines) + "\n\n"
