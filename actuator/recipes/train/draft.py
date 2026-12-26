"""A recipe being written: each line with its value, its reason, and who asked for it.

``actuator train`` starts one from a command and :func:`complete` from a recipe file. What is written
first stays: what the user typed, then the named recipes, the engine and the method's defaults.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

from actuator import engine
from actuator.adapters.mlx import mlx_unavailable
from actuator.recipes import hardware, memory, named
from actuator.recipes.hardware import Machine
from actuator.recipes.plan import auto_rate
from actuator.recipes.registry import find_block
from actuator.recipes.schema import (
    BY_TRL,
    FAST_PATH_PARTS,
    HEADS,
    TRAINED,
    VECTORS,
    ApplianceRecipe,
    parse_recipe,
    put,
)
from actuator.recipes.schema.fields import HARBOR
from actuator.recipes.schema.places import every_setting, leaves
from actuator.recipes.train.render import Note, note

ENGINE = "training.engine"
LIGER = "training.use_liger_kernel"
PADDING_FREE = "training.padding_free"
VLLM = "training.use_vllm"
VLLM_MODE = "training.vllm_mode"
_DATASET = "transform.dataset"
_LENGTH = "training.max_length"
_BATCH = "training.per_device_train_batch_size"
_ADDED = "training.gradient_accumulation_steps"
_RATE = "training.learning_rate"
_WARMUP = "training.warmup_ratio"
# Who writes the lines that nobody typed, and whose gives way first.
_YIELDS = ("lever", "named", "default", "engine", "fit")


class Line(NamedTuple):
    value: Any
    why: str = ""
    by: str = "typed"


@cache
def _order() -> dict[str, int]:
    return {path: at for at, path in enumerate(every_setting())}


def _place(path: str) -> int:
    """Where a line stands in a recipe; an option of a library stands with the library's."""
    while path and path not in _order():
        path = path.rpartition(".")[0]
    return _order().get(path, 0)


@dataclass
class Draft:
    """``source`` is the kind of data, by which a named recipe may differ, ``known`` what the memory
    estimate is told, and ``rows`` the file on this computer that holds the rows. ``shares`` says
    the model is too large for one GPU, so that they share it."""

    kind: str
    machine: Machine
    gpus: int = 1
    offload: bool = False
    shares: bool = False
    source: str = "rows"
    known: dict[str, Any] = field(default_factory=dict)
    rows: Path | None = None
    lines: dict[str, Line] = field(default_factory=dict)
    left_out: dict[str, str] = field(default_factory=dict)
    notes: list[Note] = field(default_factory=list)

    # Writing it

    def add(self, path: str, value: Any, why: str = "", by: str = "typed") -> None:
        """A line, unless there is one already or it was left out for a reason."""
        if path not in self.lines and path not in self.left_out:
            self.lines[path] = Line(value, why, by)

    def change(self, path: str, value: Any, why: str, by: str = "fit") -> None:
        self.left_out.pop(path, None)
        self.lines[path] = Line(value, why, by)

    def leave_out(self, path: str, why: str) -> None:
        self.lines.pop(path, None)
        self.left_out[path] = why

    # Reading it

    def value(self, path: str, default: Any = None) -> Any:
        return self.lines[path].value if path in self.lines else default

    def typed(self, path: str) -> bool:
        return path in self.lines and self.lines[path].by == "typed"

    def chosen(self, path: str) -> bool:
        """Whether a named recipe wrote the line, which gives way then."""
        return path in self.lines and self.lines[path].by == "named"

    @property
    def engine(self) -> str | None:
        return self.value(ENGINE)

    @property
    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {}
        for path in sorted(self.lines, key=_place):
            put(doc, path, copy.deepcopy(self.lines[path].value))
        return doc

    @property
    def reasons(self) -> dict[str, str]:
        return {path: line.why for path, line in self.lines.items()}

    def recipe(self) -> ApplianceRecipe:
        return parse_recipe(self.document)

    def with_rows(self) -> ApplianceRecipe:
        """The recipe on the rows as they lie on this computer, for the rules that look at them."""
        recipe = self.recipe()
        return recipe.having({_DATASET: str(self.rows)}) if self.rows else recipe

    # Fitting it together

    def findings(self) -> tuple[Any, ...]:
        """What the rules say of it on this computer."""
        from actuator.recipes.compat import check

        known = {"machine": self.machine, "shares": self.shares, "offload": self.offload}
        recipe = self.with_rows()
        return check(recipe, gpus=self.gpus, chooses=True, looks_up=False, **known).findings

    def settle(self) -> str:
        """Leave out what cannot stand beside what was asked for.

        The answer is why the Mac's engine cannot train this run, since another one starts from
        other settings. What was typed stays: if it clashes, the run is refused before it starts.
        """
        while True:
            free = next(filter(None, map(self._gives_way, self.findings())), None)
            if not free:
                break
            path = min(free, key=lambda one: _YIELDS.index(self.lines[one].by))
            if path == ENGINE:
                return free[path]
            self.leave_out(path, free[path])
        return ""

    def _gives_way(self, finding: Any) -> dict[str, str]:
        """The lines nobody typed that a finding is about, each with why it cannot stand."""
        return {
            path: why
            for path, why in finding.facts.get("gives_way", {}).items()
            if path in self.lines and not self.typed(path)
            if path != ENGINE or self.engine == "mlx"
        }

    def trying(self, sets: Mapping[str, Any], **on: Any) -> Draft:
        """This draft with other values for some lines, to ask whether they work."""
        lines = {"lines": dict(self.lines), "left_out": dict(self.left_out), "notes": []}
        tried = replace(self, **lines, **on)
        for path, value in sets.items():
            tried.change(path, value, "")
        return tried

    def fitted(self) -> hardware.Fit:
        how = {"gpus": self.gpus, "offload": self.offload, **self.known}
        return hardware.fit(self.recipe(), self.machine, **how)


# The lines that nobody asked for


def _mac_refuses(draft: Draft) -> str | None:
    return mlx_unavailable(draft.with_rows(), read_hub=draft.known.get("read_hub", True))


def filled(
    start: Draft,
    names: Sequence[str] = (),
    *,
    refuses: Callable[[Draft], str | None] = _mac_refuses,
) -> Draft:
    """The draft with every line that ``start`` leaves to Actuator.

    ``names`` are the named recipes of a command. ``refuses`` says why the Mac's own engine cannot
    train the run; then it starts again with PyTorch's, whose settings differ.
    """
    because = ""
    while True:
        lines = {"lines": dict(start.lines), "left_out": dict(start.left_out)}
        draft = replace(start, **lines, notes=[*start.notes])
        chooses = bool(names) or ENGINE not in draft.lines
        _choose_engine(draft, because)
        _add_named(draft, names)
        why = draft.settle()
        if chooses:
            _add_levers(draft)
            _add_device(draft)
        _add_defaults(draft)
        why = why or draft.settle()
        if draft.engine == "mlx" and not draft.typed(ENGINE):
            why = why or refuses(draft)
        if because or not why:
            alone = because and engine.unavailable("trl") and not engine.unavailable("mlx")
            if alone and not any(finding.is_blocking for finding in draft.findings()):
                said = f"The Mac engine cannot train this run: {because}. PyTorch's can, and is not"
                raise engine.missing(f"{said} installed", "trl")
            return draft
        because = why.removesuffix(".")
        said = f"this run trains with the general engine, not the Mac one: {because}"
        start.notes.append(note(said))


def _choose_engine(draft: Draft, refused: str) -> None:
    """The engine that trains here; ``refused`` is why the Mac's own cannot train this run."""
    if draft.kind not in TRAINED:
        return
    kind = draft.machine.kind
    if refused:
        draft.add(ENGINE, "trl", f"the Mac engine cannot train this run: {refused}", "engine")
    elif kind == "cuda":
        why = f"Actuator's fast path for NVIDIA GPUs ({', '.join(FAST_PATH_PARTS)})"
        own = "Actuator's own trainer for this method, on PyTorch"
        draft.add(ENGINE, "actuator", why if draft.kind in BY_TRL else own, "engine")
    elif kind == "mps" and "mlx" in find_block(draft.kind).engines and not _placed(draft):
        draft.add(ENGINE, "mlx", "MLX, made for Apple's processors", "engine")
    else:
        draft.add(ENGINE, "trl", "the general engine, which runs on any computer", "engine")


_DEVICE = "training.device"
_DTYPE = "training.dtype"


def _placed(draft: Draft) -> bool:
    """Whether the user says where or in which numbers it trains, which the Mac engine decides."""
    return bool(draft.value(_DEVICE) or draft.value(_DTYPE))


def _add_named(draft: Draft, names: Sequence[str]) -> None:
    """The settings of the named recipes that this method reads and this computer can use."""
    lasts = any(path in draft.lines for path in named.LENGTHS)
    for name in names:
        for path, value in named.read(name, draft.kind, draft.engine, draft.source).items():
            one = every_setting()[path]
            if draft.kind in one.methods and not (lasts and path in named.LENGTHS):
                draft.add(path, value, f"{name}: {one.field.description}", "named")
            elif draft.kind not in one.methods and name != named.DEFAULT:
                unread = f"--{name} sets it, and {draft.kind} has no use for it"
                draft.left_out.setdefault(path, unread)
    whole = draft.kind in VECTORS and "quantization" not in draft.lines  # those train all weights
    if names and draft.kind not in HEADS and not whole:
        draft.add("lora", {}, "", "default")


def _add_device(draft: Draft) -> None:
    """The graphics of a Mac, for an engine that would train on its processor."""
    trains = draft.kind in TRAINED and draft.engine != "mlx"
    trains = trains or (draft.kind in HEADS and _placed(draft))
    if draft.machine.kind != "mps" or not trains:
        return
    found = engine.mps_available()
    if found is False:
        return
    where = f"this Mac's GPU{'' if found else ', if PyTorch finds it'}"
    draft.add(_DEVICE, "mps", where, "engine")
    exact = "what this Mac's GPU repeats exactly at a fixed seed"
    draft.add(_DTYPE, "float32", exact, "engine")


def _add_levers(draft: Draft) -> None:
    """What makes Actuator's engine fast and safe, where the method and the model allow it."""
    if draft.kind in BY_TRL and draft.engine != "mlx":
        draft.add("control.safety.interlock", True, "stops a step with broken gradients", "lever")
    if draft.machine.kind != "cuda" or draft.engine == "unsloth":
        return
    levers = {"dpo": [LIGER], "grpo": [LIGER]}
    if draft.engine == "actuator":
        levers["sft"] = [PADDING_FREE, LIGER]
    for path in levers.get(draft.kind, ()):
        draft.add(path, True, every_setting()[path].field.description, "lever")


def _add_defaults(draft: Draft) -> None:
    """The method's defaults, and room for the many turns of a task."""
    harness = draft.value("transform.harness")
    if draft.kind == "grpo" and (harness or draft.source in ("tasks", "environment")):
        cards = hardware.cards(draft.machine, draft.gpus) if draft.machine.kind == "cuda" else []
        small = any(card is not None and card < 20 * memory.GIB for card in cards)
        length = 2048 if not harness else 8192 if small else 16384
        draft.add(_LENGTH, length, "room for the calls and answers of a task", "default")
        if not harness:
            calls = "trainer_args.max_tool_calling_iterations"
            draft.add(calls, 25, "so that every task ends", "default")
    if draft.engine == "actuator" and "model_args.attn_implementation" in draft.lines:
        own = "you chose how the model attends (model_args.attn_implementation)"
        draft.add("engine_args.fast_attention", False, own, "default")
    for path, (value, why) in draft.recipe().defaults.items():
        if path != _RATE or draft.value("training.lr_mode") != "auto":
            draft.add(path, value, why, "default")
    if draft.value(PADDING_FREE) and draft.engine != "actuator":
        cut = draft.lines.get(_LENGTH)
        if draft.typed(PADDING_FREE) and cut and cut.by == "default":
            draft.leave_out(_LENGTH, "without padding, this engine cuts no example")
            said = "examples are not cut to a length, so shorten any longer than the model can read"
            draft.notes.append(note(said, " (--packing or --no-padding-free keeps a length)"))
    _no_warmup(draft)


def add_length(draft: Draft, rows: int, shape: str = "") -> None:
    """The passes over the rows as a fixed number of steps, and the rates that depend on it."""
    steps, epochs = named.LENGTHS
    if rows and epochs in draft.lines and not draft.value("training.packing"):
        count, sum_of = draft.recipe().steps_over(rows, processes=draft.gpus, shape=shape)
        by = draft.lines.pop(epochs).why.partition(":")[0]
        draft.add(steps, count, f"{by}: {sum_of}")
    _no_warmup(draft)
    if draft.value("training.lr_mode") == "auto":
        rate, why = auto_rate(draft.recipe(), draft.gpus)
        draft.add(_RATE, rate, why, "default")


def _no_warmup(draft: Draft) -> None:
    if draft.value(named.LENGTHS[0]) == 1 and not draft.typed(_WARMUP):
        draft.change(_WARMUP, 0.0, "a warmup over the only step would train it at a rate of 0")


def complete(
    recipe: ApplianceRecipe,
    machine: Machine | None = None,
    *,
    gpus: int = 1,
    read_hub: bool = True,
) -> ApplianceRecipe:
    """A recipe with the lines it leaves out, as ``actuator train`` would write them, and why."""
    known = {"read_hub": read_hub}
    start = Draft(recipe.transform.kind, machine or hardware.detect(), gpus, known=known)
    for path, value in leaves(recipe.model_dump(exclude_unset=True)):
        start.add(path, value)
    if start.kind == "circuit_breaker" and recipe.lora is None:
        start.change("lora", {}, "it changes how the model answers with an adapter", "default")
    data = str(recipe.transform.dataset or "")
    if data.startswith(HARBOR):
        start.source = "tasks"
    elif not data and recipe.transform.environment:
        start.source = "environment"
    elif not data and start.kind == "circuit_breaker":
        start.source = "own_examples"
    if start.kind in TRAINED and not any(map(start.value, named.LENGTHS)):
        usual = named.read(named.DEFAULT, start.kind, None, start.source)
        for path in filter(usual.__contains__, named.LENGTHS):
            about = every_setting()[path].field.description
            start.change(path, usual[path], f"{named.DEFAULT}: {about}", "named")
    added = {path: line for path, line in filled(start).lines.items() if line.by != "typed"}
    whole = recipe.having({path: line.value for path, line in added.items()})
    whole._reasons = {path: line.why for path, line in added.items()}
    return whole


# Fitting it to the computer


def fit(draft: Draft) -> None:
    """Make the run fit the memory of this computer; what was typed stays as it is."""
    if draft.kind == "mopd" and draft.gpus == len(draft.machine.gpu_memory_gib) > 1:
        draft.gpus -= 1  # the last one serves the student and its teacher
    if draft.gpus == 2 and draft.kind == "grpo" and draft.chosen(VLLM):
        _vllm_apart(draft)
    while True:
        found = draft.fitted()
        if found.vllm and draft.chosen(VLLM):
            draft.leave_out(VLLM, found.vllm)
            continue
        if found.shared and not draft.shares:
            draft.shares = True
            draft.settle()
            continue
        fixed = {*draft.left_out, *filter(draft.typed, draft.lines)}
        ways = found.ways(fixed, takes=functools.partial(_takes, draft))
        way = next((way for way in ways if way.name in ("batch", "low-memory", "attention")), None)
        if way is None:
            return
        _write_way(draft, found, way)
        draft.settle()


def _takes(draft: Draft, sets: Mapping[str, Any]) -> bool:
    """Whether the run can have ``sets``, where what nobody typed gives way to them."""
    tried = draft.trying(sets)
    tried.settle()
    return not any(finding.is_blocking for finding in tried.findings())


def _vllm_apart(draft: Draft) -> None:
    """Let one GPU of two do all the training while vLLM writes the answers on the other."""
    from actuator.adapters.trl._methods_rewards import group_size_problem

    if VLLM_MODE in draft.lines:
        return
    added = 2 * draft.value(_ADDED, 1)
    apart = draft.trying({VLLM_MODE: "async", _ADDED: added}, gpus=1)
    found = apart.fitted()
    against = (one for one in apart.findings() if VLLM_MODE in one.facts.get("gives_way", {}))
    clash = next((one for one in apart.findings() if one.is_blocking), next(against, None))
    if clash:
        plain = clash.message[:1].lower() + clash.message[1:].rstrip(".")
        why = clash.facts.get("gives_way", {}).get(VLLM_MODE, plain)
    elif draft.typed(_ADDED):
        why = f"{draft.value(_ADDED)} batches a step were asked for on two GPUs"
    else:  # the rules answer first: with Unsloth's own environment, TRL may be missing here
        why = found.vllm or group_size_problem(apart.recipe(), 1)
        if not why and found.verdict != "fits":
            why = f"one GPU is not known to hold the training: {found.told}"
    if why:
        draft.leave_out(VLLM_MODE, f"vLLM runs on both training GPUs (colocate), since {why}")
        return
    draft.change(VLLM_MODE, "async", "vLLM writes answers on GPU 2 while GPU 1 trains")
    draft.change(_ADDED, added, "doubled, so that one GPU learns from the rows of two")
    draft.gpus = 1


def _write_way(draft: Draft, found: Any, way: Any) -> None:
    """The settings that make a run fit, with what it would take without them."""
    size = f"{found.card / memory.GIB:.1f} GiB"
    where = "this Mac" if found.mac else "this GPU" if found.gpus == 1 else "these GPUs"
    about = f"it would take {found.here.size}, and {where} has {size}"
    if found.fits:
        about = "what this model's activations take is not known"
    batch = way.sets.get(_BATCH)
    rows = batch and batch * way.sets[_ADDED] * draft.gpus
    for path, value in way.sets.items():
        why = f"makes the training fit: {about}"
        if path == _BATCH:
            why = f"fewer at a time, since {about}"
        elif path == _ADDED:
            why = f"keeps {rows} rows for each step, so the learning rate holds"
        draft.change(path, value, why)
    if "quantization" in way.sets:
        said = f"training does not fit {where} in 16 bits, so the model is held in 4 bits (QLoRA)"
        draft.notes.append(note(said, "; --quant null keeps 16 bits"))
    targets = way.sets.get("lora.targets")
    if targets:
        said = f"to fit {where}, the adapter trains the attention layers and not every layer"
        draft.notes.append(note(said, f" ({', '.join(targets)}); --lora-targets overrides it"))
    if batch:
        said = f"{about}, so it trains on {batch} at a time, {rows} for each step as before"
        draft.notes.append(note(said))
