"""Where each setting stands: its one place in a recipe, the places it had, and who reads it."""

from __future__ import annotations

import copy
import difflib
from collections.abc import Iterator, Mapping
from functools import cache
from typing import Annotated, Any, NamedTuple, get_args

from pydantic import TypeAdapter
from pydantic.fields import FieldInfo

from actuator.recipes.schema.fields import BY_TRL, METHODS, Section, about, own_section

PASSTHROUGHS = ("trainer_args", "lora_args", "model_args", "engine_args")
_NOWHERE = object()
# Settings that had one legal value. Files of v0.4 state them; another value was never run.
GONE = {"compute": "local", "transform.backend": "trl", "transform.reward_loss": "bradley_terry"}
# Trainers cut examples at this option; elsewhere it is no other name for the longest answer.
_CUTS = {"engine_args.max_seq_length": ("sft", "dpo", "kto", "orpo", "simpo", "reward")}


class Setting(NamedTuple):
    """A setting by its place in the recipe, with its field and the methods that read it."""

    path: str
    field: FieldInfo
    methods: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.path.rpartition(".")[2]

    @property
    def flag(self) -> str:
        return (about(self.field).flag or f"--{self.name.replace('_', '-')}").split()[0]


@cache
def typed(field: FieldInfo) -> TypeAdapter:
    """What reads a value of this field."""
    return TypeAdapter(Annotated[field.annotation, field])


_BOUNDS = {"ge": "minimum", "gt": "exclusiveMinimum", "le": "maximum", "lt": "exclusiveMaximum"}


def _std_schema(node: Any) -> Any:
    if isinstance(node, dict):
        return {_BOUNDS.get(k, k): _std_schema(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_std_schema(v) for v in node]
    return node


def described(field: FieldInfo) -> dict[str, Any]:
    """Type, limits, choices, default and help of a field, as a form reads them."""
    said = (field.description or "").replace("`", "")
    return {**_std_schema(typed(field).json_schema()), "description": said}


def words(form: Mapping[str, Any]) -> list[Any] | None:
    """The words that a value of this form may be, alone or in a list; None where it is open."""
    several = form.get("anyOf")
    if several:
        found = [words(each) for each in several if each.get("type") != "null"]
        return None if None in found else list(dict.fromkeys(w for each in found for w in each))
    if "items" in form:
        return words(form["items"])
    return [form["const"]] if "const" in form else form.get("enum", form.get("examples"))


def _inside(section: type[Section], above: str, methods: tuple[str, ...]) -> Iterator[Setting]:
    for name, field in section.model_fields.items():
        kinds = (field.annotation, *get_args(field.annotation), about(field).holds)
        inner = [kind for kind in kinds if isinstance(kind, type) and issubclass(kind, Section)]
        read_by = about(field).methods or methods
        parts = []
        for kind in inner:
            parts += _inside(kind, f"{above}{name}.", getattr(kind, "read_by", read_by))
        if parts and not about(field).methods:  # a section is for whom one of its settings is for
            read_by = tuple(m for m in METHODS if any(m in part.methods for part in parts))
        yield Setting(f"{above}{name}", field, read_by)
        yield from parts


@cache
def every_setting() -> dict[str, Setting]:
    """Every setting of a recipe by its place, in the order in which a recipe is written."""
    from actuator.recipes.schema.recipe import ApplianceRecipe

    return {one.path: one for one in _inside(ApplianceRecipe, "", METHODS)}


@cache
def settings(method: str) -> tuple[Setting, ...]:
    """The settings a method reads."""
    return tuple(one for one in every_setting().values() if method in one.methods)


@cache
def former(method: str) -> dict[str, str]:
    """The places settings had in v0.4, and where they stand now."""
    return {old: one.path for one in settings(method) for old in about(one.field).was}


def bare_places(method: str) -> list[tuple[str, str]]:
    """What a step can write by its bare name, those of v0.4 among them, and its place in a recipe.

    A name has one place for a method.
    """
    open_to = ("", "config", "transform", "training", "budget", "trainer_args")
    open_to += (f"transform.{own_section(method)}",)
    places = {**former(method), **{one.path: one.path for one in settings(method)}}
    split = ((old.rpartition("."), path) for old, path in places.items())
    return [(name, path) for (above, _, name), path in split if above in open_to]


@cache
def bare_names(method: str) -> dict[str, str]:
    return dict(bare_places(method))


@cache
def owned(method: str) -> dict[str, str]:
    """The library options that a setting of the recipe decides, and that setting."""
    found = {}
    for one in settings(method):
        section, _, name = one.path.partition(".")
        if section in ("training", "budget") and "." not in name:
            found[f"trainer_args.{name}"] = one.path
        found |= dict.fromkeys(about(one.field).owns, one.path)
    return {key: path for key, path in found.items() if method in _CUTS.get(key, METHODS)}


# Reading and writing by path


def value_at(document: Any, path: str, default: Any = None) -> Any:
    for name in path.split("."):
        if not isinstance(document, Mapping) or name not in document:
            return default
        document = document[name]
    return document


def put(document: dict[str, Any], path: str, value: Any) -> None:
    *above, name = path.split(".")
    for section in above:
        if not isinstance(document.get(section), dict):
            document[section] = {}
        document = document[section]
    document[name] = value


def take(document: dict[str, Any], path: str, default: Any = None) -> Any:
    """The value at ``path``, removed, and with it a section that is empty then."""
    above, _, name = path.rpartition(".")
    section = value_at(document, above) if above else document
    if not isinstance(section, dict) or name not in section:
        return default
    value = section.pop(name)
    if above and not section:
        take(document, above)
    return value


@cache
def _sections() -> frozenset[str]:
    every = every_setting().values()
    places = (path for one in every for path in (one.path, *about(one.field).was))
    return frozenset({*PASSTHROUGHS, *(path.rpartition(".")[0] for path in places)})


def leaves(document: Mapping[str, Any], above: str = "") -> Iterator[tuple[str, Any]]:
    """The settings of a document by their path, each with its whole value."""
    for name, value in document.items():
        path = f"{above}{name}"
        if isinstance(value, Mapping) and value and path in _sections():
            yield from leaves(value, f"{path}.")
        else:
            yield path, value


# Reading what v0.4 wrote


class Moved(NamedTuple):
    """A document with every setting in its place, what was moved or left out, and what is wrong."""

    document: dict[str, Any]
    notes: list[str]
    problems: list[tuple[str, str]]


# Settings v0.4 accepted and ignored on methods whose trainers never read them
# (e.g. generic training/budget/eval/export keys emitted by v0.4 `actuator train` on
# `decision`/`circuit_breaker` or beside non-writing methods). Settings v0.4 refused
# loudly (`vocab_adapt`, `gguf_file`, `quantization`, `lora`, `training.fp8_training`,
# `training.qat_scheme`, `training.gguf_packed`, `training.vllm_weight_sharing`,
# `eval.integrity_audit`, `pre_flight.check_env`, method-specific `transform.*`, ...)
# are absent here and are always refused.
_IGNORED_ANY = frozenset(
    {
        "pre_flight.filter_samples",
        "training.distill_weight",
        "transform.tool",
        "transform.skald_advantage_gate",
        "transform.skald_enabled",
        "transform.skald_max_chars",
        "transform.skald_skill_cards_dir",
        "transform.skald_tilt_init",
        "transform.uni_mopd_init_adapters",
        "transform.uni_mopd_merge_method",
        "transform.uni_mopd_target_rank",
    }
)
_IGNORED_EVAL = frozenset(
    {
        "canary",
        "epistemic",
        "eval_mode",
        "judge",
        "preserve",
        "safety_audit",
        "strict_gate",
        "eval.batch_size",
        "eval.canary",
        "eval.epistemic",
        "eval.generation_samples",
        "eval.heldout_fraction",
        "eval.judge",
        "eval.mode",
        "eval.safety_audit",
        "eval.samples",
        "eval.strict_gate",
        "evaluation.batch_size",
        "evaluation.kv_cache",
        "evaluation.samples",
        "evaluation.vllm",
    }
)
_IGNORED_NON_TRL = frozenset(
    {
        "budget.epochs",
        "budget.steps",
        "model_args",
        "pre_flight.allow_high_lr",
        "probe_scores",
        "probe_scores.cadence",
        "tokenizer",
        "trainer_args",
        "transform.merge_back",
        "transform.system_prompt",
        "training.chat_template",
        "training.cpu_offload_activations",
        "training.enable_thinking",
        "training.engram_offload",
        "training.expandable_segments",
        "training.gradient_accumulation_steps",
        "training.gradient_checkpointing",
        "training.learning_rate",
        "training.lr_mode",
        "training.lr_scheduler_type",
        "training.moe_chunk_size",
        "training.offload_layers",
        "training.optim",
        "training.per_device_train_batch_size",
        "training.ple_cpu_offload",
        "training.report_to",
        "training.resume_from_checkpoint",
        "training.save_steps",
        "training.save_total_limit",
        "training.vram_limit_gb",
        "training.warmup_ratio",
        "training.weight_decay",
    }
)


def _v04_ignored(path: str, method: str) -> bool:
    """Whether v0.4 accepted and ignored ``path`` on ``method`` instead of refusing it."""
    if path in _IGNORED_ANY or path in _IGNORED_EVAL:
        return True
    if path == "training.beta":
        return method not in ("self_distill", "sdpo")
    if method in BY_TRL:
        return False
    if path == "budget.steps" and method == "reward_head":
        return False
    if path.startswith("export."):
        return method != "cartridge"
    if path in _IGNORED_NON_TRL or path.startswith(
        ("trainer_args.", "model_args.", "transform.merge_back.")
    ):
        return True
    return method == "abliterate" and path in (
        "training.device",
        "training.dtype",
        "training.engine",
        "training.max_length",
    )


def in_place(document: Mapping[str, Any], method: str) -> Moved:
    """The settings of a recipe where they stand now.

    A setting in the place v0.4 had for it is moved, and one that says nothing any more left out.
    One that the method does not read is refused, unless it is set to its default or is a
    setting v0.4 accepted and ignored for that method.
    """
    doc = copy.deepcopy(dict(document))
    moved = Moved(doc, [], [])
    of_v04 = any(path in GONE or path in _former_readers() for path, _ in leaves(doc))
    for path, only in GONE.items():
        said = take(doc, path, _NOWHERE)
        if said is not _NOWHERE:
            moved.notes.append(f"`{path}: {only}` says nothing any more, so it is left out.")
            if said != only:
                moved.problems.append((path, f"{said!r} was never run; leave it out"))
    if of_v04 and method not in BY_TRL:
        _heads_of_v04(doc, method)
    for old, new in former(method).items():
        value = take(doc, old, _NOWHERE)
        if value is not _NOWHERE:
            _put_beside(moved, old, new, value)
    for path, value in list(leaves(doc)):
        readers = _readers(path)
        if path in owned(method) and value is not None:
            moved.problems.append((path, f"is set by `{owned(method)[path]}`; write it there"))
        elif method not in readers:
            take(doc, path)
            known = every_setting().get(path)
            if value is None and (of_v04 or known is not None):
                continue
            default_value = known.field.default if known is not None else _NOWHERE
            is_default = (
                known is not None and type(value) is type(default_value) and value == default_value
            )
            if is_default and value in (False, "", (), [], {}):
                continue
            if is_default or (of_v04 and _v04_ignored(path, method)):
                moved.notes.append(f"`{path}` is left out, since `{method}` does not read it.")
            else:
                said = f"applies only to {_listed(readers)}, not {method!r}; leave it out"
                moved.problems.append((path, said))
    return moved


@cache
def _former_readers() -> dict[str, tuple[str, ...]]:
    """The places that settings had in v0.4 alone, and the methods that read each."""
    every = every_setting()
    places = {old: one.methods for one in every.values() for old in about(one.field).was}
    ours = (old for old in places if old not in every and not old.startswith("trainer_args."))
    return {old: places[old] for old in ours}


def _readers(path: str) -> tuple[str, ...]:
    """The methods that read a setting. TRL's own are its trainers' to refuse, which know them all;
    of a library's other settings, that holds for the place they are given in."""
    if path in _former_readers():
        return _former_readers()[path]
    if path.startswith("trainer_args."):
        path = "trainer_args"
    while path and path not in every_setting():
        path = path.rpartition(".")[0]
    return every_setting()[path].methods if path else METHODS


def _put_beside(moved: Moved, old: str, new: str, value: Any) -> None:
    """A setting written in its former place, or in a step's ``config:``, put where it stands."""
    held = value_at(moved.document, new, value)
    both = _joined(old, value, held)
    if both is _NOWHERE:
        moved.problems.append((new, f"is {held!r} here and {value!r} in `{old}`; keep one"))
        return
    put(moved.document, new, both)
    if old.rpartition(".")[2] != new.rpartition(".")[2] or not old.startswith("config."):
        moved.notes.append(f"`{old.removeprefix('config.')}` is `{new}` now.")


def _joined(old: str, value: Any, held: Any) -> Any:
    """What the old and the new place say together, or nothing where they disagree."""
    if value in (None, held) or (value is True and held):
        return held  # an amount says more than a switch that is on
    if held is None or (held is True and value):
        return value
    if isinstance(value, Mapping) and isinstance(held, Mapping):
        return {**value, **held}
    if old == "export_mode" and held == "gguf":
        return [value, held]
    listed = [
        [said] if isinstance(said, str) else said
        for said in (value, held)
        if isinstance(said, (str, list, tuple))
    ]
    fewer, more = sorted(listed, key=len) if len(listed) == 2 else ([value], [held])
    return list(more) if {*map(str, fewer)} <= {*map(str, more)} else _NOWHERE


def _heads_of_v04(doc: dict[str, Any], method: str) -> None:
    """A small head of v0.4 read its own section, and ``training:`` beside it was not looked at.

    A soft prompt took its rate and its steps from there where its section had none.
    """
    for old, new in former(method).items():
        if old.startswith(f"transform.{method}."):
            given = value_at(doc, old, _NOWHERE) is not _NOWHERE
            if given or new not in ("training.learning_rate", "budget.steps"):
                take(doc, new)
    options = doc.get("trainer_args") or {}
    for name, place in bare_names(method).items():
        if name in options:
            put(doc, place, options.pop(name))


def _listed(names: tuple[str, ...]) -> str:
    return " or ".join(filter(None, (", ".join(names[:-1]), names[-1])))


# A step's config


def of_step(method: str, config: Mapping[str, Any], recipe: Mapping[str, Any]) -> Moved:
    """The recipe of a training step: its ``recipe:`` with the settings its ``config:`` names.

    An adapter of which a step names the rank alone is scaled by that rank.
    """
    moved = Moved(copy.deepcopy(dict(recipe)), [], [])
    given = {name: value for name, value in config.items() if value is not None}
    if "lora_rank" in given and value_at({**recipe, **given}, "lora.alpha") is None:
        if value_at(recipe, "training.engine", given.get("engine")) != "mlx":
            given.setdefault("lora_alpha", given["lora_rank"])
    for name, value in given.items():
        _put_beside(moved, f"config.{name}", bare_names(method)[name], value)
    return moved


def unknown(name: str, method: str | None = None) -> str:
    """What to write for a name that nothing reads."""
    leaf = name.rpartition(".")[2]
    every = {one.name: one for one in reversed(every_setting().values())}
    mine = {one.name: one for one in reversed(settings(method))} if method else every
    one = mine.get(leaf) or every.get(leaf)
    if one:
        readers = "" if method in (None, *one.methods) else f", for {_listed(one.methods)}"
        return f"unknown key; this setting is `{one.path}`{readers}"
    close = difflib.get_close_matches(leaf, mine, n=1)
    if close:
        return f"unknown key; did you mean `{mine[close[0]].path}`?"
    return (
        "unknown key: nothing reads it (options of a library go in trainer_args, lora_args, "
        "model_args or engine_args)"
    )
