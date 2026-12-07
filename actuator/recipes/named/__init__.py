"""Named recipes: compositions of recipe keys ``actuator train`` applies to any model.

A named recipe is a partial recipe in the recipe grammar plus one ``about:`` line: one YAML
file in this directory, listed from the files (as ``recipes/templates`` lists its templates),
never from a hand list. It sets only the composable keys, :data:`KEYS`: the run's length
(steps or epochs), the base model's quantization, every ``lora:`` and ``training:`` key, the
measurements' ``evaluation.batch_size`` and ``evaluation.samples``, the system prompt the data
step writes into the rows, and the four passthroughs to the libraries' own settings
(``trainer_args``, ``lora_args``, ``model_args``, ``engine_args``, each one mapping). Their types,
defaults and descriptions are the schema's own fields, and every surface is derived from them
here: ``actuator train``'s flags (:func:`add_flags`), the Job API's checks
(:func:`override_argv`), the web form's fields (:func:`listing`, served at ``GET /v0/recipes``)
and the docs' table (:func:`markdown_table`).
"""

from __future__ import annotations

import argparse
import functools
import json
from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo

from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.recipes.schema import (
    ApplianceRecipe,
    BudgetSection,
    LoRASettings,
    TrainingSettings,
    TransformSection,
)

__all__ = [
    "DEFAULT", "EPOCHS", "KEYS", "LENGTHS", "PASSTHROUGHS", "STEPS", "about", "add_flags",
    "as_yaml", "available", "compose", "describe", "flag", "listing", "markdown_table", "modes",
    "override_argv", "read", "summary", "typed",
]

DEFAULT = "balanced"
"""The length applied when no named recipe given sets the run's length."""
STEPS = "budget.steps"
EPOCHS = "budget.epochs"
LENGTHS = (STEPS, EPOCHS)
"""The keys that set the run's length: a recipe states one of them."""
PASSTHROUGHS = ("trainer_args", "lora_args", "model_args", "engine_args")
"""The recipe's passthroughs to the libraries' own settings, each one mapping."""
_FIELDS = {  # key -> (the model that owns the field, the field)
    STEPS: (BudgetSection, BudgetSection.model_fields["steps"]),
    EPOCHS: (BudgetSection, BudgetSection.model_fields["epochs"]),
    "quantization": (ApplianceRecipe, ApplianceRecipe.model_fields["quantization"]),
    **{f"lora.{name}": (LoRASettings, field) for name, field in LoRASettings.model_fields.items()},
    **{f"training.{name}": (TrainingSettings, field)
       for name, field in TrainingSettings.model_fields.items()},
    # `evaluation:` is the stdlib RuntimeProfile; its batch_size alone is a profile (the run's
    # own measurement at that batch, eval/runtime.py), so it is a key like the others.
    "evaluation.batch_size": (ApplianceRecipe, FieldInfo.from_annotated_attribute(
        int | None,
        Field(
            default=None,
            gt=0,
            description=(
                "How many examples the measurements before and after training score or answer "
                "at a time; undeclared, 8 (transformers' own evaluation default), or 1 for a "
                "model partly in this computer's memory. Lower it when a measurement runs out "
                "of memory."
            ),
        ),
    )),
    # `samples` is admitted on RuntimeProfile beside batch_size the same way (eval/runtime.py).
    "evaluation.samples": (ApplianceRecipe, FieldInfo.from_annotated_attribute(
        int | None,
        Field(
            default=None,
            gt=0,
            description=(
                "How many answers the held-out reward check samples per unseen row, with "
                "GRPO's own sampling; above 1 each row scores its mean reward, and pass@k is "
                "reported where every reward is 0 or 1. Undeclared, 1."
            ),
        ),
    )),
    "transform.system_prompt": (TransformSection, TransformSection.model_fields["system_prompt"]),
    **{name: (ApplianceRecipe, ApplianceRecipe.model_fields[name]) for name in PASSTHROUGHS},
}
KEYS: dict[str, TypeAdapter] = {
    key: TypeAdapter(Annotated[field.annotation, field], config=model.model_config)
    for key, (model, field) in _FIELDS.items()
}
"""The composable keys, each validated by its schema field under its model's own config
(``allow_inf_nan`` included): what a named recipe may set, what a user overrides, and so every
flag, form field and docs row."""
_FLAG_NAMES = {
    "quantization": "--quant",
    "evaluation.batch_size": "--eval-batch-size",
    "evaluation.samples": "--eval-samples",
    **{f"lora.{name}": f"--lora-{name}" for name in LoRASettings.model_fields},
}
"""The flags not named after their field: ``--quant``;
``--eval-batch-size``, Axolotl's name for the setting (``eval_batch_size``), which a bare
``--batch-size`` would leave to be read as the training batch, and ``--eval-samples`` beside it;
and ``--lora-r``, ``--lora-alpha``, ``--lora-dropout`` and ``--lora-targets``, which
a bare ``--r`` would not name."""


def flag(key: str) -> str:
    """The key's ``actuator train`` flag: its field's name with hyphens (Axolotl's rule)."""
    return _FLAG_NAMES.get(key) or "--" + key.rsplit(".", 1)[-1].replace("_", "-")


def describe(key: str) -> str:
    """The key's schema description on one line, ``code`` in single backticks."""
    return " ".join((_FIELDS[key][1].description or "").split()).replace("``", "`")


def summary(key: str) -> str:
    """The description's first sentence: the reason ``train`` comments beside a written key."""
    head, stop, _ = describe(key).partition(". ")
    return head + "." if stop else head


@functools.cache
def _recipes() -> dict[str, tuple[str, dict[str, Any]]]:
    """name -> (its ``about`` line, {key: value} validated by the key's field)."""
    out = {}
    for entry in sorted(resources.files(__package__).iterdir(), key=lambda e: e.name):
        if not entry.name.endswith(".yaml"):
            continue
        document = yaml.safe_load(entry.read_text())
        about = document.pop("about", None) if isinstance(document, dict) else None
        if not isinstance(about, str):
            raise ActuatorDefect(f"named recipe {entry.name}: a mapping with an about: line")
        keys: dict[str, Any] = {}
        for top, value in document.items():
            # A passthrough's value is one mapping, kept whole.
            nested = isinstance(value, Mapping) and top not in PASSTHROUGHS
            pairs = value.items() if nested else [(None, value)]
            keys.update({top if key is None else f"{top}.{key}": item for key, item in pairs})
        for key, value in keys.items():
            if key not in KEYS:
                raise ActuatorDefect(f"named recipe {entry.name}: {key} is not one of {list(KEYS)}")
            try:
                keys[key] = _plain(KEYS[key].validate_python(value))
            except ValidationError as exc:
                raise ActuatorDefect(f"named recipe {entry.name}: {key}: {_reason(exc)}") from None
        out[entry.name.removesuffix(".yaml")] = (about, keys)
    return out


def available() -> tuple[str, ...]:
    return tuple(_recipes())


def read(name: str) -> dict[str, Any]:
    return dict(_recipes()[name][1])


def about(name: str) -> str:
    return _recipes()[name][0]


def modes() -> tuple[str, ...]:
    """The named recipes that set the run's length (steps or epochs): train's lengths, one of
    which applies."""
    return tuple(name for name in available() if set(LENGTHS) & set(read(name)))


def compose(names: Sequence[str]) -> list[str]:
    """The named recipes to apply, in order: one length (the one given, else :data:`DEFAULT`),
    then the others in the order given, a later one's key replacing an earlier one's. A name
    given twice counts once; two lengths are refused, as ``--fast --best`` is."""
    names = list(dict.fromkeys(names))  # --fast --recipe fast names fast once
    lengths = [name for name in names if name in modes()]
    if len(lengths) > 1:
        raise ActuatorRefusal(
            f"the named recipes {' and '.join(lengths)} both set how long to train "
            f"({STEPS} or {EPOCHS}): name one, or set --steps or --epochs yourself. Nothing "
            f"was written."
        )
    return (lengths or [DEFAULT]) + [name for name in names if name not in lengths]


def typed(args: argparse.Namespace) -> dict[str, Any]:
    """The keys the user typed (a flag is absent until typed), in :data:`KEYS` order."""
    return {key: getattr(args, key) for key in KEYS if hasattr(args, key)}


def add_flags(parser: argparse.ArgumentParser) -> None:
    """One flag per key, Axolotl's convention (``add_options_from_config``): ``--x/--no-x``
    for a boolean, no default (an untyped flag leaves the composition alone), help from the
    field's description."""
    group = parser.add_argument_group(
        "recipe keys",
        "Each sets the key it names, over the named recipes and train's defaults, and is "
        "recorded as an override. A value is read as YAML: null switches an optional key off.",
    )
    for key, adapter in KEYS.items():
        schema = adapter.json_schema()
        common = {"dest": key, "default": argparse.SUPPRESS, "help": describe(key).replace("%", "%%")}
        if _boolean(schema):
            group.add_argument(flag(key), action=argparse.BooleanOptionalAction, **common)
        else:
            group.add_argument(flag(key), type=functools.partial(_value, key), metavar="VALUE",
                               **common)


def override_argv(overrides: Mapping[str, Any]) -> list[str]:
    """A ``train`` job's ``overrides`` as ``actuator train``'s flags, each key and value checked
    by the key's own field first; a refusal names the key."""
    if not isinstance(overrides, Mapping):
        raise ActuatorRefusal(f"overrides: {overrides!r} is not an object of recipe keys")
    argv = []
    for key, value in overrides.items():
        if key not in KEYS:
            raise ActuatorRefusal(f"overrides: {key!r} is not one of {list(KEYS)}")
        if _boolean(KEYS[key].json_schema()):
            if not isinstance(value, bool):
                raise ActuatorRefusal(f"overrides.{key}: {value!r} is not true or false")
            argv.append(flag(key) if value else "--no-" + flag(key)[2:])
            continue
        try:
            KEYS[key].validate_python(value)
        except ValidationError as exc:
            raise ActuatorRefusal(f"overrides.{key}: {value!r}: {_reason(exc)}") from None
        argv.append(f"{flag(key)}={json.dumps(value)}")
    return argv


def listing() -> dict[str, Any]:
    """``GET /v0/recipes``: the named recipes (``length`` marks the ones that set the step
    budget) and each key's JSON schema (type, default, description), from which the web form
    draws its choices and its fields."""
    return {
        "default": DEFAULT,
        "recipes": [{"name": n, "about": about(n), "sets": read(n), "length": n in modes()}
                    for n in available()],
        "keys": [{"key": key, "schema": {**adapter.json_schema(), "description": describe(key)}}
                 for key, adapter in KEYS.items()],
    }


def markdown_table() -> str:
    """The docs' table of named recipes and keys (``docs/usage.md``, "Train in one command")."""
    names = available()
    lines = ["| Named recipe | What it is for |", "| --- | --- |"]
    lines += [f"| `{n}`{' (default)' if n == DEFAULT else ''} | {_cell(about(n))} |" for n in names]
    lines += ["", "| Recipe key | Flag | " + " | ".join(f"`{n}`" for n in names) + " | What it is |",
              "| --- | --- | " + "--- | " * len(names) + "--- |"]
    for key, adapter in KEYS.items():
        flags = f"`{flag(key)}`" + (f", `--no-{flag(key)[2:]}`" if _boolean(adapter.json_schema()) else "")
        values = [f"`{as_yaml(read(n)[key])}`" if key in read(n) else "" for n in names]
        lines.append(f"| `{key}` | {flags} | " + " | ".join(values) + f" | {_cell(describe(key))} |")
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def as_yaml(value: Any) -> str:
    """A value as the recipe's YAML spells it: ``true``, ``null``, ``nf4``."""
    return value if isinstance(value, str) else json.dumps(value)


def _boolean(schema: Mapping[str, Any]) -> bool:
    return any(b.get("type") == "boolean" for b in schema.get("anyOf", [schema]))


def _value(key: str, text: str) -> Any:
    """A flag's text read as YAML (the recipe's own grammar, which reads JSON too) and validated
    by the key's field; a passthrough's must be one mapping, refused in a sentence otherwise."""
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        value = exc
    if key in PASSTHROUGHS and not isinstance(value, Mapping):
        raise argparse.ArgumentTypeError(
            f"{flag(key)} takes one mapping of settings, written as JSON or YAML, for example "
            f"{flag(key)} '{{\"name\": value}}'; {text!r} is not one"
        )
    if isinstance(value, yaml.YAMLError):
        raise argparse.ArgumentTypeError(f"{text!r} for {key}: {value}")
    try:
        return _plain(KEYS[key].validate_python(value))
    except ValidationError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} for {key}: {_reason(exc)}") from None


def _plain(value: Any) -> Any:
    """A validated value as the recipe's YAML holds it: a tuple (``lora.targets``,
    ``training.report_to``) as a list and a nested schema model (``open_dbsa``) as a mapping,
    which ``yaml.safe_dump`` writes."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_unset=True)
    return list(value) if isinstance(value, tuple) else value


def _reason(exc: ValidationError) -> str:
    return "; ".join(error["msg"] for error in exc.errors())
