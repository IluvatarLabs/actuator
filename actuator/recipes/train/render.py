"""The words of ``actuator train``: its goals, and a recipe with the reason beside each line."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

from actuator.data.rows import GOAL_KINDS
from actuator.data.rows.media import example_path
from actuator.data.rows.types import DataRefusal
from actuator.errors import ActuatorRefusal

Note = tuple[str, str]
"""What to tell the user: the command line's words, and the app's."""
RECIPE_FILENAME = "recipe.yaml"
EXAMPLE = "example:"
_SAME = ("sdpo", "mopd", "dpo", "simpo", "orpo", "kto", "grpo", "embed", "rerank", "decision")
KINDS = {
    **GOAL_KINDS,
    **{name: name for name in (*_SAME, "router")},
    "circuit-breaker": "circuit_breaker",
    "classifier": "decision",
}
"""The method each goal trains; the other goals take it from the data."""
GOALS = tuple(dict.fromkeys(("auto", *KINDS, "self-distill", "sdft", "opsd")))
GOAL_WORDS = {
    "auto": "chosen from your examples",
    "sft": "learning from your examples",
    "preference": "learning from your better and worse answers",
    "dpo": "learning from your better and worse answers",
    "simpo": "learning from your better and worse answers, without a reference model",
    "orpo": "learning from your better and worse answers and by example at once",
    "kto": "learning from your answers marked good or bad",
    "grpo": "practising on your prompts, scored by a reward",
    "distill": "learning from a teacher model",
    "self-distill": "learning from the hints in your examples",
    "sdpo": "practising on your prompts, with feedback or a reward",
    "mopd": "learning from several teacher models at once (2 or more NVIDIA GPUs)",
    "reward": "learning to score answers (a reward model)",
    "embed": "learning to search by meaning (text embeddings)",
    "rerank": "learning to rerank search results",
    "decision": "learning to decide between your options, on a frozen model",
    "classifier": "learning to decide between your options, on a frozen model",
    "router": "learning which model should answer each prompt, on a frozen model",
    "circuit-breaker": "learning to stop harmful answers (a circuit breaker)",
    "cartridge": "learning a text by heart, on a frozen model",
    "reward-head": "learning to score answers, on a frozen model",
}


def refusal(message: str, **record: Any) -> ActuatorRefusal:
    return ActuatorRefusal(f"{message} Nothing was written.", **record)


def note(said: str, how: str = "") -> Note:
    """``said``, with ``how`` to change it added for the command line only."""
    return said + how, f"{said[0].upper()}{said[1:]}."


def example(spec: str) -> str:
    if not spec.startswith(EXAMPLE):
        return spec
    try:
        return str(example_path(spec))
    except DataRefusal as exc:
        raise refusal(f"--data {exc}.") from None


# The recipe as text


def _value(value: Any) -> str:
    """A value on one line, as YAML reads it back."""
    if isinstance(value, str) and "\n" in value:
        return json.dumps(value, ensure_ascii=False)
    how = {"default_flow_style": True, "allow_unicode": True, "sort_keys": False}
    return yaml.safe_dump(value, width=float("inf"), **how).removesuffix("\n...\n").rstrip("\n")


def _lines(
    held: Mapping[str, Any], why: Mapping[str, str], left_out: Mapping[str, str], above: str = ""
) -> Iterator[str]:
    """The lines of one section, each with its reason, and what was left out of it."""
    margin = "  " * above.count(".")
    for name, value in held.items():
        path = f"{above}{name}"
        reason = " ".join(why.get(path, "").split())
        beside = f"  # {reason}" if reason else ""
        if value and isinstance(value, Mapping) and not reason:
            yield f"{margin}{name}:"
            yield from _lines(value, why, left_out, f"{path}.")
        elif value and isinstance(value, list) and all(isinstance(v, Mapping) for v in value):
            yield f"{margin}{name}:{beside}"
            for at, item in enumerate(value):
                inner = _lines(item, why, {}, f"{path}.{at}.")
                for number, line in enumerate(inner):
                    yield f"{margin}{'- ' if number == 0 else '  '}{line[len(margin) + 4 :]}"
        else:
            yield f"{margin}{_value(str(name))}: {_value(value)}{beside}"
    for path, reason in left_out.items():
        section, _, name = path.rpartition(".")
        if section == above.rstrip("."):
            yield f"{margin}# {name}: left out: {' '.join(reason.split())}"


def as_yaml(
    document: Mapping[str, Any],
    why: Mapping[str, str],
    left_out: Mapping[str, str] | None = None,
    head: tuple[str, ...] = (),
) -> str:
    """A recipe with the reason beside each line, and what was left out of it with that reason."""
    said = [f"# {line}" for line in head] + [""] * bool(head)
    return "\n".join([*said, *_lines(document, why, left_out or {})]) + "\n"


def heading(path: Path, *, written: bool = True) -> tuple[str, ...]:
    if written:
        return (
            f"Written by `actuator train`. Edit or delete a line, and run it again with "
            f"`actuator run {path} --out DIR`.",
        )
    return (f"A dry run: nothing was written. Without --dry-run, {path} is written and run.",)
