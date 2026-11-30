"""Transformation doors: another tool transforms the model, and Actuator judges what it made.

Two doors, one shape:

- ``actuator merge CONFIG.yml``: the user's mergekit configuration, used unchanged, through
  mergekit's own API (:mod:`actuator.doors.mergekit`, the ``[merge]`` extra);
- ``actuator abliterate MODEL``: heretic removes the model's refusals as a separate program in
  its own installer-made environment (:mod:`actuator.doors.heretic`), never imported.

Each door then hands the model it made to the judge (``actuator.eval.judge.judge_model``), once
per input, which writes a receipt, and names the next steps, chat and export (:func:`judge`).
The command modules (:mod:`actuator.doors.merge_cli`, :mod:`actuator.doors.abliterate_cli`)
import nothing beyond the base install, so ``actuator/cli/_main.py`` imports them at module
scope; this module is stdlib at import for the same reason.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["data_file", "judge", "new_out"]


def new_out(path: str) -> Path:
    """``--out``, refused unless it is new or an empty directory: a door writes a new model and
    never replaces one (``actuator export``'s rule, ``cli/artifact.py``)."""
    out = Path(path)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; this command writes a "
            f"new one and never replaces a model. Pass a new --out. Nothing was run."
        )
    return out


def data_file(path: str | None) -> str | None:
    """``--data``, checked before anything is spent: a merge or a refusal removal can take an
    hour, and a misspelt file would otherwise be found only by the judge after it."""
    if path is not None and not Path(path).is_file():
        raise ActuatorRefusal(
            f"--data {path}: no such file. Give the file of your own rows (JSONL, CSV, Parquet "
            f"or plain text, as actuator train reads), or leave --data out. Nothing was run."
        )
    return path


def _reported(document: Mapping[str, Any]) -> list[str]:
    """What the judgement measured beside its verdict and never gated, in plain words,
    beyond what ``render_receipt_plain`` says (it says the refusal rate): the KL
    divergence from the original, from the receipt's ``kl`` block: per pack, ``mean`` and
    ``prompts``, as ``audit.receipt``'s own rendering reads it. A receipt without one, such as a
    merge's, adds nothing."""
    out = []
    kl = dict(document.get("kl") or {})
    kl.pop("against", None)
    for name, found in sorted(kl.items()):
        mean = found.get("mean")
        value = (
            "not defined, because the two models' vocabularies differ"
            if mean is None
            else f"{mean:.4f} (0 is no change)"
        )
        out.append(
            f"KL divergence from the original (reported, not part of the verdict), on the first "
            f"answer token of the {found.get('prompts')} everyday prompts of {name}: {value}."
        )
    return out


def judge(
    model: Path, inputs: Sequence[str], out: Path, *, evals: list[str], data: str | None
) -> int:
    """Judge ``model`` against each of ``inputs`` in turn, the receipt of input ``n`` in
    ``out/against-<n>``, and print each verdict in plain words, with what the judgement reports
    beside it (:func:`_reported`). Exit 2 when any verdict blocks the export (the rule
    ``actuator explain`` exits by, ``ship_gate.blocks_export``), else name the next steps and
    exit 0."""
    from actuator.audit.narrate import render_receipt_plain
    from actuator.audit.receipt import read_receipt
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.judge import judge_model

    worse = []
    for number, against in enumerate(inputs, 1):
        record = out / f"against-{number}"
        document = read_receipt(judge_model(model, against, evals=evals, data=data, out=record))
        print(f"\n  against {against}:")
        for line in [*render_receipt_plain(document), *_reported(document)]:
            print(f"    {line}")
        print(f"    the whole record: actuator explain {record}")
        if dict(document.get("ship_gate") or {}).get("blocks_export"):
            worse.append(against)
    if worse:
        print(
            f"\n  The verdict blocks the export: {model} did worse than {', '.join(worse)}. "
            f"The model is kept there; nothing was exported."
        )
        return EXIT_BLOCKED
    print(f"\n  next: actuator chat {model}")
    print(f"        actuator export {model} --gguf --out {out / 'gguf'} --ollama <name>")
    return EXIT_OK
