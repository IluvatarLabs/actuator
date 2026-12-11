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
    model: Path,
    inputs: Sequence[str],
    out: Path,
    *,
    evals: list[str],
    data: str | None,
    blocked_by: Sequence[str] = (),
    strict_gate: bool = False,
    strict: bool = False,
) -> int:
    """Judge ``model`` against each of ``inputs`` in turn, the receipt of input ``n`` in
    ``out/against-<n>`` (a receipt already there, from a run that stopped after writing it, is
    read, not redone), and print each verdict in plain words, with what the judgement reports
    beside it (:func:`_reported`). A model that did worse is reported either way; only under
    ``strict_gate`` (``--strict-gate``) or ``strict`` does that verdict block the export
    (``ship_gate.blocks_export``, the rule ``actuator explain`` exits by) and this exit 2. Else
    name the next steps and exit 0.

    ``blocked_by`` names checks outside the judgement that already blocked the export (a
    conversion's long-context and chat checks): the verdict's own sentence about exporting is
    left out, no next step is named, and the exit is 2, so nothing says to export a model
    another check stopped.

    ``strict`` / ``strict_gate`` makes the verdict itself block: a model that measurably
    regressed is held back even where the gate was advisory (the default for a training run,
    which keeps its warning).
    """
    from actuator.audit.narrate import plain_gate, render_receipt_plain
    from actuator.audit.receipt import read_receipt
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.judge import judge_model

    effective_strict = bool(strict_gate or strict)
    worse = []
    for number, against in enumerate(inputs, 1):
        record = out / f"against-{number}"
        if not (record / "receipt.json").is_file():
            judge_model(
                model,
                against,
                evals=evals,
                data=data,
                out=record,
                strict_gate=effective_strict,
            )
        document = read_receipt(record)
        print(f"\n  against {against}:")
        lines = render_receipt_plain(document)
        gate = dict(document.get("ship_gate") or {})
        # A strict verdict also holds back a record that says the model regressed while its gate
        # was advisory: one written before this run, or by a command without the strict gate.
        did_worse = bool(gate.get("blocks_export")) or (
            effective_strict
            and gate.get("status") in ("regressed", "blocked", "generation_warning")
        )
        if blocked_by:
            lines = [line for line in lines if line != plain_gate(document)]
            lines.append(
                "On these checks it did measurably worse than the original."
                if did_worse
                else "On these checks it did not do measurably worse than the original."
            )
        for line in [*lines, *_reported(document)]:
            print(f"    {line}")
        print(f"    the whole record: actuator explain {record}")
        if did_worse:
            worse.append(against)
    if blocked_by:
        print(
            f"\n  The export is blocked by the {' and the '.join(blocked_by)}. The model is kept "
            f"in {model}; nothing was exported."
        )
        return EXIT_BLOCKED
    if worse:
        print(
            f"\n  The verdict blocks the export: {model} did worse than {', '.join(worse)}. "
            f"The model is kept there; nothing was exported."
        )
        return EXIT_BLOCKED
    print(f"\n  next: actuator chat {model}")
    print(f"        actuator export {model} --gguf --out {out / 'gguf'} --ollama <name>")
    return EXIT_OK
