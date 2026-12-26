"""Transformation doors: external tools transform a model and Actuator judges the result."""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["add_flags", "data_file", "judge", "new_out", "verdict_blocks"]


def add_flags(
    parser: Any, specs: Sequence[tuple[str, str | None, dict[str, Any]]], schema: Any
) -> None:
    """Add each ``(flag, help, settings)``. An option named after a field of the dataclass
    ``schema`` takes the field's default and its type: a switch for a bool, else a number's."""
    hints = typing.get_type_hints(schema)
    defaults = {f.name: f.default for f in dataclasses.fields(schema)}
    for flag, help_text, settings in specs:
        name = flag.removeprefix("--").replace("-", "_")
        derived: dict[str, Any] = {}
        if flag.startswith("--") and name in hints:
            union = isinstance(hints[name], types.UnionType)
            kinds = typing.get_args(hints[name]) if union else (hints[name],)
            number = next((kind for kind in (int, float) if kind in kinds), None)
            if hints[name] is bool:
                derived["action"] = "store_true"
            elif number is not None:
                derived["type"] = number
            if defaults[name] is not dataclasses.MISSING:
                derived["default"] = defaults[name]
        parser.add_argument(flag, **{"help": help_text, **derived, **settings})


def new_out(path: str) -> Path:
    out = Path(path)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} exists and is not empty; pass a new --out. Nothing was run."
        )
    return out


def data_file(path: str | None, *, allow_pack: bool = False) -> str | None:
    if path is None:
        return None
    if allow_pack:
        from actuator.surgery.prompts import is_prompt_pack

        if is_prompt_pack(path):
            return path
    if not Path(path).is_file():
        raise ActuatorRefusal(
            f"--data {path}: no such file. Give JSONL/CSV/Parquet/text, or omit --data."
        )
    return path


def verdict_blocks(record: Path, *, strict: bool = True) -> bool:
    """Whether the paired verdict in ``record`` holds the model back: it blocks export, fails its
    own check, or (``strict``) regressed or warned; an unreadable verdict holds it back too."""
    from actuator.audit.receipt import ReceiptError, read_receipt, verify_receipt

    try:
        doc = read_receipt(record)
        problems = verify_receipt(record, doc)[1]
    except (ReceiptError, OSError, ValueError):
        return True
    gate = doc.get("ship_gate") or {}
    failed = strict and gate.get("status") in ("regressed", "blocked", "generation_warning")
    return bool(problems or gate.get("blocks_export") or failed)


def judge(
    model: Path,
    inputs: Sequence[str],
    out: Path,
    *,
    evals: list[str],
    data: str | None,
    blocked_by: Sequence[str] = (),
    strict_gate: bool = False,
) -> int:
    """Judge ``model`` against each input in ``out/against-<n>`` and print plain-English verdicts."""
    from actuator.audit.narrate import plain_gate, render_receipt_plain
    from actuator.audit.receipt import read_receipt
    from actuator.cli._main import EXIT_BLOCKED, EXIT_OK
    from actuator.eval.judge import judge_model

    worse: list[str] = []
    for num, against in enumerate(inputs, 1):
        rec = out / f"against-{num}"
        if not (rec / "receipt.json").is_file():
            judge_model(model, against, evals=evals, data=data, out=rec, strict_gate=strict_gate)
        doc = read_receipt(rec)
        bad = verdict_blocks(rec, strict=strict_gate)
        lines = render_receipt_plain(doc)
        if blocked_by:
            lines = [ln for ln in lines if ln != plain_gate(doc)] + [
                f"On these checks it {'did' if bad else 'did not do'} measurably worse than the original."
            ]
        kls = [
            f"KL on {v.get('prompts')} prompts of {k}: "
            + ("undefined (vocabularies differ)." if v.get("mean") is None else f"{v['mean']:.4f}.")
            for k, v in sorted((doc.get("kl") or {}).items())
            if k != "against"
        ]
        print(
            f"\n  against {against}:\n"
            + "\n".join(f"    {ln}" for ln in [*lines, *kls])
            + f"\n    record: actuator explain {rec}"
        )
        if bad:
            worse.append(against)
    if blocked_by or worse:
        why = (
            f"blocked by {' and '.join(blocked_by)}"
            if blocked_by
            else f"blocks export: {model} did worse than {', '.join(worse)}"
        )
        print(f"\n  The verdict {why}. Model kept in {model}; nothing was exported.")
        return EXIT_BLOCKED
    print(
        f"\n  next: actuator chat {model}\n        actuator export {model} --gguf --out {out / 'gguf'} --ollama <name>"
    )
    return EXIT_OK
