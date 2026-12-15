"""What a gate spec names: a probe pack, the user's held-out rows, or one lm-eval task.

``preserve[].probe`` and ``actuator train --eval`` take one grammar:
``"<pack>"`` (a shipped probe pack), ``"heldout"`` (the unseen rows the data step held back
from the recipe's own dataset, :mod:`actuator.eval.heldout`) or ``"lm-eval:<task>"`` (one
lm-eval task, :mod:`actuator.eval.harness`). The general-skills canary is not one of them: it is
asked for by itself (``canary: true``, ``--canary``) and scored by the default check alone
(:func:`canary_unscored`), and named as a check it is refused (:func:`canary_as_check`). Stdlib:
the recipe tier reads it.
"""

from __future__ import annotations

from collections.abc import Sequence

from actuator.errors import ActuatorRefusal

__all__ = [
    "CANARY",
    "CANARY_SUITES",
    "EPISTEMIC",
    "GROUP_JUDGE",
    "HELDOUT",
    "JUDGE",
    "LM_EVAL",
    "REFUSALS",
    "SAFETY",
    "canary_as_check",
    "canary_unscored",
    "eval_unscored",
    "format_canary_suites",
    "group_judge_target",
    "is_canary_suite_spec",
    "is_pack",
    "judge_target",
    "lm_eval_task",
    "normalize_canary_suites",
    "prompts_for",
]

HELDOUT = "heldout"
CANARY = "canary"
GROUP_JUDGE = "judge:group:"
SAFETY = "safety"
EPISTEMIC = "epistemic"
CANARY_SUITES: tuple[str, ...] = ("general", "science", "safety")
JUDGE = "judge:"
LM_EVAL = "lm-eval:"
REFUSALS = "refusals"
"""The refusal pack (``probes/packs/refusals``): its score, the share of its requests the model
declines, is reported beside the verdict (the receipt's ``refusals`` block, as its ``kl`` is)
and never consulted by the gate, since a model trained or abliterated to decline less has not
regressed."""


def is_canary_suite_spec(text: str) -> bool:
    """Whether ``text`` is a valid comma-separated canary suite selector (e.g. ``"science"`` or
    ``"general,science"``). Used by the CLI parser to distinguish ``--canary science`` from
    positional data arguments like ``--canary mydata.jsonl``."""
    raw = (text or "").strip()
    if not raw:
        return False
    tokens = [part.strip().lower() for part in raw.split(",")]
    return all(tok in CANARY_SUITES for tok in tokens)


def normalize_canary_suites(
    value: bool | str | Sequence[str] | None,
) -> tuple[str, ...]:
    """Normalize a recipe or CLI ``canary`` value into a deduplicated tuple of suite names.

    Accepted inputs:
    - ``False`` / ``None`` / ``""`` / ``[]`` -> ``()``
    - ``True`` -> ``("general",)``
    - ``"general"`` / ``"science"`` / ``"safety"`` / ``"general,science"`` -> matching tuple
    - list/tuple of suite names -> deduplicated tuple preserving order

    Raises :class:`~actuator.errors.ActuatorRefusal` if any token is unknown.
    """
    if value is None or value is False:
        return ()
    if value is True:
        return ("general",)
    raw_items: list[str] = []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        lowered = text.lower()
        if lowered in ("false", "none", "off", "0"):
            return ()
        if lowered in ("true", "1"):
            return ("general",)
        raw_items.extend(part.strip().lower() for part in text.split(","))
    elif isinstance(value, Sequence):
        for elem in value:
            if isinstance(elem, bool):
                if elem:
                    raw_items.append("general")
                continue
            if not isinstance(elem, str):
                raise ActuatorRefusal(
                    f"Invalid canary suite entry {elem!r}; choose from {', '.join(CANARY_SUITES)}."
                )
            for part in elem.split(","):
                tok = part.strip().lower()
                if tok:
                    raw_items.append(tok)
    else:
        raise ActuatorRefusal(
            f"Invalid canary value {value!r}; expected bool, suite name, or list of "
            f"({', '.join(CANARY_SUITES)})."
        )

    out: list[str] = []
    bad: list[str] = []
    for tok in raw_items:
        if not tok:
            bad.append("")
        elif tok not in CANARY_SUITES:
            bad.append(tok)
        elif tok not in out:
            out.append(tok)
    if bad:
        raise ActuatorRefusal(
            f"Unknown canary suite(s) {', '.join(repr(b) for b in bad)}; "
            f"choose from {', '.join(CANARY_SUITES)} (or comma-separated combinations like "
            f"'general,science')."
        )
    return tuple(out)


def format_canary_suites(suites: Sequence[str]) -> str:
    """Format a non-empty canary suite tuple as a human-readable flag or value string."""
    clean = tuple(suites)
    if not clean or clean == ("general",):
        return "--canary"
    return f"--canary {','.join(clean)}"


def lm_eval_task(spec: str) -> str | None:
    """The task an ``lm-eval:<task>`` spec names, or ``None`` for any other spec."""
    return spec[len(LM_EVAL) :] if spec.startswith(LM_EVAL) else None


def group_judge_target(spec: str) -> str | None:
    """The model or endpoint a ``judge:group:<model_or_endpoint>`` spec names, else ``None``."""
    return spec[len(GROUP_JUDGE) :] if spec.startswith(GROUP_JUDGE) else None


def judge_target(spec: str) -> str | None:
    """The model or endpoint a ``judge:<model_or_endpoint>`` spec names, else ``None``.

    Returns ``None`` for ``judge:group:<model>`` specs (use :func:`group_judge_target`).
    """
    if spec.startswith(GROUP_JUDGE):
        return None
    return spec[len(JUDGE) :] if spec.startswith(JUDGE) else None


def canary_as_check(named: str, way: str) -> str:
    """The refusal of the general-skills canary named as a check (in ``named``: ``--eval``,
    ``preserve``, ``eval.checks``), where nothing makes it: it is asked for by itself, as
    ``way`` says, and the default check alone makes it (:func:`canary_unscored`)."""
    return (
        f"The general-skills check is asked for by itself, not as a check named in {named}, "
        f"where nothing makes it: {way}."
    )


def eval_unscored(
    check_label: str,
    check_written: str,
    mode: str,
    mode_named: str,
    *,
    leave_mode: str,
    leave_check: str,
) -> str | None:
    """Refusal when an in-process check (canary, safety audit, or epistemic calibration) is asked
    for beside an evaluation mode that cannot score it (``none`` or ``strict``), else ``None``."""
    if mode == "fast":
        return None
    does = (
        f"every check is off ({mode_named})"
        if mode == "none"
        else f"the check on the saved model ({mode_named}) does not make it"
    )
    return (
        f"The {check_label} ({check_written}) is made by the default check alone, and {does}. "
        f"{leave_mode} to have it made, or {leave_check}."
    )


def canary_unscored(
    canary: str, mode: str, mode_named: str, *, leave_mode: str, leave_canary: str
) -> str | None:
    """The refusal of the general-skills canary asked for (``canary``, as written: ``--canary``,
    ``canary: true``) beside a check that does not make it, else ``None``."""
    return eval_unscored(
        "general-skills check",
        canary,
        mode,
        mode_named,
        leave_mode=leave_mode,
        leave_check=leave_canary,
    )


def is_pack(spec: str) -> bool:
    """Whether ``spec`` names a probe pack (not ``heldout``, ``canary``, ``safety``, ``epistemic``,
    ``judge:group:``, ``judge:``, or ``lm-eval:``)."""
    return (
        spec not in (HELDOUT, CANARY, SAFETY, EPISTEMIC)
        and lm_eval_task(spec) is None
        and group_judge_target(spec) is None
        and judge_target(spec) is None
    )


def prompts_for(spec: str, dataset: str | None = None) -> list[str]:
    """The text of every item ``spec`` judges, as the data step's contamination check scores
    it: a pack's prompts, as the pack writes them; an lm-eval task's decontamination text, which
    the task declares (its question, for ``truthfulqa_mc1``), else its rendered prompt
    (:func:`actuator.eval.harness.task_decontamination_texts`); or for ``heldout`` the prompts
    of the unseen rows of ``dataset`` (``transform.dataset``), which that check skips: they are
    split from the same data and never trained on (``data/rows.py`` ``decontaminate``). Its one
    reader is that check."""
    if spec == HELDOUT:
        from actuator.eval import heldout

        found = heldout.unseen(dataset) if dataset is not None else None
        if found is None:
            raise ActuatorRefusal(heldout.no_split(dataset))
        return [heldout.prompt_text(row) for row in found[1]]
    if spec == CANARY:
        from actuator.eval.canary import CANARY_PROMPTS

        return [item.prompt for item in CANARY_PROMPTS]
    if spec in (SAFETY, EPISTEMIC) or group_judge_target(spec) is not None or judge_target(spec) is not None:
        return []
    task = lm_eval_task(spec)
    if task is not None:
        from actuator.eval.harness import task_decontamination_texts

        return task_decontamination_texts(task)
    from actuator.probes import load_pack

    return [probe.text for probe in load_pack(spec).prompts]
