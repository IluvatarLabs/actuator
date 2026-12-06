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

from actuator.errors import ActuatorRefusal

__all__ = [
    "CANARY",
    "HELDOUT",
    "JUDGE",
    "LM_EVAL",
    "REFUSALS",
    "canary_as_check",
    "canary_unscored",
    "is_pack",
    "judge_target",
    "lm_eval_task",
    "prompts_for",
]

HELDOUT = "heldout"
CANARY = "canary"
JUDGE = "judge:"
LM_EVAL = "lm-eval:"
REFUSALS = "refusals"
"""The refusal pack (``probes/packs/refusals``): its score, the share of its requests the model
declines, is reported beside the verdict (the receipt's ``refusals`` block, as its ``kl`` is)
and never consulted by the gate, since a model trained or abliterated to decline less has not
regressed."""


def lm_eval_task(spec: str) -> str | None:
    """The task an ``lm-eval:<task>`` spec names, or ``None`` for any other spec."""
    return spec[len(LM_EVAL) :] if spec.startswith(LM_EVAL) else None


def judge_target(spec: str) -> str | None:
    """The model or endpoint a ``judge:<model_or_endpoint>`` spec names, else ``None``."""
    return spec[len(JUDGE) :] if spec.startswith(JUDGE) else None


def canary_as_check(named: str, way: str) -> str:
    """The refusal of the general-skills canary named as a check (in ``named``: ``--eval``,
    ``preserve``, ``eval.checks``), where nothing makes it: it is asked for by itself, as
    ``way`` says, and the default check alone makes it (:func:`canary_unscored`)."""
    return (
        f"The general-skills check is asked for by itself, not as a check named in {named}, "
        f"where nothing makes it: {way}."
    )


def canary_unscored(
    canary: str, mode: str, mode_named: str, *, leave_mode: str, leave_canary: str
) -> str | None:
    """The refusal of the general-skills canary asked for (``canary``, as written: ``--canary``,
    ``canary: true``) beside a check that does not make it, else ``None``. The default check
    (``eval_mode: fast``) alone scores it, in the one process that trains
    (``pipeline._run_fast_pipeline``); the check on the saved model (``strict``) measures in a
    process of its own, which has no canary pass, and ``none`` makes no check. ``mode_named`` is
    the mode as written (``--eval strict``, ``--no-eval``, ``eval_mode: strict``); ``leave_mode``
    and ``leave_canary`` say how each is left out."""
    if mode == "fast":
        return None
    does = (
        f"every check is off ({mode_named})"
        if mode == "none"
        else f"the check on the saved model ({mode_named}) does not make it"
    )
    return (
        f"The general-skills check ({canary}) is made by the default check alone, and {does}. "
        f"{leave_mode} to have it made, or {leave_canary}."
    )


def is_pack(spec: str) -> bool:
    """Whether ``spec`` names a probe pack (not ``heldout``, ``canary``, ``judge:``, or ``lm-eval:``)."""
    return (
        spec not in (HELDOUT, CANARY)
        and lm_eval_task(spec) is None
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
    if judge_target(spec) is not None:
        return []
    task = lm_eval_task(spec)
    if task is not None:
        from actuator.eval.harness import task_decontamination_texts

        return task_decontamination_texts(task)
    from actuator.probes import load_pack

    return [probe.text for probe in load_pack(spec).prompts]
