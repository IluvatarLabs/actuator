"""Evaluation gate spec grammar: probe packs, ``heldout``, ``lm-eval:<task>``, and canary suites."""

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


def is_canary_suite_spec(text: str) -> bool:
    """Whether ``text`` is a valid comma-separated canary suite selector."""
    raw = (text or "").strip()
    return bool(raw) and all(part.strip().lower() in CANARY_SUITES for part in raw.split(","))


def normalize_canary_suites(value: bool | str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalize a recipe or CLI ``canary`` value into a deduplicated tuple of suite names."""
    if value is None or value is False:
        return ()
    if value is True:
        return ("general",)
    raw_items: list[str] = []
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ("false", "none", "off", "0"):
            return ()
        if text.lower() in ("true", "1"):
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
            raw_items.extend(tok for part in elem.split(",") if (tok := part.strip().lower()))
    else:
        raise ActuatorRefusal(
            (
                f"Invalid canary value {value!r}; expected bool, suite name, or list of ("
                f"{', '.join(CANARY_SUITES)})."
            )
        )

    out: list[str] = []
    bad: list[str] = []
    for tok in raw_items:
        if not tok or tok not in CANARY_SUITES:
            bad.append(tok)
        elif tok not in out:
            out.append(tok)
    if bad:
        raise ActuatorRefusal(
            f"Unknown canary suite(s) {', '.join(repr(b) for b in bad)}; "
            f"choose from {', '.join(CANARY_SUITES)} (or comma-separated combinations like 'general,science')."
        )
    return tuple(out)


def format_canary_suites(suites: Sequence[str]) -> str:
    clean = tuple(suites)
    return "--canary" if (not clean or clean == ("general",)) else f"--canary {','.join(clean)}"


def lm_eval_task(spec: str) -> str | None:
    return spec[len(LM_EVAL) :] if spec.startswith(LM_EVAL) else None


def group_judge_target(spec: str) -> str | None:
    return spec[len(GROUP_JUDGE) :] if spec.startswith(GROUP_JUDGE) else None


def judge_target(spec: str) -> str | None:
    if spec.startswith(GROUP_JUDGE):
        return None
    return spec[len(JUDGE) :] if spec.startswith(JUDGE) else None


def canary_as_check(named: str, way: str) -> str:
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
    return eval_unscored(
        "general-skills check",
        canary,
        mode,
        mode_named,
        leave_mode=leave_mode,
        leave_check=leave_canary,
    )


def is_pack(spec: str) -> bool:
    return (
        spec not in (HELDOUT, CANARY, SAFETY, EPISTEMIC)
        and lm_eval_task(spec) is None
        and group_judge_target(spec) is None
        and judge_target(spec) is None
    )


def prompts_for(spec: str, dataset: str | None = None) -> list[str]:
    """Return decontamination prompt texts for ``spec``."""
    if spec == HELDOUT:
        from actuator.eval import heldout

        found = heldout.unseen(dataset) if dataset is not None else None
        if found is None:
            raise ActuatorRefusal(heldout.no_split(dataset))
        return [heldout.prompt_text(row) for row in found[1]]
    if spec == CANARY:
        from actuator.eval.canary import CANARY_PROMPTS

        return [item.prompt for item in CANARY_PROMPTS]
    if (
        spec in (SAFETY, EPISTEMIC)
        or group_judge_target(spec) is not None
        or judge_target(spec) is not None
    ):
        return []
    task = lm_eval_task(spec)
    if task is not None:
        from actuator.eval.harness import task_decontamination_texts

        return task_decontamination_texts(task)
    from actuator.probes import load_pack

    return [probe.text for probe in load_pack(spec).prompts]
