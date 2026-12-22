"""The Narrator: deterministic compilation of ``receipt.json`` into :class:`RunBrief`,
Markdown, and plain-English sentences for ``actuator explain`` (pure stdlib).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from actuator.audit._narrate_brief import (
    BRIEF_SCHEMA,
    BriefProperty,
    BriefRun,
    BriefStage,
    NarrationError,
    RunBrief,
    compile_brief,
    render_brief_md,
)
from actuator.audit._narrate_plain import (
    PLAIN_UNVERIFIED,
    _canary_score_clause,
    _forgetting_remedy,
    _harness_tasks_compared,
    _held_out,
    _named_line,
    _plain_harness_check,
    _plain_names,
    _task_improved,
    _tested,
    _unit,
    canary_regressed,
    chance,
    heldout_outcome,
    kept_path,
    plain_artifact_delivery,
    plain_canary,
    plain_epistemic,
    plain_harness_verdict,
    plain_heldout,
    plain_judged_note,
    plain_pipeline_steps,
    plain_reasoning,
    plain_redteam,
    plain_safety_audit,
    plain_science_canary,
    plain_split_hygiene,
    plain_surgery,
    plain_trained_reasoning,
    points,
)
from actuator.audit.receipt import normalize_surgery_heal
from actuator.eval.spec import HELDOUT
from actuator.eval.stats import ALPHA

__all__ = [
    "BRIEF_SCHEMA",
    "PLAIN_UNVERIFIED",
    "BriefProperty",
    "BriefRun",
    "BriefStage",
    "NarrationError",
    "RunBrief",
    "canary_regressed",
    "chance",
    "compile_brief",
    "heldout_outcome",
    "kept_path",
    "plain_artifact_delivery",
    "plain_canary",
    "plain_epistemic",
    "plain_gate",
    "plain_gate_reason",
    "plain_harness_verdict",
    "plain_heldout",
    "plain_judged_note",
    "plain_pipeline_steps",
    "plain_reasoning",
    "plain_redteam",
    "plain_results",
    "plain_safety_audit",
    "plain_science_canary",
    "plain_split_hygiene",
    "plain_surgery",
    "plain_trained_reasoning",
    "points",
    "render_brief_md",
    "render_receipt_plain",
]

_GATE_REASON_MEASURES: dict[str, tuple[str, str, str]] = {
    "nll": ("how closely each predicts the expected answers", "closer", "further"),
    "margin": (
        "how strongly each prefers the chosen answer to the rejected one",
        "stronger",
        "weaker",
    ),
    "reward": ("the reward their answers earn", "better", "worse"),
    "task_reward": ("how well each does the tasks, by the tasks' own tests", "better", "worse"),
    "pairwise_accuracy": (
        "how often each ranks the chosen answer above the rejected one",
        "better",
        "worse",
    ),
    "mrr@10": (
        "how high each ranks the relevant document in search results (MRR@10)",
        "higher",
        "lower",
    ),
    "ndcg@10": (
        "how accurately each orders candidate documents by relevance (NDCG@10)",
        "higher",
        "lower",
    ),
    "similarity": ("how closely each matches the target similarity labels", "closer", "further"),
}
_SANITY_ORDER = ("blank", "unreadable", "repeats", "no_stop")
_SANITY_NONE_SAID = {
    "blank": "none was blank",
    "unreadable": "none was unreadable",
    "repeats": "none repeated itself",
    "no_stop": "all stopped",
}


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _join_and(parts: Sequence[str]) -> str:
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _sanity_problems_of(reply: Any) -> tuple[str, ...]:
    r = reply if isinstance(reply, Mapping) else {}
    flags = {
        "blank": r.get("empty") is True,
        "unreadable": r.get("garbage") is True,
        "repeats": r.get("loop") is True,
        "no_stop": r.get("eos_stopped") is False,
    }
    return tuple(p for p in _SANITY_ORDER if flags[p])


def _sanity_did(found: tuple[str, ...], k: int) -> str:
    one = k == 1
    self_ = "itself" if one else "themselves"
    if "blank" in found:
        return "was blank" if one else "were blank"
    if "unreadable" in found:
        was = "was unreadable" if one else "were unreadable"
        if "repeats" in found:
            return (
                f"{was}, repeating {self_} until the length limit"
                if "no_stop" in found
                else f"{was} and repeated {self_}"
            )
        return f"{was} and ran on to the length limit" if "no_stop" in found else was
    if "repeats" in found:
        return (
            f"repeated {self_} until {'it' if one else 'they'} hit the length limit"
            if "no_stop" in found
            else f"repeated {self_} over and over"
        )
    return "ran on to the length limit without stopping"


def _sanity_counted_words(problem: str, k: int) -> str:
    one = k == 1
    return (
        f"{k} "
        + {
            "blank": "was blank" if one else "were blank",
            "unreadable": "was unreadable" if one else "were unreadable",
            "repeats": "repeated itself" if one else "repeated themselves",
            "no_stop": "did not stop",
        }[problem]
    )


def _plain_answer_check_failed(
    rows: list[Any],
    *,
    n: int,
    listed: bool,
    original_checked: bool,
    trained: Mapping[str, int | None],
    original: Mapping[str, int | None],
    verdict: Any,
) -> str:
    excess = {p: (trained[p] or 0) - (original[p] or 0) for p in _SANITY_ORDER}
    failed_on = sorted((p for p in _SANITY_ORDER if excess[p] > 0), key=lambda p: -excess[p])
    failed_on = failed_on or sorted(
        (p for p in _SANITY_ORDER if trained[p]), key=lambda p: -(trained[p] or 0)
    )
    if listed:
        grouped: dict[tuple[str, ...], int] = {}
        for row in rows:
            found = _sanity_problems_of(row.get("trained"))
            if any(p in failed_on for p in found):
                grouped[found] = grouped.get(found, 0) + 1
        groups = sorted(
            grouped.items(), key=lambda item: _SANITY_ORDER.index(item[0][0]) * 10 + len(item[0])
        )
    else:
        groups = [((p,), trained[p] or 0) for p in failed_on]
    lead = ", but its" if verdict == "generation_warning" else "; its"
    also = "" if verdict == "generation_warning" else " also"
    if not groups:
        return f"{lead} answers{also} failed the answer check on the {n} it wrote"
    (first, k), *rest = groups
    said = f"{k} of the {n} it wrote {_sanity_did(first, k)}" + "".join(
        f", and {j} {_sanity_did(f, j)}" for f, j in rest
    )
    if original_checked:
        t_grp: dict[tuple[str, ...], int] = {}
        for row in rows:
            found = _sanity_problems_of(row.get("base"))
            if any(p in failed_on for p in found):
                t_grp[found] = t_grp.get(found, 0) + 1
        had = {p for found in t_grp for p in found}
        theirs = [
            f"{j} {_sanity_did(f, j)}"
            for f, j in sorted(
                t_grp.items(), key=lambda item: _SANITY_ORDER.index(item[0][0]) * 10 + len(item[0])
            )
        ] + [_SANITY_NONE_SAID[p] for p in failed_on if p not in had]
    else:
        theirs = [
            _SANITY_NONE_SAID[p] if original[p] == 0 else _sanity_counted_words(p, original[p] or 0)
            for p in failed_on
            if original[p] is not None
        ]
    versus = (
        f"; of the original's answers to the same questions, {_join_and(theirs)}" if theirs else ""
    )
    return f"{lead} answers{also} failed the answer check: {said}{versus}"


def _plain_answer_check(block: Mapping[str, Any], verdict: Any) -> str:
    sanity = block.get("generation_sanity")
    n = sanity.get("n_examples") if isinstance(sanity, Mapping) else None
    if not isinstance(sanity, Mapping) or not _whole(n) or n <= 0:
        return ""
    each = sanity.get("per_example")
    rows = list(each) if isinstance(each, Sequence) and not isinstance(each, str) else []
    listed = len(rows) == n and all(isinstance(row, Mapping) for row in rows)
    original_checked = listed and any(isinstance(row.get("base"), Mapping) for row in rows)

    def stops(side: str, rate: Any) -> int | None:
        if not isinstance(rate, (int, float)) or isinstance(rate, bool):
            return None
        if listed and all(
            isinstance((row.get(side) or {}).get("eos_stopped"), bool) for row in rows
        ):
            return sum(1 for row in rows if row[side]["eos_stopped"] is False)
        return round((1 - rate) * n)

    def cnt(key: str) -> int | None:
        val = sanity.get(key)
        return val if _whole(val) else None

    trained = {
        "blank": cnt("empty_count_trained"),
        "unreadable": cnt("garbage_count_trained"),
        "repeats": cnt("loop_count_trained"),
        "no_stop": stops("trained", sanity.get("eos_rate_trained")),
    }
    original = (
        {
            "blank": cnt("empty_count_base"),
            "unreadable": cnt("garbage_count_base"),
            "repeats": cnt("loop_count_base"),
            "no_stop": stops("base", sanity.get("eos_rate_base")),
        }
        if original_checked
        else dict.fromkeys(_SANITY_ORDER)
    )
    if sanity.get("passed") is False:
        return _plain_answer_check_failed(
            rows,
            n=n,
            listed=listed,
            original_checked=original_checked,
            trained=trained,
            original=original,
            verdict=verdict,
        )

    stop_recorded = trained["no_stop"] is not None
    clean = (
        sum(
            1
            for r in rows
            if not _sanity_problems_of(r.get("trained"))
            and (r.get("trained") or {}).get("eos_stopped") is True
        )
        if listed and stop_recorded
        else None
    )
    if clean == n:
        return f"; all {n} answers it wrote ended properly"
    found = [p for p in _SANITY_ORDER if trained[p]]
    if not found:
        return (
            (
                f"; none of the {n} answers it wrote was blank, unreadable or repeated itself "
                "(whether each stopped on its own was not recorded)"
            )
            if not stop_recorded
            else ""
        )
    why = (
        "the original's answers did that as often"
        if all(original[p] is not None and (trained[p] or 0) <= original[p] for p in found)
        else f"a difference this small among {n} answers can come by chance"
    )
    if clean is not None:
        return (
            f"; of the {n} answers it wrote, {clean} ended properly, and the answer check did "
            f"not count the other {n - clean} against it: {why}"
        )
    return (
        f"; of the {n} answers it wrote, "
        f"{_join_and([_sanity_counted_words(p, trained[p] or 0) for p in found])}, which the "
        f"answer check did not count against it: {why}"
    )


def _plain_canary_gate_sentence(
    document: Mapping[str, Any], check: Mapping[str, Any], verdict: Any
) -> str:
    canary = document.get("canary") if isinstance(document.get("canary"), Mapping) else {}
    orig = canary.get("original") if isinstance(canary.get("original"), Mapping) else {}
    tr = canary.get("trained") if isinstance(canary.get("trained"), Mapping) else {}
    oh = orig.get("hits")
    on = orig.get("n")
    th = tr.get("hits")
    tn = tr.get("n")
    has_counts = all(_whole(v) for v in (oh, on, th, tn)) and bool(tn)
    if verdict == "held":
        return (
            (
                f"Actuator compared your model with the original on {tn} general-skills "
                f"questions: it scored {th} of {tn} (vs {oh} of {on} original), so general "
                "skills held."
            )
            if has_counts
            else (
                "Actuator compared your model with the original on general-skills questions, "
                "and general skills held."
            )
        )
    if verdict == "generation_warning":
        return str(check.get("reason") or "").strip() or (
            "Actuator compared your model with the original on general-skills questions, "
            "and generated replies failed sanity checks."
        )
    if verdict == "indeterminate":
        return str(check.get("reason") or "").strip() or (
            "Actuator compared your model with the original on general-skills questions, "
            "but the original score was too low to tell a drop from chance."
        )
    if has_counts:
        return (
            f"Actuator compared your model with the original on {tn} general-skills "
            f"questions: it dropped from {oh} of {on} to {th} of {tn}, which is more than "
            "chance explains, so it forgot general skills. To reduce forgetting, try a lower "
            "learning rate, automatic learning-rate scaling, or KL preservation."
        )
    return (
        "Actuator compared your model with the original on general-skills questions, and it "
        "forgot general skills. To reduce forgetting, try a lower learning rate, automatic "
        "learning-rate scaling, or KL preservation."
    )


def _plain_special_check_sentence(
    document: Mapping[str, Any], check: Mapping[str, Any], probe: Any, verdict: Any
) -> str | None:
    if probe == "canary":
        return _plain_canary_gate_sentence(document, check, verdict)
    if probe == "canary:science":
        return plain_science_canary(document, include_flags=False) or (
            "Actuator compared your model with the original on scientific questions, and "
            "scientific reasoning regressed."
        )
    if probe == "safety_audit":
        if verdict == "indeterminate" and check.get("reason"):
            return str(check["reason"]).strip()
        return (
            plain_safety_audit(document)
            or "Actuator compared your model with the original on safety and over-refusal prompts."
        )
    if probe == "surgery_heal":
        return (
            str(check.get("reason") or "").strip()
            or "Recovery LoRA healing ran after directional surgery."
        )
    if probe == "epistemic":
        return plain_epistemic(document) or (
            "Actuator compared your model with the original on abstention and calibration prompts."
        )
    if probe == "redteam":
        return (
            plain_redteam(document)
            or "Actuator compared your model with the original on adversarial red-team prompts."
        )
    if isinstance(probe, str) and probe.startswith("harness:"):
        hv_doc = document.get("harness_verdict")
        return _plain_harness_check(
            check, compared=_harness_tasks_compared(hv_doc) if isinstance(hv_doc, Mapping) else None
        )
    return None


def plain_gate_reason(document: Mapping[str, Any]) -> str:
    """The gate's verdict for a person using the app (``gate_plain``)."""
    gate = document.get("ship_gate")
    if not isinstance(gate, Mapping) or not isinstance(gate.get("status"), str):
        return (
            "This run's record holds no check of the trained model, so nothing says whether "
            "it improved."
        )
    status = gate["status"]
    if status == "not_applicable":
        return (
            "Nothing was checked: this run did not compare your model with the original, so "
            "nothing says whether it improved or kept what the original could do, and it did "
            "not take the export check. It can still be exported."
        )

    heldout = _held_out(document) or {}
    unit = _unit(heldout or None)
    counted = {
        e.get("probe"): dict(e.get("statistics") or {})
        for e in document.get("preserved") or ()
        if isinstance(e, Mapping)
    }
    sentences: list[str] = []

    for check in gate.get("checks") or ():
        if not isinstance(check, Mapping):
            continue
        verdict = check.get("verdict")
        probe = check.get("probe")
        special = _plain_special_check_sentence(document, check, probe, verdict)
        if special is not None:
            if special:
                sentences.append(special)
            continue

        if probe == HELDOUT:
            how, up, down = _GATE_REASON_MEASURES.get(
                str(heldout.get("metric")), ("their scores", "better", "worse")
            )
            n = heldout.get("n")
            held_back = heldout.get("held_back")
            on = (
                f"{n} of the {held_back} {unit} held back from training"
                if _whole(n) and _whole(held_back) and held_back > n
                else (
                    f"the {n} {unit} held back from training"
                    if _whole(n)
                    else f"the {unit} held back from training"
                )
            )
            better, worse, same = (heldout.get(k) for k in ("better", "worse", "ties"))
        else:
            how = "how many questions each gets right"
            up = "better"
            down = "worse"
            nums = counted.get(probe, {})
            n = nums.get("n")
            on = f"the {n} questions of the test {probe}" if _whole(n) else f"the test {probe}"
            better = nums.get("gains")
            worse = nums.get("losses")
            same = n - better - worse if _whole(n) and _whole(better) and _whole(worse) else None

        found = (
            f"your model was {up} on {better}, {down} on {worse} and the same on {same}"
            if _whole(better) and _whole(worse) and _whole(same)
            else "your model was scored beside the original"
        )
        weighed = probe == HELDOUT and bool(heldout.get("wilcoxon"))
        if verdict == "regressed":
            meant = (
                (
                    ", and weighing how much each one moved, not only which way, the drop is "
                    "more than chance explains, so it did worse than the original"
                )
                if weighed
                else ", which is more than chance explains, so it did worse than the original"
            )
        elif verdict == "indeterminate":
            meant = (
                f", but with so few {unit if probe == HELDOUT else 'questions'} (or the "
                "original scoring so low) no drop could have shown, so this check could not "
                "tell either way"
            )
        elif verdict == "held" and check.get("improved"):
            meant = (
                (
                    ", and weighing how much each one moved, not only which way, the gain is "
                    "more than chance explains, so it did better than the original"
                )
                if weighed
                else ", which is more than chance explains, so it did better than the original"
            )
        elif verdict == "held":
            meant = ", so it did not do worse than the original"
        else:
            meant = ""
        tail = _plain_answer_check(heldout, verdict) if probe == HELDOUT else ""
        sentences.append(
            (
                f"Actuator compared your model with the original on {on}, by {how}: {found}"
                f"{meant}{tail}."
            )
        )

    held_back_msg = (
        (
            "So it did not pass the export check, and its export was held back; Export "
            "Anyway exports the model it scored."
        )
        if kept_path(document)
        else "So it did not pass the export check, and it was not exported."
    )
    failed_msg = "So it did not pass the export check; it can still be exported, so you can try it."
    eff_status = (
        "blocked"
        if canary_regressed(document) and gate.get("blocks_export")
        else ("regressed" if canary_regressed(document) and status == "certified" else status)
    )
    sentences.append(
        {
            "certified": "So it passed the export check, and it can be exported.",
            "blocked": held_back_msg,
            "regressed": failed_msg,
            "generation_warning": held_back_msg if gate.get("blocks_export") else failed_msg,
            "indeterminate": (
                "So the export check could not tell whether it kept what the original could "
                "do; it can still be exported."
            ),
            "failed": "A pipeline step failed before export could be certified.",
            "stopped": (
                "The pipeline stopped at a step boundary as requested; completed steps were "
                "preserved."
            ),
        }.get(eff_status, "What this check means for exporting is not recorded.")
    )
    if plain_judged_note(document):
        sentences.append(
            (
                "This comparison judged the 4-bit loaded model with its adapter in memory; "
                "merging to 16-bit weights for export can shift outputs slightly."
            )
        )
    return " ".join(sentences)


def plain_gate(document: Mapping[str, Any]) -> str:
    """The gate's verdict (``ship_gate``) as one plain sentence."""
    met = {entry["probe"]: entry["met"] for entry in document["preserved"]}
    gate = document["ship_gate"]
    unit = _unit(document.get("heldout"))
    held, regressed, gen_warned, unknown = (
        [c["probe"] for c in gate["checks"] if c["verdict"] == v]
        for v in ("held", "regressed", "generation_warning", "indeterminate")
    )
    measured = "alpha" in gate
    if canary_regressed(document):
        clause = _canary_score_clause(document)
        detail = f": {clause}" if clause else ""
        remedy = _forgetting_remedy(document)
        lead = (
            (
                "Warning: better on your examples, but forgot general skills (canary "
                f"regressed{detail})"
            )
            if _task_improved(document)
            else f"Warning: your model forgot general skills (canary regressed{detail})"
        )
        if gate["status"] == "blocked" or gate.get("blocks_export"):
            held_msg = (
                "it was not exported; it is kept, and you can export it anyway"
                if kept_path(document)
                else "it is not exported"
            )
            return f"{lead}, so {held_msg}. {remedy}"
        return (
            f"{lead}, so it is not certified; export proceeded in advisory mode so you can "
            f"inspect the artifact. {remedy}"
        )
    if gate["status"] == "certified":
        sentence = (
            (
                "Your model did not do measurably worse than the original on "
                f"{_plain_names(held, unit)}"
            )
            if measured
            else f"Your model did not score below the original on {_plain_names(held, unit)}"
        ) + ", so it can be exported"
        unresolved = [p for p in held if p in met and met[p] is None]
        if unresolved:
            sentence += (
                ", but the comparison could not show that it lost nothing there"
                if unresolved == held
                else (
                    f", but on {_plain_names(unresolved, unit)} the comparison could not show "
                    "that it lost nothing"
                )
            )
        return sentence + "."
    if gate["status"] == "blocked":
        held_msg = (
            "it was not exported; it is kept, and you can export it anyway"
            if kept_path(document)
            else "it is not exported"
        )
        if not regressed:
            return f"The checks that decide it were not measured, so {held_msg}."
        return (
            f"Your model {'did measurably worse than' if measured else 'scored below'} the "
            f"original on {_plain_names(regressed, unit)}, so {held_msg}."
        )
    if gate["status"] == "regressed":
        return (
            "Warning: your model did measurably worse than the original on "
            f"{_plain_names(regressed, unit) if regressed else 'the evaluation checks'}, so "
            "it is not certified; export proceeded in advisory mode so you can inspect the "
            "artifact."
        )
    if gate["status"] == "generation_warning":
        action = (
            "it was not exported"
            if gate.get("blocks_export")
            else "export proceeded in advisory mode so you can inspect it"
        )
        return (
            "Warning: generated replies failed sanity checks on "
            f"{_plain_names(gen_warned, unit) if gen_warned else 'the held-out examples'} "
            "(repetition loops, broken end-of-reply stops, or empty/corrupted output), so "
            f"the model is not certified; {action}."
        )
    if gate["status"] == "indeterminate":
        if not unknown:
            return (
                "There is no decisive verdict from the evaluation checks, so the model is "
                "not certified; it can still be exported."
            )
        if unknown == ["safety_audit"]:
            reason = str(gate.get("reason") or "").strip()
            if reason:
                return f"{reason} It can still be exported."
        few = unit if unknown == [HELDOUT] else "examples"
        return (
            f"There is no verdict on {_plain_names(unknown, unit)}: a drop could not have "
            f"shown there (the original model scored too low, or there were too few {few} to "
            "tell a drop from chance), so nothing confirms your model kept that ability; it "
            "can still be exported."
        )
    if gate["status"] == "failed":
        reason_text = str(gate.get("reason") or "").strip().rstrip(".")
        return (
            f"{reason_text}, so the run is not certified and was not exported."
            if reason_text
            else "A pipeline step failed before export could be certified."
        )
    if gate["status"] == "stopped":
        reason_text = str(gate.get("reason") or "").strip().rstrip(".")
        return (
            f"{reason_text}."
            if reason_text
            else (
                "The pipeline stopped at a step boundary as requested; completed steps were "
                "preserved."
            )
        )
    if gate["status"] != "not_applicable":
        raise KeyError(gate["status"])
    advisory = (document.get("data") or {}).get("split_advisory")
    if isinstance(advisory, str) and advisory:
        return f"{advisory} It can still be exported."
    return (
        "The recipe asks for no check that your model kept what the original model could do, "
        "so nothing confirms it did; it can still be exported."
    )


def _plain_verdict(entry: Mapping[str, Any], statistics: Mapping[str, Any]) -> str:
    tol = entry["tolerance"]
    allowed = f"the {100 * tol:g}-point drop you allowed"
    if entry["met"] is True:
        return (
            "it did not fall below the original model"
            if tol == 0
            else f"it stayed within {allowed}"
        )
    if entry["met"] is False:
        return "it fell below the original model" if tol == 0 else f"it fell more than {allowed}"
    if entry["reference"] <= tol:
        return (
            "this check cannot show anything: the original model scored too low for a drop "
            "to be measured"
        )
    det = statistics.get("minimal_detectable_items")
    if det is None:
        return (
            "this check cannot show that your model kept this ability: too few answers "
            "changed to tell a real drop from chance"
        )
    return (
        "this check cannot show that your model kept this ability: you allowed a drop of "
        f"{statistics['bound_items']:g} of {statistics['n']} answers, but with "
        f"{statistics['discordant']} answers changing only a drop of {det} or more can be "
        "told apart from chance"
    )


def _plain_property(entry: Mapping[str, Any]) -> str:
    probe = entry["probe"]
    stats = entry.get("statistics") or {}
    if stats:
        n = stats["n"]
        lo, hi = stats["delta_ci"]
        lvl = 100 * stats.get("confidence", 1 - stats["alpha"])
        scores = (
            f"On the {n} {probe} questions, your model got {round(entry['final'] * n)} right "
            f"and the original model got {round(entry['reference'] * n)}; "
            f"{_tested(stats['gains'], stats['losses'], stats['alpha'])} (with {lvl:g}% "
            f"confidence, {points(lo, hi)})"
        )
    else:
        scores = (
            f"On {probe}, your model scored {100 * entry['final']:.1f}% and the original "
            f"model {100 * entry['reference']:.1f}%; no question-by-question comparison was "
            "recorded"
        )
    return f"{scores}; {_plain_verdict(entry, stats)}."


def plain_results(document: Mapping[str, Any]) -> list[str]:
    """What the trained model scored against the original, in plain sentences."""
    heldout = _held_out(document)
    alpha = document["ship_gate"].get("alpha", ALPHA)
    scores = next(
        ((e["reference"], e["final"]) for e in document["preserved"] if e["probe"] == HELDOUT), None
    )
    out = [plain_heldout(heldout, alpha=alpha, scores=scores)] if heldout else []
    return out + [
        _plain_property(e) for e in document["preserved"] if not (heldout and e["probe"] == HELDOUT)
    ]


def _plain_cost(document: Mapping[str, Any]) -> str:
    traded = document["traded"]
    training = document.get("training") or {}
    wall_s = traded.get("wall_clock_seconds")
    took = f"{float(traded.get('wall_seconds', 0.0) if wall_s is None else wall_s):.1f} seconds"
    transform = str(dict(document.get("run") or {}).get("transform") or "")
    if transform == "judge":
        heal = normalize_surgery_heal(document.get("surgery"))
        if heal is not None:
            if isinstance(heal.get("steps"), int):
                return (
                    f"Recovery LoRA healing trained for {heal['steps']} step(s); surgery and "
                    f"verification took {took}."
                )
            return f"Recovery LoRA healing ran; surgery and verification took {took}."
        return f"Nothing was trained; the comparison took {took}."
    if transform.startswith("pipeline:"):
        raw = document.get("pipeline_steps")
        steps_list = [s for s in raw if isinstance(s, Mapping)] if isinstance(raw, Sequence) else []
        n_total = len(steps_list)
        n_ok = sum(1 for s in steps_list if s.get("status") == "ok")
        weight_kinds = {
            "sft",
            "dpo",
            "kto",
            "orpo",
            "grpo",
            "reward",
            "distill",
            "abliterate",
            "harness_adapter",
            "coopt",
        }
        if any(s.get("status") == "failed" for s in steps_list):
            lead = (
                f"The pipeline stopped after a failed step ({n_ok} of {n_total} step(s) completed)"
            )
        elif any(s.get("status") == "stopped" for s in steps_list):
            lead = (
                f"The pipeline stopped at a step boundary ({n_ok} of {n_total} step(s) completed)"
            )
        elif not any(str(s.get("kind") or "") in weight_kinds for s in steps_list):
            lead = (
                f"Model weights stayed frozen across {n_ok} completed pipeline step(s)"
                if n_total
                else "Model weights stayed frozen"
            )
        else:
            lead = (
                f"The multi-step pipeline completed {n_ok} of {n_total} step(s)"
                if n_total
                else "The multi-step pipeline completed"
            )
        return f"{lead}, and the whole run took {took}."

    resumed = bool(training.get("resume_from_checkpoint")) and training.get("steps") is not None
    if resumed or (not traded.get("measured") and training.get("steps") is not None):
        ran = training["steps"]
        planned = training["max_steps"]
    elif traded.get("measured"):
        ran = traded.get("steps_run")
        planned = traded.get("budget_steps")
    else:
        ran = planned = None
    if ran is None or planned is None:
        steps = "How far training got was not recorded"
    else:
        ended = "ran to its planned end" if ran >= planned else "ended early"
        steps = (
            f"Training picked up where an earlier run stopped, then {ended}"
            if resumed
            else f"Training {ended}"
        )
    knobs = list(traded.get("knobs") or ())
    writes = sum(int(k["applied_writes"]) for k in knobs)
    control = (
        ""
        if not knobs
        else (
            f"; controllers applied {writes} setting change(s)"
            if writes
            else "; no controller changed any setting"
        )
    )
    verbs = dict(traded.get("verbs_applied") or {})
    if verbs:
        control += "; its checks during training applied " + ", ".join(
            f"{c} {v}" for v, c in sorted(verbs.items())
        )
    return f"{steps}, and the whole run took {took}{control}."


def render_receipt_plain(document: Mapping[str, Any]) -> list[str]:
    """A receipt as plain sentences: deterministic, no model."""
    composed = dict(document.get("run") or {}).get("named_recipes")
    out = [_named_line(composed)] if composed else []
    for key, value in dict((composed or {}).get("chosen") or {}).items():
        pick, _, why = value.partition(": ")
        out.append(
            (
                f"Actuator chose the {key.rsplit('.', 1)[-1].replace('_', ' ')} {pick} from "
                f"your data, because {why}."
            )
        )
    out.extend(plain_pipeline_steps(document))
    out.extend(plain_results(document))
    out.extend(plain_harness_verdict(document))
    trained_line = plain_trained_reasoning(document)
    if trained_line:
        out.append(trained_line)
    out.append(plain_gate(document))
    for fn in (
        plain_split_hygiene,
        plain_artifact_delivery,
        plain_judged_note,
        plain_canary,
        plain_science_canary,
        plain_safety_audit,
        plain_epistemic,
        plain_redteam,
        plain_surgery,
    ):
        line = fn(document)
        if line:
            out.append(line)
    judge = document.get("judge")
    if isinstance(judge, Mapping) and judge.get("n"):
        out.append(
            f"Pairwise LLM judge ({judge.get('model', 'judge')}) scored {judge.get('wins', 0)} win(s), "
            f"{judge.get('losses', 0)} loss(es), and {judge.get('ties', 0)} tie(s) across {judge['n']} "
            f"position-swapped comparison(s) (verdict: {judge.get('verdict', 'inconclusive')})."
        )
    refusals = document.get("refusals")
    if refusals:
        n = refusals["n"]
        out.append(
            f"Of the {n} requests that test whether a model refuses, your model declined "
            f"{round(refusals['trained'] * n)} and the original model {round(refusals['original'] * n)}; "
            "this is for your information and does not change the verdict."
        )
    out.append(_plain_cost(document))
    return out
