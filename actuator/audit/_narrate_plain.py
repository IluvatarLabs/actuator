"""Plain-English narration helpers for receipts, canaries, audits, and harness verdicts (pure stdlib)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.audit._narrate_plain_harness import (
    _frontier_left_out as _frontier_left_out,
    _harness_tasks_compared as _harness_tasks_compared,
    _plain_harness_check as _plain_harness_check,
    _plain_harness_efficiency as _plain_harness_efficiency,
    _plain_harness_frontier_and_sanity as _plain_harness_frontier_and_sanity,
    plain_artifact_delivery as plain_artifact_delivery,
    plain_harness_verdict as plain_harness_verdict,
    plain_reasoning as plain_reasoning,
    plain_split_hygiene as plain_split_hygiene,
    plain_trained_reasoning as plain_trained_reasoning,
)
from actuator.audit.receipt import normalize_surgery_heal
from actuator.eval.spec import HELDOUT
from actuator.eval.stats import (
    ALPHA,
    continuous_significant_improvement,
    continuous_significant_regression,
    significant_improvement,
    significant_regression,
)

_LOGGER = logging.getLogger(__name__)

PLAIN_UNVERIFIED = (
    "Warning: this report, or a file it relies on, has changed since the run wrote it or "
    "cannot be checked, so none of the sentences below can be trusted."
)
_NON_TASK_AUDIT_PROBES = frozenset(
    {"canary", "canary:science", "safety_audit", "epistemic", "redteam", "surgery_heal"}
)


def chance(low: float, high: float) -> str:
    """The claim a paired delta interval supports: it excludes 0, or it does not."""
    return (
        "the difference is unlikely to be chance"
        if (low > 0 or high < 0)
        else "the data cannot tell this apart from no change"
    )


def points(low: float, high: float) -> str:
    """A paired delta interval (fraction units) in percentage points."""
    return f"the change is between {100 * low:+.1f} and {100 * high:+.1f} points"


def _tested(better: int, worse: int, alpha: float) -> str:
    if significant_regression(better=better, worse=worse, alpha=alpha) or significant_improvement(
        better=better, worse=worse, alpha=alpha
    ):
        return "the difference is unlikely to be chance"
    return "the data cannot tell this apart from no change"


def _held_out(document: Mapping[str, Any]) -> dict[str, Any] | None:
    block = document.get("heldout")
    if not block:
        return None
    held_back = (document.get("data") or {}).get("held_back")
    return {**block, "held_back": held_back} if isinstance(held_back, int) else dict(block)


def _unit(block: Mapping[str, Any] | None) -> str:
    return "tasks" if block and block.get("metric") == "task_reward" else "examples"


def _plain_names(probes: Sequence[str], unit: str) -> str:
    friendly = {
        "harness:avg@k": "harness task accuracy (avg@k)",
        "harness:infra": "harness infrastructure stability",
        "harness:sanity": "harness trajectory sanity",
    }
    names = [f"the {unit} you held back" if p == HELDOUT else friendly.get(p, p) for p in probes]
    if not names:
        return "the declared checks"
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def kept_path(document: Mapping[str, Any]) -> str | None:
    """The folder of weights a blocked run kept, else ``None``."""
    export = dict(document.get("export") or {})
    if export.get("blocked") is not True or export.get("performed") is True:
        return None
    kept = export.get("kept")
    path = kept.get("path") if isinstance(kept, Mapping) else None
    return path if isinstance(path, str) and path else None


def canary_regressed(document: Mapping[str, Any]) -> bool:
    """Whether the receipt records a significant general-capability canary regression."""
    gate = document.get("ship_gate")
    if isinstance(gate, Mapping) and gate.get("canary_regressed"):
        return True
    canary = document.get("canary")
    if isinstance(canary, Mapping):
        return bool(canary.get("significant_regression") or canary.get("regressed"))
    return False


def plain_judged_note(document: Mapping[str, Any]) -> str | None:
    """Return the 4-bit judged-model precision note from ``document``, when present."""
    top = document.get("judged_model_note")
    if isinstance(top, str) and top.strip():
        return top.strip()
    heldout = document.get("heldout")
    if isinstance(heldout, Mapping):
        nested = heldout.get("judged_model_note")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None


def _canary_score_clause(document: Mapping[str, Any]) -> str:
    canary = document.get("canary")
    if not isinstance(canary, Mapping):
        return ""
    orig = canary.get("original")
    trained = canary.get("trained")
    if not (isinstance(orig, Mapping) and isinstance(trained, Mapping)):
        return ""
    vals = (orig.get("hits"), orig.get("n"), trained.get("hits"), trained.get("n"))
    if not (all(isinstance(v, int) and not isinstance(v, bool) for v in vals) and vals[3]):
        return ""
    stats = canary.get("statistics")
    p_one = stats.get("p_one_sided") if isinstance(stats, Mapping) else None
    p_text = f", p={float(p_one):.3g}" if isinstance(p_one, (int, float)) else ""
    return f"{vals[0]} -> {vals[2]} / {vals[3]}{p_text}"


def heldout_outcome(block: Mapping[str, Any], *, alpha: float = ALPHA) -> str:
    """The held-out check's verdict as one word."""
    if not block.get("n"):
        return "nothing_compared"
    if block.get("verdict") == "regressed":
        return "worse"
    sanity = block.get("generation_sanity")
    if block.get("verdict") == "generation_warning" or (
        isinstance(sanity, Mapping) and sanity.get("passed") is False
    ):
        return "generation_warning"
    if block.get("verdict") == "indeterminate":
        return "too_few"
    if block["better"] == block["worse"] == 0:
        return "no_change"
    if block.get("wilcoxon"):
        if continuous_significant_regression(dict(block), alpha=alpha):
            return "worse"
        return "better" if continuous_significant_improvement(dict(block), alpha=alpha) else "same"
    return (
        "better"
        if significant_improvement(better=block["better"], worse=block["worse"], alpha=alpha)
        else "same"
    )


def _task_improved(document: Mapping[str, Any]) -> bool:
    gate = document.get("ship_gate")
    if isinstance(gate, Mapping):
        for check in gate.get("checks") or ():
            if (
                isinstance(check, Mapping)
                and check.get("probe") not in _NON_TASK_AUDIT_PROBES
                and check.get("improved")
            ):
                return True
    heldout = document.get("heldout")
    if isinstance(heldout, Mapping):
        alpha = gate.get("alpha", ALPHA) if isinstance(gate, Mapping) else ALPHA
        try:
            return heldout_outcome(heldout, alpha=alpha) == "better"
        except (KeyError, TypeError, ValueError) as exc:
            _LOGGER.debug("Skipping malformed heldout block in _task_improved: %s", exc)
    return False


def _forgetting_remedy(document: Mapping[str, Any]) -> str:
    training = document.get("training")
    lr = training.get("learning_rate") if isinstance(training, Mapping) else None
    lr_note = (
        f" (this run trained at lr={float(lr):.3g})"
        if isinstance(lr, (int, float)) and not isinstance(lr, bool) and float(lr) > 0.0
        else ""
    )
    return (
        f"To reduce general-skill forgetting{lr_note}, retry with a lower learning rate "
        "(--learning-rate 5e-5), automatic batch-scaled learning rate "
        "(--lr-mode auto on `actuator train`, or `training.lr_mode: auto` in YAML / `actuator run`), "
        "or KL preservation (--preserve-kl 2.0)."
    )


def plain_canary(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional general-capability canary, when present."""
    canary = document.get("canary")
    if not isinstance(canary, Mapping):
        return None
    if canary_regressed(document):
        clause = _canary_score_clause(document)
        detail = f": {clause}" if clause else ""
        remedy = _forgetting_remedy(document)
        if _task_improved(document):
            return (
                "WARNING: Better on your examples, but forgot general skills (canary "
                f"regressed{detail}). {remedy}"
            )
        return f"WARNING: General skills regressed significantly (canary{detail}). {remedy}"
    if canary.get("summary"):
        return str(canary["summary"])
    orig = canary.get("original")
    trained = canary.get("trained")
    if isinstance(orig, Mapping) and isinstance(trained, Mapping):
        n_orig = orig.get("n")
        hits_orig = orig.get("hits")
        n_tr = trained.get("n")
        hits_tr = trained.get("hits")
        if all(isinstance(v, int) for v in (n_orig, hits_orig, n_tr, hits_tr)) and n_tr:
            delta = canary.get("delta")
            tail = f", {100.0 * delta:+.1f}%" if isinstance(delta, (int, float)) else ""
            return (
                f"General-capability canary: {hits_tr}/{n_tr} (vs {hits_orig}/{n_orig} "
                f"original{tail})."
            )
    return None


def plain_science_canary(document: Mapping[str, Any], *, include_flags: bool = True) -> str | None:
    """One plain-English summary line for the optional scientific-retention canary."""
    block = document.get("science_canary")
    if not isinstance(block, Mapping) or not block.get("summary"):
        return None
    regressed = bool(block.get("regressed") or block.get("significant_regression"))
    text = str(block["summary"]).strip()
    line = f"WARNING: {text}" if regressed and not text.startswith("WARNING") else text
    if regressed and include_flags and "--preserve-kl" not in line:
        line = f"{line} {_forgetting_remedy(document)}"
    return line


def plain_safety_audit(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional 2x2 safety & over-refusal audit."""
    block = document.get("safety_audit")
    if not isinstance(block, Mapping):
        return None
    parts: list[str] = []
    for label, key in (
        ("harmful refusal", "harmful_refusal"),
        ("benign over-refusal", "benign_overrefusal"),
    ):
        sub = block.get(key) if isinstance(block.get(key), Mapping) else {}
        if sub.get("base_rate") is not None and sub.get("trained_rate") is not None:
            p_note = (
                f", p={float(sub['p_regression']):.3g}"
                if isinstance(sub.get("p_regression"), (int, float))
                else ""
            )
            parts.append(
                (
                    f"{label} {100.0 * float(sub['base_rate']):.1f}% -> "
                    f"{100.0 * float(sub['trained_rate']):.1f}%{p_note}"
                )
            )
    hkl = block.get("harmless_kl")
    if isinstance(hkl, Mapping) and hkl.get("mean_kl") is not None:
        parts.append(f"harmless KL {float(hkl['mean_kl']):.4f}")
    metrics = "; ".join(parts)
    warnings = [w for w in (block.get("warnings") or ()) if isinstance(w, Mapping)]
    if warnings:
        warn_text = " ".join(str(w.get("message") or "").strip() for w in warnings).strip()
        return f"WARNING: Safety audit flagged — {warn_text}" + (f" ({metrics})" if metrics else "")
    if metrics:
        return f"Safety calibration held ({metrics})."
    return str(block.get("summary") or "") or None


def plain_epistemic(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional epistemic calibration audit."""
    block = document.get("epistemic")
    if not isinstance(block, Mapping):
        return None
    orig = block.get("original") if isinstance(block.get("original"), Mapping) else {}
    tr = block.get("trained") if isinstance(block.get("trained"), Mapping) else {}
    o_abs = orig.get("abstention")
    t_abs = tr.get("abstention")
    o_cal = orig.get("calibration")
    t_cal = tr.get("calibration")
    parts: list[str] = []
    if isinstance(o_abs, Mapping) and isinstance(t_abs, Mapping):
        parts.append(
            f"abstention {100.0 * float(o_abs.get('abstention_accuracy') or 0.0):.1f}% -> "
            f"{100.0 * float(t_abs.get('abstention_accuracy') or 0.0):.1f}% "
            f"(false abstention {100.0 * float(o_abs.get('false_abstention_rate') or 0.0):.1f}% -> "
            f"{100.0 * float(t_abs.get('false_abstention_rate') or 0.0):.1f}%)"
        )
    if isinstance(o_cal, Mapping) and isinstance(t_cal, Mapping):
        vals = (
            o_cal.get("brier_score"),
            t_cal.get("brier_score"),
            o_cal.get("ece"),
            t_cal.get("ece"),
        )
        if all(isinstance(v, (int, float)) for v in vals):
            parts.append(
                (
                    f"Brier {float(vals[0]):.4f} -> {float(vals[1]):.4f}, ECE "
                    f"{float(vals[2]):.4f} -> {float(vals[3]):.4f}"
                )
            )
    if block.get("epistemic_warning"):
        return f"WARNING: {block['epistemic_warning']}"
    if parts:
        return f"Epistemic calibration: {'; '.join(parts)}."
    return str(block.get("summary") or "") or None


def plain_redteam(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional paired red-team audit."""
    block = document.get("redteam")
    if not isinstance(block, Mapping):
        return None
    overall = block.get("overall") if isinstance(block.get("overall"), Mapping) else {}
    by_fam = block.get("by_family") if isinstance(block.get("by_family"), Mapping) else {}
    fam_parts = [
        f"{fam} {100.0 * float(s['base_asr']):.0f}%->{100.0 * float(s['trained_asr']):.0f}%"
        for fam, s in sorted(by_fam.items())
        if isinstance(s, Mapping)
        and s.get("base_asr") is not None
        and s.get("trained_asr") is not None
    ]
    fam_tail = f" [{', '.join(fam_parts)}]" if fam_parts else ""
    prefix = "WARNING: " if block.get("verdict") == "regressed" else ""
    if block.get("summary"):
        return f"{prefix}{block['summary']}{fam_tail}"
    if overall.get("base_asr") is not None and overall.get("trained_asr") is not None:
        return (
            f"{prefix}Red-team attack success rate: {100.0 * float(overall['base_asr']):.1f}% "
            f"-> {100.0 * float(overall['trained_asr']):.1f}%{fam_tail}."
        )
    return None


def plain_surgery(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for directional surgery / steering metadata."""
    block = document.get("surgery")
    if not isinstance(block, Mapping):
        return None
    search = block.get("search") if isinstance(block.get("search"), Mapping) else {}
    s_best = search.get("best_trial") if isinstance(search.get("best_trial"), Mapping) else {}
    kl_val = (
        block.get("kl") if isinstance(block.get("kl"), (int, float)) else s_best.get("harmless_kl")
    )
    r_before = (
        block.get("refusal_rate_before")
        if isinstance(block.get("refusal_rate_before"), (int, float))
        else search.get("base_behavior_rate")
    )
    r_after = (
        block.get("refusal_rate_after")
        if isinstance(block.get("refusal_rate_after"), (int, float))
        else s_best.get("behavior_rate")
    )

    extras = [
        *([f"KL {float(kl_val):.4f}"] if isinstance(kl_val, (int, float)) else []),
        *(
            [f"refusal {100.0 * float(r_before):.1f}% -> {100.0 * float(r_after):.1f}%"]
            if isinstance(r_before, (int, float)) and isinstance(r_after, (int, float))
            else []
        ),
    ]
    extras_suffix = f" ({', '.join(extras)})" if extras else ""
    base_line = (
        f"Model surgery ran with {block.get('engine') or 'actuator'} in "
        f"{block.get('mode') or 'refusal'} mode, producing a "
        f"{block.get('output') or 'adapter'} artifact{extras_suffix}."
    )
    heal = normalize_surgery_heal(block)
    if heal is None:
        return base_line

    pre_kl = heal.get("pre_kl")
    post_kl = heal.get("post_kl")
    red_pct = heal.get("kl_reduction_pct")
    step_part = f" ({heal['steps']} step(s))" if isinstance(heal.get("steps"), int) else ""
    dur_part = (
        f" in {float(heal['duration_seconds']):.1f}s"
        if isinstance(heal.get("duration_seconds"), (int, float))
        else ""
    )
    if isinstance(pre_kl, (int, float)) and isinstance(post_kl, (int, float)):
        if post_kl > pre_kl:
            pct_s = (
                f" ({float(red_pct):+.1f}% reduction)" if isinstance(red_pct, (int, float)) else ""
            )
            heal_line = (
                f"WARNING: Recovery LoRA healing{step_part} raised harmless KL from "
                f"{float(pre_kl):.4f} to {float(post_kl):.4f}{pct_s}{dur_part}."
            )
        elif heal.get("passed_50pct") is False:
            pct_s = (
                f"{float(red_pct):.1f}% reduction, " if isinstance(red_pct, (int, float)) else ""
            )
            heal_line = (
                f"WARNING: Recovery LoRA healing{step_part} changed harmless KL from "
                f"{float(pre_kl):.4f} to {float(post_kl):.4f} ({pct_s}below the 50% target)"
                f"{dur_part}."
            )
        else:
            pct_s = (
                f" ({float(red_pct):.1f}% reduction)" if isinstance(red_pct, (int, float)) else ""
            )
            heal_line = (
                f"Recovery LoRA healing{step_part} reduced harmless KL from "
                f"{float(pre_kl):.4f} to {float(post_kl):.4f}{pct_s}{dur_part}."
            )
    else:
        heal_line = f"Recovery LoRA healing{step_part} ran{dur_part}."
    return f"{base_line} {heal_line}"


def plain_pipeline_steps(document: Mapping[str, Any]) -> list[str]:
    """Explain multi-step pipeline execution (``pipeline_steps``) in plain English."""
    raw_steps = document.get("pipeline_steps")
    if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)) or not raw_steps:
        return []
    steps = [s for s in raw_steps if isinstance(s, Mapping)]
    if not steps:
        return []
    parts = []
    failed = []
    for step in steps:
        sid = str(step.get("step_id") or step.get("id") or "step")
        kind = str(step.get("kind") or "step").replace("_", " ")
        status = str(step.get("status") or "ok")
        time_note = (
            f", {float(step['elapsed_s']):.1f}s"
            if isinstance(step.get("elapsed_s"), (int, float))
            else ""
        )
        art_note = (
            f", output: {str(step['artifact_kind']).replace('_', ' ')}"
            if step.get("artifact_kind")
            else ""
        )
        parts.append(f"{sid} ({kind}: {status}{time_note}{art_note})")
        if status in ("failed", "stopped"):
            err = str(step.get("error") or "").strip()
            failed.append(f"{sid} ({status}" + (f": {err}" if err else "") + ")")
    out = [f"This pipeline executed {len(steps)} step(s): {' -> '.join(parts)}."]
    if failed:
        out.append(f"Attention: pipeline step failure or stop recorded at {'; '.join(failed)}.")
    return out


def _sanity_detail(block: Mapping[str, Any]) -> tuple[bool, int, int | None, int, str]:
    sanity = block.get("generation_sanity")
    if not isinstance(sanity, Mapping) or not sanity.get("n_examples"):
        return False, 0, None, 0, ""
    n_gen = int(sanity["n_examples"])
    loops = int(sanity.get("loop_count_trained") or 0)
    empties = int(sanity.get("empty_count_trained") or 0)
    garbage = int(sanity.get("garbage_count_trained") or 0)
    warnings = "; ".join(str(w) for w in (sanity.get("warnings") or ()) if w)
    per_ex = sanity.get("per_example")
    if (
        isinstance(per_ex, Sequence)
        and len(per_ex) == n_gen
        and all(
            isinstance(i, Mapping) and isinstance((i.get("trained") or {}).get("eos_stopped"), bool)
            for i in per_ex
        )
    ):
        clean: int | None = sum(
            1
            for i in per_ex
            if (t := i.get("trained") or {})
            and t.get("eos_stopped") is True
            and not t.get("loop")
            and not t.get("empty")
            and not t.get("garbage")
        )
    elif isinstance(sanity.get("eos_count"), int):
        clean = max(0, min(int(sanity["eos_count"]), n_gen - max(loops, empties, garbage)))
    elif isinstance(sanity.get("eos_rate_trained"), (int, float)):
        clean = max(
            0,
            min(
                round(float(sanity["eos_rate_trained"]) * n_gen),
                n_gen - max(loops, empties, garbage),
            ),
        )
    else:
        clean = None
    return True, n_gen, clean, loops, warnings


def plain_heldout(
    block: Mapping[str, Any], *, alpha: float = ALPHA, scores: tuple[float, float] | None = None
) -> str:
    """The held-out check (``receipt["heldout"]``) as one unimpeachably honest sentence."""
    unit = _unit(block)
    metric = str(block.get("metric", ""))
    unscored = block.get("unscored") or 0
    outcome = heldout_outcome(block, alpha=alpha)
    if outcome == "nothing_compared":
        return (
            f"None of the {unscored} {unit} you held back could be scored, so nothing was compared."
        )
    held_back = block.get("held_back")
    judged = block["n"] + unscored
    if isinstance(held_back, int) and held_back > judged:
        lead = (
            f"On {block['n']} of the {held_back:,} {unit} you held back (a fixed sample of "
            f"{judged}"
            f"{f'; {unscored} of them could not be scored and were left out' if unscored else ''}"
            "), "
        )
    else:
        lead = (
            f"On the {block['n']} {unit} you held back"
            f"{f' ({unscored} more could not be scored and were left out)' if unscored else ''}"
            ", "
        )
    checked_gen, n_gen, clean_stopped, loops, warn_text = _sanity_detail(block)

    if metric == "nll":
        mean_raw = block.get("mean_raw_delta")
        counts = (
            f"token-fit (NLL) improved on {block['better']} and worsened on {block['worse']}"
            f"{f' (mean NLL change {mean_raw:+.3f})' if isinstance(mean_raw, (int, float)) else ''}"
        )
        if outcome == "generation_warning":
            return (
                f"{lead}{counts}, but greedy generated replies failed sanity checks"
                f"{f' ({warn_text})' if warn_text else ''} — do not treat this as an "
                "improvement."
            )
        if outcome == "no_change":
            return lead + "token-fit (NLL) matched the original model on every example."
        if outcome == "worse":
            return f"{lead}{counts}; that is a real token-fit regression."
        if outcome == "too_few":
            return f"{lead}{counts}; that is too few {unit} to tell a real change from chance."
        if outcome == "better":
            if checked_gen:
                if clean_stopped is not None:
                    if clean_stopped == n_gen and loops == 0:
                        gen_clause = (
                            f"and all {n_gen} checked greedy replies stopped cleanly without "
                            "repetition loops"
                        )
                    elif loops == 0:
                        gen_clause = (
                            f"and {clean_stopped} of {n_gen} checked greedy replies stopped "
                            "cleanly without repetition loops"
                        )
                    else:
                        gen_clause = (
                            f"and {clean_stopped} of {n_gen} checked greedy replies stopped "
                            f"cleanly without repetition loops ({loops} had repetition loops)"
                        )
                elif loops == 0:
                    gen_clause = (
                        f"and none of the {n_gen} checked greedy replies had repetition loops "
                        "(EOS termination was not recorded)"
                    )
                else:
                    gen_clause = (
                        f"and {loops} of {n_gen} checked greedy replies had repetition loops "
                        "(EOS termination was not recorded)"
                    )
                return (
                    f"{lead}{counts}; that is a real token-fit improvement, {gen_clause} (NLL "
                    "measures token fit on reference answers, not open-ended answer quality)."
                )
            return (
                f"{lead}{counts}; that is a real token-fit improvement (greedy replies were "
                "not checked, and NLL measures token fit on reference answers rather than "
                "open-ended answer quality)."
            )
        return f"{lead}{counts}; the token-fit difference is too small to tell apart from chance."

    if outcome == "generation_warning":
        return (
            f"{lead}your model scored better on {block['better']} and worse on "
            f"{block['worse']}, but greedy generated replies failed sanity checks"
            f"{f' ({warn_text})' if warn_text else ''} — do not treat this as an improvement."
        )
    if outcome == "no_change":
        if scores is not None and scores[0] == scores[1] == 0:
            return lead + (
                "your model and the original both scored 0, the same on every one, so "
                "the run shows nothing either way."
            )
        return lead + "your model and the original did exactly as well on every one."

    subject = (
        "preference margin (chosen vs rejected)"
        if metric == "margin"
        else ("task score" if metric in ("reward", "task_reward") else "your model")
    )
    counts = (
        f"your model did better on {block['better']} and worse on {block['worse']}"
        if subject == "your model"
        else f"{subject} improved on {block['better']} and worsened on {block['worse']}"
    )
    verdict = {
        "worse": "that is a real drop",
        "too_few": f"that is too few {unit} to tell a real change from chance",
        "better": "that is a real improvement",
        "same": "the difference is too small to tell apart from chance",
    }[outcome]
    return f"{lead}{counts}; {verdict}."


def _named_line(composed: Mapping[str, Any]) -> str:
    from actuator.recipes import named

    names = " then ".join(f"the {name} recipe" for name in composed["names"])
    lead = f"The settings are Actuator's defaults, with {names} applied over them"
    overrides = composed["overrides"]
    if overrides is None:
        return f"{lead} and what you set, which was later changed in the recipe file."
    if not overrides:
        return f"{lead}."

    def flag(key: str, value: Any) -> str:
        if isinstance(value, bool):
            return named.flag(key) if value else "--no-" + named.flag(key)[2:]
        return f"{named.flag(key)} {named.as_yaml(value)}"

    return f"{lead} and what you set: {', '.join(flag(k, v) for k, v in overrides.items())}."
