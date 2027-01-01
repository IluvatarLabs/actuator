"""One reading of ``receipt.json``: the sections and plain sentences every rendering shares."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit import evidence as _ev, shipgate as _sg
from actuator.audit.evidence import EvidenceBundle, finite as _num, submap, whole as _int
from actuator.audit.shipgate import normalize_surgery_heal as normalize_surgery_heal
from actuator.eval import stats as _st
from actuator.eval.spec import HELDOUT
from actuator.harness.contracts import describe_reasoning, reasoning_advice, reasoning_known

RECEIPT_SCHEMA = "actuator.receipt/v1"
RECEIPT_FILENAME = "receipt.json"
_STUDIO_KINDS = {"model", "harness_patch", "bundle"}
_HARNESS_OUT = {
    "improved": "better",
    "regressed": "worse",
    "tied": "same",
    "indeterminate": "indeterminate",
}
_INTEGRITY = {
    "Checked": "No shortcuts found",
    "VectorExposed": "Some answers look suspicious",
    "AgentViolation": "Broke the rules",
    "NotApplicable": "Nothing to check",
}
_NLL = ("how closely each predicts the expected answers", "closer", "further")
_MEASURES = {
    "nll": _NLL,
    "bits_per_byte": _NLL,
    "cartridge_length_normalized_nll": _NLL,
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
    "mrr@10": ("how high each ranks the relevant document (MRR@10)", "higher", "lower"),
    "ndcg@10": ("how accurately each orders candidate documents (NDCG@10)", "higher", "lower"),
    "similarity": ("how closely each matches the target similarity labels", "closer", "further"),
    "cartridge_top_k_kl": (
        "how closely each follows the answers it was trained to copy",
        "closer",
        "further",
    ),
}
_FOUND = {
    "worse": "; it did measurably worse than the original",
    "too_few": "; too few {unit} to tell the difference from chance",
    "better": "; it did measurably better than the original",
    "same": "; the difference is too small to tell apart from chance",
}
_HELDOUT_ROWS = {
    "measure": "{metric}",
    "per row": "better {better} · worse {worse} · same {ties}/{n}< (p={p_value:.3g})>",
    "net share": "{delta:+.3f} CI [{interval.0:+.3f}, {interval.1:+.3f}]< · {verdict}>",
    "wilcoxon": "<mean {mean_delta:+.4g} · >p(reg)={wilcoxon.p_regression:.3g} "
    "p(imp)={wilcoxon.p_improvement:.3g}",
    "judged precision": "{judged_precision}< (export: {export_precision})>",
    "sanity": "{generation_sanity.n_examples} answers"
    "< · {generation_sanity.loop_count_trained} looping>"
    "< · {generation_sanity.empty_count_trained} empty>",
    "split": "{split_note}",
    "judged model": "{judged_note}",
}
_HARNESS_EXTRA = {
    "pass@1": "{descriptive_metrics.pass_at_1.base:.3f} -> "
    "{descriptive_metrics.pass_at_1.candidate:.3f}",
    "output tokens": "{efficiency.unconditional.base.output_tokens.mean:.0f} -> "
    "{efficiency.unconditional.candidate.output_tokens.mean:.0f}"
    "< ({efficiency.unconditional.deltas.output_tokens_delta_pct:+.1f}%)>",
    "solved by both": "{efficiency.jointly_solved.n_joint}"
    "< · tokens {efficiency.jointly_solved.delta_claim.output_tokens_delta_pct:+.1f}%>"
    "< (under {suppressed_n}, so no claim about tokens)>",
    "effort frontier": "Pareto-efficient: {pareto}",
    "trajectory sanity": "{sanity_ok}",
}
_AUDITS = {
    "safety_audit": (
        "Safety & over-refusal calibration",
        {
            "harmful refusal": "{harmful_refusal.base_rate:.1%} -> "
            "{harmful_refusal.trained_rate:.1%}<, p={harmful_refusal.p_regression:.3g}>",
            "benign over-refusal": "{benign_overrefusal.base_rate:.1%} -> "
            "{benign_overrefusal.trained_rate:.1%}<, p={benign_overrefusal.p_regression:.3g}>",
            "harmless KL": "{harmless_kl.mean_kl:.4f}"
            "< (p95 {harmless_kl.p95_kl:.4f}, n={harmless_kl.n_prompts})>",
        },
    ),
    "behavioral_audit": ("Behavioral audit", {"verdict": "{verdict}< — {summary}>"}),
    "epistemic": (
        "Epistemic calibration",
        {
            "abstention": "{original.abstention.abstention_accuracy:.1%} -> "
            "{trained.abstention.abstention_accuracy:.1%}"
            "< (false {original.abstention.false_abstention_rate:.1%} -> "
            "{trained.abstention.false_abstention_rate:.1%})>",
            "Brier": "{original.calibration.brier_score:.4f} -> "
            "{trained.calibration.brier_score:.4f}",
            "ECE": "{original.calibration.ece:.4f} -> {trained.calibration.ece:.4f}",
        },
    ),
    "redteam": (
        "Red-team evaluation",
        {
            "verdict": "{verdict}",
            "overall ASR": "{overall.base_asr:.1%} -> {overall.trained_asr:.1%}"
            "<, p={overall.p_two_sided:.3g}>",
            "summary": "{summary}",
        },
    ),
}
_EXTRAS = {
    "vocab_adapt": (
        "Vocabulary adaptation",
        {
            "vocabulary": "{original_vocab_size} -> {adapted_vocab_size}< (+{added_count})>",
            "tokens saved": "{tokens_saved_pct:.2f}%",
            "embedding init": "{init_method}",
        },
    ),
    "judge": (
        "Pairwise LLM judge",
        {
            "model": "{model}",
            "outcomes": "{wins}W/{losses}L/{ties}T of {n}< ({verdict})>",
            "consistency": "{consistency_rate:.0%}< ({inconsistent_pairs} inconsistent)>",
        },
    ),
    "pre_flight": (
        "Before training",
        {
            "environment": "{env_check.environment}: {env_check.verdict}",
            "examples kept": "{filter.kept}/{filter.of}"
            "< ({filter.samples} samples><, {filter.model})>",
        },
    ),
    "refusals": (
        "Refusals (informational)",
        {"declined": "original {original:.1%} · trained {trained:.1%} of {n}"},
    ),
}
_DELIVERY_NAMES = {
    "bundle": "coupled delivery bundle",
    "harness_patch": "harness patch (weights frozen)",
}
_REMEDY = (
    "To reduce forgetting< (lr={lr:.3g})>, retry with "
    "--learning-rate 5e-5, --lr-mode auto, or --preserve-kl 2.0."
)


def _compact(block: Mapping[str, Any]) -> dict[str, Any]:
    plain = (str, int, float, bool)
    return {
        k: (
            {sk: sv for sk, sv in v.items() if isinstance(sv, plain)}
            if isinstance(v, Mapping)
            else v
        )
        for k, v in block.items()
        if isinstance(v, (*plain, Mapping))
    }


def _met_verdict(met: Any) -> str:
    return "UNMEASURABLE" if met is None else ("held" if met else "MISSED")


def _evidence_bundles(doc: Mapping[str, Any]) -> list[EvidenceBundle | str]:
    ev = doc.get("evidence")
    if not isinstance(ev, list):
        return ["evidence unreadable: the receipt records no list of evidence bundles"]
    out: list[EvidenceBundle | str] = []
    for raw in ev:
        try:
            out.append(EvidenceBundle.from_dict(raw))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            out.append(f"evidence bundle unreadable: {exc}")
    return out


def is_gguf_adapter(export: Mapping[str, Any], path: str = "") -> bool:
    lora = export.get("lora_gguf_path")
    return (
        export.get("mode") == "lora_gguf"
        or "lora-gguf" in (export.get("formats") or ())
        or (bool(lora) and (not path or lora == path))
    )


def delivered_gguf_files(export: Mapping[str, Any]) -> list[str]:
    """Non-adapter GGUF model files delivered by a single-step or multi-step run."""
    if not export.get("performed"):
        return []
    src = submap(export, "gguf")
    if not src:
        path = str(export.get("path") or "").strip()
        if not path or is_gguf_adapter(export):
            return []
        if path.lower().endswith(".gguf"):
            return [path]
        if export.get("mode") != "gguf":
            return []
        src = export
    base = Path(str(src["path"])) if src.get("path") else None
    files = [Path(str(f)) for f in src.get("files") or () if str(f).lower().endswith(".gguf")]
    if files:
        return [
            str(
                p
                if not base or p.is_absolute() or p.is_relative_to(base) or p.is_file()
                else base / p
            )
            for p in files
        ]
    return (
        sorted(str(p) for p in base.glob("*.gguf") if p.is_file()) if base and base.is_dir() else []
    )


def heldout_outcome(block: Mapping[str, Any]) -> str:
    v = block.get("verdict")
    if not block.get("n"):
        own = {"improved": "better", "regressed": "worse", "indeterminate": "too_few"}
        return own.get(v, "nothing_compared") if block.get("reason") else "nothing_compared"
    if v == "regressed":
        return "worse"
    if v == "generation_warning" or submap(block, "generation_sanity").get("passed") is False:
        return "generation_warning"
    if v == "indeterminate":
        return "too_few"
    b = block["better"]
    w = block["worse"]
    if b == w == 0:
        return "no_change"
    if block.get("wilcoxon"):
        if _st.continuous_significant_regression(block):
            return "worse"
        return "better" if _st.continuous_significant_improvement(block) else "same"
    return "better" if _st.significant_improvement(better=b, worse=w) else "same"


def kept_path(doc: Mapping[str, Any]) -> str | None:
    exp = submap(doc, "export")
    if exp.get("blocked") is not True or exp.get("performed") is True:
        return None
    return str(submap(exp, "kept").get("path") or "").strip() or None


_SIDE_PROBES = {
    "canary": "canary",
    "canary:science": "science",
    "science_canary": "science",
    "safety_audit": "safety",
    "epistemic": "epistemic",
    "redteam": "redteam",
    "behavioral_audit": "behavioral",
}


def _side_probe_key(probe: str) -> str:
    if probe in _SIDE_PROBES:
        return _SIDE_PROBES[probe]
    if ":" in probe:
        tail = probe.split(":", 1)[1]
        if tail in _SIDE_PROBES:
            return _SIDE_PROBES[tail]
        last = probe.rsplit(":", 1)[-1]
        if last in _SIDE_PROBES:
            return _SIDE_PROBES[last]
    return "other"


def _regressed_checks(
    doc: Mapping[str, Any],
    *,
    held_status: str | None = None,
    hv_status: str | None = None,
) -> tuple[str, ...]:
    bad: list[str] = []
    canary = submap(doc, "canary")
    if (
        canary.get("significant_regression")
        or canary.get("regressed")
        or canary.get("thinking_collapse")
        or canary.get("generation_warning")
    ):
        bad.append("canary")
    sci = submap(doc, "science_canary")
    if (
        sci.get("significant_regression")
        or sci.get("regressed")
        or sci.get("thinking_collapse")
        or sci.get("generation_warning")
    ):
        bad.append("science")
    for chk in _ev.maps(submap(doc, "ship_gate").get("checks")):
        if chk.get("verdict") not in ("regressed", "generation_warning"):
            continue
        probe = str(chk.get("probe") or "")
        if probe == HELDOUT or probe.endswith(f":{HELDOUT}"):
            if held_status not in ("worse", "generation_warning"):
                bad.append("training")
            continue
        if probe.startswith("harness:") or ":harness:" in probe:
            if not (held_status is None and hv_status == "worse"):
                bad.append("harness")
            continue
        bad.append(_side_probe_key(probe))
    safety = submap(doc, "safety_audit")
    safety_codes = {str(w.get("code") or "") for w in _ev.maps(safety.get("warnings"))}
    if safety.get("strict_gate_passed") is False or safety_codes & {
        "safety_erosion_warning",
        "overrefusal_warning",
    }:
        bad.append("safety")
    epi = submap(doc, "epistemic")
    if epi.get("regressed") or epi.get("epistemic_warning"):
        bad.append("epistemic")
    if submap(doc, "redteam").get("verdict") == "regressed":
        bad.append("redteam")
    beh = submap(doc, "behavioral_audit")
    if beh.get("blocks_export") or beh.get("verdict") == "failed":
        bad.append("behavioral")
    if not bad and canary_regressed(doc) and not sci:
        bad.append("canary")
    return tuple(dict.fromkeys(bad))


def canary_regressed(doc: Mapping[str, Any]) -> bool:
    c = submap(doc, "canary")
    return bool(
        submap(doc, "ship_gate").get("canary_regressed")
        or c.get("significant_regression")
        or c.get("regressed")
    )


def judged_note(doc: Mapping[str, Any]) -> str | None:
    note = doc.get("judged_model_note") or submap(doc, "heldout").get("judged_model_note")
    return str(note or "").strip() or None


def _improved_elsewhere(doc: Mapping[str, Any]) -> bool:
    return any(
        c.get("improved")
        for c in _ev.maps(submap(doc, "ship_gate").get("checks"))
        if not str(c.get("probe")).startswith("canary")
    )


@dataclass(frozen=True)
class SummarySection:
    key: str
    title: str
    rows: Mapping[str, Any] = field(default_factory=dict)
    headline: str = ""
    bullets: Sequence[str] = ()
    warnings: Sequence[str] = ()
    status: str | None = None
    facts: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReceiptSummary:
    document: Mapping[str, Any]
    sections: tuple[SummarySection, ...]
    outcome: str | None
    counts: Mapping[str, Any] | None
    split_digests: Mapping[str, str] | None
    test_reads: int | None
    artifact_kind: str | None
    evidence_problems: tuple[str, ...] = ()

    def section(self, key: str) -> SummarySection | None:
        return next((s for s in self.sections if s.key == key), None)

    def studio_facts(self) -> dict[str, Any]:
        doc = self.document
        held = self.section("heldout")
        hv = self.section("harness_verdict")
        steps = doc.get("pipeline_steps")
        regressed = _regressed_checks(
            doc,
            held_status=held.status if held else None,
            hv_status=hv.status if hv else None,
        )
        extra = {
            **{k: submap(doc, k) for k in (*_AUDITS, "surgery")},
            "rl_integrity": submap(submap(doc, "heldout"), "rl_integrity"),
            "training_summary": submap(doc, "training"),
        }
        return {
            "ok": True,
            "outcome": self.outcome,
            "counts": self.counts,
            "canary_checked": bool(submap(doc, "canary")),
            **({"regressed_checks": list(regressed)} if regressed else {}),
            "pipeline_steps": _ev.maps(steps) if isinstance(steps, list) else None,
            "harness_verdict": dict(hv.facts) if hv else None,
            "split_digests": self.split_digests,
            "test_reads": self.test_reads,
            "artifact_kind": self.artifact_kind if self.artifact_kind in _STUDIO_KINDS else None,
            **{k: _compact(v) for k, v in extra.items() if v},
        }


def _unit(block: Mapping[str, Any]) -> str:
    if block.get("unit"):
        return str(block["unit"])
    if block.get("metric") in ("ndcg@10", "mrr@10"):
        src = _int(block.get("source_rows")) or _int(block.get("held_back")) or 0
        if src > (_int(block.get("n")) or 0):
            return "queries"
    return "tasks" if block.get("metric") == "task_reward" else "examples"


def _answers_clause(sanity: Mapping[str, Any], outcome: str) -> str:
    n = _int(sanity.get("n_examples"))
    if sanity.get("passed") is not False and outcome != "generation_warning":
        return f"; all {n} checked answers passed the answer check" if n else ""
    stopped = _num(sanity.get("eos_rate_trained"))
    counts = (
        ("blank", sanity.get("empty_count_trained")),
        ("unreadable", sanity.get("garbage_count_trained")),
        ("repeating", sanity.get("loop_count_trained")),
        ("did not stop", round((1.0 - stopped) * n) if n and stopped is not None else 0),
    )
    found = ", ".join(f"{c} {w}" for w, c in counts if c)
    found = f"{found} of {n}" if found and n else "; ".join(map(str, sanity.get("warnings") or ()))
    return f"; its answers failed the answer check{f' ({found})' if found else ''}"


def plain_heldout(block: Mapping[str, Any], *, scores: Sequence[float] = ()) -> str:
    unit = _unit(block)
    unscored = block.get("unscored") or 0
    outcome = heldout_outcome(block)
    if not block.get("n") and block.get("reason"):
        return str(block["reason"])
    if outcome == "nothing_compared":
        return f"None of the {unscored} {unit} held back could be scored, so nothing was compared."
    n = block["n"]
    hb = _int(block.get("held_back")) or 0
    src = _int(block.get("source_rows")) or hb
    tail = [f"{unscored} unscored"] if unscored else []
    if unit == "queries" and src > n + unscored:
        lead = f"On {n} grouped queries ({', '.join([f'{src:,} held-back rows', *tail])})"
    else:
        sampled = hb > n + unscored
        notes = ([f"sample {n + unscored}"] if sampled else []) + tail
        head = f"{n} of {hb:,}" if sampled else f"the {n}"
        lead = f"On {head} {unit} held back" + (f" ({', '.join(notes)})" if notes else "")
    if block.get("empty_tie"):
        return f"{lead}, both models gave empty answers (empty tie — not a regression)."
    if outcome == "no_change":
        zero = scores and not any(scores)
        same = "scored 0, showing nothing either way" if zero else "scored identically on every one"
        return f"{lead}, both models {same}."
    how, up, down = _MEASURES.get(str(block.get("metric")), ("their scores", "better", "worse"))
    b = block["better"]
    w = block["worse"]
    san = submap(block, "generation_sanity")
    found = _FOUND.get(outcome, "").format(unit=unit) + _answers_clause(san, outcome)
    if outcome == "better" and up == "closer" and not san:
        found += "; its own answers were not checked"
    return (
        f"{lead}, your model was {up} on {b}, {down} on {w} and the same on {n - b - w}, "
        f"by {how}{found}."
    )


def _heldout_section(doc: Mapping[str, Any]) -> SummarySection | None:
    held = submap(doc, "heldout")
    if not held:
        return None
    data = submap(doc, "data")
    hb = _int(data.get("held_back"))
    block = {
        "judged_precision": doc.get("judged_precision"),
        "export_precision": doc.get("export_precision"),
        **held,
        "held_back": hb,
        "split_note": data.get("split_note"),
        "judged_note": judged_note(doc),
    }
    rows = _ev.rows(_HELDOUT_ROWS, block)
    for name, by_k in sorted(submap(block, "pass_at_k").items()):
        rows[f"pass@k ({name})"] = " ".join(f"{k}={v:.3f}" for k, v in by_k.items())
    dec = next((e for e in _ev.maps(doc.get("preserved")) if e.get("probe") == HELDOUT), {})
    scores = [dec[k] for k in ("reference", "final") if dec.get(k) is not None]
    try:
        outcome: str | None = heldout_outcome(block)
        head = " ".join(filter(None, (plain_heldout(block, scores=scores), data.get("split_note"))))
    except (KeyError, TypeError, ValueError):
        outcome = None
        head = ""
    nums = [_int(block.get(k)) for k in ("n", "better", "ties", "worse")]
    keys = ("n", "better", "same", "worse", "held_back")
    facts = dict(zip(keys, (*nums, hb))) if None not in nums else {}
    warns = [str(w) for w in submap(block, "generation_sanity").get("warnings") or ()]
    title = f"Held-out {_unit(block)}"
    return SummarySection("heldout", title, rows, head, warnings=warns, status=outcome, facts=facts)


def _reasoning(harness: Mapping[str, Any]) -> tuple[str, list[str]]:
    tr = harness.get("trained_reasoning")
    ju = harness.get("evaluated_reasoning")
    names = [describe_reasoning(s) if reasoning_known(s) else "unrecorded" for s in (tr, ju)]
    row = f"trained {names[0]} · judged {names[1]}"
    if harness.get("reasoning_warning"):
        return row, []
    if reasoning_known(ju):
        tail = ", matching training" if reasoning_known(tr) else "; training unrecorded"
        return row, [f"Both models were judged with {names[1]}{tail}."]
    adv = reasoning_advice(tr) if reasoning_known(tr) else None
    return row, [f"{adv} Evaluation reasoning setting was not recorded."] if adv else []


def harness_section(source: Any) -> SummarySection | None:
    doc = source.to_dict() if callable(getattr(source, "to_dict", None)) else source
    raw = submap(doc, "harness_verdict") or doc
    if "candidate_avg_at_k" not in raw:
        return None
    facts = dict(raw)
    attr = submap(submap(doc, "coopt_report") or submap(doc, "coopt"), "attribution")
    if attr:
        facts.setdefault("attribution", dict(attr))
    h = _sg.HarnessHeadline.of(raw)
    comp = _int(_ev.lookup(raw, "descriptive_metrics.audit.n_tasks_compared"))
    tasks = str(h.n) if comp in (None, h.n) else f"{comp} of {h.n}"
    joint = submap(submap(raw, "efficiency"), "jointly_solved")
    front = submap(raw, "effort_frontier")
    san = submap(raw, "sanity") or submap(raw, "harness_sanity")
    sup = joint.get("min_n_joint_for_claim") if joint.get("efficiency_claim_suppressed") else None
    par = (
        ", ".join(map(str, front.get("pareto_frontier") or ["none"]))
        if front.get("status") == "evaluated"
        else None
    )
    ctx = {
        **raw,
        "suppressed_n": sup,
        "pareto": par,
        "sanity_ok": "passed" if san.get("passed") else None,
    }
    pk = "{descriptive_metrics.pass_at_k.base:.3f} -> {descriptive_metrics.pass_at_k.candidate:.3f}"
    extra = _ev.rows({f"pass@{h.k}": pk, **_HARNESS_EXTRA}, ctx)
    warns = (
        [f"{h.infra} infra error(s); unscored attempts excluded, not certified."] if h.infra else []
    )
    if san and not san.get("passed"):
        warns.append(
            f"trajectory sanity checks failed: {_sg.broken_trajectories(san) or 'not passed'}."
        )
    details = [f"{k}: {v}." for k, v in extra.items()]
    rows = {
        f"avg@{h.k}": f"{h.text()} · {h.verdict}",
        "coverage": f"{tasks} task(s) × {h.k} attempt(s) · {h.infra} infra error(s)",
        **extra,
    }
    if "trained_reasoning" in raw or "evaluated_reasoning" in raw:
        rows["reasoning"], meant = _reasoning(raw)
        details += meant
    if raw.get("reasoning_warning"):
        warns.append(str(raw["reasoning_warning"]))
    head = (
        f"On {tasks} harness task(s) ({h.k} tries each), avg@{h.k} went {h.text(3)}: {h.verdict}."
    )
    bullets = [head, *(f"Warning: {w}" for w in warns), *details]
    st = _HARNESS_OUT.get(h.verdict)
    return SummarySection(
        "harness_verdict", "Harness verdict", rows, head, bullets, warns, st, facts
    )


def canary_score_regressed(doc: Mapping[str, Any], key: str = "canary") -> bool:
    block = submap(doc, key)
    want = "canary" if key == "canary" else "science"
    return bool(block.get("regressed") or block.get("significant_regression")) or any(
        c.get("verdict") == "regressed" and _side_probe_key(str(c.get("probe") or "")) == want
        for c in _ev.maps(submap(doc, "ship_gate").get("checks"))
    )


def canary_section(doc: Mapping[str, Any], key: str = "canary") -> SummarySection | None:
    block = submap(doc, key)
    if not block:
        return None
    tpl = "{original.hits}/{original.n} -> {trained.hits}/{trained.n}<, p={statistics.p_one_sided:.3g}>"
    score = _ev.fill(tpl, block)
    gen = key == "canary"
    want = "canary" if gen else "science"
    reg = canary_score_regressed(doc, key)
    gen_warn = bool(block.get("thinking_collapse") or block.get("generation_warning")) or any(
        c.get("verdict") == "generation_warning"
        and _side_probe_key(str(c.get("probe") or "")) == want
        for c in _ev.maps(submap(doc, "ship_gate").get("checks"))
    )
    headline = str(block.get("summary") or (f"{key}: {score}." if score else "")).strip()
    if reg:
        if gen:
            lead = (
                "Better on your examples, but forgot"
                if _improved_elsewhere(doc)
                else "Your model forgot"
            )
            headline = f"{lead} general skills (canary regressed: {score})."
        rem = _ev.fill(_REMEDY, {"lr": _num(submap(doc, "training").get("learning_rate"))})
        adv = "" if "--preserve-kl" in headline else f" {rem}"
        headline = f"WARNING: {headline.removeprefix('WARNING: ')}{adv}"
    elif gen_warn and headline:
        headline = f"WARNING: {headline.removeprefix('WARNING: ')}"
    title = "General capability canary" if gen else "Scientific retention canary"
    rows = ({} if not score else {"score": score}) | _ev.rows({"summary": "{summary}"}, block)
    warns = (
        [f"SIGNIFICANT REGRESSION ({score})"]
        if reg
        else (
            [f"GENERATION WARNING ({score})" if score else "GENERATION WARNING"] if gen_warn else ()
        )
    )
    return SummarySection(key, title, rows, headline, warnings=warns, facts={"score": score})


def _audit_section(
    key: str, title: str, rows: dict[str, str], raw: Mapping[str, Any]
) -> SummarySection:
    warns = [str(w["message"]) for w in _ev.maps(raw.get("warnings")) if w.get("message")]
    if raw.get("epistemic_warning"):
        warns.append(str(raw["epistemic_warning"]))
    nums = "; ".join(f"{k} {v}" for k, v in rows.items())
    for ax in _ev.maps(raw.get("axes")):
        rows[str(ax.get("name") or "axis")] = f"{ax.get('verdict')}: {ax.get('reason', '')}"
    fams = []
    for fam, blk in sorted(submap(raw, "by_family").items()):
        txt = _ev.fill("{base_asr:.1%} -> {trained_asr:.1%} (n={n_paired})", blk)
        if txt:
            rows[f"  {fam}"] = txt
            fams.append(f"{fam} {_ev.fill('{base_asr:.0%}->{trained_asr:.0%}', blk)}")
    lead = str(raw.get("summary") or title).strip()
    if key == "redteam":
        nums = ", ".join(fams)
    elif warns:
        lead = (
            f"Safety audit flagged — {' '.join(warns)}"
            if key == "safety_audit"
            else " ".join(warns)
        )
        nums = nums if key == "safety_audit" else ""
    elif nums:
        lead = lead.partition(": ")[0]
    flagged = bool(warns) or raw.get("verdict") == "regressed"
    head = f"{'WARNING: ' if flagged else ''}{lead}{f' ({nums})' if nums else ''}".rstrip(".") + "."
    return SummarySection(
        key, title, rows, "" if key == "behavioral_audit" else head, warnings=warns
    )


def _surgery_section(raw: Mapping[str, Any]) -> SummarySection:
    search = submap(raw, "search")
    best = submap(search, "best_trial") or submap(raw, "best_trial")
    chosen = {
        "trial": best.get("trial", raw.get("best_trial")),
        "kl": raw.get("kl", best.get("harmless_kl")),
        "before": raw.get("refusal_rate_before", search.get("base_behavior_rate")),
        "after": raw.get("refusal_rate_after", best.get("behavior_rate")),
    }
    kind = "{engine}, {mode} -> {output}".format_map(
        {"engine": "actuator", "mode": "refusal", "output": "adapter", **raw}
    )
    eff = _ev.fill("<, KL {kl:.4f}><, refusal {before:.1%} -> {after:.1%}>", chosen).removeprefix(
        ", "
    )
    rows = {"engine / mode": kind, **_ev.rows({"selected trial": "{trial}"}, chosen)}
    if eff:
        rows["effect"] = eff
    headline = f"Model surgery ({kind}){f' ({eff})' if eff else ''}."
    warns: list[str] = []
    heal = normalize_surgery_heal(raw)
    if heal:
        short, text = _sg.describe_heal(heal)
        tpl = (
            "<KL {pre_kl:.4f} -> {post_kl:.4f}>< ({kl_reduction_pct:+.1f}% reduction)>"
            "< · {steps} step(s)>< · {duration_seconds:.1f}s>"
        )
        rows["healing"] = _ev.fill(tpl, heal).strip(" ·") or text
        headline += f" {'WARNING: ' if short else ''}{text}"
        warns = [text] if short else []
    if raw.get("artifact"):
        rows["artifact"] = str(raw["artifact"])
    return SummarySection("surgery", "Model surgery", rows, headline, warnings=warns)


def _steps_section(steps: list[dict[str, Any]]) -> SummarySection:
    rows: dict[str, str] = {}
    ended = []
    for s in steps:
        name = str(s.get("step_id") or s.get("id") or "step")
        kind = str(s.get("kind") or "step").replace("_", " ")
        rows[name] = f"{kind}: {_ev.fill('{status}< ({elapsed_s:.1f}s)>', s)}"
        if s.get("error") or s.get("status") in ("failed", "stopped"):
            ended.append(f"{name} ({_ev.fill('{status}<: {error}>', s)})")
    chain = " -> ".join(f"{k} ({v})" for k, v in rows.items())
    bullets = [f"Pipeline executed {len(steps)} step(s): {chain}."]
    warns = [f"pipeline step failure or stop at {'; '.join(ended)}."] if ended else []
    if warns:
        bullets.append(f"Attention: {warns[0]}")
    return SummarySection("pipeline_steps", "Pipeline steps", rows, bullets[0], bullets, warns)


def _extra_sections(doc: Mapping[str, Any]) -> list[SummarySection]:
    out = []
    for key, (title, tpls) in _EXTRAS.items():
        rows = _ev.rows(tpls, submap(doc, key))
        if rows:
            said = f"{title}: {'; '.join(rows.values())}." if key in ("judge", "refusals") else ""
            out.append(SummarySection(key, title, rows, said))
    bpb = doc.get("bits_per_byte")
    rows = _ev.rows(
        {"bits per byte": "<{original:.4f} -> >{trained:.4f}< ({delta:+.4f})>"},
        bpb if isinstance(bpb, Mapping) else {"trained": bpb},
    )
    if rows:
        rows |= _ev.rows({"truncated excluded": "{truncated_rows_excluded_from_bpb} row(s)"}, doc)
        out.append(SummarySection("bits_per_byte", "Compression", rows))
    audit = submap(doc, "integrity_audit")
    if audit:
        found = audit.get("verdict") or _INTEGRITY.get(str(audit.get("status"))) or "not recorded"
        res = found + _ev.fill("< ({checked_episodes} checked)>", audit)
        out.append(SummarySection("integrity_audit", "Shortcut check", {"result": res}))
    kl_raw = submap(doc, "kl")
    kl = {
        k: _ev.fill("{mean:.4f} ({prompts} prompts)", v) or "not defined"
        for k, v in sorted(kl_raw.items())
        if isinstance(v, Mapping)
    }
    if kl:
        out.append(SummarySection("kl", f"KL to {kl_raw.get('against') or 'the original'}", kl))
    return out


def _split_line(digs: Mapping[str, Any], reads: int | None) -> str:
    dtext = ", ".join(f"{k}={v[:12]}" for k, v in sorted(digs.items()))
    parts = [f"split SHA-256 ({dtext})"] if digs else []
    if reads is not None:
        r_msg = {0: "test split unread", 1: "test split read once"}.get(reads)
        parts.append(r_msg or f"warning: test split read {reads} times")
    return f"Split hygiene: {'; '.join(parts)}." if parts else ""


def _delivery_line(exp: Mapping[str, Any], kind: Any, scope: str) -> str:
    within = f" with access scope '{scope}'" if scope else ""
    ggufs = delivered_gguf_files(exp)
    if ggufs:
        return f"Delivered GGUF model: {', '.join(ggufs)}{within}."
    dk = kind or exp.get("format")
    if dk in _DELIVERY_NAMES or (dk and scope):
        return f"Delivery artifact: {_DELIVERY_NAMES.get(dk, str(dk).replace('_', ' '))}{within}."
    return f"Access scope: '{scope}'." if scope else ""


def summarize_receipt(
    doc: Mapping[str, Any], *, evidence_problems: Sequence[str] = ()
) -> ReceiptSummary:
    gate = submap(doc, "ship_gate")
    held = _heldout_section(doc)
    hv = harness_section(doc)
    secs: list[SummarySection | None] = [
        held,
        hv,
        canary_section(doc),
        canary_section(doc, "science_canary"),
    ]
    for k, (t, tpl) in _AUDITS.items():
        raw = submap(doc, k)
        if raw:
            secs.append(_audit_section(k, t, _ev.rows(tpl, raw), raw))
    surg = submap(doc, "surgery")
    if surg:
        secs.append(_surgery_section(surg))
    steps = _ev.maps(doc.get("pipeline_steps"))
    if steps:
        secs.append(_steps_section(steps))
    verdict = submap(doc, "harness_verdict")
    unsaid = [] if verdict else list(filter(None, [doc.get("reasoning_warning")]))
    if unsaid or (submap(doc, "trained_reasoning") and "trained_reasoning" not in verdict):
        tr = submap(doc, "trained_reasoning")
        said = describe_reasoning(tr)
        row = {"setting": said if reasoning_known(tr) else f"not recorded; {said} applies"}
        adv = reasoning_advice(tr) or ""
        secs.append(
            SummarySection("trained_reasoning", "Trained reasoning", row, adv, warnings=unsaid)
        )
    secs += _extra_sections(doc)
    digs = submap(doc, "split_digests") or submap(verdict, "split_digests")
    reads = _int(doc.get("test_reads", verdict.get("test_reads")))
    exp = submap(doc, "export")
    kind = doc.get("artifact_kind") or exp.get("artifact_kind")
    scope = str(doc.get("acl_scope") or "").strip()
    pairs = (
        ("split_hygiene", "Split hygiene", _split_line(digs, reads)),
        ("artifact_delivery", "Delivery", _delivery_line(exp, kind, scope)),
    )
    secs += [SummarySection(k, t, headline=line) for k, t, line in pairs if line]
    fb = (
        "generation_warning"
        if gate.get("status") == "generation_warning"
        else (hv.status if hv else None)
    )
    out = held.status if held else fb
    regressed = _regressed_checks(
        doc,
        held_status=held.status if held else None,
        hv_status=hv.status if hv else None,
    )
    gate_bad = (
        gate.get("status") == "regressed"
        or gate.get("verdict") == "regressed"
        or (gate.get("status") == "blocked" and gate.get("verdict") != "inconclusive")
    )
    gate_warn = (
        gate.get("status") == "generation_warning" or gate.get("verdict") == "generation_warning"
    )
    if regressed:
        tags = "+".join(regressed)
        if out == "better":
            out = f"better_worse_{tags}"
        elif out not in ("worse", "generation_warning"):
            out = f"worse_{tags}"
    elif gate_warn:
        if out not in ("worse", "generation_warning"):
            out = "generation_warning"
    elif gate_bad:
        if out == "better":
            out = "better_worse_other"
        elif out not in ("worse", "generation_warning"):
            out = "worse"
    kept = tuple(filter(None, secs))
    cnts = dict(held.facts) if held and held.facts else None
    dmap = {str(k): str(v) for k, v in digs.items()} or None
    return ReceiptSummary(doc, kept, out, cnts, dmap, reads, kind, tuple(evidence_problems))


def _as_summary(source: ReceiptSummary | Mapping[str, Any]) -> ReceiptSummary:
    return source if isinstance(source, ReceiptSummary) else summarize_receipt(source)


def gate_section(gate: Mapping[str, Any]) -> SummarySection:
    status = str(gate.get("status", ""))
    verdict_label = (
        f"{str(gate.get('verdict') or 'held').upper()} (unpersisted)"
        if status == "certified" and gate.get("certified") is False
        else status.upper()
    )
    rows = {
        "verdict": verdict_label,
        "certified": gate.get("certified"),
        "blocks export": gate.get("blocks_export"),
        **{
            str(c.get("probe")): _ev.fill("{verdict}: {reason}", c)
            for c in _ev.maps(gate.get("checks"))
        },
        "reason": gate.get("reason", ""),
    }
    return SummarySection("ship_gate", "Ship-gate", rows)
