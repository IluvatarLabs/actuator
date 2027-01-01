"""A run in plain English, and the document behind ``explain --json``."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import starmap
from pathlib import Path
from typing import Any

from actuator.audit import evidence as _ev, receipt as _rec, summary as _sum
from actuator.audit.evidence import submap
from actuator.audit.summary import (
    ReceiptSummary,
    canary_regressed as canary_regressed,
    judged_note as plain_judged_note,
    kept_path as kept_path,
    plain_heldout as plain_heldout,
)
from actuator.errors import ActuatorRefusal
from actuator.eval import stats as _st
from actuator.eval.spec import HELDOUT
from actuator.recipes.registry import find_block

BRIEF_SCHEMA = "actuator.brief/v1"
PLAIN_UNVERIFIED = (
    "Warning: this report, or a file it relies on, has changed since the run wrote it or "
    "cannot be checked, so none of the sentences below can be trusted."
)
_OMIT = {
    "behavioral_audit",
    "judged_precision",
    "export_precision",
    "bits_per_byte",
    "pre_flight",
    "integrity_audit",
}
_OPTIONAL = (
    *(k for k in _rec._OPTIONAL if k not in _OMIT),
    "export",
    "trained_reasoning",
    "pipeline_steps",
)
_FRIENDLY = {
    "canary": "general skills",
    "canary:science": "scientific knowledge",
    "safety_audit": "safety",
    "epistemic": "saying when it does not know",
    "redteam": "resisting red-team prompts",
    "surgery_heal": "recovery healing",
    "harness:avg@k": "harness task accuracy (avg@k)",
    "harness:infra": "harness infrastructure stability",
    "harness:sanity": "harness trajectory sanity",
}
_JUDGED_IN_4BIT = (
    "This comparison judged the 4-bit loaded model with its adapter in memory; merging to "
    "16-bit weights for export can shift outputs slightly."
)
_NO_CHECK = (
    "This run's record holds no check of the trained model, so nothing says whether it improved."
)
_NEVER_CHECKED = (
    "Nothing was checked: this run did not compare your model with the original, "
    "and it can still be exported."
)
_TRY = "Try a lower learning rate, automatic learning-rate scaling, or KL preservation."
_EXTRA_TRAINS = {"coopt", "trace_sft", "embed", "rerank"}
_EXTRA_ACTIONS = {"export", "kernel_opt", "soft_prompt_compose"}


class NarrationError(ActuatorRefusal, ValueError):
    """A run directory this build cannot compile a brief from."""


@dataclass(frozen=True)
class RunBrief:
    document: Mapping[str, Any]
    evidence: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(dict(self.document))


def _step_role(kind: Any) -> str:
    b = find_block(kind)
    if b is None:
        return "other"
    if (b.trains and b.stage == 1) or b.kind in _EXTRA_TRAINS:
        return "train"
    return "mutate" if 2 <= b.stage <= 6 else "other"


def brief_document(doc: Mapping[str, Any], evidence: Sequence[str]) -> dict[str, Any]:
    run = doc.get("run")
    if not isinstance(run, Mapping):
        raise NarrationError(
            "this receipt has no 'run' block, so there is no run to describe. Re-run, or point "
            "`explain` at a directory holding an intact receipt.json."
        )
    held = dict(submap(doc, "heldout"))
    if held:
        held["outcome"] = _sum.heldout_outcome(held)
        hb = submap(doc, "data").get("held_back")
        if hb is not None:
            held["held_back"] = hb
    ctl = doc.get("control")
    info = {
        **{k: run.get(k, "") for k in ("id", "model", "transform", "backend")},
        "seed": run.get("seed", 0),
        "budget_steps": run.get("budget_steps", 0),
        "steps_run": submap(doc, "training").get("steps"),
        "status": "control omitted"
        if ctl == "omitted"
        else str(submap(doc, "contract").get("status", "unknown")),
        "recipe": run.get("source"),
        "control": ctl,
        "recipe_sha256": submap(doc, "provenance").get("recipe_sha256"),
        "named_recipes": run.get("named_recipes"),
    }
    props = [
        {
            **e,
            "verdict": _sum._met_verdict(e.get("met")),
            "invariant": e.get("kind") == "no_regression",
        }
        for e in doc.get("preserved") or ()
    ]
    return {
        "schema": BRIEF_SCHEMA,
        "run": info,
        "stages": list(doc.get("flow") or ()),
        "properties": props,
        "gate": dict(submap(doc, "ship_gate")),
        "evidence": list(evidence),
        "training": doc.get("training"),
        "heldout": held or None,
        **{k: doc[k] for k in _OPTIONAL if doc.get(k) is not None},
        "notes": [],
    }


def compile_brief(run_dir: str | Path) -> RunBrief:
    root = Path(run_dir)
    root = root.parent if root.is_file() else root
    if not root.is_dir():
        raise NarrationError(
            f"{root} is not a directory. `actuator explain` reads a report directory "
            "written by `actuator run` -- point it at the path the recipe's 'report:' key names."
        )
    doc = _rec.read_receipt(root)
    probs = _rec.verify_receipt(root, doc)[1]
    return RunBrief(brief_document(doc, probs), tuple(probs))


def plain_canary(doc: Mapping[str, Any]) -> str | None:
    sec = _sum.canary_section(doc)
    return sec.headline or None if sec else None


def plain_harness_verdict(source: Any) -> list[str]:
    sec = _sum.harness_section(source)
    return list(sec.bullets) if sec else []


def chance(real: bool) -> str:
    return (
        "the difference is unlikely to be chance"
        if real
        else "the data cannot tell this apart from no change"
    )


def points(low: float, high: float) -> str:
    return f"the change is between {100 * low:+.1f} and {100 * high:+.1f} points"


def _preserved_line(entry: Mapping[str, Any]) -> str:
    st = submap(entry, "statistics")
    before = float(entry["reference"])
    after = float(entry["final"])
    if st:
        n = st["n"]
        lo, hi = st["delta_ci"]
        g = st["gains"]
        ls = st["losses"]
        p = _st.mcnemar_exact(gains=min(g, ls), losses=max(g, ls))[0]
        conf = 100 * st.get("confidence", 1 - st["alpha"])
        score = (
            f"On {n} {entry['probe']} questions, your model got {round(after * n)} right vs "
            f"{round(before * n)} original; {chance(p <= st['alpha'])} "
            f"({conf:g}% CI: {points(lo, hi)})"
        )
    else:
        score = f"On {entry['probe']}, your model scored {after:.1%} vs {before:.1%} original"
    tol = entry.get("tolerance") or 0.0
    met = entry.get("met")
    if met is None:
        res = "comparison could not resolve a drop"
    elif met:
        res = "stayed within tolerance" if tol else "did not fall below original"
    else:
        res = f"fell more than {100 * tol:g} pts" if tol else "fell below original"
    return f"{score}; {res}."


def _compared(summary: ReceiptSummary) -> dict[str, str]:
    held = summary.section("heldout")
    entries = {str(e.get("probe")): e for e in _ev.maps(summary.document.get("preserved"))}
    said = {HELDOUT: held.headline} if held and held.headline else {}
    if held:
        entries.pop(HELDOUT, None)
    return said | {probe: _preserved_line(entry) for probe, entry in entries.items()}


def plain_results(source: ReceiptSummary | Mapping[str, Any]) -> list[str]:
    return list(_compared(_sum._as_summary(source)).values())


def _names(probes: Sequence[str], unit: str) -> str:
    named = [f"the {unit} you held back" if p == HELDOUT else _FRIENDLY.get(p, p) for p in probes]
    if len(named) > 1:
        return f"{', '.join(named[:-1])} and {named[-1]}"
    return named[0] if named else "the declared checks"


def plain_gate(source: ReceiptSummary | Mapping[str, Any]) -> str:
    doc = _sum._as_summary(source).document
    gate = submap(doc, "ship_gate")
    status = gate.get("status")
    if not isinstance(status, str):
        return _NO_CHECK
    unit = _sum._unit(submap(doc, "heldout"))
    reason = str(gate.get("reason") or "").strip().rstrip(".")
    checks = _ev.maps(gate.get("checks"))
    by_v: dict[str, list[str]] = {}
    for c in checks:
        by_v.setdefault(str(c.get("verdict")), []).append(str(c.get("probe")))
    blocked = bool(gate.get("blocks_export") or status == "blocked")
    kept = "it was not exported; it is kept, and you can export it anyway"
    out = (
        (kept if kept_path(doc) else "it is not exported")
        if blocked
        else ("it is not certified; it can still be exported, so you can try it")
    )
    if canary_regressed(doc):
        skills = [
            label
            for key, label in (
                ("canary", "general skills"),
                ("science_canary", "scientific skills"),
            )
            if _sum.canary_score_regressed(doc, key)
        ]
        if not skills and not submap(doc, "canary") and not submap(doc, "science_canary"):
            skills = ["general skills"]
        if skills:
            what = " and ".join(skills)
            lead = "better on your examples, but" if _sum._improved_elsewhere(doc) else "your model"
            return f"Warning: {lead} forgot {what}, so {out}."
    if status == "certified":
        held = by_v.get("held", []) + by_v.get("passed", [])
        met = {e.get("probe"): e.get("met") for e in _ev.maps(doc.get("preserved"))}
        unres = [p for p in held if p in met and met[p] is None]
        tail = (
            f", but on {_names(unres, unit)} the comparison could not show it lost nothing"
            if unres
            else ""
        )
        return (
            f"Your model did not do measurably worse than original on {_names(held, unit)}, "
            f"so it can be exported{tail}."
        )
    if status == "blocked":
        cands = ("regressed", "generation_warning", "indeterminate")
        status = next((v for v in cands if v in by_v or v == gate.get("verdict")), None)
        if status is None:
            why = f" ({reason})" if reason else ""
            return f"The checks that decide it were not measured{why}, so {out}."
    if status == "regressed":
        lost = by_v.get("regressed", [])
        if lost == ["surgery_heal"]:
            chk = next((c for c in checks if c.get("probe") == "surgery_heal"), {})
            detail = str(chk.get("reason") or reason or "Recovery healing failed").rstrip(".")
            body = f"{'' if blocked else 'Warning: '}{detail}"
        else:
            lead = "Your model" if blocked else "Warning: your model"
            why = f" ({reason})" if reason and not lost else ""
            body = f"{lead} did measurably worse than original on {_names(lost, unit)}{why}"
        return f"{body}, so {out}."
    if status == "generation_warning":
        bad = _names(by_v.get("generation_warning", [HELDOUT]), unit)
        return f"Warning: generated replies failed sanity checks on {bad}, so {out}."
    if status == "indeterminate":
        unk = by_v.get("indeterminate", [])
        if not blocked and unk == ["safety_audit"] and reason:
            return f"{reason}. It can still be exported."
        end = out if blocked else "the model is not certified; it can still be exported"
        return f"There is no decisive verdict on {_names(unk, unit)}, so {end}."
    if status == "failed":
        return f"{reason or 'A pipeline step failed'}, so the run is not certified and was not exported."
    if status == "stopped":
        return f"{reason or 'The pipeline stopped at a step boundary as requested'}."
    if status != "not_applicable":
        raise KeyError(status)
    adv = submap(doc, "data").get("split_advisory")
    return f"{adv} It can still be exported." if adv else _NEVER_CHECKED


def plain_gate_reason(doc: Mapping[str, Any]) -> str:
    summary = _sum.summarize_receipt(doc)
    compared = _compared(summary)
    said = []
    for chk in _ev.maps(submap(doc, "ship_gate").get("checks")):
        probe = str(chk.get("probe"))
        held = chk.get("verdict") in ("held", "passed")
        sec = summary.section(probe)
        if probe in ("canary", "canary:science"):
            asked = "general" if probe == "canary" else "scientific"
            tail = "held" if held else f"were partly forgotten. {_TRY}"
            said.append(f"Its {asked} skills, tested on separate questions, {tail}")
        elif probe == "harness:avg@k":
            sc = _ev.fill(": {final:.0%} vs {reference:.0%} original ({verdict})", chk)
            said.append(f"Actuator scored the improved agent and original on held-back tasks{sc}")
        elif probe in compared:
            said.append(compared[probe])
        elif sec and sec.headline:
            said.append(sec.headline)
        elif not (held and probe.startswith("harness:")):
            r = str(chk.get("reason") or f"{probe} was checked")
            said.append(r[:1].upper() + r[1:])
    ended = [f"{line.rstrip('.')}." for line in said]
    note = _JUDGED_IN_4BIT if plain_judged_note(doc) else ""
    return " ".join(filter(None, [*ended, plain_gate(summary), note]))


def plain_account_result(doc: Mapping[str, Any], run_dir: str | Path | None = None) -> list[str]:
    """Truthful ``Result`` lines for ``actuator run``'s closing account."""
    gate = submap(doc, "ship_gate")
    steps = _ev.maps(doc.get("pipeline_steps"))
    base = str(submap(doc, "run").get("transform") or "").removeprefix("pipeline:")
    trains = (
        any(_step_role(s.get("kind")) == "train" for s in steps)
        if steps
        else base != "judge" and (_step_role(base) == "train" or bool(submap(doc, "training")))
    )
    results = plain_results(doc)
    if trains or results:
        if gate.get("status") not in (None, "certified") or canary_regressed(doc):
            results.append(plain_gate(doc))
        return results or ["Training completed."]
    from actuator.audit.report import step_quantized_lines

    ok = [s for s in steps if s.get("status") == "ok"]
    mode = submap(doc, "export").get("mode")
    out: list[str] = []
    for s in ok:
        k = str(s.get("kind") or "")
        if k == "quantize":
            m = submap(s, "metrics")
            rt = str(m.get("runtime") or s.get("artifact_kind") or mode or "")
            tag = rt.upper() if rt in ("gguf", "mlx") else rt
            parts = (tag, m.get("scheme"), m.get("algorithm") or m.get("mlx_method"))
            bits = ", ".join(map(str, filter(None, parts)))
            out.append(f"Quantization completed{f' ({bits})' if bits else ''}.")
        elif _step_role(k) != "other" or k in _EXTRA_ACTIONS:
            out.append(f"{k.replace('_', ' ').capitalize()} completed.")
    if not out:
        out.append(f"{base.replace('_', ' ').capitalize() or 'Run'} completed.")
    checks = step_quantized_lines(ok, run_dir)
    st = str(gate.get("status") or "")
    if checks:
        verdict = "passed" if st == "certified" else (gate.get("verdict") or st or "checked")
        out.append(f"Quality check ({verdict}): {'; '.join(checks)}.")
    elif st == "certified":
        rs = [
            str(c["reason"]).strip().rstrip(".")
            for c in _ev.maps(gate.get("checks"))
            if c.get("reason")
        ]
        if rs:
            out.append(f"Verification passed: {'; '.join(rs)}.")
    elif st:
        out.append(plain_gate(doc))
    return out


def _named_recipe_lines(run: Mapping[str, Any]) -> list[str]:
    named = submap(run, "named_recipes")
    if not named:
        return []

    def spelled(key: str, val: Any) -> str:
        flag = "--" + key.rpartition(".")[2].replace("_", "-")
        if isinstance(val, bool):
            return flag if val else f"--no-{flag[2:]}"
        return f"{flag} {val if isinstance(val, str) else json.dumps(val)}"

    names = " then ".join(f"the {name} recipe" for name in named["names"])
    ov = named.get("overrides")
    if ov is None:
        said = " and what you set, which was later changed in the recipe file"
    else:
        said = f" and what you set: {', '.join(starmap(spelled, ov.items()))}" if ov else ""
    out = [f"The settings are Actuator's defaults, with {names} applied over them{said}."]
    for key, val in submap(named, "chosen").items():
        pick, _, why = val.partition(": ")
        out.append(f"Actuator chose {key.rsplit('.', 1)[-1].replace('_', ' ')}={pick}: {why}.")
    return out


def _cost_line(doc: Mapping[str, Any]) -> str:
    traded = submap(doc, "traded")
    took = (
        f"{float(traded.get('wall_clock_seconds', traded.get('wall_seconds')) or 0.0):.1f} seconds"
    )
    tx = str(submap(doc, "run").get("transform") or "")
    if tx == "judge":
        heal = _sum.normalize_surgery_heal(submap(doc, "surgery"))
        if heal:
            ran = _ev.fill("trained for {steps} step(s)", heal) or "ran"
            return f"Recovery LoRA healing {ran}; surgery and verification took {took}."
        return f"Nothing was trained; the comparison took {took}."
    if tx.startswith("pipeline:"):
        steps = _ev.maps(doc.get("pipeline_steps"))
        done = sum(s.get("status") == "ok" for s in steps)
        states = {s.get("status") for s in steps}
        if doc.get("withheld_reason") and not (states & {"failed", "stopped"}):
            return f"{doc['withheld_reason']} The whole run took {took}."
        if states & {"failed", "stopped"}:
            why = "after a failed step" if "failed" in states else "at a step boundary"
            lead = f"The pipeline stopped {why} ({done}/{len(steps)} completed)"
        elif any(_step_role(s.get("kind")) != "other" for s in steps):
            lead = f"The multi-step pipeline completed {done}/{len(steps)} step(s)"
        else:
            lead = f"Model weights stayed frozen across {done} completed step(s)"
        return f"{lead}, and the whole run took {took}."
    tr = submap(doc, "training")
    ran = tr.get("steps")
    planned = tr.get("max_steps")
    res = "resumed and " if tr.get("resume_from_checkpoint") else ""
    lead = (
        "How far training got was not recorded"
        if ran is None or planned is None
        else f"Training {res}{'ran to its planned end' if ran >= planned else 'ended early'}"
    )
    return f"{lead}, and the whole run took {took}."


def render_receipt_plain(source: ReceiptSummary | Mapping[str, Any]) -> list[str]:
    summary = _sum._as_summary(source)
    doc = summary.document
    said = {s.key: list(s.bullets) or [s.headline] for s in summary.sections}
    out = (
        _named_recipe_lines(submap(doc, "run"))
        + said.pop("pipeline_steps", [])
        + plain_results(summary)
    )
    said.pop("heldout", None)
    out += said.pop("harness_verdict", []) + said.pop("trained_reasoning", [])
    out += [plain_gate(summary), plain_judged_note(doc) or ""]
    out += [line for lines in said.values() for line in lines]
    return [line for line in (*out, _cost_line(doc)) if line]
