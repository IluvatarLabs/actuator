"""``search.json`` — the ``actuator.search/v1`` document, its verified reader and its text."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.audit import evidence as _ev
from actuator.audit.evidence import EvidenceBundle, submap
from actuator.audit.narrate import chance, points
from actuator.errors import ActuatorRefusal

SEARCH_SCHEMA = "actuator.search/v1"
SEARCH_FILENAME = "search.json"
_HEAD = {
    "reason": "{reason}",
    "base recipe": "{base.recipe} ({base.sha256})",
    "objective": "{name} {objective.metric}, {objective.direction}, ranked on {n_dev} dev items; "
    "{n_unseen} unseen items held out (split seed {splits.seed})",
    "base run": "{base.status}  dev {base_dev}  unseen {base_unseen}  {base_params}",
    "trials": "{ran} of {budget.trials} budgeted"
    "<; {repeats} repeated an earlier configuration and did not run>",
    "sampler": "Optuna TPE, seed {study.seed}: random draws until {study.startup_trials} trials "
    "have completed or been pruned, TPE after",
}
_CHOSEN = {
    "chosen": "trial #{trial} seed {seed}  dev {dev_score:.3f}  unseen {unseen_score:.3f}  "
    "95% CI [{unseen_ci.0:.3f}, {unseen_ci.1:.3f}]",
    "tied": "tied on mean dev score with {tied}; the lower trial number was chosen",
    "gate": "ship-gate {ship_gate.status}: {blocks} the export, {certified}",
    "paired": "paired vs base on unseen: {unseen_paired.gains} gained, {unseen_paired.losses} lost, "
    "delta 95% CI [{unseen_paired.delta_ci.0:+.3f}, {unseen_paired.delta_ci.1:+.3f}]",
    "art": "artifact {artifact.path} ({artifact.sha256})",
}
_TAIL = {
    "budget curve": "{curve}  (expected best dev score of k draws, with replacement, from the {n_curve})",
    "pareto front": "{front}: dev score (maximize) against {pareto.secondary.kind} "
    "({pareto.secondary.direction}); finalists come from the front",
    "pruning": "Optuna MedianPruner at {pruning.cadence} (startup {pruning.n_startup_trials}, "
    "min {pruning.n_min_trials}): {n_decisions} decision(s), {n_stopped} stopped",
    "contamination": "{contamination.status} ({contamination.method}{enforced}) of {whose} training data"
    "< {contamination.dataset}>: {overlap}",
}


def write_search(out_dir: str | Path, document: Mapping[str, Any]) -> Path:
    return _ev.write_with_digest(Path(out_dir) / SEARCH_FILENAME, _ev.json_bytes(document))


def read_search(out_dir: str | Path) -> dict[str, Any]:
    directory = Path(out_dir).resolve()
    path = directory / SEARCH_FILENAME
    doc = _ev.read_schema_json(path, SEARCH_SCHEMA, missing=f"no search document found: {path}")
    probs = _ev.digest_problems(path)
    try:
        probs.extend(EvidenceBundle.from_dict(doc["evidence"]).verify(directory))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        probs.append(f"evidence bundle unreadable: {exc}")
    doc["integrity_problems"] = probs
    return doc


def _score(v: Any) -> str:
    return "-" if v is None else f"{v:.3f}"


def _trials(nums: Any) -> str:
    return ", ".join(f"#{n}" for n in nums)


def _params(params: Any) -> str:
    return " ".join(f"{k}={v}" for k, v in (params or {}).items())


def _label_rows(tpls: Mapping[str, str], facts: Mapping[str, Any]) -> list[str]:
    return [f"  {k:<13} {v}".rstrip() for k, v in _ev.rows(tpls, facts).items()]


def render_search(document: Mapping[str, Any]) -> list[str]:
    doc = document
    obj = doc["objective"]
    base = doc["base"]
    trials = doc["trials"]
    curve = doc.get("budget_curve") or ()
    decs = submap(doc, "pruning").get("decisions") or ()
    cont = submap(doc, "contamination")
    ov = cont.get("reason") or _ev.fill(
        "{training_rows_checked} training rows, {overlapping_items} objective item(s) overlap", cont
    )
    facts = {
        **doc,
        "reason": doc.get("reason") or "-",
        "name": obj.get("probe") or f"lm-eval task {obj.get('task')}",
        "n_dev": len(doc["splits"]["dev_items"]),
        "n_unseen": len(doc["splits"]["unseen_items"]),
        "base": {"status": "-", **base},
        "base_dev": _score(base.get("dev_score")),
        "base_unseen": _score(base.get("unseen_score")),
        "base_params": _params(base.get("params")),
        "ran": len(trials),
        "repeats": sum(t.get("duplicate_of") is not None for t in trials) or None,
        "curve": "  ".join(f"{p['trials']}: {p['expected_best']:.3f}" for p in curve) or None,
        "n_curve": f"{len(curve)} scored configuration{'s' if len(curve) != 1 else ''}",
        "front": _trials(submap(doc, "pareto").get("front") or ()) or "empty",
        "n_decisions": len(decs),
        "n_stopped": sum(d["pruned"] for d in decs),
        "enforced": ", enforced" if cont.get("enforced") else "",
        "whose": "the chosen run's" if doc.get("chosen") else "the base recipe's",
        "overlap": ov or cont.get("overlapping_items", 0),
    }
    sec = submap(submap(doc, "pareto"), "secondary").get("kind", "")
    lines = [f"SEARCH  {doc['status'].upper()}", *_label_rows(_HEAD, facts)]
    for t in trials:
        dup = t.get("duplicate_of")
        note = (
            f"  same configuration as {'the base recipe' if dup == 'base' else f'#{dup}'}, not run again"
            if dup is not None
            else ("  export blocked" if submap(t, "ship_gate").get("blocked") else "")
        )
        sc = _score(t["dev_score"])
        if "secondary" in t:
            val = t["secondary"]
            sc += f"  {sec} {'-' if val is None else f'{val:g}'}"
        lines.append(
            f"    #{t['number']:<3} {t['status']:<13} dev {sc}  {_params(t['params'])}{note}"
        )
    if doc["finalists"]:
        lines.append("  finalists")
        for f in doc["finalists"]:
            span = f"[{f['ci'][0]:.3f}, {f['ci'][1]:.3f}]" if f["ci"] else "-"
            seeds = ", ".join(map(str, f["seeds"]))
            devs = ", ".join(map(_score, f["dev_scores"]))
            lines.append(
                f"    #{f['trial']:<3} seeds {seeds}  dev {devs}  mean {_score(f['mean'])}  95% CI {span}"
            )
            if f.get("tied_with"):
                lines.append(f"         tied on dev with {_trials(f['tied_with'])}")
    chosen = doc.get("chosen")
    if chosen:
        g = submap(chosen, "ship_gate")
        cf = {
            **chosen,
            "tied": _trials(chosen.get("tied_with") or ()) or None,
            "blocks": "blocks" if g.get("blocks_export") else "does not block",
            "certified": "certified" if g.get("certified") else "not certified",
            "artifact": {"path": "none", "sha256": "-", **submap(chosen, "artifact")},
        }
        lines.extend(
            f"  {'' if i else 'chosen':<13} {line}"
            for i, line in enumerate(_ev.rows(_CHOSEN, cf).values())
        )
    return lines + _label_rows(_TAIL, facts)


def render_search_plain(document: Mapping[str, Any]) -> list[str]:
    doc = document
    probe = doc["objective"].get("probe") or doc["objective"].get("task")
    chosen = doc.get("chosen")
    out: list[str] = []
    if chosen:
        n = len(doc["splits"]["unseen_items"])
        lo, hi = chosen["unseen_paired"]["delta_ci"]
        got = round(chosen["unseen_score"] * n)
        base_got = round(doc["base"]["unseen_score"] * n)
        out.append(
            f"On the {n} {probe} questions held back until the end, the model the search chose got "
            f"{got} right and your recipe as written got {base_got}; "
            f"{chance(lo > 0 or hi < 0)} ({points(lo, hi)})."
        )
    cont = submap(doc, "contamination")
    if cont.get("status") == "overlap":
        out.append(
            f"{cont.get('overlapping_items')} of the {probe} questions also appear in the training "
            f"data ({cont.get('dataset')}), so a score on them may be remembered rather than learned."
        )
    pareto = submap(doc, "pareto")
    front = pareto.get("front") or ()
    if front:
        cost = submap(pareto, "secondary").get("kind", "").replace("_", " ")
        kept = f"; the search kept the one with the best {probe} score" if chosen else ""
        out.append(
            f"{len(front)} trial(s) traded {probe} score against {cost} with no other trial "
            f"better on both ({_trials(front)}){kept}."
        )
    if doc["status"] == "qualified" and chosen:
        out.append(
            f"The search recommends the model from trial #{chosen['trial']}: "
            "it beat your recipe as written on those questions."
        )
    else:
        why = doc.get("reason") or "no reason was recorded"
        out.append(
            f"The search does not recommend a model ({doc['status']}); its record says why: {why}."
        )
    secs = submap(doc, "study").get("elapsed_seconds")
    if secs is not None:
        out.append(
            f"The search used {len(doc['trials'])} of its {doc['budget']['trials']} trials "
            f"and took {secs:.1f} seconds."
        )
    return out


def explain_search_dir(out_dir: str | Path) -> tuple[list[str], dict[str, Any]]:
    doc = read_search(out_dir)
    try:
        lines = render_search(doc)
        n = len(submap(doc, "evidence").get("artifacts") or ())
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
        raise ActuatorRefusal(
            f"malformed search document in {out_dir}: {type(exc).__name__}: {exc}"
        ) from exc
    if doc["integrity_problems"]:
        lines.extend(f"  MISMATCH {p}" for p in doc["integrity_problems"])
    else:
        ev = f"{n} artifact(s) verified against recorded digests" if n else "none recorded"
        lines.append(f"  evidence      {ev}")
    return lines, doc
