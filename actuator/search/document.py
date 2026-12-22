"""``search.json`` — the search document, ``actuator.search/v1``.

It reuses the evidence primitives of :mod:`actuator.audit.evidence`
(``EvidenceBundle``, ``digest_file``), states its result in the workflow qualification's
four statuses (``qualified`` / ``not_qualified`` / ``indeterminate`` / ``failed``), and
renders through one function shared by ``search`` and ``explain``. The shape is frozen;
keys beyond it are additive.

Reading mirrors the workflow qualification (``explain_workflow_dir``): the
evidence bundle is re-verified on every read, integrity problems travel inside
the returned document under ``integrity_problems`` (computed at read time, never
written), and a malformed document is a refusal naming the file, not a defect.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.audit.evidence import EvidenceBundle, digest_problems, write_with_digest
from actuator.audit.narrate import chance, points
from actuator.errors import ActuatorRefusal

__all__ = [
    "SEARCH_FILENAME",
    "SEARCH_SCHEMA",
    "explain_search_dir",
    "read_search",
    "render_search",
    "render_search_plain",
    "write_search",
]

SEARCH_SCHEMA = "actuator.search/v1"
SEARCH_FILENAME = "search.json"


def write_search(out_dir: str | Path, document: Mapping[str, Any]) -> Path:
    """Write ``search.json`` and its ``search.json.sha256`` (each staged and renamed, the
    digest first): an edit to the document's own numbers is caught on read."""
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    return write_with_digest(Path(out_dir) / SEARCH_FILENAME, payload)


def read_search(out_dir: str | Path) -> dict[str, Any]:
    """Read ``search.json`` and re-verify its own digest and its evidence bundle.

    The returned document carries ``integrity_problems`` (empty when the document
    matches ``search.json.sha256`` and every recorded artifact re-derives its digest).
    """
    directory = Path(out_dir).resolve()
    path = directory / SEARCH_FILENAME
    if not path.is_file():
        raise ActuatorRefusal(f"no search document found: {path}")
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(f"unreadable search document: {path}: {exc}") from exc
    if not isinstance(document, dict) or document.get("schema") != SEARCH_SCHEMA:
        declared = document.get("schema") if isinstance(document, dict) else None
        raise ActuatorRefusal(
            f"{path} declares schema {declared!r}; this build reads {SEARCH_SCHEMA!r}"
        )
    problems = digest_problems(path)
    try:
        bundle = EvidenceBundle.from_dict(document["evidence"])
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"evidence bundle unreadable: {exc}")
    else:
        problems.extend(bundle.verify(directory))
    document["integrity_problems"] = problems
    return document


def _score(value: Any) -> str:
    return "-" if value is None else f"{value:.3f}"


def _interval(pair: Any) -> str:
    return "-" if not pair else f"[{pair[0]:.3f}, {pair[1]:.3f}]"


def _trials(numbers: Any) -> str:
    return ", ".join(f"#{number}" for number in numbers)


def render_search(document: Mapping[str, Any]) -> list[str]:
    """The search document as text. A pure function of the document."""
    base = document["base"]
    objective = document["objective"]
    splits = document["splits"]
    trials = document["trials"]
    study = document["study"]
    repeats = sum(1 for trial in trials if trial.get("duplicate_of") is not None)
    name = objective.get("probe") or f"lm-eval task {objective.get('task')}"
    lines = [
        f"SEARCH  {document['status'].upper()}",
        f"  reason        {document.get('reason') or '-'}",
        f"  base recipe   {base['recipe']} ({base['sha256']})",
        (
            f"  objective     {name} {objective['metric']}, "
            f"{objective['direction']}, ranked on {len(splits['dev_items'])} dev items; "
            f"{len(splits['unseen_items'])} unseen items held out (split seed {splits['seed']})"
        ),
        (
            f"  base run      {base.get('status', '-')}  dev {_score(base.get('dev_score'))}  "
            f"unseen {_score(base.get('unseen_score'))}  "
            + " ".join(f"{key}={value}" for key, value in (base.get("params") or {}).items())
        ).rstrip(),
        f"  trials        {len(trials)} of {document['budget']['trials']} budgeted"
        + (f"; {repeats} repeated an earlier configuration and did not run" if repeats else ""),
    ]
    startup = study.get("startup_trials")
    if startup is not None:
        lines.append(
            f"  sampler       Optuna TPE, seed {study['seed']}: random draws until {startup} "
            "trials have completed or been pruned (a repeat completes with its original's "
            "score), TPE after"
        )
    for trial in trials:
        params = " ".join(f"{key}={value}" for key, value in trial["params"].items())
        note = "  export blocked" if (trial.get("ship_gate") or {}).get("blocked") else ""
        if trial.get("duplicate_of") is not None:
            original = trial["duplicate_of"]
            same = "the base recipe" if original == "base" else f"#{original}"
            note = f"  same configuration as {same}, not run again"
        score = _score(trial["dev_score"])
        if "secondary" in trial:
            value = trial["secondary"]
            score += (
                f"  {document['pareto']['secondary']['kind']} "
                f"{'-' if value is None else f'{value:g}'}"
            )
        lines.append(f"    #{trial['number']:<3} {trial['status']:<13} dev {score}  {params}{note}")
    if document["finalists"]:
        lines.append("  finalists")
    for finalist in document["finalists"]:
        seeds = ", ".join(str(seed) for seed in finalist["seeds"])
        scores = ", ".join(_score(score) for score in finalist["dev_scores"])
        lines.append(
            f"    #{finalist['trial']:<3} seeds {seeds}  dev {scores}  mean "
            f"{_score(finalist['mean'])}  95% CI {_interval(finalist['ci'])}"
        )
        if finalist.get("tied_with"):
            lines.append(f"         tied on dev with {_trials(finalist['tied_with'])}")
    chosen = document.get("chosen")
    if chosen:
        artifact = chosen.get("artifact") or {}
        lines.append(
            f"  chosen        trial #{chosen['trial']} seed {chosen['seed']}  dev "
            f"{_score(chosen['dev_score'])}  unseen {_score(chosen['unseen_score'])}  "
            f"95% CI {_interval(chosen['unseen_ci'])}"
        )
        if chosen.get("tied_with"):
            lines.append(
                f"                tied on mean dev score with {_trials(chosen['tied_with'])}; "
                "the lower trial number was chosen"
            )
        gate = chosen.get("ship_gate") or {}
        if gate.get("status") is not None:
            lines.append(
                f"                ship-gate {gate['status']}: "
                + ("blocks" if gate.get("blocks_export") else "does not block")
                + " the export, "
                + ("certified" if gate.get("certified") else "not certified")
            )
        paired = chosen.get("unseen_paired")
        if paired:
            low, high = paired["delta_ci"]
            lines.append(
                f"                paired vs base on unseen: {paired['gains']} gained, "
                f"{paired['losses']} lost, delta 95% CI [{low:+.3f}, {high:+.3f}]"
            )
        path = artifact.get("path", "none")
        digest = artifact.get("sha256", "-")
        lines.append(f"                artifact {path} ({digest})")
    curve = document.get("budget_curve") or []
    if curve:
        lines.append(
            "  budget curve  "
            + "  ".join(f"{p['trials']}: {p['expected_best']:.3f}" for p in curve)
            + f"  (expected best dev score of k draws, with replacement, from the {len(curve)} "
            + ("scored configuration)" if len(curve) == 1 else "scored configurations)")
        )
    pareto = document.get("pareto")
    if pareto:
        lines.append(
            f"  pareto front  {_trials(pareto['front']) or 'empty'}: dev score (maximize) "
            f"against {pareto['secondary']['kind']} ({pareto['secondary']['direction']}); "
            "finalists come from the front"
        )
    pruning = document.get("pruning")
    if pruning:
        stopped = sum(1 for decision in pruning["decisions"] if decision["pruned"])
        lines.append(
            f"  pruning       Optuna MedianPruner at {pruning['cadence']} (none before "
            f"{pruning['n_startup_trials']} trials complete, nor against fewer than "
            f"{pruning.get('n_min_trials', 1)} trials' scores at a step): "
            f"{len(pruning['decisions'])} decision(s), {stopped} trial(s) stopped"
        )
    contamination = document.get("contamination")
    if contamination:
        whose = "the chosen run's" if chosen else "the base recipe's"
        detail = contamination.get("reason") or (
            f"{contamination['training_rows_checked']} training rows, "
            f"{contamination['overlapping_items']} objective item(s) overlap"
        )
        enforced = ", enforced" if contamination.get("enforced") else ""
        lines.append(
            f"  contamination {contamination['status']} ({contamination['method']}{enforced}) of "
            f"{whose} training data {contamination.get('dataset', '-')}: {detail}"
        )
    return lines


def render_search_plain(document: Mapping[str, Any]) -> list[str]:
    """The search in plain sentences: the chosen run against the base
    recipe on the unseen items, a recorded contamination overlap, the verdict in the
    document's own words, and the cost. Every number is a value the document holds,
    a count recovered from a recorded score (``score × len(unseen_items)``), or an
    interval in percentage points (the receipt register's :func:`points`).
    ``actuator explain --plain`` prints it; ``--json`` carries it as ``plain``."""
    objective = document["objective"]
    probe = objective.get("probe") or objective.get("task")
    out = []
    chosen = document.get("chosen")
    if chosen:
        n = len(document["splits"]["unseen_items"])
        low, high = chosen["unseen_paired"]["delta_ci"]
        out.append(
            f"On the {n} {probe} questions held back until the end, the model the search "
            f"chose got {round(chosen['unseen_score'] * n)} right and your recipe as "
            f"written got {round(document['base']['unseen_score'] * n)}; "
            f"{chance(low, high)} ({points(low, high)})."
        )
    contamination = document.get("contamination") or {}
    if contamination.get("status") == "overlap":
        out.append(
            f"{contamination['overlapping_items']} of the {probe} questions also appear in "
            f"the training data ({contamination.get('dataset')}), so a score on them may "
            f"be remembered rather than learned."
        )
    pareto = document.get("pareto")
    if pareto and pareto["front"]:
        cost = pareto["secondary"]["kind"].replace("_", " ")
        kept = f"; the search kept the one with the best {probe} score" if chosen else ""
        out.append(
            f"{len(pareto['front'])} trial(s) traded {probe} score against {cost} with no "
            f"other trial better on both ({_trials(pareto['front'])}){kept}."
        )
    out.append(
        f"The search recommends the model from trial #{chosen['trial']}: it beat your "
        f"recipe as written on those questions."
        if document["status"] == "qualified"
        else f"The search does not recommend a model ({document['status']}); its record "
        f"says why: {document.get('reason') or 'no reason was recorded'}."
    )
    out.append(
        f"The search used {len(document['trials'])} of its {document['budget']['trials']} "
        f"trials and took {document['study']['elapsed_seconds']:.1f} seconds."
    )
    return out


def explain_search_dir(out_dir: str | Path) -> tuple[list[str], dict[str, Any]]:
    """Verify and render a search directory: ``(lines, document)``."""
    document = read_search(out_dir)
    try:
        lines = render_search(document)
        recorded = len(document["evidence"].get("artifacts") or ())
    except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
        raise ActuatorRefusal(
            f"malformed search document in {out_dir}: {type(exc).__name__}: {exc}"
        ) from exc
    problems = document["integrity_problems"]
    if problems:
        lines.extend(f"  MISMATCH {problem}" for problem in problems)
    elif recorded:
        lines.append(f"  evidence      {recorded} artifact(s) verified against recorded digests")
    else:
        lines.append("  evidence      none recorded")
    return lines, document
