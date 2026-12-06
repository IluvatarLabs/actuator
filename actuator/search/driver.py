"""The search driver: an Optuna study whose trials are ``actuator run`` processes.

Drive an HPO engine, build none. One trial is the base recipe with
the sampled values written at their dotted paths, re-validated by the recipe
parser, run through the installed CLI exactly as a user would run it — one fresh
native trainer per trial, because TRL's trainers accept no ``model_init`` and
Transformers' built-in ``hyperparameter_search`` therefore does not apply — and
scored from its own receipt on the dev items only.

An output directory::

    <out>/search.json
    <out>/base/{recipe.yaml, run.log, report/}             the base recipe as written, run once
    <out>/trials/<n>/{recipe.yaml, run.log, report/}       one per Optuna trial
    <out>/finalists/<n>/seed-<s>/{recipe.yaml, run.log, report/}   re-seeded finalists

A run is scored from its receipt's per-item vector on the dev items whenever
``actuator run`` completed: exit 0, or exit 2 with a receipt (its ship-gate
blocked the export). The gate's verdict reads the whole pack, unseen items
included, so it never filters candidates; it stays the acceptance authority
for the chosen run only, whose blocked export ends the search not qualified.
A run that is not scored returns NaN to Optuna, which records the trial as
FAIL and continues the study (Optuna FAQ, "How are NaNs returned by trials
handled?").

With ``pruning`` declared, each trial's recipe also carries ``probe_scores: {cadence,
items: {objective: dev items}}``, so the run scores the objective on dev items at the
cadence (``<report>/probe-scores.jsonl``). The driver reads each new row while the trial
runs, reports its dev score to Optuna at the row's step and asks the pruner; a pruned
trial's process is stopped (SIGTERM, then SIGKILL after :data:`STOP_GRACE_SECONDS`), it is
recorded ``pruned`` with no score, and its rows are pinned as the decision's evidence. The
base arm and the finalists' re-seeds are never pruned.

An ``lm_eval`` objective scores each completed run's exported model on one lm-eval task
through :func:`actuator.eval.harness.run_lm_eval` with ``log_samples``, on the device the
run trained on, at ``objective.batch_size`` when declared, and on the dev documents only
(lm-eval's own ``samples``): the task's per-sample results, with the document ids lm-eval
logged, are written beside the receipt as ``lm-eval.json`` and pinned with it. The unseen
documents are evaluated once, for the chosen run's and the base recipe's exported models,
into :data:`UNSEEN_LOG` beside their receipts (trials may not read the unseen
split). A run whose gate blocked its export has no model to evaluate and is recorded
unscorable.

With ``objective.secondary`` the study is Optuna multi-objective (two directions, its
default TPE sampler): ``pareto.front`` records the trials no other trial beats on both
objectives, finalists are drawn from the front, and the status rule is unchanged for the
primary objective.

Contamination is enforced: a base recipe whose training rows hold an objective
item, more than half covered by runs of 8 words from one training prompt (Tulu 3's check,
``actuator.data.rows.contamination``), is refused at load, and a chosen run whose training
rows do makes the search ``not_qualified`` with the overlap first.
"""

from __future__ import annotations

import copy
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from actuator.audit.evidence import Artifact, EvidenceBundle, digest_file
from actuator.audit.receipt import read_receipt
from actuator.errors import ActuatorRefusal, install_command
from actuator.eval.harness import (
    EvalConfig,
    EvalRefusal,
    item_scores,
    run_lm_eval,
    task_decontamination_texts,
)
from actuator.eval.stats import ALPHA, paired_counts, paired_delta_ci, wilson_interval
from actuator.probes import load_pack
from actuator.recipes.schema import RecipeValidationError, load_recipe, parse_recipe
from actuator.recipes.search import (
    Choices,
    SearchSpecError,
    get_path,
    load_search_spec,
    sandbox_refusal,
    with_values,
    write_recipe,
)
from actuator.search.document import SEARCH_SCHEMA, write_search
from actuator.search.selection import (
    FINAL_CLAIM,
    budget_curve,
    choose,
    contamination,
    item_vector,
    split_items,
)

__all__ = ["TrialRunner", "lm_eval_measure", "run_search"]

TrialRunner = Callable[[Path, Path, Callable[[], bool]], int]
"""``(recipe_path, report_dir, stop) -> exit code`` of one ``actuator run``. The runner
calls ``stop()`` while the run is in progress and ends the run when it returns True."""

MEDIAN_PRUNER = {"n_startup_trials": 5, "n_warmup_steps": 0, "interval_steps": 1, "n_min_trials": 5}
"""``optuna.pruners.MedianPruner``'s arguments (5.0.0), passed explicitly so the record states
what the pruner applied: no trial is pruned until five have completed, nor against the median
of fewer than five trials that reported a dev score at its step. ``n_min_trials`` is raised
from Optuna's default 1 because a completed trial need not have run: a repeated configuration
completes with its original's score and no intermediate values, and a run shorter than the
cadence reports none, so five completions can hold one or two reported scores."""

POLL_SECONDS = 1.0
"""How often the CLI runner asks ``stop()`` while a trial runs."""

STOP_GRACE_SECONDS = 10.0
"""SIGTERM, this long to exit, then SIGKILL: the Job API's stop."""

UNSEEN_LOG = "lm-eval-unseen.json"
"""lm-eval's results on the unseen documents, beside the chosen run's and the base recipe's
receipts: the one read of them. Every scored run's ``lm-eval.json`` holds the dev documents'."""

TPE_STARTUP_TRIALS = 10
"""``TPESampler(n_startup_trials=...)``: Optuna's documented default (5.0.0), passed
explicitly so the value ``study.startup_trials`` records is the value the sampler
applies. TPE samples at random until this many trials have completed or been pruned
(a repeat completes with its original's score; a trial with no score fails and does not
count)."""


class _WallBudgetSpent(Exception):
    """``budget.max_wall_seconds`` ran out before the protocol finished."""


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise _WallBudgetSpent
    return left


def _cli_runner(deadline: float | None) -> TrialRunner:
    """The default runner: the installed CLI in a subprocess, output to run.log."""

    def run(recipe: Path, report: Path, stop: Callable[[], bool]) -> int:
        command = [sys.executable, "-m", "actuator.cli", "run", str(recipe), "--out", str(report)]
        with (report.parent / "run.log").open("w") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                while True:
                    left = _remaining(deadline)
                    try:
                        return process.wait(
                            timeout=POLL_SECONDS if left is None else min(POLL_SECONDS, left)
                        )
                    except subprocess.TimeoutExpired:
                        if stop():
                            break
            finally:
                if process.poll() is None:  # pruned, out of wall budget, or interrupted
                    # The trial's process group, not its leader alone: `actuator run` scores
                    # its export in a child process. The Job API's convention (jobs.py
                    # `_stop`): SIGTERM the group, a grace period, then SIGKILL the group.
                    with suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGTERM)
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=STOP_GRACE_SECONDS)
                    with suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            return process.returncode

    return run


def _never() -> bool:
    return False


Outcomes = Mapping[int, float] | list[float]
"""A run's 0/1 outcome per item, indexed by item id: a pack's receipt vector holds every item,
an lm-eval measure's the documents it evaluated."""

Measure = Callable[[Mapping[str, Any], Path], tuple[Outcomes | None, str]]
"""``(receipt, report_dir) -> (outcomes, why there are none)`` for a completed run."""


def _run_one(
    document: Mapping[str, Any],
    directory: Path,
    out: Path,
    runner: TrialRunner,
    probe: str | None,
    measure: Measure,
    dev_items: list[int],
    deadline: float | None,
    stop: Callable[[], bool] = _never,
) -> tuple[dict[str, Any], Outcomes | None, Any]:
    """Write one recipe, parse and compile it, run it, and score it on the dev items.

    A recipe the parser or the compiler refuses, or one that breaks the search
    sandbox (:func:`~actuator.recipes.search.sandbox_refusal`), is a refused run:
    no process starts. Returns the run record, the outcomes ``measure`` gave (held
    in memory; a pack's include the unseen items, which only :func:`_select`'s one
    unseen read takes, from the receipt) and the parsed recipe (``None`` when refused).
    """
    _remaining(deadline)  # never start a run the wall budget no longer covers
    directory.mkdir(parents=True)
    report = (directory / "report").resolve()
    recipe_path = directory / "recipe.yaml"
    write_recipe(recipe_path, {**document, "report": str(report)})
    record: dict[str, Any] = {
        "report": os.path.relpath(report, out.resolve()),
        "receipt_sha256": None,
        "status": "refused",
        "reason": None,
        "exit_code": None,
        "ship_gate": None,
        "dev_score": None,
        "elapsed_seconds": 0.0,
    }
    try:
        recipe = load_recipe(recipe_path)
        sandbox = sandbox_refusal(recipe, probe)
    except ActuatorRefusal as exc:  # what `actuator run` refuses before any model load
        record["reason"] = str(exc)
        return record, None, None
    if sandbox is not None:
        record["reason"] = sandbox
        return record, None, None
    started = time.monotonic()
    code = runner(recipe_path, report, stop)
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    record["exit_code"] = code
    receipt = read_receipt(report) if (report / "receipt.json").is_file() else None
    if receipt is not None:
        record["receipt_sha256"] = digest_file(report / "receipt.json")
    # Completed: the run wrote its record and returned a verdict (0 exported, 2 gate
    # blocked). Exit 2 without a receipt is a refusal; anything else is a failure.
    completed = code in (0, 2) and receipt is not None
    vector, missing = measure(receipt, report) if completed else (None, "")
    log = os.path.relpath(directory / "run.log", out)
    if completed:
        gate = receipt.get("ship_gate") or {}
        record["ship_gate"] = {
            "blocked": bool(gate.get("blocks_export")),
            "reason": gate.get("reason"),
        }
    if vector is not None:
        record["status"] = "scored"
        record["dev_score"] = sum(vector[i] for i in dev_items) / len(dev_items)
    elif completed:
        record["status"] = "unscorable"
        record["reason"] = missing
    elif code == 2:
        record["reason"] = f"actuator run refused the recipe (exit 2); see {log}"
    else:
        record["status"] = "failed"
        record["reason"] = f"actuator run exited {code}; see {log}"
    return record, vector, recipe


def _probe_measure(probe: str) -> Measure:
    def measure(receipt: Mapping[str, Any], report: Path) -> tuple[list[float] | None, str]:
        return item_vector(receipt, probe), f"the receipt records no binary per-item {probe} vector"

    return measure


def lm_eval_measure(
    objective: Any, documents: Sequence[int], deadline: float | None, log: str = "lm-eval.json"
) -> Measure:
    """Evaluate a completed run's exported model on the objective's lm-eval task, on
    ``documents`` only (lm-eval's own ``samples``) and at ``objective.batch_size`` when
    declared; write lm-eval's results, the document ids it logged (``items``) and their 0/1
    outcomes (``per_item``, in ``items`` order) to ``log`` beside the receipt. The outcomes
    are returned by document id."""
    task = objective.task
    # Ascending: lm-eval logs the k-th selected document, in document order, as the list's
    # k-th entry (lm_eval/evaluator.py:637), so an unsorted list would mislabel documents.
    ids = sorted(documents)
    batch = {} if objective.batch_size is None else {"batch_size": objective.batch_size}

    def measure(receipt: Mapping[str, Any], report: Path) -> tuple[Outcomes | None, str]:
        export = receipt.get("export") or {}
        if not export.get("performed"):
            return None, f"it exported no model for lm-eval to evaluate on {task!r}"
        if deadline is not None and time.monotonic() >= deadline:
            return None, f"budget.max_wall_seconds ran out before lm-eval evaluated it on {task!r}"
        gate = next((b for b in receipt.get("evidence") or () if b.get("claim") == FINAL_CLAIM), {})
        numerics = (gate.get("comparison") or {}).get("numerics") or {}
        config = EvalConfig(
            model=export["path"],
            tasks=(task,),
            device=(receipt.get("training") or {}).get("device"),
            # The dtype the gate scored the export at (the receipt's numerics: a
            # full-weight export is saved in float32 and scored at the reference's); "auto",
            # the export's saved dtype, where the receipt records none.
            dtype=numerics.get("dtype") or "auto",
            include_path=objective.include_path,
            log_samples=True,
            samples={task: ids},
            **batch,
        )
        try:
            evaluated = run_lm_eval(config)
        except EvalRefusal as exc:
            return None, str(exc)
        vector = item_scores(evaluated, task)
        logged = sorted({sample["doc_id"] for sample in evaluated.raw["samples"].get(task) or ()})
        record = {
            "config": evaluated.as_dict()["config"],
            "results": evaluated.raw["results"].get(task),
            "items": logged,
            "per_item": vector,
        }
        (report / log).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        if vector is None or logged != ids or len(vector) != len(ids):
            return None, (
                f"lm-eval logged no 0/1 result on {task!r}'s canonical metric for each of "
                f"the {len(ids)} documents it was asked to evaluate (see {log})"
            )
        return dict(zip(ids, vector)), ""

    return measure


def _overlap(check: Mapping[str, Any], name: str) -> str:
    """The contamination sentence a refusal and a not-qualified reason both lead with."""
    rows = check.get("overlapping_rows") or []
    return (
        f"{check['overlapping_items']} of the {name} items are more than half covered by runs "
        f"of 8 words from one prompt in training rows "
        f"{rows[:10]}{' …' if len(rows) > 10 else ''} of {check['dataset']}, so a score on "
        "them may be remembered rather than learned (trials may not read the "
        "unseen split); remove those rows"
    )


def _say(label: str, record: Mapping[str, Any]) -> None:
    score = "-" if record["dev_score"] is None else f"{record['dev_score']:.3f}"
    blocked = "  export blocked" if (record["ship_gate"] or {}).get("blocked") else ""
    print(
        f"search: {label:<40} {record['status']:<13} dev {score}  "
        f"({record['elapsed_seconds']:.1f}s){blocked}",
        flush=True,
    )


def _artifact(receipt: Mapping[str, Any], out: Path) -> tuple[dict[str, str] | None, str]:
    """The exported model a receipt names, as ``{path, sha256}``, or ``None`` and why.

    Fails closed: a recorded export path with no files under it is no artifact,
    because the evidence bundle would pin nothing (``Path.rglob`` on a missing
    directory yields nothing rather than raising).
    """
    export = receipt.get("export") or {}
    if not (export.get("performed") and export.get("path") and export.get("digest")):
        return None, "its receipt records no exported model"
    if not any(path.is_file() for path in Path(export["path"]).rglob("*")):
        return None, f"its receipt names the exported model {export['path']}, where no files exist"
    path = os.path.relpath(export["path"], out.resolve())
    return {"path": path, "sha256": export["digest"]}, ""


def run_search(
    spec_path: str | Path,
    out_dir: str | Path,
    *,
    trial_runner: TrialRunner | None = None,
) -> dict[str, Any]:
    """Run the search a spec declares into a new ``out_dir``; return ``search.json``.

    Refusals (an invalid spec; a base recipe ``actuator validate`` refuses or
    whose controller loop regulates the objective pack; Optuna not installed; a
    non-empty ``out_dir``) raise :class:`ActuatorRefusal` before anything is
    written or runs. Every outcome after that is written to ``search.json``,
    including ``failed``; a sampled value that is refused is a recorded trial.
    """
    spec, base_document, base_recipe = load_search_spec(spec_path)
    objective = spec.objective
    probe = objective.probe  # None for an lm-eval task, which no controller regulates
    if objective.kind == "lm_eval":
        try:
            # one text per document, the text lm-eval declares for decontamination
            items = task_decontamination_texts(str(objective.task), objective.include_path)
        except EvalRefusal as exc:
            raise SearchSpecError(str(spec_path), [("objective.task", str(exc))]) from None
    else:
        items = [prompt.text for prompt in load_pack(str(probe)).prompts]
    try:
        dev_items, unseen_items = split_items(
            len(items), spec.splits.seed, spec.splits.dev_fraction
        )
    except ValueError as exc:
        raise SearchSpecError(str(spec_path), [("splits.dev_fraction", str(exc))]) from None
    check = contamination(base_recipe.transform.dataset, items)
    if check["status"] == "overlap":
        raise SearchSpecError(str(spec_path), [("base", _overlap(check, objective.name))])
    try:
        import optuna
    except ImportError:
        from actuator import engine

        raise ActuatorRefusal(
            "`actuator search` drives Optuna, which is not installed: "
            f"{install_command('search')}",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from None
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"{out} already exists and is not an empty directory; a search writes a new "
            "record and never overwrites one. Pass a new --out."
        )
    out.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    budget = spec.budget
    deadline = None if budget.max_wall_seconds is None else started + budget.max_wall_seconds
    runner = trial_runner or _cli_runner(deadline)
    if objective.kind == "lm_eval":  # every run on the dev documents; the unseen in _select
        measure = lm_eval_measure(objective, dev_items, deadline)
        unseen_measure = lm_eval_measure(objective, unseen_items, deadline, UNSEEN_LOG)
    else:  # each run scores the whole pack into its own receipt
        measure = unseen_measure = _probe_measure(str(probe))
    secondary = objective.secondary
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # its "Best is trial N" is not our choice
    sampler = optuna.samplers.TPESampler(seed=spec.splits.seed, n_startup_trials=TPE_STARTUP_TRIALS)
    pruner = (
        optuna.pruners.NopPruner()
        if spec.pruning is None
        else optuna.pruners.MedianPruner(**MEDIAN_PRUNER)
    )
    directions = ["maximize"] + ([secondary.direction] if secondary else [])
    study = optuna.create_study(directions=directions, sampler=sampler, pruner=pruner)
    document: dict[str, Any] = {
        "schema": SEARCH_SCHEMA,
        "status": "failed",
        "reason": None,
        "study": {
            "id": study.study_name,
            "sampler": "tpe",
            "optuna_version": optuna.__version__,
            "seed": spec.splits.seed,
            "startup_trials": TPE_STARTUP_TRIALS,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "elapsed_seconds": None,
        },
        "base": {
            "recipe": spec.base,
            "sha256": digest_file(spec.base),
            "arm": "baseline",
            # The base recipe's own values at the space's paths, so a reader can see
            # when a trial (or the chosen one) is the recipe's own setting.
            "params": {path: get_path(base_document, path) for path in spec.space},
        },
        "space": {path: dim.model_dump() for path, dim in spec.space.items()},
        "objective": spec.objective.model_dump(),
        "splits": {"seed": spec.splits.seed, "dev_items": dev_items, "unseen_items": unseen_items},
        # How many documents lm-eval evaluates per run in each phase: every run the
        # development ones, the chosen run and the base recipe the unseen ones; the ids are in
        # splits. None for a pack.
        "lm_eval_documents": {"dev": len(dev_items), "unseen": len(unseen_items)}
        if objective.kind == "lm_eval"
        else None,
        "budget": budget.model_dump(),
        "trials": [],
        "finalists": [],
        "chosen": None,
        "budget_curve": [],
        "contamination": None,
        "pareto": None
        if secondary is None
        else {
            "secondary": {**secondary.model_dump(), "direction": secondary.direction},
            "front": [],
        },
        "pruning": None
        if spec.pruning is None
        else {
            "cadence": spec.pruning.cadence,
            "pruner": "median",
            **MEDIAN_PRUNER,
            "decisions": [],
        },
    }

    def run(
        doc: Mapping[str, Any], directory: Path, stop: Callable[[], bool] = _never
    ) -> tuple[dict[str, Any], Any, Any]:
        return _run_one(doc, directory, out, runner, probe, measure, dev_items, deadline, stop)

    dev_set = set(dev_items)

    def pruned_by(trial: Any, report: Path) -> Callable[[], bool]:
        """``stop`` for one trial: each new complete row of the objective is reported to
        Optuna at its step, on the row's dev items only, and the pruner is asked."""
        read = 0
        pruned = False

        def stop() -> bool:
            nonlocal read, pruned
            if pruned:  # one decision prunes a trial; later rows are not reported
                return True
            path = report / "probe-scores.jsonl"
            lines = path.read_text(encoding="utf-8").split("\n")[:-1] if path.is_file() else []
            for line in lines[read:]:  # the last, unterminated line is not read yet
                read += 1
                row = json.loads(line)
                values = [v for i, v in zip(row["items"], row["per_probe"]) if i in dev_set]
                if row.get("probe") != probe or not values:
                    continue
                score = sum(values) / len(values)
                trial.report(score, row["step"])
                pruned = bool(trial.should_prune())  # numpy.bool_ from the pruner
                # What MedianPruner compares with the median: the trial's best reported score,
                # the maximum of the values Optuna holds for it (the study maximizes;
                # optuna/pruners/_percentile.py:20-26, :202, :212-213 at 5.0.0).
                held = trial.study.get_trials(deepcopy=False)[trial.number].intermediate_values
                document["pruning"]["decisions"].append(
                    {
                        "trial": trial.number,
                        "step": row["step"],
                        "dev_score": score,
                        "best_dev_score": max(held.values()),
                        "pruned": pruned,
                        "reason": "best dev score so far below the median of the completed "
                        "trials' dev scores at this step (Optuna MedianPruner)"
                        if pruned
                        else None,
                    }
                )
                if pruned:
                    return True
            return False

        return stop

    trial_runs: dict[int, tuple[dict[str, Any], Outcomes | None, Any]] = {}
    wall_spent: list[int] = []
    runs_for_evidence: list[dict[str, Any]] = []  # every completed run, as it completes
    ran_as: dict[str, dict[str, Any]] = {}  # configuration -> the run that ran it

    def configuration(params: Mapping[str, Any]) -> str:
        # The recipe the parser reads, which is the recipe `actuator run` runs, so
        # `60`, "60" and 60.0 are one configuration. A value the parser refuses has
        # no parsed form: its raw params stand in, and its trial is recorded refused.
        try:
            recipe = parse_recipe(with_values(base_document, params), source=spec.base)
        except RecipeValidationError:
            return json.dumps(params, sort_keys=True)
        return recipe.model_dump_json()

    def secondary_of(record: Mapping[str, Any]) -> float | None:
        """The run's value on ``objective.secondary``: its wall time, or read off its receipt."""
        if secondary.kind == "wall_seconds":
            return record["elapsed_seconds"]
        if record["receipt_sha256"] is None:
            return None
        receipt = read_receipt(out / record["report"])
        if secondary.kind == "tokens_seen":
            return (receipt.get("training") or {}).get("tokens_seen")
        vector = item_vector(receipt, str(secondary.probe))
        return None if vector is None else sum(vector) / len(vector)

    def value(record: Mapping[str, Any]) -> Any:
        """What Optuna is told: the dev score, with the secondary value in a Pareto study.
        NaN (Optuna records the trial FAIL) for a value the run does not have."""
        score = float("nan") if record["dev_score"] is None else record["dev_score"]
        if secondary is None:
            return score
        other = record.get("secondary")
        return score, float("nan") if other is None else float(other)

    def search_trial(trial: Any) -> Any:
        params = {}
        for path, dim in spec.space.items():
            if isinstance(dim, Choices):
                params[path] = trial.suggest_categorical(path, dim.choices)
            elif isinstance(get_path(base_document, path), int):
                params[path] = trial.suggest_int(path, dim.low, dim.high, log=dim.log)
            else:
                params[path] = trial.suggest_float(path, dim.low, dim.high, log=dim.log)
        # A configuration this study already ran (a trial, or the base arm) is
        # answered from its record, not run again (Optuna FAQ, "How can I ignore
        # duplicated samples?"): the same recipe would spend a run to reproduce a
        # score, and count twice. A repeat of the base arm is no candidate: the
        # base recipe cannot beat itself.
        key = configuration(params)
        original = ran_as.get(key)
        if original is not None:
            document["trials"].append(
                {
                    "number": trial.number,
                    "params": params,
                    "duplicate_of": original["number"],
                    "report": None,
                    "receipt_sha256": None,
                    "status": "duplicate",
                    "reason": None,
                    "exit_code": None,
                    "ship_gate": None,
                    "dev_score": None,
                    "elapsed_seconds": 0.0,
                }
            )
            repeated = "the base recipe" if original["number"] == "base" else "trial"
            if original["number"] != "base":
                repeated += f" {original['number']}"
            print(f"search: trial {trial.number} repeats {repeated}; not run")
            if original.get("status") == "pruned":
                raise optuna.TrialPruned()
            return value(original)
        doc = with_values(base_document, params)
        directory = out / "trials" / str(trial.number)
        run_doc, stop = doc, _never
        if spec.pruning is not None:  # scored on dev items at the cadence, while it runs
            scores = {"cadence": spec.pruning.cadence, "items": {probe: dev_items}}
            run_doc = {**doc, "probe_scores": scores}
            stop = pruned_by(trial, (directory / "report").resolve())
        try:
            record, vector, recipe = run(run_doc, directory, stop)
        except _WallBudgetSpent:
            wall_spent.append(trial.number)
            trial.study.stop()  # Optuna's in-objective stop; re-raised after optimize
            return float("nan") if secondary is None else (float("nan"), float("nan"))
        decisions = (document["pruning"] or {}).get("decisions") or []
        pruned_at = next(
            (d["step"] for d in decisions if d["trial"] == trial.number and d["pruned"]), None
        )
        if pruned_at is not None:
            record.update(
                status="pruned",
                dev_score=None,
                reason=f"pruned at step {pruned_at}: its best dev score so far was below the "
                f"median of the completed trials' at that step; the run was stopped",
            )
            vector = None
        if secondary is not None:
            record["secondary"] = secondary_of(record)
        entry = {"number": trial.number, "params": params, "duplicate_of": None, **record}
        document["trials"].append(entry)
        ran_as[key] = entry
        runs_for_evidence.append(record)
        trial_runs[trial.number] = (doc, vector, recipe)
        _say(f"trial {trial.number} " + " ".join(f"{k}={v}" for k, v in params.items()), record)
        if pruned_at is not None:
            raise optuna.TrialPruned()
        return value(record)

    trained_on = base_recipe.transform.dataset  # what the record describes unless a run is chosen
    try:
        try:
            base_record, base_vector, _ = run(base_document, out / "base")
            document["base"].update(base_record)
            runs_for_evidence.append(base_record)
            _say("base recipe", base_record)
            if base_vector is None:
                document["reason"] = (
                    f"the base recipe's own run did not produce a {objective.name} score "
                    f"({base_record['status']}: {base_record['reason']}); the search has no "
                    "reference to compare a trial against, so no trial was run"
                )
                document["status"] = "indeterminate"
            else:
                base_key = configuration(document["base"]["params"])
                ran_as[base_key] = {"number": "base", "dev_score": base_record["dev_score"]}
                study.optimize(search_trial, n_trials=budget.trials)
                if wall_spent:
                    raise _WallBudgetSpent
                if document["pareto"] is not None:
                    # Optuna's own non-dominated set over the COMPLETE trials; a repeat
                    # shares its original's values and is answered by it.
                    front = {t.number for t in study.best_trials}
                    document["pareto"]["front"] = [
                        t["number"]
                        for t in document["trials"]
                        if t["number"] in front and t["duplicate_of"] is None
                    ]
                chosen = _select(
                    document, spec, trial_runs, unseen_measure, run, runs_for_evidence, out
                )
                if chosen is not None:  # re-seeds change only run.seed
                    trained_on = chosen.transform.dataset
        except _WallBudgetSpent:
            document["status"] = "indeterminate"
            document["chosen"] = None
            document["reason"] = (
                f"budget.max_wall_seconds ({budget.max_wall_seconds}) ran out before the "
                "selection protocol finished; nothing was chosen"
            )
        # After the choice, on the data the model the user receives trained on:
        # the chosen run's own written recipe, or the base recipe's when none is.
        checked = contamination(trained_on, items)
        document["contamination"] = {**checked, "enforced": checked["status"] != "not_checked"}
        if document["chosen"] is not None and document["contamination"]["status"] == "overlap":
            document["status"] = "not_qualified"
            document["reason"] = (
                f"the chosen run's training data overlaps the objective: "
                f"{_overlap(document['contamination'], objective.name)}; {document['reason']}"
            )
    except (OSError, RuntimeError, ValueError, ActuatorRefusal) as exc:
        document["status"] = "failed"
        document["chosen"] = None
        document["reason"] = f"{type(exc).__name__}: {exc}"

    # The scores `budget_curve` draws from: every scored configuration that was drawn,
    # once; the base recipe's own configuration, when drawn, was scored by the base run.
    scored = [t["dev_score"] for t in document["trials"] if t["dev_score"] is not None]
    if any(t["duplicate_of"] == "base" for t in document["trials"]):
        scored.append(document["base"]["dev_score"])
    document["budget_curve"] = budget_curve(scored)
    _attach_evidence(document, runs_for_evidence, out)
    document["study"]["elapsed_seconds"] = round(time.monotonic() - started, 3)
    write_search(out, document)
    return document


def _select(
    document: dict[str, Any],
    spec: Any,
    trial_runs: Mapping[int, tuple[dict[str, Any], Outcomes | None, Any]],
    unseen_measure: Measure,
    run: Callable[[Mapping[str, Any], Path], tuple[dict[str, Any], Any, Any]],
    runs_for_evidence: list[dict[str, Any]],
    out: Path,
) -> Any:
    """Finalists, re-seeds, the one unseen read (``unseen_measure`` on the chosen run and the
    base recipe's run), and the status. Mutates ``document``.

    Returns the chosen trial's parsed recipe (its re-seeds differ only in
    ``run.seed``), or ``None`` when nothing is chosen.
    """
    probe = spec.objective.name
    dev_items = document["splits"]["dev_items"]
    unseen_items = document["splits"]["unseen_items"]
    n_dev = len(dev_items)
    trials = document["trials"]
    scored = [t for t in trials if t["dev_score"] is not None]
    base_dev = round(document["base"]["dev_score"] * n_dev)
    if not scored:
        statuses = sorted({t["status"] for t in trials})
        document["status"] = "indeterminate"
        document["reason"] = (
            f"no configuration other than the base recipe's own produced a {probe} score "
            f"(trial statuses: {', '.join(statuses) or 'none run'})"
        )
        return None
    # Every scored trial is a distinct configuration other than the base's: a
    # repeat is answered from its original's record and never scored again.
    # Saturation is the one property of the scores that ends the search here, and
    # it belongs to the whole evaluated set, base included: when the base and
    # every scored configuration sit at one bound of the scale (0/n or n/n), no
    # difference can show. A tie among candidates is not a
    # status: it means the objective cannot RANK them, which `tied_with` and the
    # reason record, while the paired comparison with the base on unseen items
    # still EVALUATES the one chosen (the lower trial number).
    hits = round(scored[0]["dev_score"] * n_dev)
    if len({t["dev_score"] for t in scored}) == 1 and hits == base_dev and hits in (0, n_dev):
        document["status"] = "indeterminate"
        document["reason"] = (
            f"the objective is saturated: the base recipe and every scored configuration "
            f"({len(scored)}) scored {hits}/{n_dev} on the {probe} dev split, the "
            f"{'floor' if hits == 0 else 'ceiling'} of the scale, where no difference can "
            "show; nothing is chosen"
        )
        return None

    pareto = document.get("pareto")
    if pareto is not None and not pareto["front"]:
        document["status"] = "indeterminate"
        document["reason"] = (
            f"no configuration recorded both a {probe} score and its "
            f"{pareto['secondary']['kind']}, so no trial is on the Pareto front"
        )
        return None
    # A Pareto search's finalists come from its front: the trials nothing beats on both.
    candidates = trials if pareto is None else [t for t in trials if t["number"] in pareto["front"]]
    finalists = choose(candidates, spec.budget.finalists)
    # Recorded before any re-seed runs and filled as each completes, so a wall-budget
    # stop leaves the completed runs in the document; mean and ci stay null until
    # every run of a finalist is in.
    document["finalists"] = finalists
    skip = ("number", "params", "duplicate_of")
    for finalist in finalists:  # each starts with its trial's own run
        first = next(t for t in trials if t["number"] == finalist["trial"])
        seed = trial_runs[finalist["trial"]][2].run.seed
        finalist.update(
            seeds=[seed],
            dev_scores=[first["dev_score"]],
            runs=[{"seed": seed, **{k: v for k, v in first.items() if k not in skip}}],
            mean=None,
            ci=None,
        )
    for finalist in finalists:
        doc, vector, recipe = trial_runs[finalist["trial"]]
        vectors = [vector]
        for k in range(1, spec.budget.reseeds + 1):
            seed = recipe.run.seed + 1000 * k
            reseeded = copy.deepcopy(dict(doc))
            reseeded.setdefault("run", {})["seed"] = seed
            record, reseeded_vector, _ = run(
                reseeded, out / "finalists" / str(finalist["trial"]) / f"seed-{seed}"
            )
            finalist["seeds"].append(seed)
            finalist["dev_scores"].append(record["dev_score"])
            finalist["runs"].append({"seed": seed, **record})
            runs_for_evidence.append(record)
            vectors.append(reseeded_vector)
            _say(f"finalist {finalist['trial']} seed {seed}", record)
        if all(v is not None for v in vectors):
            pooled = sum(int(sum(v[i] for i in dev_items)) for v in vectors)
            # From the integer count, as the interval is: equal total hits give
            # identical floats, so an exact tie on the mean is seen as one.
            finalist["mean"] = pooled / (n_dev * len(vectors))
            finalist["ci"] = list(wilson_interval(pooled, n_dev * len(vectors)))

    eligible = sorted(
        (f for f in finalists if f["mean"] is not None), key=lambda f: (-f["mean"], f["trial"])
    )
    if not eligible:
        document["status"] = "indeterminate"
        document["reason"] = (
            "no finalist kept a score through re-seeding; a configuration with a re-seeded "
            "run that produced no score is not chosen"
        )
        return None
    best = eligible[0]
    index = max(range(len(best["runs"])), key=lambda i: (best["dev_scores"][i], -i))
    chosen_run = best["runs"][index]
    # The gate is the acceptance authority for the chosen run (and only for it).
    receipt = read_receipt(out / chosen_run["report"])
    gate = receipt.get("ship_gate") or {}
    artifact, missing = (None, "") if gate.get("blocks_export") else _artifact(receipt, out)
    # The one read of the unseen items: the chosen run's and the base recipe's, paired
    # item by item (both arms scored on the same items). A pack's are read off the two
    # receipts; an lm-eval task evaluates the two exported models on the unseen documents
    # here, and nowhere else.
    base_report = out / document["base"]["report"]
    vector, why = unseen_measure(receipt, out / chosen_run["report"])
    base_vector = None
    if vector is not None:
        base_vector, why = unseen_measure(read_receipt(base_report), base_report)
    if vector is None or base_vector is None:
        arm = "the chosen run" if vector is None else "the base recipe's run"
        document["status"] = "indeterminate"
        document["reason"] = (
            f"the unseen {probe} items were not scored for {arm}, so nothing is chosen: {why}"
        )
        return None
    candidate = [vector[i] for i in unseen_items]
    reference = [base_vector[i] for i in unseen_items]
    n_unseen = len(unseen_items)
    unseen_hits = int(sum(candidate))
    base_hits = int(sum(reference))
    low, high = wilson_interval(unseen_hits, n_unseen)
    both_hit, ref_only, cand_only, both_miss = paired_counts(reference, candidate)
    delta_low, delta_high = paired_delta_ci(
        both_hit=both_hit,
        ref_only=ref_only,
        cand_only=cand_only,
        both_miss=both_miss,
        alpha=ALPHA,
    )
    document["base"]["unseen_score"] = base_hits / n_unseen
    document["chosen"] = {
        "trial": best["trial"],
        "seed": chosen_run["seed"],
        "artifact": artifact,
        "unseen_score": unseen_hits / n_unseen,
        "unseen_ci": [low, high],
        "unseen_paired": {
            "gains": cand_only,
            "losses": ref_only,
            "discordant": cand_only + ref_only,
            "delta_ci": [delta_low, delta_high],
            "alpha": ALPHA,
        },
        "dev_score": chosen_run["dev_score"],
        "tied_with": [f["trial"] for f in eligible[1:] if f["mean"] == best["mean"]],
        # Beside the status: `qualified` needs an exported model, not a certified
        # one, and a gate that is indeterminate or not_applicable does not block.
        "ship_gate": {key: gate.get(key) for key in ("status", "certified", "blocks_export")},
    }
    # Name a tie on the re-seeded mean, which the lower trial number decided. A tie
    # on dev at the finalist cut is recorded in `finalists[].tied_with` (`choose`).
    tie = ""
    if document["chosen"]["tied_with"]:
        tie = (
            f"chosen among {len(document['chosen']['tied_with']) + 1} configurations tied at "
            f"a mean dev score of {best['mean']:.3f} over {len(best['runs'])} seeds (the lower "
            "trial number); "
        )
    measured = (
        f"{tie}on the unseen {probe} items the chosen run scored {unseen_hits}/{n_unseen} and "
        f"the base recipe {base_hits}/{n_unseen}; paired, {cand_only} gained and {ref_only} "
        f"lost, delta {1 - ALPHA:.0%} CI [{delta_low:+.3f}, {delta_high:+.3f}]"
    )
    if gate.get("blocks_export"):
        document["status"] = "not_qualified"
        document["reason"] = (
            f"the chosen run's ship-gate blocked its export: {gate.get('reason')}; {measured}"
        )
    elif artifact is None:
        document["status"] = "not_qualified"
        document["reason"] = f"{measured}; but {missing}"
    elif delta_low > 0:
        document["status"] = "qualified"
        document["reason"] = f"{measured}; the interval excludes 0 in the improving direction"
    elif delta_high < 0:
        document["status"] = "not_qualified"
        document["reason"] = (
            f"{measured}; the interval lies below 0: the chosen run is worse than the base "
            "recipe on the unseen items"
        )
    else:
        document["status"] = "not_qualified"
        document["reason"] = (
            f"{measured}; the interval does not exclude 0 in the improving direction"
        )
    return trial_runs[best["trial"]][2]


def _attach_evidence(document: dict[str, Any], runs: list[Mapping[str, Any]], out: Path) -> None:
    """Pin every run receipt, every run's probe-score rows and the chosen exported
    model's files in one bundle."""
    paths = [out / run["report"] / "receipt.json" for run in runs if run.get("receipt_sha256")]
    # The rows a pruning decision read (a stopped trial writes no receipt), and the
    # lm-eval per-item results an lm_eval objective scored: every run's on the dev
    # documents, the chosen run's and the base's on the unseen ones.
    paths += [
        out / run["report"] / name
        for run in runs
        for name in ("probe-scores.jsonl", "lm-eval.json", UNSEEN_LOG)
        if (out / run["report"] / name).is_file()
    ]
    chosen = document.get("chosen") or {}
    if chosen.get("artifact"):
        root = out / chosen["artifact"]["path"]
        paths += sorted(path for path in root.rglob("*") if path.is_file())
    artifacts = []
    gaps = []
    for path in dict.fromkeys(paths):
        try:
            artifacts.append(Artifact.of(path, root=out))
        except OSError as exc:
            gaps.append(f"{path}: {type(exc).__name__}: {exc}")
    if gaps:
        document["status"] = "failed"
        document["reason"] = "search evidence missing or unreadable: " + "; ".join(gaps)
    document["evidence"] = EvidenceBundle(
        claim="search selection", artifacts=tuple(artifacts)
    ).as_dict()
