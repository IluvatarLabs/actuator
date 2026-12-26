"""Optuna hyperparameter search: pick on dev items, report on unseen items, pin the evidence."""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.audit import evidence as _ev
from actuator.audit.evidence import Artifact, EvidenceBundle, submap
from actuator.audit.receipt import read_receipt
from actuator.data.rows import contamination
from actuator.errors import ActuatorRefusal
from actuator.eval import harness as _h
from actuator.eval.stats import ALPHA, compare_paired_axis, wilson_interval
from actuator.probes import load_pack
from actuator.recipes import schema as _sc, search as _sr
from actuator.runtime._process import run_group
from actuator.search.document import SEARCH_SCHEMA, _params, write_search

Outcomes = Mapping[int, float] | list[float]
Measure = Callable[[Mapping[str, Any], Path], tuple[Outcomes | None, str]]
MEDIAN_PRUNER = {"n_startup_trials": 5, "n_warmup_steps": 0, "interval_steps": 1, "n_min_trials": 5}
STOP_GRACE_SECONDS = 10.0
UNSEEN_LOG = "lm-eval-unseen.json"
TPE_STARTUP_TRIALS = 10
FINAL_CLAIM = "the ship-gate verdict"
NAN = float("nan")
_PRUNED = "best dev score below median of completed trials at this step (Optuna MedianPruner)"
_REC_KEYS = ("receipt_sha256", "reason", "exit_code", "ship_gate", "dev_score")


class _WallBudgetSpent(Exception):
    pass


def split_items(n_items: int, seed: int, dev_fraction: float) -> tuple[list[int], list[int]]:
    order = list(range(n_items))
    random.Random(seed).shuffle(order)
    n_dev = round(n_items * dev_fraction)
    if not 0 < n_dev < n_items:
        raise ValueError(f"dev_fraction={dev_fraction} leaves an empty split of {n_items} items")
    return sorted(order[:n_dev]), sorted(order[n_dev:])


def _final_cmp(receipt: Mapping[str, Any]) -> Mapping[str, Any]:
    ev = receipt.get("evidence") or ()
    return submap(next((b for b in ev if b.get("claim") == FINAL_CLAIM), None), "comparison")


def item_vector(receipt: Mapping[str, Any], probe: str) -> list[float] | None:
    vec = submap(submap(_final_cmp(receipt), "final"), probe).get("per_probe")
    if isinstance(vec, list) and vec and all(v in (0, 1) for v in vec):
        return [float(v) for v in vec]
    return None


def choose(trials: Sequence[Mapping[str, Any]], finalists: int) -> list[dict[str, Any]]:
    ranked = sorted(
        (t for t in trials if t["dev_score"] is not None),
        key=lambda t: (-t["dev_score"], t["number"]),
    )
    return [
        {
            "trial": t["number"],
            "tied_with": [
                o["number"] for o in ranked if o is not t and o["dev_score"] == t["dev_score"]
            ],
        }
        for t in ranked[:finalists]
    ]


def budget_curve(scores: Sequence[float]) -> list[dict[str, Any]]:
    """Expected best dev score of k draws with replacement (Dodge et al., 2019)."""
    xs = sorted(scores)
    n = len(xs)
    return [
        {
            "trials": k,
            "expected_best": xs[-1] - sum((xs[i] - xs[i - 1]) * (i / n) ** k for i in range(1, n)),
        }
        for k in range(1, n + 1)
    ]


def _record(report: str | None = None, status: str = "refused") -> dict[str, Any]:
    return {"report": report, "status": status, "elapsed_seconds": 0.0, **dict.fromkeys(_REC_KEYS)}


def _overlap(check: Mapping[str, Any], name: str) -> str:
    rows = check.get("overlapping_rows") or []
    shown = f"{rows[:10]}{' …' if len(rows) > 10 else ''}"
    return (
        f"{check['overlapping_items']} of the {name} items overlap training rows {shown} of "
        f"{check['dataset']} (8-word runs); remove those rows"
    )


def lm_eval_measure(
    obj: Any, docs: Sequence[int], deadline: float | None, log: str = "lm-eval.json"
) -> Measure:
    task = obj.task
    ids = sorted(docs)
    extra = {} if obj.batch_size is None else {"batch_size": obj.batch_size}

    def measure(receipt: Mapping[str, Any], report: Path) -> tuple[Outcomes | None, str]:
        exp = submap(receipt, "export")
        if not exp.get("performed"):
            return None, f"no exported model for {task!r}"
        if deadline is not None and time.monotonic() >= deadline:
            return None, "wall budget exhausted"
        cfg = _h.EvalConfig(
            model=exp["path"],
            tasks=(task,),
            device=submap(receipt, "training").get("device"),
            dtype=submap(_final_cmp(receipt), "numerics").get("dtype") or "auto",
            include_path=obj.include_path,
            log_samples=True,
            samples={task: ids},
            **extra,
        )
        try:
            ev = _h.run_lm_eval(cfg)
        except _h.EvalRefusal as exc:
            return None, str(exc)
        vec = _h.item_scores(ev, task)
        logged = sorted({s["doc_id"] for s in ev.raw["samples"].get(task) or ()})
        body = {
            "config": ev.as_dict()["config"],
            "results": ev.raw["results"].get(task),
            "items": logged,
            "per_item": vec,
        }
        (report / log).write_bytes(_ev.json_bytes(body))
        if vec is None or logged != ids or len(vec) != len(ids):
            return None, f"incomplete lm-eval scores for {task!r}"
        return dict(zip(ids, vec)), ""

    return measure


def _artifact(receipt: Mapping[str, Any], out: Path) -> tuple[dict[str, str] | None, str]:
    exp = submap(receipt, "export")
    if not (exp.get("performed") and exp.get("path") and exp.get("digest")):
        return None, "its receipt records no exported model"
    if not any(p.is_file() for p in Path(exp["path"]).rglob("*")):
        return None, f"its receipt names the exported model {exp['path']}, where no files exist"
    return {"path": os.path.relpath(exp["path"], out.resolve()), "sha256": exp["digest"]}, ""


def _import_optuna() -> Any:
    try:
        import optuna
    except ImportError:
        from actuator import engine

        msg = "`actuator search` drives Optuna, which is not installed"
        raise engine.missing(msg, "search") from None
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna


class _Session:
    def __init__(
        self,
        spec: Any,
        base_doc: Mapping[str, Any],
        out: Path,
        optuna: Any,
        dev: list[int],
        unseen: list[int],
        deadline: float | None,
    ) -> None:
        obj = spec.objective
        seed = spec.splits.seed
        sec = obj.secondary
        pr = spec.pruning
        self.spec = spec
        self.obj = obj
        self.base_doc = base_doc
        self.out = out
        self.optuna = optuna
        self.dev = dev
        self.unseen = unseen
        self.deadline = deadline
        dirs = ["maximize", *([sec.direction] if sec else ())]
        pruner = optuna.pruners.MedianPruner(**MEDIAN_PRUNER) if pr else optuna.pruners.NopPruner()
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=TPE_STARTUP_TRIALS)
        self.study = optuna.create_study(directions=dirs, sampler=sampler, pruner=pruner)
        self._lm = (
            (
                lm_eval_measure(obj, dev, deadline),
                lm_eval_measure(obj, unseen, deadline, UNSEEN_LOG),
            )
            if obj.kind == "lm_eval"
            else None
        )
        self.runs: list[dict[str, Any]] = []
        self.ran_as: dict[str, dict[str, Any]] = {}
        self.trial_runs: dict[int, tuple[dict[str, Any], Outcomes | None, Any]] = {}
        self.wall_spent = False
        self.doc: dict[str, Any] = {
            "schema": SEARCH_SCHEMA,
            "status": "failed",
            "reason": None,
            "chosen": None,
            "contamination": None,
            "lm_eval_documents": {"dev": len(dev), "unseen": len(unseen)} if self._lm else None,
            "pareto": {"secondary": {**sec.model_dump(), "direction": sec.direction}, "front": []}
            if sec
            else None,
            "pruning": {"cadence": pr.cadence, "pruner": "median", **MEDIAN_PRUNER, "decisions": []}
            if pr
            else None,
            "study": {
                "id": self.study.study_name,
                "sampler": "tpe",
                "optuna_version": optuna.__version__,
                "seed": seed,
                "startup_trials": TPE_STARTUP_TRIALS,
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "elapsed_seconds": None,
            },
            "base": {
                "recipe": spec.base,
                "sha256": _ev.digest_file(spec.base),
                "arm": "baseline",
                "params": {p: _sc.value_at(base_doc, p) for p in spec.space},
            },
            "space": {p: d.model_dump() for p, d in spec.space.items()},
            "objective": obj.model_dump(),
            "splits": {"seed": seed, "dev_items": dev, "unseen_items": unseen},
            "budget": spec.budget.model_dump(),
            "trials": [],
            "finalists": [],
            "budget_curve": [],
        }

    def stop(self, reason: str, status: str = "indeterminate") -> None:
        self.doc.update(status=status, reason=reason)

    def _measure(
        self, receipt: Mapping[str, Any], report: Path, *, unseen: bool = False
    ) -> tuple[Outcomes | None, str]:
        if self._lm is not None:
            return self._lm[unseen](receipt, report)
        p = str(self.obj.probe)
        return item_vector(receipt, p), f"missing binary per-item {p} vector"

    def _log(self, label: str, rec: dict[str, Any]) -> None:
        self.runs.append(rec)
        sc = "-" if rec["dev_score"] is None else f"{rec['dev_score']:.3f}"
        blk = "  export blocked" if submap(rec, "ship_gate").get("blocked") else ""
        t = rec["elapsed_seconds"]
        print(f"search: {label:<40} {rec['status']:<13} dev {sc}  ({t:.1f}s){blk}", flush=True)

    def _key(self, params: Mapping[str, Any]) -> str:
        try:
            doc = _sr.with_values(self.base_doc, params)
            return _sc.parse_recipe(doc, source=self.spec.base).model_dump_json()
        except _sc.RecipeValidationError:
            return json.dumps(params, sort_keys=True)

    def _run_one(
        self, rdoc: Mapping[str, Any], directory: Path, stop: Callable[[], bool] | None = None
    ) -> tuple[dict[str, Any], Outcomes | None, Any]:
        left = None if self.deadline is None else self.deadline - time.monotonic()
        if left is not None and left <= 0:
            raise _WallBudgetSpent
        directory.mkdir(parents=True)
        report = (directory / "report").resolve()
        rpath = directory / "recipe.yaml"
        _sr.write_recipe(rpath, {**rdoc, "report": str(report)})
        rec = _record(os.path.relpath(report, self.out.resolve()))
        try:
            recipe = _sc.load_recipe(rpath)
        except ActuatorRefusal as exc:
            return {**rec, "reason": str(exc)}, None, None
        t0 = time.monotonic()
        cmd = [sys.executable, "-m", "actuator.cli", "run", str(rpath), "--out", str(report)]
        with (directory / "run.log").open("w") as log:
            ended = run_group(
                cmd,
                timeout=left,
                on_stop=stop,
                stdout=log,
                grace_s=STOP_GRACE_SECONDS,
                label="Search trial",
            )
        if ended.timed_out:
            raise _WallBudgetSpent
        code = ended.returncode
        rfile = report / "receipt.json"
        receipt = read_receipt(report) if rfile.is_file() else None
        rec.update(
            elapsed_seconds=round(time.monotonic() - t0, 3),
            exit_code=code,
            receipt_sha256=_ev.digest_file(rfile) if receipt is not None else None,
        )
        if receipt is None or code not in (0, 2):
            why = "refused the recipe (exit 2)" if code == 2 else f"exited {code}"
            rec.update(
                status="refused" if code == 2 else "failed",
                reason=f"actuator run {why}; see {rec['report'].removesuffix('report')}run.log",
            )
            return rec, None, recipe
        gate = submap(receipt, "ship_gate")
        rec["ship_gate"] = {
            "blocked": bool(gate.get("blocks_export")),
            "reason": gate.get("reason"),
        }
        vec, missing = self._measure(receipt, report)
        if vec is None:
            rec.update(status="unscorable", reason=missing)
        else:
            rec.update(status="scored", dev_score=sum(vec[i] for i in self.dev) / len(self.dev))
        return rec, vec, recipe

    def _values(self, rec: Mapping[str, Any]) -> Any:
        score = NAN if rec["dev_score"] is None else rec["dev_score"]
        if self.obj.secondary is None:
            return score
        other = rec.get("secondary")
        return score, NAN if other is None else float(other)

    def _secondary(self, rec: Mapping[str, Any]) -> Any:
        sec = self.obj.secondary
        if sec.kind == "wall_seconds":
            return rec["elapsed_seconds"]
        if rec["receipt_sha256"] is None:
            return None
        receipt = read_receipt(self.out / rec["report"])
        if sec.kind == "tokens_seen":
            return submap(receipt, "training").get("tokens_seen")
        vec = item_vector(receipt, str(sec.probe))
        return sum(vec) / len(vec) if vec else None

    def _pruner(self, trial: Any, report: Path) -> Callable[[], bool]:
        read = 0
        pruned = False
        dev_set = set(self.dev)
        path = report / "probe-scores.jsonl"
        probe = self.obj.probe
        decs = self.doc["pruning"]["decisions"]

        def stop() -> bool:
            nonlocal read, pruned
            if pruned or not path.is_file():
                return pruned
            for line in path.read_text(encoding="utf-8").split("\n")[:-1][read:]:
                read += 1
                row = json.loads(line)
                vals = [v for i, v in zip(row["items"], row["per_probe"]) if i in dev_set]
                if row.get("probe") != probe or not vals:
                    continue
                score = sum(vals) / len(vals)
                step = row["step"]
                trial.report(score, step)
                pruned = bool(trial.should_prune())
                held = trial.study.get_trials(deepcopy=False)[trial.number].intermediate_values
                decs.append(
                    {
                        "trial": trial.number,
                        "step": step,
                        "dev_score": score,
                        "best_dev_score": max(held.values()),
                        "pruned": pruned,
                        "reason": _PRUNED if pruned else None,
                    }
                )
                if pruned:
                    break
            return pruned

        return stop

    def _suggest(self, trial: Any) -> dict[str, Any]:
        return {
            p: (
                trial.suggest_categorical(p, d.choices)
                if isinstance(d, _sr.Choices)
                else (
                    trial.suggest_int
                    if isinstance(_sc.value_at(self.base_doc, p), int)
                    else trial.suggest_float
                )(p, d.low, d.high, log=d.log)
            )
            for p, d in self.spec.space.items()
        }

    def _trial(self, trial: Any) -> Any:
        num = trial.number
        params = self._suggest(trial)
        key = self._key(params)
        first = self.ran_as.get(key)
        if first is not None:
            fn = first["number"]
            self.doc["trials"].append(
                {
                    "number": num,
                    "params": params,
                    **_record(status="duplicate"),
                    "duplicate_of": fn,
                }
            )
            same = "the base recipe" if fn == "base" else f"trial {fn}"
            print(f"search: trial {num} repeats {same}; not run", flush=True)
            if first.get("status") == "pruned":
                raise self.optuna.TrialPruned()
            return self._values(first)
        tdoc = _sr.with_values(self.base_doc, params)
        directory = self.out / "trials" / str(num)
        pr = self.spec.pruning
        rdoc = (
            {**tdoc, "probe_scores": {"cadence": pr.cadence, "items": {self.obj.probe: self.dev}}}
            if pr
            else tdoc
        )
        stop = self._pruner(trial, (directory / "report").resolve()) if pr else None
        try:
            rec, vec, recipe = self._run_one(rdoc, directory, stop)
        except _WallBudgetSpent:
            self.wall_spent = True
            trial.study.stop()
            return self._values({"dev_score": None})
        decs = submap(self.doc, "pruning").get("decisions") or ()
        step = next((d["step"] for d in decs if d["trial"] == num and d["pruned"]), None)
        if step is not None:
            rec.update(status="pruned", dev_score=None, reason=f"pruned at step {step}: {_PRUNED}")
            vec = None
        if self.obj.secondary is not None:
            rec["secondary"] = self._secondary(rec)
        entry = {"number": num, "params": params, "duplicate_of": None, **rec}
        self.doc["trials"].append(entry)
        self.ran_as[key] = entry
        self.trial_runs[num] = (tdoc, vec, recipe)
        self._log(f"trial {num} {_params(params)}".rstrip(), rec)
        if step is not None:
            raise self.optuna.TrialPruned()
        return self._values(rec)

    def _reseed(self, fin: dict[str, Any]) -> None:
        num = fin["trial"]
        first = next(t for t in self.doc["trials"] if t["number"] == num)
        rdoc, vec0, recipe = self.trial_runs[num]
        seed = recipe.run.seed
        own = {"number", "params", "duplicate_of"}
        runs = [{"seed": seed, **{k: v for k, v in first.items() if k not in own}}]
        vecs = [vec0]
        for k in range(1, self.spec.budget.reseeds + 1):
            fresh = seed + 1000 * k
            again = {**rdoc, "run": {**submap(rdoc, "run"), "seed": fresh}}
            r, v, _ = self._run_one(again, self.out / "finalists" / str(num) / f"seed-{fresh}")
            runs.append({"seed": fresh, **r})
            vecs.append(v)
            self._log(f"finalist {num} seed {fresh}", r)
        scored = all(v is not None for v in vecs)
        tot = len(self.dev) * len(vecs)
        hits = sum(int(v[i]) for v in vecs for i in self.dev) if scored else 0
        fin.update(
            seeds=[r["seed"] for r in runs],
            dev_scores=[r["dev_score"] for r in runs],
            runs=runs,
            mean=hits / tot if scored else None,
            ci=list(wilson_interval(hits, tot)) if scored else None,
        )

    def _confirm(self, best: Mapping[str, Any], tied: list[int]) -> Any:
        doc = self.doc
        name = self.obj.name
        run = max(best["runs"], key=lambda r: r["dev_score"])
        directory = self.out / run["report"]
        receipt = read_receipt(directory)
        gate = submap(receipt, "ship_gate")
        blocked = bool(gate.get("blocks_export"))
        art, missing = (None, "") if blocked else _artifact(receipt, self.out)
        vec_u, why = self._measure(receipt, directory, unseen=True)
        base_u = None
        arm = "the base recipe" if vec_u is not None else "the chosen run"
        if vec_u is not None:
            bdir = self.out / doc["base"]["report"]
            base_u, why = self._measure(read_receipt(bdir), bdir, unseen=True)
        if vec_u is None or base_u is None:
            return self.stop(
                f"the unseen {name} items were not scored for {arm}, so nothing is chosen: {why}"
            )
        n = len(self.unseen)
        paired = compare_paired_axis(
            [base_u[i] for i in self.unseen], [vec_u[i] for i in self.unseen]
        )
        lo, hi = paired["delta_ci"]
        th = paired["trained_hits"]
        bh = paired["base_hits"]
        doc["base"]["unseen_score"] = bh / n
        doc["chosen"] = {
            "trial": best["trial"],
            "seed": run["seed"],
            "artifact": art,
            "unseen_score": th / n,
            "unseen_ci": list(wilson_interval(th, n)),
            "unseen_paired": {
                k: paired[k] for k in ("gains", "losses", "discordant", "delta_ci", "alpha")
            },
            "dev_score": run["dev_score"],
            "tied_with": tied,
            "ship_gate": {k: gate.get(k) for k in ("status", "certified", "blocks_export")},
        }
        tied_s = (
            f"chosen among {len(tied) + 1} tied at mean dev {best['mean']:.3f} "
            f"over {len(best['runs'])} seeds (lower trial #); "
            if tied
            else ""
        )
        measured = (
            f"{tied_s}on unseen {name}: chosen {th}/{n} vs base {bh}/{n}; "
            f"paired {paired['gains']} gained, {paired['losses']} lost, "
            f"delta {round(100 * (1 - ALPHA))}% CI [{lo:+.3f}, {hi:+.3f}]"
        )
        status = "qualified" if not blocked and art is not None and lo > 0 else "not_qualified"
        if blocked:
            why = f"the chosen run's ship-gate blocked its export: {gate.get('reason')}; {measured}"
        else:
            if art is None:
                tail = f"but {missing}"
            elif lo > 0:
                tail = "the interval excludes 0 in the improving direction"
            elif hi < 0:
                tail = "the interval lies below 0 (worse than base on unseen items)"
            else:
                tail = "the interval does not exclude 0 in the improving direction"
            why = f"{measured}; {tail}"
        self.stop(why, status)
        return self.trial_runs[best["trial"]][2]

    def explore(self) -> Any:
        doc = self.doc
        name = self.obj.name
        rec, vec, _ = self._run_one(self.base_doc, self.out / "base")
        doc["base"].update(rec)
        self._log("base recipe", rec)
        if vec is None:
            return self.stop(
                f"the base recipe did not produce a {name} score "
                f"({rec['status']}: {rec['reason']}); no trial was run"
            )
        self.ran_as[self._key(doc["base"]["params"])] = {
            "number": "base",
            "dev_score": rec["dev_score"],
        }
        self.study.optimize(self._trial, n_trials=self.spec.budget.trials)
        if self.wall_spent:
            raise _WallBudgetSpent
        trials = doc["trials"]
        pareto = doc["pareto"]
        if pareto is not None:
            front = {t.number for t in self.study.best_trials}
            pareto["front"] = [
                t["number"] for t in trials if t["number"] in front and t["duplicate_of"] is None
            ]
        scores = {t["dev_score"] for t in trials if t["dev_score"] is not None}
        if not scores:
            sts = ", ".join(sorted({t["status"] for t in trials})) or "none run"
            return self.stop(
                f"no configuration other than the base produced a {name} score (trial statuses: {sts})"
            )
        n_dev = len(self.dev)
        hits = round(max(scores) * n_dev)
        if len(scores) == 1 and hits == round(doc["base"]["dev_score"] * n_dev) in (0, n_dev):
            edge = "ceiling" if hits else "floor"
            return self.stop(
                f"the objective is saturated: base and every trial scored {hits}/{n_dev} on "
                f"{name} dev ({edge}); nothing is chosen"
            )
        if pareto is not None:
            trials = [t for t in trials if t["number"] in pareto["front"]]
        if not trials:
            sec = pareto["secondary"]["kind"]
            return self.stop(
                f"no configuration recorded both {name} and {sec}, so the Pareto front is empty"
            )
        fins = choose(trials, self.spec.budget.finalists)
        doc["finalists"] = fins
        for fin in fins:
            self._reseed(fin)
        ranked = sorted(
            (f for f in fins if f["mean"] is not None),
            key=lambda f: (-f["mean"], f["trial"]),
        )
        if not ranked:
            return self.stop("no finalist kept a score through re-seeding; nothing is chosen")
        best = ranked[0]
        return self._confirm(best, [f["trial"] for f in ranked[1:] if f["mean"] == best["mean"]])


def _collect_evidence(out: Path, runs: Sequence[Mapping[str, Any]], doc: dict[str, Any]) -> None:
    names = ("probe-scores.jsonl", "lm-eval.json", UNSEEN_LOG)
    paths: list[Path] = []
    for r in runs:
        rep = out / r["report"]
        if r["receipt_sha256"]:
            paths.append(rep / "receipt.json")
        paths.extend(rep / n for n in names if (rep / n).is_file())
    model = submap(doc.get("chosen"), "artifact")
    if model:
        paths.extend(sorted(p for p in (out / model["path"]).rglob("*") if p.is_file()))
    pinned: list[Artifact] = []
    gaps: list[str] = []
    for path in dict.fromkeys(paths):
        try:
            pinned.append(Artifact.of(path, root=out))
        except OSError as exc:
            gaps.append(f"{path}: {exc}")
    if gaps:
        doc.update(
            status="failed", reason="search evidence missing or unreadable: " + "; ".join(gaps)
        )
    doc["evidence"] = EvidenceBundle("search selection", artifacts=tuple(pinned)).as_dict()


def run_search(spec_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    spec, base_doc, base_recipe = _sr.load_search_spec(spec_path)
    obj = spec.objective
    where = "objective.task"
    try:
        items = (
            _h.task_decontamination_texts(str(obj.task), obj.include_path)
            if obj.kind == "lm_eval"
            else [p.text for p in load_pack(str(obj.probe)).prompts]
        )
        where = "splits.dev_fraction"
        dev, unseen = split_items(len(items), spec.splits.seed, spec.splits.dev_fraction)
    except (_h.EvalRefusal, ValueError) as exc:
        raise _sr.refused(spec_path, [(where, str(exc))]) from None
    trained_on = base_recipe.transform.dataset
    overlap = contamination(trained_on, items)
    if overlap["status"] == "overlap":
        raise _sr.refused(spec_path, [("base", _overlap(overlap, obj.name))])
    optuna = _import_optuna()
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(f"{out} already exists and is not empty; pass a new --out.")
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    wall = spec.budget.max_wall_seconds
    sess = _Session(
        spec, base_doc, out, optuna, dev, unseen, None if wall is None else started + wall
    )
    doc = sess.doc
    try:
        try:
            chosen = sess.explore()
            if chosen is not None:
                trained_on = chosen.transform.dataset
        except _WallBudgetSpent:
            doc["chosen"] = None
            sess.stop(f"budget.max_wall_seconds ({wall}) ran out; nothing was chosen")
        checked = contamination(trained_on, items)
        doc["contamination"] = {**checked, "enforced": checked["status"] != "not_checked"}
        if doc["chosen"] is not None and checked["status"] == "overlap":
            sess.stop(
                f"the chosen run's training data overlaps the objective: "
                f"{_overlap(checked, obj.name)}; {doc['reason']}",
                "not_qualified",
            )
    except (OSError, RuntimeError, ValueError, ActuatorRefusal) as exc:
        doc["chosen"] = None
        sess.stop(f"{type(exc).__name__}: {exc}", "failed")
    trials = doc["trials"]
    scored = [t["dev_score"] for t in trials if t["dev_score"] is not None]
    if any(t["duplicate_of"] == "base" for t in trials):
        scored.append(doc["base"]["dev_score"])
    doc["budget_curve"] = budget_curve(scored)
    _collect_evidence(out, sess.runs, doc)
    doc["study"]["elapsed_seconds"] = round(time.monotonic() - started, 3)
    write_search(out, doc)
    return doc
