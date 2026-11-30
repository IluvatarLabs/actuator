"""The driver, with an injected trial runner standing in for ``actuator run``.

Consumer: the user who declared a search space. Reachable failures: the study
samples values but runs the base recipe N times, and "finds" a winner in noise;
a one-trial search that beat the base is reported as non-discriminating; a
configuration drawn twice, or under two spellings, is run twice and re-seeded as
two finalists; a tie at the finalist cut spends re-seeds the budget did not
declare; a pruned trial chosen, or a pruning decision with no record; a "best" trained
on the objective's items; a scalarized best where a quality-for-cost trade was declared.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest
import yaml

from actuator.audit.evidence import EvidenceBundle
from actuator.audit.receipt import RECEIPT_SCHEMA, write_receipt
from actuator.probes import load_pack
from actuator.search.selection import FINAL_CLAIM

pytest.importorskip("optuna")

ROOT = Path(__file__).resolve().parents[2]
BASE = "recipes/examples/guard-sft.yaml"
PACK = load_pack("format-invariants")


def _runner(ran: list[Path]):
    def runner(recipe: Path, report: Path, stop) -> int:
        # Stands in for `actuator run`. The base recipe (20 steps) scores no item;
        # any other step count below 100 scores every other item, so all of those tie
        # on dev, and 100 or more scores every item. Tokens seen grow with the steps;
        # every run exports, so a chosen run that beat the base qualifies.
        # With probe_scores declared it writes rows at steps 5 and 10,
        # a share of the declared items that grows with the step count, asking stop()
        # after each; then it finishes anyway, as a run that ends before the driver's
        # SIGTERM lands does, so a pruned trial has a receipt and a final score.
        ran.append(recipe.resolve())
        document = yaml.safe_load(recipe.read_text())
        steps = int(document["budget"]["steps"])  # "7" parses as 7, as in actuator run
        n = len(PACK.prompts)
        final_hits = [float(steps != 20 and (i % 2 or steps >= 100)) for i in range(n)]
        for step in (5, 10) if "probe_scores" in document else ():
            items = document["probe_scores"]["items"][PACK.name]
            hits = [float(j < len(items) * steps // 200) for j in range(len(items))]
            row = {"step": step, "probe": PACK.name, "items": items, "per_probe": hits}
            report.mkdir(parents=True, exist_ok=True)
            with (report / "probe-scores.jsonl").open("a") as rows:
                rows.write(json.dumps(row) + "\n")
            stop()
        final = PACK.score([""] * n).as_dict()
        final["per_probe"] = final_hits
        bundle = EvidenceBundle(claim=FINAL_CLAIM, comparison={"final": {PACK.name: final}})
        (report / "export").mkdir(parents=True)
        (report / "export" / "model.safetensors").write_text(str(steps))
        export = {"performed": True, "path": str(report / "export"), "digest": "sha256:0"}
        receipt = {"schema": RECEIPT_SCHEMA, "evidence": [bundle.as_dict()], "export": export}
        write_receipt(report, {**receipt, "training": {"tokens_seen": steps * 10}})
        return 0

    return runner


def _spec(tmp_path: Path, space: dict, objective: dict, **fields) -> Path:
    spec = tmp_path / "spec.yaml"
    document = {"version": 1, "base": BASE, "space": space, "objective": objective, **fields}
    spec.write_text(yaml.safe_dump(document))
    return spec


def test_each_trial_recipe_carries_its_sampled_values_and_nothing_else(tmp_path, monkeypatch):
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)  # spec and recipe paths resolve against the working directory
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "base": BASE,
                # Neither dimension contains the base value (steps 20, id guard-sft).
                "space": {
                    "budget.steps": {"choices": [3, 7]},
                    "run.id": {"choices": ["alpha", "beta", "gamma"]},
                },
                "objective": {"probe": "format-invariants"},
                "budget": {"trials": 3},
            }
        )
    )
    ran: list[Path] = []
    out = tmp_path / "out"
    document = run_search(spec, out, trial_runner=_runner(ran))

    base = yaml.safe_load((ROOT / BASE).read_text())

    def without_space(doc: dict) -> dict:
        return {
            **doc,
            "budget": {**doc["budget"], "steps": None},
            "run": {**doc["run"], "id": None},
            "report": None,
        }

    assert len(document["trials"]) == 3
    for trial in document["trials"]:
        if trial["duplicate_of"] is not None:  # a repeated draw is not run (third test)
            continue
        recipe = out / "trials" / str(trial["number"]) / "recipe.yaml"
        written = yaml.safe_load(recipe.read_text())
        assert recipe.resolve() in ran
        assert written["budget"]["steps"] == trial["params"]["budget.steps"]
        assert written["run"]["id"] == trial["params"]["run.id"]
        assert without_space(written) == without_space(base)

    from actuator.search.document import read_search

    (out / "search.json").write_text((out / "search.json").read_text().replace("3", "4", 1))
    assert read_search(out)["integrity_problems"]  # an edited search.json is caught


def test_a_trial_that_beats_the_base_on_its_contaminated_data_is_chosen_and_not_qualified(
    tmp_path, monkeypatch
):
    """Without the overlap this search is `qualified` (the trial scores 16 of 32 unseen
    items, the base none, and it exports). Its training rows hold the objective pack's
    prompts, so the chosen run is not qualified and the reason leads with the overlap."""
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    contaminated = tmp_path / "train.jsonl"
    rows = [{"prompt": probe.text, "completion": "ok"} for probe in PACK.prompts[:4]]
    contaminated.write_text("".join(json.dumps(row) + "\n" for row in rows))
    space = {
        "budget.steps": {"choices": [3, 7]},
        "transform.dataset": {"choices": [str(contaminated)]},
    }
    spec = _spec(tmp_path, space, {"probe": PACK.name}, budget={"trials": 1})
    document = run_search(spec, tmp_path / "out", trial_runner=_runner([]))
    assert document["chosen"] is not None, document["reason"]
    assert document["contamination"]["status"] == "overlap"
    assert document["contamination"]["enforced"] is True
    assert document["status"] == "not_qualified"
    assert str(contaminated) in document["reason"].split(";")[0]


def test_a_configuration_drawn_twice_runs_once_and_is_one_finalist(tmp_path, monkeypatch):
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "base": BASE,
                # Seed 0 draws "7" then 7: two spellings the recipe parser reads as one.
                "space": {"budget.steps": {"choices": [7, "7"]}},
                "objective": {"probe": "format-invariants"},
                "budget": {"trials": 2, "finalists": 2},
            }
        )
    )
    ran: list[Path] = []
    document = run_search(spec, tmp_path / "out", trial_runner=_runner(ran))
    assert [p.parent.parent.name for p in ran].count("trials") == 1
    assert document["trials"][1]["duplicate_of"] == 0
    assert [f["trial"] for f in document["finalists"]] == [0]


def test_a_tie_at_the_finalist_cut_spends_only_the_declared_reseeds(tmp_path, monkeypatch):
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "base": BASE,
                "space": {"budget.steps": {"choices": [3, 5, 7, 9, 11, 13]}},
                "objective": {"probe": "format-invariants"},
                "budget": {"trials": 12, "finalists": 1, "reseeds": 2},
            }
        )
    )
    ran: list[Path] = []
    document = run_search(spec, tmp_path / "out", trial_runner=_runner(ran))
    distinct = [t["number"] for t in document["trials"] if t["duplicate_of"] is None]
    assert len(distinct) > 1  # several configurations tied on dev: the case under test
    assert len(ran) == 1 + len(distinct) + 1 * 2  # base, each configuration, finalists x reseeds
    (finalist,) = document["finalists"]
    assert (finalist["trial"], finalist["tied_with"]) == (distinct[0], distinct[1:])


def test_a_trial_below_the_median_at_the_cadence_is_pruned_recorded_and_never_a_finalist(
    tmp_path, monkeypatch
):
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "base": BASE,
                "space": {"budget.steps": {"low": 2, "high": 200}},
                "objective": {"probe": "format-invariants"},
                "budget": {"trials": 10, "finalists": 10},  # every scored trial a finalist
                "pruning": {"cadence": "5step"},
            }
        )
    )
    out = tmp_path / "out"
    document = run_search(spec, out, trial_runner=_runner([]))
    decisions = document["pruning"]["decisions"]
    trials = document["trials"]
    pruned = [t for t in trials if t["status"] == "pruned"]
    assert pruned and sum(d["pruned"] for d in decisions) == len(pruned)  # one decision each
    pinned = {artifact["path"] for artifact in document["evidence"]["artifacts"]}
    finalists = {f["trial"] for f in document["finalists"]}
    completed = {t["number"] for t in trials if t["status"] == "scored"}
    for trial in pruned:
        decision = next(d for d in decisions if d["trial"] == trial["number"] and d["pruned"])
        earlier = [
            d["dev_score"]
            for d in decisions
            if d["trial"] in completed
            and d["trial"] < trial["number"]
            and d["step"] == decision["step"]
        ]
        assert decision["best_dev_score"] < statistics.median(earlier)
        assert trial["number"] not in finalists
        assert {
            f"{trial['report']}/{name}" for name in ("receipt.json", "probe-scores.jsonl")
        } <= pinned
        recipe = yaml.safe_load((out / "trials" / str(trial["number"]) / "recipe.yaml").read_text())
        assert recipe["probe_scores"]["items"] == {PACK.name: document["splits"]["dev_items"]}


def test_a_quality_for_cost_trade_keeps_both_ends_of_the_front(tmp_path, monkeypatch):
    """Consumer: the user trading quality for cost. Failure: a scalarized "best", where
    the cheaper trial that only one objective prefers drops out of the record."""
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    # Seed 0 draws 150 then 7: every item for 1500 tokens, half of them for 70.
    objective = {"probe": PACK.name, "secondary": {"kind": "tokens_seen"}}
    budget = {"trials": 2, "finalists": 2}
    spec = _spec(tmp_path, {"budget.steps": {"choices": [7, 150]}}, objective, budget=budget)
    document = run_search(spec, tmp_path / "out", trial_runner=_runner([]))
    trials = {t["params"]["budget.steps"]: t for t in document["trials"]}
    assert sorted(document["pareto"]["front"]) == sorted(t["number"] for t in trials.values())
    assert {t["status"] for t in trials.values()} == {"scored"}
    assert document["chosen"]["trial"] == trials[150]["number"]
