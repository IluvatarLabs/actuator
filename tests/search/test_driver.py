"""The search driver with an injected trial runner standing in for ``actuator run``."""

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
PACK = load_pack("format-invariants")


def _base_recipe(tmp_path: Path) -> Path:
    base = tmp_path / "base.yaml"
    doc = {
        "run": {"id": "search-base", "seed": 0},
        "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5@4b10ebee6e13a2669155516652960f50984399fd",
        "transform": {"kind": "sft", "dataset": str(ROOT / "examples" / "data" / "tiny-sft.jsonl")},
        "budget": {"steps": 20},
        "preserve": [{"probe": "format-invariants", "setpoint": "no-regression"}],
        "report": "out/search-base/",
    }
    base.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return base


def _runner(ran: list[Path]):
    def runner(recipe: Path, report: Path, stop) -> int:
        ran.append(recipe.resolve())
        document = yaml.safe_load(recipe.read_text())
        steps = int(document["budget"]["steps"])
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
    base = _base_recipe(tmp_path)
    spec = tmp_path / "spec.yaml"
    document = {"version": 1, "base": str(base), "space": space, "objective": objective, **fields}
    spec.write_text(yaml.safe_dump(document))
    return spec


def test_each_trial_recipe_carries_its_sampled_values_and_nothing_else(tmp_path, monkeypatch):
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    base_path = _base_recipe(tmp_path)
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "base": str(base_path),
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

    base = yaml.safe_load(base_path.read_text())

    def without_space(doc: dict) -> dict:
        return {
            **doc,
            "budget": {**doc["budget"], "steps": None},
            "run": {**doc["run"], "id": None},
            "report": None,
        }

    assert len(document["trials"]) == 3
    for trial in document["trials"]:
        if trial["duplicate_of"] is not None:
            continue
        recipe = out / "trials" / str(trial["number"]) / "recipe.yaml"
        written = yaml.safe_load(recipe.read_text())
        assert recipe.resolve() in ran
        assert written["budget"]["steps"] == trial["params"]["budget.steps"]
        assert written["run"]["id"] == trial["params"]["run.id"]
        assert without_space(written) == without_space(base)

    from actuator.search.document import read_search

    (out / "search.json").write_text((out / "search.json").read_text().replace("3", "4", 1))
    assert read_search(out)["integrity_problems"]


def test_a_trial_that_beats_the_base_on_its_contaminated_data_is_chosen_and_not_qualified(
    tmp_path, monkeypatch
):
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
    spec = _spec(
        tmp_path,
        {"budget.steps": {"choices": [7, "7"]}},
        {"probe": "format-invariants"},
        budget={"trials": 2, "finalists": 2},
    )
    ran: list[Path] = []
    document = run_search(spec, tmp_path / "out", trial_runner=_runner(ran))
    assert [p.parent.parent.name for p in ran].count("trials") == 1
    assert document["trials"][1]["duplicate_of"] == 0
    assert [f["trial"] for f in document["finalists"]] == [0]


def test_a_tie_at_the_finalist_cut_spends_only_the_declared_reseeds(tmp_path, monkeypatch):
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    spec = _spec(
        tmp_path,
        {"budget.steps": {"choices": [3, 5, 7, 9, 11, 13]}},
        {"probe": "format-invariants"},
        budget={"trials": 12, "finalists": 1, "reseeds": 2},
    )
    ran: list[Path] = []
    document = run_search(spec, tmp_path / "out", trial_runner=_runner(ran))
    distinct = [t["number"] for t in document["trials"] if t["duplicate_of"] is None]
    assert len(distinct) > 1
    assert len(ran) == 1 + len(distinct) + 1 * 2
    (finalist,) = document["finalists"]
    assert (finalist["trial"], finalist["tied_with"]) == (distinct[0], distinct[1:])


def test_a_trial_below_the_median_at_the_cadence_is_pruned_recorded_and_never_a_finalist(
    tmp_path, monkeypatch
):
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    spec = _spec(
        tmp_path,
        {"budget.steps": {"low": 2, "high": 200}},
        {"probe": "format-invariants"},
        budget={"trials": 10, "finalists": 10},
        pruning={"cadence": "5step"},
    )
    out = tmp_path / "out"
    document = run_search(spec, out, trial_runner=_runner([]))
    decisions = document["pruning"]["decisions"]
    trials = document["trials"]
    pruned = [t for t in trials if t["status"] == "pruned"]
    assert pruned and sum(d["pruned"] for d in decisions) == len(pruned)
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
    from actuator.search.driver import run_search

    monkeypatch.chdir(ROOT)
    objective = {"probe": PACK.name, "secondary": {"kind": "tokens_seen"}}
    budget = {"trials": 2, "finalists": 2}
    spec = _spec(tmp_path, {"budget.steps": {"choices": [7, 150]}}, objective, budget=budget)
    document = run_search(spec, tmp_path / "out", trial_runner=_runner([]))
    trials = {t["params"]["budget.steps"]: t for t in document["trials"]}
    assert sorted(document["pareto"]["front"]) == sorted(t["number"] for t in trials.values())
    assert {t["status"] for t in trials.values()} == {"scored"}
    assert document["chosen"]["trial"] == trials[150]["number"]
