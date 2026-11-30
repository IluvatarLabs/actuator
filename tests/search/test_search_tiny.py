"""``actuator search`` end to end on the cached tiny fixture. Marked ``trl``.

Consumer: the user asking for the best model on their benchmark. Reachable
failure: a "best" chosen and reported on the same items it was selected on.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from actuator.audit.evidence import digest_file

pytestmark = pytest.mark.trl

ROOT = Path(__file__).resolve().parents[2]
SEARCH_FILE = ROOT / "recipes" / "searches" / "search-guard-sft.yaml"
EXIT = {"qualified": 0, "not_qualified": 2, "indeterminate": 4}


def _actuator(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "actuator.cli", *argv],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _vector(report: Path) -> list[float]:
    """The run's own per-item format-invariants outcomes, read from its receipt."""
    receipt = json.loads((report / "receipt.json").read_text())
    gate = next(b for b in receipt["evidence"] if b["claim"] == "the ship-gate verdict")
    return gate["comparison"]["final"]["format-invariants"]["per_probe"]


def test_search_chooses_on_dev_items_and_reports_the_choice_on_unseen_items(tmp_path):
    pytest.importorskip("optuna")
    out = tmp_path / "search"
    ran = _actuator("search", str(SEARCH_FILE), "--out", str(out))
    document = json.loads((out / "search.json").read_text())
    assert ran.returncode == EXIT[document["status"]], ran.stdout + ran.stderr

    dev = document["splits"]["dev_items"]
    unseen = document["splits"]["unseen_items"]
    assert not set(dev) & set(unseen)
    assert sorted(dev + unseen) == list(range(64))

    assert len(document["trials"]) == 3
    for trial in document["trials"]:
        if trial["duplicate_of"] is not None:  # a repeated draw names the run it repeats
            of = trial["duplicate_of"]
            original = document["base"] if of == "base" else document["trials"][of]
            assert original["params"] == trial["params"] and original.get("duplicate_of") is None
            continue
        assert trial["receipt_sha256"] == digest_file(out / trial["report"] / "receipt.json")
        # Ranked on dev items only: the score the study ranked equals its dev recompute.
        vector = _vector(out / trial["report"])
        assert trial["dev_score"] == sum(vector[i] for i in dev) / len(dev)

    chosen = document["chosen"]
    assert chosen is not None, document["reason"]
    finalist = next(f for f in document["finalists"] if f["trial"] == chosen["trial"])
    run = next(r for r in finalist["runs"] if r["seed"] == chosen["seed"])
    vector = _vector(out / run["report"])
    assert chosen["unseen_score"] == sum(vector[i] for i in unseen) / len(unseen)

    explained = _actuator("explain", str(out))
    assert explained.returncode == EXIT[document["status"]], explained.stderr
    assert document["status"].upper() in explained.stdout


def test_an_lm_eval_objective_ranks_on_dev_documents_and_pairs_the_unseen_ones(tmp_path):
    """Consumer: the user whose benchmark is an lm-eval task, and any claim that selection
    never read the unseen documents. Failure: a trial's lm-eval run that evaluated them, or
    a choice made on them. 11 dev and 21 unseen documents of the 32 in ``tests/eval/tasks``.
    The base keeps a target, not a ship-gate: a run with no exported model has nothing for
    lm-eval to score."""
    pytest.importorskip("optuna")
    pytest.importorskip("lm_eval")
    from actuator.eval.stats import paired_counts

    base = tmp_path / "base.yaml"
    recipe = (ROOT / "recipes/examples/guard-sft.yaml").read_text()
    base.write_text(recipe.replace("no-regression ", "within 50% of reference "))
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        f"{{version: 1, base: {base}, space: {{budget.steps: {{choices: [5]}}}}, budget: "
        "{trials: 1}, objective: {kind: lm_eval, task: tiny_choice, include_path: "
        "tests/eval/tasks}, splits: {dev_fraction: 0.35}}"
    )
    out = tmp_path / "search"
    ran = _actuator("search", str(spec), "--out", str(out))
    document = json.loads((out / "search.json").read_text())
    assert ran.returncode == EXIT[document["status"]], ran.stdout + ran.stderr
    dev, unseen = document["splits"]["dev_items"], document["splits"]["unseen_items"]
    assert not set(dev) & set(unseen) and sorted(dev + unseen) == list(range(32))

    def per_item(run: dict, ids: list[int], log: str = "lm-eval.json") -> list[float]:
        record = json.loads((out / run["report"] / log).read_text())  # as pinned
        assert record["items"] == ids  # lm-eval evaluated this phase's documents and no other
        assert sum(record["per_item"]) / len(ids) == record["results"]["acc,none"]  # lm-eval's
        return record["per_item"]

    runs = [document["base"], *document["trials"], *document["finalists"][0]["runs"][1:]]
    for run in runs:
        assert run["dev_score"] == sum(per_item(run, dev)) / len(dev)
    chosen = document["chosen"]
    run = next(r for r in document["finalists"][0]["runs"] if r["seed"] == chosen["seed"])
    reference = per_item(document["base"], unseen, "lm-eval-unseen.json")
    _, losses, gains, _ = paired_counts(reference, per_item(run, unseen, "lm-eval-unseen.json"))
    paired = chosen["unseen_paired"]
    assert (paired["gains"], paired["losses"]) == (gains, losses)
    assert document["status"] == ("qualified" if paired["delta_ci"][0] > 0 else "not_qualified")
