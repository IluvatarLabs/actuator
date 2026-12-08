"""Honest selection: dev and unseen items, re-seeded finalists, one unseen score.

The hazards of choosing a model by search, and what answers each here:

* **Selecting on the items you report.** The objective pack's items are split
  once, by a recorded seed, into a *dev* half every trial is ranked on and an
  *unseen* half that is read once, for the chosen run (and once for the base
  recipe's reference). Nothing in this module ranks on unseen items.
* **Seed noise.** Finalists are re-run with fresh ``run.seed`` values and judged
  on their mean dev score (Tulu 3: "SFT performance noticeably varies based on
  the seed").
* **Conclusions that depend on the budget.** The expected best dev score as a
  function of the number of scored trials is reported (:func:`budget_curve`).
* **Contamination.** Tulu 3's criterion, an objective item more than half covered by
  8-grams it shares with one training prompt (:func:`contamination`, the data step's
  one check, ``actuator.data.rows.contamination``): the driver refuses a base recipe whose
  rows hold an item and ends a search whose chosen run's rows hold one ``not_qualified``.

Pure functions. Nothing here runs a trial or reads a file other than the
training dataset the contamination check names.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.data.rows import contamination

__all__ = [
    "budget_curve",
    "choose",
    "contamination",
    "item_vector",
    "split_items",
]

FINAL_CLAIM = "the ship-gate verdict"
"""The receipt claim whose evidence bundle carries the final model's per-item
scores (``actuator.recipes.pipeline._evidence``)."""


def split_items(n_items: int, seed: int, dev_fraction: float) -> tuple[list[int], list[int]]:
    """Deterministic partition of ``range(n_items)`` into (dev, unseen) indices.

    Indices are positions in the pack's item order, which is the order a
    receipt's ``per_probe`` vector is written in (``ProbePack.score``).
    """
    order = list(range(n_items))
    random.Random(seed).shuffle(order)
    n_dev = round(n_items * dev_fraction)
    if not 0 < n_dev < n_items:
        raise ValueError(
            f"a dev fraction of {dev_fraction} leaves an empty half of {n_items} items"
        )
    return sorted(order[:n_dev]), sorted(order[n_dev:])


def item_vector(receipt: Mapping[str, Any], probe: str) -> list[float] | None:
    """The final model's per-item outcomes on ``probe``, in pack item order.

    Read from ``evidence[claim == "the ship-gate verdict"].comparison.final
    [<probe>].per_probe`` — the ``PackScore`` the run graded its exported model
    with. ``None`` when that vector is absent, or when an outcome is not 0/1:
    the Wilson interval used downstream is a statistic of binary outcomes and is
    not computed for anything else.
    """
    for bundle in receipt.get("evidence") or ():
        if bundle.get("claim") != FINAL_CLAIM:
            continue
        score = ((bundle.get("comparison") or {}).get("final") or {}).get(probe) or {}
        vector = score.get("per_probe")
        if isinstance(vector, list) and vector and all(v in (0, 1) for v in vector):
            return [float(v) for v in vector]
    return None


def choose(trials: Sequence[Mapping[str, Any]], finalists: int) -> list[dict[str, Any]]:
    """The top ``finalists`` scored trials by dev score, ties by lower trial number.

    Each scored trial is a distinct configuration: the driver answers a repeated
    configuration from its original's record and never scores it again. Exactly
    ``finalists`` are admitted (fewer when fewer scored): the budget declares the
    re-seed spend, and a tie at the cut does not raise it. Every trial a finalist
    ties with on dev is recorded under ``tied_with``, so a tie the trial number
    broke is named in the record.
    """
    scored = sorted(
        (t for t in trials if t.get("dev_score") is not None),
        key=lambda t: (-t["dev_score"], t["number"]),
    )
    return [
        {
            "trial": t["number"],
            "tied_with": [
                o["number"] for o in scored if o is not t and o["dev_score"] == t["dev_score"]
            ],
        }
        for t in scored[:finalists]
    ]


def budget_curve(scores: Sequence[float]) -> list[dict[str, Any]]:
    """Expected best dev score of ``k`` trials, for ``k = 1..n`` scored trials.

    The idea is Dodge et al. (2019), "Show Your Work: Improved Reporting of
    Experimental Results" (EMNLP; arXiv 1909.03004): report the expected maximum
    over a budget of ``k`` draws, with replacement, from the empirical
    distribution of the ``n`` observed scores. The curve stops at ``n``: past
    the trials that scored, it would only re-draw the same ``n`` numbers and
    report a budget nothing measured. With the scores sorted
    ``x_1 <= ... <= x_n`` the closed form is
    ``E_k = sum_i x_i * ((i/n)^k - ((i-1)/n)^k)``. It is evaluated in the
    algebraically identical summation-by-parts form
    ``E_k = x_n - sum_{i<n} (x_{i+1} - x_i) * (i/n)^k``, where every term is
    non-negative and non-increasing in ``k``, so the floating-point curve is
    non-decreasing exactly as the quantity is.
    """
    xs = sorted(scores)
    n = len(xs)
    if n == 0:
        return []
    curve = []
    for k in range(1, n + 1):
        shortfall = sum((xs[i] - xs[i - 1]) * (i / n) ** k for i in range(1, n))
        curve.append({"trials": k, "expected_best": xs[-1] - shortfall})
    return curve
