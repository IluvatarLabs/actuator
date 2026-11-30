"""Receipt v1 — what was preserved, what it cost, and whether it may ship.

On export, the **receipt** renders what was preserved (per-setpoint outcome vs
reference), what was traded, every intervention with its reason, and the gate
results.

**What v1 adds to the contract receipt.**
``actuator.adapters.trl.attach.format_receipt`` already renders the *contract* half
— verbs, suppressions, writes, seams, qualification. It answers "what did the
control system do". It cannot answer "did the properties survive", because nothing
in it measures them: it has no probe packs and no reference run. v1 wraps that dict
rather than replacing it, and adds **per-setpoint outcome against a measured
reference**, **what was traded**, **every intervention with its reason**,
**evidence bundles** hash-linking each claim to the bytes behind it, and the
**ship-gate**.

**All four clauses, rendered.** The interventions are in ``receipt.json["contract"]
["breaches"]``, and they are rendered here as well as into the separate
``contract-receipt.txt``, because ``actuator explain`` is the only tool a reviewer
who did not run the job has.

**A receipt may not claim more than the run did.** The declared tolerance is part
of the property verdict (a 1.6-point fall inside a declared 3% is not ``MISSED``),
*"the fast PV was regulated toward X"* is printed only when a write was applied, and
a fast-PV number is never printed bare under a probe-score line. Each is a
parameter this module requires rather than a sentence it composes unconditionally.

**Stdlib, and deliberately so.** A receipt is a JSON document and this module can
read one on a machine with no trainer stack — which is what makes ``actuator
explain`` useful at all. Rendering is a pure function of the document: same bytes
in, same text out, forever. The plain sentences and the brief are
``actuator.audit.narrate``'s, compiled from the same document; a free-form "narrative"
produced here would be a claim wearing prose.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit.evidence import (
    EvidenceBundle,
    digest_problems,
    write_with_digest,
)
from actuator.audit.provenance import capture_run_provenance
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import lm_eval_task
from actuator.eval.stats import (
    ALPHA,
    minimal_detectable_regression,
    paired_verdict_statistics,
    pass_is_resolvable,
    significant_regression,
)

__all__ = [
    "RECEIPT_SCHEMA",
    "SetpointOutcome",
    "build_judgement",
    "build_receipt",
    "explain_run_dir",
    "heldout_outcome",
    "outcome_for",
    "read_receipt",
    "render_receipt",
    "verify_receipt",
    "write_receipt",
]

class ReceiptError(ActuatorRefusal, ValueError):
    """A receipt this build cannot render, which an operator can act on."""


RECEIPT_SCHEMA = "actuator.receipt/v1"
RECEIPT_FILENAME = "receipt.json"
#: The one sentence ``explain`` and the brief print when the receipt or its evidence
#: did not verify.
EVIDENCE_NOT_VERIFIED = (
    "This receipt or a file it points at did not verify (a file that is not the bytes "
    "recorded for it, a digest that is missing, or evidence that cannot be read)"
)
WIDTH = 78

_CERTIFIED_EVIDENCE_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "the untouched model's measurement": ("artifacts",),
    "the controlled run": ("run_record", "artifacts"),
    "the ship-gate verdict": ("run_record", "artifacts"),
}
"""Claim bundles that make a new ``certified`` receipt recomputable.

The untouched model is a content-addressed reference artifact. The controlled-run claim
needs both the append-only run record and its contract artifact. The gate needs
that run record plus the final completions from which its checks were computed.
These are the three bundle names the appliance's evidence builder emits for a
controlled run (a run with control omitted emits two; see the omitted table);
making them explicit here prevents a caller from pairing ``certified: true`` with
an empty or unrelated bundle list.
"""

_OMITTED_CONTROL_EVIDENCE_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "the untouched model's measurement": ("artifacts",),
    "the ship-gate verdict": ("artifacts",),
}
"""The same rule for a run with control omitted: no audit log is written,
so there is no controlled run and no run record, and the gate rests on the final
completions it scored."""

NO_CONTROL = (
    "no control system was attached: this run trained the native recipe as declared "
    "and was evaluated against the original"
)


@dataclass(frozen=True)
class SetpointOutcome:
    """One declared property, measured before and after: the receipt's first clause."""

    probe: str
    declared: str
    """The setpoint exactly as the operator wrote it."""

    kind: str
    reference: float | None
    final: float | None
    delta: float | None
    target: float | None
    """The absolute value the relative setpoint resolved to at SETPOINT_CAL, if any."""

    met: bool | None
    """``None`` when the reference could not discriminate — never silently ``True``."""

    reason: str

    tolerance: float = 0.0
    """How far the score was allowed to fall, from the operator's own declaration.

    ``within 3% of baseline`` is ``0.03``; ``no-regression`` is ``0.0``. It is on
    the record because it is the difference between a verdict and an opinion: a
    ``MISSED`` whose threshold is invisible cannot be checked."""

    target_wire: str = ""
    """The wire signal :attr:`target` is measured on — ``probe/drift``, never the
    probe name. A fast-PV number under a probe-score line is the category error
    ``calibrate`` avoids, re-entering at the renderer."""

    target_unit: str = ""
    regulated: bool = False
    """Whether any write actually reached the plant for this property."""

    statistics: Mapping[str, Any] = field(default_factory=dict, hash=False)
    """Exact paired statistics for this property, or empty when it has none.

    This is the surface every ``actuator run`` prints, so the verdict reads both
    per-item vectors rather than ``met = delta >= -tolerance`` alone, as
    ``qualify_runtime`` does. The keys are the shared verdict vocabulary from
    ``actuator.eval.stats.paired_verdict_statistics`` — ``n``, ``gains``,
    ``losses``, ``discordant``, ``p_one_sided``, ``p_two_sided``, ``delta_ci``,
    ``alpha`` — plus ``bound_items`` (the declared tolerance in items),
    ``minimal_detectable_items`` (what this instrument can distinguish from
    churn at the observed discordance) and ``confidence`` (``delta_ci``'s
    two-sided level, a range only: the claims are the exact test's).

    Nested under one key rather than flattened beside the entry's own keys: every
    reader of a ``preserved`` entry — the renderer here, ``audit/narrate.py``,
    ``recipes/workflow.py``'s stage status — reads the entry's own keys, and the
    statistics are one block it can render or ignore.

    ``hash=False`` keeps the frozen dataclass hashable with a Mapping field,
    and the field stays in ``__eq__``, so no comparison loses the statistics it
    carries.
    """

    def as_dict(self) -> dict[str, Any]:
        return {
            "probe": self.probe,
            "declared": self.declared,
            "kind": self.kind,
            "reference": self.reference,
            "final": self.final,
            "delta": self.delta,
            "target": self.target,
            "target_wire": self.target_wire,
            "target_unit": self.target_unit,
            "tolerance": self.tolerance,
            "regulated": self.regulated,
            "met": self.met,
            "reason": self.reason,
            "statistics": dict(self.statistics),
        }


def outcome_for(
    *,
    probe: str,
    declared: str,
    kind: str,
    reference: Any,
    final: Any,
    target: float | None,
    tolerance: float = 0.0,
    target_wire: str = "",
    target_unit: str = "",
    regulated: bool = False,
) -> SetpointOutcome:
    """Adjudicate one preserve entry from its two ``PackScore``s.

    Args:
        tolerance: the fall the operator declared acceptable. **Consulted**, not
            recorded: ``met = delta >= -tolerance``, so a recipe declaring
            ``within 3% of baseline`` whose probe falls 20/64 -> 19/64 — a
            1.6-point drop, inside the declared tolerance — is not ``MISSED``.
        regulated: whether a write was **applied** to the knob that steers this
            property. The "regulated toward" sentence is a claim about the plant
            and is printed only when one was; a shadow or guard-mode run says
            what it actually did instead.
        target_wire, target_unit: the domain :attr:`target` lives in. A drift MSE
            and a probe-score fraction are different quantities and the receipt
            prints both, so the number carries the name of its own domain.

    **The verdict carries its own statistics.** Both
    ``PackScore``s hold per-item outcomes, so the exact paired statistics are
    recorded on every outcome that has them, and one rule is applied:

    * a point **fail** is ``met = False`` when the drop is significant at alpha,
      one-sided (:func:`~actuator.eval.stats.significant_regression`, the
      ship-gate's own rule), with its exact p and interval beside
      it. A categorical rejection (37 losses / 0 gains, p ~ 7e-12) is never
      folded into "cannot tell"; a drop that is not significant is ``met = None``
      with that reason, as the gate holds it;
    * a point **pass** the instrument cannot resolve renders ``met = None``
      with the power reason, which is the receipt's vocabulary for
      *we could not establish this* (a floor reference gets the same word). The
      rule is direction-aware: a pass that regressed on **no item** stands at
      any tolerance, because there is no churn for a regression to hide in.
    """
    delta = final.fraction - reference.fraction
    silent = final.n - final.scored
    unscored = (
        f"; {silent} of {final.n} probes produced no completion at all"
        if silent
        else ""
    )
    where = _target_phrase(target, target_wire, target_unit)
    if reference.cannot_fall_beyond(tolerance):
        met: bool | None = None
        reason = reference.unmeasurable_reason(tolerance)
    elif kind == "no_regression":
        met = delta >= -tolerance
        reason = (
            f"{reference.hits}/{reference.n} -> {final.hits}/{final.n} ({delta:+.3f})"
            + unscored
        )
    else:
        met = delta >= -tolerance
        movement = (
            f"the fast PV was regulated toward {where}"
            if regulated
            else f"no write was applied, so nothing steered the fast PV toward {where}"
        )
        reason = (
            f"{reference.hits}/{reference.n} -> {final.hits}/{final.n} ({delta:+.3f}); "
            f"{movement}{unscored}"
        )
    statistics = _paired_statistics(reference, final, tolerance)
    if (
        met is True
        and statistics
        and not pass_is_resolvable(
            bound_items=statistics["bound_items"],
            detectable=statistics["minimal_detectable_items"],
            adverse_items=statistics["losses"],
        )
    ):
        met = None
        reason = f"{reason}; {_under_resolved_reason(probe, tolerance, statistics)}"
    if (
        met is False
        and statistics
        and not significant_regression(
            better=statistics["gains"], worse=statistics["losses"], alpha=statistics["alpha"]
        )
    ):
        met = None
        reason = (
            f"{reason}; the drop is not significant (exact one-sided "
            f"p={statistics['p_one_sided']:.3g} at alpha {statistics['alpha']}), so it "
            f"cannot be told apart from chance and is recorded as unmeasurable, not as missed"
        )
    return SetpointOutcome(
        probe=probe,
        declared=declared,
        kind=kind,
        reference=reference.fraction,
        final=final.fraction,
        delta=delta,
        target=target,
        met=met,
        reason=reason,
        tolerance=tolerance,
        target_wire=target_wire,
        target_unit=target_unit,
        regulated=regulated,
        statistics=statistics,
    )


def heldout_outcome(*, declared: str, kind: str, check: Any) -> SetpointOutcome:
    """The ``heldout`` preserve entry, read off the ship-gate's own check on it
    (``shipgate._heldout_check``): ``reference`` and ``final`` are the two models' mean
    per-row score in the metric's units (lower is better for ``nll``), ``delta`` the net
    share of rows better, ``met`` the gate's verdict under the rule a pack's outcome follows
    (:func:`outcome_for`): ``regressed`` False; ``held`` True when no row net got worse, and
    None ("cannot be told apart from chance") when more got worse than better without the
    drop being significant, so one receipt never records one rule in two words;
    ``indeterminate`` None. The per-row statistics are the receipt's ``heldout`` block,
    not repeated here."""
    met = {"held": True, "regressed": False}.get(check.verdict)
    reason = check.reason
    if met is True and check.delta < 0:
        met = None
        reason = (
            f"{reason}; the drop cannot be told apart from chance and is recorded as "
            f"unmeasurable, not as missed"
        )
    return SetpointOutcome(
        probe=check.probe,
        declared=declared,
        kind=kind,
        reference=check.reference,
        final=check.final,
        delta=check.delta,
        target=None,
        met=met,
        reason=reason,
    )


def _paired_statistics(
    reference: Any, final: Any, tolerance: float
) -> dict[str, Any]:
    """The verdict statistics for one property, from the two scores' own items.

    Nothing is re-measured: ``PackScore.per_probe`` already holds the per-item
    outcomes. Empty when the two vectors are not paired binary outcomes (a
    fractional rubric gets no invented statistics).

    ``delta_ci`` is the estimate's range at ``confidence`` ``1 - alpha`` and is shown as a
    range only; whether a change is real is the exact test's (``p_one_sided`` and the other
    direction's, ``stats.significant_improvement``), which every claim reads.
    """
    stats = paired_verdict_statistics(reference.per_probe, final.per_probe, alpha=ALPHA)
    if stats is None:
        return {}
    n = len(final.per_probe)
    return {
        "n": n,
        **stats,
        "confidence": 1 - ALPHA,
        "bound_items": tolerance * n,
        "minimal_detectable_items": minimal_detectable_regression(
            n, stats["discordant"], alpha=ALPHA
        ),
    }


def _under_resolved_reason(
    probe: str, tolerance: float, statistics: Mapping[str, Any]
) -> str:
    """Why a point-pass could not establish the property, in items."""
    detectable = statistics["minimal_detectable_items"]
    resolution = (
        "no net regression of any size reaches significance at this discordance"
        if detectable is None
        else f"the smallest net regression distinguishable from churn at alpha "
             f"{statistics['alpha']} is {detectable} items"
    )
    return (
        f"the declared tolerance permits a fall of {statistics['bound_items']:g} of "
        f"{statistics['n']} probes, but {statistics['discordant']} changed between "
        f"the two measurements ({statistics['losses']} of them regressions) and "
        f"{resolution}; a pass this instrument cannot resolve is recorded as "
        f"unmeasurable, not as preservation of {probe}"
    )


def _target_phrase(target: float | None, wire: str, unit: str) -> str:
    if target is None:
        return "a target set at SETPOINT_CAL"
    domain = ", ".join(x for x in (wire, unit) if x)
    return f"{target:.6g}" + (f" ({domain})" if domain else "")


def build_receipt(
    *,
    compiled: Any,
    outcomes: Sequence[SetpointOutcome],
    gate: Any,
    stages: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any] | None,
    evidence: Sequence[EvidenceBundle],
    packs: Mapping[str, Mapping[str, Any]],
    calibration: Mapping[str, Any],
    export: Mapping[str, Any],
    training: Mapping[str, Any] | None = None,
    heldout: Mapping[str, Any] | None = None,
    data: Mapping[str, Any] | None = None,
    kl: Mapping[str, Any] | None = None,
    refusals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the receipt document. Pure; writes nothing.

    ``kl`` is the trained model's KL to the untouched one on a pack's harmless prompts
    (``against``, the untouched model, and per pack ``mean`` and ``prompts``; the ``refusals``
    pack's, ``adapters.trl.measure``), reported beside its score and never consulted by the gate;
    ``null`` when no declared pack measures it. ``refusals`` is that pack's score, the share of
    its requests each model declined (``original``, ``trained``, over ``n``), reported beside
    the verdict the same way and never in ``ship_gate`` or ``preserved``; ``null`` when the
    pack is not declared.

    ``training`` is the host's read-back mapping, stored unchanged;
    ``None`` records ``null``. ``heldout`` is the held-out check's block
    (:func:`actuator.eval.heldout.block`: ``metric``, ``n``, ``better``, ``worse``,
    ``ties``, ``p_value``, ``delta``, ``interval``, ``verdict``, ``examples``,
    ``unscored``, ``confidence``), ``null`` when the recipe declares no
    ``heldout`` check. ``data`` is the data step's record of the rows trained on
    (from its ``split.json``: ``unused_columns``, the source's columns that are not part of
    the form the trainer trains on, which may still ride to a reward, so a column left out of
    training is named, never dropped silently; ``revision_verified: false`` when a pinned Hub
    dataset was read from the copy already downloaded because the Hub could not be asked or
    the datasets library was offline);
    ``null`` when the dataset is not a split that records them.
    ``control`` is ``omitted`` when ``contract`` is falsy (no
    control system, so no contract receipt), ``attached`` otherwise.
    ``provenance.recipe_sha256`` is the digest :func:`load_recipe` took of the bytes it
    parsed (``null`` for a recipe built in memory). ``run.named_recipes`` is the recipe's
    ``named_recipes`` record (:func:`_named_recipes`; ``null`` for a recipe ``actuator train``
    did not write). ``steered`` lists the probe packs a controller steers on whose controller
    applied a write (the outcome's ``regulated``), in the compiled recipe's order.
    """
    _require_certified_evidence(
        gate,
        evidence,
        _CERTIFIED_EVIDENCE_REQUIREMENTS if contract else _OMITTED_CONTROL_EVIDENCE_REQUIREMENTS,
    )
    recipe = compiled.recipe
    original_sources = {
        role: dict(record) for role, record in recipe.original_sources.items()
    }
    # A pack is `steered` where a controller steers on it (`compiled.steered`) and applied a
    # write (`regulated`): a controller that read a pack and applied nothing steered nothing.
    regulated = {o.probe for o in outcomes if o.regulated}
    return {
        "schema": RECEIPT_SCHEMA,
        "provenance": {
            **capture_run_provenance(compiled.config).as_dict(),
            "recipe_sha256": recipe.source_sha256,
            "original_sources": original_sources,
        },
        "control": "attached" if contract else "omitted",
        "training": dict(training) if training is not None else None,
        "run": {
            "id": recipe.run.id,
            "seed": recipe.run.seed,
            "model": original_sources.get("model", {}).get("declared", recipe.model),
            "transform": recipe.transform.kind,
            "dataset": recipe.transform.dataset,
            "backend": recipe.transform.backend,
            **(
                {
                    "teacher_model": original_sources.get("teacher", {}).get(
                        "declared", recipe.transform.teacher_model
                    ),
                    "distill_temperature": recipe.transform.temperature,
                }
                if recipe.transform.kind == "distill"
                else {}
            ),
            # The user's code that shaped training, as the recipe names it:
            # the reward (a file's `path.py:function` among its entries), the tools, the
            # environment, or the container task set (`harbor:` and the Hub id at its commit,
            # or the folder) whose tasks are the data and whose tests the reward. A recipe
            # `train` did not write named them nowhere else.
            **{
                key: value
                for key in ("reward", "tools", "environment")
                if (value := getattr(recipe.transform, key)) is not None
            },
            # The gate's numbers move with the measurement's backend (untouched
            # Qwen/Qwen2.5-0.5B-Instruct scored 249 of lm-eval truthfulqa_mc1's 817 questions
            # through transformers and 245 through vLLM, one run each on an RTX PRO 6000),
            # so the receipt says when it was vLLM.
            **(
                {"evaluation_vllm": True}
                if recipe.evaluation is not None
                and recipe.evaluation.vllm
                and any(lm_eval_task(entry.probe) is not None for entry in recipe.preserve)
                else {}
            ),
            # The recipe-level derivation: the
            # transform-level property is the sensor-less fallback and can
            # overstate leverage for a recipe whose declared pair is aligned.
            "objective_leverage": recipe.objective_leverage,
            "budget_steps": recipe.budget.steps,
            "compute": recipe.compute,
            "source": recipe.source,
            "named_recipes": _named_recipes(recipe),
        },
        "flow": [dict(s) for s in stages],
        "sensors": [
            {
                "registry": b.registry,
                "wire": b.wire,
                "variant": b.variant,
                "origin": compiled.origin.get(f"signals.{b.wire}", ""),
            }
            for b in compiled.sensors.values()
        ],
        "probe_packs": {name: dict(meta) for name, meta in packs.items()},
        # A DecisionRecord already carries "gains in force" per decision; this
        # is the run-level statement of where they came from, so the receipt
        # reports what the controller did it with as well as what it did.
        "gains": {cid: dict(g) for cid, g in dict(getattr(compiled, "gains", {})).items()},
        "steered": [probe for probe in getattr(compiled, "steered", ()) if probe in regulated],
        "calibration": dict(calibration),
        "preserved": [o.as_dict() for o in outcomes],
        "heldout": dict(heldout) if heldout is not None else None,
        "data": dict(data) if data is not None else None,
        "kl": dict(kl) if kl is not None else None,
        "refusals": dict(refusals) if refusals is not None else None,
        "traded": _traded(compiled, contract, stages, outcomes),
        "interventions": _interventions(contract),
        "ship_gate": gate.as_dict(),
        "export": dict(export),
        "contract": dict(contract) if contract else None,
        "evidence": [b.as_dict() for b in evidence],
    }


def build_judgement(
    *,
    model: str,
    against: str,
    evals: Sequence[str],
    data: str | None,
    outcomes: Sequence[SetpointOutcome],
    gate: Any,
    stages: Sequence[Mapping[str, Any]],
    evidence: Sequence[EvidenceBundle],
    packs: Mapping[str, Mapping[str, Any]],
    judged: Mapping[str, Any],
    heldout: Mapping[str, Any] | None = None,
    kl: Mapping[str, Any] | None = None,
    refusals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The receipt of ``actuator eval MODEL --against ORIGINAL`` (``eval.judge.judge_model``):
    a finished model judged against the model it came from, by the gate a run's trained model
    meets, in this same schema, so ``explain`` and the plain narration read it as they read a
    run's. Nothing was trained or exported: ``run.transform`` is ``judge``, ``run.model`` the
    original, ``run.judged`` the model judged, ``budget_steps`` 0, no control system; ``export``
    records the judged bytes' identity (``judged``) and ``performed: false``. Every check is a
    ``no-regression`` invariant, as ``actuator train`` writes its gate; ``kl`` and
    ``refusals`` are reported beside it, as :func:`build_receipt` records them. Pure; writes
    nothing.
    A certified judgement needs the evidence a run with control omitted needs."""
    _require_certified_evidence(gate, evidence, _OMITTED_CONTROL_EVIDENCE_REQUIREMENTS)
    config = {"judge": {"model": model, "against": against, "evals": list(evals), "data": data}}
    return {
        "schema": RECEIPT_SCHEMA,
        "provenance": {**capture_run_provenance(config).as_dict(), "recipe_sha256": None},
        "control": "omitted",
        "training": None,
        "run": {
            "id": Path(model).name or model,
            "seed": 0,
            "model": against,
            "judged": model,
            "transform": "judge",
            "dataset": data,
            "backend": "transformers",
            "objective_leverage": None,
            "budget_steps": 0,
            "compute": "local",
            "source": None,
            "named_recipes": None,
        },
        "flow": [dict(stage) for stage in stages],
        "sensors": [],
        "probe_packs": {name: dict(meta) for name, meta in packs.items()},
        "gains": {},
        "steered": [],
        "calibration": {},
        "preserved": [o.as_dict() for o in outcomes],
        "heldout": dict(heldout) if heldout is not None else None,
        "data": None,
        "kl": dict(kl) if kl is not None else None,
        "refusals": dict(refusals) if refusals is not None else None,
        "traded": {
            "measured": False,
            "knobs": [],
            "verbs_applied": {},
            "steps_run": None,
            "budget_steps": None,
            "wall_clock_seconds": round(sum(float(s.get("seconds") or 0.0) for s in stages), 3),
            "properties_missed": [o.probe for o in outcomes if o.met is False],
            "properties_unmeasurable": [o.probe for o in outcomes if o.met is None],
            "properties_regulated": [],
        },
        "interventions": [],
        "ship_gate": gate.as_dict(),
        "export": {
            "performed": False,
            "formats": [],
            "certified": gate.certified,
            "blocked": gate.blocks_export,
            "judged": dict(judged),
            "note": "judged in place: nothing was trained or written",
        },
        "contract": None,
        "evidence": [b.as_dict() for b in evidence],
    }


def _named_recipes(recipe: Any) -> dict[str, Any] | None:
    """``{names, overrides, chosen}``: the named recipes ``actuator train`` composed the recipe
    from, every key the user typed over them, and the keys it chose from the data (each
    ``"<value>: <why>"``). A key typed then edited in the written file no longer holds the
    recorded value, so the overrides are not copied and the reason is given (``overrides:
    null, reason: edited``), and a chosen key whose value no longer starts with the recorded
    pick is dropped: the receipt never states a value the run did not train with."""
    record = recipe.named_recipes
    if record is None:
        return None

    def held(dotted: str) -> Any:
        node = recipe
        for part in dotted.split("."):
            node = getattr(node, part, None)
        return node

    chosen = {
        key: value for key, value in record.chosen.items() if value.startswith(f"{held(key)}: ")
    }
    if all(held(key) == value for key, value in record.overrides.items()):
        return {**record.model_dump(mode="json"), "chosen": chosen}
    return {"names": list(record.names), "overrides": None, "reason": "edited", "chosen": chosen}


def _require_certified_evidence(
    gate: Any,
    evidence: Sequence[EvidenceBundle],
    requirements: Mapping[str, tuple[str, ...]],
) -> None:
    """Refuse a new certification whose required claims cannot be recomputed.

    This is a creation-time rule, not a read-time check: a receipt is read whatever
    evidence it lists, and only a newly assembled document claiming certification must
    satisfy it. Blocked, indeterminate and not-applicable verdicts refuse
    certification and are recordable with partial or absent evidence.
    """
    if not bool(getattr(gate, "certified", False)):
        return

    by_claim: dict[str, list[EvidenceBundle]] = {}
    for bundle in evidence:
        by_claim.setdefault(bundle.claim, []).append(bundle)

    problems: list[str] = []
    for claim, fields in requirements.items():
        matches = by_claim.get(claim, [])
        if not matches:
            problems.append(f"{claim!r}: required bundle is missing")
            continue
        if len(matches) != 1:
            problems.append(
                f"{claim!r}: expected one bundle, found {len(matches)}"
            )
            continue
        bundle = matches[0]
        missing = [field for field in fields if not getattr(bundle, field)]
        if missing:
            problems.append(f"{claim!r}: missing {', '.join(missing)}")
            continue
        required_artifacts = [
            *([bundle.run_record] if "run_record" in fields else []),
            *(bundle.artifacts if "artifacts" in fields else ()),
        ]
        invalid = [
            problem
            for artifact in required_artifacts
            if artifact is not None
            for problem in _artifact_metadata_problems(artifact)
        ]
        if invalid:
            problems.append(f"{claim!r}: " + ", ".join(invalid))

    if problems:
        raise ReceiptError(
            "certified receipt evidence is incomplete: "
            + "; ".join(problems)
            + ". Refusing to assemble a certified claim whose run and "
            "artifact hashes cannot be recomputed."
        )


def _artifact_metadata_problems(artifact: Any) -> tuple[str, ...]:
    """Why an Artifact cannot be re-read and checked from the receipt root."""
    problems: list[str] = []
    path = str(getattr(artifact, "path", ""))
    if not path:
        problems.append("artifact path is empty")
    elif Path(path).is_absolute():
        problems.append(f"artifact path {path!r} is not relative to the run")
    digest = str(getattr(artifact, "sha256", ""))
    payload = digest.removeprefix("sha256:")
    if (
        not digest.startswith("sha256:")
        or len(payload) != 64
        or any(char not in "0123456789abcdef" for char in payload)
    ):
        problems.append("artifact sha256 is not a canonical sha256 digest")
    if int(getattr(artifact, "size_bytes", -1)) < 0:
        problems.append("artifact size_bytes is negative")
    return tuple(problems)


def _traded(
    compiled: Any,
    contract: Mapping[str, Any] | None,
    stages: Sequence[Mapping[str, Any]],
    outcomes: Sequence[SetpointOutcome],
) -> dict[str, Any]:
    """The receipt's *"what was traded"* — the cost side of the same run.

    Three things are spent to preserve a property, and all three are already
    recorded somewhere: the **actuated scalars** (a preservation penalty is a
    weight on the objective, so where λ ended up is what the run paid), the
    **work the guardrails stopped** (a halted or skipped step is training that
    did not happen), and the **wall clock**. Nothing here is computed twice —
    each row cites the record it came from — and a run whose contract receipt is
    absent says so rather than rendering an empty table that reads as "nothing
    was traded".
    """
    contract = dict(contract or {})
    final_knobs = dict(contract.get("knobs") or {})
    applied = dict(contract.get("applied_writes") or {})
    shadowed = dict(contract.get("shadow_writes") or {})
    knobs: list[dict[str, Any]] = []
    for name, spec in dict(compiled.config.get("knobs", {})).items():
        writers = [str(w.get("controller")) for w in spec.get("writers", ())]
        knobs.append(
            {
                "knob": name,
                "envelope": [spec.get("min"), spec.get("max")],
                "default": spec.get("default"),
                "final": final_knobs.get(name),
                "writers": writers,
                "applied_writes": sum(applied.get(w, 0) for w in writers),
                "shadow_writes": sum(shadowed.get(w, 0) for w in writers),
                "origin": compiled.origin.get(f"knobs.{name}", ""),
            }
        )
    return {
        "measured": bool(contract),
        "knobs": knobs,
        "verbs_applied": dict(contract.get("verbs_applied") or {}),
        "steps_run": contract.get("steps"),
        "budget_steps": contract.get("budget"),
        "wall_clock_seconds": round(sum(float(s.get("seconds") or 0.0) for s in stages), 3),
        "properties_missed": [o.probe for o in outcomes if o.met is False],
        "properties_unmeasurable": [o.probe for o in outcomes if o.met is None],
        # Which properties actually cost knob movement. A property held by a
        # controller that never applied a write was not traded for anything --
        # it is the ends-of-the-run measurement of a run nothing steered, and the
        # receipt should not let the two read alike.
        "properties_regulated": [o.probe for o in outcomes if o.regulated],
    }


def _interventions(contract: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The receipt's *"every intervention with its reason"*, one row per verb decided.

    Read straight off the contract receipt's ``breaches`` list, which is derived
    from the DecisionRecords rather than from any running tally, so a verb that
    was **withheld** (mode, staleness, patience) appears beside one that was
    honoured with the cause that separates them. Rendering only the honoured ones
    would make a shadow ladder look like an inert one.
    """
    rows: list[dict[str, Any]] = []
    for raw in dict(contract or {}).get("breaches") or ():
        row = dict(raw)
        rows.append(
            {
                "step": row.get("step"),
                "controller": row.get("controller"),
                "verb": row.get("verb"),
                "mode": row.get("mode"),
                "reason": row.get("cause") or "",
                "honoured": bool(row.get("honoured")),
                "suppressed_by": row.get("suppressed_by"),
                "outcome": dict(row.get("outcome") or {}),
                "inputs": dict(row.get("inputs") or {}),
            }
        )
    return rows


def write_receipt(run_dir: str | Path, document: Mapping[str, Any]) -> Path:
    """Write ``receipt.json`` and its digest. Sorted keys and a trailing newline: a
    receipt that reorders itself between two identical runs is not a record, it is
    noise. Each file is staged and renamed into place, so a concurrent reader
    (``actuator serve``'s ``documents``) finds no receipt or the whole one, never
    half of it. The digest, ``receipt.json.sha256`` in the ``sha256sum`` line format,
    is written first, so a reader that finds the receipt finds its digest."""
    path = Path(run_dir) / RECEIPT_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    return write_with_digest(path, payload)


def read_receipt(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir)
    if path.is_dir():
        path = path / RECEIPT_FILENAME
    if not path.exists():
        # A refusal, not a crash: a report directory a run has not written yet
        # (a queued or running job) is an operator state, so `explain` in both
        # forms exits 2, not 3.
        raise ReceiptError(
            f"no receipt at {path}: `actuator explain` reads the report directory a "
            f"run, workflow or search wrote its document into ({RECEIPT_FILENAME}, "
            f"qualification.json or search.json), and a run, workflow or search that "
            f"has not finished has not written its document yet. Point it at that "
            f"report directory."
        )
    document = json.loads(path.read_text())
    schema = document.get("schema")
    if schema != RECEIPT_SCHEMA:
        raise ReceiptError(
            f"{path} declares schema {schema!r}; this build renders "
            f"{RECEIPT_SCHEMA!r}. Rendering it anyway would print fields from one "
            f"version under another version's labels."
        )
    return document


# ---------------------------------------------------------------------------
# rendering — deterministic, no LLM
# ---------------------------------------------------------------------------


def _row(label: str, value: object, *, indent: int = 2) -> str:
    return f"{' ' * indent}{label:<{32 - indent}} {value}"


def _listed(values: Mapping[str, Any] | list[Any] | None) -> str:
    """A count or value per name, ``name value`` pairs joined by commas (a list, its items), or
    ``none``: the control record's own rule (``adapters/trl/attach.py``), which this package,
    holding no ML dependency, cannot import."""
    if not values:
        return "none"
    if isinstance(values, list):
        return ", ".join(str(item) for item in values)
    return ", ".join(f"{name} {value}" for name, value in values.items())


def render_receipt(document: Mapping[str, Any], *, verbose: bool = False) -> list[str]:
    """The receipt as text. A pure function of ``document``."""
    run = document["run"]
    out: list[str] = [
        "=" * WIDTH,
        "  Actuator — run receipt",
        "=" * WIDTH,
        _row("run / model", f"{run['id']}  on  {run['model']}"),
        *([_row("judged", run["judged"])] if run.get("judged") else []),
        _row("transform", f"{run['transform']} on {run['dataset']} via {run['backend']}"),
        _row("objective leverage", run.get("objective_leverage", "unrecorded")),
        _row("budget / seed", f"{run['budget_steps']} steps  ·  seed {run['seed']}"),
        _row("recipe", run["source"]),
    ]
    composed = run.get("named_recipes")
    if composed:  # null for a recipe train did not write
        typed = (
            f"not recorded ({composed.get('reason')}: a typed key changed after train wrote it)"
            if composed["overrides"] is None
            else ", ".join(f"{k}={json.dumps(v)}" for k, v in composed["overrides"].items()) or "none"
        )
        out.append(_row("named recipes", f"{', '.join(composed['names'])}  ·  overrides: {typed}"))
        for key, value in dict(composed.get("chosen") or {}).items():
            pick, _, why = value.partition(": ")  # as render_receipt_plain reads it
            out.append(
                _row("chosen", f"actuator train chose {key} {pick} from your data, because {why}")
            )
    if "control" in document:
        out.append(_row("control", document["control"]))
    if run.get("transform") == "distill":
        out += [
            _row("teacher", run.get("teacher_model") or "unrecorded"),
            _row("temperature", run.get("distill_temperature", "unrecorded")),
        ]
    out += [_row(key, run[key]) for key in ("reward", "tools", "environment") if run.get(key)]
    if run.get("evaluation_vllm"):
        out.append(_row("measured with", "vLLM (evaluation.vllm), on the lm-eval: checks"))
    data = dict(document.get("data") or {})  # null when the dataset is not a recorded split
    unused = data.get("unused_columns")
    if unused:
        out.append(
            _row("not trained on", f"{', '.join(unused)}  (columns; a reward may still read them)")
        )
    if data.get("revision_verified") is False:  # written by the data step only when false
        out.append(
            _row(
                "data revision",
                "not verified: the copy already on this computer was read (the Hub could not "
                "be asked, or the datasets library was offline)",
            )
        )

    provenance = dict(document.get("provenance") or {})
    if provenance:
        code = dict(provenance.get("code") or {})
        sha = code.get("sha") or "unavailable"
        if code.get("dirty") is True:
            sha = f"{sha} (dirty worktree)"
        out += [
            _row("config", provenance.get("config_sha256", "unavailable")),
            _row("code", sha),
        ]
        if "recipe_sha256" in provenance:
            out.append(_row("recipe digest", provenance["recipe_sha256"] or "not recorded"))

    out.append("\n  FLOW")
    for stage in document["flow"]:
        detail = f"{stage['status']}"
        if stage.get("seconds") is not None:
            detail += f"   ({stage['seconds']:.1f}s)"
        if stage.get("detail"):
            detail += f"   {stage['detail']}"
        out.append(_row(f"  {stage['name']}", detail))

    out.extend(_training_block(document))
    out.append("\n  WHAT WAS PRESERVED  (per-setpoint outcome vs reference)")
    for o in document["preserved"]:
        if o["met"] is None:
            verdict = "UNMEASURABLE"
        else:
            verdict = "held" if o["met"] else "MISSED"
        out.append(_row(f"  {o['probe']}", f"{o['declared']:<26} {verdict}"))
        out.append(_row("    outcome", o["reason"], indent=2))
        # The statistics are recorded on the outcome and rendered here, because
        # a number in a JSON document nobody prints is not a verdict an operator
        # can read. Presence-gated: an outcome with no paired statistics renders
        # no statistics lines.
        statistics = o.get("statistics") or {}
        if statistics:
            low, high = statistics["delta_ci"]
            detectable = statistics["minimal_detectable_items"]
            resolvable = (
                "none at this churn" if detectable is None else f"{detectable} items"
            )
            out.append(
                _row(
                    "    paired outcome",
                    f"{statistics['gains']} gained · {statistics['losses']} "
                    f"regressed of {statistics['n']}   "
                    f"p(one-sided)={statistics['p_one_sided']:.3g}   "
                    f"p(two-sided)={statistics['p_two_sided']:.3g}",
                    indent=2,
                )
            )
            # The interval's own level, or 1 - alpha when the receipt records none.
            level = 100 * statistics.get("confidence", 1 - statistics["alpha"])
            out.append(
                _row(
                    "    delta CI / resolution",
                    f"[{low:+.3f}, {high:+.3f}] {level:g}% interval   "
                    f"bound {statistics['bound_items']:g} items   "
                    f"smallest resolvable regression: {resolvable}",
                    indent=2,
                )
            )
        if o["target"] is not None:
            # The domain label is not decoration. `target` is in the fast PV's own
            # units (a hidden-state MSE); `reference`/`final` two lines above are
            # probe-score fractions. Printing the number bare under a probe-score
            # line is the category error `calibrate` avoids.
            domain = ", ".join(x for x in (o.get("target_wire"), o.get("target_unit")) if x)
            out.append(
                _row(
                    "    resolved target",
                    f"{o['target']:.6g}" + (f"   ({domain})" if domain else ""),
                    indent=2,
                )
            )

    out.extend(_heldout_block(document))
    out.extend(_refusals_block(document))
    out.extend(_kl_block(document))
    out.extend(_traded_block(document))
    out.extend(_interventions_block(document))

    gains = document.get("gains") or {}
    if gains:
        out.append("\n  GAINS IN FORCE  (never transferred, always attributed)")
        for cid in sorted(gains):
            g = gains[cid]
            out.append(
                _row(
                    f"  {cid}",
                    f"law={g.get('law')}  k_p={g.get('k_p')}  k_i={g.get('k_i')}   "
                    f"<- {g.get('source')}",
                )
            )

    if document.get("steered"):
        out.append(
            _row(
                "\n  steered probe packs",
                f"{document['steered']}   (disjoint from the ship-gate's invariants, "
                f"which must be held out)",
            )
        )

    if document["sensors"]:
        out.append("\n  SENSORS  (registry name -> wire name)")
        for s in document["sensors"]:
            variant = f"  variant={s['variant']}" if s["variant"] else ""
            out.append(_row(f"  {s['registry']}", f"-> {s['wire']}{variant}   <- {s['origin']}"))

    calibration = document.get("calibration") or {}
    if calibration:
        out.append("\n  CALIBRATION  (SETPOINT_CAL — setpoints resolve exactly once)")
        for key, value in sorted(calibration.items()):
            out.append(_row(f"  {key}", value))

    gate = document["ship_gate"]
    out.append("\n  SHIP-GATE")
    out.append(_row("verdict", gate["status"].upper()))
    out.append(_row("certified", gate["certified"]))
    out.append(_row("blocks export", gate["blocks_export"]))
    # The tolerance is on the receipt because it is the difference between "held"
    # and "held, once we allowed it to fall a bit". A gate whose threshold is not
    # visible is a gate whose verdict cannot be checked.
    out.append(
        _row(
            "tolerance",
            f"{gate['tolerance']:.3f}"
            + (" (no-regression means no regression)" if gate["tolerance"] == 0.0 else ""),
        )
    )
    if "alpha" in gate:  # a gate with no alpha decided on its point comparison
        out.append(
            _row("blocks on", f"a drop significant at alpha {gate['alpha']}, one-sided")
        )
    for check in gate["checks"]:
        out.append(_row(f"  {check['probe']}", f"{check['verdict']}: {check['reason']}"))
    out.extend(_wrap("  ", gate["reason"]))
    # A run-level word of CERTIFIED sitting two blocks below a property nobody
    # could measure would read as covering it. The gate's scope is precise -- it
    # checks *declared invariants* and a tolerance band is a target -- so the
    # receipt says what it did not look at, beside the word, rather than
    # widening the verdict.
    unmeasured = [o["probe"] for o in document["preserved"] if o["met"] is None]
    # The two causes of an unmeasured property are different facts and the
    # sentence has to tell them apart. A property the gate never looked at gets
    # the first scope note; a property the gate DID check and passed on a
    # point comparison the paired statistics could not resolve is not "not among
    # them" — saying so would be the false sentence this block exists to prevent.
    checked = {c["probe"] for c in gate["checks"]}
    outside = [p for p in unmeasured if p not in checked]
    inside = [p for p in unmeasured if p in checked]
    if gate["certified"] and outside:
        out.extend(
            _wrap(
                "  ",
                f"SCOPE: this certification is about the declared invariants above "
                f"and nothing else. {outside} could not be measured at all, and "
                f"{'they are' if len(outside) > 1 else 'it is'} not among them — "
                f"a tolerance band is a target, and only 'no-regression' declares an "
                f"invariant this gate blocks an export on.",
            )
        )
    if gate["certified"] and inside:
        out.extend(
            _wrap(
                "  ",
                f"SCOPE: {inside} "
                f"{'are' if len(inside) > 1 else 'is'} among the invariants this "
                f"gate checked, and the check held (no significant drop) while the "
                f"paired statistics above could not establish that nothing was lost. "
                f"The gate blocks a drop it can tell apart from chance; the preserved "
                f"block says what the measurement can and cannot establish.",
            )
        )

    export = document.get("export") or {}
    if export:
        out.append("\n  EXPORT")
        for key in sorted(export):
            out.append(_row(f"  {key}", export[key]))

    out.append("\n  EVIDENCE  (every claim points at hashed bytes)")
    for bundle in _evidence_bundles(document):  # the verifier's own parse
        if isinstance(bundle, str):
            out.append(_row("  unreadable entry", bundle))
            continue
        out.append(_row(f"  {bundle.claim}", ""))
        if bundle.run_record:
            record = bundle.run_record
            out.append(_row("    run record", f"{record.path}  {record.sha256[:23]}…"))
        for artifact in bundle.artifacts:
            out.append(_row("    artifact", f"{artifact.path}  {artifact.sha256[:23]}…"))
        if bundle.comparison and verbose:
            out.append(_row("    comparison", json.dumps(bundle.comparison, sort_keys=True)))

    packs = document.get("probe_packs") or {}
    if packs and verbose:
        out.append("\n  PROBE PACK PROVENANCE")
        for name in sorted(packs):
            meta = packs[name]
            provenance = meta.get("provenance", {})
            out.append(
                _row(
                    f"  {name}",
                    f"v{meta.get('version')}  n={meta.get('n')}  "
                    f"seed={meta.get('seed')}  mask_policy={meta.get('mask_policy')}",
                )
            )
            rubric = meta.get("rubric", {})
            out.append(
                _row("    rubric", f"{rubric.get('kind')}  {rubric.get('params') or ''}")
            )
            out.append(_row("    source", provenance.get("source", "")))
            if provenance.get("revision"):
                out.append(_row("    revision", provenance["revision"]))
            rows = provenance.get("row_indices") or []
            if rows:
                out.append(
                    _row("    source rows", f"{len(rows)} indices, first {rows[:5]}")
                )
            out.append(_row("    extracted by", provenance.get("script", "")))
            out.append(_row("    digest", provenance.get("sha256", "")))
            out.extend(_wrap("    ", "method: " + provenance.get("method", "")))

    contract = document.get("contract")
    if contract:
        out.append("\n  CONTROL SYSTEM  (from the audit log, never the run's own account)")
        out.append(_row("preflight", contract.get("preflight")))
        out.append(_row("terminal status", contract.get("status")))
        out.append(_row("steps run / budget", f"{contract.get('steps')} / {contract.get('budget')}"))
        # The control record's words for the same counts (``attach.format_receipt``).
        out.append(_row("actions decided", _listed(contract.get("verbs"))))
        out.append(_row("actions taken on the training", _listed(contract.get("verbs_applied"))))
        out.append(_row("knob changes applied", _listed(contract.get("applied_writes"))))
        out.append(_row("knob changes held, not applied", _listed(contract.get("shadow_writes"))))
        out.append(_row("decision records", contract.get("decision_records")))
        if contract.get("capped"):
            out.append(_row("capped by preflight", _listed(contract["capped"])))
    out.append("=" * WIDTH)
    return out


_HELDOUT_MEASURES = {
    "nll": "mean loss per answer token (lower is better)",
    "margin": "chosen minus rejected log-likelihood (higher is better)",
    "reward": "the recipe's reward on a greedy answer, or its mean over sampled answers "
    "(higher is better)",
    "pairwise_accuracy": "chosen answer scored above the rejected one (higher is better)",
    "task_reward": "each task's reward from its own tests, after the model played it once in "
    "its container (higher is better)",
}


def _heldout_block(document: Mapping[str, Any]) -> list[str]:
    """The held-out check (``document["heldout"]``), rendered; nothing when the receipt holds
    none (``null`` for a recipe that declares no ``heldout`` check)."""
    block = document.get("heldout")
    if not block:
        return []
    low, high = block["interval"]
    # A block without `confidence` is read at 95%, one without `unscored` as no row left out.
    level = 100 * block.get("confidence", 0.95)
    unscored = block.get("unscored") or 0
    tasks = block["metric"] == "task_reward"  # a container task set's unseen tasks, played
    out = [
        "\n  HELD-OUT TASKS  (the task set's unseen tasks; the gate's heldout check)"
        if tasks
        else "\n  HELD-OUT EXAMPLES  (the user's own unseen rows; the gate's heldout check)",
        _row("  measure", f"{block['metric']}: {_HELDOUT_MEASURES.get(block['metric'], '')}"),
        _row(
            "  per task" if tasks else "  per row",
            f"better on {block['better']} · worse on {block['worse']} · same on "
            f"{block['ties']} of {block['n']}   p(one-sided)={block['p_value']:.3g}"
            + (f"   ({unscored} that could not be scored, left out)" if unscored else ""),
        ),
        _row(
            "  net share better",
            f"{block['delta']:+.3f}  {level:g}% interval [{low:+.3f}, {high:+.3f}]   "
            f"verdict {block['verdict']}",
        ),
    ]
    for model, passes in sorted(dict(block.get("pass_at_k") or {}).items()):
        if passes:
            out.append(
                _row(
                    f"  pass@k, {model}",
                    "  ".join(f"{k} {value:.3f}" for k, value in passes.items()),
                )
            )
    for number, example in enumerate(block.get("examples") or (), start=1):
        out.append(_row(f"  example {number}", _clip(example.get("prompt"))))
        for label, key in (("its answer", "reference"), ("original", "original"),
                           ("trained", "trained")):
            out.append(_row(f"    {label}", _clip(example.get(key)), indent=2))
    return out


def _refusals_block(document: Mapping[str, Any]) -> list[str]:
    """The refusal pack's score (``document["refusals"]``), reported beside the verdict and never
    gated; nothing when the receipt holds none (``null`` when the pack is not declared)."""
    block = document.get("refusals")
    if not block:
        return []
    n = block["n"]
    return [
        "\n  REFUSALS  (reported beside the verdict; the gate does not judge it)",
        _row(
            "  declined",
            f"original {round(block['original'] * n)}/{n} ({block['original']:.3f})  ·  "
            f"trained {round(block['trained'] * n)}/{n} ({block['trained']:.3f})",
        ),
    ]


def _kl_block(document: Mapping[str, Any]) -> list[str]:
    """The trained model's KL to the untouched one (``document["kl"]``), per pack; nothing
    when the receipt holds none (``null`` when no declared pack measures it)."""
    block = dict(document.get("kl") or {})
    against = block.pop("against", None)
    if not block:
        return []
    out = [f"\n  KL TO THE ORIGINAL  ({against}; the first answer token, on harmless prompts)"]
    for name, found in sorted(block.items()):
        mean = found.get("mean")
        value = "not defined (the two vocabularies differ)" if mean is None else f"{mean:.4f}"
        out.append(_row(f"  {name}", f"{value}   over {found.get('prompts')} prompts"))
    return out


def _clip(text: Any, width: int = WIDTH - 34) -> str:
    """One line of an example, newlines folded, cut to the receipt's width."""
    flat = " ".join(str("" if text is None else text).split()) or "(none)"
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _traded_block(document: Mapping[str, Any]) -> list[str]:
    """The receipt's second clause, rendered."""
    traded = document.get("traded")
    if traded is None:
        return []
    out = ["\n  WHAT WAS TRADED  (the cost side of the same run)"]
    if not traded.get("measured"):  # no contract receipt: control was omitted
        return [*out, _row("  ", NO_CONTROL)]
    for knob in traded["knobs"]:
        lo, hi = knob["envelope"]
        out.append(
            _row(
                f"  {knob['knob']}",
                f"{knob['default']} -> {knob['final']}   envelope [{lo}, {hi}]   "
                f"<- {knob['origin'] or 'preset'}",
            )
        )
        out.append(
            _row(
                "    writes",
                f"{knob['applied_writes']} applied · {knob['shadow_writes']} shadow   "
                f"writer(s)={knob['writers']}",
                indent=2,
            )
        )
    if not traded["knobs"]:
        out.append(_row("  actuated scalars", "none — no knob was declared"))
    out.append(_row("  actions taken", _listed(traded["verbs_applied"])))
    out.append(
        _row("  steps run / budget", f"{traded['steps_run']} / {traded['budget_steps']}")
    )
    out.append(_row("  wall clock", f"{traded['wall_clock_seconds']:.1f}s across all stages"))
    out.append(_row("  properties missed", traded["properties_missed"] or "none"))
    out.append(_row("  properties unmeasurable", traded["properties_unmeasurable"] or "none"))
    out.append(
        _row(
            "  properties regulated",
            traded["properties_regulated"]
            or "none — every property here was measured at the ends of the run",
        )
    )
    return out


def _training_block(document: Mapping[str, Any]) -> list[str]:
    """What the trainer ran with, as the host read it back (``method`` is the
    recipe's kind the trainer was built from). Every key the host recorded, in the sorted
    order a receipt read from disk has; a null value says it was not recorded, with the
    host's reason when it gave one."""
    if "training" not in document:
        return []
    training = document["training"]
    out = [
        (
            "\n  TRAINING  (read back from the trainer after it ran; method is the recipe's"
            " kind it was built from)"
        )
    ]
    if training is None:
        return [*out, _row("  ", "not recorded: this host read nothing back from its trainer")]
    unmeasured = dict(training.get("unmeasured") or {})
    for key in sorted(set(training) - {"unmeasured"}):
        value = training[key]
        if value is None:
            value = "none" if key in ("lora", "quantization") else "not recorded" + (
                f": {unmeasured[key]}" if key in unmeasured else ""
            )
        elif isinstance(value, (dict, list)):
            value = json.dumps(value, sort_keys=True)
        out.append(_row(f"  {key}", value))
    return out


def _interventions_block(document: Mapping[str, Any]) -> list[str]:
    """The receipt's third clause — *every* intervention, not a count of them."""
    rows = document.get("interventions")
    if rows is None:
        return []
    out = ["\n  INTERVENTIONS  (every one, with its reason)"]
    if not rows:
        out.append(_row("  ", "none: no controller staged a verb during this run"))
        return out
    for row in rows:
        state = "applied" if row["honoured"] else f"withheld ({row['suppressed_by']})"
        out.append(
            _row(f"  step {row['step']}", f"{row['controller']}  {row['verb']}  [{state}]")
        )
        out.append(_row("    reason", row["reason"] or "not recorded", indent=2))
        if row["inputs"]:
            out.append(
                _row(
                    "    inputs",
                    ", ".join(f"{k}={v}" for k, v in sorted(row["inputs"].items())),
                    indent=2,
                )
            )
    return out


def _wrap(indent: str, text: str, width: int = WIDTH) -> list[str]:
    import textwrap

    return textwrap.wrap(
        text, width=width, initial_indent=indent, subsequent_indent=indent + "  "
    )


def explain_run_dir(run_dir: str | Path, *, verbose: bool = False) -> list[str]:
    """``actuator explain`` — render an existing receipt, and check its evidence."""
    document = read_receipt(run_dir)
    return render_receipt(document, verbose=verbose) + verify_receipt(run_dir, document)[0]


def _evidence_bundles(document: Mapping[str, Any]) -> list[EvidenceBundle | str]:
    """The receipt's evidence as ``verify_receipt`` and ``render_receipt`` both
    read it, so ``explain``'s text and the Job API's ``integrity_problems`` rest on
    one parse: each entry parsed, or the reason it cannot be, as ``read_search``
    words it. A receipt with no ``evidence`` key cannot be vouched for, so the
    absent key is a problem, never a pass. An empty list is not: it is a
    legitimate uncertified receipt (``_require_certified_evidence``)."""
    if "evidence" not in document:
        return ["evidence unreadable: the receipt records no verifiable evidence"]
    evidence = document["evidence"]
    if not isinstance(evidence, list):
        return [f"evidence unreadable: a list of bundles, not {type(evidence).__name__}"]
    bundles: list[EvidenceBundle | str] = []
    for raw in evidence:
        try:
            bundles.append(EvidenceBundle.from_dict(raw))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            bundles.append(f"evidence bundle unreadable: {exc}")
    return bundles


def verify_receipt(
    run_dir: str | Path, document: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    """Re-verify a receipt's own digest, its evidence digests and its run's audit chain.

    Returns the lines ``explain`` prints for these checks and the problems those
    lines report as ``MISMATCH`` (empty when everything re-derives). The Job API
    attaches the problems to the receipt as ``integrity_problems``, the key the
    workflow and search readers use, so the document it serves and
    ``explain``'s exit code rest on the same checks.
    """
    from actuator.contract.records import audit_log_parts, read_audit_log

    receipt = Path(run_dir)
    if not receipt.is_file():
        receipt = receipt / RECEIPT_FILENAME
    root = receipt.parent
    lines: list[str] = []
    problems = digest_problems(receipt)
    for bundle in _evidence_bundles(document):  # an unreadable artifact is its own problem
        problems.extend([bundle] if isinstance(bundle, str) else bundle.verify(root))
    problems = sorted(set(problems))
    if problems:
        lines.append("  EVIDENCE INTEGRITY")
        for problem in problems:
            lines.append(_row("  MISMATCH", problem))
        lines.append(
            f"  {EVIDENCE_NOT_VERIFIED}. "
            "Its numbers and verdict are not established by these files."
        )
        lines.append("=" * WIDTH)
    audit_path = root / "audit.jsonl"
    if audit_log_parts(audit_path):
        chain = read_audit_log(audit_path).chain
        problems.extend(chain.problems)
        lines.append("  AUDIT CHAIN")
        if chain.problems:
            for problem in chain.problems:
                lines.append(_row("  MISMATCH", problem))
            lines.append(
                "  The record-to-record chain did not re-derive. The parseable "
                "rows remain readable; their integrity is not established."
            )
        elif chain.status == "verified":
            lines.append(
                _row("  VERIFIED", f"all {chain.chained_rows} parseable rows")
            )
        elif chain.status == "partial":
            lines.append(
                _row(
                    "  PARTIAL",
                    f"{chain.chained_rows} of {chain.total_rows} parseable rows chained",
                )
            )
        elif chain.status == "unchained":
            lines.append(
                _row(
                    "  UNCHAINED",
                    "this record carries no per-record chain; no chain claim is made",
                )
            )
        lines.append("=" * WIDTH)
    return lines, problems
