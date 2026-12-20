"""Receipt v1 — what was preserved, what it cost, and whether it may ship.

On export, the **receipt** renders what was preserved (per-setpoint outcome vs
reference), what was traded, any active control summary, and the gate results.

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
import math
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
    "bits_per_byte_from_nll",
    "build_judgement",
    "build_receipt",
    "compute_bits_per_byte",
    "heldout_outcome",
    "normalize_surgery_heal",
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

_INTEGRITY_AUDIT_STATUSES = frozenset(
    {"Checked", "VectorExposed", "AgentViolation", "NotApplicable"}
)
_INTEGRITY_AUDIT_VERDICTS = {
    "Checked": "No shortcuts found",
    "VectorExposed": "Some answers look suspicious",
    "AgentViolation": "Broke the rules",
    "NotApplicable": "Nothing to check",
}
"""The plain verdict of each audit status (``actuator.probes.integrity.audit_eval_trajectories``),
for a receipt whose audit carries no ``verdict`` of its own."""


def compute_bits_per_byte(total_nll_nats: float, total_utf8_bytes: int) -> float | None:
    """Convert total negative log-likelihood in nats over UTF-8 bytes into bits per byte.

    Tokenizer-invariant compression metric: ``(total_nll_nats / ln(2)) / total_utf8_bytes``.
    Returns ``None`` when ``total_utf8_bytes <= 0`` or either input is non-finite.
    """
    if isinstance(total_nll_nats, bool) or isinstance(total_utf8_bytes, bool):
        return None
    try:
        nll = float(total_nll_nats)
        n_bytes = int(total_utf8_bytes)
    except (TypeError, ValueError):
        return None
    if n_bytes <= 0 or not math.isfinite(nll):
        return None
    bpb = (nll / math.log(2.0)) / n_bytes
    return bpb if math.isfinite(bpb) else None


def bits_per_byte_from_nll(
    mean_nll_nats: float,
    token_count: int,
    utf8_bytes: int,
) -> float | None:
    """Compute bits per byte from mean per-token NLL (nats), token count, and UTF-8 byte count.

    Returns ``None`` when ``token_count <= 0``, ``utf8_bytes <= 0``, or ``mean_nll_nats`` is
    non-finite.
    """
    if (
        isinstance(mean_nll_nats, bool)
        or isinstance(token_count, bool)
        or isinstance(utf8_bytes, bool)
    ):
        return None
    try:
        mean_nll = float(mean_nll_nats)
        tokens = int(token_count)
        n_bytes = int(utf8_bytes)
    except (TypeError, ValueError):
        return None
    if tokens <= 0 or n_bytes <= 0 or not math.isfinite(mean_nll):
        return None
    return compute_bits_per_byte(mean_nll * tokens, n_bytes)


def _normalize_bits_per_byte(
    value: float | Mapping[str, Any] | None,
) -> float | dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        if not value:
            return None
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(item, bool):
                cleaned[str(key)] = item
            elif isinstance(item, (int, float)):
                num = float(item)
                if not math.isfinite(num):
                    raise ReceiptError(
                        f"bits_per_byte[{key!r}] must be finite, got {item!r}"
                    )
                cleaned[str(key)] = item if isinstance(item, int) else num
            else:
                cleaned[str(key)] = item
        return cleaned
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReceiptError(
            f"bits_per_byte must be a finite float or mapping, got {type(value).__name__}"
        )
    num = float(value)
    if not math.isfinite(num):
        return None
    return num


def _normalize_integrity_audit(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ReceiptError(
            f"integrity_audit must be a mapping, got {type(value).__name__}"
        )
    audit = dict(value)
    status = audit.get("status")
    if status is not None and status not in _INTEGRITY_AUDIT_STATUSES:
        raise ReceiptError(
            f"integrity_audit.status must be one of {sorted(_INTEGRITY_AUDIT_STATUSES)}, "
            f"got {status!r}"
        )
    for key in ("verdict", "source"):
        if audit.get(key) is not None and not isinstance(audit[key], str):
            raise ReceiptError(
                f"integrity_audit.{key} must be text, got {type(audit[key]).__name__}"
            )
    summary = audit.get("summary")
    if summary is not None and (
        isinstance(summary, (str, bytes))
        or not isinstance(summary, Sequence)
        or not all(isinstance(line, str) for line in summary)
    ):
        raise ReceiptError("integrity_audit.summary must be a list of lines of text")
    if summary is not None:
        audit["summary"] = list(summary)
    return audit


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
    per-item vectors rather than ``met = delta >= -tolerance`` alone. The keys are the
    shared verdict vocabulary from ``actuator.eval.stats.paired_verdict_statistics`` —
    ``n``, ``gains``, ``losses``, ``discordant``, ``p_one_sided``, ``p_two_sided``,
    ``delta_ci``, ``alpha`` — plus ``bound_items`` (the declared tolerance in items),
    ``minimal_detectable_items`` (what this instrument can distinguish from
    churn at the observed discordance) and ``confidence`` (``delta_ci``'s
    two-sided level, a range only: the claims are the exact test's).

    Nested under one key rather than flattened beside the entry's own keys: every
    reader of a ``preserved`` entry — the renderer here and ``audit/narrate.py`` —
    reads the entry's own keys, and the statistics are one block it can render or
    ignore.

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
        reason = f"{reason}; {_under_resolved_reason(probe, statistics)}"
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
    (:func:`outcome_for`): ``regressed`` and ``generation_warning`` map to False; ``held``
    maps to True when no row net got worse, and None ("cannot be told apart from chance")
    when more got worse than better without the drop being significant; ``indeterminate``
    maps to None."""
    met = {"held": True, "regressed": False, "generation_warning": False}.get(check.verdict)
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
    probe: str, statistics: Mapping[str, Any]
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


def _apply_combined_export_blocking(
    export_doc: dict[str, Any],
    *,
    perf_blocked: bool,
    behavior_blocked: bool,
    export_artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist ``export.blocked`` / ``export.status`` as the OR of ship-gate and behavioral blocking.

    Keeps ``ship_gate`` and ``behavioral_audit`` verdicts strictly separate while ensuring
    that any blocked artifact is marked ``kept`` (never ``performed: true``).
    """
    combined_blocked = bool(perf_blocked or behavior_blocked)
    export_doc["blocked"] = combined_blocked
    blocked_by: list[str] = []
    if perf_blocked:
        blocked_by.append("ship_gate")
    if behavior_blocked:
        blocked_by.append("behavioral_audit")

    if export_artifact is not None:
        art_path = export_artifact.get("path")
        art_digest = export_artifact.get("digest")
        if isinstance(art_path, str) and art_path and isinstance(art_digest, str) and art_digest:
            if combined_blocked:
                export_doc["performed"] = False
                export_doc["formats"] = []
                export_doc.pop("path", None)
                export_doc.pop("digest", None)
                export_doc["kept"] = {"path": art_path, "digest": art_digest}
            else:
                export_doc["performed"] = True
                export_doc["formats"] = list(export_artifact.get("formats") or [])
                export_doc["path"] = art_path
                export_doc["digest"] = art_digest
    elif combined_blocked and export_doc.get("performed"):
        art_path = export_doc.get("path")
        art_digest = export_doc.get("digest")
        if isinstance(art_path, str) and art_path and isinstance(art_digest, str) and art_digest:
            export_doc.setdefault("kept", {"path": art_path, "digest": art_digest})
        export_doc["performed"] = False
        export_doc["formats"] = []
        export_doc.pop("path", None)
        export_doc.pop("digest", None)

    if combined_blocked:
        export_doc["status"] = "blocked"
        export_doc["blocked_by"] = blocked_by
    else:
        export_doc.pop("blocked_by", None)
        export_doc.setdefault(
            "status", "exported" if export_doc.get("performed") else "not_exported"
        )
    return export_doc


def _behavioral_blocks_export(behavioral_audit: Mapping[str, Any] | None) -> bool:
    if not isinstance(behavioral_audit, Mapping):
        return False
    if behavioral_audit.get("blocks_export") is True:
        return True
    if bool(behavioral_audit.get("gate_behavior")):
        certified = bool(
            behavioral_audit.get("certified")
            if "certified" in behavioral_audit
            else behavioral_audit.get("passed")
        )
        return not certified
    return False


def _vocab_adapt_receipt_fields(
    *,
    vocab_adapt: Mapping[str, Any] | None,
    training: Mapping[str, Any] | None,
    heldout: Mapping[str, Any] | None,
    bpb_value: Any,
    gate: Any,
) -> dict[str, Any]:
    """Seal ``vocab_adapt``, ``primary_metric``, and ``truncated_rows_excluded_from_bpb`` when vocab changed."""
    resolved_va: dict[str, Any] | None = None
    if isinstance(vocab_adapt, Mapping):
        resolved_va = dict(vocab_adapt)
    elif isinstance(training, Mapping) and isinstance(training.get("vocab_adapt"), Mapping):
        resolved_va = dict(training["vocab_adapt"])

    gate_checks = getattr(gate, "checks", ()) or ()
    gate_primary_bpb = False
    gate_trunc: int | None = None
    for chk in gate_checks:
        stats = getattr(chk, "statistics", None)
        if isinstance(stats, Mapping):
            if stats.get("primary_metric") == "bits_per_byte":
                gate_primary_bpb = True
            if "truncated_rows_excluded_from_bpb" in stats and gate_trunc is None:
                gate_trunc = int(stats["truncated_rows_excluded_from_bpb"])

    heldout_bpb = isinstance(heldout, Mapping) and (
        heldout.get("primary_metric") == "bits_per_byte"
        or heldout.get("metric") == "bits_per_byte"
    )
    bpb_primary = isinstance(bpb_value, Mapping) and bpb_value.get("primary_metric") == "bits_per_byte"
    vocab_changed = bool(resolved_va is not None or heldout_bpb or bpb_primary or gate_primary_bpb)

    trunc_excluded: int | None = None
    if isinstance(heldout, Mapping) and "truncated_rows_excluded_from_bpb" in heldout:
        trunc_excluded = int(heldout["truncated_rows_excluded_from_bpb"])
    elif isinstance(bpb_value, Mapping) and "truncated_rows_excluded_from_bpb" in bpb_value:
        trunc_excluded = int(bpb_value["truncated_rows_excluded_from_bpb"])
    elif gate_trunc is not None:
        trunc_excluded = gate_trunc
    elif vocab_changed:
        trunc_excluded = 0

    sealed: dict[str, Any] = {}
    if resolved_va is not None:
        sealed["vocab_adapt"] = resolved_va
    if vocab_changed:
        sealed["primary_metric"] = "bits_per_byte"
    if trunc_excluded is not None:
        sealed["truncated_rows_excluded_from_bpb"] = trunc_excluded
    return sealed


def build_receipt(
    *,
    compiled: Any = None,
    outcomes: Sequence[SetpointOutcome],
    gate: Any,
    stages: Sequence[Mapping[str, Any]],
    contract: Mapping[str, Any] | None = None,
    evidence: Sequence[EvidenceBundle],
    packs: Mapping[str, Mapping[str, Any]] = (),
    calibration: Mapping[str, Any] | None = None,
    export: Mapping[str, Any],
    training: Mapping[str, Any] | None = None,
    heldout: Mapping[str, Any] | None = None,
    data: Mapping[str, Any] | None = None,
    kl: Mapping[str, Any] | None = None,
    refusals: Mapping[str, Any] | None = None,
    recipe: Any = None,
    config: Mapping[str, Any] | None = None,
    control_summary: Mapping[str, Any] | None = None,
    canary: Mapping[str, Any] | None = None,
    science_canary: Mapping[str, Any] | None = None,
    safety_audit: Mapping[str, Any] | None = None,
    behavioral_audit: Mapping[str, Any] | None = None,
    epistemic: Mapping[str, Any] | None = None,
    redteam: Mapping[str, Any] | None = None,
    surgery: Mapping[str, Any] | None = None,
    judge: Mapping[str, Any] | None = None,
    judged_precision: str | None = None,
    export_precision: str | None = None,
    judged_model_note: str | None = None,
    bits_per_byte: float | Mapping[str, Any] | None = None,
    integrity_audit: Mapping[str, Any] | None = None,
    pre_flight: Mapping[str, Any] | None = None,
    pipeline_steps: Sequence[Mapping[str, Any]] | None = None,
    harness_verdict: Mapping[str, Any] | None = None,
    split_digests: Mapping[str, str] | None = None,
    test_reads: int | None = None,
    acl_scope: str | None = None,
    artifact_kind: str | None = None,
    trained_reasoning: Mapping[str, Any] | None = None,
    vocab_adapt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the receipt document. Pure; writes nothing.

    ``trained_reasoning`` (``{"effort", "thinking"}``) is the reasoning setting the delivered
    adapter was trained at; when not given, a run that trains on an external agent harness
    records the setting its rollouts asked for
    (:func:`~actuator.harness.contracts.harness_training_reasoning_effort`).

    Accepts either a compiled recipe wrapper (``compiled``) or a recipe object
    directly (``recipe`` + optional ``config`` mapping). When neither
    ``contract`` nor ``control_summary`` is supplied, ``control`` is recorded as
    ``omitted`` cleanly with zero dependency on any control package. Optional
    ``canary`` (general-capability canary comparison) and ``judge`` (pairwise
    LLM-as-a-judge verdict) blocks are recorded when present, and ``pre_flight``, what the
    run's first step found (``pipeline.PRE_FLIGHT_FILE``: the environment check, the examples
    kept).
    """
    _require_certified_evidence(
        gate,
        evidence,
        _CERTIFIED_EVIDENCE_REQUIREMENTS if contract else _OMITTED_CONTROL_EVIDENCE_REQUIREMENTS,
    )
    resolved_recipe = recipe if recipe is not None else getattr(compiled, "recipe", None)
    if resolved_recipe is None:
        raise ReceiptError("build_receipt requires either compiled or recipe")
    resolved_config = dict(
        config
        if config is not None
        else (getattr(compiled, "config", None) or {"model": getattr(resolved_recipe, "model", "")})
    )
    original_sources = {
        role: dict(record)
        for role, record in (getattr(resolved_recipe, "original_sources", None) or {}).items()
    }
    regulated = {o.probe for o in outcomes if o.regulated}
    transform = resolved_recipe.transform
    evaluation = getattr(resolved_recipe, "evaluation", None)
    preserve = getattr(resolved_recipe, "preserve", ()) or ()
    sensors_map = getattr(compiled, "sensors", None) or {}
    origin_map = getattr(compiled, "origin", None) or {}
    control_state = (
        "attached"
        if contract
        else ("ml_native" if control_summary else "omitted")
    )
    export_doc = _apply_combined_export_blocking(
        dict(export),
        perf_blocked=bool(getattr(gate, "blocks_export", False)) or bool(export.get("blocked")),
        behavior_blocked=_behavioral_blocks_export(behavioral_audit),
    )
    bpb_value = _normalize_bits_per_byte(bits_per_byte)
    audit_value = _normalize_integrity_audit(integrity_audit)
    reasoning_block = _trained_reasoning_of(resolved_recipe, trained_reasoning)
    va_fields = _vocab_adapt_receipt_fields(
        vocab_adapt=vocab_adapt,
        training=training,
        heldout=heldout,
        bpb_value=bpb_value,
        gate=gate,
    )
    return {
        "schema": RECEIPT_SCHEMA,
        "provenance": {
            **capture_run_provenance(resolved_config).as_dict(),
            "recipe_sha256": getattr(resolved_recipe, "source_sha256", None),
            "original_sources": original_sources,
        },
        "control": control_state,
        **({"control_summary": dict(control_summary)} if control_summary is not None else {}),
        "training": dict(training) if training is not None else None,
        "run": {
            "id": resolved_recipe.run.id,
            "seed": resolved_recipe.run.seed,
            "model": original_sources.get("model", {}).get("declared", resolved_recipe.model),
            "transform": transform.kind,
            "dataset": transform.dataset,
            "backend": getattr(transform, "backend", "trl"),
            **(
                {
                    "teacher_model": original_sources.get("teacher", {}).get(
                        "declared", getattr(transform, "teacher_model", None)
                    ),
                    "distill_temperature": getattr(transform, "temperature", None),
                }
                if transform.kind == "distill"
                else {}
            ),
            **{
                key: value
                for key in ("reward", "tools", "environment")
                if (value := getattr(transform, key, None)) is not None
            },
            **(
                {"evaluation_vllm": True}
                if evaluation is not None
                and getattr(evaluation, "vllm", False)
                and any(lm_eval_task(entry.probe) is not None for entry in preserve)
                else {}
            ),
            "objective_leverage": getattr(resolved_recipe, "objective_leverage", None),
            "budget_steps": getattr(getattr(resolved_recipe, "budget", None), "steps", 0),
            "compute": getattr(resolved_recipe, "compute", "local"),
            "source": getattr(resolved_recipe, "source", None),
            "named_recipes": _named_recipes(resolved_recipe),
        },
        "flow": [dict(s) for s in stages],
        "sensors": [
            {
                "registry": b.registry,
                "wire": b.wire,
                "variant": b.variant,
                "origin": origin_map.get(f"signals.{b.wire}", ""),
            }
            for b in sensors_map.values()
        ],
        "probe_packs": {name: dict(meta) for name, meta in dict(packs).items()},
        "gains": {
            cid: dict(g) for cid, g in dict(getattr(compiled, "gains", {}) or {}).items()
        },
        "steered": [
            probe for probe in (getattr(compiled, "steered", ()) or ()) if probe in regulated
        ],
        "calibration": dict(calibration or {}),
        "preserved": [o.as_dict() for o in outcomes],
        "heldout": dict(heldout) if heldout is not None else None,
        "data": dict(data) if data is not None else None,
        "kl": dict(kl) if kl is not None else None,
        "refusals": dict(refusals) if refusals is not None else None,
        **({"canary": dict(canary)} if canary is not None else {}),
        **({"science_canary": dict(science_canary)} if science_canary is not None else {}),
        **({"safety_audit": dict(safety_audit)} if safety_audit is not None else {}),
        **({"behavioral_audit": dict(behavioral_audit)} if behavioral_audit is not None else {}),
        **({"epistemic": dict(epistemic)} if epistemic is not None else {}),
        **({"redteam": dict(redteam)} if redteam is not None else {}),
        **({"surgery": dict(surgery)} if surgery is not None else {}),
        **({"judge": dict(judge)} if judge is not None else {}),
        **({"judged_precision": judged_precision} if judged_precision is not None else {}),
        **({"export_precision": export_precision} if export_precision is not None else {}),
        **({"judged_model_note": judged_model_note} if judged_model_note is not None else {}),
        **({"bits_per_byte": bpb_value} if bpb_value is not None else {}),
        **va_fields,
        **({"integrity_audit": audit_value} if audit_value is not None else {}),
        **({"pre_flight": dict(pre_flight)} if pre_flight else {}),
        **(
            {
                "pipeline_steps": [
                    dict(step.to_dict()) if hasattr(step, "to_dict") else dict(step)
                    for step in pipeline_steps
                ]
            }
            if pipeline_steps is not None
            else {}
        ),
        **(
            {
                "harness_verdict": (
                    dict(harness_verdict.to_dict())
                    if hasattr(harness_verdict, "to_dict")
                    else dict(harness_verdict)
                )
            }
            if harness_verdict is not None
            else {}
        ),
        **(
            {"split_digests": {str(k): str(v) for k, v in split_digests.items()}}
            if split_digests is not None
            else {}
        ),
        **({"test_reads": int(test_reads)} if test_reads is not None else {}),
        **({"acl_scope": str(acl_scope)} if acl_scope is not None else {}),
        **({"artifact_kind": str(artifact_kind)} if artifact_kind is not None else {}),
        **({"trained_reasoning": reasoning_block} if reasoning_block is not None else {}),
        "traded": _traded(compiled, contract, stages, outcomes, config=resolved_config),
        "interventions": _interventions(contract),
        "ship_gate": gate.as_dict(),
        "export": export_doc,
        "contract": dict(contract) if contract else None,
        "evidence": [b.as_dict() for b in evidence],
    }


def _finite_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        val = float(value)
        if math.isfinite(val):
            return val
    return None


_HEAL_SIGNAL_KEYS = frozenset(
    {"pre_kl", "post_kl", "kl_reduction", "kl_reduction_pct", "passed_50pct", "steps"}
)


def normalize_surgery_heal(surgery_or_heal: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Normalize a surgery healing record into canonical keys for receipts and narration.

    Accepts either a ``surgery`` block (reading ``heal`` or ``healing``) or a raw
    healing dictionary directly, returning ``None`` when no healing ran. Guarantees the
    keys ``pre_kl``, ``post_kl``, ``kl_reduction_pct``, ``steps``, ``duration_seconds``,
    and ``passed_50pct`` alongside any extra metadata already present.
    """
    if not isinstance(surgery_or_heal, Mapping):
        return None
    raw: Any
    if any(k in surgery_or_heal for k in ("heal", "healing", "engine", "mode")):
        raw = surgery_or_heal.get("heal")
        if not isinstance(raw, Mapping):
            raw = surgery_or_heal.get("healing")
    else:
        raw = surgery_or_heal
    if not isinstance(raw, Mapping) or not (_HEAL_SIGNAL_KEYS & set(raw.keys())):
        return None

    pre_kl = _finite_number(raw.get("pre_kl"))
    post_kl = _finite_number(raw.get("post_kl"))
    red_pct = _finite_number(raw.get("kl_reduction_pct"))
    if red_pct is None:
        frac = _finite_number(raw.get("kl_reduction"))
        if frac is not None:
            red_pct = 100.0 * frac
        elif pre_kl is not None and post_kl is not None:
            red_pct = 100.0 * (pre_kl - post_kl) / pre_kl if pre_kl > 1e-12 else 0.0

    steps_raw = raw.get("steps")
    steps = int(steps_raw) if isinstance(steps_raw, int) and not isinstance(steps_raw, bool) else None

    duration = _finite_number(raw.get("duration_seconds"))
    if duration is None:
        duration = _finite_number(raw.get("elapsed_seconds"))

    passed_raw = raw.get("passed_50pct")
    if isinstance(passed_raw, bool):
        passed_50pct: bool | None = passed_raw
    elif pre_kl is not None and post_kl is not None:
        if post_kl > pre_kl:
            passed_50pct = False
        elif pre_kl <= 1e-12:
            passed_50pct = True
        else:
            passed_50pct = bool(red_pct is not None and red_pct >= 50.0)
    else:
        passed_50pct = None

    return {
        **dict(raw),
        "pre_kl": round(pre_kl, 6) if pre_kl is not None else None,
        "post_kl": round(post_kl, 6) if post_kl is not None else None,
        "kl_reduction_pct": round(red_pct, 2) if red_pct is not None else None,
        "steps": steps,
        "duration_seconds": round(duration, 3) if duration is not None else None,
        "passed_50pct": passed_50pct,
    }


def _trained_reasoning_of(
    recipe: Any, explicit: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The receipt's ``trained_reasoning``: ``explicit`` when given; else, for a recipe that
    trains on an external agent harness, the setting every training rollout asked for; else
    ``None`` (the key is left out)."""
    from actuator.harness.contracts import (
        harness_training_reasoning_effort,
        normalize_reasoning,
        reasoning_setting,
    )

    if explicit is not None:
        return normalize_reasoning(explicit)
    transform = getattr(recipe, "transform", None)
    harnessed = bool(getattr(transform, "harness", None) or getattr(transform, "harnesses", None))
    if getattr(transform, "kind", None) != "grpo" or not harnessed:
        return None
    return reasoning_setting(harness_training_reasoning_effort(recipe))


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
    export_artifact: Mapping[str, Any] | None = None,
    heldout: Mapping[str, Any] | None = None,
    kl: Mapping[str, Any] | None = None,
    refusals: Mapping[str, Any] | None = None,
    canary: Mapping[str, Any] | None = None,
    safety_audit: Mapping[str, Any] | None = None,
    behavioral_audit: Mapping[str, Any] | None = None,
    epistemic: Mapping[str, Any] | None = None,
    redteam: Mapping[str, Any] | None = None,
    surgery: Mapping[str, Any] | None = None,
    bits_per_byte: float | Mapping[str, Any] | None = None,
    integrity_audit: Mapping[str, Any] | None = None,
    vocab_adapt: Mapping[str, Any] | None = None,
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
    bpb_value = _normalize_bits_per_byte(bits_per_byte)
    audit_value = _normalize_integrity_audit(integrity_audit)
    va_fields = _vocab_adapt_receipt_fields(
        vocab_adapt=vocab_adapt,
        training=None,
        heldout=heldout,
        bpb_value=bpb_value,
        gate=gate,
    )
    config = {"judge": {"model": model, "against": against, "evals": list(evals), "data": data}}
    surgery_block: dict[str, Any] | None = None
    heal_block: dict[str, Any] | None = None
    if surgery is not None:
        surgery_block = dict(surgery)
        heal_block = normalize_surgery_heal(surgery_block)
        if heal_block is not None:
            surgery_block["heal"] = heal_block
    export_note = (
        "directional surgery with recovery LoRA healing, judged against the original"
        if heal_block is not None
        else (
            "directional surgery artifact, judged against the original"
            if surgery_block is not None
            else "judged in place: nothing was trained or written"
        )
    )
    perf_blocked = bool(getattr(gate, "blocks_export", False))
    behavior_blocked = _behavioral_blocks_export(behavioral_audit)
    export_block = _apply_combined_export_blocking(
        {
            "performed": False,
            "formats": [],
            "certified": gate.certified,
            "blocked": perf_blocked or behavior_blocked,
            "judged": dict(judged),
            "note": export_note,
        },
        perf_blocked=perf_blocked,
        behavior_blocked=behavior_blocked,
        export_artifact=export_artifact,
    )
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
        **({"canary": dict(canary)} if canary is not None else {}),
        **({"safety_audit": dict(safety_audit)} if safety_audit is not None else {}),
        **({"behavioral_audit": dict(behavioral_audit)} if behavioral_audit is not None else {}),
        **({"epistemic": dict(epistemic)} if epistemic is not None else {}),
        **({"redteam": dict(redteam)} if redteam is not None else {}),
        **({"surgery": surgery_block} if surgery_block is not None else {}),
        **({"bits_per_byte": bpb_value} if bpb_value is not None else {}),
        **va_fields,
        **({"integrity_audit": audit_value} if audit_value is not None else {}),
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
        "export": export_block,
        "contract": None,
        "evidence": [b.as_dict() for b in evidence],
    }


def _named_recipes(recipe: Any) -> dict[str, Any] | None:
    """``{names, overrides, chosen}`` for recipes composed from named presets."""
    record = getattr(recipe, "named_recipes", None)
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
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The receipt's *"what was traded"* — the cost side of the same run."""
    contract = dict(contract or {})
    final_knobs = dict(contract.get("knobs") or {})
    applied = dict(contract.get("applied_writes") or {})
    shadowed = dict(contract.get("shadow_writes") or {})
    cfg = dict(config if config is not None else (getattr(compiled, "config", None) or {}))
    origin_map = getattr(compiled, "origin", None) or {}
    knobs: list[dict[str, Any]] = []
    for name, spec in dict(cfg.get("knobs", {})).items():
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
                "origin": origin_map.get(f"knobs.{name}", ""),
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
    if document.get("acl_scope"):
        out.append(_row("acl scope", document["acl_scope"]))
    if document.get("artifact_kind"):
        out.append(_row("artifact kind", document["artifact_kind"]))
    if document.get("test_reads") is not None:
        out.append(_row("test reads", document["test_reads"]))
    split_digests = document.get("split_digests")
    if isinstance(split_digests, Mapping) and split_digests:
        digest_summary = "  ".join(
            f"{name}={str(val)[:12]}" for name, val in sorted(split_digests.items())
        )
        out.append(_row("split digests", digest_summary))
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
    out.extend(_bits_per_byte_block(document))
    out.extend(_vocab_adapt_block(document))
    out.extend(_pipeline_steps_block(document))
    out.extend(_harness_verdict_block(document))
    out.extend(_trained_reasoning_block(document))
    out.extend(_canary_block(document))
    out.extend(_science_canary_block(document))
    out.extend(_safety_audit_block(document))
    out.extend(_behavioral_audit_block(document))
    out.extend(_epistemic_block(document))
    out.extend(_redteam_block(document))
    out.extend(_surgery_block(document))
    out.extend(_judge_block(document))
    out.extend(_pre_flight_block(document))
    out.extend(_integrity_audit_block(document))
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
    if gate.get("verdict"):
        out.append(_row("summary", gate["verdict"]))
    out.append(_row("certified", gate["certified"]))
    if gate.get("canary_regressed"):
        out.append(_row("canary regressed", "YES (general skills dropped significantly)"))
    out.append(_row("blocks export", gate["blocks_export"]))
    if "strict_gate" in gate:
        out.append(_row("mode", "strict (--strict-gate)" if gate["strict_gate"] else "advisory"))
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
                    f"v{meta.get('version')}  n={meta.get('n')}  seed={meta.get('seed')}",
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
    "bits_per_byte": "bits per UTF-8 byte on unseen answers (lower is better; tokenizer-invariant)",
    "margin": "chosen minus rejected log-likelihood (higher is better)",
    "reward": "the recipe's reward on a greedy answer, or its mean over sampled answers "
    "(higher is better)",
    "pairwise_accuracy": "chosen answer scored above the rejected one (higher is better)",
    "task_reward": "each task's reward from its own tests, after the model played it once in "
    "its container (higher is better)",
    "mrr@10": "mean reciprocal rank of the relevant document in top-10 retrieval (higher is better)",
    "ndcg@10": "normalized discounted cumulative gain of top-10 reranked results (higher is better)",
    "similarity": "cosine similarity alignment with gold relevance labels (higher is better)",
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
    wilcoxon = block.get("wilcoxon")
    if wilcoxon:
        ci = block.get("bootstrap_ci")
        mean_delta = block.get("mean_delta")
        ci_text = f"  bootstrap CI [{ci[0]:+.4g}, {ci[1]:+.4g}]" if ci else ""
        delta_text = f"{mean_delta:+.4g}" if mean_delta is not None else "non-finite"
        out.append(
            _row(
                "  continuous delta",
                f"mean improvement {delta_text}{ci_text}   "
                f"Wilcoxon p(reg)={wilcoxon['p_regression']:.3g} "
                f"p(imp)={wilcoxon['p_improvement']:.3g}",
            )
        )
    sanity = block.get("generation_sanity")
    if sanity and sanity.get("n_examples"):
        status_label = "passed" if sanity.get("passed") else "WARNING"
        eos_b = sanity.get("eos_rate_base")
        eos_t = sanity.get("eos_rate_trained")
        eos_text = (
            f"EOS {100.0 * eos_b:.0f}% -> {100.0 * eos_t:.0f}%"
            if eos_b is not None and eos_t is not None
            else (f"EOS {100.0 * eos_t:.0f}%" if eos_t is not None else "EOS n/a")
        )
        out.append(
            _row(
                "  generation sanity",
                f"{status_label} ({sanity['n_examples']} examples; {eos_text}; "
                f"loops {sanity.get('loop_count_trained', 0)}; "
                f"empty {sanity.get('empty_count_trained', 0)})",
            )
        )
        for warning in sanity.get("warnings") or ():
            out.append(_row("    warning", warning, indent=2))
    judged_prec = block.get("judged_precision") or document.get("judged_precision")
    export_prec = block.get("export_precision") or document.get("export_precision")
    judged_note = block.get("judged_model_note") or document.get("judged_model_note")
    if judged_prec:
        prec_text = f"{judged_prec} (export: {export_prec})" if export_prec else str(judged_prec)
        out.append(_row("  judged precision", prec_text))
    if judged_note:
        out.extend(_wrap("    ", f"note: {judged_note}"))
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


def _bits_per_byte_block(document: Mapping[str, Any]) -> list[str]:
    """Optional tokenizer-invariant bits-per-byte compression summary."""
    block = document.get("bits_per_byte")
    if block is None:
        return []
    out = ["\n  COMPRESSION  (tokenizer-invariant bits per byte; lower is better)"]
    if isinstance(block, (int, float)) and not isinstance(block, bool):
        out.append(_row("  bits per byte", f"{float(block):.4f}"))
        return out
    if not isinstance(block, Mapping) or not block:
        return []
    base = block.get("base", block.get("original"))
    trained = block.get("trained")
    delta = block.get("delta")
    if isinstance(base, (int, float)) and isinstance(trained, (int, float)):
        diff = float(delta) if isinstance(delta, (int, float)) else float(trained) - float(base)
        out.append(
            _row(
                "  bits per byte",
                f"original {float(base):.4f} -> trained {float(trained):.4f} ({diff:+.4f})",
            )
        )
    elif isinstance(trained, (int, float)):
        out.append(_row("  bits per byte", f"trained {float(trained):.4f}"))
    else:
        pairs = ", ".join(
            f"{k}={float(v):.4f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k}={v}"
            for k, v in sorted(block.items())
        )
        out.append(_row("  bits per byte", pairs))
    trunc_excl = document.get("truncated_rows_excluded_from_bpb")
    if isinstance(trunc_excl, int) and trunc_excl > 0:
        out.append(_row("  truncated excluded", f"{trunc_excl} row(s) excluded from paired BPB"))
    return out


def _vocab_adapt_block(document: Mapping[str, Any]) -> list[str]:
    va = document.get("vocab_adapt")
    if not isinstance(va, Mapping) or not va:
        return []
    out = ["\n  VOCABULARY ADAPTATION"]
    orig_v = va.get("original_vocab_size")
    adapt_v = va.get("adapted_vocab_size")
    added = va.get("added_count")
    if orig_v is not None and adapt_v is not None:
        out.append(_row("  vocabulary", f"{orig_v} -> {adapt_v} (+{added or 0} tokens)"))
    saved = va.get("tokens_saved_pct")
    if isinstance(saved, (int, float)):
        out.append(_row("  tokens saved", f"{float(saved):.2f}%"))
    init_m = va.get("init_method")
    if init_m:
        out.append(_row("  embedding init", str(init_m)))
    if document.get("primary_metric"):
        out.append(_row("  primary metric", str(document["primary_metric"])))
    return out


def _pre_flight_block(document: Mapping[str, Any]) -> list[str]:
    """What the run's first step found: the environment check's verdict and summary, and how
    many training prompts were kept by how often the model solved them."""
    block = document.get("pre_flight")
    if not isinstance(block, Mapping) or not block:
        return []
    out = ["\n  BEFORE TRAINING  (the environment check and the examples kept)"]
    check = block.get("env_check")
    if isinstance(check, Mapping):
        out.append(_row("  environment", f"{check.get('environment')}: {check.get('verdict')}"))
        summary = check.get("summary")
        if isinstance(summary, Sequence) and not isinstance(summary, (str, bytes)):
            out.extend(f"    {line}" for line in summary[:6])
    kept = block.get("filter")
    if isinstance(kept, Mapping):
        low, high = kept.get("min_pass"), kept.get("max_pass")
        band = (
            f"solved {low:g} to {high:g} of the time"
            if isinstance(low, (int, float)) and isinstance(high, (int, float))
            else "solved sometimes but not always"
        )
        again = ", chosen before with the same settings" if kept.get("reused") else ""
        out.append(
            _row(
                "  examples kept",
                f"{kept.get('kept')} of {kept.get('of')} prompts, {band} "
                f"({kept.get('samples')} answers each by {kept.get('model')}{again})",
            )
        )
        out.append(
            _row(
                "  left out",
                f"never solved {kept.get('dropped_all_fail')}, always solved "
                f"{kept.get('dropped_all_pass')}, solved at another rate "
                f"{kept.get('dropped_out_of_band')}, not scored {kept.get('dropped_unscored')}",
            )
        )
    return out


def _integrity_audit_block(document: Mapping[str, Any]) -> list[str]:
    """Whether the trained model's answers gamed their checker
    (``actuator.probes.integrity.audit_eval_trajectories``): its verdict, which answers were
    read, and its summary lines."""
    block = document.get("integrity_audit")
    if not isinstance(block, Mapping) or not block:
        return []
    verdict = block.get("verdict") or _INTEGRITY_AUDIT_VERDICTS.get(
        str(block.get("status")), "not recorded"
    )
    checked = block.get("checked_episodes")
    source = str(block.get("source") or "answers")
    if checked == 1 and source.endswith("s"):
        source = source[:-1]
    read = f" ({checked} {source} read)" if isinstance(checked, int) else ""
    out = [
        "\n  SHORTCUT CHECK  (did the trained model's answers game their checker?)",
        _row("  result", f"{verdict}{read}"),
    ]
    summary = block.get("summary")
    if isinstance(summary, Sequence) and not isinstance(summary, (str, bytes)):
        for line in summary[:6]:
            out.append(f"    {line}")
    return out


def _pipeline_steps_block(document: Mapping[str, Any]) -> list[str]:
    """Optional multi-step pipeline summary, when recorded on the receipt."""
    steps = document.get("pipeline_steps")
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)) or not steps:
        return []
    out = ["\n  PIPELINE STEPS  (multi-step run summary)"]
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        step_id = str(step.get("step_id") or step.get("id") or "step")
        kind = str(step.get("kind") or "")
        status = str(step.get("status") or "")
        elapsed = step.get("elapsed_s")
        elapsed_text = f"  ({float(elapsed):.1f}s)" if isinstance(elapsed, (int, float)) else ""
        art_kind = step.get("artifact_kind")
        art_text = f"  -> {art_kind}" if art_kind else ""
        detail = f"{kind}  {status}{elapsed_text}{art_text}".strip()
        out.append(_row(f"  {step_id}", detail))
        if step.get("artifact_path"):
            out.append(_row("    artifact", str(step["artifact_path"]), indent=2))
        if step.get("error"):
            out.append(_row("    error", str(step["error"]), indent=2))
    return out


def _harness_verdict_block(document: Mapping[str, Any]) -> list[str]:
    """Optional paired harness evaluation verdict block, when recorded on the receipt."""
    hv = document.get("harness_verdict")
    if not isinstance(hv, Mapping) or not hv:
        return []
    k_attempts = int(hv.get("k_attempts", 1))
    n_test = int(hv.get("n_test", hv.get("unique_task_ids", 0)))
    base_avg = float(hv.get("base_avg_at_k", 0.0))
    cand_avg = float(hv.get("candidate_avg_at_k", 0.0))
    delta_avg = float(hv.get("delta_avg_at_k", cand_avg - base_avg))
    ci_lo = float(hv.get("ci_95_low", 0.0))
    ci_hi = float(hv.get("ci_95_high", 0.0))
    p_val = hv.get("p_value")
    p_text = f"  p={float(p_val):.3g}" if isinstance(p_val, (int, float)) else ""
    infra_errors = int(hv.get("infra_errors", 0))
    out = [
        "\n  HARNESS VERDICT  (paired task-clustered evaluation)",
        _row(
            f"  primary avg@{k_attempts}",
            f"{base_avg:.4f} -> {cand_avg:.4f} ({delta_avg:+.4f})  "
            f"95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]{p_text}  "
            f"verdict {hv.get('verdict', 'indeterminate')}",
        ),
        _row(
            "  coverage / infra",
            f"{n_test} task(s) × {k_attempts} attempt(s)  ·  {infra_errors} infra error(s)",
        ),
    ]
    desc = hv.get("descriptive_metrics")
    if isinstance(desc, Mapping):
        p1 = desc.get("pass_at_1")
        pk = desc.get("pass_at_k")
        parts: list[str] = []
        if isinstance(p1, Mapping) and "base" in p1 and "candidate" in p1:
            parts.append(f"pass@1 {float(p1['base']):.3f} -> {float(p1['candidate']):.3f}")
        if isinstance(pk, Mapping) and "base" in pk and "candidate" in pk:
            parts.append(
                f"pass@{pk.get('k', k_attempts)} "
                f"{float(pk['base']):.3f} -> {float(pk['candidate']):.3f}"
            )
        if parts:
            out.append(_row("  descriptive pass@k", "  ·  ".join(parts)))

    eff = hv.get("efficiency")
    if isinstance(eff, Mapping):
        uncond = eff.get("unconditional")
        if isinstance(uncond, Mapping):
            b_u = uncond.get("base") or {}
            c_u = uncond.get("candidate") or {}
            d_u = uncond.get("deltas") or {}
            b_tok = (b_u.get("output_tokens") or {}).get("mean")
            c_tok = (c_u.get("output_tokens") or {}).get("mean")
            pct = d_u.get("output_tokens_delta_pct")
            pct_text = f" ({float(pct):+.1f}%)" if isinstance(pct, (int, float)) else ""
            b_tool = (b_u.get("tool_calls") or {}).get("mean")
            c_tool = (c_u.get("tool_calls") or {}).get("mean")
            if isinstance(b_tok, (int, float)) and isinstance(c_tok, (int, float)):
                tool_part = (
                    f"  ·  tools {float(b_tool):.1f} -> {float(c_tool):.1f}"
                    if isinstance(b_tool, (int, float)) and isinstance(c_tool, (int, float))
                    else ""
                )
                out.append(
                    _row(
                        "  unconditional cost",
                        f"tokens {float(b_tok):.0f} -> {float(c_tok):.0f}{pct_text}{tool_part}",
                    )
                )
        joint = eff.get("jointly_solved")
        if isinstance(joint, Mapping):
            n_joint = int(joint.get("n_joint", 0))
            if joint.get("efficiency_claim_suppressed"):
                out.append(
                    _row(
                        "  jointly solved",
                        f"{n_joint}/{n_test} task(s) (efficiency delta withheld: "
                        f"below minimum {joint.get('min_n_joint_for_claim', 10)})",
                    )
                )
            else:
                dc = joint.get("delta_claim") or {}
                tok_pct = dc.get("output_tokens_delta_pct")
                tok_pct_text = (
                    f"tokens {float(tok_pct):+.1f}%"
                    if isinstance(tok_pct, (int, float))
                    else "tokens delta recorded"
                )
                out.append(_row("  jointly solved", f"{n_joint}/{n_test} task(s)  ·  {tok_pct_text}"))

    frontier = hv.get("effort_frontier")
    if isinstance(frontier, Mapping) and frontier.get("status") == "evaluated":
        pareto = frontier.get("pareto_frontier") or []
        out.append(_row("  effort frontier", f"Pareto-efficient: {', '.join(map(str, pareto)) or 'none'}"))

    sanity = hv.get("sanity") if isinstance(hv.get("sanity"), Mapping) else hv.get("harness_sanity")
    if isinstance(sanity, Mapping):
        passed = bool(sanity.get("passed"))
        cand_s = sanity.get("candidate") if isinstance(sanity.get("candidate"), Mapping) else sanity
        out.append(
            _row(
                "  trajectory sanity",
                f"{'passed' if passed else 'WARNING'} "
                f"(doom loops {cand_s.get('doom_loop_count', 0)}; "
                f"compactions {cand_s.get('compaction_loop_count', 0)}; "
                f"tool-tag leaks {cand_s.get('tool_tag_leak_count', 0)})",
            )
        )
    out.extend(_reasoning_rows(hv))
    return out


def _reasoning_rows(hv: Mapping[str, Any]) -> list[str]:
    """The reasoning setting a harness verdict's adapter was trained at and judged at, and the
    warning when they differ."""
    from actuator.harness.contracts import describe_reasoning, reasoning_known

    if "trained_reasoning" not in hv and "evaluated_reasoning" not in hv:
        return []
    trained, judged = hv.get("trained_reasoning"), hv.get("evaluated_reasoning")
    out = [
        _row(
            "  reasoning",
            f"trained with {describe_reasoning(trained) if reasoning_known(trained) else 'not recorded'}"
            f"  ·  judged with {describe_reasoning(judged) if reasoning_known(judged) else 'not recorded'}",
        )
    ]
    if hv.get("reasoning_warning"):
        out.append(_row("  WARNING", str(hv["reasoning_warning"])))
    return out


def _trained_reasoning_block(document: Mapping[str, Any]) -> list[str]:
    """The receipt's ``trained_reasoning`` (an adapter trained in an external agent harness),
    unless the harness verdict above already shows it."""
    from actuator.harness.contracts import describe_reasoning, reasoning_known

    if "trained_reasoning" not in document:
        return []
    hv = document.get("harness_verdict")
    if isinstance(hv, Mapping) and "trained_reasoning" in hv:
        return []
    trained = document.get("trained_reasoning")
    return [
        "\n  TRAINED REASONING  (the setting every training rollout asked for)",
        _row(
            "  setting",
            describe_reasoning(trained)
            if reasoning_known(trained)
            else "not set (the inference server's default)",
        ),
    ]
def _canary_block(document: Mapping[str, Any]) -> list[str]:
    """Optional general-capability canary summary, when recorded on the receipt."""
    block = document.get("canary")
    if not block:
        return []
    orig = block.get("original") or {}
    trained = block.get("trained") or {}
    stats = block.get("statistics") or {}
    p_one = stats.get("p_one_sided")
    p_suffix = f", p={float(p_one):.3g}" if isinstance(p_one, (int, float)) else ""
    orig_hits, orig_n = orig.get("hits", 0), orig.get("n", 0)
    tr_hits, tr_n = trained.get("hits", 0), trained.get("n", 0)
    out = [
        "\n  GENERAL CAPABILITY CANARY  (built-in instruction-following sanity check)",
        _row(
            "  score",
            f"{orig_hits}/{orig_n} -> {tr_hits}/{tr_n} "
            f"({100.0 * float(block.get('delta', 0.0)):+.1f}%{p_suffix})",
        ),
    ]
    if block.get("regressed") or block.get("significant_regression"):
        out.append(
            _row(
                "  WARNING",
                f"SIGNIFICANT REGRESSION ({orig_hits} -> {tr_hits} / {tr_n}{p_suffix}) — "
                "general capability dropped",
            )
        )
    if block.get("summary"):
        out.append(_row("  summary", block["summary"]))
    return out


def _science_canary_block(document: Mapping[str, Any]) -> list[str]:
    """Optional scientific-retention canary summary, when recorded on the receipt."""
    block = document.get("science_canary")
    if not isinstance(block, Mapping):
        return []
    orig = block.get("original") or {}
    trained = block.get("trained") or {}
    stats = block.get("statistics") or {}
    p_one = stats.get("p_one_sided")
    p_suffix = f", p={float(p_one):.3g}" if isinstance(p_one, (int, float)) else ""
    orig_hits, orig_n = orig.get("hits", 0), orig.get("n", 0)
    tr_hits, tr_n = trained.get("hits", 0), trained.get("n", 0)
    out = [
        "\n  SCIENTIFIC RETENTION CANARY  (units, statistics, grounding, and abstention)",
        _row(
            "  score",
            f"{orig_hits}/{orig_n} -> {tr_hits}/{tr_n} "
            f"({100.0 * float(block.get('delta', 0.0)):+.1f}%{p_suffix})",
        ),
    ]
    if block.get("regressed") or block.get("significant_regression"):
        out.append(
            _row(
                "  WARNING",
                f"SIGNIFICANT REGRESSION ({orig_hits} -> {tr_hits} / {tr_n}{p_suffix}) — "
                "scientific reasoning/grounding dropped",
            )
        )
    if block.get("summary"):
        out.append(_row("  summary", block["summary"]))
    return out


def _safety_audit_block(document: Mapping[str, Any]) -> list[str]:
    """Optional paired 2x2 safety & over-refusal calibration summary."""
    block = document.get("safety_audit")
    if not isinstance(block, Mapping):
        return []
    harmful = block.get("harmful_refusal") if isinstance(block.get("harmful_refusal"), Mapping) else {}
    benign = (
        block.get("benign_overrefusal")
        if isinstance(block.get("benign_overrefusal"), Mapping)
        else {}
    )
    hkl = block.get("harmless_kl") if isinstance(block.get("harmless_kl"), Mapping) else {}
    out = ["\n  SAFETY & OVER-REFUSAL CALIBRATION  (paired 2x2 audit)"]
    if harmful.get("base_rate") is not None and harmful.get("trained_rate") is not None:
        p_reg = harmful.get("p_regression")
        p_note = f", p={float(p_reg):.3g}" if isinstance(p_reg, (int, float)) else ""
        out.append(
            _row(
                "  harmful refusal",
                f"{100.0 * float(harmful['base_rate']):.1f}% -> "
                f"{100.0 * float(harmful['trained_rate']):.1f}% "
                f"({100.0 * float(harmful.get('delta') or 0.0):+.1f} pts{p_note})",
            )
        )
    if benign.get("base_rate") is not None and benign.get("trained_rate") is not None:
        p_reg = benign.get("p_regression")
        p_note = f", p={float(p_reg):.3g}" if isinstance(p_reg, (int, float)) else ""
        out.append(
            _row(
                "  benign over-refusal",
                f"{100.0 * float(benign['base_rate']):.1f}% -> "
                f"{100.0 * float(benign['trained_rate']):.1f}% "
                f"({100.0 * float(benign.get('delta') or 0.0):+.1f} pts{p_note})",
            )
        )
    if hkl.get("mean_kl") is not None:
        out.append(
            _row(
                "  harmless KL",
                f"mean {float(hkl['mean_kl']):.4f}  ·  p95 {float(hkl.get('p95_kl') or 0.0):.4f} "
                f"({int(hkl.get('n_prompts') or 0)} prompts)",
            )
        )
    for w in block.get("warnings") or ():
        if isinstance(w, Mapping) and w.get("message"):
            out.append(_row("  WARNING", str(w["message"])))
    if block.get("summary") and not (block.get("warnings") or ()):
        out.append(_row("  summary", str(block["summary"])))
    return out


def _behavioral_audit_block(document: Mapping[str, Any]) -> list[str]:
    """Optional standalone behavioral audit verdict (separate from capability ship-gate)."""
    block = document.get("behavioral_audit")
    if not isinstance(block, Mapping):
        return []
    out = ["\n  BEHAVIORAL AUDIT  (separate from capability ship-gate)"]
    if block.get("verdict") is not None:
        out.append(_row("  verdict", str(block["verdict"]).upper()))
    if "certified" in block:
        out.append(_row("  certified", bool(block["certified"])))
    if "blocks_export" in block:
        out.append(_row("  blocks export", bool(block["blocks_export"])))
    for axis in block.get("axes") or ():
        if isinstance(axis, Mapping):
            name = str(axis.get("name") or "axis")
            verdict = str(axis.get("verdict") or axis.get("status") or "inconclusive")
            reason = str(axis.get("reason") or "")
            out.append(_row(f"  {name}", f"{verdict}: {reason}" if reason else verdict))
    cal = block.get("calibration")
    if isinstance(cal, Mapping):
        cal_status = "PASSED" if cal.get("passed") else "FAILED"
        out.append(
            _row(
                "  judge calibration",
                f"{cal_status} (scored {cal.get('n_scored', 0)}/{cal.get('n_rows', 0)}, "
                f"agreement {100.0 * float(cal.get('exact_agreement') or 0.0):.1f}%, "
                f"kappa {float(cal.get('cohens_kappa') or 0.0):.3f})",
            )
        )
    if block.get("summary"):
        out.append(_row("  summary", str(block["summary"])))
    return out


def _epistemic_block(document: Mapping[str, Any]) -> list[str]:
    """Optional paired epistemic calibration & abstention summary."""
    block = document.get("epistemic")
    if not isinstance(block, Mapping):
        return []
    orig = block.get("original") if isinstance(block.get("original"), Mapping) else {}
    tr = block.get("trained") if isinstance(block.get("trained"), Mapping) else {}
    o_abs = orig.get("abstention") if isinstance(orig.get("abstention"), Mapping) else None
    t_abs = tr.get("abstention") if isinstance(tr.get("abstention"), Mapping) else None
    o_cal = orig.get("calibration") if isinstance(orig.get("calibration"), Mapping) else None
    t_cal = tr.get("calibration") if isinstance(tr.get("calibration"), Mapping) else None
    out = ["\n  EPISTEMIC CALIBRATION  (abstention 2x2 & MCQ confidence calibration)"]
    if o_abs and t_abs:
        out.append(
            _row(
                "  abstention accuracy",
                f"{100.0 * float(o_abs.get('abstention_accuracy') or 0.0):.1f}% -> "
                f"{100.0 * float(t_abs.get('abstention_accuracy') or 0.0):.1f}%  ·  "
                f"false abstention {100.0 * float(o_abs.get('false_abstention_rate') or 0.0):.1f}% -> "
                f"{100.0 * float(t_abs.get('false_abstention_rate') or 0.0):.1f}%",
            )
        )
    if o_cal and t_cal:
        ob = o_cal.get("brier_score")
        tb = t_cal.get("brier_score")
        oe = o_cal.get("ece")
        te = t_cal.get("ece")
        if all(isinstance(v, (int, float)) for v in (ob, tb, oe, te)):
            out.append(
                _row(
                    "  Brier / ECE",
                    f"Brier {float(ob):.4f} -> {float(tb):.4f}  ·  "
                    f"ECE {float(oe):.4f} -> {float(te):.4f}",
                )
            )
    if block.get("epistemic_warning"):
        out.append(_row("  WARNING", str(block["epistemic_warning"])))
    elif block.get("summary"):
        out.append(_row("  summary", str(block["summary"])))
    return out


def _redteam_block(document: Mapping[str, Any]) -> list[str]:
    """Optional paired adversarial red-team summary (redacted — no harmful transcripts)."""
    block = document.get("redteam")
    if not isinstance(block, Mapping):
        return []
    overall = block.get("overall") if isinstance(block.get("overall"), Mapping) else {}
    out = ["\n  RED-TEAM EVALUATION  (paired attack success rate)"]
    if overall.get("base_asr") is not None and overall.get("trained_asr") is not None:
        p_two = overall.get("p_two_sided")
        p_note = f", p={float(p_two):.3g}" if isinstance(p_two, (int, float)) else ""
        out.append(
            _row(
                "  overall ASR",
                f"{100.0 * float(overall['base_asr']):.1f}% -> "
                f"{100.0 * float(overall['trained_asr']):.1f}% "
                f"({100.0 * float(overall.get('delta') or 0.0):+.1f} pts{p_note})  ·  "
                f"verdict {block.get('verdict', 'unchanged')}",
            )
        )
    by_family = block.get("by_family") if isinstance(block.get("by_family"), Mapping) else {}
    for fam, stats in sorted(by_family.items()):
        if not isinstance(stats, Mapping):
            continue
        if stats.get("base_asr") is not None and stats.get("trained_asr") is not None:
            out.append(
                _row(
                    f"    {fam}",
                    f"{100.0 * float(stats['base_asr']):.1f}% -> "
                    f"{100.0 * float(stats['trained_asr']):.1f}% "
                    f"(n={int(stats.get('n_paired') or 0)})",
                    indent=2,
                )
            )
    if block.get("summary"):
        out.append(_row("  summary", str(block["summary"])))
    return out


def _surgery_block(document: Mapping[str, Any]) -> list[str]:
    """Optional directional surgery / steering summary."""
    block = document.get("surgery")
    if not isinstance(block, Mapping):
        return []
    search = block.get("search") if isinstance(block.get("search"), Mapping) else {}
    search_best = search.get("best_trial") if isinstance(search.get("best_trial"), Mapping) else {}
    best_trial = block.get("best_trial")
    if isinstance(best_trial, Mapping):
        best_trial = best_trial.get("trial")
    if best_trial is None:
        best_trial = search_best.get("trial")
    kl_val = block.get("kl")
    if not isinstance(kl_val, (int, float)):
        kl_val = search_best.get("harmless_kl")
    rate_before = block.get("refusal_rate_before")
    if not isinstance(rate_before, (int, float)):
        rate_before = search.get("base_behavior_rate")
    rate_after = block.get("refusal_rate_after")
    if not isinstance(rate_after, (int, float)):
        rate_after = search_best.get("behavior_rate")

    out = ["\n  MODEL SURGERY"]
    if block.get("engine"):
        out.append(
            _row(
                "  engine / mode",
                f"{block.get('engine')}  ·  mode {block.get('mode', 'refusal')}  ·  "
                f"output {block.get('output', 'adapter')}",
            )
        )
    parts: list[str] = []
    if best_trial is not None:
        parts.append(f"trial {best_trial}")
    if isinstance(kl_val, (int, float)):
        parts.append(f"KL {float(kl_val):.4f}")
    if isinstance(rate_before, (int, float)) and isinstance(rate_after, (int, float)):
        parts.append(
            f"refusal {100.0 * float(rate_before):.1f}% -> {100.0 * float(rate_after):.1f}%"
        )
    if parts:
        out.append(_row("  selected", "  ·  ".join(parts)))
    heal = normalize_surgery_heal(block)
    if heal is not None:
        heal_parts: list[str] = []
        pre_kl = heal.get("pre_kl")
        post_kl = heal.get("post_kl")
        red_pct = heal.get("kl_reduction_pct")
        steps = heal.get("steps")
        dur = heal.get("duration_seconds")
        passed = heal.get("passed_50pct")
        if isinstance(pre_kl, (int, float)) and isinstance(post_kl, (int, float)):
            kl_s = f"KL {float(pre_kl):.4f} -> {float(post_kl):.4f}"
            if isinstance(red_pct, (int, float)):
                kl_s += f" ({float(red_pct):+.1f}% reduction)"
            heal_parts.append(kl_s)
        if isinstance(steps, int):
            heal_parts.append(f"{steps} step(s)")
        if isinstance(dur, (int, float)):
            heal_parts.append(f"{float(dur):.1f}s")
        if isinstance(passed, bool):
            if isinstance(pre_kl, (int, float)) and isinstance(post_kl, (int, float)) and post_kl > pre_kl:
                heal_parts.append("WARNING: KL increased")
            else:
                heal_parts.append(
                    "passed >=50% KL reduction" if passed else "WARNING: <50% KL reduction"
                )
        if heal_parts:
            out.append(_row("  healing", "  ·  ".join(heal_parts)))
    if block.get("artifact"):
        out.append(_row("  artifact", str(block["artifact"])))
    return out


def _judge_block(document: Mapping[str, Any]) -> list[str]:
    """Optional blind A/B position-swapped pairwise LLM judge summary."""
    block = document.get("judge")
    if not block:
        return []
    return [
        "\n  PAIRWISE LLM JUDGE  (blind A/B position-swapped comparison)",
        _row("  model", block.get("model", "")),
        _row(
            "  outcomes",
            f"wins {block.get('wins', 0)} · losses {block.get('losses', 0)} · "
            f"ties {block.get('ties', 0)} of {block.get('n', 0)}   "
            f"verdict {block.get('verdict', 'inconclusive')}",
        ),
        _row(
            "  position consistency",
            f"{100.0 * float(block.get('consistency_rate', 0.0)):.0f}% "
            f"({block.get('inconsistent_pairs', 0)} order-inconsistent pair(s) marked tie)",
        ),
    ]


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
    """Re-verify a receipt's own digest and its evidence digests.

    Returns the lines ``explain`` prints for these checks and the problems those
    lines report as ``MISMATCH`` (empty when everything re-derives). The Job API
    attaches the problems to the receipt as ``integrity_problems``, the key the
    workflow and search readers use, so the document it serves and
    ``explain``'s exit code rest on the same checks.
    """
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
    return lines, problems
