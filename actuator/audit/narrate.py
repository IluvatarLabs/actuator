"""The Narrator: ``actuator explain``'s brief, compiled rather than generated.

This module is a *compiler*: a receipt plus an append-only decision log go in, one
structured :class:`RunBrief` comes out, and the brief is complete enough that a reader —
a person, a model, or a diff — can narrate the run from it **alone** (*"λ rose because
probe drift crossed its band at step 3.2k; the controller backed off after…"*), with no
second read of the run directory. There is no API call, no model dependency, and no
sentence composed by anything that could be wrong: `actuator explain --json` is a pure
function of the bytes on disk, so the same run produces the same brief forever.

**It re-adjudicates nothing.** Acceptance rules live in the declared configuration,
*never written by what they judge* — the lesson of arXiv 2607.02134, where an agent's two
out-of-threshold targets "passed" because the agent wrote its own rules. So every verdict in the
brief is **read**, not computed: the per-setpoint outcome and the ship-gate come
off ``receipt.json`` exactly as ``actuator run`` adjudicated them. What the
Narrator adds is the thing no verdict contains — the provenance behind it.

**Why the JSONL and not just the receipt.** The receipt's ``interventions`` block
is derived from the contract receipt's ``breaches`` list, which is *verbs*. Three
things a narration needs are only in the decision rows:

* **writes**, with the full ``requested -> slewed -> clamped -> applied`` chain.
  The λ trajectory the example narration above describes is here and nowhere
  else; the receipt carries two integer counts of it.
* **inputs at decision time**, with ``as_of_step`` and staleness — *what the
  controller saw*, which is half of what makes a DecisionRecord a receipt
  (``contract/records.py``).
* **the timeline**: mode changes, guardrail transitions, phase boundaries,
  rollback forks.

**The outcome join is the one subtle thing this module does.** An outcome is not
part of the decision row: ``AuditLog.patch_outcome`` appends a *separate* row
referencing ``seq``, because the log is append-only and an outcome that lands
after the after-event may not rewrite the line that predicted it. A brief built
from decision rows alone reports ``confirmed: null`` for every intervention that
was in fact confirmed by the host. So rows are joined on ``seq``/``ref_seq`` here,
once, and :attr:`BriefIntervention.outcome` is the joined result.

**Stdlib, in ``actuator/audit``, and both are load-bearing.** A brief must be
compilable on a machine with no trainer stack, for the same reason a receipt must
be renderable there — that is the whole utility of ``explain``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit.log import AuditChainVerification, audit_log_parts, read_audit_log
from actuator.audit.receipt import (
    EVIDENCE_NOT_VERIFIED,
    NO_CONTROL,
    RECEIPT_FILENAME,
    read_receipt,
    verify_receipt,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import HELDOUT
from actuator.eval.stats import (
    ALPHA,
    continuous_significant_improvement,
    continuous_significant_regression,
    significant_improvement,
    significant_regression,
)

__all__ = [
    "BRIEF_SCHEMA",
    "PLAIN_UNVERIFIED",
    "BriefEvent",
    "BriefIntervention",
    "BriefKnob",
    "BriefPhase",
    "BriefProperty",
    "BriefRun",
    "BriefStage",
    "BriefSuppression",
    "NarrationError",
    "RunBrief",
    "chance",
    "compile_brief",
    "heldout_outcome",
    "kept_path",
    "plain_canary",
    "plain_gate",
    "plain_gate_reason",
    "plain_heldout",
    "plain_results",
    "points",
    "render_brief_md",
    "render_receipt_plain",
    "withheld_by",
]

BRIEF_SCHEMA = "actuator.brief/v1"
AUDIT_FILENAME = "audit.jsonl"


class NarrationError(ActuatorRefusal, ValueError):
    """A run directory this build cannot compile a brief from."""


# ---------------------------------------------------------------------------
# the brief
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BriefRun:
    """Identity and terminal state. Everything a narration opens with."""

    id: str
    model: str
    transform: str
    backend: str
    seed: int
    budget_steps: int
    steps_run: int | None
    status: str
    """The contract's terminal status — ``completed``, ``halted``, ``unknown``."""

    recipe: str
    """The document this run was compiled from, as the loader recorded it."""

    control: str | None = None
    """``attached`` or ``omitted``, copied from the receipt; ``None`` when the
    receipt has no ``control`` key."""

    recipe_sha256: str | None = None
    """The digest of the recipe file as run (``provenance.recipe_sha256``), copied."""

    named_recipes: Mapping[str, Any] | None = None
    """``run.named_recipes``, copied: the named recipes ``actuator train`` composed the
    recipe from and the keys typed over them (``None`` when the receipt has none)."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "transform": self.transform,
            "backend": self.backend,
            "seed": self.seed,
            "budget_steps": self.budget_steps,
            "steps_run": self.steps_run,
            "status": self.status,
            "recipe": self.recipe,
            "control": self.control,
            "recipe_sha256": self.recipe_sha256,
            "named_recipes": self.named_recipes,
        }


@dataclass(frozen=True)
class BriefStage:
    """One flow stage, and what it cost."""

    name: str
    status: str
    seconds: float
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "seconds": self.seconds,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BriefProperty:
    """One declared property: what was asked, what happened, and who steered it.

    Every field is **read** from the receipt. ``verdict`` in particular is the
    adjudication ``actuator run`` performed against the operator's own declared
    tolerance; recomputing it here from ``reference``/``final`` would be a second
    derivation of an acceptance rule, which is the one thing a narration may
    never own.
    """

    probe: str
    declared: str
    verdict: str
    """``held`` | ``MISSED`` | ``UNMEASURABLE`` — the receipt's own three words."""

    reference: float
    final: float
    delta: float
    tolerance: float
    target: float | None
    target_wire: str
    target_unit: str
    regulated: bool
    """Whether a write actually reached the plant for this property."""

    steered: bool
    """Whether a controller steered on this pack's prompts and applied a write (the receipt's
    ``steered``) — the gate's invariants must be held out from them, so a reader has to be
    able to see which side of that line each property is on."""

    invariant: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "probe": self.probe,
            "declared": self.declared,
            "verdict": self.verdict,
            "reference": self.reference,
            "final": self.final,
            "delta": self.delta,
            "tolerance": self.tolerance,
            "target": self.target,
            "target_wire": self.target_wire,
            "target_unit": self.target_unit,
            "regulated": self.regulated,
            "steered": self.steered,
            "invariant": self.invariant,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class BriefKnob:
    """One actuated scalar: its envelope, its writers, and where it actually went."""

    knob: str
    envelope: tuple[float | None, float | None]
    default: float | None
    final: float | None
    writers: tuple[str, ...]
    applied_writes: int
    shadow_writes: int
    trajectory: tuple[tuple[int, float], ...]
    """``(step, applied value)`` for every write that reached the plant.

    The one thing the receipt cannot show and a narration always needs. On a
    shadowed loop this is empty **while** ``shadow_writes`` is not, which is
    exactly the distinction that makes "λ rose because…" a true sentence or a
    false one."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "knob": self.knob,
            "envelope": list(self.envelope),
            "default": self.default,
            "final": self.final,
            "writers": list(self.writers),
            "applied_writes": self.applied_writes,
            "shadow_writes": self.shadow_writes,
            "trajectory": [[s, v] for s, v in self.trajectory],
        }


@dataclass(frozen=True)
class BriefIntervention:
    """One thing a controller did, or was stopped from doing, with its provenance.

    ``inputs -> decision -> outcome``, which is the shape of a DecisionRecord and
    the shape a narration has to reproduce to be checkable.
    """

    seq: int
    step: int
    controller: str
    mode: str
    channel: str
    """``knob:<name>`` | ``verb:<name>`` | ``effect:<kind>`` — the three actuation
    channels the contract has."""

    detail: str
    inputs: tuple[Mapping[str, Any], ...]
    """What the controller saw, each with ``as_of_step`` and ``staleness``."""

    provenance: Mapping[str, Any]
    """``requested -> slewed -> clamped -> applied`` for a write; the verb spec for
    a verb. **A suppressed write's ``applied`` is the knob's unchanged value, not
    the request** — as the audit log records it — so this map is what separates a
    loop that acted from a loop that was recorded."""

    honoured: bool
    suppressed_by: str | None
    cause: str
    outcome: Mapping[str, Any]
    """The joined ``outcome`` row: ``applied_at_step``, ``confirmed``,
    ``after_events``, ``ok``, ``error``. Empty when the log carries no patch for
    this decision — which is itself information, and is not silently rendered as
    success."""

    counterfactual: str | None
    """``open_loop`` on a shadowed feedback controller (the shadow ladder):
    the plant never experienced this decision, so downstream analysis must not read
    it as *"what would have happened"*."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "step": self.step,
            "controller": self.controller,
            "mode": self.mode,
            "channel": self.channel,
            "detail": self.detail,
            "inputs": [dict(i) for i in self.inputs],
            "provenance": dict(self.provenance),
            "honoured": self.honoured,
            "suppressed_by": self.suppressed_by,
            "cause": self.cause,
            "outcome": dict(self.outcome),
            "counterfactual": self.counterfactual,
        }


@dataclass(frozen=True)
class BriefSuppression:
    """Every decision withheld for one cause, by one controller.

    Suppressions are first-class — patience, cooldown and deadband are
    subscription fields enforced uniformly, and suppressions are recorded — because
    a control system that says nothing about what it decided **not** to do reads as
    an inert one.
    """

    controller: str
    cause: str
    count: int
    first_step: int
    last_step: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "controller": self.controller,
            "cause": self.cause,
            "count": self.count,
            "first_step": self.first_step,
            "last_step": self.last_step,
        }


@dataclass(frozen=True)
class BriefEvent:
    """One non-decision row of the log: preflight, run start/end, mode change,
    guardrail transition, phase boundary, rollback, branch fork."""

    seq: int
    step: int
    kind: str
    summary: str
    payload: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "step": self.step,
            "kind": self.kind,
            "summary": self.summary,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class BriefPhase:
    """One phase of the run, from the contract's own ``phase.change`` notes."""

    name: str
    first_step: int
    last_step: int | None
    """``None`` for the phase in force when the log ends — a phase whose end is
    inferred would be a boundary nobody recorded."""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "first_step": self.first_step, "last_step": self.last_step}


@dataclass(frozen=True)
class RunBrief:
    """Everything a narrator needs, and nothing it has to re-derive."""

    schema: str
    run: BriefRun
    stages: tuple[BriefStage, ...]
    properties: tuple[BriefProperty, ...]
    knobs: tuple[BriefKnob, ...]
    interventions: tuple[BriefIntervention, ...]
    suppressions: tuple[BriefSuppression, ...]
    timeline: tuple[BriefEvent, ...]
    phases: tuple[BriefPhase, ...]
    gate: Mapping[str, Any]
    gains: Mapping[str, Any]
    calibration: Mapping[str, Any]
    sensors: tuple[Mapping[str, Any], ...]
    counts: Mapping[str, int]

    evidence: tuple[str, ...]
    """Integrity mismatches the one verifier (``receipt.verify_receipt``) finds
    outside the audit chain: the receipt's own digest and every evidence digest,
    re-derived. Empty is the good
    case, and it is stated rather than implied: a brief compiled from a run whose
    artifacts have since been edited is still a useful record, but it must not go
    on claiming they are intact."""

    audit_chain: Mapping[str, Any]
    """Recomputed per-record chain status for ``audit.jsonl``.

    Kept separate from artifact evidence: the receipt's whole-file digest proves
    that one artifact still has the bytes recorded at receipt time; this proves
    the causal append order inside the record itself.
    """

    training: Mapping[str, Any] | None = None
    """What the trainer ran with, read back after it ran (``method`` is the
    recipe's kind the trainer was built from), copied from the receipt; ``None`` when the
    host read nothing back or the receipt has no ``training`` key."""

    heldout: Mapping[str, Any] | None = None
    """The held-out check's block (``receipt.json["heldout"]``), copied, with ``outcome``, the
    verdict's class as one word (:func:`heldout_outcome`); ``None`` when the
    recipe declared no ``heldout`` check or the receipt has no ``heldout`` key."""

    notes: tuple[str, ...] = field(default_factory=tuple)
    """What this brief could NOT see, in the operator's terms. A missing audit log
    is a fact about the brief, not a reason to render an empty INTERVENTIONS block
    that reads as "nothing happened"."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run": self.run.as_dict(),
            "stages": [s.as_dict() for s in self.stages],
            "properties": [p.as_dict() for p in self.properties],
            "knobs": [k.as_dict() for k in self.knobs],
            "interventions": [i.as_dict() for i in self.interventions],
            "suppressions": [s.as_dict() for s in self.suppressions],
            "timeline": [e.as_dict() for e in self.timeline],
            "phases": [p.as_dict() for p in self.phases],
            "gate": dict(self.gate),
            "gains": dict(self.gains),
            "calibration": dict(self.calibration),
            "sensors": [dict(s) for s in self.sensors],
            "counts": dict(self.counts),
            "evidence": list(self.evidence),
            "audit_chain": dict(self.audit_chain),
            "training": dict(self.training) if self.training is not None else None,
            "heldout": dict(self.heldout) if self.heldout is not None else None,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# the compiler
# ---------------------------------------------------------------------------


def compile_brief(run_dir: str | Path) -> RunBrief:
    """Compile a run directory into a :class:`RunBrief`. Reads; writes nothing."""
    root = Path(run_dir)
    if root.is_file():
        root = root.parent
    if not root.is_dir():
        raise NarrationError(
            f"{root} is not a directory. `actuator explain` reads a report directory "
            f"written by `actuator run` -- point it at the path the recipe's 'report:' "
            f"key names."
        )
    document = read_receipt(root)
    read = _read_log(root / AUDIT_FILENAME)
    notes: list[str] = []
    omitted = document.get("control") in ("omitted", "ml_native")
    if read is None and omitted:
        # No log was meant to exist: the run had no control system.
        rows = []
        chain = AuditChainVerification("empty", 0, 0)
    elif read is None:
        notes.append(
            f"{AUDIT_FILENAME} is not in this run directory, so INTERVENTIONS, "
            f"SUPPRESSIONS and the TIMELINE are empty because they could not be "
            f"read -- not because the run made no decisions. The receipt's own "
            f"counts are still shown."
        )
        rows = []
        chain = AuditChainVerification("empty", 0, 0)
    else:
        rows, chain = read
        if chain.status == "unchained":
            notes.append(
                f"{AUDIT_FILENAME} carries no per-record chain. Its rows are "
                "readable, but record-to-record integrity cannot be verified."
            )
        elif chain.status == "partial":
            notes.append(
                f"{AUDIT_FILENAME} has a verified chained suffix "
                f"({chain.chained_rows} of {chain.total_rows} parseable rows), but "
                "the earlier segment is not present or carries no chain."
            )

    decisions = [r for r in rows if r.get("type") == "decision"]
    outcomes = [
        r for r in rows if r.get("type") == "outcome" and "ref_seq" in r
    ]
    note_rows = [r for r in rows if r.get("type") == "note"]

    interventions = _interventions(decisions, outcomes)
    contract = dict(document.get("contract") or {})
    return RunBrief(
        schema=BRIEF_SCHEMA,
        run=_run(document, contract),
        stages=tuple(
            BriefStage(
                name=str(s.get("name", "")),
                status=str(s.get("status", "")),
                seconds=float(s.get("seconds") or 0.0),
                detail=str(s.get("detail", "")),
            )
            for s in document.get("flow", ())
        ),
        properties=_properties(document),
        knobs=_knobs(document, interventions),
        interventions=interventions,
        suppressions=_suppressions(decisions),
        timeline=tuple(_events(note_rows)),
        phases=_phases(note_rows),
        gate=dict(document.get("ship_gate") or {}),
        gains=dict(document.get("gains") or {}),
        calibration=dict(document.get("calibration") or {}),
        sensors=tuple(dict(s) for s in document.get("sensors", ())),
        training=document.get("training"),
        heldout=(
            None
            if not document.get("heldout")
            else {
                **(_held_out(document) or {}),
                "outcome": heldout_outcome(
                    document["heldout"],
                    alpha=dict(document.get("ship_gate") or {}).get("alpha", ALPHA),
                ),
            }
        ),
        notes=tuple(notes),
        counts={
            "decisions": len(decisions),
            "interventions": len(interventions),
            "applied": sum(1 for i in interventions if i.honoured),
            "withheld": sum(1 for i in interventions if not i.honoured),
            "notes": len(note_rows),
            "outcome_patches": len(outcomes),
        },
        evidence=_evidence(document, root, chain),
        audit_chain=chain.as_dict(),
    )


def _read_log(
    path: Path,
) -> tuple[list[dict[str, Any]], AuditChainVerification] | None:
    """Every row of the append-only log, or ``None`` when there is no log.

    A malformed line is **skipped and counted**, never fatal: the log is appended
    to by a live process, so a run killed mid-write leaves a truncated last line,
    and refusing to explain a crashed run is refusing to explain the run most
    worth explaining.
    """
    if not audit_log_parts(path):
        return None
    result = read_audit_log(path)
    rows = list(result.rows)
    if result.malformed_lines:
        rows.append(
            {
                "type": "note",
                "kind": "audit.malformed",
                "seq": -1,
                "step": -1,
                "count": len(result.malformed_lines),
                "lines": list(result.malformed_lines),
            }
        )
    return rows, result.chain


def _run(document: Mapping[str, Any], contract: Mapping[str, Any]) -> BriefRun:
    if not isinstance(document.get("run"), Mapping):
        # A refusal, not a KeyError: a schema-valid receipt with its `run` block
        # missing is damaged user data, and the CLI's exit-code contract makes
        # the crash/refusal distinction load-bearing (EXIT_CRASH means "defect in
        # Actuator", which this is not).
        raise NarrationError(
            "this receipt has no 'run' block, so there is no run to describe. The "
            "file is damaged or was not written by `actuator run`; re-run, or point "
            "`explain` at a directory holding an intact receipt.json."
        )
    run = dict(document["run"])
    return BriefRun(
        id=str(run.get("id", "")),
        model=str(run.get("model", "")),
        transform=str(run.get("transform", "")),
        backend=str(run.get("backend", "")),
        seed=int(run.get("seed", 0)),
        budget_steps=int(run.get("budget_steps", 0)),
        steps_run=contract.get("steps")
        if contract
        else dict(document.get("training") or {}).get("steps"),
        status=str(contract.get("status", "unknown"))
        if contract or document.get("control") != "omitted"
        else "control omitted",
        recipe=str(run.get("source", "")),
        control=document.get("control"),
        recipe_sha256=dict(document.get("provenance") or {}).get("recipe_sha256"),
        named_recipes=run.get("named_recipes"),
    )


def _properties(document: Mapping[str, Any]) -> tuple[BriefProperty, ...]:
    steered = set(document.get("steered") or ())
    out: list[BriefProperty] = []
    for entry in document.get("preserved", ()):
        met = entry.get("met")
        verdict = "UNMEASURABLE" if met is None else ("held" if met else "MISSED")
        out.append(
            BriefProperty(
                probe=str(entry.get("probe", "")),
                declared=str(entry.get("declared", "")),
                verdict=verdict,
                reference=float(entry.get("reference") or 0.0),
                final=float(entry.get("final") or 0.0),
                delta=float(entry.get("delta") or 0.0),
                tolerance=float(entry.get("tolerance") or 0.0),
                target=entry.get("target"),
                target_wire=str(entry.get("target_wire", "")),
                target_unit=str(entry.get("target_unit", "")),
                regulated=bool(entry.get("regulated")),
                steered=str(entry.get("probe", "")) in steered,
                invariant=str(entry.get("kind", "")) == "no_regression",
                reason=str(entry.get("reason", "")),
            )
        )
    return tuple(out)


def _knobs(
    document: Mapping[str, Any], interventions: Sequence[BriefIntervention]
) -> tuple[BriefKnob, ...]:
    traded = dict(document.get("traded") or {})
    out: list[BriefKnob] = []
    for row in traded.get("knobs", ()):
        name = str(row.get("knob", ""))
        envelope = tuple(row.get("envelope") or (None, None))
        trajectory = tuple(
            (i.step, float(i.provenance["applied"]))
            for i in interventions
            if i.channel == f"knob:{name}" and i.honoured and "applied" in i.provenance
        )
        out.append(
            BriefKnob(
                knob=name,
                envelope=(envelope[0], envelope[1]),
                default=row.get("default"),
                final=row.get("final"),
                writers=tuple(str(w) for w in row.get("writers", ())),
                applied_writes=int(row.get("applied_writes") or 0),
                shadow_writes=int(row.get("shadow_writes") or 0),
                trajectory=trajectory,
            )
        )
    return tuple(out)


def withheld_by(write: Mapping[str, Any], decision: Mapping[str, Any]) -> str | None:
    """Why a staged write did not reach the plant, or ``None`` if it did: its own
    ``suppressed_by`` (slew, deadband, mode), else its decision's. A suppressed
    write's ``applied`` is the knob's unchanged value, so this, never a row count, is
    what separates a loop that acted from one that was recorded."""
    return write.get("suppressed_by") or decision.get("suppressed_by")


def _interventions(
    decisions: Sequence[Mapping[str, Any]], outcomes: Sequence[Mapping[str, Any]]
) -> tuple[BriefIntervention, ...]:
    """One row per actuation attempt, joined to its outcome patch.

    A decision that staged **nothing** is not an intervention — it is a tick, and
    ``counts["decisions"]`` is where it is accounted for. Rendering every tick as
    an intervention would bury the ones that acted.
    """
    generic_outcomes: dict[int, Mapping[str, Any]] = {}
    verb_outcomes: dict[tuple[int, int], Mapping[str, Any]] = {}
    for raw in outcomes:
        ref_seq = int(raw["ref_seq"])
        if raw.get("verb_index") is None:
            generic_outcomes[ref_seq] = raw
        else:
            verb_outcomes[(ref_seq, int(raw["verb_index"]))] = raw

    def clean(raw: Mapping[str, Any] | None) -> dict[str, Any]:
        result = dict(raw or {})
        result.pop("type", None)
        return result

    out: list[BriefIntervention] = []
    for row in decisions:
        seq = int(row.get("seq", -1))
        generic_outcome = clean(generic_outcomes.get(seq))
        decision = dict(row.get("decision") or {})
        common = {
            "seq": seq,
            "step": int(row.get("step_decided", -1)),
            "controller": str((row.get("controller") or {}).get("id", "")),
            "mode": str(row.get("mode", "")),
            "inputs": tuple(dict(i) for i in row.get("inputs", ())),
            "cause": str(row.get("cause", "")),
            "counterfactual": row.get("counterfactual"),
        }
        for write in decision.get("writes", ()):
            write = dict(write)
            suppressed = withheld_by(write, row)
            out.append(
                BriefIntervention(
                    channel=f"knob:{write.get('knob', '')}",
                    detail=(
                        f"{write.get('current')} -> {write.get('applied')} "
                        f"(requested {write.get('requested')})"
                    ),
                    provenance=write,
                    honoured=suppressed is None,
                    suppressed_by=suppressed,
                    outcome=generic_outcome,
                    **common,
                )
            )
        for verb_index, verb in enumerate(decision.get("verbs", ())):
            verb = dict(verb)
            # An outcome row with ``verb_index`` names the exact verb; one with only
            # ``ref_seq`` covers the whole decision and is the fallback.
            verb_outcome = clean(
                verb_outcomes.get((seq, verb_index)) or generic_outcomes.get(seq)
            )
            honoured = verb_outcome.get("ok") is True
            suppressed = None
            if not honoured:
                suppressed = row.get("suppressed_by") or (
                    "host confirmation failed"
                    if verb_outcome.get("ok") is False
                    else "confirmation missing"
                )
            out.append(
                BriefIntervention(
                    channel=f"verb:{verb.get('kind') or verb.get('name') or ''}",
                    detail=str(verb.get("reason") or verb.get("cause") or ""),
                    provenance=verb,
                    honoured=honoured,
                    suppressed_by=suppressed,
                    outcome=verb_outcome,
                    **common,
                )
            )
        for effect in decision.get("effects", ()):
            effect = dict(effect)
            out.append(
                BriefIntervention(
                    channel=f"effect:{effect.get('kind', '')}",
                    detail=str(effect.get("detail") or effect.get("reason") or ""),
                    provenance=effect,
                    honoured=bool(effect.get("applied", True)),
                    suppressed_by=row.get("suppressed_by"),
                    outcome=generic_outcome,
                    **common,
                )
            )
    return tuple(out)


def _suppressions(decisions: Sequence[Mapping[str, Any]]) -> tuple[BriefSuppression, ...]:
    """Aggregated by ``(controller, cause)`` — every withheld decision, not only
    the ones that staged a write."""
    seen: dict[tuple[str, str], list[int]] = {}
    for row in decisions:
        cause = row.get("suppressed_by")
        if not cause:
            continue
        key = (str((row.get("controller") or {}).get("id", "")), str(cause))
        seen.setdefault(key, []).append(int(row.get("step_decided", -1)))
    return tuple(
        BriefSuppression(
            controller=controller,
            cause=cause,
            count=len(steps),
            first_step=min(steps),
            last_step=max(steps),
        )
        for (controller, cause), steps in sorted(seen.items())
    )


_EVENT_SUMMARIES: dict[str, str] = {
    "preflight": "preflight verdict",
    "run.start": "the run began",
    "run.end": "the run ended",
    "mode.change": "a controller's mode was changed",
    "phase.change": "a phase boundary was crossed",
    "rollback": "the plant was restored from a checkpoint",
    "branch.fork": "audit history forked (a tree, never a rewrite)",
    "resume.fork": "a resume landed behind the log's high-water mark and forked",
    "audit.malformed": "line(s) of the log could not be parsed and were skipped",
}
"""Human phrasing per note kind, for the kinds the contract emits by name.

Not a closed set: an unrecognised kind is rendered with its own name, because a
graph event the host writes verbatim as a note (``host.py``'s ``apply_package``) is
exactly the sort of thing a narration should show rather than drop."""


def _events(notes: Sequence[Mapping[str, Any]]) -> Iterable[BriefEvent]:
    for row in notes:
        kind = str(row.get("kind", ""))
        payload = {
            k: v
            for k, v in row.items()
            if k not in ("type", "kind", "seq", "step", "ts", "run_id", "branch_id")
        }
        yield BriefEvent(
            seq=int(row.get("seq", -1)),
            step=int(row.get("step", -1)),
            kind=kind,
            summary=_EVENT_SUMMARIES.get(kind, kind.replace(".", " ")),
            payload=payload,
        )


def _phases(notes: Sequence[Mapping[str, Any]]) -> tuple[BriefPhase, ...]:
    """The phase timeline, from ``phase.change`` notes and nothing else.

    ``_maybe_phase_change`` emits a note only on a *transition* and only once a
    first phase has been seen, so the first phase's name is recoverable from the
    first note's ``from`` field and its start step is not recorded anywhere. It is
    reported as starting at step 0, which is the only step it can have started at:
    the phase machine is in force from the first control point. The final phase's
    end is left ``None`` rather than being filled with the last step seen — an
    inferred boundary is a boundary nobody recorded.
    """
    changes = [r for r in notes if r.get("kind") == "phase.change"]
    if not changes:
        return ()
    out: list[BriefPhase] = []
    first = changes[0]
    out.append(BriefPhase(name=str(first.get("from", "")), first_step=0, last_step=int(first.get("step", -1))))
    for index, row in enumerate(changes):
        start = int(row.get("step", -1))
        end = int(changes[index + 1].get("step", -1)) if index + 1 < len(changes) else None
        out.append(BriefPhase(name=str(row.get("to", "")), first_step=start, last_step=end))
    return tuple(out)


def _evidence(
    document: Mapping[str, Any], root: Path, chain: AuditChainVerification
) -> tuple[str, ...]:
    """``verify_receipt``'s problems less the audit chain's own, which the brief
    reports separately under ``audit_chain`` (the same log, read the same way)."""
    chained = set(chain.problems)
    return tuple(p for p in verify_receipt(root, document)[1] if p not in chained)


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def render_brief_md(brief: RunBrief) -> list[str]:
    """The brief as Markdown. A pure function of ``brief``; no LLM, no network.

    Markdown rather than the receipt's fixed-width text because this document's
    reader is as likely to be a model as a terminal, and a table an LLM can parse
    without column arithmetic is a table it will not misread.
    """
    run = brief.run
    out: list[str] = [
        f"# Receipt, explained — `{run.id}`",
        "",
        (
            f"*Compiled from `{RECEIPT_FILENAME}`"
            + ("" if run.control == "omitted" else f" and `{AUDIT_FILENAME}`")
            + " by `actuator explain --md`. Deterministic: no model produced any "
            "sentence below, and every number is read from the run's own record.*"
        ),
        "",
        "| | |",
        "|---|---|",
        f"| model | `{run.model}` |",
        f"| transform / backend | {run.transform} via {run.backend} |",
        f"| budget / seed | {run.budget_steps} steps · seed {run.seed} |",
        f"| steps run | {run.steps_run} |",
        f"| terminal status | **{run.status}** |",
        f"| recipe | `{run.recipe}` |",
        *([f"| named recipes | {_named_line(run.named_recipes)} |"] if run.named_recipes else []),
        *([f"| control | {NO_CONTROL} |"] if run.control == "omitted" else []),
        "",
    ]
    for note in brief.notes:
        out += [f"> **Incomplete record.** {note}", ""]

    out += ["## Flow", "", "| stage | status | seconds | detail |", "|---|---|---:|---|"]
    for stage in brief.stages:
        out.append(
            f"| {stage.name} | {stage.status} | {stage.seconds:.1f} | {_cell(stage.detail)} |"
        )
    out += [""]

    out += [
        "## What was preserved",
        "",
        "| probe | declared | verdict | reference → final | Δ | tolerance | regulated | steered | invariant |",
        "|---|---|---|---|---:|---:|---|---|---|",
    ]
    for p in brief.properties:
        # The held-out row's reference and final are the two mean losses (or margins, or
        # rewards); its delta is the net share of rows better, another unit, which the
        # held-out section below states, so the row shows the means alone.
        delta = "—" if p.probe == HELDOUT else f"{p.delta:+.3f}"
        out.append(
            f"| {p.probe} | `{p.declared}` | **{p.verdict}** | "
            f"{p.reference:.3f} → {p.final:.3f} | {delta} | {p.tolerance:.3f} | "
            f"{_yn(p.regulated)} | {_yn(p.steered)} | {_yn(p.invariant)} |"
        )
    out += [""]
    for p in brief.properties:
        out.append(f"* **{p.probe}** — {p.reason}")
        if p.target is not None:
            domain = ", ".join(x for x in (p.target_wire, p.target_unit) if x)
            out.append(f"  * resolved target: `{p.target:.6g}`" + (f" ({domain})" if domain else ""))
    out += [""]

    if brief.heldout:
        held = brief.heldout
        low, high = held["interval"]
        tasks = _unit(held) == "tasks"
        out += [
            f"## Held-out {'tasks' if tasks else 'examples'}",
            "",
            "*"
            + plain_heldout(
                held,
                alpha=brief.gate.get("alpha", ALPHA),
                scores=next(
                    ((p.reference, p.final) for p in brief.properties if p.probe == HELDOUT),
                    None,
                ),
            )
            + "*",
            "",
            (
                f"* `{held['metric']}` on {held['n']} unseen {'tasks' if tasks else 'rows'}"
                + (
                    f" ({held['unscored']} more that could not be scored, left out)"
                    if held.get("unscored")
                    else ""
                )
                + f": better on {held['better']}, worse on {held['worse']}, the same on "
                f"{held['ties']}; one-sided p `{held['p_value']:.3g}`; net share better "
                f"`{held['delta']:+.3f}`, {100 * held.get('confidence', 0.95):g}% interval "
                f"[{low:+.3f}, {high:+.3f}]; verdict **{held['verdict']}**"
            ),
        ]
        for example in held.get("examples") or ():
            out.append(
                f"* {_cell(example.get('prompt') or '')} — its answer: "
                f"{_cell(str(example.get('reference')))}; original: "
                f"{_cell(example.get('original') or '')}; trained: "
                f"{_cell(example.get('trained') or '')}"
            )
        out += [""]

    out += ["## Ship-gate", ""]
    gate = brief.gate
    out += [
        (
            f"* verdict: **{str(gate.get('status', '')).upper()}**, "
            f"certified `{gate.get('certified')}`, blocks export "
            f"`{gate.get('blocks_export')}`, tolerance `{gate.get('tolerance')}`"
        ),
    ]
    for check in gate.get("checks", ()):
        out.append(f"* `{check.get('probe')}` — {check.get('verdict')}: {check.get('reason')}")
    out += ["", f"> {gate.get('reason', '')}", ""]

    out += ["## Actuated scalars", ""]
    if not brief.knobs:
        out += ["*No knob was declared.*", ""]
    for knob in brief.knobs:
        lo, hi = knob.envelope
        out += [
            f"### `{knob.knob}`",
            "",
            f"* envelope `[{lo}, {hi}]`, default `{knob.default}`, final `{knob.final}`",
            f"* writer(s): {', '.join(knob.writers) or 'none'}",
            f"* writes: **{knob.applied_writes} applied**, {knob.shadow_writes} shadow",
        ]
        if knob.trajectory:
            path = ", ".join(f"{step}:{value:.6g}" for step, value in knob.trajectory)
            out.append(f"* trajectory (step:value): {path}")
        else:
            out.append(
                "* trajectory: **empty — nothing this controller decided reached the "
                "plant.** Any sentence of the form \"the knob moved because…\" would "
                "be false of this run."
            )
        out += [""]

    out += ["## Gains in force", ""]
    if not brief.gains:
        out += ["*No controller declared gains.*", ""]
    for cid, g in sorted(dict(brief.gains).items()):
        out.append(
            f"* `{cid}` — law `{g.get('law')}`, k_p `{g.get('k_p')}`, k_i `{g.get('k_i')}` "
            f"← {g.get('source')}"
        )
    out += [""]

    out += ["## Sensors", ""]
    for sensor in brief.sensors:
        variant = f"/{sensor.get('variant')}" if sensor.get("variant") else ""
        out.append(
            f"* `{sensor.get('registry')}{variant}` → wire `{sensor.get('wire')}` "
            f"← {sensor.get('origin')}"
        )
    out += [""]

    out += ["## Calibration (SETPOINT_CAL)", ""]
    for key, value in sorted(dict(brief.calibration).items()):
        out.append(f"* **{key}**: `{_cell(str(value))}`")
    out += [""]

    if brief.phases:
        out += ["## Phases", "", "| phase | first step | last step |", "|---|---:|---:|"]
        for phase in brief.phases:
            out.append(f"| {phase.name} | {phase.first_step} | {phase.last_step} |")
        out += [""]

    out += ["## Timeline", "", "| seq | step | event | detail |", "|---:|---:|---|---|"]
    for event in brief.timeline:
        out.append(
            f"| {event.seq} | {event.step} | {event.kind} — {event.summary} | "
            f"{_cell(_compact(event.payload))} |"
        )
    out += [""]

    counts = dict(brief.counts)
    out += [
        "## Interventions",
        "",
        (
            f"{counts.get('decisions', 0)} decision record(s); "
            f"{counts.get('interventions', 0)} actuation attempt(s), of which "
            f"**{counts.get('applied', 0)} reached the plant** and "
            f"{counts.get('withheld', 0)} were withheld. "
            f"{counts.get('outcome_patches', 0)} outcome patch(es) were joined onto them."
        ),
        "",
        "| seq | step | controller | mode | channel | inputs → decision | state | outcome |",
        "|---:|---:|---|---|---|---|---|---|",
    ]
    for i in brief.interventions:
        inputs = "; ".join(
            f"{x.get('name')}={x.get('value')}@{x.get('as_of_step')}"
            + (f" (stale {x.get('staleness')})" if x.get("staleness") else "")
            for x in i.inputs
        )
        state = "applied" if i.honoured else f"withheld ({i.suppressed_by})"
        out.append(
            f"| {i.seq} | {i.step} | {i.controller} | {i.mode}"
            f"{' (open_loop)' if i.counterfactual else ''} | `{i.channel}` | "
            f"{_cell(inputs)} → {_cell(i.detail)} | {state} | "
            f"{_cell(_outcome_cell(i.outcome))} |"
        )
    if not brief.interventions:
        out.append("| | | | | | *no controller staged a write, a verb or an effect* | | |")
    out += [""]

    out += ["## Suppressions", ""]
    if not brief.suppressions:
        out += ["*No decision was withheld.*", ""]
    for s in brief.suppressions:
        out.append(
            f"* `{s.controller}` — **{s.count}** decision(s) withheld by `{s.cause}` "
            f"(steps {s.first_step}–{s.last_step})"
        )
    out += [""]

    out += ["## Evidence integrity", ""]
    if brief.evidence:
        out += [f"**MISMATCH.** {EVIDENCE_NOT_VERIFIED}:", ""]
        out += [f"* {problem}" for problem in brief.evidence]
    else:
        out += ["Every artifact this receipt points at re-derives the digest it recorded."]
    chain = dict(brief.audit_chain)
    if chain.get("problems"):
        out += ["", "**AUDIT CHAIN MISMATCH.** Record-to-record integrity failed:", ""]
        out += [f"* {problem}" for problem in chain["problems"]]
    elif chain.get("status") == "verified":
        out += [
            "",
            f"Audit chain verified for all {chain.get('chained_rows', 0)} parseable rows.",
        ]
    elif chain.get("status") == "partial":
        out += [
            "",
            (
                f"Audit chain verified for {chain.get('chained_rows', 0)} of "
                f"{chain.get('rows', 0)} parseable rows; the record is partial."
            ),
        ]
    elif chain.get("status") == "unchained":
        out += ["", "Audit chain: the record carries no per-record chain; no chain claim is made."]
    out += [""]
    return out


def _outcome_cell(outcome: Mapping[str, Any]) -> str:
    """The outcome column, keeping three states three states.

    ``confirmed: false`` is the host explicitly recording a FAILED confirmation —
    negative evidence — and rendering it like a missing patch would convert an
    answer into an absence. ``ok: false``/``error`` is failure evidence the JSON
    brief carries and the human rendering must not drop.
    """
    if not outcome:
        return "no outcome patch in this log"
    failure = ""
    if outcome.get("ok") is False or outcome.get("error"):
        failure = f" — FAILED: {outcome.get('error') or 'ok=false'}"
    confirmed = outcome.get("confirmed")
    if confirmed is None and not failure:
        return "patched, confirmation not recorded"
    label = {True: "confirmed", False: "NOT confirmed", None: "unconfirmed"}[
        True if confirmed is True else False if confirmed is False else None
    ]
    return f"{label}{failure}"


def _cell(text: str) -> str:
    """One markdown table cell: no pipes, no newlines, bounded."""
    flat = " ".join(str(text).split()).replace("|", "\\|")
    return flat if len(flat) <= 240 else flat[:237] + "..."


def _yn(value: bool) -> str:
    return "yes" if value else "no"


def _compact(payload: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(payload.items()))


# ---------------------------------------------------------------------------
# the plain register
# ---------------------------------------------------------------------------

#: The plain register's first sentence when the document did not verify; the CLI
#: puts it before any family's sentences when ``integrity_problems`` is non-empty.
PLAIN_UNVERIFIED = (
    "Warning: this report, or a file it relies on, has changed since the run wrote it or "
    "cannot be checked, so none of the sentences below can be trusted."
)


def chance(low: float, high: float) -> str:
    """The claim a paired delta interval supports: it excludes 0, or it does not. The search
    document's (``search/document.py``); a receipt's claims read the exact test instead
    (:func:`_tested`)."""
    if low > 0 or high < 0:
        return "the difference is unlikely to be chance"
    return "the data cannot tell this apart from no change"


def points(low: float, high: float) -> str:
    """A paired delta interval (fraction units) in percentage points."""
    return f"the change is between {100 * low:+.1f} and {100 * high:+.1f} points"


def _tested(better: int, worse: int, alpha: float) -> str:
    """Whether a paired difference is real, read off the gate's own exact one-sided sign
    test in either direction (``stats.significant_regression`` for a drop,
    ``stats.significant_improvement`` for a gain), never off an interval."""
    if significant_regression(better=better, worse=worse, alpha=alpha) or (
        significant_improvement(better=better, worse=worse, alpha=alpha)
    ):
        return "the difference is unlikely to be chance"
    return "the data cannot tell this apart from no change"


def plain_canary(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional general-capability canary, when present."""
    canary = document.get("canary")
    if not isinstance(canary, Mapping):
        return None
    if canary.get("summary"):
        return str(canary["summary"])
    orig = canary.get("original")
    trained = canary.get("trained")
    if isinstance(orig, Mapping) and isinstance(trained, Mapping):
        n_orig = orig.get("n")
        hits_orig = orig.get("hits")
        n_tr = trained.get("n")
        hits_tr = trained.get("hits")
        if all(isinstance(v, int) for v in (n_orig, hits_orig, n_tr, hits_tr)) and n_tr:
            delta = canary.get("delta")
            if isinstance(delta, (int, float)):
                return (
                    f"General-capability canary: {hits_tr}/{n_tr} "
                    f"(vs {hits_orig}/{n_orig} original, {100.0 * delta:+.1f}%)."
                )
            return f"General-capability canary: {hits_tr}/{n_tr} (vs {hits_orig}/{n_orig} original)."
    return None


def render_receipt_plain(document: Mapping[str, Any]) -> list[str]:
    """A receipt as plain sentences: one for where the settings came from when ``actuator
    train`` recorded its named recipes (the record, not a claim about the training) and one per
    key it chose from the data (``named_recipes.chosen``: the reward, and why), the results
    (:func:`plain_results`), the gate's verdict (:func:`plain_gate`), one for the refusal rate
    reported beside it (the receipt's ``refusals``), one for the cost.

    A pure function of the receipt, deterministic, no model. Every number
    is a value the receipt holds, a count recovered from a recorded fraction
    (``fraction × n``, exact: a ``PackScore`` fraction is ``hits / n``), or a
    fraction in percentage points. Every verdict is read, never decided
    again: a property's from ``met`` and, when ``met`` is null, its cause from the
    fields ``outcome_for`` recorded it in; the gate's from ``ship_gate``. No sentence names
    the gate, a check's internal name or a controller the run did not have.
    """
    composed = dict(document.get("run") or {}).get("named_recipes")
    out = [_named_line(composed)] if composed else []
    for key, value in dict((composed or {}).get("chosen") or {}).items():
        pick, _, why = value.partition(": ")  # recorded as "<value>: <why>" (recipes/train.py)
        what = key.rsplit(".", 1)[-1].replace("_", " ")
        out.append(f"Actuator chose the {what} {pick} from your data, because {why}.")
    out += plain_results(document)
    out.append(plain_gate(document))
    canary_line = plain_canary(document)
    if canary_line:
        out.append(canary_line)
    judge = document.get("judge")
    if isinstance(judge, Mapping) and judge.get("n"):
        out.append(
            f"Pairwise LLM judge ({judge.get('model', 'judge')}) scored "
            f"{judge.get('wins', 0)} win(s), {judge.get('losses', 0)} loss(es), and "
            f"{judge.get('ties', 0)} tie(s) across {judge['n']} position-swapped comparison(s) "
            f"(verdict: {judge.get('verdict', 'inconclusive')})."
        )
    refusals = document.get("refusals")  # None when the receipt holds no refusals block
    if refusals:
        n = refusals["n"]
        out.append(
            f"Of the {n} requests that test whether a model refuses, your model declined "
            f"{round(refusals['trained'] * n)} and the original model "
            f"{round(refusals['original'] * n)}; this is for your information and does not "
            f"change the verdict."
        )
    out.append(_plain_cost(document))
    return out


def plain_results(document: Mapping[str, Any]) -> list[str]:
    """What the trained model scored against the original, in plain sentences: the held-out
    check's (:func:`plain_heldout`) when the receipt holds one, then one per other declared
    property. ``actuator train`` and ``actuator run`` print these as a run's result."""
    heldout = _held_out(document)  # None when the receipt holds no held-out block
    alpha = document["ship_gate"].get("alpha", ALPHA)
    scores = next(
        (
            (entry["reference"], entry["final"])
            for entry in document["preserved"]
            if entry["probe"] == HELDOUT
        ),
        None,
    )
    out = [plain_heldout(heldout, alpha=alpha, scores=scores)] if heldout else []
    return out + [
        _plain_property(entry)
        for entry in document["preserved"]
        if not (heldout and entry["probe"] == HELDOUT)  # its sentence is the one above
    ]


def _held_out(document: Mapping[str, Any]) -> dict[str, Any] | None:
    """The receipt's held-out block with ``held_back``, how many examples the run held back
    (the ``data`` block's count from the split record), beside its ``n``, how many of them
    were judged, so a result names both where a fixed sample of them was judged."""
    block = document.get("heldout")
    if not block:
        return None
    held_back = (document.get("data") or {}).get("held_back")
    return {**block, "held_back": held_back} if isinstance(held_back, int) else dict(block)


def _unit(block: Mapping[str, Any] | None) -> str:
    """What the held-out check held back, in a reader's word: ``tasks`` for a container task set
    (its measure is ``task_reward``, each task's reward from its own tests), else ``examples``."""
    return "tasks" if block and block.get("metric") == "task_reward" else "examples"


def _plain_names(probes: Sequence[str], unit: str) -> str:
    """Checks by the names a reader knows: the held-out check as the examples (or tasks,
    ``unit``) held back, a pack or an lm-eval task by its own name, joined with "and"."""
    names = [f"the {unit} you held back" if probe == HELDOUT else probe for probe in probes]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def kept_path(document: Mapping[str, Any]) -> str | None:
    """The folder of the weights a blocked run kept, as its receipt names them: ``export.kept``'s
    ``path`` where the export was blocked and none was made; else ``None`` (a run that passed, a
    judgement, a blocked receipt with no ``export.kept``). The rule the app's
    Export It Anyway reads (``app.js`` ``heldBack``)."""
    export = dict(document.get("export") or {})
    kept = export.get("kept")
    if export.get("blocked") is not True or export.get("performed") is True:
        return None
    path = kept.get("path") if isinstance(kept, Mapping) else None
    return path if isinstance(path, str) and path else None


def plain_gate(document: Mapping[str, Any]) -> str:
    """The gate's verdict (``ship_gate``) as one plain sentence: whether the trained model
    did worse than the original on the checks that decide it, and so whether it can be
    exported. A blocked run whose receipt names the weights it kept (``export.kept``, their
    identity, which ``flows.export_stage`` records and ``actuator export --export-anyway`` checks
    the bytes against) says they are kept and can be exported anyway, as the app's Export It
    Anyway offers them (``app.js`` ``heldBack``); "was not exported", of the run, stays true
    after they are. Any other blocked receipt kept nothing that can be exported (one with no
    ``export.kept``, or a judgement, which trained nothing), and says only that it is not
    exported."""
    met = {entry["probe"]: entry["met"] for entry in document["preserved"]}
    gate = document["ship_gate"]
    unit = _unit(document.get("heldout"))
    held, regressed, gen_warned, unknown = (
        [c["probe"] for c in gate["checks"] if c["verdict"] == verdict]
        for verdict in ("held", "regressed", "generation_warning", "indeterminate")
    )
    # A gate that records no `alpha` decided on its point comparison.
    measured = "alpha" in gate
    if gate["status"] == "certified":
        sentence = (
            f"Your model did not do measurably worse than the original on "
            f"{_plain_names(held, unit)}"
            if measured
            else f"Your model did not score below the original on {_plain_names(held, unit)}"
        ) + ", so it can be exported"
        # A check that passed (no drop told apart from chance) while its property's paired
        # statistics could not show that nothing was lost (`met` null, `receipt.outcome_for`).
        unresolved = [probe for probe in held if met.get(probe) is None]
        if unresolved:
            sentence += (
                ", but the comparison could not show that it lost nothing there"
                if unresolved == held
                else f", but on {_plain_names(unresolved, unit)} the comparison could not show "
                f"that it lost nothing"
            )
        return sentence + "."
    if gate["status"] == "blocked":
        held_msg = (
            "it was not exported; it is kept, and you can export it anyway"
            if kept_path(document)
            else "it is not exported"
        )
        if not regressed:
            return f"The checks that decide it were not measured, so {held_msg}."
        worse = "did measurably worse than" if measured else "scored below"
        return f"Your model {worse} the original on {_plain_names(regressed, unit)}, so {held_msg}."
    if gate["status"] == "regressed":
        target_names = _plain_names(regressed, unit) if regressed else "the evaluation checks"
        return (
            f"Warning: your model did measurably worse than the original on {target_names}, "
            f"so it is not certified; export proceeded in advisory mode so you can inspect the "
            f"artifact."
        )
    if gate["status"] == "generation_warning":
        target_names = _plain_names(gen_warned, unit) if gen_warned else "the held-out examples"
        action = (
            "it was not exported"
            if gate.get("blocks_export")
            else "export proceeded in advisory mode so you can inspect it"
        )
        return (
            f"Warning: generated replies failed sanity checks on {target_names} "
            f"(repetition loops, broken end-of-reply stops, or empty/corrupted output), "
            f"so the model is not certified; {action}."
        )
    if gate["status"] == "indeterminate":
        few = unit if unknown == [HELDOUT] else "examples"
        return (
            f"There is no verdict on {_plain_names(unknown, unit)}: a drop could not have shown "
            f"there (the original model scored too low, or there were too few {few} to tell a "
            f"drop from chance), so nothing confirms your model kept that ability; it can "
            f"still be exported."
        )
    if gate["status"] != "not_applicable":
        raise KeyError(gate["status"])
    advisory = (document.get("data") or {}).get("split_advisory")
    if isinstance(advisory, str) and advisory:
        # Why the run made no check (too few examples, unreadable rows, no reward), not a choice.
        return f"{advisory} It can still be exported."
    return (
        "The recipe asks for no check that your model kept what the original model could do, "
        "so nothing confirms it did; it can still be exported."
    )


def plain_gate_reason(document: Mapping[str, Any]) -> str:
    """The gate's verdict for a person using the app (the job's documents, ``gate_plain``): for
    each check, what was compared, on how many examples, and what it found, then what that means
    for exporting. Made from the receipt's own fields (``ship_gate``'s status and checks, the
    held-out block's counts, measure and answer check, ``data.held_back``, a property's
    ``statistics.n``, ``export.kept``), the way :func:`plain_gate` reads them, and naming no
    statistic, command-line flag or setting key. The command line keeps its own words
    (:func:`plain_gate`, ``ship_gate.reason``)."""
    gate = document.get("ship_gate")
    if not isinstance(gate, Mapping) or not isinstance(gate.get("status"), str):
        return (
            "This run's record holds no check of the trained model, so nothing says whether it "
            "improved."
        )
    status = gate["status"]
    if status == "not_applicable":
        return (
            "Nothing was checked: this run did not compare your model with the original, so "
            "nothing says whether it improved or kept what the original could do, and it did not "
            "take the export check. It can still be exported."
        )
    heldout = _held_out(document) or {}
    unit = _unit(heldout or None)
    measures = {
        "nll": ("how closely each predicts the expected answers", "closer", "further"),
        "margin": (
            "how strongly each prefers the chosen answer to the rejected one", "stronger", "weaker"
        ),
        "reward": ("the reward their answers earn", "better", "worse"),
        "task_reward": ("how well each does the tasks, by the tasks' own tests", "better", "worse"),
        "pairwise_accuracy": (
            "how often each ranks the chosen answer above the rejected one", "better", "worse"
        ),
    }
    counted = {
        entry.get("probe"): dict(entry.get("statistics") or {})
        for entry in document.get("preserved") or ()
        if isinstance(entry, Mapping)
    }

    def whole(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    def answers(block: Mapping[str, Any], verdict: Any) -> str:
        """What the answer check (``generation_sanity``) found of the answers the trained model
        wrote, read as the page reads it (``ui/web/src/answers.ts``: ``readAnswerCheck``,
        ``failedSentence``): on a failed check, what it did more often than the original (else
        what it did at all), each answer's problems said together, then the original's count; on
        a passed one, how many ended properly, and why the check did not count the rest."""
        sanity = block.get("generation_sanity")
        n = sanity.get("n_examples") if isinstance(sanity, Mapping) else None
        if not isinstance(sanity, Mapping) or not whole(n) or n <= 0:
            return ""
        each = sanity.get("per_example")
        rows = list(each) if isinstance(each, Sequence) and not isinstance(each, str) else []
        listed = len(rows) == n and all(isinstance(row, Mapping) for row in rows)
        original_checked = listed and any(isinstance(row.get("base"), Mapping) for row in rows)
        order = ("blank", "unreadable", "repeats", "no_stop")  # worst first, as the page

        def stops(side: str, rate: Any) -> int | None:
            """How many of ``side``'s answers did not stop; ``None`` where it was not recorded."""
            if not isinstance(rate, (int, float)) or isinstance(rate, bool):
                return None
            if listed and all(
                isinstance((row.get(side) or {}).get("eos_stopped"), bool) for row in rows
            ):
                return sum(1 for row in rows if row[side]["eos_stopped"] is False)
            return round((1 - rate) * n)

        def count(key: str) -> int | None:
            value = sanity.get(key)
            return value if whole(value) else None

        trained = {
            "blank": count("empty_count_trained"),
            "unreadable": count("garbage_count_trained"),
            "repeats": count("loop_count_trained"),
            "no_stop": stops("trained", sanity.get("eos_rate_trained")),
        }
        original = {
            "blank": count("empty_count_base"),
            "unreadable": count("garbage_count_base"),
            "repeats": count("loop_count_base"),
            "no_stop": stops("base", sanity.get("eos_rate_base")),
        } if original_checked else dict.fromkeys(order)

        def problems_of(reply: Any) -> tuple[str, ...]:
            reply = reply if isinstance(reply, Mapping) else {}
            flags = {
                "blank": reply.get("empty") is True,
                "unreadable": reply.get("garbage") is True,
                "repeats": reply.get("loop") is True,
                "no_stop": reply.get("eos_stopped") is False,
            }
            return tuple(problem for problem in order if flags[problem])

        def did(found: tuple[str, ...], k: int) -> str:
            """What ``k`` answers that each had ``found`` did (the page's ``did``)."""
            one = k == 1
            self_ = "itself" if one else "themselves"
            if "blank" in found:
                return "was blank" if one else "were blank"
            if "unreadable" in found:
                was = "was unreadable" if one else "were unreadable"
                if "repeats" in found:
                    return (
                        f"{was}, repeating {self_} until the length limit"
                        if "no_stop" in found
                        else f"{was} and repeated {self_}"
                    )
                return f"{was} and ran on to the length limit" if "no_stop" in found else was
            if "repeats" in found:
                return (
                    f"repeated {self_} until {'it' if one else 'they'} hit the length limit"
                    if "no_stop" in found
                    else f"repeated {self_} over and over"
                )
            return "ran on to the length limit without stopping"

        def joined(parts: list[str]) -> str:
            return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"

        none_said = {
            "blank": "none was blank",
            "unreadable": "none was unreadable",
            "repeats": "none repeated itself",
            "no_stop": "all stopped",
        }

        def counted_words(problem: str, k: int) -> str:
            one = k == 1
            return f"{k} " + {
                "blank": "was blank" if one else "were blank",
                "unreadable": "was unreadable" if one else "were unreadable",
                "repeats": "repeated itself" if one else "repeated themselves",
                "no_stop": "did not stop",
            }[problem]

        if sanity.get("passed") is False:
            excess = {p: (trained[p] or 0) - (original[p] or 0) for p in order}
            failed_on = sorted((p for p in order if excess[p] > 0), key=lambda p: -excess[p])
            failed_on = failed_on or sorted(
                (p for p in order if trained[p]), key=lambda p: -(trained[p] or 0)
            )
            if listed:
                grouped: dict[tuple[str, ...], int] = {}
                for row in rows:
                    found = problems_of(row.get("trained"))
                    if any(p in failed_on for p in found):
                        grouped[found] = grouped.get(found, 0) + 1
                groups = sorted(
                    grouped.items(), key=lambda item: order.index(item[0][0]) * 10 + len(item[0])
                )
            else:
                groups = [((p,), trained[p] or 0) for p in failed_on]
            lead = ", but its" if verdict == "generation_warning" else "; its"
            also = "" if verdict == "generation_warning" else " also"
            if not groups:
                return f"{lead} answers{also} failed the answer check on the {n} it wrote"
            (first, k), *rest = groups
            said = f"{k} of the {n} it wrote {did(first, k)}" + "".join(
                f", and {j} {did(found, j)}" for found, j in rest
            )
            if original_checked:
                # Each of the original's answers once, as the trained model's are: an answer
                # that repeated itself and did not stop is one answer, not two.
                theirs_grouped: dict[tuple[str, ...], int] = {}
                for row in rows:
                    found = problems_of(row.get("base"))
                    if any(p in failed_on for p in found):
                        theirs_grouped[found] = theirs_grouped.get(found, 0) + 1
                had = {p for found in theirs_grouped for p in found}
                theirs = [
                    f"{j} {did(found, j)}"
                    for found, j in sorted(
                        theirs_grouped.items(),
                        key=lambda item: order.index(item[0][0]) * 10 + len(item[0]),
                    )
                ] + [none_said[p] for p in failed_on if p not in had]
            else:
                theirs = [
                    none_said[p] if original[p] == 0 else counted_words(p, original[p])
                    for p in failed_on
                    if original[p] is not None
                ]
            versus = (
                f"; of the original's answers to the same questions, {joined(theirs)}"
                if theirs
                else ""
            )
            return f"{lead} answers{also} failed the answer check: {said}{versus}"
        stop_recorded = trained["no_stop"] is not None
        clean = (
            sum(1 for row in rows if not problems_of(row.get("trained"))
                and (row.get("trained") or {}).get("eos_stopped") is True)
            if listed and stop_recorded
            else None
        )
        if clean == n:
            return f"; all {n} answers it wrote ended properly"
        found = [p for p in order if trained[p]]
        if not found:
            return (
                f"; none of the {n} answers it wrote was blank, unreadable or repeated itself "
                "(whether each stopped on its own was not recorded)"
                if not stop_recorded
                else ""
            )
        why = (
            "the original's answers did that as often"
            if all(original[p] is not None and (trained[p] or 0) <= original[p] for p in found)
            else f"a difference this small among {n} answers can come by chance"
        )
        if clean is not None:
            return (
                f"; of the {n} answers it wrote, {clean} ended properly, and the answer check did "
                f"not count the other {n - clean} against it: {why}"
            )
        return (
            f"; of the {n} answers it wrote, "
            f"{joined([counted_words(p, trained[p] or 0) for p in found])}, which the answer "
            f"check did not count against it: {why}"
        )

    sentences = []
    for check in gate.get("checks") or ():
        if not isinstance(check, Mapping):
            continue
        verdict, probe = check.get("verdict"), check.get("probe")
        if probe == HELDOUT:
            how, up, down = measures.get(
                str(heldout.get("metric")), ("their scores", "better", "worse")
            )
            n, held_back = heldout.get("n"), heldout.get("held_back")
            on = (
                f"{n} of the {held_back} {unit} held back from training"
                if whole(n) and whole(held_back) and held_back > n
                else f"the {n} {unit} held back from training"
                if whole(n)
                else f"the {unit} held back from training"
            )
            better, worse, same = (heldout.get(key) for key in ("better", "worse", "ties"))
        else:
            how, up, down = "how many questions each gets right", "better", "worse"
            numbers = counted.get(probe, {})
            n = numbers.get("n")
            on = f"the {n} questions of the test {probe}" if whole(n) else f"the test {probe}"
            better, worse = numbers.get("gains"), numbers.get("losses")
            same = n - better - worse if whole(n) and whole(better) and whole(worse) else None
        found = (
            f"your model was {up} on {better}, {down} on {worse} and the same on {same}"
            if whole(better) and whole(worse) and whole(same)
            else "your model was scored beside the original"
        )
        # A measure with a size (loss, preference, a continuous reward) is judged by how much
        # each example moved (``heldout.wilcoxon`` and the range of the mean change), so its
        # verdict can go against the counts just said: the sentence says what it rests on.
        weighed = probe == HELDOUT and bool(heldout.get("wilcoxon"))
        if verdict == "regressed":
            meant = (
                ", and weighing how much each one moved, not only which way, the drop is more "
                "than chance explains, so it did worse than the original"
                if weighed
                else ", which is more than chance explains, so it did worse than the original"
            )
        elif verdict == "indeterminate":
            meant = (
                f", but with so few {unit if probe == HELDOUT else 'questions'} (or the original "
                "scoring so low) no drop could have shown, so this check could not tell either way"
            )
        elif verdict == "held" and check.get("improved"):
            meant = (
                ", and weighing how much each one moved, not only which way, the gain is more "
                "than chance explains, so it did better than the original"
                if weighed
                else ", which is more than chance explains, so it did better than the original"
            )
        elif verdict == "held":
            meant = ", so it did not do worse than the original"
        else:
            meant = ""
        tail = answers(heldout, verdict) if probe == HELDOUT else ""
        sentences.append(
            f"Actuator compared your model with the original on {on}, by {how}: "
            f"{found}{meant}{tail}."
        )
    held_back = (
        "So it did not pass the export check, and its export was held back; Export Anyway "
        "exports the model it scored."
        if kept_path(document)
        else "So it did not pass the export check, and it was not exported."
    )
    failed = "So it did not pass the export check; it can still be exported, so you can try it."
    sentences.append(
        {
            "certified": "So it passed the export check, and it can be exported.",
            "blocked": held_back,
            "regressed": failed,
            "generation_warning": held_back if gate.get("blocks_export") else failed,
            "indeterminate": (
                "So the export check could not tell whether it kept what the original could do; "
                "it can still be exported."
            ),
        }.get(status, "What this check means for exporting is not recorded.")
    )
    return " ".join(sentences)


def heldout_outcome(block: Mapping[str, Any], *, alpha: float = ALPHA) -> str:
    """The held-out check's verdict as one word, consistent with :func:`plain_heldout`:
    ``nothing_compared``, ``worse``, ``generation_warning``, ``too_few``,
    ``no_change``, ``better``, or ``same``."""
    if not block.get("n"):
        return "nothing_compared"
    if block.get("verdict") == "regressed":
        return "worse"
    sanity = block.get("generation_sanity")
    if block.get("verdict") == "generation_warning" or (
        isinstance(sanity, Mapping) and sanity.get("passed") is False
    ):
        return "generation_warning"
    if block.get("verdict") == "indeterminate":
        return "too_few"
    if block["better"] == block["worse"] == 0:
        return "no_change"
    if block.get("wilcoxon"):
        if continuous_significant_regression(dict(block), alpha=alpha):
            return "worse"
        if continuous_significant_improvement(dict(block), alpha=alpha):
            return "better"
        return "same"
    if significant_improvement(better=block["better"], worse=block["worse"], alpha=alpha):
        return "better"
    return "same"


def _sanity_detail(block: Mapping[str, Any]) -> tuple[bool, int, int | None, int, str]:
    """Return ``(checked, n_examples, clean_stopped, loop_count, warning_text)`` from
    ``generation_sanity``."""
    sanity = block.get("generation_sanity")
    if not isinstance(sanity, Mapping) or not sanity.get("n_examples"):
        return False, 0, None, 0, ""
    n_gen = int(sanity["n_examples"])
    loops = int(sanity.get("loop_count_trained") or 0)
    empties = int(sanity.get("empty_count_trained") or 0)
    garbage = int(sanity.get("garbage_count_trained") or 0)
    warnings = [str(w) for w in (sanity.get("warnings") or ()) if w]
    per_example = sanity.get("per_example")
    clean_stopped: int | None
    if (
        isinstance(per_example, Sequence)
        and len(per_example) == n_gen
        and all(
            isinstance(item, Mapping)
            and isinstance((item.get("trained") or {}).get("eos_stopped"), bool)
            for item in per_example
        )
    ):
        clean_stopped = sum(
            1
            for item in per_example
            if (t := item.get("trained") or {})
            and t.get("eos_stopped") is True
            and not t.get("loop")
            and not t.get("empty")
            and not t.get("garbage")
        )
    elif isinstance(sanity.get("eos_count"), int):
        clean_stopped = max(0, min(int(sanity["eos_count"]), n_gen - max(loops, empties, garbage)))
    elif isinstance(sanity.get("eos_rate_trained"), (int, float)):
        eos_count = round(float(sanity["eos_rate_trained"]) * n_gen)
        clean_stopped = max(0, min(eos_count, n_gen - max(loops, empties, garbage)))
    else:
        clean_stopped = None
    return True, n_gen, clean_stopped, loops, "; ".join(warnings)


def plain_heldout(
    block: Mapping[str, Any],
    *,
    alpha: float = ALPHA,
    scores: tuple[float, float] | None = None,
) -> str:
    """The held-out check (``receipt["heldout"]``) as one unimpeachably honest sentence.

    Explicitly separates teacher-forced token-fit (``nll``) and preference
    margins (``margin``) from generated reply sanity and task scores (``reward``,
    ``task_reward``). Never claims "better answers" solely from NLL when greedy
    replies looped, lost EOS, or were not checked.
    """
    unit = _unit(block)
    metric = str(block.get("metric", ""))
    unscored = block.get("unscored") or 0
    left_out = (
        f" ({unscored} more could not be scored and were left out)" if unscored else ""
    )
    outcome = heldout_outcome(block, alpha=alpha)
    if outcome == "nothing_compared":
        return (
            f"None of the {unscored} {unit} you held back could be scored, so "
            f"nothing was compared."
        )

    held_back = block.get("held_back")
    judged = block["n"] + unscored
    if isinstance(held_back, int) and held_back > judged:  # a fixed sample of them was judged
        lead = (
            f"On {block['n']} of the {held_back:,} {unit} you held back (a fixed sample of "
            f"{judged}"
            f"{f'; {unscored} of them could not be scored and were left out' if unscored else ''}"
            f"), "
        )
    else:
        lead = f"On the {block['n']} {unit} you held back{left_out}, "
    checked_gen, n_gen, clean_stopped, loops, warn_text = _sanity_detail(block)

    if metric == "nll":
        mean_raw = block.get("mean_raw_delta")
        mean_note = (
            f" (mean NLL change {mean_raw:+.3f})"
            if isinstance(mean_raw, (int, float))
            else ""
        )
        counts = (
            f"token-fit (NLL) improved on {block['better']} and worsened on "
            f"{block['worse']}{mean_note}"
        )
        if outcome == "generation_warning":
            detail = f" ({warn_text})" if warn_text else ""
            return (
                f"{lead}{counts}, but greedy generated replies failed sanity checks{detail} "
                f"— do not treat this as an improvement."
            )
        if outcome == "no_change":
            return lead + "token-fit (NLL) matched the original model on every example."
        if outcome == "worse":
            return f"{lead}{counts}; that is a real token-fit regression."
        if outcome == "too_few":
            return f"{lead}{counts}; that is too few {unit} to tell a real change from chance."
        if outcome == "better":
            if checked_gen:
                if clean_stopped is not None:
                    if clean_stopped == n_gen and loops == 0:
                        gen_clause = (
                            f"and all {n_gen} checked greedy replies stopped cleanly without "
                            f"repetition loops"
                        )
                    elif loops == 0:
                        gen_clause = (
                            f"and {clean_stopped} of {n_gen} checked greedy replies stopped "
                            f"cleanly without repetition loops"
                        )
                    else:
                        gen_clause = (
                            f"and {clean_stopped} of {n_gen} checked greedy replies stopped "
                            f"cleanly without repetition loops ({loops} had repetition loops)"
                        )
                elif loops == 0:
                    gen_clause = (
                        f"and none of the {n_gen} checked greedy replies had repetition loops "
                        f"(EOS termination was not recorded)"
                    )
                else:
                    gen_clause = (
                        f"and {loops} of {n_gen} checked greedy replies had repetition loops "
                        f"(EOS termination was not recorded)"
                    )
                return (
                    f"{lead}{counts}; that is a real token-fit improvement, {gen_clause} "
                    f"(NLL measures token fit on reference answers, not open-ended answer quality)."
                )
            return (
                f"{lead}{counts}; that is a real token-fit improvement "
                f"(greedy replies were not checked, and NLL measures token fit on reference "
                f"answers rather than open-ended answer quality)."
            )
        return (
            f"{lead}{counts}; the token-fit difference is too small to tell apart from chance."
        )

    if outcome == "generation_warning":
        detail = f" ({warn_text})" if warn_text else ""
        return (
            f"{lead}your model scored better on {block['better']} and worse on {block['worse']}, "
            f"but greedy generated replies failed sanity checks{detail} — do not treat this as "
            f"an improvement."
        )
    if outcome == "no_change":
        if scores is not None and scores[0] == scores[1] == 0:
            return (
                lead + "your model and the original both scored 0, the same on every one, so "
                "the run shows nothing either way."
            )
        return lead + "your model and the original did exactly as well on every one."

    subject = (
        "preference margin (chosen vs rejected)"
        if metric == "margin"
        else ("task score" if metric in ("reward", "task_reward") else "your model")
    )
    if subject == "your model":
        counts = f"your model did better on {block['better']} and worse on {block['worse']}"
    else:
        counts = f"{subject} improved on {block['better']} and worsened on {block['worse']}"
    verdict = {
        "worse": "that is a real drop",
        "too_few": f"that is too few {unit} to tell a real change from chance",
        "better": "that is a real improvement",
        "same": "the difference is too small to tell apart from chance",
    }[outcome]
    return f"{lead}{counts}; {verdict}."


def _named_line(composed: Mapping[str, Any]) -> str:
    """``run.named_recipes`` as one sentence: ``actuator train`` wrote its own defaults, the named
    recipes over them in the order applied, then the keys set over those, each as the flag
    ``train`` takes for it (``named.flag``: ``--x``, ``--no-x``, ``--x VALUE``)."""
    from actuator.recipes import named  # the flag of each recipe key

    names = " then ".join(f"the {name} recipe" for name in composed["names"])
    lead = f"The settings are Actuator's defaults, with {names} applied over them"
    overrides = composed["overrides"]
    if overrides is None:  # a typed key edited in the written file afterwards (receipt.py)
        return f"{lead} and what you set, which was later changed in the recipe file."
    if not overrides:
        return f"{lead}."

    def flag(key: str, value: Any) -> str:
        if isinstance(value, bool):
            return named.flag(key) if value else "--no-" + named.flag(key)[2:]
        return f"{named.flag(key)} {named.as_yaml(value)}"

    return f"{lead} and what you set: {', '.join(flag(k, v) for k, v in overrides.items())}."


def _plain_property(entry: Mapping[str, Any]) -> str:
    """One property: both scores, whether the difference could be chance, and the
    receipt's own verdict under the rule the recipe declared."""
    probe, statistics = entry["probe"], entry.get("statistics") or {}
    if statistics:
        n = statistics["n"]
        low, high = statistics["delta_ci"]
        # The interval's own level, or 1 - alpha when the receipt records none.
        level = 100 * statistics.get("confidence", 1 - statistics["alpha"])
        tested = _tested(statistics["gains"], statistics["losses"], statistics["alpha"])
        scores = (
            f"On the {n} {probe} questions, your model got {round(entry['final'] * n)} "
            f"right and the original model got {round(entry['reference'] * n)}; "
            f"{tested} (with {level:g}% confidence, {points(low, high)})"
        )
    else:
        scores = (
            f"On {probe}, your model scored {100 * entry['final']:.1f}% and the original "
            f"model {100 * entry['reference']:.1f}%; no question-by-question comparison "
            f"was recorded"
        )
    return f"{scores}; {_plain_verdict(entry, statistics)}."


def _plain_verdict(entry: Mapping[str, Any], statistics: Mapping[str, Any]) -> str:
    """``met`` as recorded; for ``met: null``, the cause ``outcome_for`` recorded."""
    tolerance = entry["tolerance"]
    allowed = f"the {100 * tolerance:g}-point drop you allowed"
    if entry["met"] is True:
        if tolerance == 0:
            return "it did not fall below the original model"
        return f"it stayed within {allowed}"
    if entry["met"] is False:
        if tolerance == 0:
            return "it fell below the original model"
        return f"it fell more than {allowed}"
    if entry["reference"] <= tolerance:  # ``PackScore.cannot_fall_beyond``
        return (
            "this check cannot show anything: the original model scored too low for a "
            "drop to be measured"
        )
    detectable = statistics.get("minimal_detectable_items")
    if detectable is None:
        return (
            "this check cannot show that your model kept this ability: too few answers "
            "changed to tell a real drop from chance"
        )
    return (
        f"this check cannot show that your model kept this ability: you allowed a drop "
        f"of {statistics['bound_items']:g} of {statistics['n']} answers, but with "
        f"{statistics['discordant']} answers changing only a drop of {detectable} or "
        f"more can be told apart from chance"
    )


def _plain_cost(document: Mapping[str, Any]) -> str:
    """Whether training ran to its planned end (the contract's count of steps against the
    budget, or with control omitted the trainer's own read-back against its last step), wall
    clock, what the controllers applied when the run had any (a setting a controller writes is
    a knob, ``traded.knobs``), and any verb the run applied (a halt). A judgement (``actuator
    eval --against``, a merge's or a refusal removal's) trained nothing, and says so.

    In the words the app shows by default, where these sentences are read: no step or token
    count, which the full report gives (its ``training`` and ``traded`` blocks). A resumed run
    (``training.resume_from_checkpoint``) is read from the step the trainer reached
    (``training.steps``, which it takes up from the checkpoint): the contract counts only the
    steps this run trained."""
    traded, training = document["traded"], document.get("training") or {}
    took = f"{traded['wall_clock_seconds']:.1f} seconds"
    if dict(document.get("run") or {}).get("transform") == "judge":
        return f"Nothing was trained; the comparison took {took}."
    resumed = bool(training.get("resume_from_checkpoint")) and training.get("steps") is not None
    if resumed:
        ran, planned = training["steps"], training["max_steps"]
    elif traded["measured"]:
        ran, planned = traded["steps_run"], traded["budget_steps"]
    elif training.get("steps") is not None:
        ran, planned = training["steps"], training["max_steps"]
    else:
        ran = planned = None
    if ran is None or planned is None:
        steps = "How far training got was not recorded"
    else:
        ended = "ran to its planned end" if ran >= planned else "ended early"
        steps = (
            f"Training picked up where an earlier run stopped, then {ended}"
            if resumed
            else f"Training {ended}"
        )
    writes = sum(int(knob["applied_writes"]) for knob in traded["knobs"])
    if not traded["knobs"]:  # no controller: a run with control omitted, or guardrails alone
        control = ""
    elif writes:
        control = f"; controllers applied {writes} setting change(s)"
    else:
        control = "; no controller changed any setting"
    verbs = dict(traded.get("verbs_applied") or {})
    if verbs:
        control += "; its checks during training applied " + ", ".join(
            f"{count} {verb}" for verb, count in sorted(verbs.items())
        )
    return f"{steps}, and the whole run took {took}{control}."
