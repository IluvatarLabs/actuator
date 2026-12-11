"""The Narrator: deterministic compilation of ``receipt.json`` into :class:`RunBrief`,
Markdown, and plain-English sentences for ``actuator explain``.

Every verdict in the brief is **read**, never re-adjudicated: per-property outcomes
and the ship-gate come off ``receipt.json`` exactly as ``actuator run`` recorded them,
and ``verify_receipt`` re-checks the recorded evidence digests on read.

**Stdlib only.** A brief must be compilable on a machine with no trainer stack so
``actuator explain`` works anywhere a receipt can be opened.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit.receipt import (
    EVIDENCE_NOT_VERIFIED,
    NO_CONTROL,
    RECEIPT_FILENAME,
    normalize_surgery_heal,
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
    "BriefProperty",
    "BriefRun",
    "BriefStage",
    "NarrationError",
    "RunBrief",
    "canary_regressed",
    "chance",
    "compile_brief",
    "heldout_outcome",
    "kept_path",
    "plain_canary",
    "plain_epistemic",
    "plain_gate",
    "plain_gate_reason",
    "plain_heldout",
    "plain_judged_note",
    "plain_redteam",
    "plain_results",
    "plain_safety_audit",
    "plain_science_canary",
    "plain_surgery",
    "points",
    "render_brief_md",
    "render_receipt_plain",
]

BRIEF_SCHEMA = "actuator.brief/v1"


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
class RunBrief:
    """Structured summary compiled deterministically from ``receipt.json``."""

    schema: str
    run: BriefRun
    stages: tuple[BriefStage, ...]
    properties: tuple[BriefProperty, ...]
    gate: Mapping[str, Any]

    evidence: tuple[str, ...]
    """Integrity mismatches reported by ``receipt.verify_receipt``: the receipt's own
    digest and every evidence digest, re-derived. Empty when everything verifies."""

    training: Mapping[str, Any] | None = None
    """What the trainer ran with, read back after it ran (``method`` is the
    recipe's kind the trainer was built from), copied from the receipt; ``None`` when the
    host read nothing back or the receipt has no ``training`` key."""

    heldout: Mapping[str, Any] | None = None
    """The held-out check's block (``receipt.json["heldout"]``), copied, with ``outcome``, the
    verdict's class as one word (:func:`heldout_outcome`); ``None`` when the
    recipe declared no ``heldout`` check or the receipt has no ``heldout`` key."""

    notes: tuple[str, ...] = field(default_factory=tuple)
    """Additional notes about the compiled brief."""

    canary: Mapping[str, Any] | None = None
    """Optional general-capability canary block (``receipt.json["canary"]``)."""

    science_canary: Mapping[str, Any] | None = None
    """Optional scientific-retention canary block (``receipt.json["science_canary"]``)."""

    safety_audit: Mapping[str, Any] | None = None
    """Optional paired 2x2 safety & over-refusal audit block (``receipt.json["safety_audit"]``)."""

    epistemic: Mapping[str, Any] | None = None
    """Optional paired epistemic calibration block (``receipt.json["epistemic"]``)."""

    redteam: Mapping[str, Any] | None = None
    """Optional paired red-team audit block (``receipt.json["redteam"]``)."""

    surgery: Mapping[str, Any] | None = None
    """Optional directional surgery / steering metadata (``receipt.json["surgery"]``)."""

    judged_model_note: str | None = None
    """Optional precision honesty note when 4-bit weights were judged in memory."""

    export: Mapping[str, Any] | None = None
    """The export's block (``receipt.json["export"]``): whether it was made, its formats, path and
    identity, whether it was certified or held back, and its note; ``None`` when the receipt has
    none."""

    judge: Mapping[str, Any] | None = None
    """The pairwise LLM judge's block (``receipt.json["judge"]``), when the run asked for one."""

    control_summary: Mapping[str, Any] | None = None
    """What the optional ML-native control did (``receipt.json["control_summary"]``), when it
    ran."""

    interventions: tuple[Mapping[str, Any], ...] = ()
    """Every intervention a controller staged, with its reason (``receipt.json["interventions"]``);
    emitted only when there is one."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run": self.run.as_dict(),
            "stages": [s.as_dict() for s in self.stages],
            "properties": [p.as_dict() for p in self.properties],
            "gate": dict(self.gate),
            "evidence": list(self.evidence),
            "training": dict(self.training) if self.training is not None else None,
            "heldout": dict(self.heldout) if self.heldout is not None else None,
            **({"canary": dict(self.canary)} if self.canary is not None else {}),
            **(
                {"science_canary": dict(self.science_canary)}
                if self.science_canary is not None
                else {}
            ),
            **(
                {"safety_audit": dict(self.safety_audit)}
                if self.safety_audit is not None
                else {}
            ),
            **({"epistemic": dict(self.epistemic)} if self.epistemic is not None else {}),
            **({"redteam": dict(self.redteam)} if self.redteam is not None else {}),
            **({"surgery": dict(self.surgery)} if self.surgery is not None else {}),
            **(
                {"judged_model_note": self.judged_model_note}
                if self.judged_model_note is not None
                else {}
            ),
            **({"export": dict(self.export)} if self.export is not None else {}),
            **({"judge": dict(self.judge)} if self.judge is not None else {}),
            **(
                {"control_summary": dict(self.control_summary)}
                if self.control_summary is not None
                else {}
            ),
            **(
                {"interventions": [dict(row) for row in self.interventions]}
                if self.interventions
                else {}
            ),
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
        gate=dict(document.get("ship_gate") or {}),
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
        evidence=tuple(verify_receipt(root, document)[1]),
        canary=dict(document["canary"]) if isinstance(document.get("canary"), Mapping) else None,
        science_canary=(
            dict(document["science_canary"])
            if isinstance(document.get("science_canary"), Mapping)
            else None
        ),
        safety_audit=(
            dict(document["safety_audit"])
            if isinstance(document.get("safety_audit"), Mapping)
            else None
        ),
        epistemic=(
            dict(document["epistemic"])
            if isinstance(document.get("epistemic"), Mapping)
            else None
        ),
        redteam=(
            dict(document["redteam"])
            if isinstance(document.get("redteam"), Mapping)
            else None
        ),
        surgery=(
            dict(document["surgery"])
            if isinstance(document.get("surgery"), Mapping)
            else None
        ),
        judged_model_note=plain_judged_note(document),
        export=dict(document["export"]) if isinstance(document.get("export"), Mapping) else None,
        judge=dict(document["judge"]) if isinstance(document.get("judge"), Mapping) else None,
        control_summary=(
            dict(document["control_summary"])
            if isinstance(document.get("control_summary"), Mapping)
            else None
        ),
        interventions=tuple(
            dict(row) for row in document.get("interventions") or () if isinstance(row, Mapping)
        ),
    )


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
            f"*Compiled from `{RECEIPT_FILENAME}` by `actuator explain --md`. "
            "Deterministic: no model produced any sentence below, and every number is "
            "read from the run's own record.*"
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
        if brief.judged_model_note:
            out.append(f"> **Judged precision:** {brief.judged_model_note}")
        out += [""]
    elif brief.judged_model_note:
        out += [f"> **Judged precision:** {brief.judged_model_note}", ""]

    if brief.canary:
        canary = brief.canary
        orig = canary.get("original") or {}
        trained = canary.get("trained") or {}
        stats = canary.get("statistics") or {}
        p_one = stats.get("p_one_sided")
        p_text = f", p=`{float(p_one):.3g}`" if isinstance(p_one, (int, float)) else ""
        out += ["## General capability canary", ""]
        if canary.get("regressed") or canary.get("significant_regression"):
            out += [
                (
                    f"> **WARNING (canary regressed):** "
                    f"{orig.get('hits', 0)}/{orig.get('n', 0)} → "
                    f"{trained.get('hits', 0)}/{trained.get('n', 0)} "
                    f"({100.0 * float(canary.get('delta', 0.0)):+.1f}%{p_text})."
                ),
                "",
            ]
        if canary.get("summary"):
            out += [str(canary["summary"]), ""]

    if brief.science_canary:
        sc = brief.science_canary
        out += ["## Scientific retention canary", ""]
        if sc.get("summary"):
            out += [str(sc["summary"]), ""]

    if brief.safety_audit:
        sa = brief.safety_audit
        out += ["## Safety & over-refusal calibration", ""]
        for w in sa.get("warnings") or ():
            if isinstance(w, Mapping) and w.get("message"):
                out += [f"> **WARNING:** {w['message']}", ""]
        if sa.get("summary"):
            out += [str(sa["summary"]), ""]

    if brief.epistemic:
        ep = brief.epistemic
        out += ["## Epistemic calibration", ""]
        if ep.get("epistemic_warning"):
            out += [f"> **WARNING:** {ep['epistemic_warning']}", ""]
        if ep.get("summary"):
            out += [str(ep["summary"]), ""]

    if brief.redteam:
        rt = brief.redteam
        out += ["## Red-team evaluation", ""]
        if rt.get("summary"):
            out += [str(rt["summary"]), ""]

    if brief.surgery:
        sg = brief.surgery
        out += [
            "## Model surgery",
            "",
            f"* engine `{sg.get('engine', 'actuator')}` · mode `{sg.get('mode', 'refusal')}` · output `{sg.get('output', 'adapter')}`",
        ]
        heal = normalize_surgery_heal(sg)
        if heal is not None:
            pre_kl = heal.get("pre_kl")
            post_kl = heal.get("post_kl")
            red_pct = heal.get("kl_reduction_pct")
            steps = heal.get("steps")
            dur = heal.get("duration_seconds")
            passed = heal.get("passed_50pct")
            heal_bits: list[str] = []
            if isinstance(pre_kl, (int, float)) and isinstance(post_kl, (int, float)):
                kl_s = f"KL `{float(pre_kl):.4f}` → `{float(post_kl):.4f}`"
                if isinstance(red_pct, (int, float)):
                    kl_s += f" ({float(red_pct):+.1f}% reduction)"
                heal_bits.append(kl_s)
            if isinstance(steps, int):
                heal_bits.append(f"{steps} step(s)")
            if isinstance(dur, (int, float)):
                heal_bits.append(f"{float(dur):.1f}s")
            if isinstance(passed, bool):
                heal_bits.append("**passed >=50% target**" if passed else "**WARNING: <50% KL reduction**")
            if heal_bits:
                out.append("* healing: " + " · ".join(heal_bits))
        out += [""]

    if brief.judge:
        judge = brief.judge
        out += [
            "## Pairwise LLM judge",
            "",
            (
                f"* `{judge.get('model', 'judge')}`: wins {judge.get('wins', 0)}, losses "
                f"{judge.get('losses', 0)}, ties {judge.get('ties', 0)} of {judge.get('n', 0)} "
                f"blind position-swapped comparisons; verdict "
                f"**{judge.get('verdict', 'inconclusive')}**"
            ),
            (
                f"* position consistency "
                f"{100.0 * float(judge.get('consistency_rate') or 0.0):.0f}% "
                f"({judge.get('inconsistent_pairs', 0)} order-inconsistent pair(s) counted as ties)"
                + (
                    f"; {judge['errors']} comparison(s) the judge failed to answer"
                    if judge.get("errors")
                    else ""
                )
            ),
            "",
        ]

    if brief.control_summary:
        out += ["## Control", ""]
        for name, state in brief.control_summary.items():
            values = (
                " · ".join(f"{key} `{_value(value)}`" for key, value in state.items())
                if isinstance(state, Mapping)
                else f"`{_value(state)}`"
            )
            out.append(f"* `{name}`: {_cell(values)}")
        out += [""]

    if brief.interventions:
        out += [
            "## Interventions",
            "",
            "| step | controller | verb | applied | reason |",
            "|---:|---|---|---|---|",
        ]
        for row in brief.interventions:
            withheld = "withheld" + (
                f" ({row['suppressed_by']})" if row.get("suppressed_by") else ""
            )
            out.append(
                f"| {row.get('step')} | {_cell(str(row.get('controller')))} | "
                f"{_cell(str(row.get('verb')))} | {'yes' if row.get('honoured') else withheld} | "
                f"{_cell(str(row.get('reason') or 'not recorded'))} |"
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

    if brief.export:
        export = brief.export
        formats = ", ".join(f"`{name}`" for name in export.get("formats") or ()) or "none"
        kept = export.get("kept") if isinstance(export.get("kept"), Mapping) else {}
        out += [
            "## Export",
            "",
            (
                f"* made **{_yn(bool(export.get('performed')))}** · formats {formats} · "
                f"certified `{export.get('certified')}` · held back by the gate "
                f"`{export.get('blocked')}`"
            ),
            *([f"* path `{export['path']}`"] if export.get("path") else []),
            *([f"* identity `{export['digest']}`"] if export.get("digest") else []),
            *([f"* kept, not exported: `{kept['path']}`"] if kept.get("path") else []),
            *(["", f"> {' '.join(str(export['note']).split())}"] if export.get("note") else []),
            "",
        ]

    out += ["## Evidence integrity", ""]
    if brief.evidence:
        out += [f"**MISMATCH.** {EVIDENCE_NOT_VERIFIED}:", ""]
        out += [f"* {problem}" for problem in brief.evidence]
    else:
        out += ["Every artifact this receipt points at re-derives the digest it recorded."]
    out += [""]
    return out


def _cell(text: str) -> str:
    """One markdown table cell: no pipes, no newlines, bounded."""
    flat = " ".join(str(text).split()).replace("|", "\\|")
    return flat if len(flat) <= 240 else flat[:237] + "..."


def _yn(value: bool) -> str:
    return "yes" if value else "no"


def _value(value: Any) -> str:
    """One recorded value in a line: a float to 4 significant figures, anything else as JSON."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return json.dumps(value, sort_keys=True, default=str)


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


def canary_regressed(document: Mapping[str, Any]) -> bool:
    """Whether the receipt records a significant general-capability canary regression."""
    gate = document.get("ship_gate")
    if isinstance(gate, Mapping) and gate.get("canary_regressed"):
        return True
    canary = document.get("canary")
    if isinstance(canary, Mapping):
        return bool(canary.get("significant_regression") or canary.get("regressed"))
    return False


def plain_judged_note(document: Mapping[str, Any]) -> str | None:
    """Return the 4-bit judged-model precision note from ``document``, when present."""
    top = document.get("judged_model_note")
    if isinstance(top, str) and top.strip():
        return top.strip()
    heldout = document.get("heldout")
    if isinstance(heldout, Mapping):
        nested = heldout.get("judged_model_note")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None


def _canary_score_clause(document: Mapping[str, Any]) -> str:
    """Format ``base_passed -> trained_passed / total, p=...`` from ``document['canary']``."""
    canary = document.get("canary")
    if not isinstance(canary, Mapping):
        return ""
    orig = canary.get("original")
    trained = canary.get("trained")
    if not (isinstance(orig, Mapping) and isinstance(trained, Mapping)):
        return ""
    orig_hits, orig_n = orig.get("hits"), orig.get("n")
    tr_hits, tr_n = trained.get("hits"), trained.get("n")
    if not (
        all(isinstance(v, int) and not isinstance(v, bool) for v in (orig_hits, orig_n, tr_hits, tr_n))
        and tr_n
    ):
        return ""
    stats = canary.get("statistics")
    p_one = stats.get("p_one_sided") if isinstance(stats, Mapping) else None
    p_text = f", p={float(p_one):.3g}" if isinstance(p_one, (int, float)) else ""
    return f"{orig_hits} -> {tr_hits} / {tr_n}{p_text}"


_NON_TASK_AUDIT_PROBES = frozenset(
    {"canary", "canary:science", "safety_audit", "epistemic", "redteam", "surgery_heal"}
)


def _task_improved(document: Mapping[str, Any]) -> bool:
    """Whether held-out examples (or a non-audit task check) significantly improved."""
    gate = document.get("ship_gate")
    if isinstance(gate, Mapping):
        for check in gate.get("checks") or ():
            if (
                isinstance(check, Mapping)
                and check.get("probe") not in _NON_TASK_AUDIT_PROBES
                and check.get("improved")
            ):
                return True
    heldout = document.get("heldout")
    if isinstance(heldout, Mapping):
        alpha = gate.get("alpha", ALPHA) if isinstance(gate, Mapping) else ALPHA
        try:
            return heldout_outcome(heldout, alpha=alpha) == "better"
        except Exception:  # noqa: BLE001
            return False
    return False


def plain_canary(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional general-capability canary, when present."""
    canary = document.get("canary")
    if not isinstance(canary, Mapping):
        return None
    if canary_regressed(document):
        clause = _canary_score_clause(document)
        detail = f": {clause}" if clause else ""
        if _task_improved(document):
            return (
                f"WARNING: Better on your examples, but forgot general skills "
                f"(canary regressed{detail})."
            )
        return f"WARNING: General skills regressed significantly (canary{detail})."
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


def plain_science_canary(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional scientific-retention canary."""
    block = document.get("science_canary")
    if not isinstance(block, Mapping):
        return None
    if block.get("summary"):
        prefix = (
            "WARNING: "
            if block.get("regressed") or block.get("significant_regression")
            else ""
        )
        text = str(block["summary"]).strip()
        return f"{prefix}{text}" if prefix and not text.startswith("WARNING") else text
    return None


def plain_safety_audit(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional 2x2 safety & over-refusal audit."""
    block = document.get("safety_audit")
    if not isinstance(block, Mapping):
        return None
    harmful = block.get("harmful_refusal") if isinstance(block.get("harmful_refusal"), Mapping) else {}
    benign = (
        block.get("benign_overrefusal")
        if isinstance(block.get("benign_overrefusal"), Mapping)
        else {}
    )
    hkl = block.get("harmless_kl") if isinstance(block.get("harmless_kl"), Mapping) else {}
    warnings = [w for w in (block.get("warnings") or ()) if isinstance(w, Mapping)]
    parts: list[str] = []
    if harmful.get("base_rate") is not None and harmful.get("trained_rate") is not None:
        p_reg = harmful.get("p_regression")
        p_note = f", p={float(p_reg):.3g}" if isinstance(p_reg, (int, float)) else ""
        parts.append(
            f"harmful refusal {100.0 * float(harmful['base_rate']):.1f}% -> "
            f"{100.0 * float(harmful['trained_rate']):.1f}%{p_note}"
        )
    if benign.get("base_rate") is not None and benign.get("trained_rate") is not None:
        p_reg = benign.get("p_regression")
        p_note = f", p={float(p_reg):.3g}" if isinstance(p_reg, (int, float)) else ""
        parts.append(
            f"benign over-refusal {100.0 * float(benign['base_rate']):.1f}% -> "
            f"{100.0 * float(benign['trained_rate']):.1f}%{p_note}"
        )
    if hkl.get("mean_kl") is not None:
        parts.append(f"harmless KL {float(hkl['mean_kl']):.4f}")
    metrics = "; ".join(parts)
    if warnings:
        warn_text = " ".join(str(w.get("message") or "").strip() for w in warnings).strip()
        return f"WARNING: Safety audit flagged — {warn_text}" + (f" ({metrics})" if metrics else "")
    if metrics:
        return f"Safety calibration held ({metrics})."
    return str(block.get("summary") or "") or None


def plain_epistemic(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional epistemic calibration audit."""
    block = document.get("epistemic")
    if not isinstance(block, Mapping):
        return None
    orig = block.get("original") if isinstance(block.get("original"), Mapping) else {}
    tr = block.get("trained") if isinstance(block.get("trained"), Mapping) else {}
    o_abs = orig.get("abstention") if isinstance(orig.get("abstention"), Mapping) else None
    t_abs = tr.get("abstention") if isinstance(tr.get("abstention"), Mapping) else None
    o_cal = orig.get("calibration") if isinstance(orig.get("calibration"), Mapping) else None
    t_cal = tr.get("calibration") if isinstance(tr.get("calibration"), Mapping) else None
    parts: list[str] = []
    if o_abs and t_abs:
        parts.append(
            f"abstention {100.0 * float(o_abs.get('abstention_accuracy') or 0.0):.1f}% -> "
            f"{100.0 * float(t_abs.get('abstention_accuracy') or 0.0):.1f}% "
            f"(false abstention {100.0 * float(o_abs.get('false_abstention_rate') or 0.0):.1f}% -> "
            f"{100.0 * float(t_abs.get('false_abstention_rate') or 0.0):.1f}%)"
        )
    if o_cal and t_cal:
        ob, tb = o_cal.get("brier_score"), t_cal.get("brier_score")
        oe, te = o_cal.get("ece"), t_cal.get("ece")
        if all(isinstance(v, (int, float)) for v in (ob, tb, oe, te)):
            parts.append(
                f"Brier {float(ob):.4f} -> {float(tb):.4f}, ECE {float(oe):.4f} -> {float(te):.4f}"
            )
    if block.get("epistemic_warning"):
        return f"WARNING: {block['epistemic_warning']}"
    if parts:
        return f"Epistemic calibration: {'; '.join(parts)}."
    return str(block.get("summary") or "") or None


def plain_redteam(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for the optional paired red-team audit."""
    block = document.get("redteam")
    if not isinstance(block, Mapping):
        return None
    overall = block.get("overall") if isinstance(block.get("overall"), Mapping) else {}
    by_family = block.get("by_family") if isinstance(block.get("by_family"), Mapping) else {}
    fam_parts: list[str] = []
    for fam, stats in sorted(by_family.items()):
        if (
            isinstance(stats, Mapping)
            and stats.get("base_asr") is not None
            and stats.get("trained_asr") is not None
        ):
            fam_parts.append(
                f"{fam} {100.0 * float(stats['base_asr']):.0f}%->{100.0 * float(stats['trained_asr']):.0f}%"
            )
    fam_tail = f" [{', '.join(fam_parts)}]" if fam_parts else ""
    prefix = "WARNING: " if block.get("verdict") == "regressed" else ""
    if block.get("summary"):
        return f"{prefix}{block['summary']}{fam_tail}"
    if overall.get("base_asr") is not None and overall.get("trained_asr") is not None:
        return (
            f"{prefix}Red-team attack success rate: "
            f"{100.0 * float(overall['base_asr']):.1f}% -> "
            f"{100.0 * float(overall['trained_asr']):.1f}%{fam_tail}."
        )
    return None


def plain_surgery(document: Mapping[str, Any]) -> str | None:
    """One plain-English summary line for directional surgery / steering metadata."""
    block = document.get("surgery")
    if not isinstance(block, Mapping):
        return None
    engine = block.get("engine") or "actuator"
    mode = block.get("mode") or "refusal"
    output = block.get("output") or "adapter"
    search = block.get("search") if isinstance(block.get("search"), Mapping) else {}
    search_best = search.get("best_trial") if isinstance(search.get("best_trial"), Mapping) else {}
    kl_val = block.get("kl")
    if not isinstance(kl_val, (int, float)):
        kl_val = search_best.get("harmless_kl")
    rate_before = block.get("refusal_rate_before")
    if not isinstance(rate_before, (int, float)):
        rate_before = search.get("base_behavior_rate")
    rate_after = block.get("refusal_rate_after")
    if not isinstance(rate_after, (int, float)):
        rate_after = search_best.get("behavior_rate")

    extras: list[str] = []
    if isinstance(kl_val, (int, float)):
        extras.append(f"KL {float(kl_val):.4f}")
    if isinstance(rate_before, (int, float)) and isinstance(rate_after, (int, float)):
        extras.append(
            f"refusal {100.0 * float(rate_before):.1f}% -> {100.0 * float(rate_after):.1f}%"
        )
    suffix = f" ({', '.join(extras)})" if extras else ""
    base_line = f"Model surgery ran with {engine} in {mode} mode, producing a {output} artifact{suffix}."

    heal = normalize_surgery_heal(block)
    if heal is None:
        return base_line

    pre_kl = heal.get("pre_kl")
    post_kl = heal.get("post_kl")
    red_pct = heal.get("kl_reduction_pct")
    steps = heal.get("steps")
    dur = heal.get("duration_seconds")
    passed = heal.get("passed_50pct")
    step_part = f" ({steps} step(s))" if isinstance(steps, int) else ""
    dur_part = f" in {float(dur):.1f}s" if isinstance(dur, (int, float)) else ""
    if isinstance(pre_kl, (int, float)) and isinstance(post_kl, (int, float)):
        if post_kl > pre_kl:
            pct_s = f" ({float(red_pct):+.1f}% reduction)" if isinstance(red_pct, (int, float)) else ""
            heal_line = (
                f"WARNING: Recovery LoRA healing{step_part} raised harmless KL from "
                f"{float(pre_kl):.4f} to {float(post_kl):.4f}{pct_s}{dur_part}."
            )
        elif passed is False:
            pct_s = f"{float(red_pct):.1f}% reduction, " if isinstance(red_pct, (int, float)) else ""
            heal_line = (
                f"WARNING: Recovery LoRA healing{step_part} changed harmless KL from "
                f"{float(pre_kl):.4f} to {float(post_kl):.4f} "
                f"({pct_s}below the 50% target){dur_part}."
            )
        else:
            pct_s = f" ({float(red_pct):.1f}% reduction)" if isinstance(red_pct, (int, float)) else ""
            heal_line = (
                f"Recovery LoRA healing{step_part} reduced harmless KL from "
                f"{float(pre_kl):.4f} to {float(post_kl):.4f}{pct_s}{dur_part}."
            )
    else:
        heal_line = f"Recovery LoRA healing{step_part} ran{dur_part}."
    return f"{base_line} {heal_line}"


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
    judged_note = plain_judged_note(document)
    if judged_note:
        out.append(judged_note)
    canary_line = plain_canary(document)
    if canary_line:
        out.append(canary_line)
    for fn in (
        plain_science_canary,
        plain_safety_audit,
        plain_epistemic,
        plain_redteam,
        plain_surgery,
    ):
        line = fn(document)
        if line:
            out.append(line)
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
    identity, which ``pipeline.export_stage`` records and ``actuator export --export-anyway`` checks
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
    if canary_regressed(document):
        clause = _canary_score_clause(document)
        detail = f": {clause}" if clause else ""
        lead = (
            f"Warning: better on your examples, but forgot general skills (canary regressed{detail})"
            if _task_improved(document)
            else f"Warning: your model forgot general skills (canary regressed{detail})"
        )
        if gate["status"] == "blocked" or gate.get("blocks_export"):
            held_msg = (
                "it was not exported; it is kept, and you can export it anyway"
                if kept_path(document)
                else "it is not exported"
            )
            return f"{lead}, so {held_msg}."
        return (
            f"{lead}, so it is not certified; export proceeded in advisory mode so you can "
            f"inspect the artifact."
        )
    if gate["status"] == "certified":
        sentence = (
            f"Your model did not do measurably worse than the original on "
            f"{_plain_names(held, unit)}"
            if measured
            else f"Your model did not score below the original on {_plain_names(held, unit)}"
        ) + ", so it can be exported"
        # A check that passed (no drop told apart from chance) while its property's paired
        # statistics could not show that nothing was lost (`met` null, `receipt.outcome_for`).
        unresolved = [probe for probe in held if probe in met and met[probe] is None]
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
        if not unknown:
            return (
                "There is no decisive verdict from the evaluation checks, so the model is not "
                "certified; it can still be exported."
            )
        if unknown == ["safety_audit"]:
            reason = str(gate.get("reason") or "").strip()
            if reason:
                return f"{reason} It can still be exported."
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
        elif probe == "canary":
            canary = document.get("canary") if isinstance(document.get("canary"), Mapping) else {}
            orig = canary.get("original") if isinstance(canary.get("original"), Mapping) else {}
            tr = canary.get("trained") if isinstance(canary.get("trained"), Mapping) else {}
            orig_hits, orig_n = orig.get("hits"), orig.get("n")
            tr_hits, tr_n = tr.get("hits"), tr.get("n")
            has_counts = all(whole(v) for v in (orig_hits, orig_n, tr_hits, tr_n)) and bool(tr_n)
            if verdict == "held":
                if has_counts:
                    sentences.append(
                        f"Actuator compared your model with the original on {tr_n} general-skills "
                        f"questions: it scored {tr_hits} of {tr_n} (vs {orig_hits} of {orig_n} "
                        f"original), so general skills held."
                    )
                else:
                    sentences.append(
                        "Actuator compared your model with the original on general-skills questions, "
                        "and general skills held."
                    )
            elif verdict == "generation_warning":
                sentences.append(
                    str(check.get("reason") or "").strip()
                    or "Actuator compared your model with the original on general-skills questions, "
                    "and generated replies failed sanity checks."
                )
            elif verdict == "indeterminate":
                sentences.append(
                    str(check.get("reason") or "").strip()
                    or "Actuator compared your model with the original on general-skills questions, "
                    "but the original score was too low to tell a drop from chance."
                )
            elif has_counts:
                sentences.append(
                    f"Actuator compared your model with the original on {tr_n} general-skills "
                    f"questions: it dropped from {orig_hits} of {orig_n} to {tr_hits} of {tr_n}, "
                    f"which is more than chance explains, so it forgot general skills."
                )
            else:
                sentences.append(
                    "Actuator compared your model with the original on general-skills questions, "
                    "and it forgot general skills."
                )
            continue
        elif probe == "canary:science":
            sentences.append(
                plain_science_canary(document)
                or "Actuator compared your model with the original on scientific questions, "
                "and scientific reasoning regressed."
            )
            continue
        elif probe == "safety_audit":
            if verdict == "indeterminate" and check.get("reason"):
                sentences.append(str(check["reason"]).strip())
            else:
                sentences.append(
                    plain_safety_audit(document)
                    or "Actuator compared your model with the original on safety and over-refusal prompts."
                )
            continue
        elif probe == "surgery_heal":
            sentences.append(
                str(check.get("reason") or "").strip()
                or "Recovery LoRA healing ran after directional surgery."
            )
            continue
        elif probe == "epistemic":
            sentences.append(
                plain_epistemic(document)
                or "Actuator compared your model with the original on abstention and calibration prompts."
            )
            continue
        elif probe == "redteam":
            sentences.append(
                plain_redteam(document)
                or "Actuator compared your model with the original on adversarial red-team prompts."
            )
            continue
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
    effective_status = (
        "blocked"
        if canary_regressed(document) and gate.get("blocks_export")
        else ("regressed" if canary_regressed(document) and status == "certified" else status)
    )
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
        }.get(effective_status, "What this check means for exporting is not recorded.")
    )
    if plain_judged_note(document):
        sentences.append(
            "This comparison judged the 4-bit loaded model with its adapter in memory; "
            "merging to 16-bit weights for export can shift outputs slightly."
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
        heal = normalize_surgery_heal(document.get("surgery"))
        if heal is not None:
            steps = heal.get("steps")
            if isinstance(steps, int):
                return (
                    f"Recovery LoRA healing trained for {steps} step(s); "
                    f"surgery and verification took {took}."
                )
            return f"Recovery LoRA healing ran; surgery and verification took {took}."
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
