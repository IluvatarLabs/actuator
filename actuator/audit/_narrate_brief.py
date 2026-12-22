"""Structured :class:`RunBrief` compilation and deterministic Markdown rendering (pure stdlib)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit._narrate_plain import (
    _forgetting_remedy,
    _held_out,
    _named_line,
    _unit,
    heldout_outcome,
    plain_artifact_delivery,
    plain_harness_verdict,
    plain_heldout,
    plain_judged_note,
    plain_split_hygiene,
    plain_trained_reasoning,
)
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
from actuator.eval.stats import ALPHA

BRIEF_SCHEMA = "actuator.brief/v1"


class NarrationError(ActuatorRefusal, ValueError):
    """A run directory this build cannot compile a brief from."""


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
    recipe: str
    control: str | None = None
    recipe_sha256: str | None = None
    named_recipes: Mapping[str, Any] | None = None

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
    probe: str
    declared: str
    verdict: str
    reference: float
    final: float
    delta: float
    tolerance: float
    target: float | None
    target_wire: str
    target_unit: str
    regulated: bool
    steered: bool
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
    training: Mapping[str, Any] | None = None
    heldout: Mapping[str, Any] | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)
    canary: Mapping[str, Any] | None = None
    science_canary: Mapping[str, Any] | None = None
    safety_audit: Mapping[str, Any] | None = None
    epistemic: Mapping[str, Any] | None = None
    redteam: Mapping[str, Any] | None = None
    surgery: Mapping[str, Any] | None = None
    judged_model_note: str | None = None
    export: Mapping[str, Any] | None = None
    judge: Mapping[str, Any] | None = None
    control_summary: Mapping[str, Any] | None = None
    interventions: tuple[Mapping[str, Any], ...] = ()
    pipeline_steps: tuple[Mapping[str, Any], ...] | None = None
    harness_verdict: Mapping[str, Any] | None = None
    split_digests: Mapping[str, str] | None = None
    test_reads: int | None = None
    acl_scope: str | None = None
    artifact_kind: str | None = None
    trained_reasoning: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        opt_maps = (
            "canary",
            "science_canary",
            "safety_audit",
            "epistemic",
            "redteam",
            "surgery",
            "export",
            "judge",
            "control_summary",
            "harness_verdict",
            "split_digests",
            "trained_reasoning",
        )
        out: dict[str, Any] = {
            "schema": self.schema,
            "run": self.run.as_dict(),
            "stages": [s.as_dict() for s in self.stages],
            "properties": [p.as_dict() for p in self.properties],
            "gate": dict(self.gate),
            "evidence": list(self.evidence),
            "training": dict(self.training) if self.training is not None else None,
            "heldout": dict(self.heldout) if self.heldout is not None else None,
        }
        for key in opt_maps:
            val = getattr(self, key)
            if val is not None:
                out[key] = dict(val)
        for key in ("judged_model_note", "test_reads", "acl_scope", "artifact_kind"):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        if self.interventions:
            out["interventions"] = [dict(row) for row in self.interventions]
        if self.pipeline_steps is not None:
            out["pipeline_steps"] = [dict(step) for step in self.pipeline_steps]
        out["notes"] = list(self.notes)
        return out


def _opt_dict(document: Mapping[str, Any], key: str) -> dict[str, Any] | None:
    val = document.get(key)
    return dict(val) if isinstance(val, Mapping) else None


def _opt_str(document: Mapping[str, Any], key: str) -> str | None:
    val = document.get(key)
    return str(val) if isinstance(val, str) and val.strip() else None


def _run(document: Mapping[str, Any], contract: Mapping[str, Any]) -> BriefRun:
    if not isinstance(document.get("run"), Mapping):
        raise NarrationError(
            "this receipt has no 'run' block, so there is no run to describe. The file is damaged "
            "or was not written by `actuator run`; re-run, or point `explain` at a directory holding an intact receipt.json."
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
        if (contract or document.get("control") != "omitted")
        else "control omitted",
        recipe=str(run.get("source", "")),
        control=document.get("control"),
        recipe_sha256=dict(document.get("provenance") or {}).get("recipe_sha256"),
        named_recipes=run.get("named_recipes"),
    )


def _properties(document: Mapping[str, Any]) -> tuple[BriefProperty, ...]:
    steered = set(document.get("steered") or ())
    return tuple(
        BriefProperty(
            probe=str(e.get("probe", "")),
            declared=str(e.get("declared", "")),
            verdict="UNMEASURABLE"
            if e.get("met") is None
            else ("held" if e.get("met") else "MISSED"),
            reference=float(e.get("reference") or 0.0),
            final=float(e.get("final") or 0.0),
            delta=float(e.get("delta") or 0.0),
            tolerance=float(e.get("tolerance") or 0.0),
            target=e.get("target"),
            target_wire=str(e.get("target_wire", "")),
            target_unit=str(e.get("target_unit", "")),
            regulated=bool(e.get("regulated")),
            steered=str(e.get("probe", "")) in steered,
            invariant=str(e.get("kind", "")) == "no_regression",
            reason=str(e.get("reason", "")),
        )
        for e in document.get("preserved", ())
    )


def compile_brief(run_dir: str | Path) -> RunBrief:
    """Compile a run directory into a :class:`RunBrief`. Reads; writes nothing."""
    root = Path(run_dir)
    if root.is_file():
        root = root.parent
    if not root.is_dir():
        raise NarrationError(
            f"{root} is not a directory. `actuator explain` reads a report directory "
            "written by `actuator run` -- point it at the path the recipe's 'report:' key names."
        )
    document = read_receipt(root)
    contract = dict(document.get("contract") or {})
    raw_steps = document.get("pipeline_steps")
    raw_reads = document.get("test_reads")
    raw_digests = document.get("split_digests")
    return RunBrief(
        schema=BRIEF_SCHEMA,
        run=_run(document, contract),
        stages=tuple(
            BriefStage(
                str(s.get("name", "")),
                str(s.get("status", "")),
                float(s.get("seconds") or 0.0),
                str(s.get("detail", "")),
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
        canary=_opt_dict(document, "canary"),
        science_canary=_opt_dict(document, "science_canary"),
        safety_audit=_opt_dict(document, "safety_audit"),
        epistemic=_opt_dict(document, "epistemic"),
        redteam=_opt_dict(document, "redteam"),
        surgery=_opt_dict(document, "surgery"),
        judged_model_note=plain_judged_note(document),
        export=_opt_dict(document, "export"),
        judge=_opt_dict(document, "judge"),
        control_summary=_opt_dict(document, "control_summary"),
        interventions=tuple(
            dict(r) for r in document.get("interventions") or () if isinstance(r, Mapping)
        ),
        pipeline_steps=(
            tuple(dict(s) for s in raw_steps if isinstance(s, Mapping))
            if isinstance(raw_steps, Sequence) and not isinstance(raw_steps, (str, bytes))
            else None
        ),
        harness_verdict=_opt_dict(document, "harness_verdict"),
        split_digests={str(k): str(v) for k, v in raw_digests.items()}
        if isinstance(raw_digests, Mapping)
        else None,
        test_reads=int(raw_reads)
        if isinstance(raw_reads, int) and not isinstance(raw_reads, bool)
        else None,
        acl_scope=_opt_str(document, "acl_scope"),
        artifact_kind=_opt_str(document, "artifact_kind"),
        trained_reasoning=_opt_dict(document, "trained_reasoning"),
    )


def _cell(text: str) -> str:
    flat = " ".join(str(text).split()).replace("|", "\\|")
    return flat if len(flat) <= 240 else flat[:237] + "..."


def _yn(value: bool) -> str:
    return "yes" if value else "no"


def _value(value: Any) -> str:
    return (
        f"{value:.4g}"
        if isinstance(value, float)
        else json.dumps(value, sort_keys=True, default=str)
    )


def _md_header_and_flow(brief: RunBrief) -> list[str]:
    run = brief.run
    out = [
        f"# Receipt, explained — `{run.id}`",
        "",
        (
            f"*Compiled from `{RECEIPT_FILENAME}` by `actuator explain --md`. Deterministic: "
            "no model produced any sentence below, and every number is read from the run's "
            "own record.*"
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
        *([f"| artifact kind | `{brief.artifact_kind}` |"] if brief.artifact_kind else []),
        *([f"| access scope | `{brief.acl_scope}` |"] if brief.acl_scope else []),
        "",
    ]
    for note in brief.notes:
        out.extend([f"> **Incomplete record.** {note}", ""])
    out.extend(["## Flow", "", "| stage | status | seconds | detail |", "|---|---|---:|---|"])
    out.extend(
        f"| {s.name} | {s.status} | {s.seconds:.1f} | {_cell(s.detail)} |" for s in brief.stages
    )
    out.append("")
    return out


def _md_preserved_and_heldout(brief: RunBrief) -> list[str]:
    out = [
        "## What was preserved",
        "",
        (
            "| probe | declared | verdict | reference → final | Δ | tolerance | regulated | "
            "steered | invariant |"
        ),
        "|---|---|---|---|---:|---:|---|---|---|",
    ]
    for p in brief.properties:
        delta = "—" if p.probe == HELDOUT else f"{p.delta:+.3f}"
        out.append(
            (
                f"| {p.probe} | `{p.declared}` | **{p.verdict}** | {p.reference:.3f} → "
                f"{p.final:.3f} | {delta} | {p.tolerance:.3f} | {_yn(p.regulated)} | "
                f"{_yn(p.steered)} | {_yn(p.invariant)} |"
            )
        )
    out.append("")
    for p in brief.properties:
        out.append(f"* **{p.probe}** — {p.reason}")
        if p.target is not None:
            domain = ", ".join(x for x in (p.target_wire, p.target_unit) if x)
            out.append(
                f"  * resolved target: `{p.target:.6g}`" + (f" ({domain})" if domain else "")
            )
    out.append("")

    if brief.heldout:
        held = brief.heldout
        low, high = held["interval"]
        tasks = _unit(held) == "tasks"
        scores = next(
            ((p.reference, p.final) for p in brief.properties if p.probe == HELDOUT), None
        )
        out.extend(
            [
                f"## Held-out {'tasks' if tasks else 'examples'}",
                "",
                "*"
                + plain_heldout(held, alpha=brief.gate.get("alpha", ALPHA), scores=scores)
                + "*",
                "",
                f"* `{held['metric']}` on {held['n']} unseen {'tasks' if tasks else 'rows'}"
                + (
                    f" ({held['unscored']} more that could not be scored, left out)"
                    if held.get("unscored")
                    else ""
                )
                + (
                    f": better on {held['better']}, worse on {held['worse']}, the same on "
                    f"{held['ties']}; one-sided p `{held['p_value']:.3g}`; "
                )
                + (
                    f"net share better `{held['delta']:+.3f}`, "
                    f"{100 * held.get('confidence', 0.95):g}% interval [{low:+.3f}, "
                    f"{high:+.3f}]; verdict **{held['verdict']}**"
                ),
            ]
        )
        for ex in held.get("examples") or ():
            out.append(
                (
                    f"* {_cell(ex.get('prompt') or '')} — its answer: "
                    f"{_cell(str(ex.get('reference')))}; original: "
                    f"{_cell(ex.get('original') or '')}; trained: "
                    f"{_cell(ex.get('trained') or '')}"
                )
            )
        if brief.judged_model_note:
            out.append(f"> **Judged precision:** {brief.judged_model_note}")
        out.append("")
    elif brief.judged_model_note:
        out.extend([f"> **Judged precision:** {brief.judged_model_note}", ""])
    return out


def _md_pipeline_and_audits(brief: RunBrief) -> list[str]:
    out: list[str] = []
    if brief.pipeline_steps:
        out.extend(
            [
                "## Pipeline steps",
                "",
                "| step | kind | status | seconds | artifact |",
                "|---|---|---|---:|---|",
            ]
        )
        for step in brief.pipeline_steps:
            sec = (
                f"{float(step['elapsed_s']):.1f}"
                if isinstance(step.get("elapsed_s"), (int, float))
                else "—"
            )
            art = str(step.get("artifact_kind") or "—") + (
                f" (`{_cell(str(step['artifact_path']))}`)" if step.get("artifact_path") else ""
            )
            out.append(
                (
                    f"| `{_cell(str(step.get('step_id') or step.get('id') or ''))}` | "
                    f"{_cell(str(step.get('kind') or ''))} | "
                    f"{_cell(str(step.get('status') or ''))} | {sec} | {art} |"
                )
            )
        out.append("")

    if brief.harness_verdict:
        out.extend(
            [
                "## Harness evaluation verdict",
                "",
                *(f"* {s}" for s in plain_harness_verdict(brief.harness_verdict)),
                "",
            ]
        )
    ctx = {
        **(
            {"trained_reasoning": brief.trained_reasoning}
            if brief.trained_reasoning is not None
            else {}
        ),
        **({"harness_verdict": brief.harness_verdict} if brief.harness_verdict is not None else {}),
        **({"split_digests": brief.split_digests} if brief.split_digests is not None else {}),
        **({"test_reads": brief.test_reads} if brief.test_reads is not None else {}),
        **({"artifact_kind": brief.artifact_kind} if brief.artifact_kind is not None else {}),
        **({"acl_scope": brief.acl_scope} if brief.acl_scope is not None else {}),
    }
    for title, line in (
        ("## Reasoning setting", plain_trained_reasoning(ctx)),
        ("## Split hygiene", plain_split_hygiene(ctx)),
        ("## Delivery artifact", plain_artifact_delivery(ctx)),
    ):
        if line:
            out.extend([title, "", line, ""])

    if brief.canary:
        c = brief.canary
        orig = c.get("original") or {}
        tr = c.get("trained") or {}
        stats = c.get("statistics") or {}
        p_text = (
            f", p=`{float(stats['p_one_sided']):.3g}`"
            if isinstance(stats.get("p_one_sided"), (int, float))
            else ""
        )
        out.extend(["## General capability canary", ""])
        if c.get("regressed") or c.get("significant_regression"):
            out.extend(
                [
                    (
                        f"> **WARNING (canary regressed):** {orig.get('hits', 0)}/"
                        f"{orig.get('n', 0)} → {tr.get('hits', 0)}/{tr.get('n', 0)} ("
                        f"{100.0 * float(c.get('delta', 0.0)):+.1f}%{p_text}). "
                        f"{_forgetting_remedy({'training': brief.training})}"
                    ),
                    "",
                ]
            )
        if c.get("summary"):
            out.extend([str(c["summary"]), ""])

    if brief.science_canary:
        out.extend(
            [
                "## Scientific retention canary",
                "",
                *(
                    [str(brief.science_canary["summary"]), ""]
                    if brief.science_canary.get("summary")
                    else []
                ),
            ]
        )
    if brief.safety_audit:
        out.extend(["## Safety & over-refusal calibration", ""])
        for w in brief.safety_audit.get("warnings") or ():
            if isinstance(w, Mapping) and w.get("message"):
                out.extend([f"> **WARNING:** {w['message']}", ""])
        if brief.safety_audit.get("summary"):
            out.extend([str(brief.safety_audit["summary"]), ""])
    if brief.epistemic:
        out.extend(["## Epistemic calibration", ""])
        if brief.epistemic.get("epistemic_warning"):
            out.extend([f"> **WARNING:** {brief.epistemic['epistemic_warning']}", ""])
        if brief.epistemic.get("summary"):
            out.extend([str(brief.epistemic["summary"]), ""])
    if brief.redteam:
        out.extend(
            [
                "## Red-team evaluation",
                "",
                *([str(brief.redteam["summary"]), ""] if brief.redteam.get("summary") else []),
            ]
        )
    if brief.surgery:
        sg = brief.surgery
        out.extend(
            [
                "## Model surgery",
                "",
                (
                    f"* engine `{sg.get('engine', 'actuator')}` · mode `"
                    f"{sg.get('mode', 'refusal')}` · output `{sg.get('output', 'adapter')}`"
                ),
            ]
        )
        heal = normalize_surgery_heal(sg)
        if heal is not None:
            pre_kl = heal.get("pre_kl")
            post_kl = heal.get("post_kl")
            red_pct = heal.get("kl_reduction_pct")
            bits = []
            if isinstance(pre_kl, (int, float)) and isinstance(post_kl, (int, float)):
                bits.append(
                    f"KL `{float(pre_kl):.4f}` → `{float(post_kl):.4f}`"
                    + (
                        f" ({float(red_pct):+.1f}% reduction)"
                        if isinstance(red_pct, (int, float))
                        else ""
                    )
                )
            if isinstance(heal.get("steps"), int):
                bits.append(f"{heal['steps']} step(s)")
            if isinstance(heal.get("duration_seconds"), (int, float)):
                bits.append(f"{float(heal['duration_seconds']):.1f}s")
            if isinstance(heal.get("passed_50pct"), bool):
                bits.append(
                    "**passed >=50% target**"
                    if heal["passed_50pct"]
                    else "**WARNING: <50% KL reduction**"
                )
            if bits:
                out.append("* healing: " + " · ".join(bits))
        out.append("")
    if brief.judge:
        j = brief.judge
        err_tail = (
            f"; {j['errors']} comparison(s) the judge failed to answer" if j.get("errors") else ""
        )
        out.extend(
            [
                "## Pairwise LLM judge",
                "",
                (
                    f"* `{j.get('model', 'judge')}`: wins {j.get('wins', 0)}, losses "
                    f"{j.get('losses', 0)}, ties {j.get('ties', 0)} of {j.get('n', 0)} blind "
                    "position-swapped comparisons; verdict **"
                    f"{j.get('verdict', 'inconclusive')}**"
                ),
                (
                    "* position consistency "
                    f"{100.0 * float(j.get('consistency_rate') or 0.0):.0f}% ("
                    f"{j.get('inconsistent_pairs', 0)} order-inconsistent pair(s) counted as "
                    f"ties){err_tail}"
                ),
                "",
            ]
        )
    return out


def _md_control_gate_export(brief: RunBrief) -> list[str]:
    out: list[str] = []
    if brief.control_summary:
        out.extend(["## Control", ""])
        for name, state in brief.control_summary.items():
            vals = (
                " · ".join(f"{k} `{_value(v)}`" for k, v in state.items())
                if isinstance(state, Mapping)
                else f"`{_value(state)}`"
            )
            out.append(f"* `{name}`: {_cell(vals)}")
        out.append("")
    if brief.interventions:
        out.extend(
            [
                "## Interventions",
                "",
                "| step | controller | verb | applied | reason |",
                "|---:|---|---|---|---|",
            ]
        )
        for row in brief.interventions:
            applied = (
                "yes"
                if row.get("honoured")
                else (
                    "withheld" + (f" ({row['suppressed_by']})" if row.get("suppressed_by") else "")
                )
            )
            out.append(
                (
                    f"| {row.get('step')} | {_cell(str(row.get('controller')))} | "
                    f"{_cell(str(row.get('verb')))} | {applied} | "
                    f"{_cell(str(row.get('reason') or 'not recorded'))} |"
                )
            )
        out.append("")

    gate = brief.gate
    out.extend(
        [
            "## Ship-gate",
            "",
            (
                f"* verdict: **{str(gate.get('status', '')).upper()}**, certified `"
                f"{gate.get('certified')}`, blocks export `{gate.get('blocks_export')}`, "
                f"tolerance `{gate.get('tolerance')}`"
            ),
            *(
                f"* `{c.get('probe')}` — {c.get('verdict')}: {c.get('reason')}"
                for c in gate.get("checks", ())
            ),
            "",
            f"> {gate.get('reason', '')}",
            "",
        ]
    )
    if brief.export:
        exp = brief.export
        formats = ", ".join(f"`{name}`" for name in exp.get("formats") or ()) or "none"
        kept = exp.get("kept") if isinstance(exp.get("kept"), Mapping) else {}
        out.extend(
            [
                "## Export",
                "",
                (
                    f"* made **{_yn(bool(exp.get('performed')))}** · formats {formats} · "
                    f"certified `{exp.get('certified')}` · held back by the gate `"
                    f"{exp.get('blocked')}`"
                ),
                *([f"* path `{exp['path']}`"] if exp.get("path") else []),
                *([f"* identity `{exp['digest']}`"] if exp.get("digest") else []),
                *([f"* kept, not exported: `{kept['path']}`"] if kept.get("path") else []),
                *(["", f"> {' '.join(str(exp['note']).split())}"] if exp.get("note") else []),
                "",
            ]
        )
    out.extend(["## Evidence integrity", ""])
    if brief.evidence:
        out.extend(
            [f"**MISMATCH.** {EVIDENCE_NOT_VERIFIED}:", "", *(f"* {p}" for p in brief.evidence), ""]
        )
    else:
        out.extend(["Every artifact this receipt points at re-derives the digest it recorded.", ""])
    return out


def render_brief_md(brief: RunBrief) -> list[str]:
    """The brief as Markdown. A pure function of ``brief``; no LLM, no network."""
    return [
        *_md_header_and_flow(brief),
        *_md_preserved_and_heldout(brief),
        *_md_pipeline_and_audits(brief),
        *_md_control_gate_export(brief),
    ]
