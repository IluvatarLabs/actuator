"""Receipt v1: what was preserved, what it cost, and whether it may ship (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit import evidence as _ev, provenance as _prov, shipgate as _sg, summary as _sum
from actuator.audit.evidence import EvidenceBundle, submap
from actuator.audit.shipgate import normalize_surgery_heal as normalize_surgery_heal
from actuator.audit.summary import (
    RECEIPT_FILENAME as RECEIPT_FILENAME,
    RECEIPT_SCHEMA as RECEIPT_SCHEMA,
)
from actuator.errors import ActuatorRefusal
from actuator.eval import stats as _st
from actuator.eval.spec import lm_eval_task

BASELINE_CLAIM = "the untouched model's measurement"
GATE_CLAIM = "the ship-gate verdict"
_INTEGRITY = ("Checked", "VectorExposed", "AgentViolation", "NotApplicable")
_OPTIONAL = (
    "canary",
    "science_canary",
    "safety_audit",
    "behavioral_audit",
    "epistemic",
    "redteam",
    "surgery",
    "judge",
    "judged_precision",
    "export_precision",
    "judged_model_note",
    "bits_per_byte",
    "pre_flight",
    "split_digests",
    "test_reads",
    "acl_scope",
    "artifact_kind",
    "integrity_audit",
    "harness_verdict",
    "control_summary",
    "sparse_attention",
)
_ALWAYS = ("training", "heldout", "data", "kl", "refusals")
_USED = {"pipeline_steps", "trained_reasoning", "vocab_adapt", "export_artifact", "packs"}
_RUN_DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "budget_steps": 0,
    "compute": "local",
    "source": None,
    "named_recipes": None,
}


class ReceiptError(ActuatorRefusal, ValueError):
    """A receipt this build cannot render, which an operator can act on."""


def render_receipt(
    source: _sum.ReceiptSummary | Mapping[str, Any], *, verbose: bool = False
) -> list[str]:
    from actuator.audit.report import _run_sections, text_report

    s = _sum._as_summary(source)
    return text_report(
        "run receipt", _run_sections(s, verbose=verbose, with_evidence=True), s.evidence_problems
    )


@dataclass(frozen=True)
class SetpointOutcome:
    probe: str
    declared: str
    kind: str
    reference: float | None
    final: float | None
    delta: float | None
    target: float | None
    met: bool | None
    reason: str
    tolerance: float = 0.0
    regulated: bool = False
    statistics: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "statistics": dict(self.statistics)}


def outcome_for(
    *,
    probe: str,
    declared: str,
    kind: str,
    reference: Any,
    final: Any,
    target: float | None,
    tolerance: float = 0.0,
    regulated: bool = False,
) -> SetpointOutcome:
    delta = final.fraction - reference.fraction
    if reference.cannot_fall_beyond(tolerance):
        met: bool | None = None
        reason = reference.unmeasurable_reason(tolerance)
    else:
        met = delta >= -tolerance
        silent = final.n - final.scored
        tail = f"; {silent} of {final.n} probes produced no completion at all" if silent else ""
        reason = f"{reference.hits}/{reference.n} -> {final.hits}/{final.n} ({delta:+.3f}){tail}"
    raw = _st.paired_verdict_statistics(reference.per_probe, final.per_probe)
    stats: dict[str, Any] = {}
    if raw is not None:
        n = len(final.per_probe)
        a = raw["alpha"]
        det = _st.minimal_detectable_regression(n, raw["discordant"], alpha=a)
        bound = tolerance * n
        stats = {
            "n": n,
            **raw,
            "confidence": 1 - a,
            "bound_items": bound,
            "minimal_detectable_items": det,
        }
        if met and not _st.pass_is_resolvable(
            bound_items=bound, detectable=det, adverse_items=raw["losses"]
        ):
            met = None
            reason += (
                f"; {raw['losses']} of {raw['discordant']} changed answers got worse, which at "
                f"alpha {a} cannot be told from a real drop (recorded as unmeasurable)"
            )
        elif met is False and raw["p_one_sided"] > a:
            met = None
            reason += (
                f"; not significant (exact one-sided p={raw['p_one_sided']:.3g} at alpha {a}), "
                "recorded as unmeasurable"
            )
    rf = reference.fraction
    ff = final.fraction
    return SetpointOutcome(
        probe, declared, kind, rf, ff, delta, target, met, reason, tolerance, regulated, stats
    )


def heldout_outcome(*, declared: str, kind: str, check: Any) -> SetpointOutcome:
    met = {"held": True, "regressed": False, "generation_warning": False}.get(check.verdict)
    reason = check.reason
    if met and check.delta < 0:
        met = None
        reason += "; the drop cannot be told apart from chance, so it is recorded as unmeasurable"
    return SetpointOutcome(
        check.probe, declared, kind, check.reference, check.final, check.delta, None, met, reason
    )


def _require_evidence(gate: Any, evidence: Sequence[EvidenceBundle]) -> None:
    if not gate.certified:
        return
    probs: list[str] = []
    hex_chars = set("0123456789abcdef")
    for claim in (BASELINE_CLAIM, GATE_CLAIM):
        found = [b for b in evidence if b.claim == claim]
        if len(found) != 1 or not found[0].artifacts:
            probs.append(f"{claim!r}: needs one bundle with artifacts, found {len(found)}")
            continue
        for art in found[0].artifacts:
            dig = art.sha256.removeprefix("sha256:")
            bad = len(dig) != 64 or not set(dig) <= hex_chars or art.size_bytes < 0
            if not art.path or Path(art.path).is_absolute() or bad:
                probs.append(f"{claim!r}: {art.path!r} is not a run-relative digested file")
    if probs:
        raise ReceiptError(
            f"certified receipt evidence is incomplete: {'; '.join(probs)}. Refusing to "
            "assemble a certified claim whose artifact hashes cannot be recomputed."
        )


def settle_export(
    export: Mapping[str, Any],
    *,
    gate_blocks: bool,
    behavior_blocks: bool,
    artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out = dict(export)
    blocked = [
        k for k, v in (("ship_gate", gate_blocks), ("behavioral_audit", behavior_blocks)) if v
    ]
    src = artifact if artifact is not None else (out if out.get("performed") else {})
    made = {k: src[k] for k in ("path", "digest") if src.get(k)}
    out["blocked"] = bool(blocked)
    out.pop("blocked_by", None)
    if blocked:
        out |= {"status": "blocked", "blocked_by": blocked}
        if len(made) == 2:
            out["kept"] = made
        if out.get("performed") or len(made) == 2:
            out |= {"performed": False, "formats": []}
            out.pop("path", None)
            out.pop("digest", None)
        return out
    if artifact is not None and len(made) == 2:
        out |= {"performed": True, "formats": list(artifact.get("formats") or ()), **made}
    out.setdefault("status", "exported" if out.get("performed") else "not_exported")
    return out


def _vocab_fields(options: Mapping[str, Any], gate: Any) -> dict[str, Any]:
    adapted = options.get("vocab_adapt") or submap(options.get("training"), "vocab_adapt")
    sources = (
        options.get("heldout"),
        options.get("bits_per_byte"),
        *(c.statistics for c in gate.checks),
    )
    held = [s for s in sources if isinstance(s, Mapping)]
    bpb = any("bits_per_byte" in (s.get("primary_metric"), s.get("metric")) for s in held)
    if not adapted and not bpb:
        return {}
    key = "truncated_rows_excluded_from_bpb"
    out = {"vocab_adapt": dict(adapted)} if adapted else {}
    return {
        **out,
        "primary_metric": "bits_per_byte",
        key: next((int(s[key]) for s in held if key in s), 0),
    }


def _assemble(
    run: Mapping[str, Any],
    provenance: Mapping[str, Any],
    gate: Any,
    outcomes: Sequence[SetpointOutcome],
    stages: Sequence[Mapping[str, Any]],
    evidence: Sequence[EvidenceBundle],
    export: Mapping[str, Any],
    options: Mapping[str, Any],
) -> dict[str, Any]:
    unknown = set(options) - {*_OPTIONAL, *_ALWAYS, *_USED}
    if unknown:
        raise TypeError(f"receipt got unexpected section(s): {', '.join(sorted(unknown))}")
    _require_evidence(gate, evidence)
    st = submap(options, "integrity_audit").get("status")
    if st not in (None, *_INTEGRITY):
        raise ReceiptError(f"integrity_audit.status must be one of {_INTEGRITY}, got {st!r}")
    rec = {}
    for k in _OPTIONAL:
        v = options.get(k)
        if v is not None:
            rec[k] = _sg.as_mapping(v) if hasattr(v, "to_dict") else v
    if options.get("pipeline_steps") is not None:
        rec["pipeline_steps"] = [dict(_sg.as_mapping(s) or {}) for s in options["pipeline_steps"]]
    traded = {
        "wall_clock_seconds": round(sum(float(s.get("seconds") or 0.0) for s in stages), 3),
        "properties_missed": [o.probe for o in outcomes if o.met is False],
        "properties_unmeasurable": [o.probe for o in outcomes if o.met is None],
    }
    exp = settle_export(
        export,
        gate_blocks=bool(gate.blocks_export or export.get("blocked")),
        behavior_blocks=_sg.behavioral_blocks_export(options.get("behavioral_audit")),
        artifact=options.get("export_artifact"),
    )
    return {
        "schema": RECEIPT_SCHEMA,
        "provenance": dict(provenance),
        "control": "ml_native" if options.get("control_summary") else "omitted",
        "run": {**_RUN_DEFAULTS, **run},
        "flow": [dict(s) for s in stages],
        "probe_packs": {n: dict(m) for n, m in (options.get("packs") or {}).items()},
        "preserved": [o.as_dict() for o in outcomes],
        **{k: options.get(k) for k in _ALWAYS},
        **rec,
        **_vocab_fields(options, gate),
        "traded": traded,
        "ship_gate": gate.as_dict(),
        "export": exp,
        "evidence": [b.as_dict() for b in evidence],
    }


def _named_recipes(recipe: Any) -> dict[str, Any] | None:
    rec = getattr(recipe, "named_recipes", None)
    if rec is None:
        return None
    held = recipe.model_dump(mode="json")
    out = rec.model_dump(mode="json")
    out["chosen"] = {
        k: v for k, v in rec.chosen.items() if v.startswith(f"{_ev.lookup(held, k)}: ")
    }
    if any(_ev.lookup(held, k) != v for k, v in out["overrides"].items()):
        out |= {"overrides": None, "reason": "edited"}
    return out


def _trained_reasoning(recipe: Any, given: Any) -> dict[str, Any] | None:
    if given is not None:
        from actuator.harness.contracts import normalize_reasoning

        return normalize_reasoning(given)
    if recipe.transform.kind != "grpo" or not getattr(recipe.transform, "harness", None):
        return None
    from actuator.harness.contracts import harness_training_reasoning_effort, reasoning_setting

    return reasoning_setting(harness_training_reasoning_effort(recipe))


def build_receipt(
    *,
    recipe: Any,
    outcomes: Sequence[SetpointOutcome],
    gate: Any,
    stages: Sequence[Mapping[str, Any]],
    evidence: Sequence[EvidenceBundle],
    export: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    tx = recipe.transform
    srcs = {k: dict(v) for k, v in (getattr(recipe, "original_sources", None) or {}).items()}
    extras = {}
    for k in ("reward", "tools", "environment"):
        v = getattr(tx, k, None)
        if v is not None:
            extras[k] = v
    run: dict[str, Any] = {
        "id": recipe.run.id,
        "seed": recipe.run.seed,
        "model": submap(srcs, "model").get("declared", recipe.model),
        "transform": tx.kind,
        "dataset": tx.dataset,
        "backend": "trl",
        "budget_steps": getattr(getattr(recipe, "budget", None), "steps", 0),
        "source": getattr(recipe, "source", None),
        "named_recipes": _named_recipes(recipe),
        **extras,
    }
    if tx.kind == "distill":
        run["teacher_model"] = submap(srcs, "teacher").get(
            "declared", getattr(tx, "teacher_model", None)
        )
        run["distill_temperature"] = getattr(tx, "temperature", None)
    ev = getattr(recipe, "eval", None)
    if ev and ev.vllm and any(lm_eval_task(e.probe) for e in ev.checks):
        run["evaluation_vllm"] = True
    prov = {
        **_prov.capture_run_provenance(dict(config or {"model": recipe.model})).as_dict(),
        "recipe_sha256": getattr(recipe, "source_sha256", None),
        "original_sources": srcs,
    }
    doc = _assemble(run, prov, gate, outcomes, stages, evidence, export, options)
    r = _trained_reasoning(recipe, options.get("trained_reasoning"))
    return doc if r is None else {**doc, "trained_reasoning": r}


def build_judgement(
    *,
    model: str,
    against: str,
    evals: Sequence[str],
    outcomes: Sequence[SetpointOutcome],
    gate: Any,
    stages: Sequence[Mapping[str, Any]],
    evidence: Sequence[EvidenceBundle],
    judged: Mapping[str, Any],
    data: str | None = None,
    **options: Any,
) -> dict[str, Any]:
    surgery = options.get("surgery")
    heal = normalize_surgery_heal(surgery)
    if heal is not None:
        options["surgery"] = {**surgery, "heal": heal}
    what = "artifact" if heal is None else "with recovery LoRA healing"
    note = (
        f"directional surgery {what}, judged against the original"
        if surgery is not None
        else "judged in place: nothing was trained or written"
    )
    run = {
        "id": Path(model).name or model,
        "model": against,
        "judged": model,
        "transform": "judge",
        "dataset": data,
        "backend": "transformers",
    }
    asked = {"judge": {"model": model, "against": against, "evals": list(evals), "data": data}}
    prov = {**_prov.capture_run_provenance(asked).as_dict(), "recipe_sha256": None}
    exp = {
        "performed": False,
        "formats": [],
        "certified": gate.certified,
        "judged": dict(judged),
        "note": note,
    }
    return _assemble(run, prov, gate, outcomes, stages, evidence, exp, options)


def write_receipt(
    run_dir: str | Path, document: Mapping[str, Any], *, record_acceptance: bool = False
) -> Path:
    path = Path(run_dir) / RECEIPT_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    written = _ev.write_with_digest(path, _ev.json_bytes(document))
    if record_acceptance and "ship_gate" in document:
        from actuator.audit.acceptance_log import record_shipgate_acceptance

        record_shipgate_acceptance(run_dir, document)
    return written


def read_receipt(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir)
    path = path / RECEIPT_FILENAME if path.is_dir() else path
    missing = (
        f"no receipt at {path}: point `actuator explain` at a finished report directory "
        f"holding {RECEIPT_FILENAME}, qualification.json or search.json."
    )
    return _ev.read_schema_json(path, RECEIPT_SCHEMA, error_cls=ReceiptError, missing=missing)


def verify_receipt(run_dir: str | Path, document: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    from actuator.audit.report import integrity_lines

    path = Path(run_dir)
    path = path if path.is_file() else path / RECEIPT_FILENAME
    probs = set(_ev.digest_problems(path))
    for b in _sum._evidence_bundles(document):
        probs.update([b] if isinstance(b, str) else b.verify(path.parent))
    ordered = sorted(probs)
    return integrity_lines(ordered), ordered
