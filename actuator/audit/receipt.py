"""Receipt v1 — what was preserved, what it cost, and whether it may ship (pure stdlib)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit._receipt_render import (
    EVIDENCE_NOT_VERIFIED,
    NO_CONTROL,
    RECEIPT_FILENAME,
    RECEIPT_SCHEMA,
    WIDTH,
    _evidence_bundles,
    _row,
    normalize_surgery_heal,
    render_receipt,
)
from actuator.audit.evidence import EvidenceBundle, digest_problems, write_with_digest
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
    "EVIDENCE_NOT_VERIFIED",
    "NO_CONTROL",
    "RECEIPT_FILENAME",
    "RECEIPT_SCHEMA",
    "WIDTH",
    "ReceiptError",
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


_CERTIFIED_EVIDENCE_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "the untouched model's measurement": ("artifacts",),
    "the controlled run": ("run_record", "artifacts"),
    "the ship-gate verdict": ("run_record", "artifacts"),
}
_OMITTED_CONTROL_EVIDENCE_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "the untouched model's measurement": ("artifacts",),
    "the ship-gate verdict": ("artifacts",),
}
_INTEGRITY_AUDIT_STATUSES = frozenset(
    {"Checked", "VectorExposed", "AgentViolation", "NotApplicable"}
)

_BUILD_RECEIPT_OPT_DEFAULTS: dict[str, Any] = {
    "packs": (),
    "calibration": None,
    "training": None,
    "heldout": None,
    "data": None,
    "kl": None,
    "refusals": None,
    "control_summary": None,
    "canary": None,
    "science_canary": None,
    "safety_audit": None,
    "behavioral_audit": None,
    "epistemic": None,
    "redteam": None,
    "surgery": None,
    "judge": None,
    "judged_precision": None,
    "export_precision": None,
    "judged_model_note": None,
    "bits_per_byte": None,
    "integrity_audit": None,
    "pre_flight": None,
    "pipeline_steps": None,
    "harness_verdict": None,
    "split_digests": None,
    "test_reads": None,
    "acl_scope": None,
    "artifact_kind": None,
    "trained_reasoning": None,
    "vocab_adapt": None,
}
_BUILD_JUDGEMENT_OPT_DEFAULTS: dict[str, Any] = {
    "data": None,
    "export_artifact": None,
    "heldout": None,
    "kl": None,
    "refusals": None,
    "canary": None,
    "safety_audit": None,
    "behavioral_audit": None,
    "epistemic": None,
    "redteam": None,
    "surgery": None,
    "bits_per_byte": None,
    "integrity_audit": None,
    "vocab_adapt": None,
}


def _validate_opts(
    fn_name: str, defaults: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, Any]:
    unknown = sorted(set(options) - set(defaults))
    if unknown:
        raise TypeError(f"{fn_name}() got unexpected keyword argument(s): {', '.join(unknown)}")
    return {**defaults, **options}


def compute_bits_per_byte(total_nll_nats: float, total_utf8_bytes: int) -> float | None:
    """Convert total negative log-likelihood in nats over UTF-8 bytes into bits per byte."""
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


def bits_per_byte_from_nll(mean_nll_nats: float, token_count: int, utf8_bytes: int) -> float | None:
    """Compute bits per byte from mean per-token NLL (nats), token count, and UTF-8 byte count."""
    if any(isinstance(v, bool) for v in (mean_nll_nats, token_count, utf8_bytes)):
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
                    raise ReceiptError(f"bits_per_byte[{key!r}] must be finite, got {item!r}")
                cleaned[str(key)] = item if isinstance(item, int) else num
            else:
                cleaned[str(key)] = item
        return cleaned
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReceiptError(
            f"bits_per_byte must be a finite float or mapping, got {type(value).__name__}"
        )
    num = float(value)
    return num if math.isfinite(num) else None


def _normalize_integrity_audit(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ReceiptError(f"integrity_audit must be a mapping, got {type(value).__name__}")
    audit = dict(value)
    status = audit.get("status")
    if status is not None and status not in _INTEGRITY_AUDIT_STATUSES:
        raise ReceiptError(
            (
                f"integrity_audit.status must be one of {sorted(_INTEGRITY_AUDIT_STATUSES)}, "
                f"got {status!r}"
            )
        )
    for key in ("verdict", "source"):
        if audit.get(key) is not None and not isinstance(audit[key], str):
            raise ReceiptError(
                f"integrity_audit.{key} must be text, got {type(audit[key]).__name__}"
            )
    summary = audit.get("summary")
    if summary is not None:
        if (
            isinstance(summary, (str, bytes))
            or not isinstance(summary, Sequence)
            or not all(isinstance(x, str) for x in summary)
        ):
            raise ReceiptError("integrity_audit.summary must be a list of lines of text")
        audit["summary"] = list(summary)
    return audit


@dataclass(frozen=True)
class SetpointOutcome:
    """One declared property, measured before and after: the receipt's first clause."""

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
    target_wire: str = ""
    target_unit: str = ""
    regulated: bool = False
    statistics: Mapping[str, Any] = field(default_factory=dict, hash=False)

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


def _target_phrase(target: float | None, wire: str, unit: str) -> str:
    if target is None:
        return "a target set at SETPOINT_CAL"
    domain = ", ".join(x for x in (wire, unit) if x)
    return f"{target:.6g}" + (f" ({domain})" if domain else "")


def _paired_statistics(reference: Any, final: Any, tolerance: float) -> dict[str, Any]:
    stats = paired_verdict_statistics(reference.per_probe, final.per_probe, alpha=ALPHA)
    if (stats) is None:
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


def _under_resolved_reason(probe: str, statistics: Mapping[str, Any]) -> str:
    det = statistics["minimal_detectable_items"]
    resolution = (
        "no net regression of any size reaches significance at this discordance"
        if det is None
        else (
            "the smallest net regression distinguishable from churn at alpha "
            f"{statistics['alpha']} is {det} items"
        )
    )
    return (
        f"the declared tolerance permits a fall of {statistics['bound_items']:g} of {statistics['n']} probes, "
        f"but {statistics['discordant']} changed between the two measurements ({statistics['losses']} of them regressions) "
        f"and {resolution}; a pass this instrument cannot resolve is recorded as unmeasurable, not as preservation of {probe}"
    )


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
    """Adjudicate one preserve entry from its two ``PackScore``s."""
    delta = final.fraction - reference.fraction
    silent = final.n - final.scored
    unscored = f"; {silent} of {final.n} probes produced no completion at all" if silent else ""
    where = _target_phrase(target, target_wire, target_unit)
    if reference.cannot_fall_beyond(tolerance):
        met: bool | None = None
        reason = reference.unmeasurable_reason(tolerance)
    elif kind == "no_regression":
        met = delta >= -tolerance
        reason = (
            f"{reference.hits}/{reference.n} -> {final.hits}/{final.n} ({delta:+.3f}){unscored}"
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
            f"{reason}; the drop is not significant (exact one-sided p={statistics['p_one_sided']:.3g} "
            f"at alpha {statistics['alpha']}), so it cannot be told apart from chance and is recorded as unmeasurable, not as missed"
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
    """Build the ``heldout`` preserve entry from the ship-gate's check on it."""
    met = {"held": True, "regressed": False, "generation_warning": False}.get(check.verdict)
    reason = check.reason
    if met is True and check.delta < 0:
        met = None
        reason = (
            f"{reason}; the drop cannot be told apart from chance and is recorded as "
            "unmeasurable, not as missed"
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


def _apply_combined_export_blocking(
    export_doc: dict[str, Any],
    *,
    perf_blocked: bool,
    behavior_blocked: bool,
    export_artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist ``export.blocked`` / ``export.status`` as the OR of ship-gate and behavioral blocking."""
    combined = bool(perf_blocked or behavior_blocked)
    export_doc["blocked"] = combined
    blocked_by = [
        *(["ship_gate"] if perf_blocked else []),
        *(["behavioral_audit"] if behavior_blocked else []),
    ]

    if export_artifact is not None:
        art_path = export_artifact.get("path")
        art_digest = export_artifact.get("digest")
        if isinstance(art_path, str) and art_path and isinstance(art_digest, str) and art_digest:
            if combined:
                export_doc["performed"], export_doc["formats"] = False, []
                export_doc.pop("path", None)
                export_doc.pop("digest", None)
                export_doc["kept"] = {"path": art_path, "digest": art_digest}
            else:
                export_doc["performed"], export_doc["formats"] = (
                    True,
                    list(export_artifact.get("formats") or []),
                )
                export_doc["path"], export_doc["digest"] = art_path, art_digest
    elif combined and export_doc.get("performed"):
        art_path = export_doc.get("path")
        art_digest = export_doc.get("digest")
        if isinstance(art_path, str) and art_path and isinstance(art_digest, str) and art_digest:
            export_doc.setdefault("kept", {"path": art_path, "digest": art_digest})
        export_doc["performed"], export_doc["formats"] = False, []
        export_doc.pop("path", None)
        export_doc.pop("digest", None)

    if combined:
        export_doc["status"], export_doc["blocked_by"] = "blocked", blocked_by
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
        return not bool(
            behavioral_audit.get("certified")
            if "certified" in behavioral_audit
            else behavioral_audit.get("passed")
        )
    return False


def _vocab_adapt_receipt_fields(
    *,
    vocab_adapt: Mapping[str, Any] | None,
    training: Mapping[str, Any] | None,
    heldout: Mapping[str, Any] | None,
    bpb_value: Any,
    gate: Any,
) -> dict[str, Any]:
    resolved_va = (
        dict(vocab_adapt)
        if isinstance(vocab_adapt, Mapping)
        else (
            dict(training["vocab_adapt"])
            if isinstance(training, Mapping) and isinstance(training.get("vocab_adapt"), Mapping)
            else None
        )
    )
    gate_primary_bpb = False
    gate_trunc = None
    for chk in getattr(gate, "checks", ()) or ():
        stats = getattr(chk, "statistics", None)
        if isinstance(stats, Mapping):
            gate_primary_bpb = gate_primary_bpb or (stats.get("primary_metric") == "bits_per_byte")
            if "truncated_rows_excluded_from_bpb" in stats and gate_trunc is None:
                gate_trunc = int(stats["truncated_rows_excluded_from_bpb"])
    heldout_bpb = isinstance(heldout, Mapping) and (
        heldout.get("primary_metric") == "bits_per_byte" or heldout.get("metric") == "bits_per_byte"
    )
    bpb_primary = (
        isinstance(bpb_value, Mapping) and bpb_value.get("primary_metric") == "bits_per_byte"
    )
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


def _named_recipes(recipe: Any) -> dict[str, Any] | None:
    record = getattr(recipe, "named_recipes", None)
    if record is None:
        return None

    def held(dotted: str) -> Any:
        node = recipe
        for part in dotted.split("."):
            node = getattr(node, part, None)
        return node

    chosen = {k: v for k, v in record.chosen.items() if v.startswith(f"{held(k)}: ")}
    if all(held(k) == v for k, v in record.overrides.items()):
        return {**record.model_dump(mode="json"), "chosen": chosen}
    return {"names": list(record.names), "overrides": None, "reason": "edited", "chosen": chosen}


def _artifact_metadata_problems(artifact: Any) -> tuple[str, ...]:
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
        or any(c not in "0123456789abcdef" for c in payload)
    ):
        problems.append("artifact sha256 is not a canonical sha256 digest")
    if int(getattr(artifact, "size_bytes", -1)) < 0:
        problems.append("artifact size_bytes is negative")
    return tuple(problems)


def _require_certified_evidence(
    gate: Any, evidence: Sequence[EvidenceBundle], requirements: Mapping[str, tuple[str, ...]]
) -> None:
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
            problems.append(f"{claim!r}: expected one bundle, found {len(matches)}")
            continue
        bundle = matches[0]
        missing = [f for f in fields if not getattr(bundle, f)]
        if missing:
            problems.append(f"{claim!r}: missing {', '.join(missing)}")
            continue
        req_arts = [
            *([bundle.run_record] if "run_record" in fields else []),
            *(bundle.artifacts if "artifacts" in fields else ()),
        ]
        invalid = [
            p for art in req_arts if art is not None for p in _artifact_metadata_problems(art)
        ]
        if invalid:
            problems.append(f"{claim!r}: " + ", ".join(invalid))
    if problems:
        raise ReceiptError(
            "certified receipt evidence is incomplete: "
            + "; ".join(problems)
            + (
                ". Refusing to assemble a certified claim whose run and artifact hashes "
                "cannot be recomputed."
            )
        )


def _traded(
    compiled: Any,
    contract: Mapping[str, Any] | None,
    stages: Sequence[Mapping[str, Any]],
    outcomes: Sequence[SetpointOutcome],
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    contract = dict(contract or {})
    final_knobs = dict(contract.get("knobs") or {})
    applied = dict(contract.get("applied_writes") or {})
    shadowed = dict(contract.get("shadow_writes") or {})
    cfg = dict(config if config is not None else (getattr(compiled, "config", None) or {}))
    origin_map = getattr(compiled, "origin", None) or {}
    knobs = [
        {
            "knob": name,
            "envelope": [spec.get("min"), spec.get("max")],
            "default": spec.get("default"),
            "final": final_knobs.get(name),
            "writers": (writers := [str(w.get("controller")) for w in spec.get("writers", ())]),
            "applied_writes": sum(applied.get(w, 0) for w in writers),
            "shadow_writes": sum(shadowed.get(w, 0) for w in writers),
            "origin": origin_map.get(f"knobs.{name}", ""),
        }
        for name, spec in dict(cfg.get("knobs", {})).items()
    ]
    return {
        "measured": bool(contract),
        "knobs": knobs,
        "verbs_applied": dict(contract.get("verbs_applied") or {}),
        "steps_run": contract.get("steps"),
        "budget_steps": contract.get("budget"),
        "wall_clock_seconds": round(sum(float(s.get("seconds") or 0.0) for s in stages), 3),
        "properties_missed": [o.probe for o in outcomes if o.met is False],
        "properties_unmeasurable": [o.probe for o in outcomes if o.met is None],
        "properties_regulated": [o.probe for o in outcomes if o.regulated],
    }


def _interventions(contract: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    return [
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
        for raw in dict(contract or {}).get("breaches") or ()
        for row in (dict(raw),)
    ]


def _trained_reasoning_of(recipe: Any, explicit: Mapping[str, Any] | None) -> dict[str, Any] | None:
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


def _build_run_block(
    resolved_recipe: Any, original_sources: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    transform = resolved_recipe.transform
    evaluation = getattr(resolved_recipe, "evaluation", None)
    preserve = getattr(resolved_recipe, "preserve", ()) or ()
    return {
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
            k: v
            for k in ("reward", "tools", "environment")
            if (v := getattr(transform, k, None)) is not None
        },
        **(
            {"evaluation_vllm": True}
            if evaluation is not None
            and getattr(evaluation, "vllm", False)
            and any(lm_eval_task(e.probe) is not None for e in preserve)
            else {}
        ),
        "objective_leverage": getattr(resolved_recipe, "objective_leverage", None),
        "budget_steps": getattr(getattr(resolved_recipe, "budget", None), "steps", 0),
        "compute": getattr(resolved_recipe, "compute", "local"),
        "source": getattr(resolved_recipe, "source", None),
        "named_recipes": _named_recipes(resolved_recipe),
    }


def _optional_receipt_sections(
    opts: Mapping[str, Any], *, bpb_value: Any, audit_value: Any, reasoning_block: Any
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "canary",
        "science_canary",
        "safety_audit",
        "behavioral_audit",
        "epistemic",
        "redteam",
        "surgery",
        "judge",
    ):
        if opts[key] is not None:
            out[key] = dict(opts[key])
    for key in ("judged_precision", "export_precision", "judged_model_note"):
        if opts[key] is not None:
            out[key] = opts[key]
    if bpb_value is not None:
        out["bits_per_byte"] = bpb_value
    if audit_value is not None:
        out["integrity_audit"] = audit_value
    if opts["pre_flight"]:
        out["pre_flight"] = dict(opts["pre_flight"])
    if opts["pipeline_steps"] is not None:
        out["pipeline_steps"] = [
            dict(s.to_dict()) if hasattr(s, "to_dict") else dict(s) for s in opts["pipeline_steps"]
        ]
    hv = opts["harness_verdict"]
    if hv is not None:
        out["harness_verdict"] = dict(hv.to_dict()) if hasattr(hv, "to_dict") else dict(hv)
    if opts["split_digests"] is not None:
        out["split_digests"] = {str(k): str(v) for k, v in opts["split_digests"].items()}
    if opts["test_reads"] is not None:
        out["test_reads"] = int(opts["test_reads"])
    for key in ("acl_scope", "artifact_kind"):
        if opts[key] is not None:
            out[key] = str(opts[key])
    if reasoning_block is not None:
        out["trained_reasoning"] = reasoning_block
    return out


def build_receipt(
    *,
    compiled: Any = None,
    outcomes: Sequence[SetpointOutcome],
    gate: Any,
    stages: Sequence[Mapping[str, Any]],
    evidence: Sequence[EvidenceBundle],
    export: Mapping[str, Any],
    recipe: Any = None,
    config: Mapping[str, Any] | None = None,
    contract: Mapping[str, Any] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Assemble the receipt document. Pure; writes nothing."""
    opts = _validate_opts("build_receipt", _BUILD_RECEIPT_OPT_DEFAULTS, options)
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
        r: dict(rec)
        for r, rec in (getattr(resolved_recipe, "original_sources", None) or {}).items()
    }
    regulated = {o.probe for o in outcomes if o.regulated}
    origin_map = getattr(compiled, "origin", None) or {}
    export_doc = _apply_combined_export_blocking(
        dict(export),
        perf_blocked=bool(getattr(gate, "blocks_export", False)) or bool(export.get("blocked")),
        behavior_blocked=_behavioral_blocks_export(opts["behavioral_audit"]),
    )
    bpb_value = _normalize_bits_per_byte(opts["bits_per_byte"])
    audit_value = _normalize_integrity_audit(opts["integrity_audit"])
    reasoning_block = _trained_reasoning_of(resolved_recipe, opts["trained_reasoning"])
    va_fields = _vocab_adapt_receipt_fields(
        vocab_adapt=opts["vocab_adapt"],
        training=opts["training"],
        heldout=opts["heldout"],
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
        "control": "attached"
        if contract
        else ("ml_native" if opts["control_summary"] else "omitted"),
        **(
            {"control_summary": dict(opts["control_summary"])}
            if opts["control_summary"] is not None
            else {}
        ),
        "training": dict(opts["training"]) if opts["training"] is not None else None,
        "run": _build_run_block(resolved_recipe, original_sources),
        "flow": [dict(s) for s in stages],
        "sensors": [
            {
                "registry": b.registry,
                "wire": b.wire,
                "variant": b.variant,
                "origin": origin_map.get(f"signals.{b.wire}", ""),
            }
            for b in (getattr(compiled, "sensors", None) or {}).values()
        ],
        "probe_packs": {name: dict(meta) for name, meta in dict(opts["packs"]).items()},
        "gains": {cid: dict(g) for cid, g in dict(getattr(compiled, "gains", {}) or {}).items()},
        "steered": [p for p in (getattr(compiled, "steered", ()) or ()) if p in regulated],
        "calibration": dict(opts["calibration"] or {}),
        "preserved": [o.as_dict() for o in outcomes],
        "heldout": dict(opts["heldout"]) if opts["heldout"] is not None else None,
        "data": dict(opts["data"]) if opts["data"] is not None else None,
        "kl": dict(opts["kl"]) if opts["kl"] is not None else None,
        "refusals": dict(opts["refusals"]) if opts["refusals"] is not None else None,
        **_optional_receipt_sections(
            opts, bpb_value=bpb_value, audit_value=audit_value, reasoning_block=reasoning_block
        ),
        **va_fields,
        "traded": _traded(compiled, contract, stages, outcomes, config=resolved_config),
        "interventions": _interventions(contract),
        "ship_gate": gate.as_dict(),
        "export": export_doc,
        "contract": dict(contract) if contract else None,
        "evidence": [b.as_dict() for b in evidence],
    }


def build_judgement(
    *,
    model: str,
    against: str,
    evals: Sequence[str],
    outcomes: Sequence[SetpointOutcome],
    gate: Any,
    stages: Sequence[Mapping[str, Any]],
    evidence: Sequence[EvidenceBundle],
    packs: Mapping[str, Mapping[str, Any]],
    judged: Mapping[str, Any],
    **options: Any,
) -> dict[str, Any]:
    """Assemble the receipt of ``actuator eval MODEL --against ORIGINAL``. Pure; writes nothing."""
    opts = _validate_opts("build_judgement", _BUILD_JUDGEMENT_OPT_DEFAULTS, options)
    _require_certified_evidence(gate, evidence, _OMITTED_CONTROL_EVIDENCE_REQUIREMENTS)
    bpb_value = _normalize_bits_per_byte(opts["bits_per_byte"])
    audit_value = _normalize_integrity_audit(opts["integrity_audit"])
    va_fields = _vocab_adapt_receipt_fields(
        vocab_adapt=opts["vocab_adapt"],
        training=None,
        heldout=opts["heldout"],
        bpb_value=bpb_value,
        gate=gate,
    )
    config = {
        "judge": {"model": model, "against": against, "evals": list(evals), "data": opts["data"]}
    }
    surgery_block = dict(opts["surgery"]) if opts["surgery"] is not None else None
    heal_block = normalize_surgery_heal(surgery_block) if surgery_block is not None else None
    if surgery_block is not None and heal_block is not None:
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
    behavior_blocked = _behavioral_blocks_export(opts["behavioral_audit"])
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
        export_artifact=opts["export_artifact"],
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
            "dataset": opts["data"],
            "backend": "transformers",
            "objective_leverage": None,
            "budget_steps": 0,
            "compute": "local",
            "source": None,
            "named_recipes": None,
        },
        "flow": [dict(s) for s in stages],
        "sensors": [],
        "probe_packs": {name: dict(meta) for name, meta in packs.items()},
        "gains": {},
        "steered": [],
        "calibration": {},
        "preserved": [o.as_dict() for o in outcomes],
        "heldout": dict(opts["heldout"]) if opts["heldout"] is not None else None,
        "data": None,
        "kl": dict(opts["kl"]) if opts["kl"] is not None else None,
        "refusals": dict(opts["refusals"]) if opts["refusals"] is not None else None,
        **{
            k: dict(opts[k])
            for k in ("canary", "safety_audit", "behavioral_audit", "epistemic", "redteam")
            if opts[k] is not None
        },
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


def write_receipt(
    run_dir: str | Path,
    document: Mapping[str, Any],
    *,
    record_acceptance: bool = False,
    acceptance_log_path: str | Path | None = None,
    override_reason: str | None = None,
) -> Path:
    """Write ``receipt.json`` and its digest atomically; optionally append acceptance log."""
    path = Path(run_dir) / RECEIPT_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    written = write_with_digest(
        path, (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    )
    if (record_acceptance or acceptance_log_path is not None) and "ship_gate" in document:
        from actuator.audit.acceptance_log import record_shipgate_acceptance

        record_shipgate_acceptance(
            run_dir, document, log_path=acceptance_log_path, override_reason=override_reason
        )
    return written


def read_receipt(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir)
    if path.is_dir():
        path = path / RECEIPT_FILENAME
    if not path.exists():
        raise ReceiptError(
            f"no receipt at {path}: `actuator explain` reads the report directory a run, workflow or "
            f"search wrote its document into ({RECEIPT_FILENAME}, qualification.json or search.json), "
            "and a run, workflow or search that has not finished has not written its document yet. Point it at that report directory."
        )
    document = json.loads(path.read_text())
    schema = document.get("schema")
    if schema != RECEIPT_SCHEMA:
        raise ReceiptError(
            f"{path} declares schema {schema!r}; this build renders {RECEIPT_SCHEMA!r}. "
            "Rendering it anyway would print fields from one version under another version's labels."
        )
    return document


def verify_receipt(run_dir: str | Path, document: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Re-verify a receipt's own digest and its evidence digests."""
    receipt = Path(run_dir)
    if not receipt.is_file():
        receipt = receipt / RECEIPT_FILENAME
    root = receipt.parent
    problems = digest_problems(receipt)
    for bundle in _evidence_bundles(document):
        problems.extend([bundle] if isinstance(bundle, str) else bundle.verify(root))
    problems = sorted(set(problems))
    if not problems:
        return [], []
    lines = ["  EVIDENCE INTEGRITY", *(_row("  MISMATCH", p) for p in problems)]
    lines.extend(
        [
            (
                f"  {EVIDENCE_NOT_VERIFIED}. Its numbers and verdict are not established by "
                "these files."
            ),
            "=" * WIDTH,
        ]
    )
    return lines, problems
