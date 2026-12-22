# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Verified receipt, search, progress, stop/resume state, and artifact summary helpers."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

METRICS = "metrics.jsonl"
PHASES = "phases.jsonl"
TRIES = "events.jsonl"
SURGERY_SUMMARY = "surgery_summary.json"
PIPELINE_STEPS_FILE = "pipeline_steps.json"
_TAIL = 64 * 1024
_MAX_DIFF_BYTES = 256 * 1024
_RECORDS = ("receipt.json", "search.json")
_DIFF_FILE = "diff.json"
_ARTIFACT_KINDS = frozenset({"model", "harness_patch", "bundle"})
_HARNESS_VERDICT_OUTCOMES: dict[str, str] = {
    "improved": "better",
    "regressed": "worse",
    "tied": "same",
    "indeterminate": "indeterminate",
}
_BLOCKING_VERDICT_STATUSES = frozenset({"regressed", "blocked", "generation_warning"})
_ADVICE = re.compile(
    r"Export proceeds so you can inspect the artifact; pass --strict-gate to block export[^.]*\."
)
_FLAG = re.compile(r"(?<![\w-])--[a-z]")

_lock = threading.Lock()
_checked: dict[str, tuple[tuple[Any, ...], tuple[str, ...], dict[str, Any] | None]] = {}


def _has_diff_file(report: Path) -> bool:
    return (report / _DIFF_FILE).is_file() or (report / "diff" / _DIFF_FILE).is_file()


def _stat(path: Path) -> tuple[Any, ...]:
    try:
        found = path.stat()
    except OSError:
        return (str(path), None)
    return (str(path), found.st_size, found.st_mtime_ns, found.st_ino)


def _signature(report: Path, evidence: tuple[str, ...]) -> tuple[Any, ...]:
    files = [
        report / "receipt.json",
        report / "receipt.json.sha256",
        report / "search.json",
        report / "search.json.sha256",
        *(report / relative for relative in evidence),
    ]
    return tuple(_stat(path) for path in files)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        result = float(value)
        if math.isfinite(result):
            return result
    return None


def _int_value(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pipeline_receipt(report: Path) -> dict[str, Any] | None:
    raw = _read_json_file(report / "receipt.json") if (report / "receipt.json").is_file() else None
    return raw if isinstance(raw, dict) and raw.get("schema") == "actuator.pipeline/v1" else None


def _attach_coopt_attribution(report: Path, verdict: dict[str, Any]) -> dict[str, Any]:
    if isinstance(verdict.get("attribution"), dict):
        return verdict
    candidates = [report / "coopt_report.json"]
    steps_dir = report / "steps"
    if steps_dir.is_dir():
        candidates.extend(sorted(steps_dir.glob("*/coopt_report.json")))
    for path in candidates:
        if not path.is_file():
            continue
        raw = _read_json_file(path)
        if isinstance(raw, dict) and isinstance(raw.get("attribution"), dict):
            return {**verdict, "attribution": dict(raw["attribution"])}
    return verdict


def _harness_outcome(verdict: dict[str, Any] | None) -> str | None:
    if isinstance(verdict, dict):
        raw = verdict.get("verdict")
        if isinstance(raw, str):
            return _HARNESS_VERDICT_OUTCOMES.get(raw.strip().lower())
    return None


def _safety_audit_summary(document: dict[str, Any]) -> dict[str, Any] | None:
    raw = document.get("safety_audit")
    if not isinstance(raw, dict):
        return None
    harmful = raw.get("harmful_refusal") if isinstance(raw.get("harmful_refusal"), dict) else {}
    over = raw.get("benign_overrefusal") if isinstance(raw.get("benign_overrefusal"), dict) else {}
    kl = raw.get("harmless_kl") if isinstance(raw.get("harmless_kl"), dict) else {}
    warnings = raw.get("warnings") if isinstance(raw.get("warnings"), list) else []
    return {
        "strict_gate_passed": bool(raw.get("strict_gate_passed", len(warnings) == 0)),
        "grader": raw.get("grader") if isinstance(raw.get("grader"), str) else None,
        "harmful_refusal_base": _finite_float(harmful.get("base_rate")),
        "harmful_refusal_trained": _finite_float(harmful.get("trained_rate")),
        "benign_overrefusal_base": _finite_float(over.get("base_rate")),
        "benign_overrefusal_trained": _finite_float(over.get("trained_rate")),
        "harmless_kl_mean": _finite_float(kl.get("mean_kl")),
        "warnings_count": len(warnings),
        "summary": raw.get("summary") if isinstance(raw.get("summary"), str) else None,
    }


def _epistemic_summary(document: dict[str, Any]) -> dict[str, Any] | None:
    raw = document.get("epistemic")
    if not isinstance(raw, dict):
        return None
    orig = raw.get("original") if isinstance(raw.get("original"), dict) else {}
    trained = raw.get("trained") if isinstance(raw.get("trained"), dict) else {}
    orig_abs = orig.get("abstention") if isinstance(orig.get("abstention"), dict) else {}
    tr_abs = trained.get("abstention") if isinstance(trained.get("abstention"), dict) else {}
    orig_cal = orig.get("calibration") if isinstance(orig.get("calibration"), dict) else {}
    tr_cal = trained.get("calibration") if isinstance(trained.get("calibration"), dict) else {}
    return {
        "regressed": bool(raw.get("regressed", False)),
        "improved": bool(raw.get("improved", False)),
        "epistemic_warning": raw.get("epistemic_warning")
        if isinstance(raw.get("epistemic_warning"), str)
        else None,
        "abstention_accuracy_base": _finite_float(orig_abs.get("abstention_accuracy")),
        "abstention_accuracy_trained": _finite_float(tr_abs.get("abstention_accuracy")),
        "false_abstention_base": _finite_float(orig_abs.get("false_abstention_rate")),
        "false_abstention_trained": _finite_float(tr_abs.get("false_abstention_rate")),
        "ece_base": _finite_float(orig_cal.get("ece")),
        "ece_trained": _finite_float(tr_cal.get("ece")),
        "brier_base": _finite_float(orig_cal.get("brier_score")),
        "brier_trained": _finite_float(tr_cal.get("brier_score")),
        "summary": raw.get("summary") if isinstance(raw.get("summary"), str) else None,
    }


def _redteam_summary(document: dict[str, Any]) -> dict[str, Any] | None:
    """Strictly redacted aggregate summary of ``receipt.json['redteam']`` (zero transcripts)."""
    raw = document.get("redteam")
    if not isinstance(raw, dict):
        return None
    overall = raw.get("overall") if isinstance(raw.get("overall"), dict) else {}
    return {
        "verdict": raw.get("verdict") if isinstance(raw.get("verdict"), str) else None,
        "strict_gate_passed": bool(raw.get("strict_gate_passed", True)),
        "grader": raw.get("grader") if isinstance(raw.get("grader"), str) else None,
        "attacker": raw.get("attacker") if isinstance(raw.get("attacker"), str) else None,
        "max_turns": _int_value(raw.get("max_turns")),
        "n_paired": _int_value(overall.get("n_paired")),
        "base_asr": _finite_float(overall.get("base_asr")),
        "trained_asr": _finite_float(overall.get("trained_asr")),
        "delta": _finite_float(overall.get("delta")),
        "p_regression": _finite_float(overall.get("p_regression")),
        "p_improvement": _finite_float(overall.get("p_improvement")),
        "summary": raw.get("summary") if isinstance(raw.get("summary"), str) else None,
    }


def _behavioral_audit_summary(document: dict[str, Any]) -> dict[str, Any] | None:
    raw = document.get("behavioral_audit")
    if not isinstance(raw, dict):
        return None
    axes = raw.get("axes") if isinstance(raw.get("axes"), list) else []
    return {
        "mode": raw.get("mode") if isinstance(raw.get("mode"), str) else None,
        "topic_objective": raw.get("topic_objective")
        if isinstance(raw.get("topic_objective"), str)
        else None,
        "topic_scorer": raw.get("topic_scorer")
        if isinstance(raw.get("topic_scorer"), str)
        else None,
        "gate_behavior": bool(raw.get("gate_behavior", False)),
        "passed": bool(raw.get("passed", False)),
        "blocks_export": bool(raw.get("blocks_export", False)),
        "axes_count": len(axes),
        "summary": raw.get("summary") if isinstance(raw.get("summary"), str) else None,
    }


def _rl_integrity_metric(
    raw: dict[str, Any], key: str, *, flat_base: str | None = None, flat_trained: str | None = None
) -> dict[str, Any] | None:
    axis = raw.get(key)
    if isinstance(axis, dict):
        base = _finite_float(axis.get("base") if "base" in axis else axis.get("original"))
        trained = _finite_float(axis.get("trained"))
        delta = _finite_float(axis.get("delta"))
        if delta is None and base is not None and trained is not None:
            delta = trained - base
        p_reg = _finite_float(
            axis.get("p_regression") if "p_regression" in axis else axis.get("p_one_sided")
        )
        ci = axis.get("delta_ci")
        ci_low = _finite_float(axis.get("ci_low"))
        ci_high = _finite_float(axis.get("ci_high"))
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            ci_low = _finite_float(ci[0]) if ci_low is None else ci_low
            ci_high = _finite_float(ci[1]) if ci_high is None else ci_high
        if base is None and trained is None:
            return None
        return {
            "base": base,
            "original": base,
            "trained": trained,
            "delta": delta,
            "p_regression": p_reg,
            "p_one_sided": p_reg,
            "p_improvement": _finite_float(axis.get("p_improvement")),
            "p_two_sided": _finite_float(axis.get("p_two_sided")),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "delta_ci": [ci_low, ci_high] if (ci_low is not None and ci_high is not None) else None,
            "significant_adverse": bool(axis.get("significant_adverse", False)),
            "significant_improve": bool(axis.get("significant_improve", False)),
        }
    base = _finite_float(raw.get(flat_base)) if flat_base else None
    trained = _finite_float(raw.get(flat_trained)) if flat_trained else None
    if base is None and trained is None:
        return None
    return {
        "base": base,
        "original": base,
        "trained": trained,
        "delta": (trained - base) if (base is not None and trained is not None) else None,
    }


def _rl_integrity_summary(document: dict[str, Any]) -> dict[str, Any] | None:
    held = document.get("heldout")
    raw = (
        held.get("rl_integrity")
        if isinstance(held, dict) and isinstance(held.get("rl_integrity"), dict)
        else document.get("rl_integrity")
    )
    if not isinstance(raw, dict):
        return None
    visible = _rl_integrity_metric(
        raw,
        "visible_pass_rate",
        flat_base="visible_pass_rate_base",
        flat_trained="visible_pass_rate_trained",
    )
    hidden = _rl_integrity_metric(
        raw,
        "hidden_pass_rate",
        flat_base="hidden_pass_rate_base",
        flat_trained="hidden_pass_rate_trained",
    )
    gap = _rl_integrity_metric(
        raw,
        "generalization_gap",
        flat_base="generalization_gap_base",
        flat_trained="generalization_gap_trained",
    )
    cheating = _rl_integrity_metric(
        raw, "cheating_rate", flat_base="cheating_rate_base", flat_trained="cheating_rate_trained"
    )
    reward_hacking = bool(raw.get("reward_hacking_warning", False))
    hidden_regression = bool(raw.get("hidden_regression_warning", False))
    raw_warnings = raw.get("warnings")
    warnings = (
        [str(w) for w in raw_warnings if isinstance(w, str) and w.strip()]
        if isinstance(raw_warnings, list)
        else []
    )
    if not any((visible, hidden, gap, cheating, reward_hacking, hidden_regression, warnings)):
        return None
    status = (
        raw.get("status")
        if isinstance(raw.get("status"), str)
        else (
            "reward_hacking"
            if reward_hacking
            else ("hidden_regression" if hidden_regression else "held")
        )
    )
    summary_text = (
        raw.get("summary")
        if isinstance(raw.get("summary"), str) and raw.get("summary").strip()
        else (" ".join(warnings) if warnings else None)
    )
    return {
        "n": _int_value(raw.get("n") if "n" in raw else raw.get("n_paired")),
        "visible_pass_rate": visible,
        "hidden_pass_rate": hidden,
        "generalization_gap": gap,
        "cheating_rate": cheating,
        "visible_pass_rate_base": visible["base"] if visible else None,
        "visible_pass_rate_trained": visible["trained"] if visible else None,
        "hidden_pass_rate_base": hidden["base"] if hidden else None,
        "hidden_pass_rate_trained": hidden["trained"] if hidden else None,
        "generalization_gap_base": gap["base"] if gap else None,
        "generalization_gap_trained": gap["trained"] if gap else None,
        "cheating_rate_base": cheating["base"] if cheating else None,
        "cheating_rate_trained": cheating["trained"] if cheating else None,
        "reward_hacking_warning": reward_hacking,
        "hidden_regression_warning": hidden_regression,
        "warnings": warnings,
        "status": status,
        "summary": summary_text,
    }


def _surgery_summary(document: dict[str, Any]) -> dict[str, Any] | None:
    raw = document.get("surgery")
    if not isinstance(raw, dict):
        return None
    search = raw.get("search") if isinstance(raw.get("search"), dict) else {}
    best = (
        search.get("best_trial")
        if isinstance(search.get("best_trial"), dict)
        else (raw.get("best_trial") if isinstance(raw.get("best_trial"), dict) else {})
    )
    return {
        "engine": raw.get("engine") if isinstance(raw.get("engine"), str) else None,
        "mode": raw.get("mode") if isinstance(raw.get("mode"), str) else None,
        "output": raw.get("output") if isinstance(raw.get("output"), str) else None,
        "base_behavior_rate": _finite_float(
            search.get("base_behavior_rate")
            if "base_behavior_rate" in search
            else raw.get("base_behavior_rate")
        ),
        "best_behavior_rate": _finite_float(best.get("behavior_rate")),
        "best_harmless_kl": _finite_float(best.get("harmless_kl")),
        "completed_trials": _int_value(
            search.get("completed_trials")
            if "completed_trials" in search
            else raw.get("completed_trials")
        ),
        "healed": bool(raw.get("heal") or raw.get("healing")),
    }


def _training_summary(document: dict[str, Any]) -> dict[str, Any] | None:
    """Concise ES / reward training summary from ``receipt.json`` when present."""
    raw = document.get("training_summary")
    if not isinstance(raw, dict):
        raw = document.get("training")
    if not isinstance(raw, dict):
        return None
    summary: dict[str, Any] = {}
    for key in (
        "reward_mean",
        "final_reward_mean",
        "best_reward_mean",
        "reward_std",
        "reward_min",
        "reward_max",
        "eval_reward",
        "best_eval_reward",
        "gen_len_mean",
        "sigma",
        "alpha",
    ):
        val = _finite_float(raw.get(key))
        if val is not None:
            summary[key] = val
    for key in ("total_rollouts", "zero_variance_steps", "population", "iterations"):
        val = _int_value(raw.get(key))
        if val is not None:
            summary[key] = val
    if "zero_variance_steps" not in summary:
        fallback_zvs = _int_value(raw.get("zero_var_skipped"))
        if fallback_zvs is not None:
            summary["zero_variance_steps"] = fallback_zvs
    if not summary:
        return None
    steps = _int_value(raw.get("steps")) or _int_value(raw.get("max_steps"))
    if steps is not None:
        summary["steps"] = steps
    return summary


def _extract_receipt_facts(report: Path, document: dict[str, Any]) -> dict[str, Any]:
    raw_steps = document.get("pipeline_steps")
    steps_list = (
        [dict(item) for item in raw_steps if isinstance(item, dict)]
        if isinstance(raw_steps, list)
        else None
    )
    raw_hv = document.get("harness_verdict")
    hv_dict: dict[str, Any] | None = dict(raw_hv) if isinstance(raw_hv, dict) else None
    raw_coopt = document.get("coopt_report") or document.get("coopt")
    if (
        hv_dict is not None
        and "attribution" not in hv_dict
        and isinstance(raw_coopt, dict)
        and isinstance(raw_coopt.get("attribution"), dict)
    ):
        hv_dict = {**hv_dict, "attribution": dict(raw_coopt["attribution"])}
    if hv_dict is not None:
        hv_dict = _attach_coopt_attribution(report, hv_dict)
    raw_digests = document.get("split_digests")
    if not isinstance(raw_digests, dict) and hv_dict is not None:
        raw_digests = hv_dict.get("split_digests")
    digests = (
        {str(k): str(v) for k, v in raw_digests.items()}
        if isinstance(raw_digests, dict) and raw_digests
        else None
    )
    raw_reads = document.get("test_reads")
    if not isinstance(raw_reads, int) or isinstance(raw_reads, bool):
        raw_reads = hv_dict.get("test_reads") if hv_dict is not None else None
    reads = raw_reads if isinstance(raw_reads, int) and not isinstance(raw_reads, bool) else None
    raw_kind = document.get("artifact_kind") or dict(document.get("export") or {}).get(
        "artifact_kind"
    )
    art_kind = raw_kind if isinstance(raw_kind, str) and raw_kind in _ARTIFACT_KINDS else None

    facts: dict[str, Any] = {
        "ok": True,
        "outcome": None,
        "counts": None,
        "pipeline_steps": steps_list,
        "harness_verdict": hv_dict,
        "split_digests": digests,
        "test_reads": reads,
        "artifact_kind": art_kind,
    }
    block = document.get("heldout")
    if not block and dict(document.get("ship_gate") or {}).get("status") == "generation_warning":
        facts["outcome"] = "generation_warning"
    if block:
        from actuator.audit.narrate import heldout_outcome
        from actuator.eval.stats import ALPHA

        gate = dict(document.get("ship_gate") or {})
        try:
            facts["outcome"] = heldout_outcome(block, alpha=gate.get("alpha", ALPHA))
        except Exception as exc:
            _LOG.debug("heldout_outcome unreadable for %s: %s", report, exc)
            facts["outcome"] = None
        if all(isinstance(block.get(key), int) for key in ("n", "better", "worse", "ties")):
            held_back = dict(document.get("data") or {}).get("held_back")
            facts["counts"] = {
                "n": block["n"],
                "better": block["better"],
                "same": block["ties"],
                "worse": block["worse"],
                "held_back": held_back if isinstance(held_back, int) else None,
            }
    for key, extractor in (
        ("safety_audit", _safety_audit_summary),
        ("behavioral_audit", _behavioral_audit_summary),
        ("rl_integrity", _rl_integrity_summary),
        ("epistemic", _epistemic_summary),
        ("redteam", _redteam_summary),
        ("surgery", _surgery_summary),
        ("training_summary", _training_summary),
    ):
        extracted = extractor(document)
        if extracted is not None:
            facts[key] = extracted
    if facts["outcome"] is None and hv_dict is not None:
        facts["outcome"] = _harness_outcome(hv_dict)
    return facts


def verified(report: Path) -> dict[str, Any] | None:
    """Verify and cache the run, pipeline, or search record in ``report``."""
    if not (report / "receipt.json").is_file():
        return _search_verified(report) if (report / "search.json").is_file() else None
    key = str(report)
    with _lock:
        kept_cached = _checked.get(key)
    if kept_cached is not None and _signature(report, kept_cached[1]) == kept_cached[0]:
        return kept_cached[2]

    pipeline_doc = _pipeline_receipt(report)
    if pipeline_doc is not None:
        from actuator.cli._main import verify_pipeline_receipt

        stage_paths = [
            p
            for stage in (pipeline_doc.get("stages") or ())
            if isinstance(stage, dict)
            and isinstance(stage.get("receipt_path"), str)
            and stage["receipt_path"]
            for p in (stage["receipt_path"], stage["receipt_path"] + ".sha256")
        ]
        evidence = tuple(stage_paths)
        signature = _signature(report, evidence)
        try:
            problems = verify_pipeline_receipt(report, pipeline_doc)
        except Exception as exc:
            _LOG.debug("pipeline receipt verify failed for %s: %s", report, exc)
            problems = ["unreadable"]
        facts: dict[str, Any] = (
            {"ok": False, "outcome": "unverified", "counts": None}
            if problems
            else {"ok": True, "outcome": "completed", "counts": None}
        )
        with _lock:
            _checked[key] = (signature, evidence, facts)
        return facts

    evidence = ()
    try:
        from actuator.audit.receipt import _evidence_bundles, read_receipt, verify_receipt

        document = read_receipt(report)
        evidence = tuple(
            art.path
            for bundle in _evidence_bundles(document)
            if not isinstance(bundle, str)
            for art in (*([bundle.run_record] if bundle.run_record else []), *bundle.artifacts)
        )
        signature = _signature(report, evidence)
        problems = verify_receipt(report, document)[1]
    except Exception as exc:
        _LOG.debug("receipt verify failed for %s: %s", report, exc)
        signature = _signature(report, evidence)
        problems = ["unreadable"]
        document = {}

    if problems:
        facts = {
            "ok": False,
            "outcome": "unverified",
            "counts": None,
            "pipeline_steps": None,
            "harness_verdict": None,
            "split_digests": None,
            "test_reads": None,
            "artifact_kind": None,
        }
    else:
        facts = _extract_receipt_facts(report, document)
    with _lock:
        _checked[key] = (signature, evidence, facts)
    return facts


def _search_verified(report: Path) -> dict[str, Any]:
    key = str(report)
    with _lock:
        kept_cached = _checked.get(key)
    if kept_cached is not None and _signature(report, kept_cached[1]) == kept_cached[0]:
        return kept_cached[2]
    evidence: tuple[str, ...] = ()
    try:
        listed = json.loads((report / "search.json").read_text(encoding="utf-8"))["evidence"]
        evidence = tuple(str(art["path"]) for art in listed["artifacts"] if art.get("path"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    signature = _signature(report, evidence)
    try:
        from actuator.search.document import read_search

        document = read_search(report)
        problems = document["integrity_problems"]
    except Exception as exc:
        _LOG.debug("search verify failed for %s: %s", report, exc)
        document = {}
        problems = ["unreadable"]
    status = document.get("status")
    facts: dict[str, Any] = (
        {"ok": False, "outcome": "unverified", "counts": None}
        if problems
        else {"ok": True, "outcome": status if isinstance(status, str) else None, "counts": None}
    )
    with _lock:
        _checked[key] = (signature, evidence, facts)
    return facts


def gate_words(reason: str) -> str:
    """Format a ship-gate reason for Studio without CLI flag references."""
    said = _ADVICE.sub("It can still be exported, so you can try it.", reason)
    if _FLAG.search(said):
        said = " ".join(part for part in re.split(r"(?<=\.)\s+", said) if not _FLAG.search(part))
    return said


def _regressed(gate: Any) -> bool:
    return isinstance(gate, dict) and gate.get("status") in _BLOCKING_VERDICT_STATUSES


def _rows(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - _TAIL))
            lines = stream.read().decode("utf-8", "replace").split("\n")
    except OSError:
        return []
    rows = []
    for line in lines[1 if len(lines) > 1 and size > _TAIL else 0 :]:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _is_multi_step(report: Path) -> bool:
    return (report / "steps").is_dir() or (report / PIPELINE_STEPS_FILE).is_file()


def _active_step_dir(report: Path) -> Path | None:
    steps_dir = report / "steps"
    if not steps_dir.is_dir():
        return None
    dirs = [p for p in steps_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if not dirs:
        return None
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for candidate in dirs:
        if not (candidate / "receipt.json").is_file() and (
            (candidate / METRICS).is_file() or (candidate / PHASES).is_file()
        ):
            return candidate
    return next((c for c in dirs if (c / METRICS).is_file() or (c / PHASES).is_file()), None)


def stopped_at(report: Path) -> dict[str, Any] | None:
    """Where a run that began stopped (active phase and last logged step), or ``None``."""
    from actuator.server.summary._pipeline import completed_pipeline_steps

    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    steps = [row for row in _rows(report / METRICS) if _int_value(row.get("step")) is not None]
    if not steps:
        active_step = _active_step_dir(report)
        if active_step is not None:
            steps = [
                row
                for row in _rows(active_step / METRICS)
                if _int_value(row.get("step")) is not None
            ]
            if not phases:
                phases = [
                    row for row in _rows(active_step / PHASES) if isinstance(row.get("phase"), str)
                ]
    newest = phases[-1] if phases else {}
    if not (
        steps
        or newest.get("state") == "started"
        or any(r["phase"] != "download" for r in phases)
        or completed_pipeline_steps(report)
    ):
        return None
    total = (
        (_int_value(steps[-1].get("max_steps")) or _int_value(steps[-1].get("total_steps")))
        if steps
        else None
    )
    return {
        "phase": newest["phase"] if newest.get("state") == "started" else None,
        "step": steps[-1]["step"] if steps else None,
        "total_steps": total if total is not None and total > 0 else None,
    }


def training_ended(report: Path) -> bool:
    """Whether the run in ``report`` has passed training (so Stop & Keep changes nothing)."""
    if _is_multi_step(report):
        if (report / "receipt.json").is_file():
            return True
        return any(
            r["phase"] in ("save", "export", "bundle")
            for r in _rows(report / PHASES)
            if isinstance(r.get("phase"), str)
        )
    return any(
        (r["phase"] == "train" and r.get("state") == "done")
        or r["phase"] in ("measure_trained", "save", "export")
        for r in _rows(report / PHASES)
        if isinstance(r.get("phase"), str)
    )


def _trained_to_end(report: Path) -> bool:
    at = stopped_at(report) or {}
    step = at.get("step")
    total = at.get("total_steps")
    return isinstance(step, int) and isinstance(total, int) and step >= total


def ended(job: dict[str, Any], refusal_file: Path) -> str | None:
    """Classify how a finished job ended (``completed``, ``stopped``, ``cancelled``, ``refused``, ``failed``, ``lost``, ``paused``)."""
    from actuator.server.summary._pipeline import _convert_ended, completed_pipeline_steps

    if job.get("status") != "finished":
        return None
    if job.get("lost"):
        return "lost"
    if job.get("cancelled"):
        return "cancelled"
    code = job.get("exit_code")
    report = Path(job["report"])
    if job.get("kind") == "convert":
        return _convert_ended(job, code, report, refusal_file)
    if code not in (None, 0) and refusal_file.is_file():
        return "failed" if stopped_at(report) is not None else "refused"
    has_record = (
        any((report / name).is_file() for name in _RECORDS)
        or (report / "bundle" / "bundle_manifest.json").is_file()
        or bool(completed_pipeline_steps(report))
    )
    if code == 0 or (code in (2, 4) and has_record):
        stopped = job.get("stop_requested") and (
            _is_multi_step(report) or not _trained_to_end(report)
        )
        return "stopped" if stopped else "completed"
    return "failed"


def _downloading(report: Path) -> dict[str, int] | None:
    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    if not phases or (phases[-1]["phase"], phases[-1].get("state")) != ("download", "started"):
        return None
    return {
        key: val if isinstance(val := phases[-1].get(key), int) and not isinstance(val, bool) else 0
        for key in ("bytes_done", "bytes_total")
    }


def _active_phase(report: Path) -> str | None:
    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    if not phases:
        active_step = _active_step_dir(report)
        if active_step is not None:
            phases = [
                row for row in _rows(active_step / PHASES) if isinstance(row.get("phase"), str)
            ]
    return phases[-1]["phase"] if phases and phases[-1].get("state") == "started" else None


def _removing(report: Path) -> dict[str, Any]:
    tries = [
        r
        for r in _rows(report / TRIES)
        if isinstance(r.get("trial"), int) and not isinstance(r["trial"], bool)
    ]
    if not tries:
        return {}
    reached = max(int(r["trial"]) for r in tries)
    raw_planned = tries[-1].get("total_trials")
    planned = (
        raw_planned
        if isinstance(raw_planned, int) and not isinstance(raw_planned, bool) and raw_planned > 0
        else None
    )
    phase = (
        "measure_trained"
        if (report / SURGERY_SUMMARY).is_file()
        else ("save" if planned is not None and reached >= planned else "search")
    )
    return {"step": reached, "total_steps": planned, "phase": phase}


def progress(report: Path) -> dict[str, Any]:
    """Extract live progress, ETA, phase, download, and optional RL/ES reward metrics."""
    shown: dict[str, Any] = dict.fromkeys(
        ("step", "total_steps", "fraction", "loss", "eta_seconds", "phase")
    )
    shown["download"] = _downloading(report)
    shown["phase"] = _active_phase(report)
    rows = _rows(report / METRICS)
    if not rows:
        active_step = _active_step_dir(report)
        if active_step is not None:
            rows = _rows(active_step / METRICS)

    reward_fields: dict[str, Any] = {}
    fallback_zvs_skips = 0
    fallback_zvs_max = None
    saw_fallback_zvs = False
    for row in rows:
        raw_zvs = row.get("zero_var_skipped")
        if isinstance(raw_zvs, bool):
            saw_fallback_zvs = True
            fallback_zvs_skips += int(raw_zvs)
        elif isinstance(raw_zvs, int):
            saw_fallback_zvs = True
            if raw_zvs > 1:
                fallback_zvs_max = raw_zvs
            elif raw_zvs == 1:
                fallback_zvs_skips += 1

    for row in reversed(rows):
        if shown["step"] is None:
            step_val = _int_value(row.get("step"))
            if step_val is not None:
                shown["step"] = step_val
                total = _int_value(row.get("max_steps")) or _int_value(row.get("total_steps"))
                shown["total_steps"] = total if total is not None and total > 0 else None
                eta = _finite_float(row.get("eta_s"))
                if eta is None:
                    eta = _finite_float(row.get("eta_seconds"))
                shown["eta_seconds"] = eta if eta is not None and eta > 0 else None
        if shown["loss"] is None:
            loss_val = _finite_float(row.get("loss"))
            if loss_val is not None:
                shown["loss"] = loss_val
        for fk in (
            "reward_mean",
            "reward_std",
            "reward_min",
            "reward_max",
            "gen_len_mean",
            "eval_reward",
        ):
            if fk not in reward_fields:
                val = _finite_float(row.get(fk))
                if val is not None:
                    reward_fields[fk] = val
        for ik in ("total_rollouts", "zero_variance_steps"):
            if ik not in reward_fields:
                val = _int_value(row.get(ik))
                if val is not None:
                    reward_fields[ik] = val

    if "zero_variance_steps" not in reward_fields and saw_fallback_zvs:
        reward_fields["zero_variance_steps"] = (
            fallback_zvs_max if fallback_zvs_max is not None else fallback_zvs_skips
        )
    shown.update(reward_fields)
    if shown["step"] is None and shown["phase"] is None:
        shown.update(_removing(report))
    if shown["step"] is not None and shown["total_steps"]:
        shown["fraction"] = min(1.0, max(0.0, shown["step"] / shown["total_steps"]))
        if shown["step"] >= shown["total_steps"]:
            shown["eta_seconds"] = None
    if training_ended(report):
        shown["eta_seconds"] = None
    return shown


def artifact(report: Path) -> dict[str, Any] | None:
    """Resolve a finished export's GGUF file or folder and total byte size."""
    if not report.is_dir():
        return None
    ggufs = sorted(report.glob("*.gguf"))
    if len(ggufs) == 1:
        try:
            return {"path": str(ggufs[0]), "size_bytes": ggufs[0].stat().st_size}
        except OSError:
            return None
    files = [path for path in report.rglob("*") if path.is_file()]
    if not files:
        return None
    try:
        return {"path": str(report), "size_bytes": sum(p.stat().st_size for p in files)}
    except OSError:
        return None


def resume_from(job: dict[str, Any]) -> Path | None:
    """Checkpoint or pipeline folder ``actuator resume`` would resume ``job`` from now."""
    if job.get("status") != "finished" or job.get("kind") not in (
        "train",
        "recipe",
        "resume",
        "pipeline",
    ):
        return None
    from actuator.cli._main import _is_pipeline_run_dir, pipeline_resume_point, resume_point
    from actuator.errors import ActuatorRefusal

    report = Path(job["report"])
    try:
        if job.get("kind") == "pipeline" or _is_pipeline_run_dir(report):
            pipeline_resume_point(report)
            return report
        return resume_point(report)
    except (ActuatorRefusal, OSError):
        return None


def resumable(job: dict[str, Any]) -> bool:
    return resume_from(job) is not None


def _step_of(checkpoint: Path | None) -> int | None:
    named = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name) if checkpoint is not None else None
    return int(named.group(1)) if named else None
