# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What every listing and stream of the Job API says about a job, beside its record: how it
ended, the run's outcome and counts from its verified record, a running job's progress, and a
finished export's file.

A record is verified as ``actuator explain`` verifies it (a run's: ``audit.receipt.verify_receipt``,
the receipt's own digest and its evidence's digests; a search's:
``search.document.read_search``, its own digest and its evidence's), once per state of the files
it reads: the result is kept with the size, time and inode of each of them, and read again only
when one changed, so a listing stays fast. A record that does not verify yields the outcome
``unverified`` and no counts.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import stat
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "artifact",
    "completed_pipeline_steps",
    "convert_outcome",
    "convert_place",
    "convert_resumable",
    "ended",
    "gate_words",
    "harness_artifact_info",
    "kept",
    "pipeline_artifact",
    "pipeline_model",
    "pipeline_plan",
    "pipeline_steps",
    "progress",
    "quantized",
    "resumable",
    "resume_from",
    "stopped_at",
    "summarize",
    "training_ended",
    "verified",
    "verify_harness_patch_dir",
]

METRICS = "metrics.jsonl"
"""The run's progress rows (``adapters/trl/progress.py``; the mlx engine writes the same)."""
PHASES = "phases.jsonl"
"""The phases a run starts and ends (``recipes/pipeline._phase``), every engine's."""
TRIES = "events.jsonl"
"""A refusal removal's tries (``surgery.search._emit_event``): one ``surgery.trial`` row each."""
SURGERY_SUMMARY = "surgery_summary.json"
"""Written when the refusal removal itself is done (``surgery.run.run_abliterate``); its check of
the changed model against the original comes after it."""
PIPELINE_STEPS_FILE = "pipeline_steps.json"
"""Live or final multi-step pipeline summary written beside ``steps/``."""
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


def _has_diff_file(report: Path) -> bool:
    """Whether ``report`` holds a computed model-diff report on disk (O(1) stat)."""
    return (report / _DIFF_FILE).is_file() or (report / "diff" / _DIFF_FILE).is_file()

_lock = threading.Lock()
_checked: dict[str, tuple[tuple[Any, ...], tuple[str, ...], dict[str, Any] | None]] = {}
"""report -> (the stats of what was read, the evidence paths, the verified facts or None)."""


def _stat(path: Path) -> tuple[Any, ...]:
    try:
        found = path.stat()
    except OSError:
        return (str(path), None)
    return (str(path), found.st_size, found.st_mtime_ns, found.st_ino)


def _signature(report: Path, evidence: tuple[str, ...]) -> tuple[Any, ...]:
    files = [report / "receipt.json", report / "receipt.json.sha256"]
    files += [report / "search.json", report / "search.json.sha256"]
    files += [report / relative for relative in evidence]
    return tuple(_stat(path) for path in files)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        result = float(value)
        if math.isfinite(result):
            return result
    return None


def _int_value(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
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
        "epistemic_warning": (
            raw.get("epistemic_warning") if isinstance(raw.get("epistemic_warning"), str) else None
        ),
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
        "topic_objective": raw.get("topic_objective") if isinstance(raw.get("topic_objective"), str) else None,
        "topic_scorer": raw.get("topic_scorer") if isinstance(raw.get("topic_scorer"), str) else None,
        "gate_behavior": bool(raw.get("gate_behavior", False)),
        "passed": bool(raw.get("passed", False)),
        "blocks_export": bool(raw.get("blocks_export", False)),
        "axes_count": len(axes),
        "summary": raw.get("summary") if isinstance(raw.get("summary"), str) else None,
    }


def _rl_integrity_metric(
    raw: dict[str, Any],
    key: str,
    *,
    flat_base: str | None = None,
    flat_trained: str | None = None,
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
        p_imp = _finite_float(axis.get("p_improvement"))
        p_two = _finite_float(axis.get("p_two_sided"))
        ci = axis.get("delta_ci")
        ci_low = _finite_float(axis.get("ci_low"))
        ci_high = _finite_float(axis.get("ci_high"))
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            if ci_low is None:
                ci_low = _finite_float(ci[0])
            if ci_high is None:
                ci_high = _finite_float(ci[1])
        if base is None and trained is None:
            return None
        return {
            "base": base,
            "original": base,
            "trained": trained,
            "delta": delta,
            "p_regression": p_reg,
            "p_one_sided": p_reg,
            "p_improvement": p_imp,
            "p_two_sided": p_two,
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
        raw,
        "cheating_rate",
        flat_base="cheating_rate_base",
        flat_trained="cheating_rate_trained",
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
    status = raw.get("status") if isinstance(raw.get("status"), str) else (
        "reward_hacking"
        if reward_hacking
        else ("hidden_regression" if hidden_regression else "held")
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
        else raw.get("best_trial") if isinstance(raw.get("best_trial"), dict) else {}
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
    float_keys = (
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
    )
    int_keys = (
        "total_rollouts",
        "zero_variance_steps",
        "population",
        "iterations",
    )
    summary: dict[str, Any] = {}
    for key in float_keys:
        val = _finite_float(raw.get(key))
        if val is not None:
            summary[key] = val
    for key in int_keys:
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


def _pipeline_receipt(report: Path) -> dict[str, Any] | None:
    """Return the parsed JSON object if ``<report>/receipt.json`` is an ``actuator.pipeline/v1``
    document, else ``None``."""
    receipt_file = report / "receipt.json"
    if not receipt_file.is_file():
        return None
    try:
        raw = json.loads(receipt_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(raw, dict) and raw.get("schema") == "actuator.pipeline/v1":
        return raw
    return None


def _read_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _attach_coopt_attribution(report: Path, verdict: dict[str, Any]) -> dict[str, Any]:
    """Attach optional co-optimization progression/attribution arms when available."""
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
    if not isinstance(verdict, dict):
        return None
    raw = verdict.get("verdict")
    if isinstance(raw, str):
        return _HARNESS_VERDICT_OUTCOMES.get(raw.strip().lower())
    return None


def verified(report: Path) -> dict[str, Any] | None:
    """``{"ok", "outcome", "counts", ...}`` for the run record in ``report``, or ``None`` when
    there is none. ``ok`` is false when the record does not verify; then ``outcome`` is
    ``unverified`` and ``counts`` is ``None``. A pipeline's record
    (``schema: "actuator.pipeline/v1"``) gives ``completed`` when its digest and every stage
    receipt verify. Also surfaces verified ``pipeline_steps``, ``harness_verdict``,
    ``split_digests``, ``test_reads``, and ``artifact_kind`` when recorded. A search's record
    (``search.json``, where there is no run record) gives its result as the outcome:
    ``qualified``, ``not_qualified``, ``indeterminate`` or ``failed`` (``search.document``).
    Kept until a file the check read changes."""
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

        stage_paths: list[str] = []
        for stage in pipeline_doc.get("stages") or ():
            if isinstance(stage, dict):
                rel = stage.get("receipt_path")
                if isinstance(rel, str) and rel:
                    stage_paths.append(rel)
                    stage_paths.append(rel + ".sha256")
        evidence = tuple(stage_paths)
        signature = _signature(report, evidence)
        try:
            problems = verify_pipeline_receipt(report, pipeline_doc)
        except Exception:  # noqa: BLE001 - an unreadable record is one that does not verify
            problems = ["unreadable"]
        facts: dict[str, Any] = (
            {"ok": False, "outcome": "unverified", "counts": None}
            if problems
            else {"ok": True, "outcome": "completed", "counts": None}
        )
        with _lock:
            _checked[key] = (signature, evidence, facts)
        return facts
    evidence: tuple[str, ...] = ()
    try:
        from actuator.audit.receipt import _evidence_bundles, read_receipt, verify_receipt

        document = read_receipt(report)
        evidence = tuple(
            artifact.path
            for bundle in _evidence_bundles(document)
            if not isinstance(bundle, str)
            for artifact in (*([bundle.run_record] if bundle.run_record else []), *bundle.artifacts)
        )
        signature = _signature(report, evidence)
        problems = verify_receipt(report, document)[1]
    except Exception:  # noqa: BLE001 - an unreadable record is one that does not verify
        signature, problems, document = _signature(report, evidence), ["unreadable"], {}
    if problems:
        facts: dict[str, Any] = {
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

        facts = {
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
            # No held-back comparison, but the gate saw answers that do not end properly.
            facts["outcome"] = "generation_warning"
        if block:
            from actuator.audit.narrate import heldout_outcome
            from actuator.eval.stats import ALPHA

            gate = dict(document.get("ship_gate") or {})
            try:
                facts["outcome"] = heldout_outcome(block, alpha=gate.get("alpha", ALPHA))
            except Exception:  # noqa: BLE001 - a block the reader cannot name has no outcome
                facts["outcome"] = None
            if all(isinstance(block.get(key), int) for key in ("n", "better", "worse", "ties")):
                held_back = dict(document.get("data") or {}).get("held_back")
                facts["counts"] = {
                    "n": block["n"],
                    "better": block["better"],
                    "same": block["ties"],
                    "worse": block["worse"],
                    # how many the run held back, of which n were judged (a fixed sample of them)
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
    with _lock:
        _checked[key] = (signature, evidence, facts)
    return facts


def _search_verified(report: Path) -> dict[str, Any]:
    """:func:`verified` for a search's record: ``read_search`` re-verifies it as
    ``actuator explain`` does."""
    key = str(report)
    with _lock:
        kept = _checked.get(key)
    if kept is not None and _signature(report, kept[1]) == kept[0]:
        return kept[2]
    evidence: tuple[str, ...] = ()
    try:
        # The files the check reads, stated before it reads them, as for a run's record.
        listed = json.loads((report / "search.json").read_text(encoding="utf-8"))["evidence"]
        evidence = tuple(
            str(artifact["path"]) for artifact in listed["artifacts"] if artifact.get("path")
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    signature = _signature(report, evidence)
    try:
        from actuator.search.document import read_search

        document = read_search(report)
        problems = document["integrity_problems"]
    except Exception:  # noqa: BLE001 - an unreadable record is one that does not verify
        document, problems = {}, ["unreadable"]
    status = document.get("status")
    facts: dict[str, Any] = (
        {"ok": False, "outcome": "unverified", "counts": None}
        if problems
        else {"ok": True, "outcome": status if isinstance(status, str) else None, "counts": None}
    )
    with _lock:
        _checked[key] = (signature, evidence, facts)
    return facts


_ADVICE = re.compile(
    r"Export proceeds so you can inspect the artifact; pass --strict-gate to block export[^.]*\."
)
"""The command line's advice the gate's reason ends with on an advisory verdict
(``audit/shipgate._verdict``), which names its flag."""
_FLAG = re.compile(r"(?<![\w-])--[a-z]")


def gate_words(reason: str) -> str:
    """The gate's ``reason`` as the app says it: the command line's advice on how to make the gate
    hold the model back (:data:`_ADVICE`) said without its flag, and any other sentence that names
    a command-line flag left out. The record keeps the command line's own words."""
    said = _ADVICE.sub("It can still be exported, so you can try it.", reason)
    if _FLAG.search(said):
        said = " ".join(part for part in re.split(r"(?<=\.)\s+", said) if not _FLAG.search(part))
    return said


def _rows(path: Path) -> list[dict[str, Any]]:
    """The JSON objects of the lines of ``path`` (its last :data:`_TAIL` bytes), oldest first."""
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
    """Return the active (or newest) step subdirectory under ``<report>/steps/``."""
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
    for candidate in dirs:
        if (candidate / METRICS).is_file() or (candidate / PHASES).is_file():
            return candidate
    return None


def pipeline_steps(
    report: Path, facts: dict[str, Any] | None = None
) -> list[dict[str, Any]] | None:
    """Ordered step execution summaries for a multi-step pipeline run, or ``None``."""
    if facts is not None and facts.get("ok") is False:
        return None
    if facts is not None and isinstance(facts.get("pipeline_steps"), list):
        return facts["pipeline_steps"]
    steps_file = report / PIPELINE_STEPS_FILE
    if steps_file.is_file():
        raw = _read_json_file(steps_file)
        if isinstance(raw, list):
            items = [dict(item) for item in raw if isinstance(item, dict)]
            if items:
                return items
        elif isinstance(raw, dict) and isinstance(raw.get("steps"), list):
            items = [dict(item) for item in raw["steps"] if isinstance(item, dict)]
            if items:
                return items
    steps_dir = report / "steps"
    if not steps_dir.is_dir():
        return None
    discovered: list[tuple[float, dict[str, Any]]] = []
    for entry in steps_dir.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        result_file = entry / "step_result.json"
        if result_file.is_file():
            raw = _read_json_file(result_file)
            if isinstance(raw, dict):
                discovered.append((result_file.stat().st_mtime, dict(raw)))
                continue
        receipt_file = entry / "receipt.json"
        if receipt_file.is_file():
            raw = _read_json_file(receipt_file)
            kind = (
                ((raw.get("run") or {}).get("transform") if isinstance(raw, dict) else None)
                or "step"
            )
            discovered.append(
                (
                    receipt_file.stat().st_mtime,
                    {
                        "step_id": entry.name,
                        "kind": str(kind),
                        "status": "ok",
                        "artifact_kind": None,
                        "artifact_path": None,
                        "receipt_path": str(receipt_file),
                        "metrics": {},
                        "elapsed_s": 0.0,
                    },
                )
            )
        elif (entry / METRICS).is_file() or (entry / PHASES).is_file():
            discovered.append(
                (
                    entry.stat().st_mtime,
                    {
                        "step_id": entry.name,
                        "kind": "step",
                        "status": "running",
                        "artifact_kind": None,
                        "artifact_path": None,
                        "receipt_path": None,
                        "metrics": {},
                        "elapsed_s": 0.0,
                    },
                )
            )
    if not discovered:
        return None
    discovered.sort(key=lambda pair: pair[0])
    return [item for _, item in discovered]


def completed_pipeline_steps(report: Path) -> list[dict[str, Any]]:
    """Steps in a multi-step pipeline that have already completed or sealed a receipt."""
    steps = pipeline_steps(report) or []
    done: list[dict[str, Any]] = []
    for step in steps:
        if step.get("status") == "ok":
            done.append(step)
            continue
        receipt_path = step.get("receipt_path")
        if isinstance(receipt_path, str) and Path(receipt_path).is_file():
            done.append(step)
    return done


_LINK_REPARSE_TAGS = (
    getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
    getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
)


def _is_symlink_stat(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS


def _sha256_regular_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


_UNSEALED_PATCH_REASON = (
    "This harness patch was created without per-file SHA-256 digests and cannot "
    "be downloaded as a verified archive."
)


def _inspect_harness_patch_dir(
    report: Path, patch_dir: Path
) -> tuple[bool, bool, list[str], list[dict[str, Any]], set[str]]:
    """Inspect a standalone ``harness_patch`` directory inside ``report``.

    Returns ``(verified_ok, archive_sealed, problems, sorted_files, sealed_meta)``:
    - ``verified_ok`` is ``False`` on any structural/tamper failure (symlink, path escape,
      invalid filename, digest/size mismatch, missing manifested file, unmanifested extra
      file, or unsealed sibling metadata file).
    - ``archive_sealed`` is ``True`` only when every file is cryptographically covered by
      either a receipt-sealed ``manifest.json`` / ``patch_metadata.json`` ``files`` map or
      direct ``receipt.json`` evidence digests. Older patches created without a per-file
      ``files`` map (with a valid receipt and zero tamper issues) return
      ``verified_ok=True, archive_sealed=False`` with empty ``sha256`` strings so valid
      verdicts and diffs stay visible while `.zip` archive download is refused.
    """
    from actuator.eval.harness_verdict import validate_artifact_relpath

    problems: list[str] = []
    try:
        patch_st = os.lstat(patch_dir)
    except OSError:
        return False, False, [f"Missing harness_patch directory: {patch_dir}."], [], set()
    if _is_symlink_stat(patch_st):
        return False, False, [f"harness_patch directory cannot be a symlink: {patch_dir}."], [], set()
    if not stat.S_ISDIR(patch_st.st_mode):
        return False, False, [f"harness_patch path is not a directory: {patch_dir}."], [], set()
    resolved_report = report.resolve()
    resolved_patch = patch_dir.resolve()
    if not resolved_patch.is_relative_to(resolved_report):
        return False, False, [f"harness_patch directory escapes run folder {report}."], [], set()

    files_by_rel: dict[str, dict[str, Any]] = {}
    pending: list[tuple[Path, str]] = [(patch_dir, "")]
    while pending:
        folder, prefix = pending.pop()
        try:
            with os.scandir(folder) as entries:
                names = sorted(entry.name for entry in entries)
        except OSError as exc:
            problems.append(f"Could not scan harness_patch/{prefix}: {exc.strerror or exc}")
            continue
        for entry_name in names:
            entry_path = folder / entry_name
            rel_posix = f"{prefix}{entry_name}"
            posix, path_err = validate_artifact_relpath(rel_posix, label="harness_patch")
            if path_err is not None or posix is None:
                problems.append(path_err or f"Invalid harness_patch path: {rel_posix!r}")
                continue
            try:
                entry_st = os.lstat(entry_path)
            except OSError as exc:
                problems.append(f"Could not stat harness_patch/{rel_posix}: {exc.strerror or exc}")
                continue
            if _is_symlink_stat(entry_st):
                problems.append(f"Symlink not allowed inside harness_patch: {rel_posix}")
                continue
            if stat.S_ISDIR(entry_st.st_mode):
                pending.append((entry_path, f"{rel_posix}/"))
            elif stat.S_ISREG(entry_st.st_mode):
                try:
                    resolved_entry = entry_path.resolve(strict=True)
                except OSError as exc:
                    problems.append(
                        f"Could not resolve harness_patch/{rel_posix}: {exc.strerror or exc}"
                    )
                    continue
                if not resolved_entry.is_relative_to(resolved_patch):
                    problems.append(f"harness_patch file escapes patch directory: {rel_posix}")
                    continue
                try:
                    sha_hex = _sha256_regular_file(entry_path)
                except OSError as exc:
                    problems.append(
                        f"Could not read harness_patch/{rel_posix}: {exc.strerror or exc}"
                    )
                    continue
                files_by_rel[rel_posix] = {
                    "path": rel_posix,
                    "size_bytes": int(entry_st.st_size),
                    "sha256": sha_hex,
                }
            else:
                problems.append(f"Non-regular file not allowed inside harness_patch: {rel_posix}")

    if not files_by_rel and not problems:
        problems.append("harness_patch directory holds no files.")

    # Cross-check against receipt.json evidence digests whenever receipt.json exists.
    receipt_doc = _read_json_file(report / "receipt.json")
    has_receipt = isinstance(receipt_doc, dict)
    receipt_covered: set[str] = set()
    if has_receipt:
        try:
            from actuator.audit.receipt import _evidence_bundles

            for bundle in _evidence_bundles(receipt_doc):
                if isinstance(bundle, str):
                    problems.append(f"Malformed receipt evidence: {bundle}")
                    continue
                for art in (*([bundle.run_record] if bundle.run_record else []), *bundle.artifacts):
                    art_target = (report / art.path).resolve(strict=False)
                    if not art_target.is_relative_to(resolved_patch):
                        continue
                    rel_in_patch = art_target.relative_to(resolved_patch).as_posix()
                    expected_sha = str(art.sha256).removeprefix("sha256:")
                    found_entry = files_by_rel.get(rel_in_patch)
                    if found_entry is None:
                        problems.append(f"Missing harness_patch evidence file: {rel_in_patch}")
                    elif found_entry["sha256"] != expected_sha:
                        problems.append(
                            f"SHA256 mismatch for harness_patch/{rel_in_patch}: "
                            f"expected {expected_sha}, got {found_entry['sha256']}"
                        )
                    else:
                        receipt_covered.add(rel_in_patch)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"Could not verify harness_patch receipt evidence: {exc}")

    # Cross-check explicit file digest maps inside manifest.json / patch_metadata.json.
    meta_names = ("manifest.json", "patch_metadata.json")
    has_files_manifest = False
    manifest_meta_names: list[str] = []
    meta_files_covered: set[str] = set()
    for meta_name in meta_names:
        if meta_name not in files_by_rel:
            continue
        meta_doc = _read_json_file(patch_dir / meta_name)
        if not isinstance(meta_doc, dict) or "files" not in meta_doc:
            continue
        raw_files = meta_doc.get("files")
        if not isinstance(raw_files, dict):
            problems.append(f"{meta_name} 'files' entry must be a JSON object.")
            continue
        has_files_manifest = True
        manifest_meta_names.append(meta_name)
        this_meta_keys: set[str] = set()
        for rel_key, spec in sorted(raw_files.items()):
            posix, path_err = validate_artifact_relpath(
                rel_key,
                forbidden_names=meta_names,
                label=f"harness_patch {meta_name}",
            )
            if path_err is not None or posix is None:
                problems.append(path_err or f"Invalid harness_patch {meta_name} path: {rel_key!r}")
                continue
            expected_sha = (
                spec.get("sha256")
                if isinstance(spec, dict)
                else (spec if isinstance(spec, str) else None)
            )
            if not isinstance(expected_sha, str) or not expected_sha.strip():
                problems.append(f"Missing SHA256 digest in {meta_name} for {rel_key}")
                continue
            expected_clean = expected_sha.strip().removeprefix("sha256:")
            found_entry = files_by_rel.get(rel_key)
            if found_entry is None:
                problems.append(f"Missing harness_patch file listed in {meta_name}: {rel_key}")
                continue
            if found_entry["sha256"] != expected_clean:
                problems.append(
                    f"SHA256 mismatch for harness_patch/{rel_key}: "
                    f"expected {expected_clean}, got {found_entry['sha256']}"
                )
            expected_bytes = spec.get("bytes") if isinstance(spec, dict) else None
            if (
                isinstance(expected_bytes, int)
                and not isinstance(expected_bytes, bool)
                and found_entry["size_bytes"] != expected_bytes
            ):
                problems.append(
                    f"Size mismatch for harness_patch/{rel_key}: "
                    f"expected {expected_bytes} bytes, got {found_entry['size_bytes']}"
                )
            this_meta_keys.add(rel_key)
        meta_files_covered |= this_meta_keys

    # Exempt a metadata file from content_files ONLY if it is sealed in receipt_covered
    # (when receipt.json exists) or is the sole verified manifest carrying `files` (when
    # inspecting a standalone directory without receipt.json). Any unsealed sibling metadata
    # file remains in content_files and is rejected as an unmanifested extra file!
    if has_receipt:
        sealed_meta = {m for m in meta_names if m in files_by_rel and m in receipt_covered}
    elif len(manifest_meta_names) == 1:
        sealed_meta = {manifest_meta_names[0]}
    else:
        sealed_meta = set()

    content_files = set(files_by_rel) - sealed_meta
    archive_sealed = False
    if has_files_manifest:
        for extra in sorted(content_files - meta_files_covered):
            problems.append(f"Unmanifested extra file in harness_patch: {extra}")
        if (
            has_receipt
            and not any(m in receipt_covered for m in manifest_meta_names)
            and not (content_files <= receipt_covered)
        ):
            problems.append(
                "This harness patch manifest is not sealed in receipt.json evidence and cannot "
                "be verified."
            )
        archive_sealed = not problems
    elif files_by_rel:
        # Reject any unsealed sibling metadata file (e.g. dropped patch_metadata.json beside a
        # receipt-sealed older manifest.json that lacks a per-file digest map).
        for extra_meta in sorted(
            m for m in meta_names if m in files_by_rel and m not in sealed_meta
        ):
            if has_receipt:
                problems.append(f"Unmanifested extra file in harness_patch: {extra_meta}")
        covered_content = content_files & receipt_covered
        if content_files and not covered_content:
            # Older patch created without a per-file digest map: not tampered if receipt and
            # structural checks passed, but archive download stays disabled (archive_sealed=False).
            archive_sealed = False
        else:
            for extra in sorted(set(files_by_rel) - receipt_covered):
                problems.append(f"Unmanifested extra file in harness_patch: {extra}")
            archive_sealed = not problems

    verified_ok = not problems
    if not verified_ok:
        sorted_files: list[dict[str, Any]] = []
    elif archive_sealed:
        sorted_files = [files_by_rel[k] for k in sorted(files_by_rel)]
    else:
        # Unsealed archive: expose filenames and sizes cleanly with empty sha256 so no green
        # "SHA-256 verified" ticks ever render on unverified file bytes.
        sorted_files = [
            {
                "path": k,
                "size_bytes": files_by_rel[k]["size_bytes"],
                "sha256": "",
            }
            for k in sorted(files_by_rel)
        ]
    return verified_ok, archive_sealed, problems, sorted_files, sealed_meta


def verify_harness_patch_dir(
    report: Path, patch_dir: Path
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Verify a standalone ``harness_patch`` directory for archive download: reject symlinks,
    non-regular files, invalid paths, path escapes, digest mismatches, unmanifested extra files,
    unsealed sibling metadata files, and patches lacking per-file SHA-256 digests."""
    verified_ok, archive_sealed, problems, sorted_files, _ = _inspect_harness_patch_dir(
        report, patch_dir
    )
    if not verified_ok:
        return False, problems, []
    if not archive_sealed:
        return False, [_UNSEALED_PATCH_REASON], []
    return True, [], sorted_files


def _dir_size_bytes(folder: Path) -> int:
    total = 0
    for path in folder.rglob("*"):
        if not path.is_symlink() and path.is_file():
            try:
                total += path.stat().st_size
            except OSError:
                continue
    return total


def _read_bounded_text(path: Path, max_bytes: int = _MAX_DIFF_BYTES) -> str:
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", "replace")
    return raw[:max_bytes].decode("utf-8", "replace") + "\n... (diff truncated)\n"


def _reasoning_pair(raw: dict[str, Any]) -> dict[str, Any]:
    effort, thinking = raw.get("effort"), raw.get("thinking")
    return {
        "effort": effort if isinstance(effort, str) else None,
        "thinking": thinking if isinstance(thinking, bool) else None,
    }


def _trained_reasoning(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    """The bundle manifest's ``trained_reasoning`` (``{"effort": str | None, "thinking": bool |
    None}``, the reasoning setting the adapter was trained with, plus ``mixed``, each setting a
    combined adapter's parts were trained at), or ``None`` where the manifest does not record one
    (older bundles)."""
    raw = manifest.get("trained_reasoning") if isinstance(manifest, dict) else None
    if not isinstance(raw, dict):
        return None
    out = _reasoning_pair(raw)
    mixed = raw.get("mixed")
    if isinstance(mixed, list) and len(mixed) > 1:
        out["mixed"] = [_reasoning_pair(m) for m in mixed if isinstance(m, dict)]
    return out


def _reasoning_warning(manifest: dict[str, Any] | None) -> str | None:
    """The bundle verdict's ``reasoning_warning`` (``verdict_summary``), or ``None``."""
    summary = manifest.get("verdict_summary") if isinstance(manifest, dict) else None
    warning = summary.get("reasoning_warning") if isinstance(summary, dict) else None
    return warning if isinstance(warning, str) and warning.strip() else None


def harness_artifact_info(
    report: Path,
    *,
    verified_ok: bool | None = None,
    has_model: bool = False,
    receipt_artifact_kind: str | None = None,
) -> dict[str, Any] | None:
    """Inspect ``<report>/bundle`` or ``<report>/harness_patch`` for harness/co-opt delivery.

    Verifies ``bundle_manifest.json`` SHA-256 digests when present so tampered bundle artifacts
    are reported loudly as ``verified: False``. ``trained_reasoning`` and ``reasoning_warning``
    are the manifest's, or ``None`` where it records none.
    """
    if verified_ok is False:
        return None

    bundle_dir = report / "bundle"
    manifest_path = bundle_dir / "bundle_manifest.json"
    direct_patch_dir = report / "harness_patch"

    bundle_manifest: dict[str, Any] | None = None
    bundle_verified = True
    integrity_problems: list[str] = []
    has_bundle_dir = bundle_dir.is_symlink() or bundle_dir.exists()
    has_direct_patch = direct_patch_dir.is_symlink() or direct_patch_dir.exists()
    if has_bundle_dir:
        if not bundle_dir.is_symlink() and manifest_path.is_file() and not manifest_path.is_symlink():
            raw_manifest = _read_json_file(manifest_path)
            if isinstance(raw_manifest, dict):
                bundle_manifest = raw_manifest
        try:
            from actuator.eval.harness_verdict import verify_harness_bundle

            bundle_verified, integrity_problems = verify_harness_bundle(bundle_dir)
        except Exception as exc:  # noqa: BLE001
            bundle_verified = False
            integrity_problems = [f"bundle verification failed: {exc}"]

    patch_dir: Path | None = None
    if not bundle_dir.is_symlink() and (bundle_dir / "harness_patch").is_dir():
        patch_dir = bundle_dir / "harness_patch"
    elif has_direct_patch:
        patch_dir = direct_patch_dir

    has_patch = (
        patch_dir is not None
        and not patch_dir.is_symlink()
        and (
            (patch_dir / "patch.diff").is_file()
            or (patch_dir / "patch_metadata.json").is_file()
            or (patch_dir / "manifest.json").is_file()
        )
    )
    has_adapter = bool(
        has_model
        or (bundle_manifest is not None and bundle_manifest.get("has_adapter"))
        or (not bundle_dir.is_symlink() and (bundle_dir / "adapter" / "adapter_config.json").is_file())
    )

    if (
        not has_bundle_dir
        and not has_patch
        and not has_direct_patch
        and receipt_artifact_kind not in ("harness_patch", "bundle")
    ):
        return None

    if bundle_manifest is not None and bundle_manifest.get("artifact_kind") in ("harness_patch", "bundle"):
        kind = str(bundle_manifest["artifact_kind"])
    elif receipt_artifact_kind in ("harness_patch", "bundle"):
        kind = receipt_artifact_kind
    elif has_adapter and has_patch:
        kind = "bundle"
    elif has_patch or (has_direct_patch and not has_bundle_dir):
        kind = "harness_patch"
    else:
        kind = "bundle"

    archive_sealed = bundle_verified
    sealed_meta: set[str] = set()
    artifact_files: list[dict[str, Any]] = []
    if has_bundle_dir:
        if bundle_verified and isinstance(bundle_manifest, dict):
            raw_files = bundle_manifest.get("files")
            if isinstance(raw_files, dict):
                for rel_path, meta in sorted(raw_files.items()):
                    if not isinstance(rel_path, str):
                        continue
                    sha_val = meta.get("sha256") if isinstance(meta, dict) else None
                    bytes_val = meta.get("bytes") if isinstance(meta, dict) else None
                    if not isinstance(bytes_val, int) or isinstance(bytes_val, bool):
                        target = bundle_dir / rel_path
                        try:
                            bytes_val = target.stat().st_size if target.is_file() else 0
                        except OSError:
                            bytes_val = 0
                    artifact_files.append(
                        {
                            "path": rel_path,
                            "size_bytes": int(bytes_val),
                            "sha256": str(sha_val) if isinstance(sha_val, str) else "",
                        }
                    )
    elif patch_dir is not None:
        (
            patch_verified,
            patch_sealed,
            patch_problems,
            patch_files,
            sealed_meta,
        ) = _inspect_harness_patch_dir(report, patch_dir)
        archive_sealed = patch_sealed
        if not patch_verified:
            bundle_verified = False
            integrity_problems.extend(patch_problems)
            artifact_files = []
        else:
            artifact_files = patch_files

    patch_meta: dict[str, Any] = {}
    if patch_dir is not None and not patch_dir.is_symlink():
        # Inside a sealed bundle, write_harness_bundle writes patch_metadata.json; for a
        # standalone harness_patch, prefer manifest.json (and only read verified/sealed metadata
        # when sealed_meta is known so an unsealed sibling cannot hijack scores or changed_files).
        meta_order = (
            ("patch_metadata.json", "manifest.json")
            if has_bundle_dir
            else ("manifest.json", "patch_metadata.json")
        )
        for meta_name in meta_order:
            if not has_bundle_dir and sealed_meta and meta_name not in sealed_meta:
                continue
            candidate = _read_json_file(patch_dir / meta_name)
            if isinstance(candidate, dict):
                patch_meta = candidate
                break

    diff_text = ""
    if patch_dir is not None and not patch_dir.is_symlink() and (patch_dir / "patch.diff").is_file():
        diff_text = _read_bounded_text(patch_dir / "patch.diff")
    elif isinstance(patch_meta.get("diff_text"), str):
        diff_text = patch_meta["diff_text"][:_MAX_DIFF_BYTES]

    raw_changed = patch_meta.get("changed_files")
    if isinstance(raw_changed, list):
        changed_files = [str(item) for item in raw_changed if isinstance(item, str)]
    elif patch_dir is not None and not patch_dir.is_symlink():
        changed_files = sorted(
            p.relative_to(patch_dir).as_posix()
            for p in patch_dir.rglob("*")
            if not p.is_symlink()
            and p.is_file()
            and p.name not in ("patch.diff", "patch_metadata.json", "manifest.json")
        )
    else:
        changed_files = []

    artifact_dir = bundle_dir if has_bundle_dir else (patch_dir if patch_dir is not None else report)
    size_bytes = (
        _dir_size_bytes(artifact_dir)
        if not artifact_dir.is_symlink() and artifact_dir.is_dir()
        else None
    )

    return {
        "kind": kind,
        "path": str(artifact_dir),
        "size_bytes": size_bytes,
        "has_adapter": has_adapter,
        "has_harness_patch": has_patch,
        "has_verdict": bool(
            (bundle_manifest is not None and bundle_manifest.get("has_verdict"))
            or (bundle_dir / "verdict.json").is_file()
        ),
        "acl_scope": bundle_manifest.get("acl_scope") if bundle_manifest is not None else None,
        "bundle_sha256": bundle_manifest.get("bundle_sha256") if bundle_manifest is not None else None,
        "changed_files": changed_files,
        "files": artifact_files,
        "diff_text": diff_text,
        "engine": patch_meta.get("engine") if isinstance(patch_meta.get("engine"), str) else None,
        "dev_score_before": patch_meta.get("dev_score_before")
        if isinstance(patch_meta.get("dev_score_before"), (int, float))
        else None,
        "dev_score_after": patch_meta.get("dev_score_after")
        if isinstance(patch_meta.get("dev_score_after"), (int, float))
        else None,
        "trained_reasoning": _trained_reasoning(bundle_manifest),
        "reasoning_warning": _reasoning_warning(bundle_manifest),
        "verified": bundle_verified,
        "archive_sealed": archive_sealed,
        "integrity_problems": integrity_problems,
    }


def stopped_at(report: Path) -> dict[str, Any] | None:
    """Where a run that began stopped: ``phase``, the run's phase it was in (``phases.jsonl``'s
    newest row, where that row started it: ``download``, ``measure_original``, ``train``,
    ``measure_trained``, ``save``, ``export``; ``None`` where it stopped between phases), and
    ``step`` and ``total_steps``, its last logged training step (``metrics.jsonl``), each
    ``None`` where the run did not record it. ``None`` where the run never began: it logged no
    step and started no phase but a download that finished (the model is loaded after it, so a
    refusal there is one before the run began)."""
    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    steps = [row for row in _rows(report / METRICS) if _int_value(row.get("step")) is not None]
    if not steps:
        active_step = _active_step_dir(report)
        if active_step is not None:
            steps = [
                row for row in _rows(active_step / METRICS) if _int_value(row.get("step")) is not None
            ]
            if not phases:
                phases = [
                    row for row in _rows(active_step / PHASES) if isinstance(row.get("phase"), str)
                ]
    newest = phases[-1] if phases else {}
    if not (
        steps
        or newest.get("state") == "started"
        or any(row["phase"] != "download" for row in phases)
        or completed_pipeline_steps(report)
    ):
        return None
    total = (
        _int_value(steps[-1].get("max_steps")) or _int_value(steps[-1].get("total_steps"))
        if steps
        else None
    )
    return {
        "phase": newest["phase"] if newest.get("state") == "started" else None,
        "step": steps[-1]["step"] if steps else None,
        "total_steps": total if total is not None and total > 0 else None,
    }


def training_ended(report: Path) -> bool:
    """Whether the run in ``report`` has ended its training (``phases.jsonl``: its ``train`` phase
    done, or a later phase begun), so a stop asked now changes nothing: the training reads the
    stop only between its steps. For multi-step pipeline runs, returns ``True`` only once final
    top-level delivery has started or top-level ``receipt.json`` has been written."""
    if _is_multi_step(report):
        if (report / "receipt.json").is_file():
            return True
        final_phases = ("save", "export", "bundle")
        return any(
            row["phase"] in final_phases
            for row in _rows(report / PHASES)
            if isinstance(row.get("phase"), str)
        )
    later = ("measure_trained", "save", "export")
    return any(
        (row["phase"] == "train" and row.get("state") == "done") or row["phase"] in later
        for row in _rows(report / PHASES)
        if isinstance(row.get("phase"), str)
    )


def _trained_to_end(report: Path) -> bool:
    """Whether the run's last logged training step is its last planned one (:func:`stopped_at`)."""
    at = stopped_at(report) or {}
    step, total = at.get("step"), at.get("total_steps")
    return isinstance(step, int) and isinstance(total, int) and step >= total


def ended(job: dict[str, Any], refusal_file: Path) -> str | None:
    """How a finished job ended: ``completed``, ``stopped`` (Stop and Keep), ``cancelled``,
    ``refused`` (the command wrote a refusal record before the run began: no step logged and no
    phase started but a download that finished, :func:`stopped_at`), ``failed`` (any other
    non-zero exit, a refusal after the run began among them, or a process that never started)
    or ``lost`` (its server stopped while it ran and its process ended unrecorded,
    ``JobStore._watch``); ``None`` while it is queued or running. Exit 2 or 4 with the run's
    record written and no refusal is a run that ended with its verdict (the gate blocked its
    export, or the verdict is indeterminate). A Stop and Keep that came during the last step,
    whose run then logged its last planned step, stopped nothing: ``completed``."""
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
    """The model's download while it is the newest phase the run started (its last
    ``phases.jsonl`` row is ``download`` in state ``started``): ``{"bytes_done", "bytes_total"}``
    as that row counted them, each 0 where it counted none (all of it already on this computer,
    or before the first count); ``None`` otherwise."""
    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    if not phases or (phases[-1]["phase"], phases[-1].get("state")) != ("download", "started"):
        return None
    counted = {key: phases[-1].get(key) for key in ("bytes_done", "bytes_total")}
    return {
        key: value if isinstance(value, int) and not isinstance(value, bool) else 0
        for key, value in counted.items()
    }


def _active_phase(report: Path) -> str | None:
    """The phase currently running (the newest ``phases.jsonl`` row in state ``started``), else
    ``None``."""
    phases = [row for row in _rows(report / PHASES) if isinstance(row.get("phase"), str)]
    if not phases:
        active_step = _active_step_dir(report)
        if active_step is not None:
            phases = [
                row for row in _rows(active_step / PHASES) if isinstance(row.get("phase"), str)
            ]
    if not phases or phases[-1].get("state") != "started":
        return None
    return phases[-1]["phase"]


def _removing(report: Path) -> dict[str, Any]:
    """A refusal removal's progress where its run logs no training step and no phase: from its
    tries (``events.jsonl`` in its report), ``{"step", "total_steps", "phase"}`` with the try it
    reached and the tries planned, and the phase it is in: ``search`` while it tries settings,
    ``save`` once it has tried them all and writes the model, ``measure_trained`` once the removal
    is done (``surgery_summary.json``) and the changed model is checked against the original.
    ``{}`` before its first try is logged, so nothing is said of that run's start."""
    tries = [
        row
        for row in _rows(report / TRIES)
        if isinstance(row.get("trial"), int) and not isinstance(row["trial"], bool)
    ]
    if not tries:
        return {}
    reached = max(int(row["trial"]) for row in tries)
    planned = tries[-1].get("total_trials")
    planned = planned if isinstance(planned, int) and not isinstance(planned, bool) and planned > 0 else None
    if (report / SURGERY_SUMMARY).is_file():
        phase = "measure_trained"
    elif planned is not None and reached >= planned:
        phase = "save"
    else:
        phase = "search"
    return {"step": reached, "total_steps": planned, "phase": phase}


def progress(report: Path) -> dict[str, Any]:
    """A running job's progress from its last logged rows: ``step``, ``total_steps``,
    ``fraction``, ``loss`` (the latest logged, ``None`` for backprop-free runs such as Evolution
    Strategies), ``eta_seconds`` (the run's own estimate from its measured step rate, ``eta_s``;
    ``None`` once training has ended or all planned steps completed, so final scoring never shows
    a stale countdown), ``phase`` (the newest active phase name, e.g. ``download``,
    ``measure_original``, ``train``, ``measure_trained``, ``save``, ``export``; ``None`` between
    phases), and ``download`` (:func:`_downloading`), ``None`` but while the run is getting its
    model. When present in ``metrics.jsonl``, optional reward-optimization metrics
    (``reward_mean``, ``reward_std``, ``reward_min``, ``reward_max``, ``gen_len_mean``,
    ``zero_variance_steps``, ``eval_reward``, ``total_rollouts``) are included as well."""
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
    fallback_zero_var_skips = 0
    fallback_zero_var_max_int: int | None = None
    saw_fallback_zero_var = False
    for row in rows:
        raw_zvs = row.get("zero_var_skipped")
        if isinstance(raw_zvs, bool):
            saw_fallback_zero_var = True
            if raw_zvs:
                fallback_zero_var_skips += 1
        elif isinstance(raw_zvs, int):
            saw_fallback_zero_var = True
            if raw_zvs > 1:
                fallback_zero_var_max_int = raw_zvs
            elif raw_zvs == 1:
                fallback_zero_var_skips += 1
    for row in reversed(rows):
        step_val = _int_value(row.get("step"))
        if shown["step"] is None and step_val is not None:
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
        for float_key in (
            "reward_mean",
            "reward_std",
            "reward_min",
            "reward_max",
            "gen_len_mean",
            "eval_reward",
        ):
            if float_key not in reward_fields:
                val = _finite_float(row.get(float_key))
                if val is not None:
                    reward_fields[float_key] = val
        for int_key in ("total_rollouts", "zero_variance_steps"):
            if int_key not in reward_fields:
                val = _int_value(row.get(int_key))
                if val is not None:
                    reward_fields[int_key] = val
    if "zero_variance_steps" not in reward_fields and saw_fallback_zero_var:
        reward_fields["zero_variance_steps"] = (
            fallback_zero_var_max_int
            if fallback_zero_var_max_int is not None
            else fallback_zero_var_skips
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
    """A finished export's file: its one GGUF file, or else the folder it wrote (several GGUF
    types, or a checkpoint folder), with its size in bytes; ``None`` where nothing is there."""
    if not report.is_dir():
        return None
    ggufs = sorted(report.glob("*.gguf"))
    if len(ggufs) == 1:
        try:
            size = ggufs[0].stat().st_size
        except OSError:
            return None
        return {"path": str(ggufs[0]), "size_bytes": size}
    files = [path for path in report.rglob("*") if path.is_file()]
    if not files:
        return None
    try:
        total = sum(path.stat().st_size for path in files)
    except OSError:
        return None
    return {"path": str(report), "size_bytes": total}


_LOADABLE = ("hf-16bit", "peft-adapter")
"""The artifact kinds chat, export and judging load as a model (``recipes.compat``'s kinds): a
Hugging Face checkpoint or a LoRA adapter. A shrunk artifact (``gguf``, ``mlx``,
``compressed-tensors``, ``torchao``) is a file to run elsewhere, not one of them."""


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except (OSError, ValueError):
        return False
    return True


def pipeline_model(report: Path) -> tuple[Path, bool] | None:
    """The model a completed pipeline kept, ``(folder, False)``, or ``None``: its verified
    receipt's ``final_artifact`` where that is a model chat, export and judging load
    (:data:`_LOADABLE`: a rotated, pruned, merged or trained checkpoint); else the 16-bit model it
    wrote on the way (``reference_16bit`` inside ``report``, such as the trained model a
    train-then-shrink pipeline shrank). A pipeline that only shrank a model it was given keeps
    none: its 16-bit reference is the model it started from, which it did not write, and its
    final artifact is the smaller copy (``pipeline_artifact``)."""
    document = _pipeline_receipt(report)
    if document is None:
        return None
    facts = verified(report)
    if not facts or not facts.get("ok"):
        return None

    def loadable(raw: Any) -> Path | None:
        if not isinstance(raw, str) or not raw:
            return None
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = report / candidate
        if candidate.is_dir() and (
            (candidate / "config.json").is_file() or (candidate / "adapter_config.json").is_file()
        ):
            return candidate
        return None

    final = loadable(document.get("final_artifact"))
    if final is not None and document.get("final_artifact_kind") in _LOADABLE:
        return final, False
    reference = loadable(document.get("reference_16bit"))
    if reference is not None and _inside(reference, report):
        return reference, False
    return None


def pipeline_artifact(report: Path) -> dict[str, Any] | None:
    """A completed pipeline's last artifact as its verified receipt names it (``final_artifact``:
    the smaller copy, or the model it ended on), ``{"path", "kind", "size_bytes"}``; ``None``
    where the receipt does not verify or the artifact is gone."""
    document = _pipeline_receipt(report)
    if document is None:
        return None
    facts = verified(report)
    if not facts or not facts.get("ok"):
        return None
    raw = document.get("final_artifact")
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = report / path
    try:
        if path.is_file():
            size = path.stat().st_size
        elif path.is_dir():
            size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
        else:
            return None
    except OSError:
        return None
    kind = document.get("final_artifact_kind")
    return {"path": str(path), "kind": kind if isinstance(kind, str) else None, "size_bytes": size}


def _phase_states(report: Path) -> dict[str, str]:
    """Each phase's latest state in ``report``'s ``phases.jsonl`` (``started``, ``done``,
    ``failed``)."""
    from actuator.data.jsonl import iter_jsonl_lines

    states: dict[str, str] = {}
    try:
        lines = list(iter_jsonl_lines((report / PHASES).read_text(encoding="utf-8", errors="replace")))
    except OSError:
        return states
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("phase"), str):
            states[row["phase"]] = str(row.get("state") or "")
    return states


_STAGE_STATES = {"started": "running", "done": "done", "failed": "failed"}


def _stage_receipt(stage_dir: Path) -> dict[str, Any]:
    """A finished stage's own record (``stage_receipt.json``, written when the stage ends), where
    it verifies against its digest; ``{}`` otherwise. A pipeline that stopped before sealing its
    receipt names its finished stages' outputs only here."""
    from actuator.audit.evidence import digest_problems

    path = stage_dir / "stage_receipt.json"
    if not path.is_file() or digest_problems(path):
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def pipeline_plan(report: Path, *, running: bool) -> dict[str, Any] | None:
    """A pipeline's stages as it planned them (its ``pipeline.yaml``, written before the first
    stage starts) with how far each got: ``waiting``, ``running``, ``done``, ``failed``,
    ``stopped`` (it was running when the job ended without finishing it) or ``resumed`` (taken
    from an earlier run of the same pipeline). Each stage carries its own settings as the recipe
    holds them (``config``) and, once done, its ``output_artifact`` from the stage records the
    receipt seals. ``None`` where ``report`` holds no pipeline."""
    import yaml

    written = report / "pipeline.yaml"
    if not written.is_file():
        return None
    try:
        document = yaml.safe_load(written.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(document, dict) or not isinstance(document.get("stages"), list):
        return None
    states = _phase_states(report)
    receipt = _pipeline_receipt(report) or {}
    sealed = {
        str(stage.get("stage_id")): stage
        for stage in receipt.get("stages") or ()
        if isinstance(stage, dict)
    }
    stages: list[dict[str, Any]] = []
    for index, stage in enumerate(document["stages"], start=1):
        if not isinstance(stage, dict):
            continue
        kind = str(stage.get("kind") or "")
        stage_id = f"{index:02d}-{kind}"
        record = sealed.get(stage_id) or _stage_receipt(report / stage_id)
        state = _STAGE_STATES.get(states.get(stage_id, ""), "waiting")
        if record.get("status") == "resumed":
            state = "resumed"
        elif record:
            state = "done"
        elif state == "running" and not running:
            state = "stopped"
        output = record.get("output_artifact")
        stages.append(
            {
                "index": index,
                "stage_id": stage_id,
                "kind": kind,
                "config": {key: value for key, value in stage.items() if key != "kind"},
                "state": state,
                "output_artifact": output if isinstance(output, str) else None,
                "artifact_kind": record.get("artifact_kind"),
            }
        )
    return {
        "name": document.get("name"),
        "model": document.get("model"),
        "calibration_data": document.get("calibration_data"),
        "eval_data": document.get("eval_data"),
        "stages": stages,
        "final_artifact": receipt.get("final_artifact"),
        "final_artifact_kind": receipt.get("final_artifact_kind"),
    }


QUANTIZED = "quantized.json"
"""How close a smaller copy stays to its full model (``eval.quantized``), with its digest beside it."""


def _stage_quantized_path(report: Path, stage_id: str, output_artifact: Any) -> Path | None:
    """Locate ``quantized.json`` for a pipeline stage, falling back to a resumed stage's
    ``output_artifact`` folder when the stage ran in an earlier run."""
    direct = report / stage_id / QUANTIZED
    if direct.is_file():
        return direct
    if isinstance(output_artifact, str) and output_artifact:
        made = Path(output_artifact).expanduser()
        if not made.is_absolute():
            made = report / made
        candidate = made if made.name == QUANTIZED else made / QUANTIZED
        if candidate.is_file():
            return candidate
    return None


def quantized(report: Path) -> dict[str, Any] | None:
    """The comparison of a smaller copy with its full model a job wrote, as
    ``eval.quantized`` wrote it, with ``integrity_problems`` (its digest checked as ``actuator
    explain`` checks a record's: an empty list when it verifies) and ``stage`` (the pipeline
    stage that wrote it, else ``None``). An export's or a judging's is in its folder; a
    pipeline's, the last of its stages' (``NN-<kind>/quantized.json``, or a resumed stage's
    ``output_artifact/quantized.json``), which judges the pipeline's final artifact. ``None``
    where the job wrote none."""
    from actuator.audit.evidence import digest_problems

    found: tuple[Path, str | None] | None = None
    if (report / QUANTIZED).is_file():
        found = (report / QUANTIZED, None)
    else:
        receipt = _pipeline_receipt(report)
        if receipt is not None:
            for stage in reversed(receipt.get("stages") or ()):
                if not isinstance(stage, dict) or not isinstance(stage.get("stage_id"), str):
                    continue
                candidate = _stage_quantized_path(
                    report, stage["stage_id"], stage.get("output_artifact")
                )
                if candidate is not None:
                    found = (candidate, stage["stage_id"])
                    break
        if found is None:
            for stage_dir in sorted(
                (p for p in report.glob("[0-9][0-9]-*") if p.is_dir()), reverse=True
            ):
                rec = _stage_receipt(stage_dir)
                candidate = _stage_quantized_path(
                    report, stage_dir.name, rec.get("output_artifact")
                )
                if candidate is not None:
                    found = (candidate, stage_dir.name)
                    break
    if found is None:
        return None
    path, stage = found
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"integrity_problems": [f"{path.name}: unreadable ({exc})"], "stage": stage}
    if not isinstance(document, dict):
        return {"integrity_problems": [f"{path.name}: holds no object"], "stage": stage}
    return {**document, "integrity_problems": digest_problems(path), "stage": stage}


def kept(job: dict[str, Any]) -> tuple[Path, bool] | None:
    """The model a finished job kept, ``(folder, held)``, or ``None``: the one rule chat, export,
    the export's options and judging find it by (``JobStore.run_model``) and the listing's
    ``model`` says. A run's is the one its record names (``quantize.kept_model``: its export, or
    what its gate held back, ``held`` true); a search's, its chosen try's export (its
    ``search.json``'s ``chosen.artifact``, which the search records only for a try whose gate let
    it be exported); a merge's or a refusal removal's, the ``model`` it wrote; a rotation's or
    pruning's, the checkpoint written directly in ``report``; a pipeline's, by
    :func:`pipeline_model`; a coupled co-optimization bundle's, ``bundle/adapter`` when no
    top-level adapter directory exists."""
    if job.get("status") != "finished":
        return None
    from actuator.actuators.quantize import kept_model

    report = Path(job["report"])
    kind = job.get("kind")
    if kind == "convert":
        found = kept_model(report)
        if found is None:
            return None
        # Held back unless every check ran (or was explicitly skipped), verified cleanly, and
        # explicitly passed (``gates.json``, each check's own report, and the verified verdict).
        outcome, _, _ = convert_outcome(report, job=job)
        return (found[0], outcome != "passed")
    if kind == "steer":
        found = kept_model(report)
        if found is not None:
            return found[0], False
        for sub_name, marker in (
            ("merged", "config.json"),
            ("adapter", "adapter_config.json"),
        ):
            sub = report / sub_name
            if (sub / marker).is_file():
                return sub, False
        for steer_dir in (report, report / "steering"):
            if (steer_dir / "steering.safetensors").is_file() and (steer_dir / "steering.json").is_file():
                return steer_dir, False
        return None
    if kind == "abliterate":
        found = kept_model(report)
        if found is not None and found[1] and (found[0] / "surgery.json").is_file():
            receipt_file = report / "receipt.json"
            if not receipt_file.is_file():
                return found[0], False
            try:
                doc = json.loads(receipt_file.read_text(encoding="utf-8"))
                exported = (doc.get("export") if isinstance(doc, dict) else None) or {}
            except (OSError, ValueError):
                exported = {}
            if exported.get("blocked") is False and not exported.get("path"):
                return found[0], False
        return found
    if kind == "compress-draft-head":
        return None
    if kind in ("compress-rotate", "compress-prune"):
        if (report / "config.json").is_file() or (report / "adapter_config.json").is_file():
            return report, False
        return kept_model(report)
    if kind in ("pipeline", "resume") and _pipeline_receipt(report) is not None:
        return pipeline_model(report)
    if kind != "search":
        found = kept_model(report)
        if found is not None:
            return found
        bundle_adapter = report / "bundle" / "adapter"
        if (bundle_adapter / "adapter_config.json").is_file():
            doc = _read_json_file(report / "receipt.json")
            held = bool(
                isinstance(doc, dict)
                and (
                    (doc.get("ship_gate") or {}).get("blocks_export")
                    or (doc.get("export") or {}).get("blocked")
                )
            )
            return bundle_adapter, held
        return None
    try:
        document = json.loads((report / "search.json").read_text(encoding="utf-8"))
        chosen = ((document.get("chosen") or {}).get("artifact") or {}).get("path")
    except (OSError, ValueError, AttributeError):
        return None
    folder = report / chosen if isinstance(chosen, str) and chosen else None
    found = kept_model(folder.parent) if folder is not None and folder.is_dir() else None
    return found if found is not None and found[0].name == folder.name else None


def resume_from(job: dict[str, Any]) -> Path | None:
    """The checkpoint or pipeline run folder ``actuator resume`` would resume the ended job from
    now: a training run passes ``cli._main.resume_point`` (its recipe written, no receipt, a
    checkpoint written in full); a pipeline passes ``cli._main.pipeline_resume_point``
    (``pipeline.yaml`` written and no completed ``actuator.pipeline/v1`` receipt); ``None``
    otherwise."""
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
    """Whether ``actuator resume`` would resume the ended run of ``job`` now (:func:`resume_from`)."""
    return resume_from(job) is not None


def _step_of(checkpoint: Path | None) -> int | None:
    """The training step a checkpoint was saved at, from its name (``checkpoint-50``)."""
    named = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name) if checkpoint is not None else None
    return int(named.group(1)) if named else None


def summarize(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    """``job``'s record (a conversion's: :func:`_summarize_convert`) with ``outcome``, ``ended``,
    ``counts``, ``progress``, ``resumable`` and ``resume_step`` (the step of the checkpoint Resume
    carries on from, :func:`resume_from`, where its name says it; else ``None``),
    ``stopped_at`` (a job that ``failed`` after its run began, or was ``stopped`` and kept,
    :func:`stopped_at`; else ``None``), ``model`` (it ended keeping a model, :func:`kept`),
    ``model_adapter`` (that model is a LoRA adapter alone, which is merged onto its original
    before a pipeline shrinks it), multi-step and harness metadata (``pipeline_steps``,
    ``harness_verdict``, ``split_digests``, ``test_reads``, ``artifact_kind``), and, for a
    finished export, ``artifact``."""
    if job.get("kind") == "convert":
        return _summarize_convert(job, refusal_file)
    from actuator.actuators.quantize import is_adapter

    report = Path(job["report"])
    how = ended(job, refusal_file)
    facts = verified(report) if job.get("status") == "finished" else None
    model = kept(job) if how in ("completed", "stopped") else None
    has_model = model is not None
    checkpoint = resume_from(job)
    unverified = facts is not None and facts.get("ok") is False

    steps = pipeline_steps(report, facts)
    hv: dict[str, Any] | None = None
    split_digests: dict[str, str] | None = None
    test_reads: int | None = None
    artifact_kind: str | None = None
    outcome = facts["outcome"] if facts else None

    if not unverified:
        if facts is not None:
            hv = facts.get("harness_verdict")
            split_digests = facts.get("split_digests")
            test_reads = facts.get("test_reads")
            artifact_kind = facts.get("artifact_kind")

        if how in ("completed", "stopped"):
            h_info = harness_artifact_info(
                report,
                verified_ok=True if facts and facts.get("ok") else None,
                has_model=has_model,
                receipt_artifact_kind=artifact_kind,
            )
            if h_info is not None and h_info.get("verified") is False:
                # A tampered bundle or patch invalidates unverified verdict claims, while
                # keeping artifact_kind set so Export stays reachable to show the integrity alert.
                outcome = "unverified"
                hv = None
                split_digests = None
                test_reads = None
                artifact_kind = artifact_kind or h_info.get("kind")
            else:
                if hv is None and (report / "bundle" / "verdict.json").is_file():
                    raw_v = _read_json_file(report / "bundle" / "verdict.json")
                    if isinstance(raw_v, dict):
                        hv = _attach_coopt_attribution(report, dict(raw_v))
                if split_digests is None and isinstance(hv, dict):
                    raw_d = hv.get("split_digests")
                    if isinstance(raw_d, dict) and raw_d:
                        split_digests = {str(k): str(v) for k, v in raw_d.items()}
                if test_reads is None and isinstance(hv, dict):
                    raw_r = hv.get("test_reads")
                    if isinstance(raw_r, int) and not isinstance(raw_r, bool):
                        test_reads = raw_r
                if outcome is None and hv is not None:
                    outcome = _harness_outcome(hv)
                if artifact_kind is None:
                    if h_info is not None:
                        artifact_kind = h_info["kind"]
                    elif has_model:
                        artifact_kind = "model"

    shown: dict[str, Any] = {
        **job,
        "outcome": outcome,
        "ended": how,
        "counts": facts["counts"] if facts else None,
        "progress": progress(report) if job.get("status") == "running" else None,
        "resumable": checkpoint is not None,
        "resume_step": _step_of(checkpoint),
        "stopped_at": stopped_at(report) if how in ("failed", "stopped") else None,
        "model": has_model,
        "model_adapter": model is not None and is_adapter(model[0]),
        "has_diff": _has_diff_file(report),
        "pipeline_steps": steps,
        "harness_verdict": hv,
        "split_digests": split_digests,
        "test_reads": test_reads,
        "artifact_kind": artifact_kind,
    }
    if facts:
        for key in ("safety_audit", "behavioral_audit", "rl_integrity", "epistemic", "redteam", "surgery", "training_summary"):
            if facts.get(key) is not None:
                shown[key] = facts[key]
    if job.get("kind") == "export" and how == "completed":
        found = artifact(report)
        if found is not None:
            shown["artifact"] = found
    elif job.get("kind") in ("pipeline", "resume") and how == "completed":
        made = pipeline_artifact(report)
        if made is not None:
            shown["artifact"] = {"path": made["path"], "size_bytes": made["size_bytes"]}
    return shown


# ---------------------------------------------------------------------------- conversions

CONVERT_PROGRESS = "progress.jsonl"
"""A conversion's progress rows (``doors/convert/radlads._say_step``): ``stage``, ``stage_index``,
``stages``, ``step``, ``steps``, ``tokens``, ``stage_tokens``, ``loss``, ``tokens_per_second``,
``eta_s``, ``run_eta_s``, ``memory_gib`` and ``time``."""
GATES = "gates.json"
"""What a conversion's checks found, written once every check has reported
(``doors/convert_cli._convert_and_check``): ``blocked``, the checks that held its model back."""
CONVERT_CHECKPOINTS = ("checkpoint", "checkpoint.tmp", "checkpoint.old")
"""The folders a conversion's saved place can be in (``radlads._Run.save``): ``checkpoint``, or
beside it where a save was cut between its two renames. It is its training checkpoint, or, once
its model is saved, the record that it is (``done``)."""
CHECKS = {"chat check": "chat", "long-context check": "long_context", "paired verdict": "verdict"}
"""The names ``gates.json`` gives the checks that blocked, as the app names them."""
OPTIONAL_KERNELS = {"convolution": "causal_conv1d", "attention": "fla"}
"""The conversion's optional fast kernels (``doors/convert/kernels.py``) and the package each
comes in: the causal convolution's, and the linear-attention rules' (flash-linear-attention)."""


@functools.lru_cache(maxsize=64)
def _convert_args(command: tuple[str, ...]) -> Any:
    """The conversion's options as its own command line reads them (``jobs.parse_argv``), or
    ``None`` where they cannot be read."""
    from actuator.errors import ActuatorRefusal
    from actuator.server.jobs import parse_argv

    try:
        return parse_argv(list(command[3:]))
    except (ActuatorRefusal, ValueError, IndexError):
        return None


def _convert_plan(job: dict[str, Any]) -> list[dict[str, Any]]:
    """The stages the conversion trains, ``[{"stage", "tokens"}]`` in order: each one's tokens as
    the command chose them (``--preset``'s budget, or the stage's own ``--<stage>-tokens``), the
    stages with none left out, as ``doors/convert/radlads._stage_plan`` leaves them out."""
    from actuator.doors.convert import PRESETS, parse_tokens

    args = _convert_args(tuple(job.get("command") or ()))
    if args is None or getattr(args, "preset", None) not in PRESETS:
        return []
    preset = PRESETS[args.preset]
    plan = []
    for stage in ("stage1", "stage2", "chat"):
        raw = getattr(args, f"{stage}_tokens", None)
        try:
            tokens = preset[f"{stage}_tokens"] if raw is None else parse_tokens(raw, stage)
        except Exception:  # noqa: BLE001 - the command refuses it itself
            return []
        if tokens > 0:
            plan.append({"stage": stage, "tokens": int(tokens)})
    return plan


def convert_gates(report: Path) -> dict[str, Any] | None:
    """A conversion's ``gates.json``, with ``blocked`` a list, or ``None`` before its checks have
    all reported (or where it cannot be read or lacks a valid ``blocked`` list)."""
    try:
        gates = json.loads((report / GATES).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(gates, dict):
        return None
    blocked = gates.get("blocked")
    if not isinstance(blocked, list):
        return None
    gates["blocked"] = [str(b) for b in blocked]
    return gates


def convert_place(report: Path) -> dict[str, Any] | None:
    """The place a conversion saved in ``report``: the state of the first of its checkpoint
    folders (:data:`CONVERT_CHECKPOINTS`) that is whole, read by the conversion's own rule for one
    (``doors.convert.read_checkpoint_state``, as ``radlads._Run.load_state`` reads all three), so
    a save cut between its two renames, which leaves no ``checkpoint/`` but a whole ``checkpoint.tmp``
    or ``checkpoint.old`` beside it, still counts and the command line continues from it; ``None``
    where none is whole."""
    from actuator.doors.convert import read_checkpoint_state

    for name in CONVERT_CHECKPOINTS:
        state = read_checkpoint_state(report / name)
        if state is not None:
            return state
    return None


def _convert_saved(report: Path) -> bool:
    return convert_place(report) is not None


@functools.cache
def _kernels_here() -> dict[str, bool | None]:
    """Whether this Python has the conversion's optional fast kernels installed
    (:data:`OPTIONAL_KERNELS`), as its report says of them (``doors.convert.kernels.bind``:
    ``importlib.util.find_spec``; a job runs this server's own Python). Known before a conversion
    reports which rules it really ran on, for its progress; ``None`` where it cannot be told."""
    import importlib.util

    def installed(package: str) -> bool | None:
        try:
            return importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            return None

    return {name: installed(package) for name, package in OPTIONAL_KERNELS.items()}


def convert_resumable(job: dict[str, Any]) -> bool:
    """Whether the conversion of ``job`` can carry on (``JobStore.resume``): it has ended, its
    checks have not all reported, and it saved a place to carry on from (``actuator convert``
    continues from it, or from its first check without a report once its model is saved)."""
    if job.get("status") != "finished" or job.get("kind") != "convert":
        return False
    report = Path(job["report"])
    return not (report / GATES).is_file() and _convert_saved(report)


def _convert_ended(job: dict[str, Any], code: Any, report: Path, refusal_file: Path) -> str:
    """:func:`ended` for a conversion: ``completed`` once every check has reported (exit 0, or 2
    where a check held its model back, ``gates.json`` written); ``paused`` where it was asked to
    pause (``JobStore._pause``) and ended by that signal with a place saved; ``refused`` where its
    command refused before it began (no progress row and nothing saved), ``failed`` otherwise."""
    if code == 0 or (code == 2 and (report / GATES).is_file()):
        return "completed"
    signalled = isinstance(code, int) and (code < 0 or code >= 128)
    if job.get("stop_requested") and signalled and _convert_saved(report):
        return "paused"
    if code not in (None, 0) and refusal_file.is_file():
        began = (report / CONVERT_PROGRESS).is_file() or _convert_saved(report)
        return "failed" if began else "refused"
    return "failed"


_json_cache: dict[str, tuple[tuple[Any, ...], Any]] = {}
"""``path`` -> (the stats of the file when it was read, what it holds): a listing reads a
conversion's reports again only when one changed."""

CONVERT_CHECKS = (
    ("chat", "chat_check.json", "skip_chat_check", "chat_check"),
    ("long_context", "niah_report.json", "skip_niah", "niah"),
    ("verdict", "against-1/receipt.json", "skip_judge", "judge"),
)
"""Each conversion check's app name, report path, skip option name, and ``gates.json`` key."""

OWN_REPORTS = tuple((name, where) for name, where, _, _ in CONVERT_CHECKS)
"""Each check's own report and where it says it blocked: the two checks' ``blocks_export``, the
paired verdict's ``ship_gate``."""

_BLOCKING_VERDICT_STATUSES = frozenset({"regressed", "blocked", "generation_warning"})


def _read_json(path: Path) -> Any:
    """The JSON ``path`` holds (``None`` where it is missing or cannot be read), kept until the
    file changes (its size, time or inode), as :func:`verified` keeps a record's facts."""
    signature = _stat(path)
    key = str(path)
    with _lock:
        kept = _json_cache.get(key)
    if kept is not None and kept[0] == signature:
        return kept[1]
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        found = None
    with _lock:
        if len(_json_cache) > 512:
            _json_cache.clear()
        _json_cache[key] = (signature, found)
    return found


def _regressed(gate: Any) -> bool:
    """Whether a verdict record's own gate says the model failed an advisory check
    (``ship_gate.status`` in ``regressed``, ``blocked``, or ``generation_warning`` while
    ``blocks_export`` was false): a record the command line wrote before it judged a conversion's
    verdict strict, as it does now (``doors.judge(..., strict=True)``), which then also lists
    ``paired verdict`` in ``gates.json``. Any of these holds the converted model back here too."""
    return isinstance(gate, dict) and gate.get("status") in _BLOCKING_VERDICT_STATUSES


def _blocks(name: str, document: Any) -> bool:
    """Whether the check ``name``'s own report says it blocked the export: a verdict's, when its
    gate blocks or reports a blocking status (``_regressed``)."""
    if name == "verdict":
        gate = document.get("ship_gate") if isinstance(document, dict) else None
        return isinstance(gate, dict) and (gate.get("blocks_export") is True or _regressed(gate))
    return isinstance(document, dict) and document.get("blocks_export") is True


def _check_passed(report: Path, name: str, document: Any) -> bool:
    """Whether ``document`` explicitly proves check ``name`` passed (valid JSON dict with explicit
    ``blocks_export is False``, non-blocking status, and for ``verdict`` a verified receipt)."""
    if not isinstance(document, dict):
        return False
    if name == "verdict":
        gate = document.get("ship_gate")
        if not isinstance(gate, dict) or gate.get("blocks_export") is not False or _regressed(gate):
            return False
        against = verified(report / "against-1")
        return against is not None and bool(against.get("ok"))
    return document.get("blocks_export") is False


def _convert_blocked(
    report: Path, gates: dict[str, Any], job: dict[str, Any] | None = None
) -> list[str]:
    """The checks that held a conversion's model back, as the app names them (``chat``,
    ``long_context``, ``verdict``): those its ``gates.json`` lists, any other whose own report
    says it blocked (including advisory ``regressed``/``blocked``/``generation_warning``
    verdicts), and any non-skipped check whose report is missing, unreadable, unverified, or does
    not explicitly indicate passing."""
    held: list[str] = []
    for raw in gates["blocked"]:
        mapped = CHECKS.get(raw, raw)
        if mapped not in held:
            held.append(mapped)
    req = job.get("request") if isinstance(job, dict) and isinstance(job.get("request"), dict) else {}
    args = _convert_args(tuple(job.get("command") or ())) if isinstance(job, dict) else None
    for name, where, skip_flag, gates_key in CONVERT_CHECKS:
        if name in held:
            continue
        path = report / where
        gate_entry = gates.get(gates_key)
        has_gate_entry = gate_entry is not None
        has_file = path.is_file()
        if job is not None:
            skipped = (req.get(skip_flag) is True) or (
                args is not None and bool(getattr(args, skip_flag, False))
            )
            expected = (not skipped) or has_gate_entry or has_file
        else:
            expected = has_gate_entry or has_file
        gate_blocks = isinstance(gate_entry, dict) and gate_entry.get("blocks_export") is True
        doc = _read_json(path) if has_file else None
        if gate_blocks or _blocks(name, doc) or (expected and not _check_passed(report, name, doc)):
            held.append(name)
    return held


def convert_outcome(
    report: Path, *, job: dict[str, Any] | None = None
) -> tuple[str | None, list[str] | None, dict[str, Any] | None]:
    """The check outcome of a conversion folder: ``(outcome, blocked_by, against)``.
    ``outcome`` is ``unverified`` if ``against-1/receipt.json`` fails integrity verification,
    ``None`` if ``gates.json`` is missing or invalid, ``blocked`` if any check blocked or any
    non-skipped check report is missing/unreadable/not explicitly passing, else ``passed``."""
    receipt = report / "against-1" / "receipt.json"
    against = verified(report / "against-1") if receipt.is_file() else None
    if against is not None and not against["ok"]:
        return ("unverified", None, against)
    gates = convert_gates(report)
    if gates is None:
        return (None, None, against)
    blocked_by = _convert_blocked(report, gates, job=job)
    return ("blocked" if blocked_by else "passed", blocked_by, against)


def _epoch(stamp: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(stamp)).timestamp()
    except (TypeError, ValueError):
        return None


def _convert_where(job: dict[str, Any]) -> dict[str, Any]:
    """Where a conversion is, from its last progress row and the files its checks write:
    ``plan`` (:func:`_convert_plan`), ``stage``, ``stage_index``, ``stages``, ``step``, ``steps``,
    ``tokens`` and ``stage_tokens`` (the stage's), ``tokens_per_second``, ``memory_gib``,
    ``stage_eta_seconds``, ``run_eta_seconds`` (``None`` until every later stage's speed is
    known), ``loss``, ``fraction`` (of every stage's tokens), ``fresh`` (the row was written since
    this attempt started, so a run carried on that is still loading is not shown at its old
    speed), ``checking``: ``saving`` (the model, after its last step), ``chat``,
    ``long_context`` or ``verdict`` (the check running), ``finishing``, else ``None``, and
    ``kernels`` (:func:`_kernels_here`: whether the optional fast kernels are installed in this
    Python, for the progress to say when one is not, which makes the run slower)."""
    report = Path(job["report"])
    plan = _convert_plan(job)
    rows = [row for row in _rows(report / CONVERT_PROGRESS) if isinstance(row.get("step"), int)]
    last = rows[-1] if rows else {}

    def number(key: str) -> int | float | None:
        """The last row's ``key`` where it is a number (``None`` for text or a missing one)."""
        value = last.get(key)
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    where: dict[str, Any] = {
        "plan": plan,
        "stage": last.get("stage") if isinstance(last.get("stage"), str) else None,
        "stage_index": number("stage_index"),
        "stages": number("stages") or (len(plan) or None),
        "step": number("step"),
        "steps": number("steps"),
        "tokens": number("tokens"),
        "stage_tokens": number("stage_tokens"),
        "tokens_per_second": number("tokens_per_second"),
        "memory_gib": number("memory_gib"),
        "stage_eta_seconds": number("eta_s"),
        "run_eta_seconds": number("run_eta_s"),
        "loss": number("loss"),
        "fraction": None,
        "fresh": False,
        "checking": None,
        "kernels": _kernels_here(),
    }
    started = _epoch(job.get("started_at"))
    written = number("time")
    where["fresh"] = bool(rows) and (
        started is None or (written is not None and written >= started)
    )
    names = [p["stage"] for p in plan]
    if where["stage"] in names and where["tokens"] is not None:
        at = names.index(where["stage"])
        sizes = [p["tokens"] for p in plan]
        if where["stage_tokens"]:
            sizes[at] = where["stage_tokens"]
        total = sum(sizes)
        if total > 0:
            where["fraction"] = min(1.0, max(0.0, (sum(sizes[:at]) + where["tokens"]) / total))
    args = _convert_args(tuple(job.get("command") or ()))
    if (report / "convert_manifest.json").is_file():
        skip = {
            name: bool(getattr(args, name, False))
            for name in ("skip_chat_check", "skip_niah", "skip_judge")
        }
        if not skip["skip_chat_check"] and not (report / "chat_check.json").is_file():
            where["checking"] = "chat"
        elif not skip["skip_niah"] and not (report / "niah_report.json").is_file():
            where["checking"] = "long_context"
        elif not skip["skip_judge"] and not (report / "against-1" / "receipt.json").is_file():
            where["checking"] = "verdict"
        else:
            where["checking"] = "finishing"
    elif (
        names
        and where["stage"] == names[-1]
        and where["step"] is not None
        and where["steps"] is not None
        and where["step"] >= where["steps"]
    ):
        where["checking"] = "saving"
    return where


def _summarize_convert(job: dict[str, Any], refusal_file: Path) -> dict[str, Any]:
    """:func:`summarize` for a conversion. ``outcome`` is ``passed`` (every check it ran passed) or
    ``blocked`` (``blocked_by`` names the checks that held its model back: ``chat``,
    ``long_context``, ``verdict``, each from its own record, :func:`_convert_blocked`), ``unverified``
    where its verdict's record does not verify;
    ``counts``, the verdict's on the person's own rows (``--data``). ``progress`` while it runs
    is the generic block with ``convert`` (:func:`_convert_where`) and ``fraction`` of every
    stage's tokens; ``stopped_at``, where a conversion that ended before its checks stopped
    (the same ``convert`` block, with ``phase`` its stage). ``resumable``: :func:`convert_resumable`.
    ``model``: it ended with every check reported and a model kept (:func:`kept`), which a
    blocked one is too, held back from export."""
    report = Path(job["report"])
    how = ended(job, refusal_file)
    finished = job.get("status") == "finished"
    outcome, blocked_by, against = (
        convert_outcome(report, job=job) if finished else (None, None, None)
    )
    counts = (
        against["counts"]
        if outcome in ("passed", "blocked") and against is not None and against["ok"]
        else None
    )
    progress_block = None
    if job.get("status") == "running":
        where = _convert_where(job)
        progress_block = {
            "step": where["step"],
            "total_steps": where["steps"],
            "fraction": None
            if where["checking"] in ("chat", "long_context", "verdict", "finishing")
            else where["fraction"],
            "loss": where["loss"],
            "eta_seconds": where["run_eta_seconds"] if where["fresh"] else None,
            "phase": None,
            "download": None,
            "convert": where,
        }
    position = None
    if how in ("failed", "paused", "cancelled", "lost"):
        where = _convert_where(job)
        position = {
            "phase": where["checking"] or where["stage"],
            "step": where["step"],
            "total_steps": where["steps"],
            "convert": where,
        }
    return {
        **job,
        "outcome": outcome,
        "ended": how,
        "counts": counts,
        "progress": progress_block,
        "resumable": convert_resumable(job),
        "resume_step": None,
        "stopped_at": position,
        "model": how == "completed" and kept(job) is not None,
        "model_adapter": False,
        "has_diff": _has_diff_file(report),
        "blocked_by": blocked_by,
    }
