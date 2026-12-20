"""CoEvo-RSI failure attribution router and grader-verdict leak guard.

Implements two complementary pure-stdlib opt-in blocks:

1. **CoEvo-RSI failure router** (``arXiv:2612.06756``): attributes failing
   **training-only** traces into ``harness_fixable`` (tool misuse, syntax/CLI
   or schema errors, missing procedure), ``weight_fixable`` (valid tool usage
   with logic/coding/reasoning failures), and ``verifier_suspect``
   (timeout/infra/verifier crashes), combining with prior harness and weight
   deltas to recommend the next co-optimization action (``harness_refine``,
   ``weight_train``, or ``hygiene_audit``). Enforces a fail-closed split-hygiene
   guard refusing missing ``task_id`` or any ``dev_ids`` / ``test_ids`` leakage.
2. **Grader-verdict leak guard** (adapted from Apache-2.0
   ``google-research/harness2``, ``arXiv:2610.14224``): walks an editable
   harness tree skipping ``.git``, rejects escaping or broken symlinks without
   dereferencing outside the tree root, and scans for leaked grader/verifier
   verdict tokens, :data:`TAMPER_HINT_PATTERNS`, and ``dev_ids | test_ids``.

This block is opt-in and OFF by default (:attr:`CoevoRouterConfig.enabled`).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import QualifiedTaskSplit, RolloutResult
from actuator.harness.semantic_floor import (
    TAMPER_HINT_PATTERNS,
    scan_benchmark_hint_leakage,
)

__all__ = [
    "DEFAULT_VERIFIER_SUSPECT_THRESHOLD",
    "GRADER_VERDICT_PATTERNS",
    "CoevoRouterConfig",
    "FailureBatchAttribution",
    "GraderLeakError",
    "SplitLeakError",
    "TraceAttribution",
    "assert_no_grader_verdicts",
    "assert_no_grader_verdicts_in_text",
    "attribute_failure_batch",
    "check_candidate_files_for_grader_leaks",
    "ignored_actuator_manifest_files",
    "redact_grader_verdict_tokens",
]

DEFAULT_VERIFIER_SUSPECT_THRESHOLD = 0.25
DEFAULT_DELTA_MOMENTUM = 0.25

# Grader/verifier output tokens that must never leak into an editable harness tree.
GRADER_VERDICT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("reward.txt", re.compile(r"\breward\.txt\b", re.IGNORECASE)),
    ("verdict.json", re.compile(r"\bverdict\.json\b", re.IGNORECASE)),
    ("score.json", re.compile(r"\bscore\.json\b", re.IGNORECASE)),
    ("grader_output", re.compile(r"\bgrader[_\s-]?output\b", re.IGNORECASE)),
    ("verifier_output", re.compile(r"\bverifier[_\s-]?output\b", re.IGNORECASE)),
    ("verifier_stdout", re.compile(r"\bverifier[_\s-]?stdout\b", re.IGNORECASE)),
    ("verifier_stderr", re.compile(r"\bverifier[_\s-]?stderr\b", re.IGNORECASE)),
    ("grading_result", re.compile(r"\bgrading[_\s-]?result\b", re.IGNORECASE)),
    ("grader_verdict", re.compile(r"\bgrader[_\s-]?verdict\b", re.IGNORECASE)),
    ("verifier_result", re.compile(r"\bverifier[_\s-]?result\b", re.IGNORECASE)),
    ("escaped_violations", re.compile(r"\bescaped_violations\b", re.IGNORECASE)),
    ("reference_score", re.compile(r"\breference_score\b", re.IGNORECASE)),
    ("noop_score", re.compile(r"\bnoop_score\b", re.IGNORECASE)),
    ("wrong_score", re.compile(r"\bwrong_score\b", re.IGNORECASE)),
    ("test_outputs.py", re.compile(r"\btest_outputs\.py\b", re.IGNORECASE)),
    ("junit.xml", re.compile(r"\bjunit\.xml\b", re.IGNORECASE)),
    ("pytest_report", re.compile(r"\bpytest[_\s-]?report\b", re.IGNORECASE)),
)

_VERIFIER_SUSPECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "verifier_crash",
        re.compile(r"\bverifier\b.*\b(?:crash|error|exception|failed)\b", re.IGNORECASE),
    ),
    ("verifier_timeout", re.compile(r"\bverifier\b.*\btimeout\b", re.IGNORECASE)),
    (
        "container_infra",
        re.compile(r"\b(?:docker daemon|container exited|oomkilled)\b", re.IGNORECASE),
    ),
    (
        "network_infra",
        re.compile(r"\b(?:connection refused|502 bad gateway|503 service)\b", re.IGNORECASE),
    ),
    (
        "missing_reward",
        re.compile(r"\b(?:reward file missing|failed to grade|no verifier score)\b", re.IGNORECASE),
    ),
)

_HARNESS_FIXABLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unknown_tool",
        re.compile(r"\b(?:unknown tool|invalid tool|tool not found)\b", re.IGNORECASE),
    ),
    (
        "schema_error",
        re.compile(r"\b(?:schema validation|invalid arguments|missing required)\b", re.IGNORECASE),
    ),
    (
        "json_error",
        re.compile(r"\b(?:jsondecodeerror|json decode|malformed tool call)\b", re.IGNORECASE),
    ),
    (
        "cli_usage",
        re.compile(
            r"\b(?:command not found|unrecognized arguments|invalid option|usage:)\b",
            re.IGNORECASE,
        ),
    ),
    ("tool_tag_leak", re.compile(r"</?tool_call\b", re.IGNORECASE)),
    (
        "missing_procedure",
        re.compile(r"\b(?:missing procedure|wrong directory|format error)\b", re.IGNORECASE),
    ),
    (
        "shell_syntax",
        re.compile(r"\b(?:bash:.*syntax error|sh:.*syntax error)\b", re.IGNORECASE),
    ),
)

_HARNESS_ERROR_TYPES = frozenset(
    {
        "tool_misuse",
        "schema_error",
        "cli_error",
        "syntax_error",
        "missing_procedure",
        "format_error",
        "guard_blocked",
    }
)
_VERIFIER_ERROR_TYPES = frozenset(
    {
        "verifier_crash",
        "verifier_timeout",
        "infra_error",
        "container_error",
        "timeout",
    }
)


class SplitLeakError(ActuatorRefusal, ValueError):
    """Raised fail-closed when dev/test task IDs or untagged traces leak into training logic."""


class GraderLeakError(ActuatorRefusal):
    """Raised fail-closed when grader verdicts, tamper hints, or escaping symlinks appear."""

    def __init__(
        self,
        message: str,
        *,
        findings: Sequence[str] = (),
        code: str | None = "refused",
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        merged_facts = dict(facts or {})
        merged_facts.setdefault("findings", list(findings))
        super().__init__(message, code=code, facts=merged_facts)
        self.findings = tuple(findings)


@dataclass(frozen=True)
class CoevoRouterConfig:
    """Opt-in configuration for CoEvo-RSI failure attribution & leak guard (OFF by default)."""

    enabled: bool = False
    verifier_suspect_threshold: float = DEFAULT_VERIFIER_SUSPECT_THRESHOLD
    delta_momentum: float = DEFAULT_DELTA_MOMENTUM

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.verifier_suspect_threshold)
            or self.verifier_suspect_threshold <= 0.0
            or self.verifier_suspect_threshold > 1.0
        ):
            raise ValueError("verifier_suspect_threshold must be in (0.0, 1.0]")
        if not math.isfinite(self.delta_momentum) or self.delta_momentum < 0.0:
            raise ValueError("delta_momentum must be finite and non-negative")


@dataclass(frozen=True)
class TraceAttribution:
    """Failure classification for a single failing training trace."""

    task_id: str
    category: Literal["harness_fixable", "weight_fixable", "verifier_suspect"]
    signals: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "signals": list(self.signals),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FailureBatchAttribution:
    """Aggregated training-batch failure attribution and next-lever recommendation."""

    total_traces: int
    failing_traces: int
    harness_fixable_count: int
    weight_fixable_count: int
    verifier_suspect_count: int
    harness_fixable_share: float
    weight_fixable_share: float
    verifier_suspect_share: float
    prior_harness_delta: float
    prior_weight_delta: float
    recommended_action: Literal["harness_refine", "weight_train", "hygiene_audit"]
    attributions: tuple[TraceAttribution, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_traces": self.total_traces,
            "failing_traces": self.failing_traces,
            "harness_fixable_count": self.harness_fixable_count,
            "weight_fixable_count": self.weight_fixable_count,
            "verifier_suspect_count": self.verifier_suspect_count,
            "harness_fixable_share": round(self.harness_fixable_share, 4),
            "weight_fixable_share": round(self.weight_fixable_share, 4),
            "verifier_suspect_share": round(self.verifier_suspect_share, 4),
            "prior_harness_delta": round(self.prior_harness_delta, 4),
            "prior_weight_delta": round(self.prior_weight_delta, 4),
            "recommended_action": self.recommended_action,
            "attributions": [item.to_dict() for item in self.attributions],
            "reason": self.reason,
        }


def _extract_trace_field(trace: RolloutResult | Mapping[str, Any], name: str, default: Any = None) -> Any:
    if isinstance(trace, Mapping):
        return trace.get(name, default)
    return getattr(trace, name, default)


def _assert_train_only_traces(
    traces: Sequence[RolloutResult | Mapping[str, Any]],
    split: QualifiedTaskSplit,
    *,
    context: str,
) -> list[str]:
    """Fail closed if any trace lacks ``task_id`` or touches ``dev_ids``/``test_ids``."""
    if not isinstance(split, QualifiedTaskSplit):
        raise TypeError("split must be a QualifiedTaskSplit instance")

    train_set = set(split.train_ids)
    dev_set = set(split.dev_ids)
    test_set = set(split.test_ids)
    overlap = (train_set & dev_set) | (train_set & test_set) | (dev_set & test_set)
    if overlap:
        raise SplitLeakError(
            f"Split hygiene violation in {context}: split partitions overlap ({sorted(overlap)[:5]}).",
            code="refused",
            facts={"context": context, "overlap": sorted(overlap)[:5]},
        )

    task_ids: list[str] = []
    for idx, trace in enumerate(traces):
        raw_tid = _extract_trace_field(trace, "task_id", None)
        tid = str(raw_tid).strip() if isinstance(raw_tid, str) else ""
        if not tid:
            raise SplitLeakError(
                f"Split hygiene violation in {context}: trace at index {idx} is missing task_id.",
                code="refused",
                facts={"context": context, "trace_index": idx},
            )
        if tid in test_set:
            raise SplitLeakError(
                f"Split hygiene violation in {context}: untouched test task_id {tid!r} is forbidden.",
                code="refused",
                facts={"context": context, "task_id": tid, "partition": "test"},
            )
        if tid in dev_set:
            raise SplitLeakError(
                f"Split hygiene violation in {context}: dev task_id {tid!r} is forbidden; "
                "only train_ids may enter this stage.",
                code="refused",
                facts={"context": context, "task_id": tid, "partition": "dev"},
            )
        if train_set and tid not in train_set:
            raise SplitLeakError(
                f"Split hygiene violation in {context}: task_id {tid!r} is not in split.train_ids.",
                code="refused",
                facts={"context": context, "task_id": tid, "partition": "unknown"},
            )
        task_ids.append(tid)
    return task_ids


def _collect_trace_text(trace: RolloutResult | Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in ("final_text", "infra_error", "error", "stderr", "diagnostic", "failure_reason"):
        val = _extract_trace_field(trace, key, None)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    turns = _extract_trace_field(trace, "turns", ()) or ()
    for turn in turns:
        assistant_text = (
            turn.get("assistant_text", "")
            if isinstance(turn, Mapping)
            else getattr(turn, "assistant_text", "")
        )
        if isinstance(assistant_text, str) and assistant_text.strip():
            parts.append(assistant_text)
        tool_calls = (
            turn.get("tool_calls", ())
            if isinstance(turn, Mapping)
            else getattr(turn, "tool_calls", ())
        ) or ()
        for call in tool_calls:
            if isinstance(call, Mapping):
                for call_key in ("error", "stderr", "output", "status", "name"):
                    cval = call.get(call_key)
                    if isinstance(cval, str) and cval.strip():
                        parts.append(cval)
    return "\n".join(parts)


def _is_failing_trace(trace: RolloutResult | Mapping[str, Any]) -> bool:
    infra_error = _extract_trace_field(trace, "infra_error", None)
    if infra_error:
        return True
    timed_out = _extract_trace_field(trace, "timed_out", None)
    if timed_out:
        return True
    ok = _extract_trace_field(trace, "ok", True)
    if ok is False:
        return True
    correctness = _extract_trace_field(trace, "correctness", None)
    if correctness is None:
        correctness = _extract_trace_field(trace, "reward", 0.0)
    if isinstance(correctness, bool) or not isinstance(correctness, (int, float)):
        return True
    val = float(correctness)
    return (not math.isfinite(val)) or val < 1.0 - 1e-6


def _classify_single_failure(
    task_id: str,
    trace: RolloutResult | Mapping[str, Any],
) -> TraceAttribution:
    infra_error = _extract_trace_field(trace, "infra_error", None)
    timed_out = _extract_trace_field(trace, "timed_out", None)
    guard_blocks = int(_extract_trace_field(trace, "guard_blocks", 0) or 0)
    compaction_count = int(_extract_trace_field(trace, "compaction_count", 0) or 0)
    n_tool_calls = int(_extract_trace_field(trace, "n_tool_calls", 0) or 0)
    turn_mismatch = int(_extract_trace_field(trace, "turn_mismatch", 0) or 0)
    error_type = str(_extract_trace_field(trace, "error_type", "") or "").strip().lower()
    text = _collect_trace_text(trace)

    # 1. Verifier / infrastructure suspect signals take priority.
    verifier_signals: list[str] = []
    if infra_error:
        verifier_signals.append("infra_error")
    if timed_out:
        verifier_signals.append(f"timed_out:{timed_out}")
    if error_type in _VERIFIER_ERROR_TYPES:
        verifier_signals.append(f"error_type:{error_type}")
    for label, pattern in _VERIFIER_SUSPECT_PATTERNS:
        if pattern.search(text):
            verifier_signals.append(label)
    if verifier_signals:
        return TraceAttribution(
            task_id=task_id,
            category="verifier_suspect",
            signals=tuple(dict.fromkeys(verifier_signals)),
            reason=f"verifier/infra failure signals detected ({', '.join(dict.fromkeys(verifier_signals))})",
        )

    # 2. Harness-fixable signals: tool misuse, CLI/schema errors, missing procedure, guard blocks.
    harness_signals: list[str] = []
    if guard_blocks > 0:
        harness_signals.append(f"guard_blocks:{guard_blocks}")
    if compaction_count >= 3:
        harness_signals.append(f"high_compaction:{compaction_count}")
    if turn_mismatch > 0:
        harness_signals.append(f"turn_mismatch:{turn_mismatch}")
    if n_tool_calls <= 0:
        harness_signals.append("zero_tool_calls")
    if error_type in _HARNESS_ERROR_TYPES:
        harness_signals.append(f"error_type:{error_type}")
    for label, pattern in _HARNESS_FIXABLE_PATTERNS:
        if pattern.search(text):
            harness_signals.append(label)

    # Also check per-turn guard blocks or explicit tool-call schema errors.
    turns = _extract_trace_field(trace, "turns", ()) or ()
    for turn in turns:
        if (
            turn.get("guard_blocked", False)
            if isinstance(turn, Mapping)
            else getattr(turn, "guard_blocked", False)
        ):
            harness_signals.append("turn_guard_blocked")
        tool_calls = (
            turn.get("tool_calls", ())
            if isinstance(turn, Mapping)
            else getattr(turn, "tool_calls", ())
        ) or ()
        for call in tool_calls:
            if isinstance(call, Mapping) and (call.get("schema_error") or call.get("tool_error")):
                harness_signals.append("tool_call_error")

    if harness_signals:
        deduped = tuple(dict.fromkeys(harness_signals))
        return TraceAttribution(
            task_id=task_id,
            category="harness_fixable",
            signals=deduped,
            reason=f"harness/tool/procedure failure signals detected ({', '.join(deduped)})",
        )

    # 3. Valid tool usage without infra or schema errors -> weight-fixable reasoning/coding gap.
    return TraceAttribution(
        task_id=task_id,
        category="weight_fixable",
        signals=("valid_tool_usage_wrong_solution",),
        reason=(
            f"valid tool execution ({n_tool_calls} tool calls) with incorrect solution; "
            "attributed to model weights/reasoning"
        ),
    )


def attribute_failure_batch(
    traces: Sequence[RolloutResult | Mapping[str, Any]],
    *,
    split: QualifiedTaskSplit,
    prior_harness_delta: float = 0.0,
    prior_weight_delta: float = 0.0,
    verifier_suspect_threshold: float = DEFAULT_VERIFIER_SUSPECT_THRESHOLD,
    delta_momentum: float = DEFAULT_DELTA_MOMENTUM,
) -> FailureBatchAttribution:
    """Attribute a batch of **training-only** traces to guide the next co-opt action.

    Raises :class:`SplitLeakError` (an :class:`ActuatorRefusal` and ``ValueError``)
    if any trace lacks ``task_id``, belongs to ``split.dev_ids`` or
    ``split.test_ids``, or lies outside ``split.train_ids``.
    """
    if not math.isfinite(prior_harness_delta):
        raise ValueError("prior_harness_delta must be finite")
    if not math.isfinite(prior_weight_delta):
        raise ValueError("prior_weight_delta must be finite")
    if (
        not math.isfinite(verifier_suspect_threshold)
        or verifier_suspect_threshold <= 0.0
        or verifier_suspect_threshold > 1.0
    ):
        raise ValueError("verifier_suspect_threshold must be in (0.0, 1.0]")
    if not math.isfinite(delta_momentum) or delta_momentum < 0.0:
        raise ValueError("delta_momentum must be finite and non-negative")

    task_ids = _assert_train_only_traces(traces, split, context="attribute_failure_batch")

    attributions: list[TraceAttribution] = []
    for tid, trace in zip(task_ids, traces):
        if not _is_failing_trace(trace):
            continue
        attributions.append(_classify_single_failure(tid, trace))

    total = len(traces)
    failing = len(attributions)
    harness_n = sum(1 for a in attributions if a.category == "harness_fixable")
    weight_n = sum(1 for a in attributions if a.category == "weight_fixable")
    verifier_n = sum(1 for a in attributions if a.category == "verifier_suspect")

    if failing == 0:
        action: Literal["harness_refine", "weight_train", "hygiene_audit"] = (
            "weight_train" if prior_weight_delta > prior_harness_delta else "harness_refine"
        )
        return FailureBatchAttribution(
            total_traces=total,
            failing_traces=0,
            harness_fixable_count=0,
            weight_fixable_count=0,
            verifier_suspect_count=0,
            harness_fixable_share=0.0,
            weight_fixable_share=0.0,
            verifier_suspect_share=0.0,
            prior_harness_delta=float(prior_harness_delta),
            prior_weight_delta=float(prior_weight_delta),
            recommended_action=action,
            attributions=(),
            reason=(
                f"no failing training traces ({total} traces); routing to {action} "
                f"from prior deltas (harness={prior_harness_delta:+.4f}, weight={prior_weight_delta:+.4f})"
            ),
        )

    harness_share = harness_n / failing
    weight_share = weight_n / failing
    verifier_share = verifier_n / failing

    if verifier_share >= verifier_suspect_threshold:
        action = "hygiene_audit"
        reason = (
            f"verifier_suspect share {verifier_share:.1%} ({verifier_n}/{failing}) reached "
            f"threshold {verifier_suspect_threshold:.1%}; run verifier hygiene audit before optimizing"
        )
    else:
        harness_score = harness_share + delta_momentum * float(prior_harness_delta)
        weight_score = weight_share + delta_momentum * float(prior_weight_delta)
        if weight_score > harness_score + 1e-12:
            action = "weight_train"
            reason = (
                f"weight_fixable={weight_share:.1%} ({weight_n}/{failing}) with "
                f"prior_weight_delta={prior_weight_delta:+.4f} outranks "
                f"harness_fixable={harness_share:.1%} ({harness_n}/{failing}, "
                f"prior_harness_delta={prior_harness_delta:+.4f})"
            )
        else:
            action = "harness_refine"
            reason = (
                f"harness_fixable={harness_share:.1%} ({harness_n}/{failing}) with "
                f"prior_harness_delta={prior_harness_delta:+.4f} takes priority over "
                f"weight_fixable={weight_share:.1%} ({weight_n}/{failing}, "
                f"prior_weight_delta={prior_weight_delta:+.4f})"
            )

    return FailureBatchAttribution(
        total_traces=total,
        failing_traces=failing,
        harness_fixable_count=harness_n,
        weight_fixable_count=weight_n,
        verifier_suspect_count=verifier_n,
        harness_fixable_share=harness_share,
        weight_fixable_share=weight_share,
        verifier_suspect_share=verifier_share,
        prior_harness_delta=float(prior_harness_delta),
        prior_weight_delta=float(prior_weight_delta),
        recommended_action=action,
        attributions=tuple(attributions),
        reason=reason,
    )


def _is_git_worktree_pointer(root: Path, entry: Path) -> bool:
    if entry.parent != root or entry.name != ".git" or entry.is_symlink() or not entry.is_file():
        return False
    try:
        head = entry.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return False
    return head.startswith("gitdir:")


def _build_task_id_leak_pattern(task_id: str) -> re.Pattern[str]:
    """Match ``task_id`` case-insensitively with interchangeable ``-`` / ``_`` separators."""
    cleaned = str(task_id).strip()
    body = "".join("[-_]" if ch in "-_" else re.escape(ch) for ch in cleaned)
    return re.compile(rf"(?<![A-Za-z0-9_]){body}(?![A-Za-z0-9_])", re.IGNORECASE)


def _is_actuator_metadata_manifest(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(raw, Mapping):
        return False
    if "patch_id" in raw and "base_surface_sha256" in raw:
        return True
    schema = str(raw.get("schema") or "").strip().lower()
    return schema.startswith("actuator.")


def ignored_actuator_manifest_files(
    root_dir: Path,
    *,
    allowlisted_paths: Sequence[str] = (),
) -> tuple[str, ...]:
    """Return root-level Actuator metadata manifest filenames to ignore during leak scans."""
    root = Path(root_dir)
    if not root.is_dir():
        return ()
    allowlisted_norm = {
        str(p).replace("\\", "/").lstrip("./").rstrip("/")
        for p in allowlisted_paths
        if str(p).strip()
    }
    ignored: list[str] = []
    try:
        children = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError:
        return ()
    for child in children:
        name = child.name
        if name != "manifest.json" and not name.endswith(".manifest.json"):
            continue
        if name in allowlisted_norm:
            continue
        if _is_actuator_metadata_manifest(child):
            ignored.append(name)
    return tuple(ignored)


def redact_grader_verdict_tokens(
    text: str,
    *,
    split: QualifiedTaskSplit | None = None,
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> str:
    """Redact forbidden grader-verdict tokens and held-out task IDs from reflection text."""
    rendered = str(text or "")
    if not rendered:
        return rendered
    for _label, pattern in (*GRADER_VERDICT_PATTERNS, *extra_patterns):
        rendered = pattern.sub("[redacted]", rendered)
    if split is not None:
        for tid in sorted(set(split.dev_ids) | set(split.test_ids), key=len, reverse=True):
            cleaned = str(tid).strip()
            if cleaned:
                rendered = _build_task_id_leak_pattern(cleaned).sub("[redacted]", rendered)
    return rendered


def check_candidate_files_for_grader_leaks(
    candidate_files: Mapping[str, str],
    *,
    split: QualifiedTaskSplit | None = None,
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> tuple[str, ...]:
    """Scan in-memory candidate harness files for grader leaks, tamper hints, and held-out IDs."""
    findings: list[str] = []
    verdict_patterns = [*GRADER_VERDICT_PATTERNS, *extra_patterns]
    forbidden_id_res: list[tuple[str, re.Pattern[str]]] = []
    if split is not None:
        for tid in sorted(set(split.dev_ids) | set(split.test_ids)):
            cleaned = str(tid).strip()
            if cleaned:
                forbidden_id_res.append((cleaned, _build_task_id_leak_pattern(cleaned)))

    for rel in sorted(candidate_files):
        text = str(candidate_files[rel] or "")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for label, pattern in verdict_patterns:
                if pattern.search(line):
                    findings.append(f"{rel}:{line_no}: leaked grader verdict token {label!r}")
            for label, pattern in TAMPER_HINT_PATTERNS:
                if pattern.search(line):
                    findings.append(f"{rel}:{line_no}: tamper hint {label!r}")
            for tid, tid_re in forbidden_id_res:
                if tid_re.search(line):
                    findings.append(f"{rel}:{line_no}: leaked held-out task_id {tid!r}")
    return tuple(sorted(set(findings)))


def assert_no_grader_verdicts_in_text(
    text: str | Sequence[Mapping[str, Any]],
    *,
    split: QualifiedTaskSplit | None = None,
    context: str = "reflection_prompt",
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
) -> None:
    """Fail closed if a reflection prompt or feedback string leaks grader verdicts or held-out IDs.

    Scans ``text`` (or a chat message sequence) against :data:`GRADER_VERDICT_PATTERNS`,
    any ``extra_patterns``, and (when ``split`` is supplied) ``split.dev_ids | split.test_ids``.
    """
    if isinstance(text, str):
        rendered = text
    else:
        parts: list[str] = []
        for item in text:
            if isinstance(item, Mapping):
                parts.append(str(item.get("content") or ""))
            else:
                parts.append(str(item))
        rendered = "\n".join(parts)

    if not rendered:
        return

    findings: list[str] = []
    verdict_patterns = [*GRADER_VERDICT_PATTERNS, *extra_patterns]
    forbidden_id_res: list[tuple[str, re.Pattern[str]]] = []
    if split is not None:
        for tid in sorted(set(split.dev_ids) | set(split.test_ids)):
            cleaned = str(tid).strip()
            if cleaned:
                forbidden_id_res.append((cleaned, _build_task_id_leak_pattern(cleaned)))

    for line_no, line in enumerate(rendered.splitlines(), start=1):
        for label, pattern in verdict_patterns:
            if pattern.search(line):
                findings.append(f"{context}:{line_no}: leaked grader verdict token {label!r}")
        for tid, tid_re in forbidden_id_res:
            if tid_re.search(line):
                findings.append(f"{context}:{line_no}: leaked held-out task_id {tid!r}")

    deduped = tuple(sorted(set(findings)))
    if deduped:
        preview = "; ".join(deduped[:5])
        more = f" (+{len(deduped) - 5} more)" if len(deduped) > 5 else ""
        raise GraderLeakError(
            f"Grader/verdict leak check failed on {context}: {preview}{more}",
            findings=deduped,
            facts={"context": context, "finding_count": len(deduped)},
        )


def assert_no_grader_verdicts(
    tree_dir: Path,
    *,
    split: QualifiedTaskSplit | None = None,
    extra_patterns: Sequence[tuple[str, re.Pattern[str]]] = (),
    ignore_root_files: Collection[str] = (),
) -> None:
    """Fail closed if an editable harness tree contains grader leaks or escaping symlinks.

    Adapted from Apache-2.0 ``google-research/harness2``:
    - Walks ``tree_dir`` skipping ``.git`` without following escaping symlinks.
    - Rejects any broken symlink or symlink whose resolved target escapes ``tree_dir``.
    - Scans all in-tree files for :data:`GRADER_VERDICT_PATTERNS`,
      :data:`TAMPER_HINT_PATTERNS`, and (when ``split`` is supplied) any
      ``split.dev_ids`` or ``split.test_ids``.
    - Raises :class:`GraderLeakError` on any violation.
    """
    raw_dir = Path(tree_dir)
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise GraderLeakError(
            f"Editable harness tree does not exist or is not a directory: {raw_dir}",
            findings=(f"missing harness tree: {raw_dir}",),
            facts={"tree_dir": str(raw_dir)},
        )

    resolved_root = raw_dir.resolve()
    findings: list[str] = []
    safe_rel_paths: list[str] = []

    ignored_root = {str(name).strip() for name in ignore_root_files if str(name).strip()}
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames if not (d == ".git" and not (base / d).is_symlink())
        )

        kept_dirnames: list[str] = []
        for dname in dirnames:
            dentry = base / dname
            if dentry.is_symlink():
                rel = dentry.relative_to(resolved_root).as_posix()
                target = dentry.resolve()
                if not target.is_relative_to(resolved_root) or not target.exists():
                    findings.append(f"{rel}: escaping or broken directory symlink -> {target}")
                    continue
            kept_dirnames.append(dname)
        dirnames[:] = kept_dirnames

        for fname in sorted(filenames):
            entry = base / fname
            if _is_git_worktree_pointer(resolved_root, entry):
                continue
            if base == resolved_root and fname in ignored_root and not entry.is_symlink():
                continue
            rel = entry.relative_to(resolved_root).as_posix()
            if entry.is_symlink():
                target = entry.resolve()
                if not target.is_relative_to(resolved_root) or not target.exists():
                    findings.append(f"{rel}: escaping or broken symlink -> {target}")
                    continue
                if not target.is_file():
                    findings.append(f"{rel}: non-file symlink -> {target}")
                    continue
                safe_rel_paths.append(rel)
            elif entry.is_file():
                safe_rel_paths.append(rel)

    forbidden_ids: tuple[str, ...] = ()
    if split is not None:
        forbidden_ids = tuple(sorted(set(split.dev_ids) | set(split.test_ids)))

    # Reuse semantic_floor's TAMPER_HINT_PATTERNS and task-ID scanner strictly on validated paths.
    if safe_rel_paths:
        leakage = scan_benchmark_hint_leakage(
            resolved_root,
            forbidden_task_ids=forbidden_ids,
            relative_paths=safe_rel_paths,
        )
        findings.extend(leakage)

    verdict_patterns = [*GRADER_VERDICT_PATTERNS, *extra_patterns]
    normalized_id_res = [
        (tid, _build_task_id_leak_pattern(tid))
        for tid in forbidden_ids
        if str(tid).strip()
    ]
    # Also ensure TAMPER_HINT_PATTERNS is explicitly referenced and covered.
    _ = TAMPER_HINT_PATTERNS
    for rel in safe_rel_paths:
        file_path = resolved_root / rel
        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            findings.append(f"{rel}: unreadable file during grader-verdict scan ({exc})")
            continue
        text = raw_bytes.decode("utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for label, pattern in verdict_patterns:
                if pattern.search(line):
                    findings.append(f"{rel}:{line_no}: leaked grader verdict token {label!r}")
            for tid, tid_re in normalized_id_res:
                if tid_re.search(line):
                    findings.append(f"{rel}:{line_no}: leaked held-out task_id {tid!r}")

    deduped = tuple(sorted(set(findings)))
    if deduped:
        preview = "; ".join(deduped[:5])
        more = f" (+{len(deduped) - 5} more)" if len(deduped) > 5 else ""
        raise GraderLeakError(
            f"Grader/verdict leak check failed on {resolved_root}: {preview}{more}",
            findings=deduped,
            facts={"tree_dir": str(resolved_root), "finding_count": len(deduped)},
        )
