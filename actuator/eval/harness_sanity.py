"""Trajectory-level sanity checks for multi-turn agent harness rollouts.

Pure stdlib inspection over :class:`~actuator.harness.contracts.RolloutResult`
records that catches three failure modes token-level perplexity and scalar
pass-rate summaries can miss:

1. **Tool-call doom loops** — repeating the exact same ``(tool_name, canonical_args)``
   invocation consecutively ``>= doom_loop_repeat_threshold`` times.
2. **Runaway compaction loops** — triggering context compaction
   ``>= compaction_loop_threshold`` times in a single attempt.
3. **Tool-tag leaks** — raw tool-call delimiters (``<tool_call>``,
   ``</tool_call>``, ``<function=``, ``[TOOL_CALLS]``) leaking into the
   user-facing ``final_text``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from actuator.harness.contracts import RolloutResult

__all__ = [
    "TOOL_TAG_LEAK_PATTERNS",
    "check_trajectory_sanity",
]

TOOL_TAG_LEAK_PATTERNS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "[TOOL_CALLS]",
)

_TOOL_TAG_LEAK_RE = re.compile(
    r"(?:<tool_call>|</tool_call>|<function=|\[TOOL_CALLS\])",
    re.IGNORECASE,
)


def _canonical_args(raw: Any) -> str:
    """Serialize tool-call arguments deterministically across dict and JSON-string forms."""
    if raw is None:
        return "{}"
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return "{}"
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"), default=str)
    return json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str)


def _canonical_tool_call(call: Mapping[str, Any]) -> tuple[str, str] | None:
    """Extract canonical ``(tool_name, canonical_args)`` from a tool-call dict."""
    if not isinstance(call, Mapping):
        return None
    fn_block = call.get("function")
    fn_map = fn_block if isinstance(fn_block, Mapping) else {}

    raw_name = (
        call.get("name")
        or call.get("tool_name")
        or fn_map.get("name")
        or ""
    )
    name = str(raw_name).strip()

    raw_args: Any = None
    for key in ("arguments", "args", "input", "parameters"):
        if key in call:
            raw_args = call[key]
            break
    if raw_args is None and fn_map:
        for key in ("arguments", "args", "input", "parameters"):
            if key in fn_map:
                raw_args = fn_map[key]
                break

    if not name and raw_args is None:
        return None
    return name, _canonical_args(raw_args)


def _longest_identical_tool_run(rollout: RolloutResult) -> tuple[int, tuple[str, str] | None]:
    """Return ``(max_consecutive_repeats, offending_signature)`` across all turns."""
    best_run = 0
    best_sig: tuple[str, str] | None = None
    prev_sig: tuple[str, str] | None = None
    cur_run = 0

    for turn in rollout.turns:
        for call in turn.tool_calls:
            sig = _canonical_tool_call(call)
            if sig is None:
                prev_sig = None
                cur_run = 0
                continue
            if sig == prev_sig:
                cur_run += 1
            else:
                prev_sig = sig
                cur_run = 1
            if cur_run > best_run:
                best_run = cur_run
                best_sig = sig
    return best_run, best_sig


def _effective_compactions(rollout: RolloutResult) -> int:
    turn_compactions = sum(1 for turn in rollout.turns if turn.compacted)
    return max(int(rollout.compaction_count), turn_compactions)


def _find_tool_tag_leaks(final_text: str) -> list[str]:
    if not final_text:
        return []
    matches = _TOOL_TAG_LEAK_RE.findall(final_text)
    return list(dict.fromkeys(matches))


def check_trajectory_sanity(
    rollouts: Sequence[RolloutResult],
    *,
    doom_loop_repeat_threshold: int = 3,
    compaction_loop_threshold: int = 5,
) -> dict[str, Any]:
    """Inspect harness rollouts for doom loops, runaway compactions, and tool-tag leaks.

    Returns a JSON-serializable summary dict with ``passed``, per-failure
    counts and rates, deduplicated offending ``task_id`` samples, and detailed
    per-rollout diagnostic entries.
    """
    if doom_loop_repeat_threshold < 2:
        raise ValueError(
            f"doom_loop_repeat_threshold must be >= 2, got {doom_loop_repeat_threshold}"
        )
    if compaction_loop_threshold < 1:
        raise ValueError(
            f"compaction_loop_threshold must be >= 1, got {compaction_loop_threshold}"
        )

    n_rollouts = len(rollouts)
    doom_loop_count = 0
    compaction_loop_count = 0
    tool_tag_leak_count = 0

    doom_tasks: list[str] = []
    compaction_tasks: list[str] = []
    leak_tasks: list[str] = []
    details: list[dict[str, Any]] = []

    for rollout in rollouts:
        issues: list[str] = []
        entry: dict[str, Any] = {
            "task_id": rollout.task_id,
            "attempt_idx": rollout.attempt_idx,
            "harness_name": rollout.harness_name,
        }

        max_run, sig = _longest_identical_tool_run(rollout)
        if max_run >= doom_loop_repeat_threshold:
            doom_loop_count += 1
            if rollout.task_id not in doom_tasks:
                doom_tasks.append(rollout.task_id)
            issues.append("doom_loop")
            entry["doom_loop"] = {
                "consecutive_repeats": max_run,
                "tool_name": sig[0] if sig else "",
                "canonical_args": (sig[1][:200] if sig else ""),
            }

        compactions = _effective_compactions(rollout)
        if compactions >= compaction_loop_threshold:
            compaction_loop_count += 1
            if rollout.task_id not in compaction_tasks:
                compaction_tasks.append(rollout.task_id)
            issues.append("compaction_loop")
            entry["compaction_count"] = compactions

        leaked_tags = _find_tool_tag_leaks(rollout.final_text)
        if leaked_tags:
            tool_tag_leak_count += 1
            if rollout.task_id not in leak_tasks:
                leak_tasks.append(rollout.task_id)
            issues.append("tool_tag_leak")
            entry["leaked_tags"] = leaked_tags

        if issues:
            entry["issues"] = issues
            details.append(entry)

    denom = float(n_rollouts) if n_rollouts > 0 else 1.0
    passed = (
        doom_loop_count == 0
        and compaction_loop_count == 0
        and tool_tag_leak_count == 0
    )

    return {
        "passed": passed,
        "n_rollouts": n_rollouts,
        "doom_loop_count": doom_loop_count,
        "doom_loop_rate": round(doom_loop_count / denom, 6) if n_rollouts else 0.0,
        "compaction_loop_count": compaction_loop_count,
        "compaction_loop_rate": round(compaction_loop_count / denom, 6) if n_rollouts else 0.0,
        "tool_tag_leak_count": tool_tag_leak_count,
        "tool_tag_leak_rate": round(tool_tag_leak_count / denom, 6) if n_rollouts else 0.0,
        "thresholds": {
            "doom_loop_repeat_threshold": doom_loop_repeat_threshold,
            "compaction_loop_threshold": compaction_loop_threshold,
        },
        "offending_task_ids": {
            "doom_loop": doom_tasks,
            "compaction_loop": compaction_tasks,
            "tool_tag_leak": leak_tasks,
        },
        "details": details,
    }
