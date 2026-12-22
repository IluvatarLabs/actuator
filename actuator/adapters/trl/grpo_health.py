"""Pure-stdlib live health monitor and turn-mismatch classifier for harness GRPO runs.

Tracks both sliding-window and cumulative diagnostics across six failure modes:

1. Batch starvation (``groups_per_step < 4``).
2. High rollout truncation rate (``> 0.20``).
3. Zero correctness spread across valid episodes, split into ``all_pass``,
   ``all_fail``, and ``equal_partial`` rates (alerting when combined ``> 0.45``).
4. Context compaction and multi-turn prompt token drift broken down into
   ``template_mismatch``, ``retoken_mismatch``, and ``others_mismatch``.
5. Verifier/infrastructure error rate (timeouts or crashes are never silently
   folded into ``0.0`` correctness).
6. Guard proxy tool-call block rate.

Zero ``torch`` or third-party dependencies at import time.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from actuator.harness.contracts import RolloutResult

__all__ = [
    "GrpoHealthMonitor",
    "GrpoHealthThresholds",
    "MismatchKind",
    "classify_turn_mismatch",
]

MismatchKind = Literal[
    "none",
    "template_mismatch",
    "retoken_mismatch",
    "others_mismatch",
]

_MISMATCH_KINDS: tuple[str, ...] = (
    "template_mismatch",
    "retoken_mismatch",
    "others_mismatch",
)


def _common_prefix_len(left: Sequence[int], right: Sequence[int]) -> int:
    limit = min(len(left), len(right))
    idx = 0
    while idx < limit and left[idx] == right[idx]:
        idx += 1
    return idx


def _common_suffix_len(left: Sequence[int], right: Sequence[int], prefix: int) -> int:
    max_suffix = min(len(left), len(right)) - prefix
    idx = 0
    while idx < max_suffix and left[len(left) - 1 - idx] == right[len(right) - 1 - idx]:
        idx += 1
    return idx


def _contains_subsequence(haystack: Sequence[int], needle: Sequence[int], start: int = 0) -> bool:
    n_len = len(needle)
    if n_len == 0:
        return True
    limit = len(haystack) - n_len
    if limit < start:
        return False
    first = needle[0]
    for pos in range(start, limit + 1):
        if haystack[pos] == first and tuple(haystack[pos : pos + n_len]) == tuple(needle):
            return True
    return False


def classify_turn_mismatch(
    expected_prompt_ids: Sequence[int],
    observed_prompt_ids: Sequence[int],
    *,
    compacted: bool = False,
    max_retoken_tokens: int = 4,
) -> MismatchKind:
    """Classify multi-turn token drift between expected prefix and observed prompt tokens.

    Parameters
    ----------
    expected_prompt_ids:
        Token IDs expected at the start of the turn prompt (typically the prior turn's
        ``prompt_ids + output_ids`` or a reference chat-template rendering).
    observed_prompt_ids:
        Actual token IDs observed by the inference engine for the turn.
    compacted:
        True when the harness reported context compaction for this turn.
    max_retoken_tokens:
        Maximum mismatched token span attributed to a single-boundary BPE merge/split.
    """
    exp = tuple(int(tok) for tok in expected_prompt_ids)
    obs = tuple(int(tok) for tok in observed_prompt_ids)
    n_exp = len(exp)
    n_obs = len(obs)

    matched = _common_prefix_len(exp, obs)
    drift = n_exp - matched
    if drift == 0:
        return "none"

    if compacted:
        return "template_mismatch"

    # Pure tail truncation / prefix drop: observed stopped short inside expected.
    if n_obs < n_exp and matched == n_obs:
        return "template_mismatch"

    # Single-boundary internal BPE merge/split (shared prefix + shared suffix, tiny gap).
    suffix = _common_suffix_len(exp, obs, matched)
    if suffix > 0:
        exp_mid = n_exp - matched - suffix
        obs_mid = n_obs - matched - suffix
        if (
            (matched > 0 or suffix >= max(4, n_exp // 2))
            and 0 <= exp_mid <= max_retoken_tokens
            and 0 <= obs_mid <= max_retoken_tokens
            and (exp_mid > 0 or obs_mid > 0)
        ):
            return "retoken_mismatch"
        # Large contiguous block removed (e.g. stripped thinking block or rewritten header)
        # while substantial suffix still aligns.
        if suffix >= max(4, min(n_exp, n_obs) // 3):
            return "template_mismatch"

    # Tail-boundary BPE wobble when the next turn appended tokens across the end of expected.
    tail_cap = min(max_retoken_tokens, max(1, n_exp // 4))
    if matched > 0 and drift <= tail_cap and n_obs > matched:
        return "retoken_mismatch"

    # Prefix drop / middle block deletion (e.g. reasoning stripped between turns while a new
    # tool observation was appended at the end): a meaningful tail of expected still appears
    # later in observed.
    anchor_len = min(4, drift)
    if anchor_len >= 3 and _contains_subsequence(obs, exp[n_exp - anchor_len :], start=matched):
        return "template_mismatch"

    # Front-prefix drop / sliding-window trim: observed shrank and starts inside expected.
    if n_obs < n_exp:
        if matched > 0:
            return "template_mismatch"
        front_anchor = min(4, n_obs)
        if front_anchor >= 3 and _contains_subsequence(exp, obs[:front_anchor], start=1):
            return "template_mismatch"

    return "others_mismatch"


def _is_valid_rollout(result: RolloutResult) -> bool:
    return bool(result.ok and result.infra_error is None and math.isfinite(result.correctness))


@dataclass(frozen=True)
class GrpoHealthThresholds:
    """Alert thresholds for :class:`GrpoHealthMonitor`."""

    min_groups_per_step: int = 4
    max_truncation_rate: float = 0.20
    max_zero_spread_rate: float = 0.45
    max_compaction_rate: float = 0.15
    max_turn_mismatch_rate: float = 0.05
    max_verifier_error_rate: float = 0.05
    max_guard_block_rate: float = 0.10
    window_size: int = 32
    spread_eps: float = 1e-8


@dataclass(frozen=True)
class _GroupRecord:
    total_episodes: int
    valid_episodes: int
    verifier_errors: int
    truncated: int
    compacted_episodes: int
    compaction_events: int
    guard_blocked_episodes: int
    guard_blocks: int
    tool_calls: int
    transitions: int
    template_mismatch: int
    retoken_mismatch: int
    others_mismatch: int
    all_pass_zero_spread: bool
    all_fail_zero_spread: bool
    equal_partial_zero_spread: bool
    has_valid_group: bool


class GrpoHealthMonitor:
    """Tracks sliding-window and cumulative GRPO training health across all six failure modes."""

    def __init__(self, thresholds: GrpoHealthThresholds | None = None) -> None:
        self.thresholds = thresholds or GrpoHealthThresholds()
        if self.thresholds.window_size < 1:
            raise ValueError("window_size must be >= 1")
        self._window_groups: deque[_GroupRecord] = deque(maxlen=self.thresholds.window_size)
        self._window_steps: deque[int] = deque(maxlen=self.thresholds.window_size)

        # Cumulative counters
        self._total_steps = 0
        self._total_groups_in_steps = 0
        self._total_groups = 0
        self._valid_groups = 0
        self._total_episodes = 0
        self._valid_episodes = 0
        self._verifier_errors = 0
        self._truncated = 0
        self._compacted_episodes = 0
        self._compaction_events = 0
        self._guard_blocked_episodes = 0
        self._guard_blocks = 0
        self._tool_calls = 0
        self._transitions = 0
        self._mismatch_counts: dict[str, int] = {k: 0 for k in _MISMATCH_KINDS}
        self._all_pass_zero_spread = 0
        self._all_fail_zero_spread = 0
        self._equal_partial_zero_spread = 0

    def record_group(
        self,
        group_results: Sequence[RolloutResult],
        *,
        truncated_count: int = 0,
        turn_mismatches: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Record one completed rollout group and return its per-group health snapshot."""
        if truncated_count < 0:
            raise ValueError(f"truncated_count must be >= 0, got {truncated_count}")

        total_eps = len(group_results)
        valid_scores: list[float] = []
        verifier_errors = 0
        compacted_eps = 0
        compaction_events = 0
        guard_blocked_eps = 0
        guard_blocks = 0
        tool_calls = 0
        transitions = 0
        mismatch = {k: 0 for k in _MISMATCH_KINDS}

        for res in group_results:
            if _is_valid_rollout(res):
                valid_scores.append(float(res.correctness))
            else:
                verifier_errors += 1

            ep_compactions = max(
                int(res.compaction_count),
                sum(1 for t in res.turns if t.compacted),
            )
            if ep_compactions > 0:
                compacted_eps += 1
                compaction_events += ep_compactions

            ep_guard_blocks = max(
                int(res.guard_blocks),
                sum(1 for t in res.turns if t.guard_blocked),
            )
            if ep_guard_blocks > 0:
                guard_blocked_eps += 1
                guard_blocks += ep_guard_blocks

            tool_calls += max(
                int(res.n_tool_calls),
                sum(len(t.tool_calls) for t in res.turns),
            )

            if turn_mismatches is None:
                inferred_mismatches = 0
                ep_transitions = 0
                prev_prompt: tuple[int, ...] = ()
                prev_output: tuple[int, ...] = ()
                for turn in res.turns:
                    if prev_prompt and turn.prompt_ids:
                        ep_transitions += 1
                        kind = classify_turn_mismatch(
                            prev_prompt + prev_output,
                            turn.prompt_ids,
                            compacted=turn.compacted,
                        )
                        if kind != "none":
                            mismatch[kind] += 1
                            inferred_mismatches += 1
                    if turn.prompt_ids:
                        prev_prompt = turn.prompt_ids
                        prev_output = turn.output_ids
                reported_mm = max(0, int(res.turn_mismatch))
                if reported_mm > inferred_mismatches:
                    remainder = reported_mm - inferred_mismatches
                    bucket = "template_mismatch" if ep_compactions > 0 else "others_mismatch"
                    mismatch[bucket] += remainder
                    ep_transitions = max(ep_transitions, reported_mm)
                transitions += max(ep_transitions, max(0, len(res.turns) - 1))

        if turn_mismatches is not None:
            explicit_total = 0
            for key, count in turn_mismatches.items():
                if key in mismatch:
                    val = max(0, int(count))
                    mismatch[key] += val
                    explicit_total += val
            base_transitions = sum(max(0, len(r.turns) - 1) for r in group_results)
            transitions = max(base_transitions, explicit_total, total_eps if explicit_total else 0)

        has_valid_group = len(valid_scores) > 0
        all_pass = False
        all_fail = False
        equal_partial = False
        if has_valid_group:
            lo = min(valid_scores)
            hi = max(valid_scores)
            if (hi - lo) <= self.thresholds.spread_eps:
                if lo >= 1.0 - self.thresholds.spread_eps:
                    all_pass = True
                elif hi <= self.thresholds.spread_eps:
                    all_fail = True
                else:
                    equal_partial = True

        clamped_trunc = min(truncated_count, total_eps) if total_eps > 0 else truncated_count
        rec = _GroupRecord(
            total_episodes=total_eps,
            valid_episodes=len(valid_scores),
            verifier_errors=verifier_errors,
            truncated=clamped_trunc,
            compacted_episodes=compacted_eps,
            compaction_events=compaction_events,
            guard_blocked_episodes=guard_blocked_eps,
            guard_blocks=guard_blocks,
            tool_calls=tool_calls,
            transitions=transitions,
            template_mismatch=mismatch["template_mismatch"],
            retoken_mismatch=mismatch["retoken_mismatch"],
            others_mismatch=mismatch["others_mismatch"],
            all_pass_zero_spread=all_pass,
            all_fail_zero_spread=all_fail,
            equal_partial_zero_spread=equal_partial,
            has_valid_group=has_valid_group,
        )
        self._window_groups.append(rec)

        self._total_groups += 1
        if has_valid_group:
            self._valid_groups += 1
        self._total_episodes += rec.total_episodes
        self._valid_episodes += rec.valid_episodes
        self._verifier_errors += rec.verifier_errors
        self._truncated += rec.truncated
        self._compacted_episodes += rec.compacted_episodes
        self._compaction_events += rec.compaction_events
        self._guard_blocked_episodes += rec.guard_blocked_episodes
        self._guard_blocks += rec.guard_blocks
        self._tool_calls += rec.tool_calls
        self._transitions += rec.transitions
        self._mismatch_counts["template_mismatch"] += rec.template_mismatch
        self._mismatch_counts["retoken_mismatch"] += rec.retoken_mismatch
        self._mismatch_counts["others_mismatch"] += rec.others_mismatch
        if all_pass:
            self._all_pass_zero_spread += 1
        if all_fail:
            self._all_fail_zero_spread += 1
        if equal_partial:
            self._equal_partial_zero_spread += 1

        return {
            "total_episodes": rec.total_episodes,
            "valid_episodes": rec.valid_episodes,
            "verifier_errors": rec.verifier_errors,
            "truncated": rec.truncated,
            "compacted_episodes": rec.compacted_episodes,
            "guard_blocked_episodes": rec.guard_blocked_episodes,
            "all_pass_zero_spread": rec.all_pass_zero_spread,
            "all_fail_zero_spread": rec.all_fail_zero_spread,
            "equal_partial_zero_spread": rec.equal_partial_zero_spread,
            "turn_mismatches": dict(mismatch),
        }

    def record_step(self, groups_in_step: int) -> None:
        """Record how many rollout groups contributed to one optimizer step."""
        count = max(0, int(groups_in_step))
        self._window_steps.append(count)
        self._total_steps += 1
        self._total_groups_in_steps += count

    def _window_metrics(self) -> dict[str, Any]:
        recs = list(self._window_groups)
        steps = list(self._window_steps)
        n_groups = len(recs)
        valid_groups = sum(1 for r in recs if r.has_valid_group)
        total_eps = sum(r.total_episodes for r in recs)
        verifier_errs = sum(r.verifier_errors for r in recs)
        truncated = sum(r.truncated for r in recs)
        compacted_eps = sum(r.compacted_episodes for r in recs)
        guard_blocked_eps = sum(r.guard_blocked_episodes for r in recs)
        guard_blocks = sum(r.guard_blocks for r in recs)
        tool_calls = sum(r.tool_calls for r in recs)
        transitions = sum(r.transitions for r in recs)

        mm_template = sum(r.template_mismatch for r in recs)
        mm_retoken = sum(r.retoken_mismatch for r in recs)
        mm_others = sum(r.others_mismatch for r in recs)
        mm_total = mm_template + mm_retoken + mm_others

        all_pass = sum(1 for r in recs if r.all_pass_zero_spread)
        all_fail = sum(1 for r in recs if r.all_fail_zero_spread)
        equal_partial = sum(1 for r in recs if r.equal_partial_zero_spread)

        all_pass_rate = (all_pass / valid_groups) if valid_groups else 0.0
        all_fail_rate = (all_fail / valid_groups) if valid_groups else 0.0
        equal_partial_rate = (equal_partial / valid_groups) if valid_groups else 0.0
        zero_spread_rate = all_pass_rate + all_fail_rate + equal_partial_rate

        groups_per_step = (sum(steps) / len(steps)) if steps else None
        trunc_rate = (truncated / total_eps) if total_eps else 0.0
        compaction_rate = (compacted_eps / total_eps) if total_eps else 0.0
        verifier_err_rate = (verifier_errs / total_eps) if total_eps else 0.0
        guard_block_rate = (guard_blocked_eps / total_eps) if total_eps else 0.0
        call_denom = tool_calls + guard_blocks
        guard_call_rate = (guard_blocks / call_denom) if call_denom else 0.0
        mm_denom = max(transitions, total_eps) if mm_total else transitions
        turn_mismatch_rate = (mm_total / mm_denom) if mm_denom else 0.0

        return {
            "steps": len(steps),
            "groups": n_groups,
            "valid_groups": valid_groups,
            "episodes": total_eps,
            "groups_per_step": groups_per_step,
            "truncation_rate": trunc_rate,
            "all_pass_zero_spread_rate": all_pass_rate,
            "all_fail_zero_spread_rate": all_fail_rate,
            "equal_partial_zero_spread_rate": equal_partial_rate,
            "zero_spread_rate": zero_spread_rate,
            "compaction_rate": compaction_rate,
            "turn_mismatch_rate": turn_mismatch_rate,
            "turn_mismatch_breakdown": {
                "template_mismatch": mm_template,
                "retoken_mismatch": mm_retoken,
                "others_mismatch": mm_others,
            },
            "verifier_error_rate": verifier_err_rate,
            "guard_block_rate": guard_block_rate,
            "guard_block_call_rate": guard_call_rate,
        }

    def _cumulative_metrics(self) -> dict[str, Any]:
        vg = self._valid_groups
        te = self._total_episodes
        all_pass_rate = (self._all_pass_zero_spread / vg) if vg else 0.0
        all_fail_rate = (self._all_fail_zero_spread / vg) if vg else 0.0
        equal_partial_rate = (self._equal_partial_zero_spread / vg) if vg else 0.0
        zero_spread_rate = all_pass_rate + all_fail_rate + equal_partial_rate

        mm_total = sum(self._mismatch_counts.values())
        mm_denom = max(self._transitions, te) if mm_total else self._transitions
        call_denom = self._tool_calls + self._guard_blocks

        return {
            "steps": self._total_steps,
            "groups": self._total_groups,
            "valid_groups": vg,
            "episodes": te,
            "valid_episodes": self._valid_episodes,
            "groups_per_step": (
                self._total_groups_in_steps / self._total_steps if self._total_steps else None
            ),
            "truncation_rate": (self._truncated / te) if te else 0.0,
            "all_pass_zero_spread_rate": all_pass_rate,
            "all_fail_zero_spread_rate": all_fail_rate,
            "equal_partial_zero_spread_rate": equal_partial_rate,
            "zero_spread_rate": zero_spread_rate,
            "compaction_rate": (self._compacted_episodes / te) if te else 0.0,
            "compaction_events_total": self._compaction_events,
            "turn_mismatch_rate": (mm_total / mm_denom) if mm_denom else 0.0,
            "turn_mismatch_breakdown": dict(self._mismatch_counts),
            "verifier_error_rate": (self._verifier_errors / te) if te else 0.0,
            "verifier_errors_total": self._verifier_errors,
            "guard_block_rate": (self._guard_blocked_episodes / te) if te else 0.0,
            "guard_blocks_total": self._guard_blocks,
            "guard_block_call_rate": (self._guard_blocks / call_denom) if call_denom else 0.0,
        }

    def alerts(self) -> list[dict[str, Any]]:
        """Evaluate active health alerts over the current sliding window."""
        w = self._window_metrics()
        th = self.thresholds
        active: list[dict[str, Any]] = []

        # 1. Batch starvation
        gps = w["groups_per_step"]
        if gps is not None and gps < th.min_groups_per_step:
            active.append(
                {
                    "code": "batch_starvation",
                    "severity": "critical" if gps < 2 else "warning",
                    "metric": "groups_per_step",
                    "value": round(gps, 4),
                    "threshold": th.min_groups_per_step,
                    "message": (
                        f"Batch starvation: averaging {gps:.2f} groups/step "
                        f"(minimum {th.min_groups_per_step}). Increase rollout concurrency "
                        f"or check for slow/stalled sandbox tasks."
                    ),
                }
            )

        # 2. Truncation spike
        if w["episodes"] > 0 and w["truncation_rate"] > th.max_truncation_rate:
            active.append(
                {
                    "code": "high_truncation",
                    "severity": "warning",
                    "metric": "truncation_rate",
                    "value": round(w["truncation_rate"], 4),
                    "threshold": th.max_truncation_rate,
                    "message": (
                        f"High rollout truncation rate ({w['truncation_rate']:.1%} > "
                        f"{th.max_truncation_rate:.0%}). Increase max completion/context length "
                        f"or lower harness step limit."
                    ),
                }
            )

        # 3. Zero correctness spread (split all-pass / all-fail / equal-partial)
        if w["valid_groups"] > 0 and w["zero_spread_rate"] > th.max_zero_spread_rate:
            ap = w["all_pass_zero_spread_rate"]
            af = w["all_fail_zero_spread_rate"]
            ep = w["equal_partial_zero_spread_rate"]
            if af >= ap and af >= ep:
                hint = (
                    "Dominated by all-fail groups; re-run qualification or inspect harness setup."
                )
            elif ap >= af and ap >= ep:
                hint = "Dominated by all-pass groups; training set may be saturated."
            else:
                hint = "Dominated by equal-partial groups; verify reward granularity."
            active.append(
                {
                    "code": "high_zero_spread",
                    "severity": "warning",
                    "metric": "zero_spread_rate",
                    "value": round(w["zero_spread_rate"], 4),
                    "threshold": th.max_zero_spread_rate,
                    "breakdown": {
                        "all_pass_zero_spread_rate": round(ap, 4),
                        "all_fail_zero_spread_rate": round(af, 4),
                        "equal_partial_zero_spread_rate": round(ep, 4),
                    },
                    "message": (
                        f"Zero correctness spread in {w['zero_spread_rate']:.1%} of valid groups "
                        f"(all_pass={ap:.1%}, all_fail={af:.1%}, equal_partial={ep:.1%}; "
                        f"threshold {th.max_zero_spread_rate:.0%}). {hint}"
                    ),
                }
            )

        # 4. Compaction & turn mismatch spikes
        if w["episodes"] > 0 and w["compaction_rate"] > th.max_compaction_rate:
            active.append(
                {
                    "code": "high_compaction",
                    "severity": "warning",
                    "metric": "compaction_rate",
                    "value": round(w["compaction_rate"], 4),
                    "threshold": th.max_compaction_rate,
                    "message": (
                        f"Frequent context compaction ({w['compaction_rate']:.1%} of episodes > "
                        f"{th.max_compaction_rate:.0%}), which forks multi-turn credit assignment."
                    ),
                }
            )
        if w["turn_mismatch_rate"] > th.max_turn_mismatch_rate:
            mm = w["turn_mismatch_breakdown"]
            active.append(
                {
                    "code": "turn_mismatch_spike",
                    "severity": "critical" if mm["others_mismatch"] > 0 else "warning",
                    "metric": "turn_mismatch_rate",
                    "value": round(w["turn_mismatch_rate"], 4),
                    "threshold": th.max_turn_mismatch_rate,
                    "breakdown": dict(mm),
                    "message": (
                        f"Multi-turn prompt token drift rate {w['turn_mismatch_rate']:.1%} "
                        f"exceeds {th.max_turn_mismatch_rate:.0%} "
                        f"(template={mm['template_mismatch']}, "
                        f"retoken={mm['retoken_mismatch']}, "
                        f"others={mm['others_mismatch']})."
                    ),
                }
            )

        # 5. Verifier/infra errors
        if w["episodes"] > 0 and w["verifier_error_rate"] > th.max_verifier_error_rate:
            active.append(
                {
                    "code": "verifier_errors",
                    "severity": "critical" if w["verifier_error_rate"] >= 0.25 else "warning",
                    "metric": "verifier_error_rate",
                    "value": round(w["verifier_error_rate"], 4),
                    "threshold": th.max_verifier_error_rate,
                    "message": (
                        f"Verifier/infrastructure error rate is {w['verifier_error_rate']:.1%} "
                        f"(threshold {th.max_verifier_error_rate:.0%}). Failed verifiers are "
                        f"excluded rather than scored as 0.0; check container/verifier logs."
                    ),
                }
            )

        # 6. Guard blocks
        if w["episodes"] > 0 and w["guard_block_rate"] > th.max_guard_block_rate:
            active.append(
                {
                    "code": "guard_blocks",
                    "severity": "warning",
                    "metric": "guard_block_rate",
                    "value": round(w["guard_block_rate"], 4),
                    "threshold": th.max_guard_block_rate,
                    "message": (
                        f"Guard proxy blocked tool calls in {w['guard_block_rate']:.1%} of "
                        f"episodes (threshold {th.max_guard_block_rate:.0%}). Inspect trajectories "
                        f"for reward-tampering drift or overly broad rules."
                    ),
                }
            )

        return active

    def summary(self) -> dict[str, Any]:
        """Return structured sliding-window, cumulative, and alert health diagnostics."""
        window = self._window_metrics()
        cumulative = self._cumulative_metrics()
        active_alerts = self.alerts()
        return {
            "healthy": len(active_alerts) == 0,
            "groups_per_step": window["groups_per_step"],
            "truncation_rate": window["truncation_rate"],
            "all_pass_zero_spread_rate": window["all_pass_zero_spread_rate"],
            "all_fail_zero_spread_rate": window["all_fail_zero_spread_rate"],
            "equal_partial_zero_spread_rate": window["equal_partial_zero_spread_rate"],
            "zero_spread_rate": window["zero_spread_rate"],
            "compaction_rate": window["compaction_rate"],
            "turn_mismatch_rate": window["turn_mismatch_rate"],
            "turn_mismatch_breakdown": dict(window["turn_mismatch_breakdown"]),
            "verifier_error_rate": window["verifier_error_rate"],
            "guard_block_rate": window["guard_block_rate"],
            "alerts": active_alerts,
            "window": window,
            "cumulative": cumulative,
        }
