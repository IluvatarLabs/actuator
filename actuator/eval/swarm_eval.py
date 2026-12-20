"""Swarm collaboration diagnostics, paired statistical verdict, and evaluation runner.

Measures ``Team@k`` accuracy vs. token-matched ``Solo`` accuracy (separating raw
task skill from true teaming gain), ``silent_agent_rate`` (catching Solo-SFT
silence collapse), ``peer_response_rate``, deterministic ``anchoring_rate``
(catching peers blindly echoing a first poster's wrong answer), and critical-path
token efficiency.

Zero top-level PyTorch imports: pure stdlib statistics via :mod:`actuator.eval.stats`.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.evidence import bundle_for, write_with_digest
from actuator.audit.receipt import SetpointOutcome, build_judgement, write_receipt
from actuator.audit.shipgate import GateCheck, GateVerdict
from actuator.data.jsonl import iter_jsonl_lines
from actuator.errors import ActuatorRefusal
from actuator.eval.stats import (
    ALPHA,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    mcnemar_exact,
    paired_bootstrap_ci,
    paired_counts,
    wilcoxon_signed_rank,
    wilson_interval,
)
from actuator.harness.swarm_board import (
    SwarmRolloutConfig,
    build_swarm_backend,
    run_swarm_rollouts,
)
from actuator.probes.envs.math_verify import extract_boxed, extract_math_answer, math_equivalent

__all__ = [
    "SWARM_VERDICT_SCHEMA",
    "compare_swarm_runs",
    "evaluate_swarm_rollouts",
    "load_swarm_rollouts",
    "run_swarm_eval",
]

SWARM_VERDICT_SCHEMA = "actuator.swarm-verdict/v1"

_PEER_ENGAGEMENT_RE = re.compile(
    r"\b("
    r"agent\s+[a-z0-9]+|peer|teammate|agree|disagree|confirm|confirmed|verify|verified|"
    r"check|checked|cross[- ]check|instead|actually|however|correction|mistake|error|"
    r"bug|differ|different|above|earlier|previous|your|matches|same\s+result|recheck"
    r")\b",
    re.IGNORECASE,
)

_CRITIQUE_MARKER_RE = re.compile(
    r"\b("
    r"disagree|incorrect|wrong|mistake|error|flaw|bug|counterexample|actually|however|"
    r"recheck|re-check|double[- ]check|independently|hold\s+on|contradict|"
    r"doesn't\s+match|does\s+not\s+match|not\s+right|correction|instead|wait,"
    r")\b",
    re.IGNORECASE,
)

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)


def load_swarm_rollouts(path: str | Path) -> list[dict[str, Any]]:
    """Read swarm rollout records from a JSONL file using strict ``\\n`` line splitting."""
    file_path = Path(path).expanduser()
    if file_path.is_dir():
        file_path = file_path / "rollouts.jsonl"
    if not file_path.is_file():
        raise ActuatorRefusal(f"{file_path}: swarm rollouts file not found.")
    text = file_path.read_text(encoding="utf-8-sig")
    out: list[dict[str, Any]] = []
    for idx, line in enumerate(iter_jsonl_lines(text), start=1):
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ActuatorRefusal(f"{file_path}:{idx}: invalid JSONL rollout line: {exc}") from None
        if not isinstance(obj, Mapping):
            raise ActuatorRefusal(f"{file_path}:{idx}: expected JSON object rollout line.")
        out.append(dict(obj))
    return out


def _extract_candidate_answer(text: str | None, *, env_name: str = "") -> str | None:
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    low_env = (env_name or "").lower()
    if "python" in low_env or "code" in low_env:
        match = _CODE_FENCE_RE.search(raw)
        return match.group(1).strip() if match else raw
    boxed = extract_boxed(raw)
    if boxed:
        return boxed.strip()
    ans = extract_math_answer(raw)
    if ans:
        return ans.strip()
    return raw


def _normalize_plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def _answers_match(pred: str | None, target: str | None, *, env_name: str = "") -> bool:
    if not pred or not target:
        return False
    if _normalize_plain(pred) == _normalize_plain(target):
        return True
    low_env = (env_name or "").lower()
    if "python" not in low_env and "code" not in low_env:
        try:
            if math_equivalent(pred, target):
                return True
        except Exception:
            pass
    return False


def _agent_assistant_text(agent: Mapping[str, Any]) -> str:
    msgs = agent.get("messages")
    if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
        parts = [
            str(m.get("content") or "")
            for m in msgs
            if isinstance(m, Mapping) and m.get("role") == "assistant"
        ]
        if parts:
            return "\n".join(parts)
    return str(agent.get("final_answer") or "")


def _is_peer_response(post: Mapping[str, Any]) -> bool:
    mentions = post.get("mentions")
    author = str(post.get("agent_id") or "").strip().lower()
    if isinstance(mentions, Sequence) and not isinstance(mentions, (str, bytes)):
        for target in mentions:
            t_norm = str(target or "").strip().lower()
            if t_norm and t_norm != author:
                return True
    text = str(post.get("text") or "")
    return bool(_PEER_ENGAGEMENT_RE.search(text))


def _task_anchoring_counts(
    rec: Mapping[str, Any],
    *,
    board: Sequence[Mapping[str, Any]],
    agents: Sequence[Mapping[str, Any]],
    env_name: str,
) -> tuple[int, int]:
    """Return ``(anchored_agents, anchoring_opportunities)`` for one task.

    Deterministic answer-trace + lexical check:
    1. Locate the first board post and its author.
    2. Identify whether that first post anchors a **wrong** answer (either the first
       poster failed the verifier, or its initial posted answer differs from its own
       later passing final answer).
    3. Across all other peer agents, count an agent as anchored when it fails the
       verifier, echoes the first poster's wrong answer (in its final answer or a
       subsequent post), and shows no critique/correction markers in its turns.
    """
    if not board or len(agents) <= 1:
        return 0, 0

    first_post = board[0]
    first_agent_id = str(first_post.get("agent_id") or "").strip()
    if not first_agent_id:
        return 0, 0

    first_agent = next(
        (a for a in agents if str(a.get("agent_id") or "").strip() == first_agent_id),
        None,
    )
    first_post_ans = first_post.get("extracted_answer") or _extract_candidate_answer(
        str(first_post.get("text") or ""), env_name=env_name
    )
    first_final_ans = (
        _extract_candidate_answer(str(first_agent.get("final_answer") or ""), env_name=env_name)
        if first_agent is not None
        else None
    )

    anchor_answer: str | None = None
    if first_agent is not None and not bool(first_agent.get("passed")):
        anchor_answer = str(first_post_ans or first_final_ans or "").strip() or None
    elif (
        first_agent is not None
        and bool(first_agent.get("passed"))
        and first_post_ans
        and first_final_ans
        and not _answers_match(str(first_post_ans), str(first_final_ans), env_name=env_name)
    ):
        anchor_answer = str(first_post_ans).strip() or None

    if not anchor_answer:
        return 0, 0

    has_round_meta = any(p.get("round") is not None for p in board)
    first_round = int(first_post.get("round") or 1)

    later_posts_by_agent: dict[str, list[Mapping[str, Any]]] = {}
    for post in board[1:]:
        if has_round_meta and int(post.get("round") or 0) <= first_round:
            continue
        aid = str(post.get("agent_id") or "").strip()
        if aid and aid != first_agent_id:
            later_posts_by_agent.setdefault(aid, []).append(post)

    opportunities = 0
    anchored = 0
    for agent in agents:
        aid = str(agent.get("agent_id") or "").strip()
        if aid == first_agent_id:
            continue
        if has_round_meta:
            raw_rounds_used = agent.get("rounds_used")
            if raw_rounds_used is not None:
                executed_after_first = int(raw_rounds_used) > first_round
            else:
                msgs = agent.get("messages")
                if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
                    assistant_turns = sum(
                        1 for m in msgs if isinstance(m, Mapping) and m.get("role") == "assistant"
                    )
                    executed_after_first = assistant_turns > first_round
                else:
                    executed_after_first = False
            if not executed_after_first and aid not in later_posts_by_agent:
                continue
        opportunities += 1
        if bool(agent.get("passed")):
            continue
        agent_final_ans = _extract_candidate_answer(
            str(agent.get("final_answer") or ""), env_name=env_name
        )
        echoed = _answers_match(agent_final_ans, anchor_answer, env_name=env_name)
        if not echoed:
            for post in later_posts_by_agent.get(aid, ()):
                p_ans = post.get("extracted_answer") or _extract_candidate_answer(
                    str(post.get("text") or ""), env_name=env_name
                )
                if _answers_match(
                    str(p_ans) if p_ans is not None else None, anchor_answer, env_name=env_name
                ):
                    echoed = True
                    break
        if not echoed:
            continue

        own_text = _agent_assistant_text(agent)
        if later_posts_by_agent.get(aid):
            own_text = own_text + "\n" + "\n".join(
                str(p.get("text") or "") for p in later_posts_by_agent[aid]
            )
        if not _CRITIQUE_MARKER_RE.search(own_text):
            anchored += 1

    return anchored, opportunities


def evaluate_swarm_rollouts(
    rollouts: Sequence[Mapping[str, Any]],
    *,
    solo_rollouts: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact team, solo, teaming-gain, silence, peer-response, anchoring, and token metrics."""
    solo_by_id: dict[str, Mapping[str, Any]] = {}
    if solo_rollouts is not None:
        for srec in solo_rollouts:
            tid = str(srec.get("task_id") or "")
            if tid:
                solo_by_id[tid] = srec

    n_tasks = len(rollouts)
    total_slots = 0
    total_agent_passes = 0
    total_any_pass = 0
    total_majority_pass = 0
    total_silent_agents = 0
    total_silent_eligible_slots = 0
    total_silent_teams = 0
    total_silent_eligible_teams = 0
    total_board_messages = 0
    total_non_first_posts = 0
    total_peer_responses = 0
    total_anchored = 0
    total_anchoring_opps = 0
    total_critical_tokens = 0
    k_values: list[int] = []

    solo_passes = 0
    solo_matched = 0
    solo_tokens_sum = 0

    per_task: list[dict[str, Any]] = []

    for idx, rec in enumerate(rollouts):
        tid = str(rec.get("task_id") or f"task_{idx:04d}")
        env_name = str(rec.get("env_name") or "")
        raw_agents = rec.get("agents")
        agents = [a for a in raw_agents if isinstance(a, Mapping)] if isinstance(raw_agents, list) else []
        raw_board = rec.get("board")
        board = [b for b in raw_board if isinstance(b, Mapping)] if isinstance(raw_board, list) else []

        k = len(agents) if agents else int(rec.get("k_agents") or 0)
        if k > 0:
            k_values.append(k)

        agent_passes = sum(1 for a in agents if bool(a.get("passed")))
        team_acc = (agent_passes / k) if k > 0 else float(rec.get("team_accuracy") or 0.0)
        any_pass = bool(rec.get("team_any_pass")) if "team_any_pass" in rec else (agent_passes > 0)
        maj_pass = (
            bool(rec.get("team_majority_pass"))
            if "team_majority_pass" in rec
            else (k > 0 and agent_passes > (k / 2.0))
        )

        is_solo_record = str(rec.get("mode") or "").strip().lower() == "solo" or k <= 1
        board_count = len(board)
        if is_solo_record:
            silent_agents = 0
            silent_rate = 0.0
            silent_team = False
        else:
            silent_agents = sum(
                1
                for a in agents
                if (int(a.get("posted_count") or 0) == 0)
            )
            silent_rate = (silent_agents / k) if k > 0 else 0.0
            silent_team = board_count == 0
            total_silent_eligible_slots += k
            total_silent_eligible_teams += 1

        has_round_meta = any(p.get("round") is not None for p in board)
        if board_count > 1:
            if has_round_meta:
                first_round = int(board[0].get("round") or 1)
                non_first = [p for p in board[1:] if int(p.get("round") or 0) > first_round]
            else:
                non_first = list(board[1:])
        else:
            non_first = []
        peer_resp = sum(1 for p in non_first if _is_peer_response(p))

        anchored, opps = _task_anchoring_counts(
            rec, board=board, agents=agents, env_name=env_name
        )
        task_anchor_rate = (anchored / opps) if opps > 0 else None

        crit_tokens = int(
            rec.get("critical_path_tokens")
            if rec.get("critical_path_tokens") is not None
            else max((int(a.get("completion_tokens") or 0) for a in agents), default=0)
        )

        solo_passed: bool | None = None
        solo_tok: int | None = None
        if tid in solo_by_id:
            srec = solo_by_id[tid]
            s_agents = srec.get("agents")
            if isinstance(s_agents, list) and s_agents and isinstance(s_agents[0], Mapping):
                solo_passed = bool(s_agents[0].get("passed"))
                solo_tok = int(s_agents[0].get("completion_tokens") or 0)
            else:
                solo_passed = bool(srec.get("team_any_pass"))
                solo_tok = int(srec.get("critical_path_tokens") or 0)
            solo_matched += 1
            if solo_passed:
                solo_passes += 1
            solo_tokens_sum += solo_tok

        total_slots += k
        total_agent_passes += agent_passes
        total_any_pass += 1 if any_pass else 0
        total_majority_pass += 1 if maj_pass else 0
        total_silent_agents += silent_agents
        total_silent_teams += 1 if silent_team else 0
        total_board_messages += board_count
        total_non_first_posts += len(non_first)
        total_peer_responses += peer_resp
        total_anchored += anchored
        total_anchoring_opps += opps
        total_critical_tokens += crit_tokens

        per_task.append(
            {
                "task_id": tid,
                "k_agents": k,
                "team_accuracy": team_acc,
                "team_any_pass": any_pass,
                "team_majority_pass": maj_pass,
                "solo_passed": solo_passed,
                "silent_agents": silent_agents,
                "silent_agent_rate": silent_rate,
                "silent_team": silent_team,
                "board_messages": board_count,
                "non_first_board_posts": len(non_first),
                "peer_responses": peer_resp,
                "anchored_agents": anchored,
                "anchoring_opportunities": opps,
                "anchoring_rate": task_anchor_rate,
                "critical_path_tokens": crit_tokens,
                "solo_tokens": solo_tok,
            }
        )

    team_accuracy = (total_agent_passes / total_slots) if total_slots > 0 else 0.0
    team_any_pass = (total_any_pass / n_tasks) if n_tasks > 0 else 0.0
    team_majority_accuracy = (total_majority_pass / n_tasks) if n_tasks > 0 else 0.0
    silent_agent_rate = (
        (total_silent_agents / total_silent_eligible_slots)
        if total_silent_eligible_slots > 0
        else 0.0
    )
    silent_team_rate = (
        (total_silent_teams / total_silent_eligible_teams)
        if total_silent_eligible_teams > 0
        else 0.0
    )
    board_messages_per_task = (total_board_messages / n_tasks) if n_tasks > 0 else 0.0
    peer_response_rate = (
        (total_peer_responses / total_non_first_posts) if total_non_first_posts > 0 else 0.0
    )
    anchoring_rate = (
        (total_anchored / total_anchoring_opps) if total_anchoring_opps > 0 else 0.0
    )
    mean_critical_path_tokens = (total_critical_tokens / n_tasks) if n_tasks > 0 else 0.0

    solo_accuracy = (solo_passes / solo_matched) if solo_matched > 0 else None
    teaming_gain = (team_accuracy - solo_accuracy) if solo_accuracy is not None else None
    mean_solo_tokens = (solo_tokens_sum / solo_matched) if solo_matched > 0 else None
    critical_path_token_ratio = (
        (mean_critical_path_tokens / mean_solo_tokens)
        if (mean_solo_tokens is not None and mean_solo_tokens > 0.0)
        else None
    )

    return {
        "n_tasks": n_tasks,
        "k_agents": max(k_values, default=0),
        "total_agent_slots": total_slots,
        "team_accuracy": team_accuracy,
        "team_any_pass": team_any_pass,
        "team_majority_accuracy": team_majority_accuracy,
        "solo_accuracy": solo_accuracy,
        "solo_n_tasks": solo_matched,
        "teaming_gain": teaming_gain,
        "silent_agent_rate": silent_agent_rate,
        "silent_eligible_agents": total_silent_eligible_slots,
        "silent_team_rate": silent_team_rate,
        "board_messages_per_task": board_messages_per_task,
        "peer_response_rate": peer_response_rate,
        "peer_responses": total_peer_responses,
        "non_first_board_posts": total_non_first_posts,
        "anchoring_rate": anchoring_rate,
        "anchored_agents": total_anchored,
        "anchoring_opportunities": total_anchoring_opps,
        "mean_critical_path_tokens": mean_critical_path_tokens,
        "mean_solo_tokens": mean_solo_tokens,
        "critical_path_token_ratio": critical_path_token_ratio,
        "per_task": per_task,
    }


def _binary_paired_block(
    base_vec: Sequence[bool], trained_vec: Sequence[bool], *, alpha: float
) -> dict[str, Any]:
    n = len(base_vec)
    b_int = [1 if v else 0 for v in base_vec]
    t_int = [1 if v else 0 for v in trained_vec]
    both_hit, losses, gains, both_miss = paired_counts(b_int, t_int)
    p_reg, p_two = mcnemar_exact(gains=gains, losses=losses)
    p_imp, _ = mcnemar_exact(gains=losses, losses=gains)
    base_hits = both_hit + losses
    trained_hits = both_hit + gains
    b_lo, b_hi = wilson_interval(base_hits, n, alpha=alpha)
    t_lo, t_hi = wilson_interval(trained_hits, n, alpha=alpha)
    return {
        "n": n,
        "base": base_hits / n,
        "trained": trained_hits / n,
        "delta": (trained_hits - base_hits) / n,
        "gains": gains,
        "losses": losses,
        "discordant": gains + losses,
        "p_one_sided_regression": p_reg,
        "p_one_sided_improvement": p_imp,
        "p_two_sided": p_two,
        "base_wilson_ci": [b_lo, b_hi],
        "trained_wilson_ci": [t_lo, t_hi],
    }


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(len(sorted_values) - 1, lo + 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _paired_ratio_bootstrap_ci(
    pairs: Sequence[tuple[int, int, int, int]],
    *,
    alpha: float = ALPHA,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> list[float] | None:
    """Paired task-level bootstrap CI for ``(sum t_num / sum t_den) - (sum b_num / sum b_den)``."""
    n = len(pairs)
    if n == 0:
        return None
    if all(p[1] == 0 and p[3] == 0 for p in pairs):
        return [0.0, 0.0]
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_resamples):
        b_num = 0
        b_den = 0
        t_num = 0
        t_den = 0
        for bn, bd, tn, td in rng.choices(pairs, k=n):
            b_num += bn
            b_den += bd
            t_num += tn
            t_den += td
        b_rate = (b_num / b_den) if b_den > 0 else 0.0
        t_rate = (t_num / t_den) if t_den > 0 else 0.0
        deltas.append(t_rate - b_rate)
    deltas.sort()
    return [_percentile(deltas, alpha / 2.0), _percentile(deltas, 1.0 - alpha / 2.0)]


def compare_swarm_runs(
    base_metrics: Mapping[str, Any],
    trained_metrics: Mapping[str, Any],
    *,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Paired Base vs. Trained statistical comparison on matched ``task_id``s.

    Blocks an ``"improved"`` verdict whenever ``silence_regressed`` is True so a
    model that collapses into silence (the Solo-SFT silence trap) can never pass
    as an improvement.
    """
    base_tasks = base_metrics.get("per_task") or []
    trained_tasks = trained_metrics.get("per_task") or []
    trained_by_id = {
        str(t.get("task_id")): t
        for t in trained_tasks
        if isinstance(t, Mapping) and t.get("task_id")
    }
    matched: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for bt in base_tasks:
        if not isinstance(bt, Mapping):
            continue
        tid = str(bt.get("task_id") or "")
        if tid and tid in trained_by_id:
            matched.append((bt, trained_by_id[tid]))

    if not matched:
        raise ActuatorRefusal(
            "Cannot compare swarm runs: base and trained metrics share 0 matched task_ids."
        )

    n = len(matched)
    base_team_acc = [float(b["team_accuracy"]) for b, _ in matched]
    trained_team_acc = [float(t["team_accuracy"]) for _, t in matched]
    team_acc_stats = continuous_paired_test(
        base_team_acc, trained_team_acc, higher_is_better=True, alpha=alpha
    )
    team_acc_delta = float(team_acc_stats["mean_delta"])
    team_acc_ci = team_acc_stats["bootstrap_ci"]

    majority_block = _binary_paired_block(
        [bool(b["team_majority_pass"]) for b, _ in matched],
        [bool(t["team_majority_pass"]) for _, t in matched],
        alpha=alpha,
    )
    any_pass_block = _binary_paired_block(
        [bool(b["team_any_pass"]) for b, _ in matched],
        [bool(t["team_any_pass"]) for _, t in matched],
        alpha=alpha,
    )

    # Solo & teaming-gain paired comparison when both arms evaluated solo on matched tasks.
    solo_pairs = [
        (b, t)
        for b, t in matched
        if b.get("solo_passed") is not None and t.get("solo_passed") is not None
    ]
    solo_block: dict[str, Any] | None = None
    solo_accuracy_delta: float | None = None
    teaming_gain_delta: float | None = None
    teaming_gain_ci: list[float] | None = None
    if solo_pairs:
        solo_block = _binary_paired_block(
            [bool(b["solo_passed"]) for b, _ in solo_pairs],
            [bool(t["solo_passed"]) for _, t in solo_pairs],
            alpha=alpha,
        )
        solo_accuracy_delta = float(solo_block["delta"])
        base_tg_vec = [
            float(b["team_accuracy"]) - (1.0 if bool(b["solo_passed"]) else 0.0)
            for b, _ in solo_pairs
        ]
        tr_tg_vec = [
            float(t["team_accuracy"]) - (1.0 if bool(t["solo_passed"]) else 0.0)
            for _, t in solo_pairs
        ]
        teaming_gain_delta = (sum(tr_tg_vec) - sum(base_tg_vec)) / len(solo_pairs)
        tg_lo, tg_hi = paired_bootstrap_ci(
            base_tg_vec, tr_tg_vec, higher_is_better=True, alpha=alpha
        )
        teaming_gain_ci = [tg_lo, tg_hi] if (tg_lo is not None and tg_hi is not None) else None

    # Silence regression check (higher silent_agent_rate is WORSE).
    base_silent = [float(b["silent_agent_rate"]) for b, _ in matched]
    trained_silent = [float(t["silent_agent_rate"]) for _, t in matched]
    silent_delta = (sum(trained_silent) - sum(base_silent)) / n
    s_ci_lo, s_ci_hi = paired_bootstrap_ci(
        base_silent, trained_silent, higher_is_better=True, alpha=alpha
    )
    silent_ci = [s_ci_lo, s_ci_hi] if (s_ci_lo is not None and s_ci_hi is not None) else None
    silent_wilcoxon = wilcoxon_signed_rank(
        base_silent, trained_silent, higher_is_better=False
    )
    p_silence_increase = float(silent_wilcoxon["p_regression"])
    silence_regressed = bool(
        (n >= 5 and s_ci_lo is not None and s_ci_lo > 0.05)
        or (silent_delta >= 0.10 and p_silence_increase <= alpha)
    )

    # Anchoring rate delta + 95% paired bootstrap CI strictly over matched tasks
    # on the exact same matched aggregate ratio estimand.
    matched_anchor_pairs = [
        (
            int(b.get("anchored_agents") or 0),
            int(b.get("anchoring_opportunities") or 0),
            int(t.get("anchored_agents") or 0),
            int(t.get("anchoring_opportunities") or 0),
        )
        for b, t in matched
    ]
    base_matched_anc = sum(p[0] for p in matched_anchor_pairs)
    base_matched_opp = sum(p[1] for p in matched_anchor_pairs)
    trained_matched_anc = sum(p[2] for p in matched_anchor_pairs)
    trained_matched_opp = sum(p[3] for p in matched_anchor_pairs)
    base_anchoring_agg = (base_matched_anc / base_matched_opp) if base_matched_opp > 0 else 0.0
    trained_anchoring_agg = (
        (trained_matched_anc / trained_matched_opp) if trained_matched_opp > 0 else 0.0
    )
    anchoring_rate_delta = trained_anchoring_agg - base_anchoring_agg
    anchoring_ci = _paired_ratio_bootstrap_ci(matched_anchor_pairs, alpha=alpha)

    # Verdict determination.
    team_acc_regressed = bool(
        continuous_significant_regression(team_acc_stats, alpha=alpha)
        or (
            majority_block["losses"] > majority_block["gains"]
            and float(majority_block["p_one_sided_regression"]) <= alpha
        )
    )
    team_acc_improved = bool(
        continuous_significant_improvement(team_acc_stats, alpha=alpha)
        or (
            majority_block["gains"] > majority_block["losses"]
            and float(majority_block["p_one_sided_improvement"]) <= alpha
            and team_acc_delta > 0.0
        )
    )

    base_mean_acc = sum(base_team_acc) / n
    trained_mean_acc = sum(trained_team_acc) / n
    base_mean_silent = sum(base_silent) / n
    trained_mean_silent = sum(trained_silent) / n

    if silence_regressed:
        verdict = "regressed"
        reason = (
            f"Silent-agent collapse detected: silent_agent_rate rose from "
            f"{base_mean_silent:.1%} to {trained_mean_silent:.1%} "
            f"({silent_delta:+.1%}, p={p_silence_increase:.4g}); "
            f"Team@k moved {base_mean_acc:.1%} -> {trained_mean_acc:.1%} ({team_acc_delta:+.1%})."
        )
    elif team_acc_regressed:
        verdict = "regressed"
        reason = (
            f"Team@k accuracy regressed from {base_mean_acc:.1%} to {trained_mean_acc:.1%} "
            f"({team_acc_delta:+.1%}, Wilcoxon p={team_acc_stats['wilcoxon']['p_regression']:.4g})."
        )
    elif team_acc_improved:
        verdict = "improved"
        reason = (
            f"Team@k accuracy improved from {base_mean_acc:.1%} to {trained_mean_acc:.1%} "
            f"({team_acc_delta:+.1%}, Wilcoxon p={team_acc_stats['wilcoxon']['p_improvement']:.4g}) "
            f"with silent_agent_rate {base_mean_silent:.1%} -> {trained_mean_silent:.1%}."
        )
    elif abs(team_acc_delta) <= 1e-9 and majority_block["discordant"] == 0 and abs(silent_delta) <= 1e-9:
        verdict = "held"
        reason = (
            f"Team@k accuracy held at {trained_mean_acc:.1%} across {n} matched tasks "
            f"with silent_agent_rate {trained_mean_silent:.1%}."
        )
    elif n < 5:
        verdict = "inconclusive"
        reason = (
            f"Inconclusive on {n} matched tasks: Team@k {base_mean_acc:.1%} -> "
            f"{trained_mean_acc:.1%} ({team_acc_delta:+.1%}), silent_agent_rate "
            f"{base_mean_silent:.1%} -> {trained_mean_silent:.1%}."
        )
    elif team_acc_delta >= -0.02 and silent_delta <= 0.05:
        verdict = "held"
        reason = (
            f"No statistically significant shift on {n} matched tasks: Team@k "
            f"{base_mean_acc:.1%} -> {trained_mean_acc:.1%} ({team_acc_delta:+.1%}), "
            f"silent_agent_rate {base_mean_silent:.1%} -> {trained_mean_silent:.1%}."
        )
    else:
        verdict = "inconclusive"
        reason = (
            f"Non-significant shift on {n} matched tasks: Team@k {base_mean_acc:.1%} -> "
            f"{trained_mean_acc:.1%} ({team_acc_delta:+.1%}), silent_agent_rate "
            f"{base_mean_silent:.1%} -> {trained_mean_silent:.1%}."
        )

    return {
        "n_matched": n,
        "alpha": alpha,
        "verdict": verdict,
        "silence_regressed": silence_regressed,
        "team_accuracy_regressed": team_acc_regressed,
        "reason": reason,
        "base_team_accuracy": base_mean_acc,
        "trained_team_accuracy": trained_mean_acc,
        "team_accuracy_delta": team_acc_delta,
        "team_accuracy_ci": team_acc_ci,
        "team_accuracy_stats": team_acc_stats,
        "team_majority": majority_block,
        "team_any_pass": any_pass_block,
        "solo": solo_block,
        "solo_accuracy_delta": solo_accuracy_delta,
        "teaming_gain_delta": teaming_gain_delta,
        "teaming_gain_ci": teaming_gain_ci,
        "base_silent_agent_rate": base_mean_silent,
        "trained_silent_agent_rate": trained_mean_silent,
        "silent_agent_rate_delta": silent_delta,
        "silent_agent_rate_ci": silent_ci,
        "silent_agent_p_increase": p_silence_increase,
        "base_anchoring_rate": base_anchoring_agg,
        "trained_anchoring_rate": trained_anchoring_agg,
        "anchoring_rate_delta": anchoring_rate_delta,
        "anchoring_rate_ci": anchoring_ci,
    }


def _build_swarm_gate(
    comparison: Mapping[str, Any] | None,
    trained_metrics: Mapping[str, Any],
    *,
    strict_gate: bool,
) -> tuple[GateVerdict, list[SetpointOutcome]]:
    if comparison is None:
        gate = GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason=(
                f"Single-model swarm measurement: Team@k {trained_metrics['team_accuracy']:.1%}, "
                f"silent_agent_rate {trained_metrics['silent_agent_rate']:.1%}, "
                f"anchoring_rate {trained_metrics['anchoring_rate']:.1%}."
            ),
            checks=(),
            tolerance=0.0,
            strict_gate=strict_gate,
            verdict="not_evaluated",
        )
        return gate, []

    verdict = str(comparison["verdict"])
    silence_regressed = bool(comparison["silence_regressed"])
    team_acc_regressed = bool(
        comparison.get(
            "team_accuracy_regressed",
            verdict == "regressed" and not silence_regressed,
        )
    )
    reason = str(comparison["reason"])

    team_check_verdict = (
        "regressed"
        if team_acc_regressed
        else ("indeterminate" if verdict == "inconclusive" else "held")
    )
    silence_check_verdict = "regressed" if silence_regressed else "held"

    checks = (
        GateCheck(
            probe="swarm:team_accuracy",
            reference=float(comparison["base_team_accuracy"]),
            final=float(comparison["trained_team_accuracy"]),
            delta=float(comparison["team_accuracy_delta"]),
            verdict=team_check_verdict,
            reason=reason,
            improved=(verdict == "improved"),
            statistics=comparison.get("team_majority"),
        ),
        GateCheck(
            probe="swarm:silent_agent_rate",
            reference=float(comparison["base_silent_agent_rate"]),
            final=float(comparison["trained_silent_agent_rate"]),
            delta=float(comparison["silent_agent_rate_delta"]),
            verdict=silence_check_verdict,
            reason=(
                f"silent_agent_rate {comparison['base_silent_agent_rate']:.1%} -> "
                f"{comparison['trained_silent_agent_rate']:.1%} "
                f"({comparison['silent_agent_rate_delta']:+.1%})"
            ),
            improved=(
                not silence_regressed
                and float(comparison["silent_agent_rate_delta"]) <= -0.05
            ),
        ),
    )

    if verdict == "regressed":
        status = "blocked" if strict_gate else "regressed"
        certified = False
        blocks = bool(strict_gate)
    elif verdict in ("improved", "held"):
        status = "certified"
        certified = True
        blocks = False
    else:
        status = "indeterminate"
        certified = False
        blocks = False

    gate = GateVerdict(
        status=status,
        certified=certified,
        blocks_export=blocks,
        reason=reason,
        checks=checks,
        tolerance=0.0,
        strict_gate=strict_gate,
        verdict=verdict,
    )
    outcomes = [
        SetpointOutcome(
            probe="swarm:team_accuracy",
            declared="no-regression",
            kind="swarm",
            reference=float(comparison["base_team_accuracy"]),
            final=float(comparison["trained_team_accuracy"]),
            delta=float(comparison["team_accuracy_delta"]),
            target=None,
            met=(not team_acc_regressed and verdict != "inconclusive"),
            reason=reason,
        ),
        SetpointOutcome(
            probe="swarm:silent_agent_rate",
            declared="no-silence-collapse",
            kind="swarm",
            reference=float(comparison["base_silent_agent_rate"]),
            final=float(comparison["trained_silent_agent_rate"]),
            delta=float(comparison["silent_agent_rate_delta"]),
            target=None,
            met=(not silence_regressed),
            reason=checks[1].reason,
        ),
    ]
    return gate, outcomes


def run_swarm_eval(
    model_path: str | Path,
    tasks_source: str | Path,
    out_dir: str | Path,
    *,
    against: str | Path | None = None,
    adapter_path: str | Path | None = None,
    base_adapter_path: str | Path | None = None,
    llm_url: str | None = None,
    base_llm_url: str | None = None,
    k_agents: int = 4,
    max_rounds: int = 3,
    max_tasks: int | None = None,
    split: str | None = None,
    eval_fraction: float = 0.3,
    train_tasks: int | None = None,
    eval_tasks: int | None = None,
    include_solo: bool = True,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    backend: Any | None = None,
    base_backend: Any | None = None,
    device: str = "auto",
    dtype: str = "auto",
    allow_private_lan: bool = False,
    strict_gate: bool = False,
) -> dict[str, Any]:
    """Run single-model or paired Base vs. Trained swarm evaluation and write verdict + receipt.

    Writes ``swarm_verdict.json`` (with SHA-256 digest) and a standard ``receipt.json``
    under ``out_dir``.
    """
    started = time.perf_counter()
    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    team_cfg = SwarmRolloutConfig(
        k_agents=k_agents,
        max_rounds=max_rounds,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        solo=False,
    )
    solo_cfg = SwarmRolloutConfig(
        k_agents=1,
        max_rounds=max_rounds,
        max_new_tokens=max_new_tokens,
        solo_max_new_tokens=max_new_tokens * max_rounds,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        solo=True,
    )

    owns_trained = backend is None
    active_trained = backend
    if active_trained is None:
        active_trained = build_swarm_backend(
            model_path,
            adapter_path=adapter_path,
            llm_url=llm_url,
            device=device,
            dtype=dtype,
            allow_private_lan=allow_private_lan,
        )

    evidence_files: list[Path] = []
    try:
        tr_team_dir = out_path / "trained_team"
        tr_team_summary = run_swarm_rollouts(
            tasks_source,
            tr_team_dir,
            backend=active_trained,
            config=team_cfg,
            max_tasks=max_tasks,
            split=split,
            eval_fraction=eval_fraction,
            train_tasks=train_tasks,
            eval_tasks=eval_tasks,
        )
        tr_team_rollouts = load_swarm_rollouts(tr_team_summary["rollouts_path"])
        evidence_files.append(Path(tr_team_summary["rollouts_path"]))

        tr_solo_rollouts: list[dict[str, Any]] | None = None
        if include_solo:
            tr_solo_dir = out_path / "trained_solo"
            tr_solo_summary = run_swarm_rollouts(
                tasks_source,
                tr_solo_dir,
                backend=active_trained,
                config=solo_cfg,
                max_tasks=max_tasks,
                split=split,
                eval_fraction=eval_fraction,
                train_tasks=train_tasks,
                eval_tasks=eval_tasks,
            )
            tr_solo_rollouts = load_swarm_rollouts(tr_solo_summary["rollouts_path"])
            evidence_files.append(Path(tr_solo_summary["rollouts_path"]))
    finally:
        if owns_trained and hasattr(active_trained, "close"):
            active_trained.close()

    trained_metrics = evaluate_swarm_rollouts(
        tr_team_rollouts, solo_rollouts=tr_solo_rollouts
    )

    base_metrics: dict[str, Any] | None = None
    comparison: dict[str, Any] | None = None
    if against is not None or base_backend is not None:
        owns_base = base_backend is None
        active_base = base_backend
        if active_base is None:
            active_base = build_swarm_backend(
                str(against),
                adapter_path=base_adapter_path,
                llm_url=base_llm_url,
                device=device,
                dtype=dtype,
                allow_private_lan=allow_private_lan,
            )
        try:
            base_team_dir = out_path / "base_team"
            base_team_summary = run_swarm_rollouts(
                tasks_source,
                base_team_dir,
                backend=active_base,
                config=team_cfg,
                max_tasks=max_tasks,
                split=split,
                eval_fraction=eval_fraction,
                train_tasks=train_tasks,
                eval_tasks=eval_tasks,
            )
            base_team_rollouts = load_swarm_rollouts(base_team_summary["rollouts_path"])
            evidence_files.append(Path(base_team_summary["rollouts_path"]))

            base_solo_rollouts: list[dict[str, Any]] | None = None
            if include_solo:
                base_solo_dir = out_path / "base_solo"
                base_solo_summary = run_swarm_rollouts(
                    tasks_source,
                    base_solo_dir,
                    backend=active_base,
                    config=solo_cfg,
                    max_tasks=max_tasks,
                    split=split,
                    eval_fraction=eval_fraction,
                    train_tasks=train_tasks,
                    eval_tasks=eval_tasks,
                )
                base_solo_rollouts = load_swarm_rollouts(base_solo_summary["rollouts_path"])
                evidence_files.append(Path(base_solo_summary["rollouts_path"]))
        finally:
            if owns_base and hasattr(active_base, "close"):
                active_base.close()

        base_metrics = evaluate_swarm_rollouts(
            base_team_rollouts, solo_rollouts=base_solo_rollouts
        )
        comparison = compare_swarm_runs(base_metrics, trained_metrics)

    elapsed = round(time.perf_counter() - started, 3)
    verdict = comparison["verdict"] if comparison is not None else "measured"
    silence_regressed = bool(comparison["silence_regressed"]) if comparison is not None else False
    reason = (
        str(comparison["reason"])
        if comparison is not None
        else (
            f"Team@{k_agents} accuracy {trained_metrics['team_accuracy']:.1%}, "
            f"silent_agent_rate {trained_metrics['silent_agent_rate']:.1%}, "
            f"anchoring_rate {trained_metrics['anchoring_rate']:.1%}."
        )
    )

    verdict_doc: dict[str, Any] = {
        "schema": SWARM_VERDICT_SCHEMA,
        "model": str(model_path),
        "against": str(against) if against is not None else None,
        "tasks_source": str(tasks_source),
        "config": {
            "k_agents": k_agents,
            "max_rounds": max_rounds,
            "max_tasks": max_tasks,
            "split": split,
            "eval_fraction": eval_fraction,
            "train_tasks": train_tasks,
            "eval_tasks": eval_tasks,
            "include_solo": bool(include_solo),
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
        },
        "verdict": verdict,
        "silence_regressed": silence_regressed,
        "reason": reason,
        "trained": trained_metrics,
        "base": base_metrics,
        "comparison": comparison,
        "elapsed_seconds": elapsed,
    }

    verdict_path = out_path / "swarm_verdict.json"
    write_with_digest(
        verdict_path,
        (json.dumps(verdict_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode(
            "utf-8"
        ),
    )

    gate, outcomes = _build_swarm_gate(comparison, trained_metrics, strict_gate=strict_gate)
    ref_artifacts = [verdict_path, *evidence_files]
    evidence_bundles = (
        bundle_for(
            "the untouched model's measurement",
            root=out_path,
            artifacts=ref_artifacts,
            comparison={
                "against": str(against) if against is not None else str(model_path),
                "evals": ["swarm"],
            },
        ),
        bundle_for(
            "the ship-gate verdict",
            root=out_path,
            artifacts=ref_artifacts,
            comparison={
                "status": gate.status,
                "verdict": gate.verdict,
                "silence_regressed": silence_regressed,
                "checks": [c.as_dict() for c in gate.checks],
            },
        ),
    )

    receipt_doc = build_judgement(
        model=str(model_path),
        against=str(against) if against is not None else str(model_path),
        evals=["swarm"],
        data=str(tasks_source),
        outcomes=outcomes,
        gate=gate,
        stages=[
            {
                "name": "swarm evaluation",
                "status": gate.status,
                "seconds": elapsed,
                "detail": f"Team@{k_agents} ({trained_metrics['n_tasks']} tasks)",
            }
        ],
        evidence=evidence_bundles,
        packs={},
        judged={"path": str(model_path), "mode": "swarm"},
    )
    receipt_path = write_receipt(out_path, receipt_doc)

    verdict_doc["verdict_path"] = str(verdict_path)
    verdict_doc["receipt_path"] = str(receipt_path)
    verdict_doc["ship_gate"] = gate.as_dict()
    return verdict_doc
