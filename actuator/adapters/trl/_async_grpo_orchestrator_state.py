"""Trajectory stitching, advantages, segment credit weights, versioning, and config for async GRPO."""

from __future__ import annotations

import math
import threading
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from actuator.adapters.trl._async_grpo_loss import OffPolicyLossConfig
from actuator.adapters.trl._grpo_shared import (
    Trajectory,
    TurnSegment,
    _episode_buckets,
    _is_valid_episode,
)

_TOKEN_ROLE_NON_TRAINABLE = 0
_TOKEN_ROLE_ACTION = 1
_TOKEN_ROLE_COMPACTION = 2


def _stitch_trajectory_with_roles(
    segments: Sequence[TurnSegment],
) -> tuple[list[int], list[float], list[int], list[int]]:
    """Stitch multi-turn token segments and emit per-token role tags alongside loss masks."""
    completion_ids: list[int] = []
    completion_logprobs: list[float] = []
    loss_mask: list[int] = []
    token_roles: list[int] = []
    for seg in segments:
        n = len(seg.token_ids)
        if len(seg.logprobs) != n or len(seg.loss_mask) != n:
            raise ValueError(
                f"TurnSegment length mismatch: token_ids={n}, "
                f"logprobs={len(seg.logprobs)}, loss_mask={len(seg.loss_mask)}"
            )
        trainable_role = _TOKEN_ROLE_COMPACTION if seg.role == "compaction" else _TOKEN_ROLE_ACTION
        completion_ids.extend(int(t) for t in seg.token_ids)
        completion_logprobs.extend(float(lp) for lp in seg.logprobs)
        for m in seg.loss_mask:
            active = 1 if m else 0
            loss_mask.append(active)
            token_roles.append(trainable_role if active else _TOKEN_ROLE_NON_TRAINABLE)
    return completion_ids, completion_logprobs, loss_mask, token_roles


def compute_group_advantages(
    group: Sequence[Trajectory],
    *,
    scale_rewards: Literal["group", "none"] = "group",
    eps: float = 1e-6,
) -> list[float]:
    """Compute GRPO group-relative advantages for valid episodes in ``group``."""
    buckets = _episode_buckets(group)
    valid_buckets = [indices for _, indices in buckets if _is_valid_episode(group, indices)]
    if not valid_buckets:
        for traj in group:
            traj.advantage = 0.0
        return [0.0] * len(group)

    rewards = [group[indices[0]].reward for indices in valid_buckets]
    mean_r = sum(rewards) / len(rewards)
    std = (
        math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
        if (scale_rewards == "group" and len(rewards) > 1)
        else 1.0
    )
    out = [0.0] * len(group)
    for traj in group:
        traj.advantage = 0.0
    for indices, ep_reward in zip(valid_buckets, rewards, strict=True):
        diff = ep_reward - mean_r
        adv = (0.0 if std < eps else diff / (std + eps)) if scale_rewards == "group" else diff
        for idx in indices:
            seg_adv = adv if group[idx].ok else 0.0
            group[idx].advantage = seg_adv
            out[idx] = seg_adv
    return out


def _resolve_token_roles(traj: Trajectory) -> list[int]:
    n = len(traj.loss_mask)
    if traj.token_roles is not None and len(traj.token_roles) == n:
        return [
            int(r) if m else _TOKEN_ROLE_NON_TRAINABLE
            for r, m in zip(traj.token_roles, traj.loss_mask, strict=True)
        ]
    default_role = (
        _TOKEN_ROLE_COMPACTION if traj.segment_role == "compaction" else _TOKEN_ROLE_ACTION
    )
    return [default_role if m else _TOKEN_ROLE_NON_TRAINABLE for m in traj.loss_mask]


def assign_segment_token_weights(
    batch_trajectories: Sequence[Trajectory],
    *,
    mode: Literal["uniform", "episode_token_norm", "foldact_split"] = "episode_token_norm",
    compaction_weight: float = 0.5,
    foldact_alpha: float = 0.35,
) -> list[list[float] | None]:
    """Assign per-token credit weights across single- or multi-segment episodes in a batch."""
    if mode == "uniform":
        for traj in batch_trajectories:
            traj.token_weights = None
        return [None] * len(batch_trajectories)
    if mode not in ("episode_token_norm", "foldact_split"):
        raise ValueError(f"Unsupported segment_credit_mode {mode!r}")
    if compaction_weight < 0.0:
        raise ValueError(f"compaction_weight must be >= 0.0, got {compaction_weight}")
    if not (0.0 <= foldact_alpha <= 1.0):
        raise ValueError(f"foldact_alpha must be in [0.0, 1.0], got {foldact_alpha}")

    buckets = _episode_buckets(batch_trajectories)
    roles_per_traj = [_resolve_token_roles(t) for t in batch_trajectories]
    ep_action: dict[str, int] = {}
    ep_compact: dict[str, int] = {}
    ep_total: dict[str, int] = {}
    ep_valid: dict[str, bool] = {}

    for key, indices in buckets:
        ep_valid[key] = _is_valid_episode(batch_trajectories, indices)
        n_act = sum(
            1
            for idx in indices
            if batch_trajectories[idx].ok
            for r in roles_per_traj[idx]
            if r == _TOKEN_ROLE_ACTION
        )
        n_cmp = sum(
            1
            for idx in indices
            if batch_trajectories[idx].ok
            for r in roles_per_traj[idx]
            if r == _TOKEN_ROLE_COMPACTION
        )
        ep_action[key], ep_compact[key], ep_total[key] = n_act, n_cmp, n_act + n_cmp

    active_ep_counts = [ep_total[k] for k, _ in buckets if ep_valid[k] and ep_total[k] > 0]
    if not active_ep_counts:
        out_empty: list[list[float] | None] = []
        for traj in batch_trajectories:
            w_empty = [0.0] * len(traj.completion_token_ids)
            traj.token_weights = w_empty
            out_empty.append(w_empty)
        return out_empty

    mean_ep_tokens = sum(active_ep_counts) / len(active_ep_counts)
    raw_weights: list[list[float]] = [
        [0.0] * len(t.completion_token_ids) for t in batch_trajectories
    ]
    for key, indices in buckets:
        if not ep_valid[key] or ep_total[key] <= 0:
            continue
        n_tot = ep_total[key]
        n_act = ep_action[key]
        n_cmp = ep_compact[key]
        if mode == "episode_token_norm":
            base = mean_ep_tokens / max(n_tot, 1)
            w_act = base
            w_cmp = base * float(compaction_weight)
        elif n_act > 0 and n_cmp > 0:
            w_cmp = float(foldact_alpha) * (mean_ep_tokens / n_cmp)
            w_act = (1.0 - float(foldact_alpha)) * (mean_ep_tokens / n_act)
        else:
            w_act = w_cmp = mean_ep_tokens / max(n_tot, 1)
        for idx in indices:
            if not batch_trajectories[idx].ok:
                continue
            raw_weights[idx] = [
                w_cmp
                if r == _TOKEN_ROLE_COMPACTION
                else (w_act if r == _TOKEN_ROLE_ACTION else 0.0)
                for r in roles_per_traj[idx]
            ]

    active_sum = 0.0
    active_cnt = 0
    for idx, traj in enumerate(batch_trajectories):
        if not traj.ok:
            continue
        for w, m in zip(raw_weights[idx], traj.loss_mask, strict=True):
            if m:
                active_sum += w
                active_cnt += 1
    scale = (active_cnt / active_sum) if (active_sum > 0.0 and active_cnt > 0) else 1.0
    out: list[list[float] | None] = []
    for idx, traj in enumerate(batch_trajectories):
        scaled = [w * scale if w != 0.0 else 0.0 for w in raw_weights[idx]]
        traj.token_weights = scaled
        out.append(scaled)
    return out


@dataclass
class AdvRangeGate:
    """Dynamic advantage-range admission gate for async GRPO rollout groups."""

    reject_min: float = 0.0
    reject_max: float = 0.0
    min_std: float = 1e-8
    enabled: bool = True
    groups_seen: int = 0
    groups_admitted: int = 0
    groups_rejected_zero_var: int = 0
    groups_rejected_all_failed: int = 0

    def admit(self, group: Sequence[Trajectory]) -> bool:
        self.groups_seen += 1
        valid_buckets = [i for _, i in _episode_buckets(group) if _is_valid_episode(group, i)]
        if not valid_buckets:
            self.groups_rejected_all_failed += 1
            return False
        if not self.enabled:
            self.groups_admitted += 1
            return True
        advantages = []
        rewards = []
        for indices in valid_buckets:
            rep = next((group[i] for i in indices if group[i].ok), group[indices[0]])
            advantages.append(rep.advantage)
            rewards.append(rep.reward)
        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
        if (
            all(self.reject_min <= adv <= self.reject_max for adv in advantages)
            or std_r < self.min_std
        ):
            self.groups_rejected_zero_var += 1
            return False
        self.groups_admitted += 1
        return True

    @property
    def acceptance_rate(self) -> float:
        return (self.groups_admitted / self.groups_seen) if self.groups_seen else 1.0


def min_fresh_version(current_version: int, max_off_policy_steps: int) -> int:
    return current_version - max(0, int(max_off_policy_steps))


class PolicyVersionTracker:
    """Thread-safe monotonic policy version tracker for bounded staleness."""

    def __init__(self, initial: int = 0) -> None:
        self._version = int(initial)
        self._lock = threading.Lock()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def advance(self, new_version: int | None = None) -> int:
        with self._lock:
            self._version = (
                (self._version + 1) if new_version is None else max(self._version, int(new_version))
            )
            return self._version

    def is_stale(self, policy_version: int, max_off_policy_steps: int) -> bool:
        return policy_version < min_fresh_version(self.version, max_off_policy_steps)


@dataclass
class AsyncOrchestratorConfig:
    """Configuration for :class:`AsyncRolloutOrchestrator` and :class:`AsyncAgenticGRPOTrainer`."""

    vllm_base_url: str = "http://127.0.0.1:8000"
    model_name: str | None = None
    group_size: int = 8
    groups_per_batch: int = 1
    max_concurrent_rollouts: int = 32
    max_off_policy_steps: int = 2
    max_turns: int = 6
    max_completion_length: int = 2048
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    adv_gate: AdvRangeGate = field(default_factory=AdvRangeGate)
    max_oversample_factor: int = 8
    queue_maxsize: int = 4
    scale_rewards: Literal["group", "none"] = "group"
    off_policy_loss: OffPolicyLossConfig = field(default_factory=OffPolicyLossConfig)
    weight_sync_interval: int = 1
    non_blocking_weight_sync: bool = False
    stop_strings: list[str] | None = None
    request_timeout: float = 120.0
    batch_timeout: float | None = None
    enable_thinking: bool | None = None
    max_segment_tokens: int | None = None
    max_turn_tokens: int | None = None
    max_segments_per_episode: int = 12
    segment_credit_mode: Literal["uniform", "episode_token_norm", "foldact_split"] = "uniform"
    compaction_token_weight: float = 0.5
    foldact_compaction_alpha: float = 0.35
    microbatch_tokens: int | None = None


@dataclass
class OrchestratorMetrics:
    """Cumulative orchestrator statistics exposed to trainer logs and receipts."""

    batches_emitted: int = 0
    groups_dispatched: int = 0
    groups_admitted: int = 0
    groups_rejected_zero_var: int = 0
    groups_dropped_stale: int = 0
    rollouts_completed: int = 0
    rollouts_failed: int = 0
    failure_causes: Counter[str] = field(default_factory=Counter)
    agent_model_calls: int = 0
    prefix_breaks: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "batches_emitted": self.batches_emitted,
                "groups_dispatched": self.groups_dispatched,
                "groups_admitted": self.groups_admitted,
                "groups_rejected_zero_var": self.groups_rejected_zero_var,
                "groups_dropped_stale": self.groups_dropped_stale,
                "rollouts_completed": self.rollouts_completed,
                "rollouts_failed": self.rollouts_failed,
                "failure_causes": dict(sorted(self.failure_causes.items())),
                "agent_model_calls": self.agent_model_calls,
                "prefix_breaks": self.prefix_breaks,
            }
