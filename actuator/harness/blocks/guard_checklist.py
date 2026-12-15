"""GUARD pre-execution checklist optimization with parameter-free Directional Regret.

Implements the modular opt-in checklist state machine from Google GUARD
(``arXiv:2611.23476``) using pure Python stdlib plus Actuator's lightweight
token estimator:

- Parameter-free Directional Regret priority in ``[0.0, 2.0]`` with exact
  boundary rules for untested criteria, single-observation criteria, and
  multi-step trajectories, carrying forward unobserved minibatch criteria
  without inventing ``0.0`` or ``1.0`` scores.
- Criterion pinning once observed obedient without regression, while keeping
  pinned criteria strictly active inside the Soft-HURT regression gate.
- Structured :class:`RejectionLedger` recording rejected candidates and
  regressed criteria for downstream reflection prompts.
- Context-bloat protection enforced via :func:`estimate_token_count`.

This block is opt-in and OFF by default (:attr:`GuardChecklistConfig.enabled`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness.refine import estimate_token_count

__all__ = [
    "DEFAULT_MAX_CHECKLIST_TOKENS",
    "DEFAULT_PIN_EPS",
    "ChecklistBudgetError",
    "ChecklistItem",
    "CriterionObservation",
    "DirectionalRegret",
    "GuardChecklistConfig",
    "GuardChecklistState",
    "RejectionEntry",
    "RejectionLedger",
    "SoftHurtDecision",
    "compute_directional_regret",
    "evaluate_soft_hurt_gate",
    "prioritized_criteria",
    "render_checklist",
]

DEFAULT_PIN_EPS = 1e-6
DEFAULT_MAX_CHECKLIST_TOKENS = 800


class ChecklistBudgetError(ActuatorRefusal):
    """Raised when adding checklist items would exceed the configured token budget."""


def _validate_obedience_rate(value: float, *, label: str = "obedience_rate") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite float in [0.0, 1.0], got {value!r}")
    rate = float(value)
    if not math.isfinite(rate) or rate < 0.0 or rate > 1.0:
        raise ValueError(f"{label} must be finite and within [0.0, 1.0], got {rate!r}")
    return rate


@dataclass(frozen=True)
class GuardChecklistConfig:
    """Opt-in configuration for the GUARD pre-execution checklist block (OFF by default)."""

    enabled: bool = False
    max_checklist_tokens: int = DEFAULT_MAX_CHECKLIST_TOKENS
    pin_eps: float = DEFAULT_PIN_EPS
    soft_hurt_tolerance: float = DEFAULT_PIN_EPS
    top_k_focus: int | None = None

    def __post_init__(self) -> None:
        if self.max_checklist_tokens < 1:
            raise ValueError("max_checklist_tokens must be >= 1")
        if not math.isfinite(self.pin_eps) or self.pin_eps < 0.0:
            raise ValueError("pin_eps must be finite and non-negative")
        if not math.isfinite(self.soft_hurt_tolerance) or self.soft_hurt_tolerance < 0.0:
            raise ValueError("soft_hurt_tolerance must be finite and non-negative")
        if self.top_k_focus is not None and self.top_k_focus < 1:
            raise ValueError("top_k_focus must be >= 1 when set")


@dataclass(frozen=True)
class ChecklistItem:
    """One pre-execution checklist criterion managed by GUARD."""

    criterion_id: str
    text: str
    pinned: bool = False
    priority: float = 1.0
    added_at_step: int = 0
    source: str = ""

    def __post_init__(self) -> None:
        if not str(self.criterion_id).strip():
            raise ValueError("criterion_id must be non-empty")
        if not str(self.text).strip():
            raise ValueError(f"checklist text for {self.criterion_id!r} must be non-empty")
        if not math.isfinite(self.priority) or self.priority < 0.0 or self.priority > 2.0:
            raise ValueError(f"priority must be within [0.0, 2.0], got {self.priority!r}")
        if self.added_at_step < 0:
            raise ValueError("added_at_step must be non-negative")

    def token_count(self) -> int:
        return estimate_token_count(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "text": self.text,
            "pinned": self.pinned,
            "priority": round(self.priority, 6),
            "added_at_step": self.added_at_step,
            "source": self.source,
            "tokens": self.token_count(),
        }


@dataclass(frozen=True)
class CriterionObservation:
    """Observed obedience rate for one criterion on an evaluation minibatch."""

    criterion_id: str
    obedience_rate: float
    n_evaluated: int = 1
    step: int = 0

    def __post_init__(self) -> None:
        if not str(self.criterion_id).strip():
            raise ValueError("criterion_id must be non-empty")
        if self.n_evaluated < 0:
            raise ValueError("n_evaluated must be non-negative")
        if self.step < 0:
            raise ValueError("step must be non-negative")
        if self.n_evaluated > 0:
            _validate_obedience_rate(self.obedience_rate)

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "obedience_rate": round(float(self.obedience_rate), 6),
            "n_evaluated": self.n_evaluated,
            "step": self.step,
        }


@dataclass(frozen=True)
class DirectionalRegret:
    """Parameter-free Directional Regret snapshot for one checklist criterion."""

    criterion_id: str
    step: int
    n_obs: int
    obey_prev: float | None
    obey_prev2: float | None
    delta_hurt: float
    delta_gap: float
    priority: float
    pinned: bool
    observed_this_step: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "step": self.step,
            "n_obs": self.n_obs,
            "obey_prev": None if self.obey_prev is None else round(self.obey_prev, 6),
            "obey_prev2": None if self.obey_prev2 is None else round(self.obey_prev2, 6),
            "delta_hurt": round(self.delta_hurt, 6),
            "delta_gap": round(self.delta_gap, 6),
            "priority": round(self.priority, 6),
            "pinned": self.pinned,
            "observed_this_step": self.observed_this_step,
        }


@dataclass(frozen=True)
class SoftHurtDecision:
    """Outcome of the GUARD Soft-HURT non-regression check on a candidate edit."""

    accepted: bool
    regressed_criteria: tuple[str, ...]
    pinned_regressed: tuple[str, ...]
    max_hurt: float
    per_criterion_hurt: dict[str, float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "regressed_criteria": list(self.regressed_criteria),
            "pinned_regressed": list(self.pinned_regressed),
            "max_hurt": round(self.max_hurt, 6),
            "per_criterion_hurt": {
                k: round(v, 6) for k, v in sorted(self.per_criterion_hurt.items())
            },
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RejectionEntry:
    """One rejected candidate edit recorded in :class:`RejectionLedger`."""

    step: int
    candidate_id: str
    reason: str
    regressed_criteria: tuple[str, ...]
    pinned_regressed: tuple[str, ...]
    max_hurt: float
    candidate_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "candidate_id": self.candidate_id,
            "reason": self.reason,
            "regressed_criteria": list(self.regressed_criteria),
            "pinned_regressed": list(self.pinned_regressed),
            "max_hurt": round(self.max_hurt, 6),
            "candidate_summary": self.candidate_summary,
        }


@dataclass
class RejectionLedger:
    """Append-only history of candidates rejected by GUARD's Soft-HURT gate."""

    entries: list[RejectionEntry] = field(default_factory=list)

    def record(self, entry: RejectionEntry) -> None:
        self.entries.append(entry)

    def record_rejection(
        self,
        *,
        step: int,
        candidate_id: str,
        decision: SoftHurtDecision,
        candidate_summary: str = "",
    ) -> RejectionEntry:
        entry = RejectionEntry(
            step=step,
            candidate_id=candidate_id,
            reason=decision.reason,
            regressed_criteria=decision.regressed_criteria,
            pinned_regressed=decision.pinned_regressed,
            max_hurt=decision.max_hurt,
            candidate_summary=candidate_summary,
        )
        self.entries.append(entry)
        return entry

    def recent(self, limit: int = 10) -> tuple[RejectionEntry, ...]:
        if limit <= 0:
            return ()
        return tuple(self.entries[-limit:])

    def for_criterion(self, criterion_id: str) -> tuple[RejectionEntry, ...]:
        return tuple(
            entry for entry in self.entries if criterion_id in entry.regressed_criteria
        )

    def format_for_reflection(self, limit: int = 5) -> str:
        recent_entries = self.recent(limit)
        if not recent_entries:
            return ""
        lines = ["Previously rejected edits (avoid repeating these regressions):"]
        for entry in recent_entries:
            regressed = ", ".join(entry.regressed_criteria) or "none"
            pinned_note = (
                f" [pinned regressed: {', '.join(entry.pinned_regressed)}]"
                if entry.pinned_regressed
                else ""
            )
            summary = f" ({entry.candidate_summary})" if entry.candidate_summary else ""
            lines.append(
                f"- step {entry.step} candidate {entry.candidate_id}{summary}: "
                f"regressed={regressed}{pinned_note}, max_hurt={entry.max_hurt:.4f}"
            )
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.entries),
            "entries": [entry.to_dict() for entry in self.entries],
        }


def compute_directional_regret(
    criterion_id: str,
    *,
    step: int,
    n_obs: int,
    obey_prev: float | None,
    obey_prev2: float | None = None,
    eps: float = DEFAULT_PIN_EPS,
    observed_this_step: bool = True,
    carried_delta_hurt: float | None = None,
) -> DirectionalRegret:
    """Compute exact parameter-free Directional Regret for one criterion.

    Boundary rules:
    - Untested (``step == 0`` or ``n_obs <= 0`` or ``obey_prev is None``):
      ``delta_hurt = 0.0``, ``delta_gap = 1.0``, ``priority = 1.0``, ``pinned = False``.
    - Single observation (``n_obs == 1`` or ``obey_prev2 is None``):
      ``delta_hurt = 0.0``, ``delta_gap = 1.0 - obey_prev``, ``priority = delta_gap``.
    - Two or more observations (``n_obs >= 2`` and ``obey_prev2 is not None``):
      ``delta_hurt = max(0.0, obey_prev2 - obey_prev)`` when observed this step
      (carried forward unchanged when unobserved), ``delta_gap = 1.0 - obey_prev``,
      ``priority = delta_hurt + delta_gap`` in ``[0.0, 2.0]``.
    - Pinning holds only when ``n_obs >= 1``, ``obey_prev >= 1.0 - eps``, and
      ``delta_hurt <= eps``.
    """
    if step < 0:
        raise ValueError("step must be non-negative")
    if n_obs < 0:
        raise ValueError("n_obs must be non-negative")
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be finite and non-negative")

    if step == 0 or n_obs == 0 or obey_prev is None:
        return DirectionalRegret(
            criterion_id=criterion_id,
            step=step,
            n_obs=0,
            obey_prev=None,
            obey_prev2=None,
            delta_hurt=0.0,
            delta_gap=1.0,
            priority=1.0,
            pinned=False,
            observed_this_step=False,
        )

    cur_obey = _validate_obedience_rate(obey_prev, label="obey_prev")
    prev_obey = (
        None
        if obey_prev2 is None
        else _validate_obedience_rate(obey_prev2, label="obey_prev2")
    )

    if not observed_this_step and carried_delta_hurt is not None:
        if not math.isfinite(carried_delta_hurt) or carried_delta_hurt < 0.0:
            raise ValueError("carried_delta_hurt must be finite and non-negative")
        delta_hurt = float(carried_delta_hurt)
    elif n_obs == 1 or prev_obey is None:
        delta_hurt = 0.0
    else:
        delta_hurt = max(0.0, prev_obey - cur_obey)

    delta_gap = max(0.0, min(1.0, 1.0 - cur_obey))
    priority = max(0.0, min(2.0, delta_hurt + delta_gap))
    pinned = (n_obs >= 1) and (cur_obey >= 1.0 - eps) and (delta_hurt <= eps)

    return DirectionalRegret(
        criterion_id=criterion_id,
        step=step,
        n_obs=n_obs,
        obey_prev=cur_obey,
        obey_prev2=prev_obey,
        delta_hurt=delta_hurt,
        delta_gap=delta_gap,
        priority=priority,
        pinned=pinned,
        observed_this_step=observed_this_step,
    )


def _format_checklist_lines(items: Sequence[ChecklistItem]) -> str:
    if not items:
        return ""
    lines = ["Pre-execution checklist:"]
    for item in items:
        tag = "[pinned] " if item.pinned else ""
        lines.append(f"- {tag}{item.criterion_id}: {item.text.strip()}")
    return "\n".join(lines)


@dataclass
class GuardChecklistState:
    """Mutable state for a GUARD pre-execution checklist optimization loop."""

    max_tokens: int = DEFAULT_MAX_CHECKLIST_TOKENS
    pin_eps: float = DEFAULT_PIN_EPS
    soft_hurt_tolerance: float = DEFAULT_PIN_EPS
    step: int = 0
    items: dict[str, ChecklistItem] = field(default_factory=dict)
    rejection_ledger: RejectionLedger = field(default_factory=RejectionLedger)
    _n_obs: dict[str, int] = field(default_factory=dict, repr=False)
    _obey_prev: dict[str, float] = field(default_factory=dict, repr=False)
    _obey_prev2: dict[str, float] = field(default_factory=dict, repr=False)
    _regrets: dict[str, DirectionalRegret] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if not math.isfinite(self.pin_eps) or self.pin_eps < 0.0:
            raise ValueError("pin_eps must be finite and non-negative")
        if not math.isfinite(self.soft_hurt_tolerance) or self.soft_hurt_tolerance < 0.0:
            raise ValueError("soft_hurt_tolerance must be finite and non-negative")
        if self.step < 0:
            raise ValueError("step must be non-negative")
        for cid, item in list(self.items.items()):
            if cid not in self._regrets:
                regret = compute_directional_regret(
                    cid,
                    step=0,
                    n_obs=0,
                    obey_prev=None,
                    obey_prev2=None,
                    eps=self.pin_eps,
                    observed_this_step=False,
                )
                self._regrets[cid] = regret
                self._n_obs.setdefault(cid, 0)
                self.items[cid] = ChecklistItem(
                    criterion_id=item.criterion_id,
                    text=item.text,
                    pinned=regret.pinned,
                    priority=regret.priority,
                    added_at_step=item.added_at_step,
                    source=item.source,
                )

    def total_tokens(self) -> int:
        return estimate_token_count(_format_checklist_lines(list(self.items.values())))

    def add_item(
        self,
        item: ChecklistItem,
        *,
        enforce_cap: bool = True,
    ) -> DirectionalRegret:
        """Add or update a checklist criterion, enforcing the checklist token cap."""
        cid = item.criterion_id
        n_obs = self._n_obs.get(cid, 0)
        obey_prev = self._obey_prev.get(cid)
        obey_prev2 = self._obey_prev2.get(cid)
        prior_regret = self._regrets.get(cid)
        carried_hurt = prior_regret.delta_hurt if prior_regret is not None else None
        regret = compute_directional_regret(
            cid,
            step=0 if n_obs == 0 else max(1, self.step),
            n_obs=n_obs,
            obey_prev=obey_prev,
            obey_prev2=obey_prev2,
            eps=self.pin_eps,
            observed_this_step=False,
            carried_delta_hurt=carried_hurt,
        )
        normalized = ChecklistItem(
            criterion_id=cid,
            text=item.text,
            pinned=regret.pinned,
            priority=regret.priority,
            added_at_step=item.added_at_step if cid in self.items else self.step,
            source=item.source,
        )

        trial_items = dict(self.items)
        trial_items[cid] = normalized
        trial_tokens = estimate_token_count(_format_checklist_lines(list(trial_items.values())))
        if enforce_cap and trial_tokens > self.max_tokens:
            raise ChecklistBudgetError(
                f"Adding checklist criterion {cid!r} would require {trial_tokens} tokens, "
                f"exceeding max_tokens={self.max_tokens}. Compact or shorten the checklist first.",
                code="refused",
                facts={
                    "criterion_id": cid,
                    "tokens": trial_tokens,
                    "max_tokens": self.max_tokens,
                },
            )

        self.items[cid] = normalized
        self._n_obs.setdefault(cid, 0)
        self._regrets[cid] = regret
        return regret

    def remove_item(self, criterion_id: str) -> ChecklistItem | None:
        removed = self.items.pop(criterion_id, None)
        self._n_obs.pop(criterion_id, None)
        self._obey_prev.pop(criterion_id, None)
        self._obey_prev2.pop(criterion_id, None)
        self._regrets.pop(criterion_id, None)
        return removed

    def get_regret(self, criterion_id: str) -> DirectionalRegret:
        if criterion_id not in self.items:
            raise KeyError(f"unknown checklist criterion: {criterion_id!r}")
        return self._regrets[criterion_id]

    def get_baseline_obedience(self, criterion_id: str) -> float | None:
        if self._n_obs.get(criterion_id, 0) < 1:
            return None
        return self._obey_prev.get(criterion_id)

    def observation_count(self, criterion_id: str) -> int:
        return self._n_obs.get(criterion_id, 0)

    def record_observations(
        self,
        observations: Sequence[CriterionObservation] | Mapping[str, float],
    ) -> dict[str, DirectionalRegret]:
        """Advance state by one step and update Directional Regret for all criteria.

        Criteria absent from ``observations`` (or with ``n_evaluated == 0``) keep
        their carried-forward ``obey_prev`` and ``delta_hurt`` unchanged — never
        defaulted to ``0.0`` or ``1.0``.
        """
        obs_map: dict[str, float] = {}
        if isinstance(observations, Mapping):
            for cid, rate in observations.items():
                obs_map[str(cid)] = _validate_obedience_rate(rate, label=f"observations[{cid!r}]")
        else:
            for obs in observations:
                if obs.n_evaluated <= 0:
                    continue
                obs_map[obs.criterion_id] = _validate_obedience_rate(
                    obs.obedience_rate,
                    label=f"observations[{obs.criterion_id!r}]",
                )

        unknown = sorted(set(obs_map) - set(self.items))
        if unknown:
            raise KeyError(f"observations reference unknown checklist criteria: {unknown}")

        next_step = self.step + 1
        updated: dict[str, DirectionalRegret] = {}
        for cid, item in list(self.items.items()):
            prev_n = self._n_obs.get(cid, 0)
            prev_obey = self._obey_prev.get(cid)
            prev_obey2 = self._obey_prev2.get(cid)
            prev_regret = self._regrets.get(cid)
            carried_hurt = prev_regret.delta_hurt if prev_regret is not None else 0.0

            if cid in obs_map:
                new_obey = obs_map[cid]
                new_n = prev_n + 1
                new_obey2 = prev_obey if prev_n >= 1 else None
                regret = compute_directional_regret(
                    cid,
                    step=next_step,
                    n_obs=new_n,
                    obey_prev=new_obey,
                    obey_prev2=new_obey2,
                    eps=self.pin_eps,
                    observed_this_step=True,
                )
                self._n_obs[cid] = new_n
                if new_obey2 is not None:
                    self._obey_prev2[cid] = new_obey2
                self._obey_prev[cid] = new_obey
            else:
                regret = compute_directional_regret(
                    cid,
                    step=0 if prev_n == 0 else next_step,
                    n_obs=prev_n,
                    obey_prev=prev_obey,
                    obey_prev2=prev_obey2,
                    eps=self.pin_eps,
                    observed_this_step=False,
                    carried_delta_hurt=carried_hurt,
                )

            self._regrets[cid] = regret
            self.items[cid] = ChecklistItem(
                criterion_id=item.criterion_id,
                text=item.text,
                pinned=regret.pinned,
                priority=regret.priority,
                added_at_step=item.added_at_step,
                source=item.source,
            )
            updated[cid] = regret

        self.step = next_step
        return updated

    def compact_to_token_cap(self, max_tokens: int | None = None) -> tuple[ChecklistItem, ...]:
        """Drop lowest-priority items until the rendered checklist fits ``max_tokens``.

        Unpinned items with lowest priority are dropped first; pinned items are
        only dropped if pinned items alone exceed ``max_tokens``.
        """
        cap = self.max_tokens if max_tokens is None else int(max_tokens)
        if cap < 1:
            raise ValueError("max_tokens must be >= 1")
        dropped: list[ChecklistItem] = []
        while self.items and self.total_tokens() > cap:
            unpinned = [item for item in self.items.values() if not item.pinned]
            pool = unpinned if unpinned else list(self.items.values())
            victim = min(
                pool,
                key=lambda it: (it.priority, -it.token_count(), it.added_at_step, it.criterion_id),
            )
            removed = self.remove_item(victim.criterion_id)
            if removed is not None:
                dropped.append(removed)
        return tuple(dropped)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "max_tokens": self.max_tokens,
            "total_tokens": self.total_tokens(),
            "items": [item.to_dict() for item in self.items.values()],
            "regrets": {cid: reg.to_dict() for cid, reg in sorted(self._regrets.items())},
            "rejection_ledger": self.rejection_ledger.to_dict(),
        }


def evaluate_soft_hurt_gate(
    state: GuardChecklistState,
    candidate_observations: Sequence[CriterionObservation] | Mapping[str, float],
    *,
    candidate_id: str = "candidate",
    soft_hurt_tolerance: float | None = None,
    record_rejection: bool = True,
    candidate_summary: str = "",
) -> SoftHurtDecision:
    """Evaluate GUARD's Soft-HURT gate against ``state``'s incumbent obedience rates.

    Pinned criteria remain strictly active inside this gate: any regression on a
    pinned criterion beyond ``state.pin_eps`` (or any observed criterion beyond
    ``soft_hurt_tolerance``) rejects the candidate and logs the failure in
    ``state.rejection_ledger`` without mutating ``state``'s accepted trajectory.
    """
    tol = (
        state.soft_hurt_tolerance
        if soft_hurt_tolerance is None
        else float(soft_hurt_tolerance)
    )
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("soft_hurt_tolerance must be finite and non-negative")

    cand_map: dict[str, float] = {}
    if isinstance(candidate_observations, Mapping):
        for cid, rate in candidate_observations.items():
            cand_map[str(cid)] = _validate_obedience_rate(
                rate, label=f"candidate_observations[{cid!r}]"
            )
    else:
        for obs in candidate_observations:
            if obs.n_evaluated <= 0:
                continue
            cand_map[obs.criterion_id] = _validate_obedience_rate(
                obs.obedience_rate,
                label=f"candidate_observations[{obs.criterion_id!r}]",
            )

    per_hurt: dict[str, float] = {}
    regressed: list[str] = []
    pinned_regressed: list[str] = []

    for cid in sorted(state.items):
        if cid not in cand_map:
            continue
        baseline = state.get_baseline_obedience(cid)
        if baseline is None:
            continue
        hurt = max(0.0, baseline - cand_map[cid])
        per_hurt[cid] = hurt
        item = state.items[cid]
        threshold = state.pin_eps if item.pinned else max(state.pin_eps, tol)
        if hurt > threshold:
            regressed.append(cid)
            if item.pinned:
                pinned_regressed.append(cid)

    max_hurt = max(per_hurt.values(), default=0.0)
    if regressed:
        pinned_detail = (
            f" (including pinned: {', '.join(pinned_regressed)})"
            if pinned_regressed
            else ""
        )
        decision = SoftHurtDecision(
            accepted=False,
            regressed_criteria=tuple(regressed),
            pinned_regressed=tuple(pinned_regressed),
            max_hurt=max_hurt,
            per_criterion_hurt=per_hurt,
            reason=(
                f"rejected by Soft-HURT gate: regressed on {', '.join(regressed)}"
                f"{pinned_detail} (max_hurt={max_hurt:.4f})"
            ),
        )
        if record_rejection:
            state.rejection_ledger.record_rejection(
                step=state.step,
                candidate_id=candidate_id,
                decision=decision,
                candidate_summary=candidate_summary,
            )
        return decision

    return SoftHurtDecision(
        accepted=True,
        regressed_criteria=(),
        pinned_regressed=(),
        max_hurt=max_hurt,
        per_criterion_hurt=per_hurt,
        reason="accepted by Soft-HURT gate: zero criterion regressions",
    )


def prioritized_criteria(
    state: GuardChecklistState,
    *,
    top_k: int | None = None,
    include_pinned: bool = False,
) -> list[DirectionalRegret]:
    """Return criteria ordered by descending Directional Regret priority."""
    regrets = [
        state.get_regret(cid)
        for cid in state.items
        if include_pinned or not state.items[cid].pinned
    ]
    regrets.sort(key=lambda r: (-r.priority, -r.delta_hurt, -r.delta_gap, r.criterion_id))
    if top_k is not None:
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        return regrets[:top_k]
    return regrets


def render_checklist(
    state: GuardChecklistState,
    *,
    max_tokens: int | None = None,
    include_pinned: bool = True,
) -> str:
    """Render the active checklist strictly within the configured token cap.

    Preserves pinned criteria first (when ``include_pinned`` is True), then
    fills remaining token headroom with highest-priority unpinned criteria.
    Guaranteed to satisfy ``estimate_token_count(rendered) <= effective_cap``.
    """
    cap = state.max_tokens if max_tokens is None else int(max_tokens)
    if cap < 1:
        raise ValueError("max_tokens must be >= 1")
    if not state.items:
        return ""

    pinned_items = (
        sorted(
            (item for item in state.items.values() if item.pinned),
            key=lambda it: (it.added_at_step, it.criterion_id),
        )
        if include_pinned
        else []
    )
    unpinned_items = sorted(
        (item for item in state.items.values() if not item.pinned),
        key=lambda it: (-it.priority, it.added_at_step, it.criterion_id),
    )

    selected: list[ChecklistItem] = []
    for candidate in [*pinned_items, *unpinned_items]:
        trial = [*selected, candidate]
        rendered = _format_checklist_lines(trial)
        if estimate_token_count(rendered) <= cap:
            selected = trial
    return _format_checklist_lines(selected)
