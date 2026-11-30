"""Fail-closed evidence-run protocol.

This module does not run a benchmark. It freezes the facts a benchmark must
declare before results exist, proves the arms are comparable, and adjudicates
only results that match that frozen declaration. It is stdlib-only so the
protocol can gate a run before a model or trainer stack is imported.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from actuator.errors import ActuatorRefusal

__all__ = [
    "ArmResources",
    "EvidenceProtocolError",
    "EvidenceRunProtocol",
    "EvidenceVerdict",
    "FixedBudgetArmResources",
    "KillCriterion",
    "SaturationCriterion",
    "assert_matched_arms",
]


class EvidenceProtocolError(ActuatorRefusal, ValueError):
    """The run cannot support a comparison under the frozen protocol."""


def _whole(name: str, value: Any, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvidenceProtocolError(f"{name} must be an integer, got {value!r}")
    minimum = 1 if positive else 0
    if value < minimum:
        raise EvidenceProtocolError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class ArmResources:
    """The four quantities every comparison arm must match, and the digest of the
    data the arm trains on: equal token budgets over different rows are not matched
    arms."""

    name: str
    parameter_count: int
    flops: int
    token_budget: int
    seeds: tuple[int, ...]
    data_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if not self.name:
            raise EvidenceProtocolError("an evidence arm needs a non-empty name")
        _whole("parameter_count", self.parameter_count, positive=True)
        _whole("flops", self.flops, positive=True)
        _whole("token_budget", self.token_budget, positive=True)
        if not self.seeds:
            raise EvidenceProtocolError(f"arm {self.name!r} needs at least one seed")
        for seed in self.seeds:
            _whole("seeds", seed)
        if len(set(self.seeds)) != len(self.seeds):
            raise EvidenceProtocolError(
                f"arm {self.name!r} repeats a seed; repeated trials are not new seeds"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "parameter_count": self.parameter_count,
            "flops": self.flops,
            "token_budget": self.token_budget,
            "seeds": self.seeds,
            "data_sha256": self.data_sha256,
        }


@dataclass(frozen=True)
class FixedBudgetArmResources:
    """One arm under a frozen schedule of named training opportunities."""

    name: str
    parameter_count: int
    seeds: tuple[int, ...]
    opportunity_schedule: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if not self.name:
            raise EvidenceProtocolError("an evidence arm needs a non-empty name")
        _whole("parameter_count", self.parameter_count, positive=True)
        if not self.seeds:
            raise EvidenceProtocolError(f"arm {self.name!r} needs at least one seed")
        for seed in self.seeds:
            _whole("seeds", seed)
        if len(set(self.seeds)) != len(self.seeds):
            raise EvidenceProtocolError(
                f"arm {self.name!r} repeats a seed; repeated trials are not new seeds"
            )

        schedule: list[tuple[str, int]] = []
        for pair in self.opportunity_schedule:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise EvidenceProtocolError(
                    "opportunity_schedule entries must be (name, count) pairs"
                )
            opportunity, count = pair
            if not isinstance(opportunity, str) or not opportunity:
                raise EvidenceProtocolError(
                    "opportunity_schedule names must be non-empty strings"
                )
            _whole(
                f"opportunity_schedule[{opportunity!r}]", count, positive=True
            )
            schedule.append((opportunity, count))
        if not schedule:
            raise EvidenceProtocolError(
                f"arm {self.name!r} needs a non-empty opportunity_schedule"
            )
        names = [name for name, _count in schedule]
        if len(set(names)) != len(names):
            raise EvidenceProtocolError(
                f"arm {self.name!r} repeats opportunity names: {names}"
            )
        object.__setattr__(self, "opportunity_schedule", tuple(schedule))

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "parameter_count": self.parameter_count,
            "seeds": self.seeds,
            "opportunity_schedule": self.opportunity_schedule,
        }


def assert_matched_arms(arms: Sequence[ArmResources]) -> None:
    """Refuse unless parameter count, FLOPs, tokens, seeds and data match exactly."""
    frozen = tuple(arms)
    if len(frozen) < 2:
        raise EvidenceProtocolError(
            f"a comparison needs at least two arms, got {len(frozen)}"
        )
    names = [arm.name for arm in frozen]
    if len(set(names)) != len(names):
        raise EvidenceProtocolError(f"evidence arm names must be unique, got {names}")
    reference = frozen[0]
    for arm in frozen[1:]:
        for field in ("parameter_count", "flops", "token_budget", "seeds", "data_sha256"):
            expected = getattr(reference, field)
            actual = getattr(arm, field)
            if actual != expected:
                raise EvidenceProtocolError(
                    f"arm parity failed for {field}: {reference.name!r} has "
                    f"{expected!r}, {arm.name!r} has {actual!r}. The run is refused "
                    "before a comparison verdict exists."
                )


def _assert_fixed_budget_arms(arms: Sequence[FixedBudgetArmResources]) -> None:
    frozen = tuple(arms)
    if len(frozen) < 2:
        raise EvidenceProtocolError(
            f"a comparison needs at least two arms, got {len(frozen)}"
        )
    names = [arm.name for arm in frozen]
    if len(set(names)) != len(names):
        raise EvidenceProtocolError(f"evidence arm names must be unique, got {names}")
    reference = frozen[0]
    for arm in frozen[1:]:
        for field in ("parameter_count", "seeds", "opportunity_schedule"):
            expected = getattr(reference, field)
            actual = getattr(arm, field)
            if actual != expected:
                raise EvidenceProtocolError(
                    f"fixed-budget parity failed for {field}: {reference.name!r} "
                    f"has {expected!r}, {arm.name!r} has {actual!r}. The run is "
                    "refused before a comparison verdict exists."
                )


def _require_sha256(name: str, value: str | None) -> None:
    if not isinstance(value, str) or not value.startswith("sha256:"):
        raise EvidenceProtocolError(
            f"{name} must use canonical sha256:<64 lowercase hex> identity"
        )
    digest = value.removeprefix("sha256:")
    if len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise EvidenceProtocolError(
            f"{name} must use canonical sha256:<64 lowercase hex> identity"
        )


@dataclass(frozen=True)
class KillCriterion:
    """One pre-result condition that kills an evidence run."""

    name: str
    arm: str
    metric: str
    op: str
    threshold: float

    _OPS: ClassVar[Mapping[str, Any]] = {
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "==": operator.eq,
    }

    def __post_init__(self) -> None:
        if not self.name or not self.arm or not self.metric:
            raise EvidenceProtocolError(
                "a kill criterion needs non-empty name, arm and metric"
            )
        if self.op not in self._OPS:
            raise EvidenceProtocolError(
                f"kill criterion {self.name!r} has op {self.op!r}; "
                f"expected one of {sorted(self._OPS)}"
            )
        if not math.isfinite(float(self.threshold)):
            raise EvidenceProtocolError(
                f"kill criterion {self.name!r} has non-finite threshold"
            )

    def triggered_by(self, value: float) -> bool:
        return bool(self._OPS[self.op](value, self.threshold))


@dataclass(frozen=True)
class SaturationCriterion:
    """The frozen definition of a baseline too saturated to compare against."""

    metric: str
    maximum: float
    tolerance: float = 0.0

    def __post_init__(self) -> None:
        if not self.metric:
            raise EvidenceProtocolError("a saturation criterion needs a metric")
        if not math.isfinite(float(self.maximum)):
            raise EvidenceProtocolError("saturation maximum must be finite")
        if not math.isfinite(float(self.tolerance)) or self.tolerance < 0.0:
            raise EvidenceProtocolError("saturation tolerance must be finite and >= 0")

    def saturated(self, value: float) -> bool:
        return value >= self.maximum - self.tolerance


@dataclass(frozen=True)
class EvidenceVerdict:
    status: str
    reason: str
    valid: bool
    triggered: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "valid": self.valid,
            "triggered": list(self.triggered),
        }


@dataclass(frozen=True)
class EvidenceRunProtocol:
    """A comparison declaration that cannot be changed once results are visible."""

    arms: tuple[ArmResources | FixedBudgetArmResources, ...]
    baseline_arm: str
    kill_criteria: tuple[KillCriterion, ...]
    saturation: SaturationCriterion
    comparison_mode: str = "matched_arms"
    starting_point_digest: str | None = None
    workload_digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "arms", tuple(self.arms))
        object.__setattr__(self, "kill_criteria", tuple(self.kill_criteria))
        if not isinstance(self.saturation, SaturationCriterion):
            raise EvidenceProtocolError(
                "saturation must be a frozen SaturationCriterion"
            )
        if any(
            not isinstance(criterion, KillCriterion)
            for criterion in self.kill_criteria
        ):
            raise EvidenceProtocolError(
                "every kill_criteria entry must be a frozen KillCriterion"
            )
        if self.comparison_mode == "matched_arms":
            if any(not isinstance(arm, ArmResources) for arm in self.arms):
                raise EvidenceProtocolError(
                    "matched_arms requires every arm to be a frozen ArmResources"
                )
            assert_matched_arms(self.arms)
        elif self.comparison_mode == "fixed_budget":
            if any(
                not isinstance(arm, FixedBudgetArmResources) for arm in self.arms
            ):
                raise EvidenceProtocolError(
                    "fixed_budget requires every arm to be a frozen "
                    "FixedBudgetArmResources"
                )
            _require_sha256("starting_point_digest", self.starting_point_digest)
            _require_sha256("workload_digest", self.workload_digest)
            _assert_fixed_budget_arms(self.arms)
        else:
            raise EvidenceProtocolError(
                f"unsupported comparison_mode {self.comparison_mode!r}; expected "
                "'matched_arms' or 'fixed_budget'"
            )
        arm_names = {arm.name for arm in self.arms}
        if self.baseline_arm not in arm_names:
            raise EvidenceProtocolError(
                f"baseline arm {self.baseline_arm!r} is not one of "
                f"{[arm.name for arm in self.arms]}"
            )
        if not self.kill_criteria:
            raise EvidenceProtocolError(
                "kill_criteria must be non-empty and frozen before results exist"
            )
        unknown = sorted(
            {criterion.arm for criterion in self.kill_criteria} - arm_names
        )
        if unknown:
            raise EvidenceProtocolError(
                f"kill criteria name unknown arm(s) {unknown}; all criteria must bind "
                "to the frozen arm table"
            )
        names = [criterion.name for criterion in self.kill_criteria]
        if len(set(names)) != len(names):
            raise EvidenceProtocolError(
                f"kill criterion names must be unique, got {names}"
            )

    @classmethod
    def freeze(
        cls,
        *,
        arms: Sequence[ArmResources],
        baseline_arm: str,
        kill_criteria: Sequence[KillCriterion],
        saturation: SaturationCriterion,
    ) -> EvidenceRunProtocol:
        """Validate and freeze the protocol without accepting any result payload."""
        frozen_arms = tuple(arms)
        frozen_criteria = tuple(kill_criteria)
        return cls(frozen_arms, baseline_arm, frozen_criteria, saturation)

    @classmethod
    def freeze_fixed_budget(
        cls,
        *,
        arms: Sequence[FixedBudgetArmResources],
        baseline_arm: str,
        kill_criteria: Sequence[KillCriterion],
        saturation: SaturationCriterion,
        starting_point_digest: str,
        workload_digest: str,
    ) -> EvidenceRunProtocol:
        """Freeze equal named opportunities without asserting realized compute parity."""
        return cls(
            arms=tuple(arms),
            baseline_arm=baseline_arm,
            kill_criteria=tuple(kill_criteria),
            saturation=saturation,
            comparison_mode="fixed_budget",
            starting_point_digest=starting_point_digest,
            workload_digest=workload_digest,
        )

    def adjudicate(
        self, results: Mapping[str, Mapping[str, float]]
    ) -> EvidenceVerdict:
        """Adjudicate against the frozen protocol; never infer missing facts."""
        expected = {arm.name for arm in self.arms}
        actual = set(results)
        if actual != expected:
            raise EvidenceProtocolError(
                f"result arms {sorted(actual)} do not exactly match the frozen arms "
                f"{sorted(expected)}"
            )
        required: dict[str, set[str]] = {
            self.baseline_arm: {self.saturation.metric}
        }
        for criterion in self.kill_criteria:
            required.setdefault(criterion.arm, set()).add(criterion.metric)
        normalized: dict[str, dict[str, float]] = {}
        for arm, metrics in results.items():
            normalized[arm] = {}
            for metric in required.get(arm, ()):
                if metric not in metrics:
                    raise EvidenceProtocolError(
                        f"result arm {arm!r} is missing required metric {metric!r}"
                    )
                raw = metrics[metric]
                if isinstance(raw, bool):
                    raise EvidenceProtocolError(
                        f"result {arm}.{metric} must be a finite number, got {raw!r}"
                    )
                value = float(raw)
                if not math.isfinite(value):
                    raise EvidenceProtocolError(
                        f"result {arm}.{metric} must be finite, got {raw!r}"
                    )
                normalized[arm][metric] = value

        baseline = normalized[self.baseline_arm][self.saturation.metric]
        if self.saturation.saturated(baseline):
            return EvidenceVerdict(
                status="invalid",
                reason=(
                    f"baseline arm {self.baseline_arm!r} is saturated on "
                    f"{self.saturation.metric!r} ({baseline:g} >= "
                    f"{self.saturation.maximum - self.saturation.tolerance:g}); "
                    "no comparative verdict is valid"
                ),
                valid=False,
            )

        triggered = tuple(
            criterion.name
            for criterion in self.kill_criteria
            if criterion.triggered_by(normalized[criterion.arm][criterion.metric])
        )
        if triggered:
            return EvidenceVerdict(
                status="killed",
                reason=f"frozen kill criteria triggered: {list(triggered)}",
                valid=False,
                triggered=triggered,
            )
        reason = (
            "arm parity held, baseline was not saturated, and no kill criterion fired"
            if self.comparison_mode == "matched_arms"
            else "fixed opportunity parity held (not FLOP parity), baseline was not "
            "saturated, and no kill criterion fired"
        )
        return EvidenceVerdict(
            status="eligible",
            reason=reason,
            valid=True,
        )
