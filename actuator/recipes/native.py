"""Strict manifests for host-owned native workflow stages.

The native host owns training, optimization, checkpointing, export, serving, and
evaluation.  These documents are the small boundary through which the workflow
verifies the bytes and measurements that host produced.  They intentionally do
not contain AHC decisions or an Actuator receipt.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    model_validator,
)

from actuator.actuators.export import ExportArtifact, inspect_artifact
from actuator.audit.evidence import digest_file
from actuator.eval.stats import (
    ALPHA,
    minimal_detectable_regression,
    paired_verdict_statistics,
    pass_is_resolvable,
    wilson_interval,
)


class NativeDocument(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        populate_by_name=True,
        serialize_by_alias=True,
    )


class PinnedPath(NativeDocument):
    """One file whose historical bytes are part of the workflow contract."""

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class ArtifactDescriptor(NativeDocument):
    """Historical identity of a model or tokenizer artifact."""

    path: str = Field(min_length=1)
    format: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    files: tuple[str, ...] = Field(min_length=1)


class NativeCommand(NativeDocument):
    """One explicit local process in the native host's own environment."""

    executable: str = Field(min_length=1)
    entrypoint: PinnedPath
    argv: tuple[str, ...]
    cwd: str = Field(min_length=1)
    env: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_environment(self):
        if any(not key for key in self.env):
            raise ValueError("native command environment names must be nonempty")
        return self


class NativeOperation(NativeDocument):
    """Consume a pinned completed result or invoke one native command."""

    result: PinnedPath | None = None
    command: NativeCommand | None = None

    @model_validator(mode="after")
    def _one_source(self):
        if (self.result is None) == (self.command is None):
            raise ValueError("native operation requires exactly one of result or command")
        return self


class NativeMetricRule(NativeDocument):
    """Frozen bounds applied by Actuator to host-measured metric values.

    ``change`` always means ``candidate - original reference``.  This keeps the
    rule independent of whether larger or smaller values are desirable.

    ``change_vs_input`` means ``candidate - the same-workflow prior stage's
    recorded metric``: the claim a sequential handoff actually
    makes, which cannot be frozen as a ``change_*`` bound because the prior
    stage's score is unknown at freeze time.  The ``change_*`` bounds, anchored
    on the original model, are the preservation floor and are never replaced by
    input-relative bounds — a ``change_vs_input_*`` rule binds a stage-over-stage claim
    *beside* the floor, never instead of it.
    """

    candidate_minimum: StrictInt | StrictFloat | None = None
    candidate_maximum: StrictInt | StrictFloat | None = None
    change_minimum: StrictInt | StrictFloat | None = None
    change_maximum: StrictInt | StrictFloat | None = None
    change_vs_input_minimum: StrictInt | StrictFloat | None = None
    change_vs_input_maximum: StrictInt | StrictFloat | None = None

    @model_validator(mode="after")
    def _has_bound(self):
        values = (
            self.candidate_minimum,
            self.candidate_maximum,
            self.change_minimum,
            self.change_maximum,
            self.change_vs_input_minimum,
            self.change_vs_input_maximum,
        )
        if all(value is None for value in values):
            raise ValueError("native metric rule must declare at least one bound")
        if any(value is not None and not math.isfinite(value) for value in values):
            raise ValueError("native metric bounds must be finite")
        if (
            self.candidate_minimum is not None
            and self.candidate_maximum is not None
            and self.candidate_minimum > self.candidate_maximum
        ):
            raise ValueError("candidate_minimum cannot exceed candidate_maximum")
        if (
            self.change_minimum is not None
            and self.change_maximum is not None
            and self.change_minimum > self.change_maximum
        ):
            raise ValueError("change_minimum cannot exceed change_maximum")
        if (
            self.change_vs_input_minimum is not None
            and self.change_vs_input_maximum is not None
            and self.change_vs_input_minimum > self.change_vs_input_maximum
        ):
            raise ValueError(
                "change_vs_input_minimum cannot exceed change_vs_input_maximum"
            )
        return self


class NativeEvaluator(NativeDocument):
    operation: NativeOperation
    workload: tuple[PinnedPath, ...] = Field(min_length=1)
    acceptance: dict[str, NativeMetricRule] = Field(min_length=1)


class NativeStage(NativeDocument):
    host: str = Field(min_length=1)
    run: NativeOperation
    config: tuple[PinnedPath, ...] = ()
    data: tuple[PinnedPath, ...] = ()
    evaluate: NativeEvaluator | None = None


class NativeControlReport(NativeDocument):
    """The host's declaration that an AHC controller was attached to its run.

    The host pins its own AHC audit log;
    the coordinator VERIFIES and records, never constructs — no AHC decision is
    manufactured on the native lane, only a hash-chained log the host already
    wrote is checked, exactly the coordinator's stance toward every other host
    artifact.  An absent ``control`` field means control was omitted.
    """

    mode: Literal["shadow", "guard", "active"]
    audit_log: PinnedPath
    controller_state: PinnedPath | None = None


class NativeRunResult(NativeDocument):
    schema_version: Literal["actuator.native-run/v1"] = Field(alias="schema")
    status: Literal["completed", "failed"]
    input_model: ArtifactDescriptor
    input_tokenizer: ArtifactDescriptor
    artifact_kind: Literal["deployment", "checkpoint"] | None = None
    artifact: ArtifactDescriptor | None = None
    tokenizer: ArtifactDescriptor | None = None
    evidence: tuple[PinnedPath, ...] = Field(min_length=1)
    resources: dict[str, StrictInt | StrictFloat | None] = Field(default_factory=dict)
    reason: str | None = None
    control: NativeControlReport | None = None

    @model_validator(mode="after")
    def _completed_shape(self):
        if any(
            isinstance(value, bool)
            or (value is not None and not math.isfinite(float(value)))
            for value in self.resources.values()
        ):
            raise ValueError("native resource measurements must be finite numbers or null")
        if self.status == "completed":
            if self.artifact_kind is None or self.artifact is None or self.tokenizer is None:
                raise ValueError(
                    "completed native run requires artifact_kind, artifact, and tokenizer"
                )
        elif not self.reason:
            raise ValueError("failed native run requires a reason")
        return self


class NativeEvaluationArm(NativeDocument):
    artifact: ArtifactDescriptor
    tokenizer: ArtifactDescriptor
    runtime: dict[str, Any] = Field(min_length=1)
    hardware: dict[str, Any] = Field(min_length=1)
    rendering: dict[str, Any] = Field(min_length=1)
    metrics: dict[str, StrictInt | StrictFloat | None]
    per_item: dict[str, tuple[StrictInt | StrictBool, ...]] | None = None
    """Optional per-metric item outcome vectors.

    Host aggregates carry no statistics Actuator could honestly invent; a host
    that also reports its per-item binary outcomes lets the qualifier attach
    exact paired statistics to the frozen change bounds.  Values are 0/1 (or
    booleans), one per evaluated item, in the evaluator's own frozen order."""

    @model_validator(mode="after")
    def _finite_values(self):
        if any(
            isinstance(value, bool)
            or (value is not None and not math.isfinite(value))
            for value in self.metrics.values()
        ):
            raise ValueError("native metric values must be finite numbers or null")
        if self.per_item is not None:
            for name, vector in self.per_item.items():
                if not name:
                    raise ValueError("per-item metric names must be nonempty")
                if not vector or any(int(value) not in (0, 1) for value in vector):
                    raise ValueError(
                        f"per-item vectors must be nonempty binary outcomes, "
                        f"got {name!r}: {list(vector)[:8]!r}"
                    )
        return self


class NativeEvaluationResult(NativeDocument):
    schema_version: Literal["actuator.native-evaluation/v1"] = Field(alias="schema")
    status: Literal["completed", "indeterminate", "failed"]
    reference: NativeEvaluationArm
    candidate: NativeEvaluationArm
    workload: tuple[PinnedPath, ...] = Field(min_length=1)
    evidence: tuple[PinnedPath, ...] = Field(min_length=1)
    reason: str | None = None

    @model_validator(mode="after")
    def _status_reason(self):
        if self.status != "completed" and not self.reason:
            raise ValueError("indeterminate or failed native evaluation requires a reason")
        return self


def resolve_path(value: str, *, base: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(base) / path
    return path.resolve()


def verify_pin(pin: PinnedPath, *, base: str | Path) -> Path:
    target = resolve_path(pin.path, base=base)
    if digest_file(target) != pin.sha256:
        raise ValueError(f"input identity changed: {target}")
    return target


def verify_artifact(
    descriptor: ArtifactDescriptor, *, base: str | Path
) -> ExportArtifact:
    target = resolve_path(descriptor.path, base=base)
    actual = inspect_artifact(target, format_name=descriptor.format)
    if actual.digest != descriptor.sha256 or actual.files != descriptor.files:
        raise ValueError(f"artifact identity changed: {target}")
    return actual


def read_native_run(path: str | Path) -> NativeRunResult:
    return NativeRunResult.model_validate(json.loads(Path(path).read_text()))


def read_native_evaluation(path: str | Path) -> NativeEvaluationResult:
    return NativeEvaluationResult.model_validate(json.loads(Path(path).read_text()))


#: Which count invalidates a point-pass on each change-bound class. A floor on
#: the change (``change_minimum``) is guarded against downward movement, so its
#: adverse items are the losses; a cap is guarded against upward movement, so
#: its adverse items are the gains. The exact McNemar test is symmetric in the
#: two tails, so one minimal-detectable arithmetic serves both.
_CHANGE_ADVERSE = {"change_minimum": "losses", "change_maximum": "gains"}


def _per_item_stats(
    report: NativeEvaluationResult, name: str
) -> dict[str, Any] | None:
    """Exact paired statistics when BOTH arms carry matching item vectors.

    On host-supplied aggregates Actuator cannot invent statistics;
    when the host reports the per-item outcomes behind a metric for both arms,
    the exact McNemar p and the paired delta CI attach additively.  The CI is
    in per-item fraction units — the host metric's own units are unknown here,
    so the statistics live under one ``per_item`` key rather than beside the
    metric-unit ``value``.  Absent or mismatched vectors mean declaration-grade
    behaviour.
    """
    reference = (report.reference.per_item or {}).get(name)
    candidate = (report.candidate.per_item or {}).get(name)
    if not reference or not candidate:
        return None
    stats = paired_verdict_statistics(reference, candidate, alpha=ALPHA)
    if stats is None:
        return None
    return {"n": len(reference), **stats}


def _fraction_unit_hits(arm: NativeEvaluationArm, name: str) -> int | None:
    """This arm's hit count when its reported metric IS its own per-item mean.

    The units are **verified, never assumed**: the host's two numbers state the
    relationship themselves, and an aggregate that reproduces ``hits / n``
    exactly is the per-item fraction.  Anything else — a percentage, a token
    F1, a latency — returns ``None``, and a bound in those units is never
    compared against an item count.  A bound-vs-MDD comparison would otherwise
    require unit assumptions; this measures instead of assuming, which is what
    makes the power rule executable on the native path.
    """
    vector = (arm.per_item or {}).get(name)
    value = arm.metrics.get(name)
    if not vector or value is None:
        return None
    hits = sum(int(item) for item in vector)
    if abs(float(value) - hits / len(vector)) > 1e-9:
        return None
    return hits


def _candidate_interval(
    arm: NativeEvaluationArm, name: str
) -> dict[str, Any] | None:
    """The Wilson interval for a ``candidate_*`` bound's own measured rate.

    **Frozen policy:** a ``candidate_*`` bound is
    absolute — a declared floor or ceiling on the candidate's own rate, not a
    comparison — so it carries **no resolvability demotion**.  There is no
    reference arm to resolve it against and no paired churn to hide anything
    in; the point verdict against the declared bound is exactly the claim the
    operator froze.  What the sample cannot carry is the *precision* of the
    measured rate, so the interval is recorded beside the verdict as the
    honesty annotation: ``candidate_minimum 98%`` passing at 0.984 on 256 items
    is a pass, and the published number is the rate with its interval.
    """
    hits = _fraction_unit_hits(arm, name)
    if hits is None:
        return None
    n = len(arm.per_item[name])
    low, high = wilson_interval(hits, n, alpha=ALPHA)
    return {
        "n": n, "hits": hits, "fraction": hits / n,
        "candidate_ci": [low, high], "alpha": ALPHA,
    }


def _attach_change_statistics(
    check: dict[str, Any],
    stats: Mapping[str, Any],
    *,
    report: NativeEvaluationResult,
    metric: str,
    field: str,
    bound: float,
    fraction_units: bool,
) -> None:
    """Attach one change bound's per-item block, and apply the power rule.

    Mutates ``check`` because the rule can change its status: a point-pass the
    instrument cannot resolve becomes ``indeterminate`` with the power reason,
    which is this qualifier's existing vocabulary for *the measurement does not
    decide this*.  A point ``not_qualified`` is never touched.
    """
    block = dict(stats)
    n = block["n"]
    if not fraction_units:
        hits = sum(int(item) for item in report.candidate.per_item[metric])
        check["reason"] = (
            f"{metric!r}: the host's reported value is not its own per-item mean "
            f"({hits}/{n} = {hits / n:.6g}), so the declared bound's width in "
            f"items is unknown and this verdict was not checked against what "
            f"the instrument can resolve; the exact statistics below are in "
            f"per-item fraction units"
        )
        check["per_item"] = block
        return
    block["bound_items"] = abs(bound) * n
    block["minimal_detectable_items"] = minimal_detectable_regression(
        n, block["discordant"], alpha=ALPHA
    )
    adverse = block[_CHANGE_ADVERSE[field]]
    if check["status"] == "qualified" and not pass_is_resolvable(
        bound_items=block["bound_items"],
        detectable=block["minimal_detectable_items"],
        adverse_items=adverse,
    ):
        check["status"] = "indeterminate"
        detectable = block["minimal_detectable_items"]
        resolution = (
            "no net movement of any size reaches significance at this discordance"
            if detectable is None
            else f"the smallest movement distinguishable from churn at alpha "
                 f"{ALPHA} is {detectable} items"
        )
        check["reason"] = (
            f"{metric!r} {field}: the bound is {block['bound_items']:g} of {n} "
            f"items, {block['discordant']} items changed between the arms "
            f"({adverse} of them against this bound) and {resolution}; a pass "
            f"this instrument cannot resolve is recorded as indeterminate with "
            f"its power reason, not as a measured result"
        )
    check["per_item"] = block


def qualify_native(
    report: NativeEvaluationResult,
    acceptance: Mapping[str, NativeMetricRule],
    *,
    input_metrics: Mapping[str, float | int | None] | None = None,
) -> dict[str, Any]:
    """Apply frozen workflow bounds to host measurements; trust no host pass bit.

    ``input_metrics`` are the same-workflow prior stage's recorded metrics, for
    ``change_vs_input_*`` rules.  A rule referencing them with no
    supplied value renders indeterminate with the reason — never a silent pass.

    **Statistics, and the frozen policy for each bound class.** Nothing
    below fires without per-item vectors from the host: an aggregates-only
    report's checks carry point verdicts and no statistics.

    * ``change_*`` with **both** arms' vectors: the exact paired statistics
      attach under ``per_item``, and when the host's own aggregates verify the
      metric to be the per-item fraction (:func:`_fraction_unit_hits`) the
      declared bound is also compared with what the instrument can resolve.
      A point-pass on a bound narrower than the smallest movement
      distinguishable from churn renders ``indeterminate`` with the power
      reason — the shared rule in ``actuator.eval.stats.pass_is_resolvable``,
      including its direction condition: **a pass with no adverse movement
      stands**. ``bound_items`` is ``|bound| x n`` for both signs, because a
      bound that *tolerates* movement and a bound that *requires* it both need
      the instrument to distinguish that many items from churn before a
      point-pass can establish them.
    * ``candidate_*`` with the candidate's vector: the Wilson interval on the
      measured rate, and **no demotion** — see :func:`_candidate_interval`.
    * ``change_vs_input_*``: no paired statistics exist. The vectors pair the
      candidate with the *reference* arm, and this bound compares it with a
      different stage's aggregate; inventing a statistic across that seam is
      exactly what the per-item rule forbids.
    * A metric whose aggregate is not its own per-item mean keeps its point
      verdict and records why the resolvability comparison was not made, so a
      percentage-scaled or unit-unknown metric says so instead of silently
      skipping the rule.
    """

    checks: list[dict[str, Any]] = []
    for name, rule in acceptance.items():
        reference = report.reference.metrics.get(name)
        candidate = report.candidate.metrics.get(name)
        change = (
            candidate - reference
            if candidate is not None and reference is not None
            else None
        )
        input_value = None if input_metrics is None else input_metrics.get(name)
        change_vs_input = (
            candidate - input_value
            if candidate is not None and input_value is not None
            else None
        )
        stats = _per_item_stats(report, name)
        paired_fractions = (
            stats is not None
            and _fraction_unit_hits(report.reference, name) is not None
            and _fraction_unit_hits(report.candidate, name) is not None
        )
        candidate_interval = _candidate_interval(report.candidate, name)
        for field, observed, bound, comparison in (
            ("candidate_minimum", candidate, rule.candidate_minimum, "minimum"),
            ("candidate_maximum", candidate, rule.candidate_maximum, "maximum"),
            ("change_minimum", change, rule.change_minimum, "minimum"),
            ("change_maximum", change, rule.change_maximum, "maximum"),
            (
                "change_vs_input_minimum",
                change_vs_input,
                rule.change_vs_input_minimum,
                "minimum",
            ),
            (
                "change_vs_input_maximum",
                change_vs_input,
                rule.change_vs_input_maximum,
                "maximum",
            ),
        ):
            if bound is None:
                continue
            passed = observed is not None and (
                observed >= bound if comparison == "minimum" else observed <= bound
            )
            check = {
                "metric": name,
                "field": field,
                "value": observed,
                "bound": bound,
                "status": (
                    "indeterminate"
                    if observed is None
                    else "qualified" if passed else "not_qualified"
                ),
            }
            if (
                field.startswith("change_vs_input")
                and observed is None
                and candidate is not None
            ):
                check["reason"] = (
                    f"no prior-stage input metric was supplied for {name!r}; a "
                    f"change_vs_input bound needs the same-workflow prior "
                    f"stage's recorded value"
                )
            if stats is not None and field in _CHANGE_ADVERSE:
                _attach_change_statistics(
                    check, stats, report=report, metric=name, field=field,
                    bound=bound, fraction_units=paired_fractions,
                )
            elif candidate_interval is not None and field in (
                "candidate_minimum", "candidate_maximum"
            ):
                check["per_item"] = candidate_interval
            checks.append(check)

    states = {check["status"] for check in checks}
    status = (
        "failed"
        if report.status == "failed"
        else "indeterminate"
        if report.status == "indeterminate"
        else "not_qualified"
        if "not_qualified" in states
        else "indeterminate"
        if "indeterminate" in states
        else "qualified"
    )
    return {
        "status": status,
        "checks": checks,
        "metrics": {
            name: {
                "reference": report.reference.metrics.get(name),
                "candidate": value,
            }
            for name in acceptance
            for value in (report.candidate.metrics.get(name),)
        },
        "acceptance": {
            name: rule.model_dump(mode="json") for name, rule in acceptance.items()
        },
        "reason": report.reason,
    }


__all__ = [
    "ArtifactDescriptor",
    "NativeCommand",
    "NativeControlReport",
    "NativeEvaluationArm",
    "NativeEvaluationResult",
    "NativeEvaluator",
    "NativeMetricRule",
    "NativeOperation",
    "NativeRunResult",
    "NativeStage",
    "PinnedPath",
    "qualify_native",
    "read_native_evaluation",
    "read_native_run",
    "resolve_path",
    "verify_artifact",
    "verify_pin",
]
