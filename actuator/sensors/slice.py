"""Per-group accuracy gap sensor, a fairness metric.

The scalar is ``overall_accuracy - worst_group_accuracy``.  Group-level values
ride in :class:`~actuator.sensors.base.Measurement.meta`; collapsing them before
the audit boundary would make a gap impossible to diagnose.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.sensors.base import Measurement

__all__ = ["SliceContext", "SliceMetrics", "SliceSensor", "compute_slice_metrics"]


@dataclass(frozen=True)
class SliceMetrics:
    overall_accuracy: float
    group_accuracy: dict[str, float]
    worst_group_accuracy: float
    gap: float


def compute_slice_metrics(
    predictions: Sequence[Any], labels: Sequence[Any], groups: Sequence[Hashable]
) -> SliceMetrics:
    """Compute the overall-minus-worst-group gap without a numpy dependency."""
    if not predictions or not (len(predictions) == len(labels) == len(groups)):
        raise ValueError(
            "predictions, labels and groups must have the same non-zero length; "
            f"got {len(predictions)}, {len(labels)}, {len(groups)}"
        )
    correct = [prediction == label for prediction, label in zip(predictions, labels)]
    buckets: dict[str, list[bool]] = {}
    for group, hit in zip(groups, correct):
        buckets.setdefault(str(group), []).append(hit)
    group_accuracy = {
        group: sum(hits) / len(hits) for group, hits in sorted(buckets.items())
    }
    overall = sum(correct) / len(correct)
    worst = min(group_accuracy.values())
    return SliceMetrics(
        overall_accuracy=float(overall),
        group_accuracy=group_accuracy,
        worst_group_accuracy=float(worst),
        gap=float(overall - worst),
    )


@dataclass(frozen=True)
class SliceContext:
    predictions: Sequence[Any]
    labels: Sequence[Any]
    groups: Sequence[Hashable]


@dataclass
class SliceSensor:
    name: str = "slice.gap"
    reduce: str = "rank0"

    def measure(self, ctx: SliceContext, step: int) -> Measurement:
        result = compute_slice_metrics(ctx.predictions, ctx.labels, ctx.groups)
        return Measurement(
            name=self.name,
            value=result.gap,
            as_of_step=int(step),
            reduce=self.reduce,
            meta={
                "overall_accuracy": result.overall_accuracy,
                "worst_group_accuracy": result.worst_group_accuracy,
                "group_accuracy": result.group_accuracy,
                "definition": "overall_accuracy - worst_group_accuracy",
            },
        )
