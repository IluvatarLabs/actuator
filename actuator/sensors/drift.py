"""Hidden-state drift against a cached frozen reference on frozen probes.

One computation serves both the differentiable anchor loss
(:func:`hidden_state_drift`) and the detached sensor (:class:`HiddenStateDriftSensor`).

**The metric is named ``mse``, not ``l2``.** The operation is ``F.mse_loss`` — a
*mean squared error*, not an L2 norm. The two differ by a square root and by the
reduction, so "L2" would be the wrong word. A recipe names it
``sensor: probe.drift/mse``.

**The evidence for this sensor is weak.** Its validity as a predictor has not been
established on this code; qualify it on your own runs. Actuator's own qualification
gate requires ``min_n = 10`` (:mod:`actuator.sensors.qualify`, ``DEFAULT_MIN_N``)
before a sensor may authorize steering. That is not a reason to drop the sensor — it
is the reason the gate exists, applied to this sensor too.

**The NaN policy: never 0.0.** A guard that replaced non-finite drift with
``torch.tensor(0.0, requires_grad=True)`` would make a broken sensor and a flawless
run produce byte-identical records: this is a *preservation* loss, and zero drift
is the signature of a perfectly preserved model. So this module never returns 0.0,
here or anywhere. Instead:

* the **sensor** path reports a non-finite :class:`~actuator.sensors.base.Measurement`
  (value ``nan``) with ``meta["non_finite"] = True`` and a ``cause``, which lets
  the graph's own ``actuator.core.graph.NonFinitePolicy.HOLD`` hold the stage and
  record it at the stage boundary — machinery that already exists and that a
  silent zero would bypass entirely;
* the **differentiable** anchor-loss path *propagates* the non-finite value
  unchanged. No guard, no substitution, no new exception type: propagation is the
  null action.

**Load-bearing details.** ``.float()`` upcast on both sides; mean over layers
first, then mean over probes; the reference cache resident on **CPU**; and the
cache indexed **positionally** — outer list index is the layer, inner row index is
the probe, never a dict keyed by probe identity. Because the indexing is
positional, **probe ordering is part of the contract**, which
``tests/sensors/test_drift.py`` pins.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.nn.functional as F

from actuator.sensors.base import Measurement

__all__ = [
    "DriftContext",
    "DriftMetric",
    "DriftResult",
    "HiddenStateDriftSensor",
    "ReferenceCache",
    "hidden_state_drift",
]


class DriftMetric(str, Enum):
    """How a probe's hidden state is compared with its reference.

    There is deliberately no ``L2`` member: the operation is a mean squared error,
    and an ``L2`` alias would carry the wrong name.
    """

    MSE = "mse"
    """``F.mse_loss``. The default."""

    COSINE = "cosine"
    """``(1 - cosine_similarity).mean()``."""


@dataclass(frozen=True)
class ReferenceCache:
    """The frozen reference's probe tensors, positionally indexed and CPU-resident.

    ``layers[layer_idx][probe_idx]`` — a positional layout. ``probe_ids`` is carried
    for the audit record **only**: it never participates in lookup, because the
    indexing is positional, so probe ordering is part of the contract.

    **:attr:`logits` is a field here rather than a second class because a run has
    one reference-caching path.** A preservation PV that is KL to a frozen
    reference on the same frozen probes needs a frozen snapshot with the same three
    properties this class already enforces — detached, on CPU, positional against
    ``probe_ids`` — and a sibling container would be a second place for those three
    invariants to be stated and a second place for them to drift. What differs is
    which tensor is snapshotted, so that is what the field is.

    At least one of ``layers`` / ``logits`` must be present. A cache holding only
    logits is legal (a probe-KL sensor never asks for hidden states, and
    ``output_hidden_states=True`` on a full vocabulary is not free);
    :func:`hidden_state_drift` refuses one by name rather than by an index error.
    """

    layers: tuple[torch.Tensor, ...]
    probe_ids: tuple[str, ...]
    logits: torch.Tensor | None = None
    """``(n_probes, seq, vocab)`` from the same frozen forward, or ``None``.

    Consumed by the distillation adapter (:mod:`actuator.adapters.trl.distill`), which
    hands it to the masked-KL kernel as ``reference_logits``. Not a second kernel and
    not a second cache: one snapshot, read by whichever sensor a recipe declared."""

    def __post_init__(self) -> None:
        if not self.layers and self.logits is None:
            raise ValueError(
                "a ReferenceCache needs at least one layer or a logits tensor; an "
                "empty snapshot is a reference to nothing"
            )
        counts = {int(t.shape[0]) for t in self.layers}
        if self.logits is not None:
            counts.add(int(self.logits.shape[0]))
        if len(counts) != 1:
            raise ValueError(
                f"every cached tensor must hold the same number of probes, got row "
                f"counts {sorted(counts)}"
            )
        n_probes = counts.pop()
        if len(self.probe_ids) != n_probes:
            raise ValueError(
                f"probe_ids has {len(self.probe_ids)} entries but the cache holds "
                f"{n_probes} probes; ordering is positional and must line up"
            )
        off_cpu = [i for i, t in enumerate(self.layers) if t.device.type != "cpu"]
        if off_cpu:
            raise ValueError(
                f"the reference cache must be CPU-resident; layers {off_cpu} are not"
            )
        if self.logits is not None and self.logits.device.type != "cpu":
            raise ValueError(
                "the reference cache must be CPU-resident; the logits tensor is not"
            )

    @classmethod
    def from_hidden_states(
        cls,
        layers: Sequence[torch.Tensor],
        *,
        probe_ids: Sequence[str],
        logits: torch.Tensor | None = None,
    ) -> ReferenceCache:
        """Detach, move to CPU, and freeze. The only sanctioned way to build one."""
        moved = tuple(t.detach().to("cpu") for t in layers)
        frozen = None if logits is None else logits.detach().to("cpu")
        return cls(layers=moved, probe_ids=tuple(probe_ids), logits=frozen)

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def n_probes(self) -> int:
        if self.layers:
            return int(self.layers[0].shape[0])
        assert self.logits is not None  # guaranteed by __post_init__
        return int(self.logits.shape[0])


@dataclass(frozen=True)
class DriftResult:
    """A drift computation, with its per-probe decomposition kept.

    ``per_probe`` is not decoration: because the cache is positional, a reordered
    probe set produces a plausible mean over wrong pairings, and the attribution
    is the only place that shows it.
    """

    value: torch.Tensor
    per_probe: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class DriftContext:
    """What :class:`HiddenStateDriftSensor` reads.

    ``probe_hidden[probe_idx][layer_idx]`` is a ``(1, ...)`` tensor lining up with
    ``ReferenceCache.layers[layer_idx][probe_idx:probe_idx + 1]``. The outer index
    is the probe and the inner is the layer — the transpose of the cache.
    """

    probe_hidden: Sequence[Sequence[torch.Tensor]]


def hidden_state_drift(
    probe_hidden: Sequence[Sequence[torch.Tensor]],
    reference: ReferenceCache,
    *,
    metric: DriftMetric = DriftMetric.MSE,
    device: torch.device | str | None = None,
) -> DriftResult:
    """Mean drift of the probes' hidden states from their frozen reference.

    Differentiable: this is the anchor-loss entry point. Non-finite values
    **propagate**; see the module docstring for why there is no guard.

    Reduction order is load-bearing: mean over layers within a probe, then mean over
    probes.

    Args:
        probe_hidden: ``probe_hidden[probe][layer]``, each ``(1, ...)``.
        reference: the CPU-resident, positionally-indexed cache.
        metric: :attr:`DriftMetric.MSE` (default) or :attr:`DriftMetric.COSINE`.
        device: where to run the comparison; defaults to the current tensors'
            device. The reference rows are moved per-probe, so the cache itself
            stays on CPU.

    Raises:
        ValueError: if the probe or layer counts disagree with the cache.
    """
    if not reference.layers:
        raise ValueError(
            "this reference cache holds no hidden states — it was snapshotted for a "
            "logits-only sensor (a probe-KL). Hidden-state drift "
            "cannot be computed from it, and computing something else from it and "
            "calling it drift is the ambiguity one cache exists to prevent."
        )
    n_probes = len(probe_hidden)
    if n_probes != reference.n_probes:
        raise ValueError(
            f"got {n_probes} probes but the reference cache holds {reference.n_probes}; "
            f"indexing is positional, so a mismatch cannot be reconciled"
        )
    if n_probes == 0:
        raise ValueError("need at least one probe to measure drift")

    first = probe_hidden[0][0] if probe_hidden[0] else None
    if first is None:
        raise ValueError("probe 0 has no layers")
    target = torch.device(device) if device is not None else first.device

    per_probe: list[torch.Tensor] = []

    for probe_idx, layers in enumerate(probe_hidden):
        if len(layers) != reference.n_layers:
            raise ValueError(
                f"probe {probe_idx} has {len(layers)} layers but the reference cache "
                f"holds {reference.n_layers}"
            )

        probe_drift = torch.zeros((), device=target)
        for layer_idx, current in enumerate(layers):
            ref = reference.layers[layer_idx][probe_idx : probe_idx + 1].to(target)
            if metric is DriftMetric.MSE:
                probe_drift = probe_drift + F.mse_loss(current.float(), ref.float())
            else:
                cos_sim = F.cosine_similarity(current.float(), ref.float(), dim=-1)
                probe_drift = probe_drift + (1.0 - cos_sim).mean()

        probe_drift = probe_drift / len(layers)
        per_probe.append(probe_drift)

    accumulated = per_probe[0]
    for probe_drift in per_probe[1:]:
        accumulated = accumulated + probe_drift
    return DriftResult(value=accumulated / n_probes, per_probe=tuple(per_probe))


@dataclass
class HiddenStateDriftSensor:
    """Detached drift as a :class:`~actuator.sensors.base.Sensor`.

    Reports a **non-finite** ``Measurement`` when the drift is not finite. It
    never substitutes ``0.0`` — see the module docstring for the NaN policy and
    its WHY.
    """

    reference: ReferenceCache
    metric: DriftMetric = DriftMetric.MSE
    name: str = "probe/drift"
    """The **wire** name, which is what a Measurement is stamped with.

    ``probe/drift`` is the wire spelling, the one the host, the audit and the
    receipt use; the registry spelling, ``probe.drift/mse``, is what a recipe
    writes. A third spelling would give the two-namespace grammar something to
    drift against."""

    reduce: str = "mean"
    device: torch.device | str | None = None
    meta_extra: Mapping[str, Any] = field(default_factory=dict)

    def measure(self, ctx: DriftContext, step: int) -> Measurement:
        with torch.no_grad():
            result = hidden_state_drift(
                ctx.probe_hidden, self.reference, metric=self.metric, device=self.device
            )
            value = float(result.value.item())
            per_probe = tuple(float(p.item()) for p in result.per_probe)

        meta: dict[str, Any] = {
            "metric": self.metric.value,
            "n_probes": self.reference.n_probes,
            "n_layers": self.reference.n_layers,
            "per_probe": per_probe,
            "probe_ids": self.reference.probe_ids,
            **dict(self.meta_extra),
        }
        if not math.isfinite(value):
            meta["non_finite"] = True
            meta["cause"] = (
                "non-finite hidden state or reference; reported rather than "
                "replaced with 0.0"
            )
            # Normalize +/-inf to nan so the recorded value cannot be mistaken for
            # a very large but real drift. The flag carries the detail.
            value = float("nan")

        return Measurement(
            name=self.name,
            value=value,
            as_of_step=int(step),
            reduce=self.reduce,
            meta=meta,
        )
