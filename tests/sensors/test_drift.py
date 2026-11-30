"""Hidden-state drift against a cached frozen reference.

Two tests here exist to pin decisions that are invisible in the returned scalar:

* :func:`test_probe_ordering_is_load_bearing` — the reference cache is indexed
  *positionally*, so a reordered probe set silently compares probe *i* against
  probe *j*'s reference. The mean can even stay similar while every per-probe
  attribution is wrong, which is why the assertion is on the attribution.
* :func:`test_non_finite_yields_nan_measurement_not_zero` — the regression test
  for this module's NaN policy: never ``0.0``.

Synthetic tensors only; nothing here loads a model.
"""

from __future__ import annotations

import math
from itertools import pairwise

import pytest
import torch

from actuator.sensors.drift import (
    DriftContext,
    DriftMetric,
    HiddenStateDriftSensor,
    ReferenceCache,
    hidden_state_drift,
)


def _cache(n_probes: int = 2, n_layers: int = 2, hidden: int = 4) -> ReferenceCache:
    torch.manual_seed(0)
    layers = [torch.randn(n_probes, hidden) for _ in range(n_layers)]
    ids = tuple(f"probe-{i}" for i in range(n_probes))
    return ReferenceCache.from_hidden_states(layers, probe_ids=ids)


def _current_from(cache: ReferenceCache) -> list[list[torch.Tensor]]:
    """Rebuild the per-probe / per-layer view that matches the cache exactly."""
    return [
        [cache.layers[layer][probe : probe + 1].clone() for layer in range(cache.n_layers)]
        for probe in range(cache.n_probes)
    ]


# ---------------------------------------------------------------------------
# The metric
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", [DriftMetric.MSE, DriftMetric.COSINE])
def test_drift_increases_monotonically_with_perturbation(metric: DriftMetric) -> None:
    cache = _cache()
    torch.manual_seed(7)
    direction = [
        [torch.randn_like(t) for t in probe_layers] for probe_layers in _current_from(cache)
    ]

    values = []
    for scale in (0.0, 0.25, 0.5, 1.0, 2.0):
        current = [
            [
                base + scale * step
                for base, step in zip(probe_layers, direction[probe], strict=True)
            ]
            for probe, probe_layers in enumerate(_current_from(cache))
        ]
        values.append(hidden_state_drift(current, cache, metric=metric).value.item())

    assert all(a < b for a, b in pairwise(values))


# ---------------------------------------------------------------------------
# Positional indexing is load-bearing
# ---------------------------------------------------------------------------


def test_probe_ordering_is_load_bearing() -> None:
    """Permuting the probe order changes the per-probe attribution.

    The cache is a list of per-layer tensors indexed by position
    (``layers[layer_idx][probe_idx:probe_idx + 1]``), not a dict keyed by probe id.
    Nothing in the data structure can detect a reordering, so the ordering is part
    of the contract and this test is the thing that fails if someone shuffles it.
    """
    cache = _cache(n_probes=2)
    current = _current_from(cache)
    perturbed = [
        [t + 1.0 for t in current[0]],
        [t + 4.0 for t in current[1]],
    ]

    in_order = hidden_state_drift(perturbed, cache, metric=DriftMetric.MSE)
    swapped = hidden_state_drift(list(reversed(perturbed)), cache, metric=DriftMetric.MSE)

    a = [p.item() for p in in_order.per_probe]
    b = [p.item() for p in swapped.per_probe]
    assert a != pytest.approx(b, rel=1e-9)


# ---------------------------------------------------------------------------
# The NaN policy: never 0.0
# ---------------------------------------------------------------------------


def test_non_finite_yields_nan_measurement_not_zero() -> None:
    """A non-finite drift is reported as ``nan``, never as ``0.0``.

    A guard returning ``torch.tensor(0.0, requires_grad=True)`` would put a zero on
    a *preservation* loss, which is indistinguishable from a perfectly preserved
    model, so a broken sensor would read as a flawless run. The assertion that the
    value is not 0.0 is the whole point.
    """
    cache = _cache()
    current = _current_from(cache)
    current[0][0] = current[0][0] * float("nan")

    sensor = HiddenStateDriftSensor(reference=cache, metric=DriftMetric.MSE)
    measurement = sensor.measure(DriftContext(probe_hidden=current), step=12)

    assert measurement.meta["non_finite"] is True
    assert measurement.value != 0.0
    assert math.isnan(measurement.value)
    assert "cause" in measurement.meta
