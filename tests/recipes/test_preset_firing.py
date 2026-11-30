"""``nan_halt`` and ``spike_zscore``, each fired on a constructed breach.

Each test builds the shipped predicate out of `presets` exactly as the loader
builds it, and asks of it: *can a breach be constructed*. A predicate that cannot
breach is a guardrail on the receipt with nothing behind it.
"""

from __future__ import annotations

from actuator.contract.loader import GUARDRAIL_PREDICATES
from actuator.recipes.presets import PRESETS


def predicate_of(preset: str, controller: str):
    """The shipped predicate object, built exactly as the loader builds it."""
    block = dict(PRESETS[preset].controllers[controller])
    spec = dict(block["predicate"])
    kind = spec.pop("kind")
    return GUARDRAIL_PREDICATES[kind](**spec)


# ---------------------------------------------------------------------------
# nan_halt
# ---------------------------------------------------------------------------


def test_nan_halt_fires_on_a_non_finite_gradient() -> None:
    predicate = predicate_of("nan_halt", "nan_halt")
    assert predicate.evaluate(_s(1.0)).breached
    assert PRESETS["nan_halt"].controllers["nan_halt"]["halt_patience"] == 1


# ---------------------------------------------------------------------------
# spike_zscore
# ---------------------------------------------------------------------------


def test_spike_zscore_fires_on_a_sustained_spike() -> None:
    predicate = predicate_of("spike_zscore", "spike_halt")
    patience = PRESETS["spike_zscore"].controllers["spike_halt"]["halt_patience"]
    assert all(predicate.evaluate(_s(9.0)).breached for _ in range(patience))


def _s(value: float):
    from actuator.core.guardrail import GuardrailSample, GuardState

    return GuardrailSample(
        value=float(value),
        step=0,
        state=GuardState.ACTIVE,
        active_index=1,
        entry_active_index=0,
    )
