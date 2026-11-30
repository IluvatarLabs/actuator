"""AHC — the event model, cadence subscriptions, kernel-side decimation.

Contract semantics are exactly the kind of thing tests must pin first: an event
taxonomy nobody asserted against is a docstring, not a contract.
"""

from __future__ import annotations

import pytest

from actuator.contract.events import (
    Cadence,
    Subscription,
    TimeUnit,
)

# ---------------------------------------------------------------------------
# Anti-chatter: patience and cooldown are subscription fields, kernel-enforced
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cooldown", "counter", "per_step", "inside", "outside"),
    [
        # (declared, counter key, host rate, a step inside the window, one outside)
        (Cadence(2048, TimeUnit.TOKEN), "tokens", 4096, 0, 1),
        (Cadence(500, TimeUnit.SAMPLE), "samples", 8, 30, 63),
        (Cadence(30, TimeUnit.SECOND), "wall_s", 0.25, 60, 120),
    ],
)
def test_a_non_step_cooldown_is_measured_in_its_own_unit(
    cooldown, counter, per_step, inside, outside
):
    """A cooldown read against the step index instead of its own unit, measured
    against the reference host's own rates:

    ==================  ==========================  ===========
    declared            satisfied after              actual
    ==================  ==========================  ===========
    ``30second``        30 STEPS                     7.5 s (0.25x)
    ``2048token``       2048 STEPS                   8,388,608 tokens (4096x)
    ``500sample``       500 STEPS                    4,000 samples (8x)
    ==================  ==========================  ===========

    A 4,096x over-suppression, recorded as an honest-looking
    ``suppressed_by: cooldown``. ``Cadence`` exists precisely so a unit cannot be
    dropped.
    """
    from actuator.contract.events import AntiChatter, SuppressionCause

    ac = AntiChatter(Subscription("c", patience=1, cooldown=cooldown))

    def counters(step):
        return {counter: step * per_step}

    assert ac.admit_write("k", step=0, counters=counters(0)) == (True, None)
    ac.note_write_actuation("k", step=0, counters=counters(0))
    assert ac.admit_write("k", step=inside, counters=counters(inside)) == (
        False,
        SuppressionCause.COOLDOWN,
    ), f"{cooldown} must still be in force at step {inside}"
    assert ac.admit_write("k", step=outside, counters=counters(outside)) == (True, None), (
        f"{cooldown} must be satisfied by step {outside}"
    )
