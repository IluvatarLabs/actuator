"""A knob on a grid (``KnobSpec.quantum``): the plant gets what the audit says.

A ladder of rungs has no value between them, so a knob whose plant rounds on the
way in would leave ``applied`` in the audit record saying one thing over a plant
doing another. The snap happens inside the write pipeline instead, and the test
below checks that the accessor is handed the snapped value.

Stdlib and no torch: this is the contract tier.
"""

from __future__ import annotations

from actuator.contract.knobs import KnobRegistry, KnobSpec, WriterWindow, stage_write

# ---------------------------------------------------------------------------
# KnobSpec.quantum
# ---------------------------------------------------------------------------


def rung_knob(**over) -> KnobSpec:
    kw = {
        "name": "ladder.rung",
        "min": 0.0,
        "max": 4.0,
        "max_delta": 1.0,
        "deadband": 0.5,
        "quantum": 1.0,
        "writers": (WriterWindow("ladder"),),
    }
    kw.update(over)
    return KnobSpec(**kw)


def stage(spec: KnobSpec, current: float, requested: float):
    return stage_write(
        spec, current=current, requested=requested, controller="ladder", phase=None
    )


def test_the_plant_receives_the_snapped_value_and_the_registry_caches_it() -> None:
    """The property the record depends on: what the accessor is handed is what
    the audit says was applied."""
    seen: list[float] = []
    registry = KnobRegistry()
    registry.declare(
        rung_knob().bound(get=lambda: seen[-1] if seen else 0.0, set=seen.append)
    )
    registry.stage("ladder.rung", 1.6, controller="ladder", phase=None, current=1.0)
    applied = registry.apply_barrier(step=1)
    assert [p.applied for p in applied] == [2.0]
    assert seen == [2.0]
