"""What the graph must refuse at assembly, and what it must not absorb at run time.

The graph knows every stage's knob, every derate target and every budget, and must
enforce each of them. Each test below replays a reproduction of what goes wrong when
one is not enforced.
"""

from __future__ import annotations

import pytest

from actuator.core.budget import StepBudget
from actuator.core.graph import (
    ControllerGraph,
    FeedforwardStage,
    PIStage,
    TunerStage,
    WiringError,
)
from actuator.core.ident import RLSEstimator
from actuator.core.pi import PIConfig, PINode
from actuator.core.setpoint import Setpoint
from actuator.core.tuning import SIMCTuner

BUDGET = StepBudget(total_optimizer_steps=1000)


def _pi(setpoint=0.5, **kw):
    return PINode(
        PIConfig(
            k_p=kw.get("k_p", 1.0), k_i=kw.get("k_i", 0.2),
            output_min=0.0, output_max=kw.get("output_max", 5.0),
            max_decay=kw.get("slew", 0.5),
            max_increase=kw.get("slew", 0.5), action=kw.get("action", "reverse"),
        ),
        Setpoint.absolute(setpoint),
    )


# ==========================================================================
# Single-writer authority
# ==========================================================================


def test_duplicate_knob_writers_are_refused_at_assembly():
    with pytest.raises(WiringError) as exc:
        ControllerGraph(
            [
                PIStage("pi_a", _pi(), measurement="sensor:x", knob="lambda"),
                PIStage("pi_b", _pi(), measurement="sensor:y", knob="lambda"),
            ],
            budget=BUDGET,
        )
    message = str(exc.value)
    assert "single-writer" in message
    assert "'lambda'" in message and "pi_a" in message and "pi_b" in message
    assert "SelectorStage" in message


# ==========================================================================
# ExciterStage and TunerStage are real stages
# ==========================================================================


def test_tuner_replay_backtest_gates_gain_authorization() -> None:
    def build(*, second_measurement: float):
        rls = RLSEstimator(initial_covariance=1.0)
        rls.initialize(
            a1=0.8,
            b0=0.2,
            covariance=(1.0, 0.0, 0.0, 1.0),
            source="explicit test plant",
        )
        node = _pi(0.5, k_p=2.0, k_i=0.4)
        tuner = TunerStage(
            "tuner",
            rls,
            SIMCTuner(),
            measurement="sensor:drift",
            knob="lam",
            targets=("pi",),
            retune_every=1,
            warmup_updates=1,
            gate=False,
            backtest_tolerance=1e-9,
        )
        graph = ControllerGraph(
            [tuner, PIStage("pi", node, measurement="sensor:drift", knob="lam")],
            knobs={"lam": 1.0},
            budget=BUDGET,
        )
        graph.step({"drift": 0.0}, step=0)
        decision = graph.step({"drift": second_measurement}, step=1)
        return graph, tuner, decision

    graph, certified, good = build(second_measurement=0.2)
    assert certified.retunes == 1
    good_tuner = next(row for row in good.records if row["stage"] == "tuner")
    assert good_tuner["backtest"]["certified"] is True
    surprise = graph.step({"drift": 0.9}, step=2)
    assert any(event["kind"] == "envelope_breach" for event in surprise.events)

    _graph, refused, bad = build(second_measurement=0.9)
    assert refused.retunes == 0
    assert refused.refused == 1
    bad_tuner = next(row for row in bad.records if row["stage"] == "tuner")
    assert bad_tuner["backtest"]["certified"] is False
    assert any(event["kind"] == "gate.backtest_refused" for event in bad.events)


# ==========================================================================
# The staged-write barrier
# ==========================================================================


def test_staged_writes_are_invisible_to_a_peer_within_the_tick():
    """The barrier, proven: stage B reads the knob stage A writes in the same tick."""
    a = _pi(0.5)
    seen: list[float] = []

    class Probe(FeedforwardStage):
        def run(self, values, ctx):
            seen.append(ctx.knobs["lam"])
            return super().run(values, ctx)

    graph = ControllerGraph(
        [
            PIStage("pi", a, measurement="sensor:x", knob="lam"),
            Probe("probe", lambda s: 0.0, knob="other", budget=BUDGET,
                  runs_after=("pi",)),
        ],
        knobs={"lam": 1.0},
        budget=BUDGET,
    )
    decision = graph.step({"x": 0.0}, step=0)
    assert seen == [1.0], "the probe saw a mid-tick write"
    assert graph.knobs["lam"] == decision.knobs["lam"] != 1.0
