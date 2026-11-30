"""The AHC v1 conformance battery — host-agnostic.

**Any adapter must pass this file.** It is parametrized over a registry of
:class:`~actuator.contract.ConformanceHost` entries: the simulated plant, and the
TRL adapter, which joins the registry rather than growing its own suite.

**No test body is welded to the simulator.** Nine simulator couplings a test could
reach for, each with what the contract surface offers in its place:

===  ==========================================  ==========================================
#    simulator coupling (not used)                contract surface
===  ==========================================  ==========================================
1    ``host.run(session, steps=N)``, not on any    ``entry.driver()`` returning a
     Protocol; TRL is driven by ``Trainer.train`` :class:`HostDriver` with ``advance()``
2    factory kwargs ``cliff_at=``,                 ``entry.make(scenario=name)`` — named
     ``eval_latency_steps=`` (simulator fault      scenarios an adapter implements or
     scripting)                                    declares unsupported
3    ``host._knob_values[name]`` (private dict)    ``driver.knob_value(name)``
4    ``host._apply(session, outcome, <stub>)``     ``driver.step_once(...)`` on
                                                   :class:`HostDriver`
5    ``host.build_frame(...)``, not on a Protocol  ``driver.step_once(...)``, which takes
                                                   the step and phase, not a frame
6    ``host.tokens_per_step``                      ``driver.counters_per_step()``
7    ``result.trace[i]["y"]`` — the FOPDT plant     the declared signal, read back from the
     output                                        controller's own DecisionRecord inputs
8    signal/knob names + a 400-step budget baked    ``entry.recipe(steps=N)``
     into REFERENCE_CONFIG
9    ``assembly.node("anchor_pi").state.``          ``record.internal`` — the contract's own
     ``error_history`` / ``.last_error``           explanation payload
===  ==========================================  ==========================================

The rule the file follows: **no test body may name a module outside
``actuator.contract``, and none may touch an attribute beginning with ``_``.**
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest

from actuator.contract import (
    EventType,
    HostDriver,
    StepBudgetMismatch,
    SuppressionCause,
    build,
    ordering_violations,
)

from .conftest import config, make_host

# ---------------------------------------------------------------------------
# The registry every conformance test runs against
# ---------------------------------------------------------------------------


class ScenarioUnsupported(Exception):
    """This adapter cannot script that condition. The test skips, loudly."""


@dataclass(frozen=True)
class ConformanceHost:
    """One adapter's entry in the battery.

    Three things a battery needs and a ``HostAdapter`` alone does not give it: a
    recipe it can drive, a way to build the driver, and a way to ask for a named
    scenario (a capability cliff, a slow eval) without knowing how the adapter
    produces it.
    """

    name: str
    recipe: Callable[..., dict]
    driver: Callable[..., HostDriver]
    knob: str = "loss.kl_weight"
    signal: str = "probe/drift"
    controller: str = "anchor_pi"
    guardrail: str = "probe_cliff"
    scenarios: frozenset[str] = field(default_factory=frozenset)

    def make(self, *, steps: int, scenario: str | None = None, **kw):
        if scenario is not None and scenario not in self.scenarios:
            raise ScenarioUnsupported(f"{self.name} cannot script {scenario!r}")
        return self.driver(scenario=scenario, **kw), self.recipe(steps=steps)


def _sim_driver(*, scenario=None, at=None, **kw):
    if scenario == "capability_cliff":
        return make_host(cliff_at=at, **kw)
    if scenario == "slow_eval":
        return make_host(eval_latency_steps=at or 10, **kw)
    return make_host(**kw)


def _trl_driver(*, scenario=None, at=None, **kw):
    """The TRL adapter's registration. Imported lazily so the fast suite never touches torch."""
    from actuator.adapters.trl.conformance import make_conformance_host

    return make_conformance_host(scenario=scenario, at=at, **kw)


def _trl_recipe(steps: int) -> dict:
    from actuator.adapters.trl.conformance import conformance_recipe

    return conformance_recipe(steps)



HOST_FACTORIES = {
    "simulated-plant": ConformanceHost(
        name="simulated-plant",
        recipe=lambda steps: config(steps=steps),
        driver=_sim_driver,
        scenarios=frozenset({"capability_cliff", "slow_eval"}),
    ),
    # A suite with one implementation has not yet proven it is host-agnostic, so
    # the TRL adapter is registered here -- a live SFTTrainer, driven by
    # trainer.train(), with every knob write landing on a real
    # trainer attribute and read back off it. What is synthetic (the plant
    # dynamics) and what is not is documented at
    # actuator/adapters/trl/conformance.py.
    "trl-callback": ConformanceHost(
        name="trl-callback",
        recipe=_trl_recipe,
        driver=_trl_driver,
        knob="optim.max_grad_norm",
        signal="probe/drift",
        controller="anchor_pi",
        guardrail="probe_cliff",
        scenarios=frozenset({"capability_cliff"}),
    ),
}


@pytest.fixture(
    params=[
        pytest.param("simulated-plant"),
        # Marked, so the whole battery re-runs against TRL only under `-m trl`.
        # Parametrizing with marks (rather than marking test functions) is what
        # keeps "any adapter must pass this file" literally true: no test here
        # knows a TRL-specific thing, and none needs editing to admit it.
        pytest.param("trl-callback", marks=pytest.mark.trl),
    ]
)
def entry(request) -> ConformanceHost:
    return HOST_FACTORIES[request.param]


def drive(entry, *, steps, scenario=None, at=None, cfg=None, **build_kw):
    """Assemble and advance. The only way this file starts a run."""
    try:
        driver, recipe = entry.make(steps=steps, scenario=scenario, at=at)
    except ScenarioUnsupported as exc:  # pragma: no cover - both hosts script capability_cliff
        pytest.skip(str(exc))
    assembly = build(cfg if cfg is not None else recipe, host=driver, **build_kw)
    result = driver.advance(assembly.session)
    return assembly, driver, result


def records_of(assembly, controller):
    return [
        r for r in assembly.session.audit.records() if r.controller_id == controller
    ]


# ===========================================================================
# Event model — ordering, the required tier, after-events
# ===========================================================================


def test_run_end_fires_even_after_a_halt(entry):
    """Composer's ``FIT_END`` discipline: the terminal event is not optional."""
    cfg = entry.recipe(steps=120)
    cfg["controllers"][entry.guardrail]["halt_patience"] = 1
    assembly, _driver, result = drive(
        entry, steps=120, scenario="capability_cliff", at=30, cfg=cfg
    )
    assert result.status == "halted"
    events = assembly.session.bus.events()
    assert events[-1].type == EventType.RUN_END
    assert ordering_violations(assembly.session.bus) == []


# ===========================================================================
# The contract owns the step budget
# ===========================================================================


def test_a_run_length_that_disagrees_with_the_budget_is_refused(entry):
    """A run length that disagrees with the budget mis-phases the run::

        recipe total_optimizer_steps: 400
        phase boundaries:            {'warm': 100, 'ramp': 360, 'gate': 400}
        host.run(session, steps=40)  -> phases visited: {'warm'}

    Unrefused, a 10x budget disagreement produces no note and no event: the whole
    run sits in ``warm``, so the PI never owns its knob and the guardrail's phase
    scoping is silently wrong.
    """
    driver, _ = entry.make(steps=400)
    assembly = build(entry.recipe(steps=400), host=driver)
    with pytest.raises(StepBudgetMismatch, match="400 optimizer steps"):
        driver.advance(assembly.session, steps=40)


# ===========================================================================
# Cadence and kernel-side decimation
# ===========================================================================


def test_a_decimated_controller_does_not_run_its_law(entry):
    """Not just 'does not apply': the integrator must not tick 10x too often.

    Measured through the contract's own explanation payload rather than the kernel
    node's ``error_history``, which this file has no business reaching into.
    """
    fast, _d, _ = drive(entry, steps=200)
    cfg = entry.recipe(steps=200)
    cfg["controllers"][entry.controller]["subscribe"] = {"cadence": "10step"}
    slow, _d2, _ = drive(entry, steps=200, cfg=cfg)

    def decisions(a):
        return [
            r.internal["i_term"]
            for r in records_of(a, entry.controller)
            if "i_term" in r.internal
        ]

    fast_i, slow_i = decisions(fast), decisions(slow)
    assert fast_i and slow_i
    assert len(slow_i) < len(fast_i) / 5, "the law ran 10x too often"


# ===========================================================================
# Staged-write barrier semantics
# ===========================================================================


def test_out_of_window_writers_are_suppressed_with_a_named_cause(entry):
    """The phase handoff is visible in the audit, not inferred from silence."""
    assembly, _driver, _ = drive(entry, steps=200)
    applied = {
        (w.controller, w.phase)
        for r in assembly.session.audit.records()
        for w in r.writes
        if w.suppressed_by is None
    }
    owners = {
        phase: assembly.knobs.spec(entry.knob).owner_at(phase)
        for phase in assembly.phases.names
    }
    assert applied, "nothing was ever applied"
    for controller, phase in applied:
        assert owners[phase] == controller, (
            f"{controller} applied a write in {phase!r}, which {owners[phase]!r} owns"
        )
    assert len({c for c, _ in applied}) > 1, "the handoff must actually happen"


# ===========================================================================
# Verbs: after-events fire on host confirmation
# ===========================================================================


def _cliff(entry, *, steps=120, at=40, **overrides):
    cfg = entry.recipe(steps=steps)
    cfg["controllers"][entry.guardrail].update(overrides)
    return drive(entry, steps=steps, scenario="capability_cliff", at=at, cfg=cfg)


def test_every_verb_that_reached_the_host_gets_an_outcome(entry):
    """Iterating the *verbs*, not the patches.

    Iterating outcome patches and checking each traces back to a verb is the
    converse: a verb that reached the host and produced no patch at all, precisely
    the failure a cleared ``_verb_seq`` and a missing expiry sweep produce, would be
    invisible to it.
    """
    assembly, _driver, _ = _cliff(entry, halt_patience=1)
    patched = {
        r["ref_seq"] for r in assembly.session.audit.rows() if r.get("type") == "outcome"
    }
    emitted = [
        (r.seq, v)
        for r in assembly.session.audit.records()
        for v in r.verbs
        if r.suppressed_by is None
    ]
    assert emitted, "the scenario must emit a live verb"
    for seq, v in emitted:
        assert seq in patched, f"verb {v.kind!r} at seq {seq} never got an outcome"


# ===========================================================================
# Reads: staleness is first-class
# ===========================================================================


def test_a_stale_input_withholds_the_tick_and_records_the_cause(entry):
    cfg = entry.recipe(steps=140)
    cfg["signals"]["probe/slow"] = {"mode": "push", "reduce": "rank0", "qualified": True}
    cfg["controllers"][entry.controller]["subscribe"] = {
        "cadence": "1step",
        "inputs": {entry.signal: {}, "probe/slow": {"max_staleness": "5step"}},
    }
    driver, _ = entry.make(steps=140)
    assembly = build(cfg, host=driver)
    assembly.session.report_signal("probe/slow", 0.1, 0)
    driver.advance(assembly.session)
    stale = [
        r
        for r in assembly.session.audit.records()
        if r.suppressed_by == SuppressionCause.STALE_INPUT
    ]
    assert stale, "a 5-step staleness bound on a never-refreshed probe must bite"
    assert all(r.controller_id == entry.controller for r in stale)
    assert not [
        r for r in records_of(assembly, entry.controller) if r.suppressed_by is None
    ], "a withheld controller must never have decided"


# ===========================================================================
# Liveness: nothing here should be silently doing nothing
# ===========================================================================


def test_the_reference_run_actually_controls_something(entry):
    """A conformance suite that passes on a system doing nothing is worthless.

    The regulation claim is read off the *declared signal* in the controller's own
    records rather than the simulator's ``result.trace[i]["y"]``.
    """
    assembly, _driver, _ = drive(entry, steps=300)
    applied = [
        w.applied
        for r in assembly.session.audit.records()
        for w in r.writes
        if w.suppressed_by is None
    ]
    assert max(applied) > 0.5
    assert len({round(v, 3) for v in applied}) > 20

    pv = [
        r.inputs[0].value
        for r in records_of(assembly, entry.controller)
        if r.inputs
    ]
    setpoint = next(
        r.internal["setpoint"]
        for r in records_of(assembly, entry.controller)
        if "setpoint" in r.internal
    )
    tail = pv[len(pv) // 2 :]
    assert all(math.isfinite(v) for v in tail)
    # A PI drives the error toward zero; it need not cross the setpoint (a damped
    # loop approaches from one side, a ramp disturbance leaves a constant offset).
    assert abs(pv[-1] - setpoint) < 0.1 * abs(pv[0] - setpoint), (
        "the loop must drive its declared signal toward the setpoint"
    )
