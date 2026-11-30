"""One PI loop, driven on the graph directly and through the contract.

The contract adds a stage the bare graph does not have: the ``KnobSpec`` write
pipeline (deadband, slew, clamp) between the law's request and the plant. The test
here drives the same plant, law and seed both ways and asserts the same settled
outcome, so "the contract does not change the control" is a measurement rather
than a hope.
"""

from __future__ import annotations

from actuator.contract import build
from actuator.contract._sim import FOPDTPlant

from .conftest import config, make_host

# ---------------------------------------------------------------------------
# One loop, driven on the graph directly and through the contract
# ---------------------------------------------------------------------------


def test_the_contract_reproduces_the_graph_direct_control_outcome():
    """Same plant, same laws, same seed: driving the graph *through* the contract
    must not change what the controller does.

    The comparison is the settled control outcome rather than a step-by-step trace,
    because the contract legitimately adds a stage the direct arm does not have — the
    KnobSpec pipeline (deadband + slew + clamp) sits between the law's request and
    the plant. That is the point of the contract, so the honest claim is 'the loop
    still regulates the same plant to the same setpoint', and it is asserted with
    the direct arm's own bound. The knob declares a deadband (1e-4, for its level
    writer), and the host exempts the velocity-form PI's writes from it: a withheld
    increment is integral action lost, so a deadbanded write path parks the loop
    anywhere inside ``deadband / k_i`` of its setpoint.
    """
    from actuator.core.budget import StepBudget
    from actuator.core.graph import ControllerGraph, PIStage
    from actuator.core.pi import PIConfig, PINode
    from actuator.core.setpoint import Setpoint

    setpoint = 0.5

    # --- Arm A: the graph driven directly, no contract ------------------------
    plant_a = FOPDTPlant(a1=0.85, b0=0.10, y0=1.5, noise_sigma=0.0, seed=7, y_max=50.0)
    node = PINode(
        PIConfig(
            k_p=1.2, k_i=0.25, output_min=0.0, output_max=5.0,
            max_increase=0.5, max_decay=0.5, action="reverse",
        ),
        Setpoint.absolute(setpoint),
    )
    graph = ControllerGraph(
        [PIStage("anchor_pi", node, measurement="sensor:drift", knob="lam")],
        knobs={"lam": 0.0},
        budget=StepBudget(total_optimizer_steps=400),
    )
    trace_a = []
    for step in range(400):
        decision = graph.step({"drift": plant_a.y}, step=step)
        plant_a.step(decision.knobs.get("lam", graph.knobs["lam"]))
        trace_a.append(plant_a.y)

    # --- Arm B: the same loop through the contract ---------------------------
    cfg = config(steps=400)
    cfg["controllers"].pop("prbs")
    cfg["controllers"].pop("probe_cliff")
    cfg["controllers"]["anchor_pi"].pop("phases")
    cfg["knobs"]["loss.kl_weight"]["writers"] = [{"controller": "anchor_pi"}]
    cfg["phases"] = {"mode": "end_fraction", "spec": [["run", 1.0]]}
    host = make_host(noise=0.0, y0=1.5)
    assembly = build(cfg, host=host)
    result = host.run(assembly.session)
    trace_b = [t["y"] for t in result.trace]

    assert max(abs(y - setpoint) for y in trace_a[200:]) < 1e-9
    assert max(abs(y - setpoint) for y in trace_b[200:]) < 1e-9, trace_b[-1]
