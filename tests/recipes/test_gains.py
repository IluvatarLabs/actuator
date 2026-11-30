"""The compiler may not decide a loop's gains quietly.

**Gains** are plant-identified, never transferred (plant-ID gate before active
mode): auto-tuned (RLS+SIMC), overridable, never required, so a recipe that
declares none is the normal path. A literal constant is the purest form of
a transferred gain, so a loop with no declared gains compiles to the kernel's
own disabled controller (``k_p == k_i == 0``), is listed as ungained, and a
compile note says so.
"""

from __future__ import annotations

from actuator.recipes.compile import compile_recipe
from actuator.recipes.schema import parse_recipe

BASE: dict = {
    "run": {"id": "t", "seed": 0},
    "model": "tiny",
    "transform": {"kind": "dpo", "dataset": "d.jsonl"},
    "budget": {"steps": 12},
    "preserve": [
        {"probe": "gsm8k-mini", "setpoint": "within 3% of baseline", "sensor": "probe.drift/mse"},
        {"probe": "format-invariants", "setpoint": "no-regression"},
    ],
    "controllers": {"anchor": {"law": "pi", "mode": "guard", "gains": {"k_p": 40.0, "k_i": 2.0}}},
    "guardrails": ["nan_halt"],
    "report": "out/",
}


def recipe(**over):
    payload = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in BASE.items()}
    payload.update(over)
    return parse_recipe(payload, source="<t>")


# ---------------------------------------------------------------------------
# gains
# ---------------------------------------------------------------------------


def test_a_recipe_that_declares_no_gains_gets_no_gains_rather_than_a_constant() -> None:
    """A constant such as ``k_p = 1.0`` comes from nowhere and reads as a tuned loop."""
    c = compile_recipe(recipe(controllers={"anchor": {"law": "pi", "mode": "guard"}}))
    block = c.config["controllers"]["anchor"]
    assert block["k_p"] == 0.0 and block["k_i"] == 0.0, (
        "an unidentified loop compiles to the kernel's own disabled controller, "
        "not to a transferred constant"
    )
    assert "anchor" in c.ungained
    assert any("gains" in n for n in c.notes)
