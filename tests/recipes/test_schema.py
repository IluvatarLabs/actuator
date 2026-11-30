"""The appliance recipe, as a validated document.

Validation follows prime-rl's config discipline (its pydantic pattern):
**strict**, unknown keys refused, and every error names the
field path that caused it. The last property is the one with teeth — a refusal
that says ``controllers.anchor_pi`` about a recipe whose author wrote
``preserve[0].sensor`` is a refusal the author cannot act on.
"""

from __future__ import annotations

import pytest

from actuator.recipes.schema import (
    parse_recipe,
)

MINIMAL: dict = {
    "run": {"id": "t"},
    "model": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    "transform": {"kind": "sft", "dataset": "examples/data/tiny-sft.jsonl"},
    "budget": {"steps": 8},
    "preserve": [{"probe": "format-invariants", "setpoint": "no-regression"}],
    "guardrails": ["nan_halt"],
    "report": "out/",
}


def recipe(**over) -> dict:
    out = {k: (v.copy() if isinstance(v, (dict, list)) else v) for k, v in MINIMAL.items()}
    out.update(over)
    return out


# ---------------------------------------------------------------------------
# the setpoint grammar: every shipped form parses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("declared", "kind", "attr", "value"),
    [
        ("no-regression", "no_regression", "alpha", 0.0),
        ("within 3% of baseline", "relative", "alpha", 0.03),
        # The canonical spelling must compile to the identical tolerance.
        ("within 3% of reference", "relative", "alpha", 0.03),
        ("within 0.5% of baseline", "relative", "alpha", 0.005),
        ({"kind": "absolute", "value": 1e-4}, "absolute", "value", 1e-4),
        ({"kind": "relative", "alpha": 0.1}, "relative", "alpha", 0.1),
    ],
)
def test_the_setpoint_grammar_parses_every_shipped_form(declared, kind, attr, value) -> None:
    r = parse_recipe(
        recipe(preserve=[{"probe": "p", "setpoint": declared}]), source="<t>"
    )
    sp = r.preserve[0].setpoint
    assert sp.kind == kind
    assert getattr(sp, attr) == pytest.approx(value)


















# --- hub_source: identity for Hub ids ---------------------------------------


def test_hub_source_never_splits_an_existing_local_path(tmp_path, monkeypatch):
    """Inverted identity hazard: split, a local directory named
    ``models/run@2`` would become ``models/run`` and silently load a
    DIFFERENT model — the wrong-bytes failure this function exists to prevent.
    Hub ids never contain '@', so an existing path wins.
    """
    from actuator.recipes.schema import hub_source

    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    local = tmp_path / "models/run@2"
    local.mkdir()
    # Relative and absolute spellings of the same existing artifact.
    assert hub_source("models/run@2") == ("models/run@2", None)
    assert hub_source(str(local)) == (str(local), None)
    # The decoy that makes a split wrong: 'models/run' also exists, so a
    # split would resolve to real-but-wrong bytes rather than failing.
    (tmp_path / "models/run").mkdir()
    assert hub_source("models/run@2") == ("models/run@2", None)
    # A pinned Hub id is not a local path, so it still splits — the pin is the
    # whole point of the function and the existing-path rule must not cost it.
    assert hub_source("owner/repo@abc123") == ("owner/repo", "abc123")


def test_the_shipped_example_recipes_pin_their_hub_revisions():
    """Drift guard: an unpinned demo recipe's receipt stops reproducing once upstream moves."""
    from pathlib import Path as _Path

    import yaml as _yaml

    from actuator.recipes.schema import hub_source

    examples = _Path(__file__).resolve().parents[2] / "recipes/examples"
    for recipe_path in sorted(examples.glob("*.yaml")):
        model = _yaml.safe_load(recipe_path.read_text())["model"]
        if "/" in model and not model.startswith(("/", ".")):
            _source, revision = hub_source(model)
            assert revision, (
                f"{recipe_path.name} names Hub id {model!r} without a pinned "
                f"revision — a path is a location, not an identity"
            )
