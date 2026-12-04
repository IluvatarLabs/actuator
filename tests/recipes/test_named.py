"""Named recipes: files, schema-backed flags, composition, listing, and table output."""

from __future__ import annotations

import argparse

import pytest

from actuator.errors import ActuatorRefusal
from actuator.recipes import named


def test_named_recipes_load_compose_and_render_consistently() -> None:
    names = named.available()
    assert set(names) >= {"balanced", "best", "fast", "low-memory"}
    assert named.DEFAULT == "balanced"
    assert set(named.modes()) >= {"balanced", "best", "fast"}

    assert named.compose([]) == ["balanced"]
    assert named.compose(["low-memory"]) == ["balanced", "low-memory"]
    assert named.compose(["fast", "low-memory"]) == ["fast", "low-memory"]
    assert named.compose(["fast", "fast"]) == ["fast"]

    with pytest.raises(ActuatorRefusal, match="both set how long to train"):
        named.compose(["fast", "best"])


def test_named_listing_flags_override_argv_and_markdown_table() -> None:
    listing = named.listing()
    assert listing["default"] == named.DEFAULT
    assert {r["name"] for r in listing["recipes"]} == set(named.available())
    assert {k["key"] for k in listing["keys"]} == set(named.KEYS)

    parser = argparse.ArgumentParser()
    named.add_flags(parser)
    parsed = parser.parse_args(["--steps", "10", "--lora-r", "32", "--no-use-vllm"])
    assert named.typed(parsed) == {
        "budget.steps": 10,
        "lora.r": 32,
        "training.use_vllm": False,
    }

    argv = named.override_argv({"budget.steps": 10, "training.use_vllm": False})
    assert argv == ["--steps=10", "--no-use-vllm"]

    table = named.markdown_table()
    for name in named.available():
        assert f"`{name}`" in table
    assert "`budget.steps`" in table
    assert "`lora.r`" in table
