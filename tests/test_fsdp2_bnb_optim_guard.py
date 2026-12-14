"""Regression tests for FSDP2 + bitsandbytes 8-bit/paged optimizer compatibility guards."""

from __future__ import annotations

from actuator.cli.launch import _offload_problem
from actuator.recipes.compat import CompatContext, check_recipe_compatibility
from actuator.recipes.schema import parse_recipe


def _sft_recipe(optim: str) -> object:
    return parse_recipe(
        {
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "transform": {"kind": "sft", "dataset": "example:tiny-sft"},
            "budget": {"steps": 4},
            "training": {"optim": optim},
        },
        source="<test>",
    )


def test_fsdp2_refuses_paged_adamw_8bit_in_compat_and_launch() -> None:
    recipe = _sft_recipe("paged_adamw_8bit")
    report = check_recipe_compatibility(
        recipe,
        context=CompatContext(fsdp_enabled=True, num_processes=2),
    )
    blocking = [f for f in report.findings if f.blocks_run]
    assert any(f.rule_id == "fsdp2_bnb_optim_unsupported" for f in blocking)
    finding = next(f for f in blocking if f.rule_id == "fsdp2_bnb_optim_unsupported")
    assert finding.remedies == ({"set": {"optim": "adamw_torch"}, "label": "Use PyTorch AdamW"},)

    msg = _offload_problem(recipe, 2)
    assert msg is not None
    assert "adamw_torch" in msg


def test_fsdp2_allows_adamw_torch() -> None:
    recipe = _sft_recipe("adamw_torch")
    report = check_recipe_compatibility(
        recipe,
        context=CompatContext(fsdp_enabled=True, num_processes=2),
    )
    assert not any(f.rule_id == "fsdp2_bnb_optim_unsupported" for f in report.findings)
    assert _offload_problem(recipe, 2) is None
