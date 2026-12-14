"""Regression tests for v4/crs-unify merge-seam audit fixes (zero-torch safe)."""

from __future__ import annotations

from types import SimpleNamespace

from actuator.recipes.train import GOAL_WORDS
from actuator.server import jobs


def test_simpo_present_in_goal_and_method_words() -> None:
    assert "simpo" in GOAL_WORDS
    assert "simpo" in jobs._METHOD_WORDS
    opts = {opt["name"]: opt for opt in jobs.options("train")}
    assert "simpo" in opts["goal"]["choices"]
    assert "self-distill" in opts["goal"]["choices"]
    assert "es" in opts["goal"]["choices"]
    assert "circuit-breaker" in opts["goal"]["choices"]


def test_can_use_fused_kl_rejects_sft_subclass_with_custom_compute_loss() -> None:
    from actuator.control.preserve import can_use_fused_kl

    class CustomSubclass:
        _actuator_fused_loss_active = True
        args = SimpleNamespace(loss_type="nll", label_smoothing_factor=0.0)
        compute_loss_func = None
        label_smoother = None
        num_virtual_tokens = 0
        model = object()

        def compute_loss(self, *args: object, **kwargs: object) -> object:
            return None

    anchor = SimpleNamespace(config=SimpleNamespace(fused=True, project_conflicts=False))
    assert can_use_fused_kl(CustomSubclass(), anchor) is False
