"""Unit tests for actuator.control.curriculum."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from actuator.control.curriculum import CurriculumConfig, OnlineDifficultyCurriculum


def test_curriculum_config_validation() -> None:
    with pytest.raises(ValueError, match="goldilocks"):
        CurriculumConfig(goldilocks_low=0.9, goldilocks_high=0.2)
    with pytest.raises(ValueError, match="hard_weight"):
        CurriculumConfig(hard_weight=-1.0)
    with pytest.raises(ValueError, match="adv_reject_min"):
        CurriculumConfig(adv_reject_min=1.0, adv_reject_max=0.0)


def test_zero_variance_and_adv_range_gate() -> None:
    curr = OnlineDifficultyCurriculum(CurriculumConfig(ema_alpha=1.0))

    # All-zero rewards -> zero variance -> skipped & classified hard
    d_hard = curr.observe_group("p_hard", [0.0, 0.0, 0.0, 0.0])
    assert not d_hard.admitted
    assert d_hard.reason == "zero_variance"
    assert d_hard.band == "hard"

    # All-one rewards -> zero variance -> skipped & classified easy
    d_easy = curr.observe_group("p_easy", [1.0, 1.0, 1.0, 1.0])
    assert not d_easy.admitted
    assert d_easy.reason == "zero_variance"
    assert d_easy.band == "easy"

    # Mixed rewards -> admitted & classified goldilocks
    d_mid = curr.observe_group("p_mid", [0.0, 1.0, 0.0, 1.0])
    assert d_mid.admitted
    assert d_mid.reason == "ok"
    assert d_mid.band == "goldilocks"
    assert d_mid.pass_rate == pytest.approx(0.5)

    # AdvRangeGate: even with varied rewards, all-zero advantages are rejected
    d_adv = curr.observe_group("p_adv", [0.0, 1.0], advantages=[0.0, 0.0, 0.0])
    assert not d_adv.admitted
    assert d_adv.reason == "adv_in_reject_range"

    # Empty group rejected cleanly
    d_empty = curr.observe_group("p_empty", [])
    assert not d_empty.admitted
    assert d_empty.reason == "empty"


def test_filter_batch_and_goldilocks_weighted_sampling() -> None:
    curr = OnlineDifficultyCurriculum(
        CurriculumConfig(
            goldilocks_low=0.2,
            goldilocks_high=0.8,
            goldilocks_weight=10.0,
            hard_weight=1.0,
            easy_weight=1.0,
            unseen_weight=4.0,
            ema_alpha=1.0,
            seed=7,
        )
    )
    admitted, decisions = curr.filter_batch(
        ["hard", "mid", "easy"],
        [[0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
    )
    assert admitted == [1]
    assert [d.band for d in decisions] == ["hard", "goldilocks", "easy"]

    draws = curr.sample(["hard", "mid", "easy", "unseen"], k=2000)
    counts = Counter(draws)
    assert counts["mid"] > counts["unseen"] > counts["hard"]
    assert counts["mid"] > 4 * counts["easy"]

    m = curr.metrics(total_prompts=4)
    assert m["curriculum/goldilocks"] == 1.0
    assert m["curriculum/hard"] == 1.0
    assert m["curriculum/easy"] == 1.0
    assert m["curriculum/unseen"] == 1.0
    assert m["curriculum/admit_rate"] == pytest.approx(1.0 / 3.0)


def test_rolling_ema_success_threshold_and_state_roundtrip() -> None:
    curr = OnlineDifficultyCurriculum(CurriculumConfig(ema_alpha=0.5, seed=123))
    curr.observe_group("p1", [0.2, 0.9, 0.8, 0.1], success_threshold=0.5)
    assert curr.pass_rates["p1"] == pytest.approx(0.5)
    curr.observe_group("p1", [0.9, 0.9], success_threshold=0.5)
    assert curr.pass_rates["p1"] == pytest.approx(0.75)

    blob = json.dumps(curr.state_dict())
    restored = OnlineDifficultyCurriculum(curr.config)
    restored.load_state_dict(json.loads(blob))
    assert restored.pass_rates == curr.pass_rates
    assert restored.sample(["p1", "p2", "p3"], k=10) == curr.sample(["p1", "p2", "p3"], k=10)
