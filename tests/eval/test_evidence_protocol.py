"""The evidence-run discipline is executable, not a review convention."""

from __future__ import annotations

import pytest

from actuator.eval.protocol import (
    ArmResources,
    EvidenceProtocolError,
    EvidenceRunProtocol,
    KillCriterion,
    SaturationCriterion,
    assert_matched_arms,
)


def arms() -> tuple[ArmResources, ArmResources]:
    same = {"parameter_count": 10, "flops": 200, "token_budget": 300, "seeds": (1, 2, 3)}
    data = "sha256:" + "d" * 64
    return (
        ArmResources("baseline", **same, data_sha256=data),
        ArmResources("actuator", **same, data_sha256=data),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("parameter_count", 11),
        ("flops", 201),
        ("token_budget", 301),
        ("seeds", (1, 2, 4)),
    ],
)
def test_any_arm_mismatch_fails_the_run(field: str, value: object) -> None:
    changed = {**arms()[1].as_dict(), field: value}
    changed.pop("name")
    with pytest.raises(EvidenceProtocolError, match=field):
        assert_matched_arms((arms()[0], ArmResources("actuator", **changed)))


def test_a_saturated_baseline_invalidates_instead_of_flattering_the_verdict() -> None:
    protocol = EvidenceRunProtocol.freeze(
        arms=arms(),
        baseline_arm="baseline",
        kill_criteria=(KillCriterion("bad", "actuator", "score", "<", 0.5),),
        saturation=SaturationCriterion(metric="score", maximum=1.0, tolerance=0.0),
    )
    verdict = protocol.adjudicate(
        {"baseline": {"score": 1.0}, "actuator": {"score": 1.0}}
    )
    assert verdict.status == "invalid"
    assert verdict.valid is False
    assert "saturated" in verdict.reason
