"""Tests for the promoted stdlib multi-document RLVR verifier and ``verifier:`` rewards."""

from __future__ import annotations

import json

import pytest

from actuator.errors import ActuatorRefusal
from actuator.probes.reward import reward_functions, reward_problem, spec_problem
from actuator.probes.verifiers import (
    BUILTIN_VERIFIER_NAMES,
    UNANSWERABLE_CANONICAL,
    extract_committed_answer,
    list_verifiers,
    load_verifier,
    multidoc_reward_fn,
    score_multidoc_response,
)


def test_verifier_registry_and_reward_spec_integration() -> None:
    assert "multidoc" in BUILTIN_VERIFIER_NAMES
    listed = list_verifiers()
    assert any(item["spec"] == "verifier:multidoc" for item in listed)
    assert load_verifier("verifier:multidoc") is multidoc_reward_fn
    assert load_verifier("multidoc") is multidoc_reward_fn
    with pytest.raises(ActuatorRefusal):
        load_verifier("verifier:nonexistent")

    assert spec_problem("verifier:multidoc") is None
    assert spec_problem("verifier:multidoc=0.8,env:format-follow=0.2") is None
    assert spec_problem("verifier:unknown") is not None

    # Row validation: requires valid metadata, metadata_json, answer, or solution
    assert (
        reward_problem(
            "verifier:multidoc",
            [{"prompt": "p", "metadata": {"scoring_mode": "exact", "gold_answer": "Paris"}}],
        )
        is None
    )
    assert reward_problem("verifier:multidoc", [{"prompt": "p", "metadata": {}}]) is not None
    assert reward_problem("verifier:multidoc", [{"prompt": "p", "answer": "42"}]) is None
    bad_rows = reward_problem("verifier:multidoc", [{"prompt": "p"}])
    assert bad_rows is not None and "metadata" in bad_rows

    funcs, weights = reward_functions("verifier:multidoc=0.75,env:math-verify=0.25", [])
    assert len(funcs) == 2
    assert funcs[0] is multidoc_reward_fn
    assert weights == [0.75, 0.25]


def test_numeric_mode_scales_units_rounding_and_anti_hedging() -> None:
    meta_scale = {
        "scoring_mode": "numeric",
        "expected_value": 12_500_000.0,
        "expected_unit": "million",
        "require_unit": True,
    }
    assert score_multidoc_response("<answer>$12.5 million</answer>", meta_scale)["reward"] == 1.0
    assert score_multidoc_response("<answer>12.5M</answer>", meta_scale)["reward"] == 1.0
    assert (
        score_multidoc_response("<answer>12,500,000</answer>", meta_scale)["reason"]
        == "unit_scale_mismatch:expected_million"
    )

    meta_round = {
        "scoring_mode": "numeric",
        "expected_value": 0.1253,
        "is_percentage": True,
        "expected_unit": "percent",
        "require_unit": True,
        "decimal_places": 2,
        "expected_display_value": 12.53,
    }
    assert score_multidoc_response("<answer>12.53%</answer>", meta_round)["reward"] == 1.0
    assert (
        score_multidoc_response("<answer>12.534%</answer>", meta_round)["reason"]
        == "numeric_value_mismatch"
    )
    assert (
        score_multidoc_response("<answer>12.530%</answer>", meta_round)["reason"]
        == "excess_decimal_places"
    )
    assert score_multidoc_response("<answer>12.53% or 14.00%</answer>", meta_round)["reward"] == 0.0

    # Accounting negative + English number words
    meta_neg = {"scoring_mode": "numeric", "expected_value": -42_500_000.0}
    assert score_multidoc_response("<answer>($42.5 million)</answer>", meta_neg)["reward"] == 1.0
    assert (
        score_multidoc_response("<answer>negative forty-two point five million</answer>", meta_neg)[
            "reward"
        ]
        == 1.0
    )


def test_set_diff_and_list_modes() -> None:
    meta = {
        "scoring_mode": "set_diff",
        "expected_list": ["Alice Vance", "Bob Chen", "Carol Diaz"],
        "order_mode": "ordered_asc",
    }
    assert (
        score_multidoc_response(
            "<answer>Dr. Alice Vance, Bob Chen, and Carol Diaz</answer>", meta
        )["reward"]
        == 1.0
    )
    assert (
        score_multidoc_response("<answer>Carol Diaz, Bob Chen, Alice Vance</answer>", meta)[
            "reason"
        ]
        == "list_order_mismatch"
    )

    meta_unordered = {**meta, "order_mode": "unordered"}
    assert (
        score_multidoc_response("<answer>Carol Diaz; Alice Vance; Bob Chen</answer>", meta_unordered)[
            "reward"
        ]
        == 1.0
    )

    meta_empty = {"scoring_mode": "list", "expected_list": []}
    assert score_multidoc_response("<answer>None</answer>", meta_empty)["reward"] == 1.0
    assert score_multidoc_response("<answer>Alice Vance</answer>", meta_empty)["reward"] == 0.0


def test_policy_choice_exact_and_unanswerable_modes() -> None:
    # Policy: polarity + date + governing section
    meta_policy = {
        "scoring_mode": "policy",
        "expected_polarity": "YES",
        "expected_date": "1999-03-15",
        "expected_rule_code": "Section 4.2",
    }
    assert (
        score_multidoc_response(
            "<answer>YES, eligible by March 15, 1999 under Sec. 4.2</answer>", meta_policy
        )["reward"]
        == 1.0
    )
    assert (
        score_multidoc_response(
            "<answer>NO, ineligible by March 15, 1999 under Section 4.2</answer>", meta_policy
        )["reward"]
        == 0.0
    )
    assert (
        score_multidoc_response(
            "<answer>YES, by March 15, 1999 or April 1, 1999 under Section 4.2</answer>",
            meta_policy,
        )["reward"]
        == 0.0
    )

    # Choice (single A/B/C/D)
    meta_choice = {
        "scoring_mode": "choice",
        "gold_answer": "C",
        "options": ["Mercury", "Venus", "Earth", "Mars"],
    }
    assert score_multidoc_response("<answer>C</answer>", meta_choice)["reward"] == 1.0
    assert score_multidoc_response("<answer>(C) Earth</answer>", meta_choice)["reward"] == 1.0
    assert (
        score_multidoc_response("<answer>(C) Mars</answer>", meta_choice)["reason"]
        == "option_text_mismatch"
    )
    assert score_multidoc_response("<answer>A or C</answer>", meta_choice)["reward"] == 0.0

    # Exact / entity aliases (including date & numeric equivalence + parenthetical gloss)
    meta_exact = {
        "scoring_mode": "exact",
        "gold_answer": "June 13, 1946",
        "answer_aliases": ["1946-06-13"],
    }
    assert score_multidoc_response("<answer>13 June 1946</answer>", meta_exact)["reward"] == 1.0

    meta_ent = {
        "scoring_mode": "exact",
        "gold_answer": "Valhalla Memorial Park",
    }
    assert (
        score_multidoc_response(
            "<answer>Valhalla Memorial Park (Los Angeles, California)</answer>", meta_ent
        )["reward"]
        == 1.0
    )

    # Unanswerable
    meta_unans = {"unanswerable": True, "distractor_values": ["94210", "Orion Labs"]}
    assert score_multidoc_response(f"<answer>{UNANSWERABLE_CANONICAL}</answer>", meta_unans)["reward"] == 1.0
    assert (
        score_multidoc_response(
            "<answer>Insufficient information, possibly Orion Labs</answer>", meta_unans
        )["reward"]
        == 0.0
    )


def test_think_stripping_and_batch_reward_fn() -> None:
    committed, has_tag, note = extract_committed_answer(
        "<think>Maybe 999? No, definitely 42.</think>\n<answer>42</answer>"
    )
    assert (committed, has_tag, note) == ("42", True, "ok_tag")

    # Unclosed think trace scores 0.0
    assert (
        score_multidoc_response(
            "<think>Still reasoning about 42...",
            {"scoring_mode": "numeric", "expected_value": 42},
        )["reward"]
        == 0.0
    )

    # Batch reward function with chat completions, JSON metadata, and prompt-opened <think>
    scores = multidoc_reward_fn(
        completions=[
            [{"role": "assistant", "content": "done thinking</think><answer>42</answer>"}],
            [{"role": "assistant", "content": "still thinking without close tag..."}],
        ],
        prompts=[
            [{"role": "user", "content": "Compute answer.\n<think>"}],
            [{"role": "user", "content": "Compute answer.\n<think>"}],
        ],
        metadata=[
            json.dumps({"scoring_mode": "numeric", "expected_value": 42}),
            {"scoring_mode": "numeric", "expected_value": 42},
        ],
    )
    assert scores == [1.0, 0.0]

    # Simple `answer` and `solution` fallbacks + per-row resolution (None / blank never crashes)
    simple_scores = multidoc_reward_fn(
        completions=[
            "<answer>Paris</answer>",
            "<answer>None</answer>",
            "<answer>42</answer>",
            "<answer>Yes</answer>",
        ],
        metadata=[None, None, {"scoring_mode": "numeric", "expected_value": 42}, None],
        answer=["Paris", None, None, ""],
        solution=[None, None, None, "Yes"],
    )
    assert simple_scores == [1.0, 0.0, 1.0, 1.0]

    # Malformed / non-dict JSON and missing mode fields return 0.0 cleanly (never crash mid-GRPO)
    assert score_multidoc_response("<answer>42</answer>", "{bad json")["reward"] == 0.0
    assert score_multidoc_response("<answer>42</answer>", "[1, 2, 3]")["reason"] == "invalid_metadata_type"
    assert score_multidoc_response("<answer>42</answer>", {"scoring_mode": "numeric"})["reward"] == 0.0

    # Think tag attributes/whitespace & structured content-block list extraction
    assert (
        extract_committed_answer(
            '<think mode="deep">scratch</think >\n<answer>7</answer>'
        )[0]
        == "7"
    )
    block_scores = multidoc_reward_fn(
        completions=[
            [{"role": "assistant", "content": [{"type": "text", "text": "<answer>7</answer>"}]}]
        ],
        solution=["7"],
    )
    assert block_scores == [1.0]

    # Pre-flight reward_problem rejects malformed JSON, non-dict, blank answer, and invalid mode metadata
    assert "row 1" in (reward_problem("verifier:multidoc", [{"metadata_json": "{not-json"}]) or "")
    assert "row 1" in (reward_problem("verifier:multidoc", [{"metadata_json": "[]"}]) or "")
    assert "row 1" in (reward_problem("verifier:multidoc", [{"answer": "   "}]) or "")
    assert "row 1" in (
        reward_problem("verifier:multidoc", [{"metadata": {"scoring_mode": "numeric"}}]) or ""
    )
    assert reward_problem("verifier:multidoc", [{"prompt": "q", "solution": "42"}]) is None
