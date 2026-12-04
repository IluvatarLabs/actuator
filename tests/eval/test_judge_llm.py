"""Blind pairwise LLM-as-a-Judge tests with A/B position-swap debiasing."""

from __future__ import annotations

import pytest

from actuator.errors import ActuatorRefusal
from actuator.eval.judge_llm import (
    evaluate_pairwise,
    parse_judge_spec,
    parse_pairwise_choice,
    render_judge_prompt,
)
from actuator.eval.spec import is_pack, judge_target


class TestJudgeSpecAndParsing:
    def test_spec_parsing_variants(self) -> None:
        assert judge_target("judge:gpt-4o-mini") == "gpt-4o-mini"
        assert is_pack("judge:gpt-4o-mini") is False
        assert is_pack("canary") is False

        cfg_openai = parse_judge_spec("judge:gpt-4o-mini", api_key="k")
        assert cfg_openai.model == "gpt-4o-mini"
        assert cfg_openai.base_url.endswith("/v1")

        cfg_ollama = parse_judge_spec("judge:ollama/llama3.1")
        assert cfg_ollama.model == "llama3.1"
        assert "11434/v1" in cfg_ollama.base_url
        assert cfg_ollama.api_key == "ollama"

        cfg_at = parse_judge_spec("judge:Qwen/Qwen2.5-72B-Instruct@http://localhost:8000/v1")
        assert cfg_at.model == "Qwen/Qwen2.5-72B-Instruct"
        assert cfg_at.base_url == "http://localhost:8000/v1"

        cfg_hash = parse_judge_spec("judge:http://localhost:8000/v1#my-model")
        assert cfg_hash.model == "my-model"
        assert cfg_hash.base_url == "http://localhost:8000/v1"

        with pytest.raises(ActuatorRefusal):
            parse_judge_spec("judge:")

    def test_single_pass_prompt_rendering_survives_json_braces_and_placeholder_text(self) -> None:
        rendered = render_judge_prompt(
            prompt='Return {"key": "{response_b}"}',
            response_a='{"key": "orig"}',
            response_b='{"key": "trained"}',
            reference='{"key": "ref"}',
        )
        assert '{"key": "{response_b}"}' in rendered
        assert '{"key": "orig"}' in rendered
        assert '{"key": "trained"}' in rendered

    @pytest.mark.parametrize(
        ("reply", "expected"),
        [
            ("Response B is clearer.\nVERDICT: B", "B"),
            ("Both are equal.\n**VERDICT:** TIE", "TIE"),
            ('{"verdict": "A", "reason": "more accurate"}', "A"),
            ("Analysis...\n[[B]]", "B"),
            ("Response A", "A"),
            ("I refuse to judge this.", None),
        ],
    )
    def test_parse_pairwise_choice(self, reply: str, expected: str | None) -> None:
        assert parse_pairwise_choice(reply) == expected


class TestPositionSwapDebiasing:
    def _examples(self, n: int) -> list[dict[str, str]]:
        return [
            {
                "prompt": f"Question {i}",
                "original": f"ORIG_REPLY_{i}",
                "trained": f"TRAINED_REPLY_{i}",
            }
            for i in range(n)
        ]

    def test_always_picks_a_position_bias_is_neutralized_to_ties(self) -> None:
        """A judge that always picks position A disagrees when A/B swap -> 100% ties."""
        verdict = evaluate_pairwise(
            self._examples(10),
            "judge:biased-mock",
            complete_fn=lambda messages: "Position A looks first.\nVERDICT: A",
        )
        assert verdict.n == 10
        assert verdict.wins == 0
        assert verdict.losses == 0
        assert verdict.ties == 10
        assert verdict.inconsistent_pairs == 10
        assert verdict.consistency_rate == 0.0
        assert verdict.verdict == "inconclusive"
        assert all(item.position_bias_flipped and not item.consistent for item in verdict.items)

    def test_consistent_trained_wins_reaches_exact_mcnemar_improvement(self) -> None:
        """Judge genuinely prefers TRAINED_REPLY regardless of A/B slot -> exact McNemar improved."""

        def smart_judge(messages):
            content = messages[0]["content"]
            a_section = content.split("Response A:\n", 1)[1].split("\n\nResponse B:", 1)[0]
            choice = "A" if "TRAINED_REPLY" in a_section else "B"
            return f"Better accuracy.\nVERDICT: {choice}", {
                "prompt_tokens": 50,
                "completion_tokens": 10,
                "total_tokens": 60,
            }

        verdict = evaluate_pairwise(
            self._examples(10), "judge:smart-mock", complete_fn=smart_judge
        )
        assert verdict.n == 10
        assert verdict.wins == 10
        assert verdict.losses == 0
        assert verdict.ties == 0
        assert verdict.inconsistent_pairs == 0
        assert verdict.consistency_rate == 1.0
        assert verdict.p_improvement == pytest.approx(2.0**-10)
        assert verdict.p_regression == pytest.approx(1.0)
        assert verdict.verdict == "improved"
        assert verdict.usage["calls"] == 20
        assert verdict.usage["total_tokens"] == 1200

    def test_consistent_original_wins_flagged_as_regressed(self) -> None:
        def prefer_orig(messages):
            content = messages[0]["content"]
            a_section = content.split("Response A:\n", 1)[1].split("\n\nResponse B:", 1)[0]
            choice = "A" if "ORIG_REPLY" in a_section else "B"
            return f"VERDICT: {choice}"

        verdict = evaluate_pairwise(
            self._examples(8), "judge:orig-mock", complete_fn=prefer_orig
        )
        assert verdict.wins == 0
        assert verdict.losses == 8
        assert verdict.p_regression == pytest.approx(2.0**-8)
        assert verdict.verdict == "regressed"

    def test_unparseable_responses_recorded_as_errors_never_fake_wins(self) -> None:
        calls = 0

        def flaky(messages):
            nonlocal calls
            calls += 1
            if calls <= 2:
                return "I cannot decide without format"
            content = messages[0]["content"]
            a_section = content.split("Response A:\n", 1)[1].split("\n\nResponse B:", 1)[0]
            return "VERDICT: A" if "TRAINED_REPLY" in a_section else "VERDICT: B"

        verdict = evaluate_pairwise(self._examples(7), "judge:flaky", complete_fn=flaky)
        assert verdict.errors == 1
        assert verdict.n == 6
        assert verdict.wins == 6
        assert verdict.verdict == "improved"
