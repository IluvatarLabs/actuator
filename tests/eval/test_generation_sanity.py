"""Generation sanity gate and small-dataset split recommendations.

Proves that infinite repetition loops (including 1,024-token repeats without
EOS), EOS termination collapse, empty replies, and garbage tokens are caught
automatically and block certification even when teacher-forced NLL improves.
"""

from __future__ import annotations

import pytest

from actuator.audit.shipgate import ship_gate
from actuator.eval.heldout import HeldoutScore, block, recommend_split
from actuator.eval.sanity import (
    check_generation_sanity,
    detect_garbage,
    detect_repetition_loop,
)


class TestRepetitionAndGarbageDetection:
    def test_catches_1024_token_infinite_phrase_loop(self) -> None:
        """Simulates a no-EOS fine-tuned model stuck repeating a phrase for ~1,024 tokens."""
        looped = ("The answer is clearly forty two because of the formula. " * 100).strip()
        is_loop, reason = detect_repetition_loop(looped)
        assert is_loop is True
        assert reason is not None

    def test_catches_short_4gram_consecutive_loop(self) -> None:
        stutter = "Here is the summary: please check the logs please check the logs please check the logs please check the logs please check the logs."
        is_loop, _ = detect_repetition_loop(stutter)
        assert is_loop is True

    def test_catches_single_token_stutter_and_char_flood(self) -> None:
        assert detect_repetition_loop("yes " * 20)[0] is True
        assert detect_repetition_loop("a" * 64)[0] is True

    def test_does_not_flag_clean_prose_code_or_json(self) -> None:
        clean_samples = [
            "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts.",
            '{"items": [{"id": 1, "name": "alpha"}, {"id": 2, "name": "beta"}, {"id": 3, "name": "gamma"}]}',
            "def add(a: int, b: int) -> int:\n    return a + b\n\ndef multiply(a: int, b: int) -> int:\n    return a * b\n",
            "- First inspect the input schema.\n- Next validate every field.\n- Finally write the output file.",
        ]
        for text in clean_samples:
            assert detect_repetition_loop(text)[0] is False, f"false positive on: {text!r}"
            assert detect_garbage(text)[0] is False

    def test_catches_replacement_character_collapse(self) -> None:
        garbled = "Here is the output: \ufffd\ufffd\ufffd\ufffd\ufffd"
        is_bad, reason = detect_garbage(garbled)
        assert is_bad is True
        assert "replacement" in (reason or "").lower()


class TestGenerationSanityBlocksCertification:
    def test_looping_model_with_improved_nll_never_certifies(self) -> None:
        """Teacher-forced NLL drops cleanly on 50/50 rows, yet every trained greedy reply loops.

        Verdict MUST mark status='generation_warning' and certified=False!
        """
        base_nll = [2.2] * 50
        trained_nll = [1.1] * 50  # massive NLL improvement on every single row!

        base_answers = (
            "The capital of France is Paris.",
            "Water boils at 100 degrees Celsius.",
            "Two plus two equals four.",
            "Python uses indentation to define code blocks.",
            "Mars is the fourth planet from the Sun.",
        )
        trained_answers = tuple((answer + " ") * 120 for answer in base_answers)
        base_score = HeldoutScore(
            "nll", tuple(base_nll), base_answers, answers_eos=(True,) * 5
        )
        trained_score = HeldoutScore(
            "nll", tuple(trained_nll), trained_answers, answers_eos=(False,) * 5
        )

        sanity = check_generation_sanity(
            base_answers,
            trained_answers,
            eos_base=base_score.answers_eos,
            eos_trained=trained_score.answers_eos,
        )
        assert sanity.passed is False
        assert sanity.loop_count_trained == 5
        assert sanity.failed_only_trained == 5
        assert sanity.eos_rate_base == 1.0
        assert sanity.eos_rate_trained == 0.0

        verdict = ship_gate({"heldout": (base_score, trained_score)})
        assert verdict.status == "generation_warning"
        assert verdict.verdict == "generation_warning"
        assert verdict.certified is False
        assert verdict.blocks_export is False  # advisory by default
        assert verdict.checks[0].verdict == "generation_warning"

        strict = ship_gate({"heldout": (base_score, trained_score)}, strict_gate=True)
        assert strict.status == "generation_warning"
        assert strict.certified is False
        assert strict.blocks_export is True

        held_block = block(
            base_score,
            trained_score,
            verdict=verdict.checks[0].verdict,
            shown=[],
        )
        assert held_block["generation_sanity"]["passed"] is False
        assert held_block["generation_sanity"]["loop_count_trained"] == 5

    def test_one_more_looping_reply_than_the_original_is_not_a_verdict(self) -> None:
        """The 0.2.3 audit's run: 3 of 8 trained replies looped against 2 of 8 original ones
        (two of them on the same prompts). A one-reply difference at eight replies is what
        greedy decoding gives by chance, so it must not decide the outcome."""
        loop = "Turkey and bacon and egg and cheese wrap. " * 40
        base = [loop, loop, *[f"A clean answer number {i}." for i in range(6)]]
        trained = [loop, loop, loop, *[f"Another clean answer {i}." for i in range(5)]]
        sanity = check_generation_sanity(
            base, trained, eos_base=[True] * 8, eos_trained=[False, True, True, *[True] * 5]
        )
        assert (sanity.loop_count_base, sanity.loop_count_trained) == (2, 3)
        assert sanity.passed is True

    @pytest.mark.parametrize(
        ("n", "trained", "original", "flagged"),
        [
            (5, 4, 0, True),  # main's "EOS collapsed from 100% to 20%": must still be caught
            (5, 3, 1, True),
            (5, 3, 2, False),
            (5, 2, 1, False),  # notebook 01's run in the 0.2.3 audit
            (8, 4, 2, True),
            (8, 6, 1, True),
            (8, 7, 2, True),
            (8, 3, 2, False),  # the shipped recipe's run in the 0.2.3 audit
        ],
    )
    def test_replies_that_do_not_stop_on_half_or_more(
        self, n: int, trained: int, original: int, flagged: bool
    ) -> None:
        """Half or more of the checked replies not stopping, and two more than the original's,
        is a collapse at any count of replies; a reply more than the original is not."""
        answers = [f"A clean answer number {i}." for i in range(n)]
        sanity = check_generation_sanity(
            answers,
            answers,
            eos_base=[i >= original for i in range(n)],
            eos_trained=[i >= trained for i in range(n)],
        )
        assert sanity.passed is not flagged

    def test_eos_collapse_without_loops_still_blocks_certification(self) -> None:
        base_answers = tuple(f"Clean concise answer number {i}." for i in range(5))
        trained_answers = tuple(
            f"Answer {i} rambling endlessly across distinct topics "
            f"{' '.join(f'word{i}_{j}' for j in range(40))}"
            for i in range(5)
        )
        sanity = check_generation_sanity(
            base_answers,
            trained_answers,
            eos_base=(True, True, True, True, True),
            eos_trained=(False, False, False, False, False),
        )
        assert sanity.passed is False
        assert sanity.eos_rate_base == 1.0
        assert sanity.eos_rate_trained == 0.0
        assert sanity.failed_only_trained == 5

    def test_empty_reply_collapse_detected(self) -> None:
        base_answers = ("Hello world.", "Another reply.", "Third reply.", "Fourth reply.", "Fifth reply.")
        trained_answers = ("", "", "Third reply.", "Fourth reply.", "Fifth reply.")
        sanity = check_generation_sanity(base_answers, trained_answers)
        assert sanity.passed is False
        assert sanity.empty_count_trained == 2
        assert any("empty" in w.lower() for w in sanity.warnings)


class TestSmallDatasetSplitRecommendation:
    def test_below_30_rows_skips_split_with_clear_advisory(self) -> None:
        for n in (0, 2, 10, 20, 29):
            rec = recommend_split(n)
            assert rec.should_split is False
            assert rec.train_rows == n
            assert rec.heldout_rows == 0
            assert rec.advisory is not None
            assert "30" in rec.advisory

    def test_30_or_more_rows_recommends_resolvable_split(self) -> None:
        rec30 = recommend_split(30)
        assert rec30.should_split is True
        assert rec30.heldout_rows == 5  # bumped from 3 to statistical floor of 5
        assert rec30.train_rows == 25
        assert rec30.advisory is None

        rec200 = recommend_split(200)
        assert rec200.should_split is True
        assert rec200.heldout_rows == 20
        assert rec200.train_rows == 180

        rec5000 = recommend_split(5000)
        assert rec5000.should_split is True
        assert rec5000.heldout_rows == 200  # capped at MAX_ROWS
        assert rec5000.train_rows == 4800
