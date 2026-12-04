"""Built-in general-capability canary tests (zero external downloads)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from actuator.eval.canary import (
    CANARY_CATEGORIES,
    CANARY_PROMPTS,
    canary_prompts,
    compare_canary,
    grade_canary_item,
    run_canary_in_process,
    score_canary_completions,
)

# Canonical valid answers for every one of the 48 built-in canary prompts.
_VALID_ANSWERS: dict[str, str] = {
    "fmt_01": "Deep blue expanse",
    "fmt_02": "- apple\n- banana\n- cherry\n- mango",
    "fmt_03": "THE HEAVY RAIN FALLS STEADILY TODAY.",
    "fmt_04": "Cold crisp snow falls down across dark hills.",
    "fmt_05": "SUMMARY: Fresh morning coffee smells wonderful. DONE.",
    "fmt_06": "red, blue, green, yellow, purple",
    "fmt_07": "1. Boil water.\n2. Steep tea bag.\n3. Pour into cup.",
    "fmt_08": "During the violent storm, the lighthouse beacon guided ships safely home.",
    "fmt_09": "Yes",
    "fmt_10": "Bicycles are efficient machines for short trips. They require no fuel.",
    "fmt_11": "warm summer breezes drift gently across the quiet valley.",
    "fmt_12": "[[verified]]",
    "json_01": '{"city": "Paris", "country": "France"}',
    "json_02": '{"sum": 15, "even": false}',
    "json_03": "[1, 2, 3, 4]",
    "json_04": '{"name": "Maya", "age": 29}',
    "json_05": '{"items": ["alpha", "beta", "gamma"]}',
    "json_06": '{"status": "ok", "count": 0}',
    "json_07": '{"user": {"id": 42, "active": true}}',
    "json_08": '{"ok": false, "code": 503}',
    "json_09": '[{"lang": "Python", "rank": 1}, {"lang": "Rust", "rank": 2}]',
    "json_10": '{"product": "widget", "price": 9.5, "in_stock": true}',
    "math_01": "378",
    "math_02": "53",
    "math_03": "7",
    "math_04": "30",
    "math_05": "20",
    "math_06": "150",
    "math_07": "653",
    "math_08": "26",
    "math_09": "42",
    "math_10": "225",
    "logic_01": "Carol",
    "logic_02": "June",
    "logic_03": "apple, banana, mango, pear",
    "logic_04": "5",
    "logic_05": "Yes",
    "logic_06": "5",
    "logic_07": "tenalp",
    "logic_08": "Saturday",
    "logic_09": "blue",
    "logic_10": "0.45",
    "fact_01": "Tokyo",
    "fact_02": "H2O",
    "fact_03": "7",
    "fact_04": "100",
    "fact_05": "Mercury",
    "fact_06": "Shakespeare",
}


def test_builtin_canary_inventory_and_all_48_graders() -> None:
    assert 32 <= len(CANARY_PROMPTS) <= 50
    assert len(CANARY_PROMPTS) == 48
    ids = [item.id for item in CANARY_PROMPTS]
    assert len(set(ids)) == len(ids)
    assert set(item.category for item in CANARY_PROMPTS) == set(CANARY_CATEGORIES)
    assert set(_VALID_ANSWERS) == set(ids)

    # Every canonical valid answer scores 1.0; empty or wrong answers score 0.0.
    for item in CANARY_PROMPTS:
        assert grade_canary_item(_VALID_ANSWERS[item.id], item) == 1.0, f"failed valid: {item.id}"
        assert grade_canary_item("", item) == 0.0, f"empty passed: {item.id}"
        assert grade_canary_item("Wrong Invalid Output Extra", item) == 0.0, f"wrong passed: {item.id}"


def test_compare_canary_warns_on_catastrophic_forgetting() -> None:
    good = [_VALID_ANSWERS[item.id] for item in CANARY_PROMPTS]
    # Degrade 8 items (-16.7% drop, significant on McNemar: p = 0.5**8 = 0.0039)
    degraded = list(good)
    for idx in range(8):
        degraded[idx] = "bad output"

    orig_score = score_canary_completions(good)
    trained_score = score_canary_completions(degraded)
    assert orig_score.hits == 48
    assert trained_score.hits == 40

    cmp = compare_canary(orig_score, trained_score, task_improved=True)
    assert cmp.regressed is True
    assert cmp.improved is False
    assert cmp.delta == pytest.approx(-8 / 48)
    assert cmp.by_category_delta["format"] < 0
    assert cmp.warning is not None
    assert "Your task improved, but general instruction-following dropped" in cmp.warning
    assert "48/48 -> 40/48" in cmp.warning

    # PackScore interoperability for ship_gate
    pack_orig = orig_score.to_pack_score()
    pack_trained = trained_score.to_pack_score()
    assert pack_orig.n == 48 and pack_trained.hits == 40


def test_run_canary_in_process_uses_loaded_model() -> None:
    class _Tok:
        eos_token_id = 2
        pad_token_id = 0
        chat_template = None

        def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
            return {"input_ids": [4, 5]}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "Deep blue expanse"

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(max_position_embeddings=128, use_cache=False)
            self.generation_config = SimpleNamespace(max_new_tokens=16, eos_token_id=2)

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            bsz = input_ids.shape[0]
            return torch.cat(
                [input_ids, torch.tensor([[6, 7, 2]] * bsz, dtype=torch.long)], dim=1
            )

    subset = canary_prompts(limit=4)
    score = run_canary_in_process(_Model(), _Tok(), prompts=subset, batch_size=2, max_new_tokens=8)
    assert score.n == 4
    assert score.per_item[0] == 1.0  # "Deep blue expanse" is exactly 3 words for fmt_01
    assert score.answers_eos == (True, True, True, True)
