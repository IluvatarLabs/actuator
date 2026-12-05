"""Fast in-process evaluation: adapter toggling, zero extra loads, and real PEFT verification.

Verifies that ``score_in_process``, ``baseline_in_process``, and ``trained_in_process``:
1. Toggle ``disable_adapter()`` / ``enable_adapter()`` cleanly (both imperative
   wrappers and real ``peft.PeftModel`` context managers) without spawning a
   subprocess or loading a second model copy;
2. Run under ``torch.no_grad()`` and ``model.eval()``, restoring ``model.training``
   and ``config.use_cache`` afterwards even on errors;
3. Produce the exact ``HeldoutScore`` structure (including ``answers`` and
   multi-EOS-aware ``answers_eos``) consumed by ``heldout.block`` and ``ship_gate``.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from actuator.adapters.trl.measure import (
    baseline_in_process,
    score_in_process,
    trained_in_process,
)
from actuator.audit.shipgate import ship_gate
from actuator.eval.heldout import HeldoutScore


class _MiniTokenizer:
    """Minimal byte-level tokenizer for fast CPU in-process tests."""

    eos_token = "<eos>"
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self, *, eos_token_id: int | list[int] = 2) -> None:
        self.eos_token_id = eos_token_id
        self.chat_template = None

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        ids = [((ord(ch) % 24) + 4) for ch in text]
        if text.endswith(self.eos_token):
            eos = self.eos_token_id[0] if isinstance(self.eos_token_id, list) else self.eos_token_id
            ids = ids[: -len(self.eos_token)] + [eos]
        return {"input_ids": ids or [4]}

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(((i - 4) % 24) + ord("a")) for i in ids if i >= 4)


class _MockImperativePeftModel(torch.nn.Module):
    """Mock PEFT model exposing imperative ``disable_adapter()`` / ``enable_adapter()``."""

    def __init__(self, vocab_size: int = 32, *, trained_favors_target: bool = True) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.adapter_enabled = True
        self.disable_calls = 0
        self.enable_calls = 0
        self.seen_training_flags: list[bool] = []
        self.seen_grad_enabled: list[bool] = []
        self.trained_favors_target = trained_favors_target
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(max_position_embeddings=512, use_cache=False)
        self.generation_config = SimpleNamespace(max_new_tokens=32, eos_token_id=2)

    def disable_adapter(self) -> None:
        self.disable_calls += 1
        self.adapter_enabled = False

    def enable_adapter(self) -> None:
        self.enable_calls += 1
        self.adapter_enabled = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        self.seen_training_flags.append(self.training)
        self.seen_grad_enabled.append(torch.is_grad_enabled())
        bsz, seq = input_ids.shape
        logits = torch.zeros((bsz, seq, self.vocab_size), dtype=torch.float32, device=input_ids.device)
        # Predict the next token cleanly when adapter is active; uniform/noisy when disabled.
        if self.adapter_enabled and self.trained_favors_target and seq > 1:
            next_toks = input_ids[:, 1:].clamp(0, self.vocab_size - 1)
            logits[:, :-1, :].scatter_(2, next_toks.unsqueeze(-1), 6.0)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        self.seen_training_flags.append(self.training)
        self.seen_grad_enabled.append(torch.is_grad_enabled())
        bsz = input_ids.shape[0]
        eos_cfg = kwargs.get("generation_config").eos_token_id
        eos = eos_cfg[-1] if isinstance(eos_cfg, list) else eos_cfg
        if self.adapter_enabled:
            tail = torch.tensor([[6, 7, 8, eos]] * bsz, dtype=torch.long, device=input_ids.device)
        else:
            tail = torch.tensor([[4, 5, eos, 0]] * bsz, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, tail], dim=1)


class _MockContextManagerPeftModel(_MockImperativePeftModel):
    """Mock matching real ``peft.PeftModel`` where ``disable_adapter()`` is a context manager."""

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disable_calls += 1
        prev = self.adapter_enabled
        self.adapter_enabled = False
        try:
            yield
        finally:
            self.enable_calls += 1
            self.adapter_enabled = prev


def test_baseline_and_trained_in_process_toggle_imperative_adapter_and_restore_state() -> None:
    model = _MockImperativePeftModel()
    model.train(True)
    assert model.training is True
    assert model.config.use_cache is False

    tok = _MiniTokenizer()
    rows = [{"prompt": f"q{i}:", "completion": f"ans{i}"} for i in range(12)]

    base = baseline_in_process(model, tok, rows, batch_size=4, examples=5, max_new_tokens=16)
    assert isinstance(base, HeldoutScore)
    assert base.metric == "nll"
    assert base.n == 12
    assert len(base.answers) == 5
    assert base.answers_eos == (True, True, True, True, True)
    # Adapter toggled off during baseline, then restored on exit!
    assert model.disable_calls == 1
    assert model.enable_calls == 1
    assert model.adapter_enabled is True
    # Training state & use_cache restored cleanly!
    assert model.training is True
    assert model.config.use_cache is False
    assert all(flag is False for flag in model.seen_training_flags)
    assert all(grad is False for grad in model.seen_grad_enabled)

    trained = trained_in_process(model, tok, rows, batch_size=4, examples=5, max_new_tokens=16)
    assert trained.metric == "nll"
    assert trained.n == 12
    assert trained.mean < base.mean
    assert trained.answers != base.answers
    assert trained.answers_eos == (True, True, True, True, True)
    assert model.training is True

    verdict = ship_gate({"heldout": (base, trained)})
    assert verdict.status == "certified"
    assert verdict.verdict == "improved"
    assert verdict.certified is True


def test_context_manager_peft_disable_adapter_works_cleanly() -> None:
    model = _MockContextManagerPeftModel()
    model.train(True)
    tok = _MiniTokenizer()
    rows = [{"prompt": f"p{i}:", "completion": f"ok{i}"} for i in range(8)]

    base = baseline_in_process(model, tok, rows, examples=3, max_new_tokens=12)
    assert model.disable_calls == 1
    assert model.enable_calls == 1
    assert model.adapter_enabled is True
    assert model.training is True
    assert base.n == 8


def test_in_process_handles_multi_eos_token_ids() -> None:
    """Models like Llama 3 configure eos_token_id as a list of ints; EOS detection must match any."""
    model = _MockImperativePeftModel()
    model.generation_config.eos_token_id = [2, 29]
    tok = _MiniTokenizer(eos_token_id=[2, 29])
    rows = [{"prompt": "hi", "completion": "bye"} for _ in range(6)]
    scored = score_in_process(model, tok, rows, examples=4, max_new_tokens=16, use_adapter=True)
    assert scored.answers_eos == (True, True, True, True)


def test_in_process_supports_preference_margin_and_reward_callable() -> None:
    model = _MockImperativePeftModel()
    tok = _MiniTokenizer()
    pref_rows = [
        {"prompt": f"ask {i}:", "chosen": "good answer", "rejected": "bad"}
        for i in range(6)
    ]
    margin_score = score_in_process(model, tok, pref_rows, examples=2, max_new_tokens=12)
    assert margin_score.metric == "margin"
    assert margin_score.n == 6
    assert len(margin_score.answers) == 2

    prompt_rows = [{"prompt": f"solve {i}"} for i in range(6)]
    reward_score = score_in_process(
        model,
        tok,
        prompt_rows,
        examples=3,
        max_new_tokens=12,
        reward=lambda rows_in, completions: [1.0 if c else 0.0 for c in completions],
    )
    assert reward_score.metric == "reward"
    assert reward_score.values == (1.0,) * 6
    assert len(reward_score.answers) == 3


def test_real_peft_lora_model_disable_adapter_in_process() -> None:
    """Real tiny transformers + PEFT LoRA model on CPU verifying true PeftModel.disable_adapter()."""
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")

    torch.manual_seed(0)
    cfg = transformers.GPT2Config(
        vocab_size=32,
        n_positions=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    base_model = transformers.GPT2LMHeadModel(cfg)
    lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=4,
        target_modules=["c_attn"],
        fan_in_fan_out=True,
        task_type="CAUSAL_LM",
    )
    peft_model = peft.get_peft_model(base_model, lora_cfg)
    # Perturb lora_B so active adapter logits genuinely differ from base weights.
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.5)
    peft_model.train(True)

    tok = _MiniTokenizer()
    rows = [{"prompt": f"abc{i}", "completion": f"def{i}"} for i in range(6)]

    base_score = baseline_in_process(peft_model, tok, rows, batch_size=2, examples=2, max_new_tokens=8)
    assert peft_model.training is True
    assert peft_model._adapters_disabled is False

    trained_score = trained_in_process(peft_model, tok, rows, batch_size=2, examples=2, max_new_tokens=8)
    assert peft_model.training is True
    assert base_score.values != trained_score.values
    assert len(base_score.answers) == 2
    assert len(trained_score.answers) == 2


def test_default_greedy_sanity_cap_is_1024_tokens() -> None:
    import inspect

    from actuator.adapters.trl.measure import generate_in_process, score_in_process

    assert inspect.signature(generate_in_process).parameters["max_new_tokens"].default == 1024
    assert inspect.signature(score_in_process).parameters["max_new_tokens"].default == 1024
