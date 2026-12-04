"""Unit tests for actuator.control.preserve."""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from actuator.control.preserve import (  # noqa: E402
    PreservationAnchor,
    PreservationAnchorConfig,
    mix_replay_dataset,
)


class _ToyLoraModel(torch.nn.Module):
    """Minimal LoRA-like model exposing ``disable_adapter()`` without PEFT."""

    def __init__(self, vocab: int = 16, hidden: int = 8) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.base_head = torch.nn.Linear(hidden, vocab, bias=False)
        self.lora_head = torch.nn.Linear(hidden, vocab, bias=False)
        for p in self.embed.parameters():
            p.requires_grad_(False)
        for p in self.base_head.parameters():
            p.requires_grad_(False)
        torch.nn.init.normal_(self.lora_head.weight, std=0.2)
        self._adapter_enabled = True
        self.disabled_calls = 0

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = self._adapter_enabled
        self._adapter_enabled = False
        try:
            yield
        finally:
            self._adapter_enabled = prev

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        logits = self.base_head(h)
        if self._adapter_enabled:
            logits = logits + self.lora_head(h)
        else:
            self.disabled_calls += 1
        return SimpleNamespace(logits=logits)


def test_preservation_anchor_kl_math_direction_mask_and_grad() -> None:
    torch.manual_seed(0)
    p = torch.randn(2, 5, 7, requires_grad=True)
    r = torch.randn(2, 5, 7)
    labels = torch.tensor([[-100, -100, 1, 2, 3], [-100, 4, 5, -100, -100]])

    # Identical logits -> KL == 0
    fwd = PreservationAnchor(PreservationAnchorConfig(kl_coef=0.1, direction="forward"))
    assert fwd.compute_kl(r.clone(), r, labels=labels).item() == pytest.approx(0.0, abs=1e-6)

    # Forward KL(ref || pol) matches analytical sum on masked shifted tokens
    kl_fwd = fwd.compute_kl(p, r, labels=labels)
    assert kl_fwd.requires_grad
    assert kl_fwd.item() > 0.0
    mask = labels[:, 1:] != -100
    log_p = torch.log_softmax(p[:, :-1, :][mask].float(), dim=-1)
    log_r = torch.log_softmax(r[:, :-1, :][mask].float(), dim=-1)
    expected_fwd = (log_r.exp() * (log_r - log_p)).sum(dim=-1).mean()
    assert kl_fwd.item() == pytest.approx(expected_fwd.item(), rel=1e-5)

    # Reverse KL(pol || ref) is also positive and differentiable wrt p
    rev = PreservationAnchor(PreservationAnchorConfig(kl_coef=0.1, direction="reverse"))
    kl_rev = rev.compute_kl(p, r, labels=labels)
    assert kl_rev.requires_grad
    expected_rev = (log_p.exp() * (log_p - log_r)).sum(dim=-1).mean()
    assert kl_rev.item() == pytest.approx(expected_rev.item(), rel=1e-5)

    # All-masked labels return 0 cleanly without NaN
    all_masked = torch.full_like(labels, -100)
    zero_kl = fwd.compute_kl(p, r, labels=all_masked)
    assert zero_kl.item() == 0.0


def test_preservation_anchor_uses_disable_adapter_and_every_n_steps() -> None:
    torch.manual_seed(1)
    model = _ToyLoraModel()
    inputs = {
        "input_ids": torch.randint(0, 16, (2, 6)),
        "attention_mask": torch.ones(2, 6, dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 1, 2, 3, 4], [-100, 2, 3, 4, 5, 6]]),
    }
    anchor = PreservationAnchor(PreservationAnchorConfig(kl_coef=0.25, every_n_steps=2))

    # Step 0 -> active; runs disable_adapter() under no_grad and flows grad ONLY into lora_head
    out0 = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    pen0 = anchor.penalty(model, inputs, out0.logits, step=0)
    assert pen0 is not None
    assert model.disabled_calls == 1
    assert model._adapter_enabled is True
    pen0.backward()
    assert model.lora_head.weight.grad is not None
    assert model.base_head.weight.grad is None
    assert anchor.steps_applied == 1
    assert anchor.last_step == 0

    # Step 1 -> skipped by every_n_steps=2 (zero extra forward)
    out1 = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    assert anchor.penalty(model, inputs, out1.logits, step=1) is None
    assert model.disabled_calls == 1

    # State round-trip
    blob = json.dumps(anchor.state_dict())
    restored = PreservationAnchor(anchor.config)
    restored.load_state_dict(json.loads(blob))
    assert restored.state_dict() == anchor.state_dict()


def test_wrap_compute_loss_folds_kl_and_handles_missing_logits() -> None:
    torch.manual_seed(2)
    model = _ToyLoraModel()
    inputs = {
        "input_ids": torch.randint(0, 16, (2, 5)),
        "attention_mask": torch.ones(2, 5, dtype=torch.long),
        "labels": torch.randint(0, 16, (2, 5)),
    }

    class DummyTrainer:
        def __init__(self, emit_logits: bool = True) -> None:
            self.state = SimpleNamespace(global_step=0)
            self.emit_logits = emit_logits
            self.current_gradient_accumulation_steps = 1
            self.model_accepts_loss_kwargs = False
            self.compute_loss_func = None

        def compute_loss(self, m, inp, return_outputs=False, num_items_in_batch=None):
            out = m(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
            loss = out.logits.pow(2).mean()
            payload = out if self.emit_logits else SimpleNamespace(logits=None)
            return (loss, payload) if return_outputs else loss

    trainer = DummyTrainer(emit_logits=True)
    anchor = PreservationAnchor(PreservationAnchorConfig(kl_coef=0.5, every_n_steps=1))
    anchor.wrap_compute_loss(trainer)

    base_loss = model(input_ids=inputs["input_ids"]).logits.pow(2).mean().item()
    combined = trainer.compute_loss(model, inputs)
    assert combined.item() > base_loss
    assert anchor.steps_applied == 1

    # Missing logits (e.g., fused chunked CE) degrades gracefully without crashing
    fused_trainer = DummyTrainer(emit_logits=False)
    anchor2 = PreservationAnchor(PreservationAnchorConfig(kl_coef=0.5))
    anchor2.wrap_compute_loss(fused_trainer)
    loss_only = fused_trainer.compute_loss(model, inputs)
    assert loss_only.item() == pytest.approx(base_loss, rel=1e-5)
    assert anchor2.steps_applied == 0


def test_mix_replay_dataset_sequences_and_hf_dataset() -> None:
    train_rows = [{"src": "train", "i": i} for i in range(80)]
    replay_rows = [{"src": "replay", "i": i} for i in range(10)]

    # Ratio 0.0 -> identity
    assert mix_replay_dataset(train_rows, replay_rows, 0.0) is train_rows

    # Ratio 0.2 -> 20 replay rows added to 80 train rows (20 / 100 = 0.20)
    mixed = mix_replay_dataset(train_rows, replay_rows, 0.2, seed=42)
    assert len(mixed) == 100
    assert sum(1 for r in mixed if r["src"] == "replay") == 20
    # Deterministic with same seed
    assert mixed == mix_replay_dataset(train_rows, replay_rows, 0.2, seed=42)

    with pytest.raises(ValueError, match="ratio"):
        mix_replay_dataset(train_rows, replay_rows, 1.0)

    datasets = pytest.importorskip("datasets")
    train_hf = datasets.Dataset.from_list(train_rows)
    replay_hf = datasets.Dataset.from_list(replay_rows)
    mixed_hf = mix_replay_dataset(train_hf, replay_hf, 0.2, seed=42)
    assert len(mixed_hf) == 100
    assert sum(1 for s in mixed_hf["src"] if s == "replay") == 20
