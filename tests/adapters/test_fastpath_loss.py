"""The engine's SFT loss against TRL 1.14.2's own chunked loss on the same hidden states, head and
labels.

Consumer: every SFT run on Actuator's own engine; a wrong shift, divisor or term in the kernel
trains a worse model silently, and review cannot see a kernel's arithmetic. One batch holds what
the trainer hands the loss: the divisor as a tensor on the device, as transformers passes it;
ignored labels; more positions than one chunk and a vocabulary wider than one kernel step; targets
set to their position's largest logit, so the correct count is not zero; an incoming gradient ``s``
other than 1 (the processes' count). It runs in bfloat16, and in float32 under bfloat16 autocast
(a float32 checkpoint with a LoRA adapter: bfloat16 logits, a float32 gradient).

Both sides take the logits from the same bfloat16 product and work in float32 on them, so the loss
and the entropy differ only in float32 summation order and Triton's exp and log (1e-5 relative),
and the counts are equal. Each side rounds every ``dL/dz`` to bfloat16 once (2**-8 relative), and a
position's ``dL/dz`` sum to at most ``2s/N``, which moves a gradient element by at most
``s * 2**-6 * max|W| / N``; the two products' roundings and this side's multiplication by ``s`` add
``3 * 2**-8`` of the largest gradient. A wrong shift, divisor or target is off by the gradient's own
size. Skips without a CUDA device with bfloat16, TRL or Triton.

DPO, beside it: the method the part overrides on TRL's ``DPOTrainer`` against TRL's own, on one
batch of a chosen and a rejected answer of different lengths after a shared prompt, more completion
positions than one chunk, and TRL's sigmoid objective on what each returns. Both read the same
hidden states (a leaf, as the decoder stack's output) and the same head, so what differs is only
how the log-probabilities and their gradient are made: the per-sequence sums the objective reads,
the entropy and the loss to float32 summation order (1e-5 relative), and the hidden states'
gradient by the SFT case's bound, with the objective's coefficient on each position, at most
``BETA`` in size, in place of ``s / N``. TRL's backward keeps ``dL/dz`` in float32 where this one
rounds it once, so only one side carries that rounding, inside the same bound.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl", reason="the TRL adapter needs the trl extra")
pytest.importorskip("triton", reason="Triton is not installed")
if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
    pytest.skip("no CUDA device with bfloat16", allow_module_level=True)

from trl import DPOTrainer  # noqa: E402
from trl.trainer.sft_trainer import _CHUNKED_LM_HEAD_CHUNK_SIZE, _chunked_cross_entropy_loss  # noqa: E402

from actuator.adapters.trl.fastpath import loss  # noqa: E402

ROWS, LENGTH, WIDTH, VOCAB, SCALE = 2, 600, 64, 10_000, 3.0
BETA, PROMPT, ANSWERS = 0.1, 100, (700, 350)
"""DPO's batch: TRL's default beta; a prompt of 100 tokens, then a chosen answer of 700 and a
rejected one of 350 (1,050 completion positions, more than two chunks of 512)."""


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
def test_loss_and_gradient_match_trl(dtype):
    torch.manual_seed(0)
    head = (0.5 * torch.randn(VOCAB, WIDTH, device="cuda")).to(dtype)
    hidden = torch.randn(ROWS, LENGTH, WIDTH, device="cuda", dtype=dtype)
    labels = torch.randint(VOCAB, (ROWS, LENGTH), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        labels[:, 1::3] = (hidden[:, :-1:3] @ head.t()).argmax(-1)
    labels[:, :100] = -100
    divisor = 4 * labels[:, 1:].ne(-100).sum()
    assert loss._trial(torch.bfloat16, VOCAB, head.device) is None
    ours = _run(loss._loss, hidden, head, labels, None, divisor, loss._ROW_BYTES // 2)
    trl = _run(
        _chunked_cross_entropy_loss, hidden, head, _CHUNKED_LM_HEAD_CHUNK_SIZE,
        labels=labels, num_items_in_batch=divisor,
    )
    assert trl[1] > 0, "no target is its position's largest logit, so the count checks nothing"
    torch.testing.assert_close(ours[0], trl[0], rtol=1e-5, atol=0)
    torch.testing.assert_close(ours[2], trl[2], rtol=1e-5, atol=0)
    assert (ours[1].item(), ours[3].item()) == (trl[1].item(), trl[3].item())
    expected = trl[4].float()
    bound = SCALE * 2**-6 * head.float().abs().max() / divisor + 3 * 2**-8 * expected.abs().max()
    assert (ours[4].float() - expected).abs().max() <= bound


@pytest.mark.parametrize("softcap", [30.0, 50.0])
def test_softcapped_loss_and_gradient_match_pytorch(softcap):
    """Gemma-style final_logit_softcapping (cap * tanh(logits / cap)) inside the Triton chunked CE
    kernel matches PyTorch's float32 reference for loss, entropy, correct count, and dL/dh."""
    torch.manual_seed(7)
    head = (0.5 * torch.randn(VOCAB, WIDTH, device="cuda")).to(torch.bfloat16)
    hidden = (2.5 * torch.randn(ROWS, LENGTH, WIDTH, device="cuda")).to(torch.bfloat16)
    labels = torch.randint(VOCAB, (ROWS, LENGTH), device="cuda")
    labels[:, :100] = -100
    divisor = 4 * labels[:, 1:].ne(-100).sum()
    assert loss._trial(torch.bfloat16, VOCAB, head.device, softcap=softcap) is None

    ours = _run(
        loss._loss,
        hidden,
        head,
        labels,
        None,
        divisor,
        loss._ROW_BYTES // 2,
        softcap=softcap,
    )

    # PyTorch reference: matmul in bfloat16 (matching autocast), softcap + CE in float32.
    ref_leaf = hidden.clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = ref_leaf[:, :-1] @ head.t()
    z = softcap * torch.tanh(raw.float() / softcap)
    targets = labels[:, 1:].reshape(-1)
    z_flat = z.reshape(-1, VOCAB)
    valid = targets != -100
    log_p = torch.log_softmax(z_flat[valid], dim=-1)
    ref_loss = -log_p.gather(-1, targets[valid].unsqueeze(-1)).squeeze(-1).sum() / divisor
    ref_entropy = -(log_p.exp() * log_p).sum()
    ref_correct = (z_flat[valid].argmax(-1) == targets[valid]).sum()
    (SCALE * ref_loss).backward()

    torch.testing.assert_close(ours[0], ref_loss.detach(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(ours[2], ref_entropy.detach(), rtol=1e-4, atol=1e-3)
    assert ours[1].item() == ref_correct.item()
    expected = ref_leaf.grad.float()
    bound = SCALE * 2**-5 * head.float().abs().max() / divisor + 4 * 2**-8 * expected.abs().max()
    assert (ours[4].float() - expected).abs().max() <= bound


def _run(function, hidden, *args, **kwargs):
    """The loss, correct count, summed entropy and labelled count, and the hidden states' gradient:
    the forward under the trainer's bfloat16 autocast, the backward outside it."""
    leaf = hidden.clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        value, correct, entropy, labelled = function(leaf, *args, **kwargs)
    (SCALE * value).backward()
    return value.detach(), correct, entropy, labelled, leaf.grad


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=str)
def test_dpo_log_probabilities_loss_and_gradient_match_trl(dtype):
    torch.manual_seed(0)
    length = PROMPT + max(ANSWERS)
    head = (0.5 * torch.randn(VOCAB, WIDTH, device="cuda")).to(dtype)
    hidden = torch.randn(2, length, WIDTH, device="cuda", dtype=dtype)
    ids = torch.randint(VOCAB, (2, length), device="cuda")
    completion = torch.zeros_like(ids)
    attention = torch.zeros_like(ids)
    for row, answer in enumerate(ANSWERS):  # row 0 chosen, row 1 rejected, right-padded
        completion[row, PROMPT : PROMPT + answer] = 1
        attention[row, : PROMPT + answer] = 1
    assert loss._trial(torch.bfloat16, VOCAB, head.device) is None
    ours = _dpo(loss._FusedDPO._get_per_token_logps_and_entropies, hidden, head, ids, completion,
                attention)
    trl = _dpo(DPOTrainer._get_per_token_logps_and_entropies, hidden, head, ids, completion,
               attention)
    for got, want in zip(ours[:3], trl[:3]):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=0)
    expected = trl[3].float()
    assert expected.abs().max() > 0, "no gradient reached the hidden states"
    bound = BETA * 2**-6 * head.float().abs().max() + 3 * 2**-8 * expected.abs().max()
    assert (ours[3].float() - expected).abs().max() <= bound


def test_fused_token_nll_and_dpo_no_entropy_match_reference():
    """Single-pass no-grad Triton CE (used for DPO ref pass & fast in-process eval) matches
    PyTorch cross_entropy and returns None entropy."""
    torch.manual_seed(3)
    head = (0.5 * torch.randn(VOCAB, WIDTH, device="cuda")).to(torch.bfloat16)
    hidden = torch.randn(700, WIDTH, device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(VOCAB, (700,), device="cuda")

    got = loss.fused_token_nll(hidden, head, targets)
    want = torch.nn.functional.cross_entropy((hidden @ head.t()).float(), targets, reduction="none")
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)

    # Also verify _FusedDPO(..., compute_entropy=False) under no_grad matches full DPO logps.
    from transformers import Qwen2Config

    length = PROMPT + max(ANSWERS)
    hid_dpo = torch.randn(2, length, WIDTH, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(VOCAB, (2, length), device="cuda")
    completion = torch.zeros_like(ids)
    attention = torch.zeros_like(ids)
    for row, answer in enumerate(ANSWERS):
        completion[row, PROMPT : PROMPT + answer] = 1
        attention[row, : PROMPT + answer] = 1

    class Stack(torch.nn.Module):
        def forward(self, **_):
            return SimpleNamespace(last_hidden_state=hid_dpo)

    class Causal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = Qwen2Config(vocab_size=VOCAB, hidden_size=WIDTH)
            self.base_model = Stack()
            self.lm_head = torch.nn.Linear(WIDTH, VOCAB, bias=False, device="cuda", dtype=head.dtype)
            self.lm_head.weight.data.copy_(head)
            self.lm_head.weight.requires_grad_(False)

        def get_output_embeddings(self):
            return self.lm_head

    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(unwrap_model=lambda m, **_: m, autocast=nullcontext),
        _is_vlm=False,
    )
    kwargs = {"input_ids": ids, "attention_mask": attention, "use_cache": False}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lp_fast, ent_fast, _ = loss._FusedDPO._get_per_token_logps_and_entropies(
            trainer, Causal(), kwargs, ids, completion, compute_entropy=False
        )
        lp_ref, _, _ = DPOTrainer._get_per_token_logps_and_entropies(
            trainer, Causal(), kwargs, ids, completion
        )
    assert ent_fast is None
    torch.testing.assert_close(lp_fast.sum(dim=1), lp_ref.sum(dim=1), rtol=1e-5, atol=0)

    # Also verify per_token=True with need=True and compute_entropy=False returns None entropy
    # while computing exact logps and gradients.
    leaf = hidden.clone().requires_grad_()
    logps_grad, ent_grad = loss._token_logps(leaf, head, targets, compute_entropy=False)
    assert ent_grad is None
    torch.testing.assert_close(-logps_grad.detach(), want, rtol=1e-5, atol=1e-5)
    logps_grad.sum().backward()
    assert leaf.grad is not None and torch.isfinite(leaf.grad).all()


def _dpo(method, hidden, head, ids, completion, attention):
    """``method`` as a ``DPOTrainer`` calls it, on a causal model whose decoder stack returns
    ``hidden`` (a fresh leaf) and whose head is ``head``, frozen, under the trainer's bfloat16
    autocast; then TRL's sigmoid objective with the reference's log-probabilities at zero, and its
    backward. Returns the per-sequence log-probabilities, the entropy summed over the completion,
    the loss and the hidden states' gradient."""
    from transformers import Qwen2Config

    leaf = hidden.clone().requires_grad_()

    class Stack(torch.nn.Module):
        def forward(self, **_):
            return SimpleNamespace(last_hidden_state=leaf)

    class Causal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = Qwen2Config(vocab_size=VOCAB, hidden_size=WIDTH)
            self.base_model = Stack()
            self.lm_head = torch.nn.Linear(WIDTH, VOCAB, bias=False, device="cuda", dtype=head.dtype)
            self.lm_head.weight.data.copy_(head)
            self.lm_head.weight.requires_grad_(False)

        def get_output_embeddings(self):
            return self.lm_head

    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(unwrap_model=lambda model, **_: model, autocast=nullcontext),
        _is_vlm=False,
    )
    kwargs = {"input_ids": ids, "attention_mask": attention, "use_cache": False}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logps, entropies, _ = method(trainer, Causal(), kwargs, ids, completion)
    chosen, rejected = logps.sum(dim=1)
    objective = -torch.nn.functional.logsigmoid(BETA * (chosen - rejected))
    objective.backward()
    entropy = (entropies * completion[:, 1:]).sum()
    return logps.sum(dim=1).detach(), entropy.detach(), objective.detach(), leaf.grad
