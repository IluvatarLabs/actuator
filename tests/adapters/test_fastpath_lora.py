"""The fused LoRA functions against PEFT's own layers, differentiated by autograd.

Consumer: every training run on Actuator's own engine. A wrong term in a hand-written backward
trains a worse model without raising anything, and review cannot see arithmetic. Each test builds a
one-layer model of a family from a config (nothing is downloaded), applies a LoRA adapter with PEFT
to all seven projections the family has, copies it, fuses the copy with ``lora.install`` and
compares the copy's group with the original's: the output, the input gradient and every adapter
gradient. The families are Qwen2 (one of the four whose MLP computes SiLU, with biased query, key
and value projections), Qwen3.5 (SiLU, the gated query projection), Gemma 4 (the tanh approximation
of GELU) and gpt-oss (biased projections, and a mixture of experts in place of the gated MLP, which
the part must report it leaves). Both adapter factors start from random values, so no gradient is
zero by construction. Every base bias, which transformers initialises to zero, is set to random
values too, so a fused projection that dropped or misplaced its base bias would change the output.

With dropout above zero both sides draw their masks after the same ``torch.manual_seed``. The fused
path draws each mask with the layer's own dropout module, in the order PEFT's layers are called, on
a tensor of the shape, dtype and device PEFT gives that module; a dropout mask does not depend on
the values it multiplies, so both sides apply the same masks and the comparison stays exact.

On the CPU the model is in float64, where the two sides differ only in the order of their sums
(unit roundoff 1.1e-16, over sums of a few dozen terms); the tolerance, 1e-9 relative, sits orders
of magnitude above that and orders below what a wrong term does, which moves a result by its own
size. Where CUDA is present the same comparison also runs as training runs: a bfloat16 model with
float32 adapters under bfloat16 autocast, through the Triton kernels. Both sides then carry
bfloat16 rounding (2**-8 relative per rounding), and the tolerance is 2e-2 relative in Frobenius
norm.
"""

from __future__ import annotations

import contextlib
import copy
import importlib.util

import pytest

pytest.importorskip("peft")

import torch

from actuator.adapters.trl.fastpath import lora
from actuator.adapters.trl.fastpath.families import ASIDE

pytestmark = pytest.mark.trl

HIDDEN = 32
INTERMEDIATE = 48
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
DEVICES = ["cpu", "cuda"]
DROPOUTS = [0.0, 0.1]
SHARED = {
    "vocab_size": 64,
    "hidden_size": HIDDEN,
    "intermediate_size": INTERMEDIATE,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
}
"""The sizes every family's one-layer model shares: 4 query heads of 8 over 2 key and value
heads, so every projection reads ``HIDDEN`` features."""


def _qwen2():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    return Qwen2ForCausalLM(Qwen2Config(**SHARED))


def _qwen3_5():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    return Qwen3_5ForCausalLM(
        Qwen3_5TextConfig(**SHARED, head_dim=8, layer_types=["full_attention"])
    )


def _gemma4():
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig

    config = Gemma4TextConfig(
        **SHARED,
        head_dim=8,
        global_head_dim=8,
        layer_types=["full_attention"],
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=64,
        sliding_window=16,
    )
    return Gemma4ForCausalLM(config)


def _gpt_oss():
    from transformers import GptOssConfig, GptOssForCausalLM

    config = GptOssConfig(
        **SHARED,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention"],
        sliding_window=16,
    )
    return GptOssForCausalLM(config)


FAMILIES = {"qwen2": _qwen2, "qwen3_5_text": _qwen3_5, "gemma4_text": _gemma4, "gpt_oss": _gpt_oss}
GATED = ["qwen2", "qwen3_5_text", "gemma4_text"]
"""The families whose MLP is the gated MLP the fused function computes."""
BIASED = {"qwen2": {"q_proj"}, "gpt_oss": {"q_proj", "o_proj"}}
"""Which of the two compared projections carry a base bias in each family's configuration, so
that the bias and no-bias cases are both compared."""


@pytest.mark.parametrize("family", GATED)
@pytest.mark.parametrize("dropout", DROPOUTS)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_mlp_matches_peft(device: str, dropout: float, family: str) -> None:
    """The MLP group: gate, up and down projections with the family's activation between them."""
    reference, fused, report = _models(family, device, dropout)
    assert report["active"] and report["mlp"] == 1, report
    _compare(_layer(reference).mlp, _layer(fused).mlp, device, "FusedLoraMLPBackward")


def test_mixture_of_experts_mlp_is_reported_left_with_its_reason() -> None:
    """gpt-oss's MLP is a router over experts, not the gated MLP: the part fuses none of it and
    its report says so, with the clause the family's row holds, while its projections are fused
    (the next test compares them)."""
    _, _, report = _models("gpt_oss", "cpu", 0.0)
    assert report["active"] and report["mlp"] == 0, report
    assert report["not_fused"] == {f"mlp: {ASIDE['gpt_oss']['mlp']}": 1}, report


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dropout", DROPOUTS)
@pytest.mark.parametrize("device", DEVICES)
def test_fused_projection_matches_peft(device: str, dropout: float, family: str) -> None:
    """A single projection, the query's and the output's, each with whatever bias its family puts
    on its base layer (Qwen2's query and every gpt-oss projection carry one)."""
    reference, fused, report = _models(family, device, dropout)
    assert report["active"] and report["projections"] == 4, report
    for attr in ("q_proj", "o_proj"):
        expected = getattr(_layer(reference).self_attn, attr)
        actual = getattr(_layer(fused).self_attn, attr)
        bias = expected.base_layer.bias
        biased = bias is not None and bool(bias.abs().max() > 0)
        assert biased == (attr in BIASED.get(family, ())), (family, attr)
        _compare(expected, actual, device, "FusedLoraLinearBackward")


def _models(family: str, device: str, dropout: float):
    """A one-layer model of ``family`` with a LoRA adapter (PEFT's, the reference) and a copy of
    it fused by ``lora.install``, both in training mode."""
    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("the training-precision case needs a CUDA device with bfloat16")
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    dtype = torch.float64 if device == "cpu" else torch.bfloat16
    base = FAMILIES[family]().to(device=device, dtype=dtype)
    with torch.no_grad():
        for module in base.modules():
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.normal_()
    adapter = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=dropout,
        target_modules=TARGETS,
        init_lora_weights=False,  # both factors random, not B = 0
    )
    reference = get_peft_model(base, adapter)
    reference.train()
    fused = copy.deepcopy(reference)
    report = lora.install(fused)
    if report["mlp"] and device == "cuda" and importlib.util.find_spec("triton") is not None:
        assert report["activation"] == "one Triton kernel each way", report
    return reference, fused, report


def _layer(model):
    return model.get_base_model().model.layers[0]


def _compare(reference, fused, device: str, backward: str) -> None:
    """The same input, random state and upstream gradient through both modules; the output, the
    input gradient and every adapter gradient compared."""
    dtype = torch.float64 if device == "cpu" else torch.bfloat16
    first = reference.gate_proj if backward == "FusedLoraMLPBackward" else reference
    features = first.base_layer.in_features
    torch.manual_seed(0)
    data = torch.randn(2, 5, features, device=device, dtype=dtype)
    leaves = (data.clone().requires_grad_(), data.clone().requires_grad_())
    # Inputs produced by an operation, as a norm's output is, so the fused MLP writes its input
    # gradient over its input's storage as it does inside a decoder layer.
    inputs = (leaves[0] * 1, leaves[1] * 1)
    outputs = []
    for module, x in zip((reference, fused), inputs):
        torch.manual_seed(1)
        with _precision(device):
            outputs.append(module(x))
    assert type(outputs[1].grad_fn).__name__ == backward, outputs[1].grad_fn
    grad = torch.randn_like(outputs[0])
    for output in outputs:
        output.backward(grad)
    _close(outputs[1].detach(), outputs[0].detach(), device, "output")
    _close(leaves[1].grad, leaves[0].grad, device, "input gradient")
    adapters = [
        [(name, p) for name, p in module.named_parameters() if p.requires_grad]
        for module in (reference, fused)
    ]
    assert adapters[0], "no adapter matrix trains"
    assert [name for name, _ in adapters[0]] == [name for name, _ in adapters[1]]
    for (name, expected), (_, actual) in zip(*adapters):
        _close(actual.grad, expected.grad, device, f"gradient of {name}")


def _precision(device: str):
    """Training's precision on CUDA, bfloat16 autocast; on the CPU none (float64 throughout)."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _close(actual, expected, device: str, what: str) -> None:
    assert actual is not None and expected is not None, f"{what}: missing"
    assert expected.abs().max() > 0, f"{what}: zero, so equality would prove nothing"
    if device == "cpu":
        torch.testing.assert_close(
            actual, expected, rtol=1e-9, atol=1e-12, msg=lambda detail: f"{what}: {detail}"
        )
    else:
        error = ((actual.double() - expected.double()).norm() / expected.double().norm()).item()
        assert error < 2e-2, f"{what}: relative error {error:.3g}"
