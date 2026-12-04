"""The engine's own RMSNorm against transformers' forward and the closed form, on a GPU.

Consumers: every run on Actuator's own engine (a wrong kernel term trains a worse model silently)
and the readings that compare a forward outside training with one on transformers' norms (the DPO
anchor tier's drift, the distillation tier's probe KL). The training-mode case runs once for each
of the two ways a family's norm computes (the module documentation): Qwen2's, which rounds the
normalised row first, and the three that round once, Qwen3.5's with its offset of one, Gemma 4's
and gpt-oss's. Skips without CUDA, bfloat16 or Triton.
"""

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl", reason="the TRL adapter needs the trl extra")
pytest.importorskip("triton", reason="Triton is not installed")
if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
    pytest.skip("needs a CUDA device with bfloat16", allow_module_level=True)

from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm  # noqa: E402
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRMSNorm  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm  # noqa: E402

from actuator.adapters.trl.fastpath import norm  # noqa: E402

SHAPE = (2, 377, 3584)  # 754 rows, more than a GPU's multiprocessors; a width not a power of 2
EPS = 1e-6
NORMS = {
    # family: (its norm class, the offset its weight is taken with, whether it rounds n first)
    "qwen2": (Qwen2RMSNorm, 0.0, True),
    "qwen3_5_text": (Qwen3_5RMSNorm, 1.0, False),
    "gemma4_text": (Gemma4RMSNorm, 0.0, False),
    "gpt_oss": (GptOssRMSNorm, 0.0, False),
}


def _installed(cls, dtype, trains):
    torch.manual_seed(0)
    module = cls(SHAPE[-1], eps=EPS).to("cuda", dtype)
    torch.nn.init.normal_(module.weight, 1.0, 0.5).requires_grad_(trains)  # mixed signs and sizes
    untouched = copy.deepcopy(module)
    report = norm.install(torch.nn.ModuleDict({"norm": module}))
    assert report["active"] and report["modules"] == 1, report
    return module, untouched


@pytest.mark.parametrize("family", NORMS)
@pytest.mark.parametrize("trains", [False, True], ids=["frozen", "trains"])
def test_training_mode_runs_the_kernels_within_the_stated_bounds(trains, family):
    """bfloat16. The output is transformers' except where ``r``'s last float32 bits carry a value
    over a rounding point, by two steps at most there (one where the norm rounds once; the module
    documentation); a few float32 steps against a spacing of 2^-8 or more make that rare: the mark
    is 1 element in 1,000. The gradients against the closed form in float64, with the weight taken
    with the class's offset and the weight's gradient read off the normalised row as the class
    rounds it, stay within 2^-7 of the largest magnitude; the upstream gradient carries the input,
    so the term ``n mean(g n)`` is of the gradient's own size and a wrong factor in it shows, and a
    missing offset moves ``g`` by the gradient itself. The kernel writes over the upstream gradient
    where the class rounds first: it gets a copy."""
    cls, offset, first = NORMS[family]
    module = _installed(cls, torch.bfloat16, trains)[0].train()
    x = torch.randn(SHAPE, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    upstream = torch.randn_like(x) + x.detach()
    y = module(x)
    assert type(y.grad_fn).__name__ == "FusedRMSNormBackward", y.grad_fn
    want = type(module).forward(module, x.detach()).detach()
    assert y.dtype == want.dtype
    steps = (y.detach().view(torch.int16).int() - want.view(torch.int16).int()).abs()
    assert steps.max() <= 2 and steps.ne(0).double().mean() <= 1e-3, steps.max()
    got = torch.autograd.grad(y, (x, module.weight) if trains else (x,), upstream.clone())
    x64, dy64 = x.detach().double(), upstream.double()
    r = (x64.pow(2).mean(-1, keepdim=True) + EPS).rsqrt()
    n, g = x64 * r, dy64 * (offset + module.weight.detach().double())
    read = n.bfloat16() if first else n
    exact = (r * (g - n * (g * n).mean(-1, keepdim=True)), (dy64 * read).sum((0, 1)))
    for gradient, closed in zip(got, exact):
        assert (gradient.double() - closed).abs().max() <= 2**-7 * closed.abs().max()


def test_evaluation_mode_is_the_class_forward_bit_for_bit():
    """With a gradient and without, the output and both gradients equal the untouched copy's: a
    reading outside training is the one taken before the install. In float32, a full-weight run's
    norms, nothing rounds the normalised row, so a kernel's ``r`` would show wherever it differs.
    The route to the class's forward is the same for every family's norm, so one class shows it."""
    module, untouched = _installed(Qwen2RMSNorm, torch.float32, trains=True)
    x, upstream = torch.randn(2, *SHAPE, device="cuda")
    results = []
    for each in (module.eval(), untouched.eval()):
        with torch.no_grad():
            plain = each(x)
        leaf = x.clone().requires_grad_()
        y = each(leaf)
        results.append([plain, y, *torch.autograd.grad(y, (leaf, each.weight), upstream.clone())])
    assert all(torch.equal(a, b) for a, b in zip(*results))
