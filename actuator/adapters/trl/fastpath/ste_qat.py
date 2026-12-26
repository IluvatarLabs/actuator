"""Clean-room sub-4-bit straight-through estimator (STE) fake-quantization QAT."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from actuator.adapters.trl._appliance_runtime import _HEADS, _LORA_PARTS

_EPS = 1e-5
_GAUSSIAN_2BIT_SCALE = 1.248
_SKIPPED_PATH_PARTS = _HEADS | _LORA_PARTS


class STEFakeQuantLinear(nn.Linear):
    """An ``nn.Linear`` that fake-quantizes its weight, and for ``ste-1.58`` its input."""

    scheme: str

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = input
        if self.scheme == "ste-1.58":
            xf = input.float()
            xs = xf.abs().amax(dim=-1, keepdim=True).clamp(min=_EPS) / 127.0
            xq = ((xf / xs).round().clamp(-128.0, 127.0) * xs).to(dtype=input.dtype)
            x = input + (xq - input).detach()
        wf = self.weight.float()
        if self.scheme == "ste-1.58":
            gamma = wf.abs().mean().clamp(min=_EPS)
            wq = (wf / gamma).round().clamp(-1.0, 1.0) * gamma
        else:
            scale = (wf.abs().mean() * _GAUSSIAN_2BIT_SCALE).clamp(min=_EPS)
            wq = ((wf / scale - 0.5).round().clamp(-2.0, 1.0) + 0.5) * scale
        weight = self.weight + (wq.to(dtype=self.weight.dtype) - self.weight).detach()
        return F.linear(x, weight, self.bias)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, scheme={self.scheme!r}"


def _over(cls: type[nn.Linear], linear: nn.Linear) -> nn.Linear:
    """A ``cls`` over ``linear``'s own weight and bias."""
    made = cls(linear.in_features, linear.out_features, bias=False, device="meta")
    made.weight = linear.weight
    made.bias = linear.bias
    return made


def prepare_ste_qat(model: nn.Module, scheme: str) -> int:
    """Replace eligible ``nn.Linear`` modules in ``model`` with :class:`STEFakeQuantLinear`."""
    head = model.get_output_embeddings()
    excluded = set() if head is None else set(head.modules())
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if type(module) is nn.Linear
        and module not in excluded
        and _SKIPPED_PATH_PARTS.isdisjoint(name.split("."))
    ]
    for name, module in targets:
        fake = _over(STEFakeQuantLinear, module)
        fake.scheme = scheme
        model.set_submodule(name, fake)
    return len(targets)


def convert_ste_qat(model: nn.Module) -> int:
    """Restore every :class:`STEFakeQuantLinear` in ``model`` back to a plain ``nn.Linear``."""
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, STEFakeQuantLinear)]
    for name, module in targets:
        model.set_submodule(name, _over(nn.Linear, module))
    return len(targets)
