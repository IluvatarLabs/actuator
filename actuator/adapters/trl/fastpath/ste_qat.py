"""Clean-room sub-4-bit straight-through estimator (STE) fake-quantization QAT.

Provides pure-PyTorch quantization-aware training over ``torch.nn.Linear`` layers
for two extreme-compression schemes:

- ``ste-1.58`` (BitNet b1.58 absmean 3-level STE): quantizes weights to
  ``{-1, 0, +1} * gamma`` where ``gamma = mean(|W|).clamp(min=1e-5)``, paired
  with per-token absmax INT8 activation STE.
- ``ste-2bit`` (symmetric 4-level stretched-elastic STE): quantizes weights to
  ``{-1.5, -0.5, +0.5, +1.5} * s`` where ``s = (1.248 * mean(|W|)).clamp(min=1e-5)``
  (the Lloyd-Max mid-riser step size for zero-mean Gaussian weights).

:class:`STEFakeQuantLinear` subclasses ``torch.nn.Linear`` and reuses the wrapped
layer's exact ``weight`` and ``bias`` parameters without copying storage, so PEFT
LoRA adapters, FSDP, optimizer parameter groups, tied weights, and ``state_dict``
serialization work unchanged. :func:`convert_ste_qat` restores every wrapped layer
back to a plain ``torch.nn.Linear`` at the end of training.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "STE_QAT_SCHEMES",
    "STEFakeQuantLinear",
    "convert_ste_qat",
    "prepare_ste_qat",
    "toggle_ste_qat",
]

STE_QAT_SCHEMES: tuple[str, ...] = ("ste-1.58", "ste-2bit")
"""Supported clean-room sub-4-bit STE QAT schemes."""

_EPS = 1e-5
_GAUSSIAN_2BIT_SCALE = 1.248
"""Ratio of optimal 4-level symmetric mid-riser step size to mean(|W|) for N(0, sigma^2)."""

_EXCLUDED_LEAF_NAMES = frozenset(
    {"lm_head", "embed_tokens", "wte", "wpe", "embed_in", "embed_out", "score"}
)
_LORA_PATH_PARTS = frozenset(
    {"lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "lora_magnitude_vector"}
)


def _ste_quantize_weight(weight: torch.Tensor, scheme: str) -> torch.Tensor:
    """Fake-quantize ``weight`` under ``scheme`` with a straight-through gradient estimator."""
    w_fp32 = weight.float()
    if scheme == "ste-1.58":
        gamma = w_fp32.abs().mean().clamp(min=_EPS)
        w_q = (w_fp32 / gamma).round().clamp(-1.0, 1.0) * gamma
    elif scheme == "ste-2bit":
        scale = (w_fp32.abs().mean() * _GAUSSIAN_2BIT_SCALE).clamp(min=_EPS)
        q_levels = (w_fp32 / scale - 0.5).round().clamp(-2.0, 1.0) + 0.5
        w_q = q_levels * scale
    else:
        raise ValueError(
            f"Unsupported STE QAT scheme {scheme!r}; expected one of {STE_QAT_SCHEMES}"
        )
    w_q = w_q.to(dtype=weight.dtype)
    return weight + (w_q - weight).detach()


def _ste_quantize_activations_int8(x: torch.Tensor) -> torch.Tensor:
    """Per-token absmax INT8 activation fake-quantization with straight-through gradient."""
    x_fp32 = x.float()
    scale = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=_EPS) / 127.0
    x_q = (x_fp32 / scale).round().clamp(-128.0, 127.0) * scale
    x_q = x_q.to(dtype=x.dtype)
    return x + (x_q - x).detach()


class STEFakeQuantLinear(nn.Linear):
    """Drop-in ``nn.Linear`` applying sub-4-bit STE fake-quantization in ``forward``.

    Construct via :meth:`from_linear` to reuse the existing ``weight`` and ``bias``
    ``nn.Parameter`` objects with zero extra weight allocation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        scheme: str = "ste-1.58",
        quantize_activations: bool | None = None,
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        if scheme not in STE_QAT_SCHEMES:
            raise ValueError(
                f"Unsupported STE QAT scheme {scheme!r}; expected one of {STE_QAT_SCHEMES}"
            )
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.scheme = scheme
        self.quantize_activations = (
            scheme == "ste-1.58" if quantize_activations is None else bool(quantize_activations)
        )
        self.fake_quant_enabled = True

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        scheme: str = "ste-1.58",
        quantize_activations: bool | None = None,
    ) -> STEFakeQuantLinear:
        """Wrap ``linear`` in-place without cloning its ``weight`` or ``bias`` parameters."""
        with torch.device("meta"):
            wrapped = cls(
                linear.in_features,
                linear.out_features,
                bias=False,
                scheme=scheme,
                quantize_activations=quantize_activations,
            )
        wrapped.weight = linear.weight
        wrapped.bias = linear.bias
        return wrapped

    def to_linear(self) -> nn.Linear:
        """Restore a plain ``torch.nn.Linear`` sharing the trained ``weight`` and ``bias``."""
        with torch.device("meta"):
            plain = nn.Linear(self.in_features, self.out_features, bias=False)
        plain.weight = self.weight
        plain.bias = self.bias
        return plain

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        if not self.fake_quant_enabled:
            return F.linear(input, self.weight, self.bias)
        x = _ste_quantize_activations_int8(input) if self.quantize_activations else input
        w = _ste_quantize_weight(self.weight, self.scheme)
        return F.linear(x, w, self.bias)

    def extra_repr(self) -> str:
        base = super().extra_repr()
        return (
            f"{base}, scheme={self.scheme!r}, "
            f"quantize_activations={self.quantize_activations}, "
            f"fake_quant_enabled={self.fake_quant_enabled}"
        )


def _output_embedding_ids(model: nn.Module) -> set[int]:
    """Collect module IDs for the output head and every descendant inside it.

    Walks ``head.modules()`` so PEFT ``ModulesToSaveWrapper`` children such as
    ``lm_head.modules_to_save.default`` and ``lm_head.original_module`` are excluded
    alongside the wrapper itself.
    """
    ids: set[int] = set()
    candidates: list[Any] = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        try:
            base = get_base()
            if base is not None:
                candidates.append(base)
        except Exception:  # noqa: BLE001
            pass
    raw_base = getattr(model, "base_model", None)
    if raw_base is not None:
        candidates.append(raw_base)
    for candidate in candidates:
        getter = getattr(candidate, "get_output_embeddings", None)
        if callable(getter):
            try:
                head = getter()
            except Exception:  # noqa: BLE001
                head = None
            if head is not None:
                ids.add(id(head))
                modules_fn = getattr(head, "modules", None)
                if callable(modules_fn):
                    for desc in modules_fn():
                        ids.add(id(desc))
    return ids


def prepare_ste_qat(
    model: nn.Module,
    scheme: str,
    *,
    quantize_activations: bool | None = None,
) -> int:
    """Replace eligible ``nn.Linear`` modules in ``model`` with :class:`STEFakeQuantLinear`.

    Excludes ``nn.Embedding``, the output head (``lm_head`` / ``get_output_embeddings()``
    and every descendant inside PEFT ``modules_to_save`` wrappers), and PEFT LoRA adapter
    projections (``lora_A`` / ``lora_B``). Safe to call both before PEFT attachment and
    mid-training after warmup. Returns the number of replaced layers.
    """
    if scheme not in STE_QAT_SCHEMES:
        raise ValueError(
            f"Unsupported STE QAT scheme {scheme!r}; expected one of {STE_QAT_SCHEMES}"
        )
    excluded_ids = _output_embedding_ids(model)
    targets: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if type(module) is not nn.Linear:
            continue
        if id(module) in excluded_ids:
            continue
        parts = name.split(".")
        if any(part in _LORA_PATH_PARTS or part in _EXCLUDED_LEAF_NAMES for part in parts):
            continue
        targets.append((name, module))

    for name, module in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(
            parent,
            child_name,
            STEFakeQuantLinear.from_linear(
                module,
                scheme=scheme,
                quantize_activations=quantize_activations,
            ),
        )
    return len(targets)


def convert_ste_qat(model: nn.Module) -> int:
    """Restore every :class:`STEFakeQuantLinear` in ``model`` back to a plain ``nn.Linear``.

    Returns the number of restored layers.
    """
    targets: list[tuple[str, STEFakeQuantLinear]] = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, STEFakeQuantLinear)
    ]
    for name, module in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, module.to_linear())
    return len(targets)


def toggle_ste_qat(model: nn.Module, enabled: bool) -> int:
    """Enable or disable fake-quantization on every :class:`STEFakeQuantLinear` in ``model``."""
    count = 0
    for module in model.modules():
        if isinstance(module, STEFakeQuantLinear):
            module.fake_quant_enabled = bool(enabled)
            count += 1
    return count
