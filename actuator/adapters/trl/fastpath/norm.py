"""The engine's own RMSNorm (the ``fused_norm`` part): one Triton kernel launch forward and one
backward for the final norm and each decoder layer's norms in training mode, in place of their
module's forward.

**What it computes.** For a row ``x`` of width ``d``, a weight ``w`` and an epsilon ``eps`` (Zhang
and Sennrich, "Root Mean Square Layer Normalization", arXiv:1910.07467), what transformers 5.15.1
computes for the norm class of each family in :data:`MODEL_TYPES` (``families.FAMILIES``' ``norm``
column). Every one computes ``r = 1 / sqrt(mean(x^2) + eps)`` and ``n = x r`` in float32; they
differ in where they round and in what multiplies ``n``, in one of two ways.

*Rounded first* (Llama, Mistral, Qwen2, Qwen3: ``models/llama/modeling_llama.py:62-67``,
``models/mistral/modeling_mistral.py:191-196``, ``models/qwen2/modeling_qwen2.py:247-252``,
``models/qwen3/modeling_qwen3.py:59-64``):

    n = x r                            in float32, then rounded to the dtype of x
    y = w n                            in the dtype torch promotes the two dtypes to

*Rounded once* (:data:`_ROUNDED_ONCE`: Qwen3.5's, ``models/qwen3_5/modeling_qwen3_5.py:720-734``,
which multiplies by ``1 + w``; Gemma 4's, ``models/gemma4/modeling_gemma4.py:197-215``, and
gpt-oss's, ``models/gpt_oss/modeling_gpt_oss.py:48-62``, which multiply by ``w``):

    y = (o + w) n                      in float32, then rounded to the dtype of x

with ``o`` the class's offset, 1 or 0. These are the two casting modes and the offset liger-kernel
parametrises its RMSNorm by for the same families (liger-kernel 0.8.4
``transformers/monkey_patch.py:71-109``: ``casting_mode`` "llama" or "gemma", ``offset``; Qwen3.5's
norms with offset 1 and "gemma" at ``:3292-3294``, Gemma 4's with offset 0 and "gemma" at
``:1450-1452``).

The forward kernel rounds where transformers does: in the first way ``n`` to the input's dtype
with ties to even (Triton's narrowing cast, triton 3.7.1 ``language/semantic.py:813-819``,
``:847-851``; torch's, torch 2.13.0 ``include/torch/headeronly/util/BFloat16.h:100``,
``:130-136``), then the product in float32, rounded once to the output's dtype (torch's arithmetic
type for a half-precision operation is float32, ``include/ATen/OpMathType.h:15-27``); in the second
way only the float32 product, once. What differs is ``r``: the kernel sums the squares in another
order than torch's reduction and takes Triton's reciprocal square root (Gemma 4 raises to the
power -0.5), so ``r`` can differ from transformers' in its last float32 bits. For a float32 input
the output can then differ by a few float32 steps. For a bfloat16 or float16 input it is
transformers' own except where that difference carries a value across a rounding point of the
input's dtype: in the first way ``n`` then differs by one step of that dtype and ``y`` by ``w``
times that step, rounded, which is at most two steps of the output where the weight has the
input's dtype; in the second way ``y`` differs by one step. Autocast changes neither side: of the
operations in transformers' forwards only ``pow`` and ``rsqrt`` fall under an autocast policy, the
float32 one, and their inputs are float32 already (``include/ATen/autocast_mode.h:820-853``,
``:855-872``).

The backward kernel, with ``g = (dL/dy) (o + w)`` and ``n`` recomputed in float32:

    dL/dx = r (g - n mean(g n))
    dL/dw = the sum over rows of (dL/dy) round(n), or (dL/dy) n in the second way
                                                        only where ``w`` requires a gradient

the derivative of ``y`` with each rounding taken as the identity, as autograd takes the casts in
transformers' forwards. In the first way, for a half-precision input autograd rounds ``g`` to that
dtype before using it (the gradient of the rounded ``n`` takes ``n``'s dtype); the kernel keeps it
in float32, so the two gradients agree within the rounding of the input's dtype. In the second way
autograd keeps ``g`` in float32 too, and rounds ``dL/dx`` once, to the input's dtype, as the kernel
does. The weight's gradient is summed per program in float32 over its rows and the programs' sums
are added by torch; a frozen weight (every LoRA run) gets no gradient and no work for one.

**Not torch's own operator.** ``torch.nn.functional.rms_norm`` calls ``torch.rms_norm``
(torch 2.13.0 ``torch/nn/functional.py:3006``), which is on autocast's float32 list
(``include/ATen/autocast_mode.h:855``, ``:876``), whose policy casts every input to float32 before
the operation runs (``:422``). Under mixed precision it computes and returns float32 where
transformers' forward returns the input's dtype, and cast back to that dtype its output is rounded
once, after the weight, where the first way rounds the normalised row first.

**Memory.** The forward allocates its output and saves the input and the weight; ``r`` is not
kept but recomputed by the backward from the input row it reads anyway. In the first way the
input's gradient is written over the gradient that arrives (below), so the backward of a frozen
weight allocates nothing; in the second way it gets a buffer of its own. A weight that trains adds
one float32 row per program, at most one per multiprocessor.

**Where the input's gradient is written over the arriving gradient.** In the first way, where the
two have one dtype (a weight and an input of one dtype; otherwise it gets a buffer of its own).
That is safe where nothing reads the arriving gradient after this backward, which holds for the
three norms :func:`install` replaces in those four families:

- a decoder layer's input norm is read only by the attention module's query, key and value
  projections (``modeling_llama.py:305-316``, ``:254-256``; ``modeling_mistral.py:221-232``,
  ``:150-152``; ``modeling_qwen2.py:279-290``, ``:206-208``; ``modeling_qwen3.py:304-315``,
  ``:252-254``);
- its post-attention norm only by the MLP's gate and up projections (``modeling_llama.py:320-322``,
  ``:175``; ``modeling_mistral.py:236-238``, ``:47``; ``modeling_qwen2.py:294-296``, ``:47``;
  ``modeling_qwen3.py:319-321``, ``:82``);
- the final norm's output is the decoder stack's last hidden state (``modeling_llama.py:413``,
  ``modeling_mistral.py:386``, ``modeling_qwen2.py:398-402``, ``modeling_qwen3.py:423``), which
  the output head or a loss over the hidden states reads.

Each of those readers returns an input gradient it computed for the call (a linear layer's matrix
product; PEFT's LoRA layer, the sum of its base and adapter products; the fused LoRA functions, a
new buffer for a projection and, for the MLP, the storage of its own saved input, which is this
norm's output), and where one output has several readers autograd adds their gradients before this
backward receives the sum. liger-kernel 0.8.4 makes the same arrangement for these three norms by
default (``transformers/monkey_patch.py:71``, ``:1808-1816``; ``ops/rms_norm.py:550-553``). A loss
that reads the final hidden states must therefore return a gradient for them that nothing reads
after it. In the second way the gradient is never written over: a Gemma 4 layer adds the output
of its post-attention and post-feedforward norms to the residual stream
(``modeling_gemma4.py:1411-1412``, ``:1432-1433``), and the sum's backward hands the residual
branch the very gradient it hands the norm. liger-kernel patches those families' norms with
``in_place=False`` for the same reason (``:1450-1452``, ``:3292-3294``).

**Where it runs.** :func:`install` binds :func:`_forward` to each replaced module, and every call
reads the module's own ``training`` flag. In training mode, in eager execution, it runs
:class:`FusedRMSNorm`, with a gradient or without one. In evaluation mode it runs the forward of the
module's own transformers class, so in a forward outside training (evaluation, generation for a
sample, a probe forward compared with a reference taken before the install) the norm's output, and
every gradient through it, is bit for bit what its class computes. The flag, not whether a
gradient is needed, decides: a probe forward in evaluation mode can carry a gradient, and
transformers checkpoints a decoder layer only in training mode (``modeling_layers.py:79-80``), so
a layer's first forward and its recomputation in the backward, both in training mode, compute the
same function whichever of them records a graph. Inside a ``torch.compile`` region it runs the
class's forward too, plain torch operations the compiler traces and fuses, so the norm never
breaks the region's graph. A call in training mode that records no graph (no gradient enabled, or
neither input requires one: generation inside a training step, a reentrant checkpoint's first
forward) leaves its output without a ``grad_fn``, so nothing holds what it saved once it returns;
transformers' default checkpoint, the non-reentrant one (``modeling_utils.py:3202``), keeps a
placeholder for each tensor the first forward saves and runs the forward again in the backward
(torch 2.13.0 ``utils/checkpoint.py:1153-1163``).

The replaced modules are those of the family's own norm class held under a name of :data:`_SITES`
(or of :data:`_MORE_SITES`) with a weight: the decoder stack's ``norm`` and a decoder layer's
``input_layernorm`` and ``post_attention_layernorm``, the norms liger-kernel 0.8.4's patch
replaces on a loaded model of each of the four families (``monkey_patch.py:314-322``,
``:778-786``, ``:1808-1816``, ``:1866-1873``), and of Qwen3.5 and gpt-oss (``:3297-3302``,
``:2007-2011``), and a Gemma 4 layer's ``pre_feedforward_layernorm`` and
``post_feedforward_layernorm`` beside its two, as Liger's Gemma 4 patch does (``:1523-1534``). A
norm of the class with no weight (Gemma 4's ``with_scale`` off, as its router's ``norm``) is left
as it is. The per-head query and key norms (Qwen3's,
``modeling_qwen3.py:237-238``; Qwen3.5's and Gemma 4's) keep transformers' forward. Triton launches
on the current CUDA device (``runtime/jit.py:713-714``), so a module is replaced only where its
weight is on that device, the one the engine holds the whole model on.

**On the host,** a forward call does the mode and compile tests, autograd's function call, one
output allocation, the launch and what the backward needs; a backward call, the launch and, for a
weight that trains, its partial sums' allocation and their sum. Every shape and launch setting is
fixed by :func:`install` per module.

:func:`install` reports ``active``, ``modules`` (the norms replaced), ``why_not`` and ``skipped``
(the norms of the covered classes it left, counted by reason).
"""

from __future__ import annotations

import importlib.util
import types
from typing import Any

import torch

from actuator.adapters.trl.fastpath.families import FAMILIES, family

__all__ = ["MODEL_TYPES", "FusedRMSNorm", "install", "unavailable"]

_ROUNDED_ONCE = {
    "Qwen3_5RMSNorm": (1.0, "eps"),
    "Gemma4RMSNorm": (0.0, "eps"),
    "GptOssRMSNorm": (0.0, "variance_epsilon"),
}
"""The norm classes of the second way (the module documentation), each with its offset ``o`` and
the attribute that holds its epsilon (``modeling_qwen3_5.py:723``, ``modeling_gemma4.py:200``,
``modeling_gpt_oss.py:55``). Every other class of the table's ``norm`` column computes the first
way and holds its epsilon as ``variance_epsilon``."""

MODEL_TYPES: frozenset[str] = frozenset(
    key for key, row in FAMILIES.items() if row.norm is not None
)
"""The families (``families.family``) whose norm this part replaces: each family's norm class in
transformers 5.15.1 has the forward the kernels compute (the module documentation)."""

_CLASSES = {
    f"{row.module}.{row.norm}": _ROUNDED_ONCE.get(row.norm, (0.0, "variance_epsilon"))
    for row in FAMILIES.values()
    if row.norm is not None
}
"""Each covered norm class, by module and name, to its offset and its epsilon's attribute; a class
of the first way has offset 0."""

_SITES = ("norm", "input_layernorm", "post_attention_layernorm")
"""The attribute names a replaced norm is held under in every family: the decoder stack's final
norm and each decoder layer's two."""

_MORE_SITES = {"Gemma4RMSNorm": ("pre_feedforward_layernorm", "post_feedforward_layernorm")}
"""The names beside :data:`_SITES` a class's norms are replaced under: a Gemma 4 decoder layer's two
around its MLP (``modeling_gemma4.py:987-988``, ``:1369-1370``), the one family of the table that
holds norms there."""

_KERNELS: tuple[Any, Any] | None = None
"""The forward and backward kernels, built on the first :func:`install` that replaces a norm."""


def unavailable() -> str | None:
    """Why the kernels cannot run on this machine, or ``None``: they need a CUDA device and
    Triton. It loads no model and builds no kernel."""
    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    if importlib.util.find_spec("triton") is None:
        return "Triton is not installed here"
    return None


def install(model: Any) -> dict[str, Any]:
    """Replace the forward of every norm of ``model`` the part covers (the module documentation's
    "Where it runs") and report it. ``model`` is the trainer's model: the PEFT model once TRL has
    applied the adapter, or the transformers model of a full-weight run.

    Before any forward is replaced, the kernels are built and run once forward and backward on
    fixed values for each weight dtype and arithmetic among the norms (in that dtype, at the
    model's width, with a weight that trains where theirs do), so a machine where they cannot build
    or run leaves every norm as it is and reports why. Installing draws nothing from torch's random
    number generators."""
    found, skipped = _candidates(model)
    if not found:
        if skipped:
            reason, count = max(skipped.items(), key=lambda item: item[1])
            why = (
                f"no norm of the model can take the kernel (most often: {reason}; {count} of "
                f"{sum(skipped.values())})"
            )
        else:
            config = getattr(model, "config", None)
            key = None if config is None else family(config)
            why = (
                f"the model holds no RMSNorm of the families {', '.join(sorted(MODEL_TYPES))}; "
                f"its family is {key!r}"
            )
        return _report(0, why, skipped)
    launches = _launches(found)
    why = _prepare(found, launches)
    if why is not None:
        return _report(0, why, skipped)
    for module, launch in zip(found, launches):
        module._fused_norm_launch = launch
        module.forward = types.MethodType(_forward, module)
    return _report(len(found), None, skipped)


def _report(modules: int, why_not: str | None, skipped: dict[str, int]) -> dict[str, Any]:
    return {"active": modules > 0, "modules": modules, "why_not": why_not, "skipped": skipped}


def _candidates(model: Any) -> tuple[list[Any], dict[str, int]]:
    """The norms to replace, and the other modules of the covered classes counted by reason."""
    device = None
    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    found: list[Any] = []
    skipped: dict[str, int] = {}
    for name, module in model.named_modules():
        if f"{type(module).__module__}.{type(module).__qualname__}" not in _CLASSES:
            continue
        sites = _SITES + _MORE_SITES.get(type(module).__qualname__, ())
        if name.rpartition(".")[2] not in sites:
            reason = f"it is held under a name other than {', '.join(sites[:-1])} or {sites[-1]}"
        elif getattr(module, "weight", None) is None:
            reason = "it has no weight to scale by"
        elif "forward" in vars(module):
            reason = "its forward is already replaced"
        elif module.weight.device != device:
            reason = "its weight is not on the CUDA device this process trains on"
        else:
            found.append(module)
            continue
        skipped[reason] = skipped.get(reason, 0) + 1
    return found, skipped


def _launches(found: list[Any]) -> list[tuple[float, int, int, int, int, float, bool]]:
    """Each norm's ``(eps, width, block, warps, programs, offset, rounded_first)``: its epsilon
    and width; the power of two at least the width, which one program spans; a warp per 256 of
    the block, at least one and at most eight; the device's multiprocessors, the most programs a
    weight's gradient is summed over; and its class's arithmetic (:data:`_CLASSES`), the offset and
    whether it rounds ``n`` first."""
    multiprocessors: dict[Any, int] = {}
    launches = []
    for module in found:
        weight = module.weight
        if weight.device not in multiprocessors:
            properties = torch.cuda.get_device_properties(weight.device)
            multiprocessors[weight.device] = properties.multi_processor_count
        width = weight.shape[0]
        block = 1 << (width - 1).bit_length()
        warps = min(max(block // 256, 1), 8)
        name = type(module).__qualname__
        offset, eps = _CLASSES[f"{type(module).__module__}.{name}"]
        launches.append(
            (
                getattr(module, eps),
                width,
                block,
                warps,
                multiprocessors[weight.device],
                offset,
                name not in _ROUNDED_ONCE,
            )
        )
    return launches


def _prepare(
    found: list[Any], launches: list[tuple[float, int, int, int, int, float, bool]]
) -> str | None:
    """Build the kernels and run each once forward and backward per weight dtype, width,
    arithmetic and trainability among ``found``, on fixed values; ``None``, or why they cannot run
    here."""
    global _KERNELS
    tried = set()
    try:
        if _KERNELS is None:
            _KERNELS = _build()
        for module, launch in zip(found, launches):
            weight = module.weight
            kind = (weight.dtype, weight.requires_grad, launch)
            if kind in tried:
                continue
            tried.add(kind)
            shape = (2, launch[1])
            with torch.enable_grad():
                x = torch.ones(shape, dtype=weight.dtype, device=weight.device, requires_grad=True)
                w = weight.detach().clone().requires_grad_(weight.requires_grad)
                y = FusedRMSNorm.apply(x, w, launch)
                y.backward(torch.ones(shape, dtype=y.dtype, device=y.device))
            torch.cuda.synchronize(weight.device)
    except Exception as error:  # noqa: BLE001 - a kernel that cannot run here is reported
        lines = str(error).strip().splitlines()
        detail = f"{type(error).__name__}: {lines[0][:200]}" if lines else type(error).__name__
        return f"the norm kernels cannot run here ({detail}); the norms are left as they are"
    return None


def _forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    """The forward :func:`install` binds to a replaced norm: :class:`FusedRMSNorm` where the
    module is in training mode, in eager execution; the norm class's own forward in evaluation mode
    and inside a compiled region (the module documentation's "Where it runs")."""
    if self.training and not torch.compiler.is_compiling():
        return FusedRMSNorm.apply(hidden_states, self.weight, self._fused_norm_launch)
    return type(self).forward(self, hidden_states)


class FusedRMSNorm(torch.autograd.Function):
    """The norm over the last dimension of ``x`` with ``weight``, its backward written out (the
    module documentation). ``launch`` is the norm's ``(eps, width, block, warps, programs, offset,
    rounded_first)`` (:func:`_launches`). Saves ``x`` and ``weight``."""

    @staticmethod
    def forward(ctx, x, weight, launch):
        eps, width, block, warps, _, offset, first = launch
        x = x.contiguous()
        dtype = torch.promote_types(weight.dtype, x.dtype) if first else x.dtype
        y = torch.empty_like(x, dtype=dtype)
        _KERNELS[0][(x.numel() // width,)](
            x, weight, y, eps, width, block, offset, first, num_warps=warps
        )
        ctx.save_for_backward(x, weight)
        ctx.launch = launch
        return y

    @staticmethod
    def backward(ctx, grad):
        # Read once: a checkpointed layer's saved tensors can be unpacked only once
        # (torch 2.13.0 ``torch/utils/checkpoint.py:1191-1203``).
        x, weight = ctx.saved_tensors
        eps, width, block, warps, programs, offset, first = ctx.launch
        grad = grad.contiguous()
        # Written over the arriving gradient in the first way only (the module documentation).
        dx = grad if first and grad.dtype == x.dtype else torch.empty_like(x)
        rows = x.numel() // width
        if not ctx.needs_input_grad[1]:
            # ``x`` stands in for the weight-gradient buffer, which the kernel then never reads.
            _KERNELS[1][(rows,)](
                grad, x, weight, dx, x, rows, eps, width, block, offset, first, False,
                num_warps=warps,
            )
            return dx, None, None
        programs = min(rows, programs)
        partial = torch.empty((programs, width), dtype=torch.float32, device=x.device)
        _KERNELS[1][(programs,)](
            grad, x, weight, dx, partial, rows, eps, width, block, offset, first, True,
            num_warps=warps,
        )
        return dx, partial.sum(0).to(weight.dtype), None


def _build() -> tuple[Any, Any]:
    """The two kernels (Triton), defined on first use so this module imports without Triton.
    ``OFFSET`` and ``FIRST`` (the class's arithmetic) are compile-time constants, so each kernel
    compiles to one way's operations alone: in the first way, with offset 0, no offset is
    added."""
    import triton
    import triton.language as tl

    @triton.jit
    def rms_norm_forward(
        x_ptr,
        w_ptr,
        y_ptr,
        eps,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        OFFSET: tl.constexpr,
        FIRST: tl.constexpr,
    ):
        # One program per row.
        cols = tl.arange(0, BLOCK)
        live = cols < WIDTH
        at = tl.program_id(0).to(tl.int64) * WIDTH + cols
        x = tl.load(x_ptr + at, mask=live, other=0.0)
        xf = x.to(tl.float32)
        r = tl.rsqrt(tl.sum(xf * xf, axis=0) * (1.0 / WIDTH) + eps)
        n = xf * r
        if FIRST:
            n = n.to(x.dtype).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=live, other=0.0).to(tl.float32)
        if OFFSET != 0.0:
            w = w + OFFSET
        tl.store(y_ptr + at, (w * n).to(y_ptr.dtype.element_ty), mask=live)

    @triton.jit(do_not_specialize=["rows"])
    def rms_norm_backward(
        dy_ptr,
        x_ptr,
        w_ptr,
        dx_ptr,
        dw_ptr,
        rows,
        eps,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        OFFSET: tl.constexpr,
        FIRST: tl.constexpr,
        WEIGHT_GRAD: tl.constexpr,
    ):
        # Each program takes every num_programs-th row from its own; a row's gradient is read in
        # full before its input's gradient is written, so it may be written over it.
        cols = tl.arange(0, BLOCK)
        live = cols < WIDTH
        w = tl.load(w_ptr + cols, mask=live, other=0.0).to(tl.float32)
        if OFFSET != 0.0:
            w = w + OFFSET
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
        for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
            at = row.to(tl.int64) * WIDTH + cols
            x = tl.load(x_ptr + at, mask=live, other=0.0)
            xf = x.to(tl.float32)
            dy = tl.load(dy_ptr + at, mask=live, other=0.0).to(tl.float32)
            r = tl.rsqrt(tl.sum(xf * xf, axis=0) * (1.0 / WIDTH) + eps)
            n = xf * r
            g = dy * w
            dx = r * (g - n * (tl.sum(g * n, axis=0) * (1.0 / WIDTH)))
            tl.store(dx_ptr + at, dx.to(dx_ptr.dtype.element_ty), mask=live)
            if WEIGHT_GRAD:
                if FIRST:
                    dw += dy * n.to(x.dtype).to(tl.float32)
                else:
                    dw += dy * n
        if WEIGHT_GRAD:
            tl.store(dw_ptr + tl.program_id(0) * WIDTH + cols, dw, mask=live)

    return rms_norm_forward, rms_norm_backward
