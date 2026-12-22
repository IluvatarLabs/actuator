"""NF4 base weights decoded in one kernel launch into a reused buffer (the ``fused_nf4`` part).

A QLoRA base layer is bitsandbytes' ``Linear4bit`` holding NF4 codes (Dettmers et al., "QLoRA:
Efficient Finetuning of Quantized LLMs", arXiv:2305.14314). bitsandbytes 0.50.2 decodes a
double-quantized weight, as the engine loads QLoRA, in three launches into newly allocated tensors:
the 8-bit block scales, the offset added to them, then the codes (``functional.py:1052-1070``).
:func:`dequantize` does it all in one Triton launch into a buffer that every switched 4-bit weight
of the same device and dtype reuses in turn, with bitsandbytes' arithmetic, so the weight is the
one ``bitsandbytes.functional.dequantize_4bit`` returns, bit for bit.

The stored format, read in bitsandbytes 0.50.2 (``functional.py:420-459``, ``:884-969``,
``backends/default/ops.py:263-285``), for element ``i`` of a weight of ``n`` elements stored in
blocks of ``b``:

- ``weight`` holds two 4-bit codes per byte: element ``2j`` in the high half of byte ``j``,
  element ``2j + 1`` in the low half;
- ``quant_state.code`` is the sixteen-entry NF4 table, float32;
- block ``k = i // b`` has the scale ``quant_state.absmax[k]`` (float32) or, under double
  quantization, ``float32(state2.code[absmax[k]] * state2.absmax[k // b2]) + offset``, where
  ``absmax`` holds 8-bit indices into the 256-entry ``state2.code``: a product rounded to float32,
  then a separate float32 sum, as bitsandbytes computes them (``functional.py:1052-1056``);
- ``w[i]`` is ``table[code_i] * scale_k`` rounded to float32, then to ``quant_state.dtype`` with
  ties to even (triton 3.7.1 ``language/semantic.py:813-851``).

The kernel is built with ``enable_fp_fusion=False`` (triton 3.7.1
``backends/nvidia/compiler.py:117``, ``:485``), so the scale's product and sum are never fused into
one multiply-add, which would round once where bitsandbytes rounds twice. :func:`install` decodes
every weight it is about to switch both ways and compares the bytes before it switches any, so a
machine where the two differ keeps bitsandbytes' decode and the report says why. The buffer costs
one tensor the size of the largest switched weight per device and dtype, held for the process.

When the reused buffer is safe
------------------------------
The buffer holds the weight of the most recent call; the tensor returned is a view of it, valid
until the next call. Kernels queued on one CUDA stream run in the order they are queued, so the
weight is read correctly by everything queued on that stream between its decode and the next one.
A reader decodes right before the one matrix product that reads the weight and keeps the module,
not the tensor: this module's 4-bit forward does, and every caller of :func:`dequantize` must.

- Forward: the weight is decoded inside an autograd function and read by its matrix product there;
  autograd records nothing inside the function, so nothing else holds the tensor.
- Backward: the function decodes the weight again right before the product that gives the input's
  gradient. Autograd queues each backward operation on the stream of its forward operation.
- Gradient checkpointing (transformers' default, non-reentrant, transformers 5.15.1
  ``modeling_utils.py:3201-3202``, or reentrant): the layer's forward runs again inside the
  backward, and each of its decodes is read by its product before the next decode, as in the first
  forward.

What would be unsafe is made impossible:

- A tensor autograd saves for the backward (``F.linear(x, dequantize(m))`` with ``x`` requiring a
  gradient, outside an autograd function): every decode bumps the buffer's version counter
  (``torch.autograd.graph.increment_version``), which each view shares, so that backward raises
  PyTorch's in-place modification error instead of reading another weight.
- Another stream, or a CUDA graph being captured: the call returns bitsandbytes' newly allocated
  weight unless the current stream is the default stream of the buffer's device and no capture is
  running.
- A ``torch.compile`` region: ``torch.compiler.is_compiling()`` is tested first, so a traced graph
  never holds the buffer. For a switched layer it registers the kernel as a Triton custom op that
  writes a new tensor (:func:`_traced`, ``actuator::decode_nf4``), keeping each decode a single
  launch inside the compiled graph; for any other layer, bitsandbytes' own decode runs (three
  launches). Because ``torch.compile`` enables FP contraction inside emitted Triton kernels, the
  kernel uses ``libdevice.mul_rn`` so products are never fused into FMA and preserve bitsandbytes'
  two-rounding scale semantics inside compiled graphs.

No check on a tensor can see the remaining misuse: code that keeps the returned tensor across a
second call and reads it afterwards reads the second weight.

:func:`install` reports the layers it switched; :func:`counts` says which weights the kernel then
decoded and which bitsandbytes did, call by call outside a compiled graph and trace by trace
inside one.
"""

from __future__ import annotations

import sys
import types
import weakref
from typing import Any

import torch

from actuator.adapters.trl.fastpath import checkpoint

__all__ = ["counts", "dequantize", "install"]

_ELEMENTS = 4096
"""Weights one program of the kernel decodes: whole blocks, at least one."""

_KERNEL: Any = None
"""The Triton kernel, built on the first :func:`install` that has a weight to switch."""

_OPERATION: Any = None
"""``actuator::decode_nf4``, the kernel as a Triton operation a compiled graph holds, registered on
first use (:func:`_operation`)."""

_SWITCHED = "actuator_nf4_switched"
"""The attribute :func:`install` sets on a layer it switched, which a compiled graph reads (a
plain attribute, not the weak mapping, so the trace guards on it)."""

_REFUSAL: str | None = None
"""Why the kernel does not run in this process, once found; every later install reports it."""


class _Slot:
    """One device and dtype's buffer, and that device's default stream."""

    __slots__ = ("buffer", "stream")

    def __init__(self, stream: Any) -> None:
        self.buffer: Any = None
        self.stream = stream


_SLOTS: dict[Any, _Slot] = {}
"""``(device, dtype)`` to its slot."""

_MODULES: weakref.WeakKeyDictionary[Any, _Slot] = weakref.WeakKeyDictionary()
"""Each switched ``Linear4bit`` to its slot; a layer that is freed leaves it."""

_COUNTS = dict.fromkeys(
    (
        "eager_kernel",
        "eager_bitsandbytes",
        "traced_kernel",
        "traced_bitsandbytes",
        "eager_bitsandbytes_forward",
        "traced_bitsandbytes_forward",
    ),
    0,
)


def counts() -> dict[str, int]:
    """What the decode and the switched layers' forwards ran since the process started.

    Outside a compiled graph, one count per call: ``eager_kernel``, a weight decoded by this
    module's kernel into the shared buffer (:func:`dequantize` for a layer :func:`install`
    switched, on the default stream of its device, no CUDA graph being captured);
    ``eager_bitsandbytes``, a weight :func:`dequantize` left to bitsandbytes' own decode (a layer
    not switched, another stream, or a CUDA graph being captured); ``eager_bitsandbytes_forward``,
    a forward of a switched layer that ran bitsandbytes' own forward, whose product bitsandbytes
    computes its own way (:func:`_forward`: no gradient needed, as in evaluation, generation or a
    preference method's reference forward, or a layer whose compute dtype bitsandbytes has not set
    yet). A forward that needs a gradient decodes each weight it reads once, its backward decodes a
    weight again for each product with it, and a checkpointed layer's recomputation decodes as the
    forward did, less a fused MLP's down weight where it stops before that product (:mod:`.lora`
    says where).

    Inside a compiled graph a switched layer's decode is the kernel as a Triton operation
    (:func:`_traced`) and any other layer's is bitsandbytes', and the graph repeats what torch
    traced on every call it serves without running this module's Python: ``traced_kernel`` and
    ``traced_bitsandbytes`` count the decodes a trace holds (its forward's and its backward's) and
    ``traced_bitsandbytes_forward`` the switched layers' forwards it holds that run bitsandbytes'
    own forward, one per decode or forward each time a layer is traced, not per call; the compiled
    region's own report counts its calls."""
    return dict(_COUNTS)


@torch.compiler.assume_constant_result
def _count_call(traced: bool, outcome: str) -> None:
    """Add one to :func:`counts`' ``eager_`` or ``traced_`` key for ``outcome`` (``kernel``,
    ``bitsandbytes`` or ``bitsandbytes_forward``). Outside a compiled graph it runs on every call.
    Its result is always ``None``, the constant ``assume_constant_result`` declares, so torch runs
    it while it traces a compiled layer, once for each decode or forward the trace meets, in the
    forward and the backward of an autograd function too (both are traced when the forward is,
    torch 2.13.0 ``torch/_dynamo/variables/higher_order_ops.py:4794-4800``), and keeps the result
    as a constant that carries no guard (``torch/_dynamo/variables/functions.py:855-858``,
    ``:1809-1845``; ``torch/_dynamo/source.py:1154-1155``): the graph holds nothing of it and no
    guard reads the counts."""
    _COUNTS[f"{'traced' if traced else 'eager'}_{outcome}"] += 1


def dequantize(module: Any) -> Any:
    """The full-precision weight of the bitsandbytes 4-bit linear ``module``, bit for bit
    ``bitsandbytes.functional.dequantize_4bit(module.weight, module.weight.quant_state)``, in
    ``quant_state.dtype``.

    For a layer :func:`install` switched, called outside a compiled graph, on the default stream of
    the layer's device, with no CUDA graph being captured, the weight is decoded in one launch into
    the shared buffer and the tensor returned is valid only until the next call (see the module's
    documentation). Inside a compiled graph, for a switched layer, it is the same kernel as a
    Triton operation's result, a new tensor (:func:`_traced`). Otherwise it is bitsandbytes' own
    function's result, a new tensor. Which ran is counted (:func:`counts`)."""
    import torch

    if torch.compiler.is_compiling():
        if getattr(module, _SWITCHED, False):
            _count_call(True, "kernel")
            return _traced(module)
    else:
        slot = _MODULES.get(module)
        # Equal streams are on one device, so the kernel also launches on the buffer's device
        # (Triton launches on the current device, triton 3.7.1 ``runtime/jit.py:713-714``).
        if (
            slot is not None
            and torch.cuda.current_stream() == slot.stream
            and not torch.cuda.is_current_stream_capturing()
        ):
            _count_call(False, "kernel")
            return _decode(_KERNEL, module, slot.buffer)
    _count_call(torch.compiler.is_compiling(), "bitsandbytes")
    import bitsandbytes.functional
    from bitsandbytes.nn.modules import fix_4bit_weight_quant_state_from_module

    # Under FSDP2 the gathered weight is a new parameter that has lost its quant_state;
    # bitsandbytes' own Linear4bit.forward puts it back from the module before it decodes
    # (bitsandbytes 0.50.2 nn/modules.py:487-501, :610), and so does this decode.
    fix_4bit_weight_quant_state_from_module(module)
    return bitsandbytes.functional.dequantize_4bit(module.weight, module.weight.quant_state)


def install(model: Any) -> dict[str, Any]:
    """Switch every NF4 ``Linear4bit`` of ``model`` to the one-launch decode, once the kernel is
    shown to give bitsandbytes' bytes for each of them.

    A switched layer's :func:`dequantize` decodes into the shared buffer outside a compiled graph,
    and its own forward (the forward of a 4-bit layer the fused LoRA functions leave alone) uses it
    where the layer's input needs a gradient and bitsandbytes has set the layer's compute dtype
    (:func:`_forward`). The kernel is built and checked once per process: a kernel that cannot
    build or run here, or a weight that differs from bitsandbytes' by one bit, leaves every layer
    to bitsandbytes for the rest of the process, with the reason.

    Returns ``active``, ``modules`` (the 4-bit layers switched), ``why_not`` and ``skipped`` (the
    4-bit layers left to bitsandbytes, counted by reason). What each decode then ran is
    :func:`counts`'s."""
    candidates, skipped = _candidates(model)
    if not candidates:
        if skipped:
            why = (
                "No 4-bit layer holds NF4 codes stored as bytes on a CUDA device, so bitsandbytes "
                "decodes them."
            )
        else:
            why = "The model has no 4-bit layers."
        return _report(0, why, skipped)
    why = _REFUSAL if _REFUSAL is not None else _prove(candidates)
    if why is not None:
        return _report(0, why, skipped)
    # The operation a compiled graph holds is registered here, outside any trace: torch's compiler
    # does not trace ``torch.library.triton_op`` itself (``torch/_library`` is on its skip list).
    _operation()
    for _, module in candidates:
        module.forward = types.MethodType(_forward, module)
    return _report(len(candidates), None, skipped)


def _report(modules: int, why_not: str | None, skipped: dict[str, int]) -> dict[str, Any]:
    return {"active": modules > 0, "modules": modules, "why_not": why_not, "skipped": skipped}


def _candidates(model: Any) -> tuple[list[tuple[str, Any]], dict[str, int]]:
    """The model's bitsandbytes ``Linear4bit`` layers the kernel can decode, by name, and the
    others counted by reason. A model cannot hold a layer of a package this process never imported,
    so a run without bitsandbytes imported has none and imports nothing here."""
    if "bitsandbytes" not in sys.modules:
        return [], {}
    import bitsandbytes

    found: list[tuple[str, Any]] = []
    skipped: dict[str, int] = {}
    for name, module in model.named_modules():
        if not isinstance(module, bitsandbytes.nn.Linear4bit):
            continue
        reason = _unsupported(module)
        if reason is None:
            found.append((name, module))
        else:
            skipped[reason] = skipped.get(reason, 0) + 1
    return found, skipped


def _unsupported(module: Any) -> str | None:
    """Why the kernel cannot decode this ``Linear4bit``, or ``None``."""
    import torch

    weight = module.weight
    state = getattr(weight, "quant_state", None)
    if state is None:
        return "no quantization state"
    if state.quant_type != "nf4":
        return f"{state.quant_type} codes, which the kernel does not decode"
    if weight.device.type != "cuda":
        return "not on a CUDA device"
    if weight.dtype != torch.uint8:
        return f"codes stored as {weight.dtype}, not as bytes"
    return None


def _prove(candidates: list[tuple[str, Any]]) -> str | None:
    """Build the kernel, decode every candidate with it into the shared buffers, and compare the
    bytes with bitsandbytes' own decode. All equal: the candidates are switched and ``None`` is
    returned. Otherwise the reason, which stays this process's answer."""
    global _REFUSAL
    import torch

    try:
        kernel = _kernel()
        import bitsandbytes.functional

        slots = _slots(candidates)
        for name, module in candidates:
            weight = module.weight
            state = weight.quant_state
            with torch.cuda.device(weight.device):
                ours = _decode(kernel, module, slots[(weight.device, state.dtype)].buffer)
            theirs = bitsandbytes.functional.dequantize_4bit(weight.data, state)
            if not torch.equal(ours.view(torch.uint8), theirs.view(torch.uint8)):
                _REFUSAL = (
                    f"The decode kernel's weight for {name} differs from bitsandbytes', so "
                    "bitsandbytes decodes the 4-bit weights."
                )
                break
    except Exception as error:  # noqa: BLE001 - a kernel that cannot run here is recorded, not fatal
        lines = str(error).strip().splitlines()
        detail = f"{type(error).__name__}: {lines[0]}" if lines else type(error).__name__
        _REFUSAL = (
            f"The decode kernel cannot run here ({detail}), so bitsandbytes decodes the 4-bit "
            "weights."
        )
    if _REFUSAL is not None:
        _MODULES.clear()
        _SLOTS.clear()
        return _REFUSAL
    for _, module in candidates:
        _MODULES[module] = slots[(module.weight.device, module.weight.quant_state.dtype)]
        setattr(module, _SWITCHED, True)
    return None


def _slots(candidates: list[tuple[str, Any]]) -> dict[Any, _Slot]:
    """A buffer per device and dtype at least as large as each of their weights, kept from an
    earlier install where it is large enough."""
    import torch

    need: dict[Any, int] = {}
    for _, module in candidates:
        state = module.weight.quant_state
        key = (module.weight.device, state.dtype)
        need[key] = max(need.get(key, 0), state.shape.numel())
    for (device, dtype), numel in need.items():
        slot = _SLOTS.get((device, dtype))
        if slot is None:
            slot = _SLOTS[(device, dtype)] = _Slot(torch.cuda.default_stream(device))
        if slot.buffer is None or slot.buffer.numel() < numel:
            slot.buffer = torch.empty(numel, dtype=dtype, device=device)
    return _SLOTS


def _arguments(module: Any) -> tuple:
    """The kernel's tensor arguments for ``module``'s weight, its element count and its block
    sizes, the same for the eager launch (:func:`_decode`) and the traced one (:func:`_traced`)."""
    weight = module.weight
    state = weight.quant_state
    if state.nested:
        inner = state.state2
        absmax2 = inner.absmax
        code2 = inner.code
        offset = state.offset
        blocksize2 = inner.blocksize
    else:
        # Not read by the kernel without double quantization; any pointer will do.
        absmax2 = state.absmax
        code2 = state.absmax
        offset = state.absmax
        blocksize2 = 1
    return (
        (weight.data, state.absmax, absmax2, code2, offset, state.code),
        state.shape.numel(),
        state.blocksize,
        blocksize2,
    )


def _traced(module: Any) -> Any:
    """``module``'s weight decoded by the kernel as a Triton operation, into a new tensor: the decode
    a compiled graph holds for a switched layer."""
    tensors, numel, blocksize, blocksize2 = _arguments(module)
    state = module.weight.quant_state
    return _operation()(
        *tensors, numel, list(state.shape), state.dtype, blocksize, blocksize2, bool(state.nested)
    )


def _operation() -> Any:
    """``actuator::decode_nf4``, the kernel registered as a Triton operation (torch's
    ``torch.library.triton_op``), defined on first use."""
    global _OPERATION
    if _OPERATION is None:
        from torch.library import triton_op, wrap_triton

        kernel = _kernel()

        @triton_op("actuator::decode_nf4", mutates_args=())
        def decode_nf4(
            packed: torch.Tensor,
            absmax: torch.Tensor,
            absmax2: torch.Tensor,
            code2: torch.Tensor,
            offset: torch.Tensor,
            code: torch.Tensor,
            numel: int,
            shape: list[int],
            dtype: torch.dtype,
            blocksize: int,
            blocksize2: int,
            nested: bool,
        ) -> torch.Tensor:
            out = torch.empty(shape, dtype=dtype, device=packed.device)
            blocks = max(1, _ELEMENTS // blocksize)
            n_blocks = (numel + blocksize - 1) // blocksize
            wrap_triton(kernel)[((n_blocks + blocks - 1) // blocks,)](
                packed,
                absmax,
                absmax2,
                code2,
                offset,
                code,
                out,
                numel,
                BLOCKSIZE=blocksize,
                BLOCKSIZE2=blocksize2,
                NESTED=nested,
                BLOCKS=blocks,
                num_warps=4,
            )
            return out

        _OPERATION = torch.ops.actuator.decode_nf4
    return _OPERATION


def _decode(kernel: Any, module: Any, buffer: Any) -> Any:
    """One launch of ``kernel`` decoding ``module``'s weight into the front of ``buffer``, on the
    current stream; returns that part of the buffer shaped as the weight."""
    import torch

    tensors, numel, blocksize, blocksize2 = _arguments(module)
    state = module.weight.quant_state
    out = buffer[:numel].view(state.shape)
    blocks = max(1, _ELEMENTS // blocksize)
    n_blocks = -(-numel // blocksize)
    kernel[(-(-n_blocks // blocks),)](
        *tensors,
        out,
        numel,
        BLOCKSIZE=blocksize,
        BLOCKSIZE2=blocksize2,
        NESTED=state.nested,
        BLOCKS=blocks,
        num_warps=4,
        enable_fp_fusion=False,
    )
    torch.autograd.graph.increment_version(buffer)
    return out


def _kernel() -> Any:
    """The decode kernel (Triton), defined on first use so this module imports without Triton."""
    global _KERNEL
    if _KERNEL is None:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice

        @triton.jit
        def decode_nf4(
            packed,
            absmax,
            absmax2,
            code2,
            offset,
            code,
            out,
            numel,
            BLOCKSIZE: tl.constexpr,
            BLOCKSIZE2: tl.constexpr,
            NESTED: tl.constexpr,
            BLOCKS: tl.constexpr,
        ):
            # BLOCKS consecutive blocks of BLOCKSIZE weights: each block's scale is decoded once
            # and broadcast over its BLOCKSIZE // 2 bytes, two codes to a byte.
            block = tl.program_id(0).to(tl.int64) * BLOCKS + tl.arange(0, BLOCKS)
            live = block < (numel + BLOCKSIZE - 1) // BLOCKSIZE
            if NESTED:
                index = tl.load(absmax + block, mask=live, other=0).to(tl.int32)
                scale = libdevice.mul_rn(
                    tl.load(code2 + index),
                    tl.load(absmax2 + block // BLOCKSIZE2, mask=live, other=0.0),
                )
                scale = scale + tl.load(offset)
            else:
                scale = tl.load(absmax + block, mask=live, other=0.0)
            byte_at = block[:, None] * (BLOCKSIZE // 2) + tl.arange(0, BLOCKSIZE // 2)[None, :]
            byte = tl.load(packed + byte_at, mask=byte_at < (numel + 1) // 2, other=0)
            high = libdevice.mul_rn(tl.load(code + (byte >> 4).to(tl.int32)), scale[:, None])
            low = libdevice.mul_rn(tl.load(code + (byte & 15).to(tl.int32)), scale[:, None])
            weight_at = block[:, None] * BLOCKSIZE + tl.arange(0, BLOCKSIZE)[None, :]
            weights = tl.interleave(high, low).to(out.dtype.element_ty)
            tl.store(out + weight_at, weights, mask=weight_at < numel)

        _KERNEL = decode_nf4
    return _KERNEL


def _forward(self: Any, x: Any) -> Any:
    """A switched ``Linear4bit``'s forward: this module's autograd function where the input needs
    a gradient and bitsandbytes has set the layer's compute dtype, :func:`dequantize` directly
    during the engine checkpoint's no-gradient forward pass (:func:`checkpoint.forwarding`) so both
    passes of a compiled layer run the same one-launch decode, and bitsandbytes' own forward
    otherwise.

    bitsandbytes 0.50.2 splits its own 4-bit product on whether a gradient is needed
    (``autograd/_functions.py:453-491``): with none it calls a product that, where its rule for the
    GPU and the shape chooses, multiplies by the codes without decoding the whole weight
    (``backends/cuda/ops.py:584-811``, ``:934-982``); with one it runs its autograd function, whose
    backward decodes the weight into a new tensor (``autograd/_functions.py:365-386``). So
    generation and every forward under ``torch.no_grad`` outside the engine's checkpoint keep
    bitsandbytes' path, and a training forward and its backward decode through :func:`dequantize`:
    with the kernel outside a compiled graph, with ``actuator::decode_nf4`` inside one. Each
    forward that runs bitsandbytes' own is counted (:func:`counts`).

    For the product the input and the bias are cast to the dtype bitsandbytes keeps on the layer as
    ``compute_dtype`` (the input's own where that is ``None``), the layer's own bias is left as it
    is, and the output is returned in the input's dtype. Every 4-bit layer transformers builds has a
    compute dtype (transformers 5.15.1 ``integrations/bitsandbytes.py:208-216``,
    ``utils/quantization_config.py:469-470``), so bitsandbytes' ``compute_type_is_set`` is true
    from construction (``nn/modules.py:569-570``); a layer built without one runs bitsandbytes'
    forward until that forward has set it from an input (``nn/modules.py:575-591``,
    ``:622-624``)."""
    if not self.compute_type_is_set:
        _count_call(torch.compiler.is_compiling(), "bitsandbytes_forward")
        return type(self).forward(self, x)
    compute = x.dtype if self.compute_dtype is None else self.compute_dtype
    bias = None if self.bias is None else self.bias.to(compute)
    if torch.is_grad_enabled() and x.requires_grad:
        return _Linear4bitFunction.apply(x.to(compute), bias, self).to(x.dtype)
    if not torch.is_grad_enabled() and checkpoint.forwarding():
        return torch.nn.functional.linear(x.to(compute), dequantize(self).to(compute), bias).to(
            x.dtype
        )
    _count_call(torch.compiler.is_compiling(), "bitsandbytes_forward")
    return type(self).forward(self, x)


class _Linear4bitFunction(torch.autograd.Function):
    """``y = x W^T + b`` for a switched layer, with ``W`` decoded by :func:`dequantize` in the
    forward and again in the backward, never kept between them: ``dL/dx = (dL/dy) W`` and
    ``dL/db`` the sum of ``dL/dy`` over every row; the frozen 4-bit weight gets no gradient.
    Defined at module level so compiling a layer that enters :func:`_forward` for the first time
    inside a trace never executes a class definition under Dynamo."""

    @staticmethod
    def forward(ctx: Any, x: Any, bias: Any, module: Any) -> Any:
        ctx.module = module
        return torch.nn.functional.linear(x, dequantize(module).to(x.dtype), bias)

    @staticmethod
    def backward(ctx: Any, grad: Any) -> Any:
        grad_x = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_x = grad @ dequantize(ctx.module).to(grad.dtype)
        if ctx.needs_input_grad[1]:
            grad_bias = grad.reshape(-1, grad.shape[-1]).sum(0)
        return grad_x, grad_bias, None
