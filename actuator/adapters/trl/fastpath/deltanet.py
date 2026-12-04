"""flash-linear-attention's gated-delta rule as one opaque operation, so a compiled region can hold
a hybrid model's linear-attention layer whole (``compile_layers`` on Qwen3.5).

A Qwen3.5 Gated DeltaNet layer calls its chunked gated-delta rule through a module global of its
transformers file, which transformers points at the installed ``fla`` package's function
(transformers 5.15.1 ``models/qwen3_5/modeling_qwen3_5.py:248-249``, called at ``:519``;
``integrations/hub_kernels.py:764-802``), and ``fla`` marks that function never to be compiled
(flash-linear-attention 0.4.2 ``ops/gated_delta_rule/chunk.py:299-300``, ``torch.compiler.disable``),
so a region that traces the layer as one graph fails there. Unsloth's compiled blocks meet the same
function and wrap ``fla``'s own forward and backward as an opaque operation with its shapes declared,
which the compiled graph calls as one node (Unsloth 2026.11.9 ``unsloth/models/_gdn_op.py``, the
operation ``:92-222``, its check against ``fla``'s function ``:227-248``; the call
``unsloth/models/_block_compile.py:995-1036``; the check run once before the first trace
``:1221-1262``). This module is that method, written again:

- :func:`_chunk` is the forward: ``fla``'s two L2 norms of the query and key, then its chunked rule
  (``chunk.py:24-102``), as ``fla``'s own function computes them (``:219-266``), returning the
  output and what the backward reads; :func:`_chunk_backward` is the backward (``:268-296``). Each
  declares the shapes of what it returns, so the compiler plans around it without running it.
- :func:`_rule` stands in for the module global inside a compiled region only, for the one call
  the layer makes in training (no state carried in or out, no packed lengths, the norms in the
  kernel); every other call, and every call outside a region, goes to the function it replaced.
- :func:`_conv` stands in the same way for the layer's short causal convolution, which inside a
  region runs as a sum of shifted products in float32 rather than a grouped convolution, whose
  compiled backward is specialised to each row length (Unsloth's ``_causal_depthwise_conv``,
  ``_gdn_op.py:14-24``, and its adapter, ``_block_compile.py:1112-1144``).
- :func:`install` checks once per process, on the model's own sizes and device, that the
  operation gives ``fla``'s function's output and gradients bit for bit and declares the shapes it
  returns, and only then points the two module globals at the stand-ins. Where ``fla`` is not
  installed, does not import, or the check fails, it says why and changes nothing: the layers then
  hold the transformers rule's loop over chunks, which no single graph serves, and no region is
  installed (Unsloth's environment without ``fla`` compiles that loop inside its blocks; ours
  stands aside instead).

Packed rows never reach these layers on this engine (the family has no decoder stack in
``families.FAMILIES``, so padding-free batching is not offered for it), and Unsloth's operation for
them is not copied.
"""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import torch
import torch.nn.functional as F

__all__ = ["install"]

_FLA: Any = None
"""``fla``'s (forward, backward, L2 norm forward, L2 norm backward) once :func:`install` has checked
the operation against ``fla``'s own function; ``False`` when it could not."""

_RULE_PARAMETERS: frozenset[str] = frozenset()
"""The keywords ``fla``'s public function takes, which transformers' wrapper passes on to it and
drops the rest of (``hub_kernels.py:793-797``)."""


def _meta(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor) -> tuple:
    """The shapes and dtypes of what the forward returns beside the output, in ``fla`` 0.4's
    layout: the normalised query and its reciprocal norms, the same for the key, the cumulative
    gate in float32, and the chunk's 64-wide triangular solve per head (``chunk.py:38-57``)."""
    return (
        (q.shape, q.dtype),
        (q.shape[:-1], torch.float32),
        (k.shape, k.dtype),
        (k.shape[:-1], torch.float32),
        (g.shape, torch.float32),
        ((*v.shape[:-1], 64), k.dtype),
    )


@torch.library.custom_op("actuator::gated_delta_chunk", mutates_args=())
def _chunk(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           torch.Tensor]:
    forward, _, norm_forward, _ = _FLA
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    with torch.cuda.device(q.device):
        qn, q_rstd = norm_forward(q)
        kn, k_rstd = norm_forward(k)
        g_cum, o, a = forward(
            q=qn, k=kn, v=v, g=g, beta=beta, scale=scale, initial_state=None,
            output_final_state=False,
        )[:3]
    return tuple(t.contiguous() for t in (o.to(q.dtype), qn, q_rstd, kn, k_rstd, g_cum, a))


@_chunk.register_fake
def _chunk_fake(q, k, v, g, beta, scale):
    return (v.new_empty(v.shape, dtype=q.dtype),) + tuple(
        q.new_empty(shape, dtype=dtype) for shape, dtype in _meta(q, k, v, g)
    )


@torch.library.custom_op("actuator::gated_delta_chunk_backward", mutates_args=())
def _chunk_backward(
    qn: torch.Tensor, q_rstd: torch.Tensor, kn: torch.Tensor, k_rstd: torch.Tensor,
    v: torch.Tensor, g_cum: torch.Tensor, beta: torch.Tensor, a: torch.Tensor, do: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, backward, _, norm_backward = _FLA
    v, beta, do = v.contiguous(), beta.contiguous(), do.contiguous()
    with torch.cuda.device(qn.device):
        dq, dk, dv, db, dg = backward(
            q=qn, k=kn, v=v, g=g_cum, beta=beta, A=a, scale=scale, initial_state=None, do=do,
            dht=None,
        )[:5]
        dq = norm_backward(qn, q_rstd, dq)
        dk = norm_backward(kn, k_rstd, dk)
    out = (dq.to(qn.dtype), dk.to(kn.dtype), dv.to(v.dtype), dg.to(g_cum.dtype), db.to(beta.dtype))
    return tuple(t.contiguous() for t in out)


@_chunk_backward.register_fake
def _chunk_backward_fake(qn, q_rstd, kn, k_rstd, v, g_cum, beta, a, do, scale):
    return tuple(qn.new_empty(t.shape, dtype=t.dtype) for t in (qn, kn, v, g_cum, beta))


def _setup(ctx: Any, inputs: tuple, output: tuple) -> None:
    q, k, v, g, beta, scale = inputs
    _, qn, q_rstd, kn, k_rstd, g_cum, a = output
    ctx.save_for_backward(qn, q_rstd, kn, k_rstd, v, g_cum, beta, a)
    ctx.scale = scale
    ctx.dtypes = (q.dtype, k.dtype, g.dtype)


def _backward(ctx: Any, do: torch.Tensor, *_: Any) -> tuple:
    saved = [t.contiguous() for t in ctx.saved_tensors]
    dq, dk, dv, dg, db = _chunk_backward(*saved, do.contiguous(), ctx.scale)
    q_dtype, k_dtype, g_dtype = ctx.dtypes
    return dq.to(q_dtype), dk.to(k_dtype), dv, dg.to(g_dtype), db, None


_chunk.register_autograd(_backward, setup_context=_setup)


def _rule_for(original: Any) -> Any:
    """The stand-in for the module global ``original`` (transformers' wrapper of ``fla``'s rule)."""

    def chunk_gated_delta_rule(q, k, v, g=None, beta=None, **kwargs):
        if (
            torch.compiler.is_compiling()
            and kwargs.get("use_qk_l2norm_in_kernel") is True
            and all(
                value is None or value is False
                for key, value in kwargs.items()
                if key != "use_qk_l2norm_in_kernel" and key in _RULE_PARAMETERS
            )
        ):
            # The compiler fixes an operation's input strides: a sliced input would fail at the
            # next length (Unsloth's adapter, ``_block_compile.py:1022-1023``).
            q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
            return _chunk(q, k, v, g, beta, q.shape[-1] ** -0.5)[0], None
        return original(q, k, v, g=g, beta=beta, **kwargs)

    chunk_gated_delta_rule.actuator_replaced = original
    return chunk_gated_delta_rule


def _depthwise(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """A causal depthwise convolution of ``x`` (batch, channels, length) by ``weight`` (channels,
    width) as ``width`` shifted products summed in float32."""
    length, padding = x.shape[-1], weight.shape[-1] - 1
    padded = F.pad(x, (padding, 0)).float()
    w = weight.float()
    out = padded[:, :, 0:length] * w[:, 0, None]
    for j in range(1, padding + 1):
        out = out + padded[:, :, j : j + length] * w[:, j, None]
    return out.to(x.dtype)


def _conv_for(original: Any) -> Any:
    """The stand-in for the module global ``original`` (transformers' causal convolution)."""

    def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        if (
            torch.compiler.is_compiling()
            and weight.dim() == 2
            and activation in (None, "silu", "swish")
            and all(kwargs.get(key) is None for key in ("seq_idx", "cu_seqlens", "initial_states"))
            and not kwargs.get("return_final_states")
        ):
            out = _depthwise(hidden_states.to(weight.dtype), weight)
            if bias is not None:
                out = out + bias[:, None]
            if activation is not None:
                out = F.silu(out)
            return out.to(hidden_states.dtype)
        return original(hidden_states, weight, bias, activation, **kwargs)

    causal_conv1d_fn.actuator_replaced = original
    return causal_conv1d_fn


def _check(heads: int, k_dim: int, v_dim: int, device: torch.device, dtype: torch.dtype) -> bool:
    """Whether the operation gives ``fla``'s public function's output and input gradients bit for
    bit, and returns the shapes its fake declares, on inputs of the layer's sizes (Unsloth's
    ``_self_check``, ``_gdn_op.py:227-248``). Its own generator, so the run's random state is not
    moved."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    generator = torch.Generator(device=device).manual_seed(0)

    def draw(*shape: int, kind: torch.dtype = dtype) -> torch.Tensor:
        return torch.randn(*shape, device=device, dtype=kind, generator=generator)

    rows, length = 2, 160
    q, k, v = draw(rows, length, heads, k_dim), draw(rows, length, heads, k_dim), draw(
        rows, length, heads, v_dim
    )
    g = -torch.rand(rows, length, heads, device=device, generator=generator) * 0.1
    beta = draw(rows, length, heads).sigmoid()
    do = draw(rows, length, heads, v_dim)
    with torch.enable_grad():
        first = [t.clone().requires_grad_() for t in (q, k, v, g, beta)]
        expected, _ = chunk_gated_delta_rule(*first, use_qk_l2norm_in_kernel=True)
        expected_grads = torch.autograd.grad(expected, first, do)
        second = [t.clone().requires_grad_() for t in (q, k, v, g, beta)]
        out = _chunk(*second, k_dim**-0.5)
        grads = torch.autograd.grad(out[0], second, do)
    shapes = [(t.shape, t.dtype) for t in out[1:]]
    declared = [(torch.Size(shape), kind) for shape, kind in _meta(q, k, v, g)]
    return (
        shapes == declared
        and torch.equal(out[0], expected)
        and all(torch.equal(a, b) for a, b in zip(grads, expected_grads))
    )


def install(module_name: str, layers: list[Any]) -> str | None:
    """Point the gated-delta rule and the causal convolution of the transformers file
    ``module_name`` at the stand-ins, once the operation is checked on the first linear-attention
    layer of ``layers`` (its head count, key and value widths, device and dtype). ``None`` once
    they are in place (already, or now); otherwise why not, in one clause, and nothing changed."""
    global _FLA, _RULE_PARAMETERS

    module = importlib.import_module(module_name)
    rule, conv = module.torch_chunk_gated_delta_rule, module.causal_conv1d_fn
    if hasattr(rule, "actuator_replaced") and hasattr(conv, "actuator_replaced"):
        return None
    deltanet = next(
        (layer.linear_attn for layer in layers if getattr(layer, "linear_attn", None) is not None),
        None,
    )
    if deltanet is None:
        return "the model has no linear-attention layer to check the gated-delta operation on"
    if _FLA is None:
        _FLA = False
        try:
            chunk = importlib.import_module("fla.ops.gated_delta_rule.chunk")
            public = importlib.import_module("fla.ops.gated_delta_rule").chunk_gated_delta_rule
            _RULE_PARAMETERS = frozenset(inspect.signature(public).parameters)
            _FLA = (
                chunk.chunk_gated_delta_rule_fwd,
                chunk.chunk_gated_delta_rule_bwd,
                chunk.l2norm_fwd,
                chunk.l2norm_bwd,
            )
            weight = deltanet.in_proj_qkv.weight
            dtype = weight.dtype if weight.dtype.is_floating_point else torch.bfloat16
            if not _check(deltanet.num_v_heads, deltanet.head_k_dim, deltanet.head_v_dim,
                          weight.device, dtype):
                _FLA = False
        except Exception:  # noqa: BLE001 - any failure leaves the layers uncompiled, with the reason
            _FLA = False
    if not _FLA:
        return (
            "its Gated DeltaNet layers run flash-linear-attention's chunked rule, and that rule "
            "could not be wrapped as one operation here (fla missing, not importable, or not equal "
            "bit for bit to its own function), while transformers' own rule loops over chunks a "
            "number of times that changes with the row's length (transformers 5.15.1 "
            "models/qwen3_5/modeling_qwen3_5.py:249-255, :310), so no one graph serves it"
        )
    module.torch_chunk_gated_delta_rule = _rule_for(rule)
    module.causal_conv1d_fn = _conv_for(conv)
    return None
