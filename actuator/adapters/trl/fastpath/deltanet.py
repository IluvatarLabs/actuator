"""Opaque custom op wrapping ``fla``'s gated-delta rule for ``compile_layers`` on Qwen3.5."""

from __future__ import annotations

import importlib
import inspect
from typing import Any

import torch
import torch.nn.functional as F

_FLA: Any = None
_RULE_PARAMETERS: frozenset[str] = frozenset()


def _meta(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor) -> tuple:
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
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    forward, _, norm_forward, _ = _FLA
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    with torch.cuda.device(q.device):
        qn, q_rstd = norm_forward(q)
        kn, k_rstd = norm_forward(k)
        g_cum, o, a = forward(
            q=qn,
            k=kn,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=None,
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
    qn: torch.Tensor,
    q_rstd: torch.Tensor,
    kn: torch.Tensor,
    k_rstd: torch.Tensor,
    v: torch.Tensor,
    g_cum: torch.Tensor,
    beta: torch.Tensor,
    a: torch.Tensor,
    do: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, backward, _, norm_backward = _FLA
    v = v.contiguous()
    beta = beta.contiguous()
    do = do.contiguous()
    with torch.cuda.device(qn.device):
        dq, dk, dv, db, dg = backward(
            q=qn,
            k=kn,
            v=v,
            g=g_cum,
            beta=beta,
            A=a,
            scale=scale,
            initial_state=None,
            do=do,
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
    def chunk_gated_delta_rule(q, k, v, g=None, beta=None, **kwargs):
        if (
            torch.compiler.is_compiling()
            and kwargs.get("use_qk_l2norm_in_kernel") is True
            and all(
                v_ is None or v_ is False
                for k_, v_ in kwargs.items()
                if k_ != "use_qk_l2norm_in_kernel" and k_ in _RULE_PARAMETERS
            )
        ):
            q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
            return _chunk(q, k, v, g, beta, q.shape[-1] ** -0.5)[0], None
        return original(q, k, v, g=g, beta=beta, **kwargs)

    chunk_gated_delta_rule.actuator_replaced = original
    return chunk_gated_delta_rule


def _depthwise(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    length = x.shape[-1]
    padding = weight.shape[-1] - 1
    padded = F.pad(x, (padding, 0)).float()
    w = weight.float()
    out = padded[:, :, 0:length] * w[:, 0, None]
    for j in range(1, padding + 1):
        out = out + padded[:, :, j : j + length] * w[:, j, None]
    return out.to(x.dtype)


def _conv_for(original: Any) -> Any:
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
        return original(hidden_states, weight, bias, activation=activation, **kwargs)

    causal_conv1d_fn.actuator_replaced = original
    return causal_conv1d_fn


def _check(heads: int, k_dim: int, v_dim: int, device: torch.device, dtype: torch.dtype) -> bool:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    gen = torch.Generator(device=device).manual_seed(0)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=device, dtype=dtype, generator=gen)

    rows = 2
    length = 160
    q = draw(rows, length, heads, k_dim)
    k = draw(rows, length, heads, k_dim)
    v = draw(rows, length, heads, v_dim)
    g = -torch.rand(rows, length, heads, device=device, generator=gen) * 0.1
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
    declared = [(torch.Size(s), d) for s, d in _meta(q, k, v, g)]
    return (
        shapes == declared
        and torch.equal(out[0], expected)
        and all(torch.equal(a, b) for a, b in zip(grads, expected_grads))
    )


def install(module_name: str, layers: list[Any]) -> str | None:
    """Install verified opaque ``fla`` gated-delta and causal-conv stand-ins on ``module_name``."""
    global _FLA, _RULE_PARAMETERS

    module = importlib.import_module(module_name)
    rule = module.torch_chunk_gated_delta_rule
    conv = module.causal_conv1d_fn
    if hasattr(rule, "actuator_replaced") and hasattr(conv, "actuator_replaced"):
        return None
    deltanet = next(
        (lyr.linear_attn for lyr in layers if getattr(lyr, "linear_attn", None) is not None), None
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
            if not _check(
                deltanet.num_v_heads, deltanet.head_k_dim, deltanet.head_v_dim, weight.device, dtype
            ):
                _FLA = False
        except Exception:
            _FLA = False
    if not _FLA:
        return "fla gated-delta rule could not be wrapped as a verified opaque compile op"
    module.torch_chunk_gated_delta_rule = _rule_for(rule)
    module.causal_conv1d_fn = _conv_for(conv)
    return None
