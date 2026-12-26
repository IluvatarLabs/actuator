"""Fast attention: FlashAttention for packed rows, SDPA without a mask, and flex_attention for learned sinks."""

from __future__ import annotations

import functools
import weakref
from collections.abc import Mapping
from functools import partial
from types import SimpleNamespace
from typing import Any

from actuator.adapters.trl.fastpath._patch import base_of, inactive
from actuator.adapters.trl.fastpath.families import ASIDE, family
from actuator.errors import ActuatorDefect

NAME = "actuator"
SINKS = "sink_attention"
"""Its name says neither flash nor sdpa: rows it cannot take keep eager attention's full maps."""
SINK_MODEL_TYPES: frozenset[str] = frozenset({"gpt_oss"})
PACKED_ROWS_KWARG = "actuator_packed_rows"
_AUTOCAST = {"fp16": "float16", "bf16": "bfloat16"}
_FLASH_ARGUMENTS = (
    "query key value cum_seq_q cum_seq_k max_q max_k dropout_p is_causal return_debug_mask scale "
    "window_size_left window_size_right seqused_k alibi_slopes block_table num_splits"
)
_HOST_POSITIONS = "_actuator_host_positions"
_HOST_RIGHT_PADDED = "_actuator_host_right_padded"
_COUNTS = {"varlen": 0, "causal": 0, "masked": 0}
_HOOKED: weakref.WeakSet = weakref.WeakSet()
_SDPA_FORWARD: Any = None


def register() -> str:
    """Register the attention functions and their masks in transformers; the name for plain stacks."""
    from transformers.masking_utils import AttentionMaskInterface, eager_mask, sdpa_mask
    from transformers.modeling_utils import AttentionInterface

    for name, forward, mask in (
        (NAME, attention_forward, sdpa_mask),
        (SINKS, sink_attention_forward, eager_mask),
    ):
        AttentionInterface.register(name, forward)
        AttentionMaskInterface.register(name, mask)
    return NAME


def config_problem(config: Any) -> str | None:
    """Why ``config`` is not a stack of full causal attention layers of one kind, or ``None``."""
    key = family(config)
    aside = ASIDE.get(key, {}).get("stack")
    if aside is not None:
        return f"this model is of the family {key!r}, and {aside}"
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    kinds = {str(kind) for kind in getattr(text, "layer_types", None) or ()} - {"full_attention"}
    if kinds:
        return f"non-full attention layers ({', '.join(sorted(kinds))}) stay on transformers' attention"
    latent = (getattr(text, name, None) for name in ("kv_lora_rank", "qk_nope_head_dim"))
    if any(size is not None for size in latent):
        return "Multi-Head Latent Attention (MLA) stays on the model's own attention"
    if getattr(text, "num_attention_heads", None) is None:
        return f"this {key!r} config declares no num_attention_heads"
    return None


def unavailable() -> str | None:
    """Why torch's variable-length FlashAttention kernel cannot run here, or ``None``."""
    import torch

    from actuator.adapters.trl._appliance_runtime import min_cuda_sm

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    if not torch.backends.cuda.is_flash_attention_available():
        return (
            "this torch build has no FlashAttention for packed rows; falling back to PyTorch sdpa"
        )
    oldest = min_cuda_sm()
    if oldest is not None and oldest < (8, 0):
        return f"varlen FlashAttention needs sm_80+, GPU is {oldest[0]}.{oldest[1]}; falling back to PyTorch sdpa"
    return None


def counts() -> dict[str, int]:
    """Process-wide attention routing counts (``varlen``, ``causal``, ``masked``)."""
    return dict(_COUNTS)


def install(model: Any, args: Any) -> dict[str, Any]:
    """Route each forward of ``model``'s decoder stack to the fastest attention its rows allow."""
    lm = base_of(model)
    loaded = getattr(lm.config, "_attn_implementation", None)
    problem = config_problem(lm.config)
    if family(lm.config) in SINK_MODEL_TYPES and loaded != NAME:
        why, hook, varlen_why = _sink_route(lm, args)
    elif problem is not None and loaded != NAME:
        why = f"{problem}; keeping transformers' attention ({loaded!r})"
    elif loaded != NAME or problem is not None:
        raise ActuatorDefect(
            f"Actuator's attention hook was asked onto {family(lm.config)!r} loaded with {loaded!r} "
            f"({problem or 'mismatch'}); load eligible models with {NAME!r}"
        )
    else:
        why, hook, varlen_why = _plain_route(lm, args)
    if why is not None:
        return inactive(why, varlen_why_not=None)
    stack = lm.base_model
    if stack not in _HOOKED:
        stack.register_forward_pre_hook(hook, with_kwargs=True)
        for layer in stack.layers:
            layer.register_forward_pre_hook(_count_call, with_kwargs=True)
        _HOOKED.add(stack)
    report = {"active": True, "modules": len(stack.layers), "why_not": None}
    return {**report, "varlen_why_not": varlen_why}


def _plain_route(lm: Any, args: Any) -> tuple[str | None, Any, str | None]:
    text = lm.config.get_text_config()
    window = getattr(text, "sliding_window", None)
    if window is not None:
        return f"sliding window ({window}) stays on transformers' SDPA attention", None, None
    stack = getattr(lm, "base_model", None)
    if not getattr(stack, "layers", None):
        return f"decoder stack ({type(stack).__name__}) exposes no layers list", None, None
    if not getattr(lm, "_supports_sdpa", True):
        return f"{type(lm).__name__} does not declare SDPA support", None, None
    _carry_host_facts()
    dtype = _compute_dtype(lm, args)
    why = unavailable()
    if why is None:
        problem = _varlen_problem(stack, dtype, args.mixed_precision)
        if problem is not None:
            why = (
                f"{problem}; packed rows run transformers' SDPA attention with its block-diagonal "
                "mask"
            )
    attend = partial(_attend_packed, dtype=dtype) if why is None else None
    return None, partial(_plan, attend=attend), why


def _compute_dtype(lm: Any, args: Any) -> Any:
    import torch

    autocast = _AUTOCAST.get(args.mixed_precision)
    return getattr(torch, autocast) if autocast is not None else lm.dtype


def _varlen_problem(stack: Any, dtype: Any, precision: str) -> str | None:
    """Why FlashAttention cannot take this stack's packed rows, or ``None``."""
    import torch
    from torch.backends.cuda import SDPAParams, can_use_flash_attention

    attn = stack.layers[0].self_attn
    size = attn.head_dim
    heads = stack.config.num_attention_heads
    shared = stack.config.num_key_value_heads
    if size % 8 or size > 256:
        return f"head size {size} is not a multiple of 8 <= 256"
    if attn.attention_dropout:
        return f"attention dropout {attn.attention_dropout} is non-zero"
    empty = partial(torch.empty, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    keys = empty(1, shared, 8, size)
    with torch.enable_grad():
        params = SDPAParams(empty(1, heads, 8, size), keys, keys, None, 0.0, True, heads != shared)
        if not can_use_flash_attention(params):
            return f"can_use_flash_attention rejected ({heads} Q / {shared} KV heads, dim {size})"
    if dtype not in (torch.float16, torch.bfloat16):
        return (
            f"run computes in {str(dtype).removeprefix('torch.')} (mixed_precision={precision!r}), "
            "while varlen FlashAttention takes float16/bfloat16"
        )
    schema = torch.ops.aten._flash_attention_forward.default._schema
    if " ".join(argument.name for argument in schema.arguments) != _FLASH_ARGUMENTS:
        return f"aten::_flash_attention_forward schema mismatch in torch {torch.__version__}"
    return None


def _right_padded(mask: Any) -> bool:
    real = mask.bool()
    return not bool((real[:, 1:] & ~real[:, :-1]).any())


def _plain_rows(stack: Any, args: tuple, kwargs: dict[str, Any]) -> Any:
    """The tokens of a causal call with no cache and no padding on the left, or ``None``."""
    use_cache = kwargs.get("use_cache")
    if use_cache is None:
        use_cache = getattr(stack.config, "use_cache", True)
    cached = any(kwargs.get(name) is not None for name in ("past_key_values", "cache"))
    causal = (kwargs.get("is_causal"), getattr(stack.config, "is_causal", None))
    if args or use_cache or cached or False in causal:
        return None
    tokens = kwargs.get("input_ids")
    if tokens is None:
        tokens = kwargs.get("inputs_embeds")
    mask = kwargs.get("attention_mask")
    if tokens is None or mask is None:
        return tokens
    if getattr(mask, "shape", None) != tokens.shape[:2]:
        return None
    known, version = getattr(mask, _HOST_RIGHT_PADDED, (None, None))
    if known is None or version != mask._version:
        known = _right_padded(mask)
    return tokens if known else None


def _plan(stack: Any, args: tuple, kwargs: dict[str, Any], *, attend: Any) -> Any:
    """Replace the mask with all-true, which transformers skips, and hand packed rows their bounds."""
    import torch

    tokens = _plain_rows(stack, args, kwargs)
    positions = kwargs.get("position_ids")
    unmasked = kwargs.get("attention_mask") is None
    if tokens is None or (not stack.training and unmasked == (positions is None)):
        return None
    rows, length = tokens.shape[:2]
    device = tokens.device
    routed = dict(kwargs)
    if unmasked and positions is not None:
        one_row = rows == 1 and tuple(positions.shape) == (1, length)
        if attend is None or not one_row or device.type != "cuda":
            return None
        host = getattr(positions, _HOST_POSITIONS, None)
        if host is None or host.shape != positions.shape:
            host = positions.to("cpu")
        host = host.reshape(-1)
        counted = (host[1:] - host[:-1] == 1) | (host[1:] == 0)
        if int(host[0]) != 0 or not bool(counted.all()):
            return None
        bounds = torch.cat((torch.nonzero(host == 0).flatten(), torch.tensor([len(host)]))).to(
            torch.int32
        )
        if len(bounds) > 2:
            longest = int((bounds[1:] - bounds[:-1]).max())
            starts = bounds.pin_memory().to(device, non_blocking=True)
            # The kernel wants the longest row as a number; as a tensor's size it can vary under compile.
            carrier = torch.empty(max(longest, 2), dtype=torch.uint8, device=device)
            torch._dynamo.maybe_mark_dynamic(starts, 0)
            torch._dynamo.maybe_mark_dynamic(carrier, 0)
            routed[PACKED_ROWS_KWARG] = (attend, starts, carrier)
    routed["attention_mask"] = torch.ones((rows, length), dtype=torch.bool, device=device)
    return args, routed


def _carry_host_facts() -> None:
    """Keep the host's copy of positions and padding on the moved batch, sparing a GPU sync a step."""
    import accelerate.data_loader as loader
    import torch

    original = loader.send_to_device
    if getattr(original, "_actuator_carries_positions", False):
        return

    def on(tensor: Any, host: bool) -> bool:
        return isinstance(tensor, torch.Tensor) and (tensor.device.type == "cpu") == host

    @functools.wraps(original)
    def send_to_device(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        held = dict(tensor) if isinstance(tensor, Mapping) else {}  # a BatchEncoding moves itself
        moved = original(tensor, *args, **kwargs)
        if not isinstance(moved, Mapping):
            return moved
        positions = moved.get("position_ids")
        if on(held.get("position_ids"), host=True) and on(positions, host=False):
            setattr(positions, _HOST_POSITIONS, held["position_ids"])
        mask = moved.get("attention_mask")
        if on(held.get("attention_mask"), host=True) and on(mask, host=False) and mask.dim() == 2:
            padded = _right_padded(held["attention_mask"])
            setattr(mask, _HOST_RIGHT_PADDED, (padded, mask._version))
        return moved

    send_to_device._actuator_carries_positions = True
    loader.send_to_device = send_to_device


def _count_call(layer: Any, args: tuple, kwargs: dict[str, Any]) -> None:
    import torch

    masked = isinstance(kwargs.get("attention_mask"), torch.Tensor)
    _COUNTS["varlen" if PACKED_ROWS_KWARG in kwargs else "masked" if masked else "causal"] += 1


def attention_forward(
    module: Any, query: Any, key: Any, value: Any, attention_mask: Any, **kwargs: Any
) -> tuple[Any, None]:
    """Packed rows on FlashAttention, everything else on transformers' SDPA."""
    global _SDPA_FORWARD
    packed = kwargs.pop(PACKED_ROWS_KWARG, None)
    if packed is not None:
        attend, starts, carrier = packed
        return attend((query, key, value), starts, carrier.shape[0], kwargs.get("scaling")), None
    if _SDPA_FORWARD is None:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        _SDPA_FORWARD = sdpa_attention_forward
    return _SDPA_FORWARD(module, query, key, value, attention_mask, **kwargs)


def _attend_packed(states: Any, starts: Any, longest: int, scale: Any, *, dtype: Any) -> Any:
    # torch's public varlen_attn calls this operator through a Python custom op at 2.5 times its cost.
    import torch

    # Not ``state[0]``: the gradient of an index is written into a fresh tensor of zeros.
    query, key, value = [state.to(dtype).transpose(1, 2).flatten(0, 1) for state in states]
    out = torch.ops.aten._flash_attention_forward.default(
        query,
        key,
        value,
        starts,
        starts,
        longest,
        longest,
        0.0,
        True,
        False,
        scale=scale,
        window_size_left=-1,
        window_size_right=0,
    )
    return out[0].unsqueeze(0)


def _sink_route(lm: Any, args: Any) -> tuple[str | None, Any, str | None]:
    import torch

    aside = ASIDE[family(lm.config)]["stack"]
    attn = lm.base_model.layers[0].self_attn
    if getattr(attn, "sinks", None) is None:
        return "attention layers carry no learned sinks", None, None
    device = attn.sinks.device
    if device.type != "cuda":
        return "attention layers are not on a CUDA device", None, None
    capability = torch.cuda.get_device_capability(device)
    if capability < (8, 0):
        needs = f"flex_attention needs sm_80+, not {capability[0]}.{capability[1]}"
        return needs, None, None
    if attn.attention_dropout:
        kept = f"attention dropout {attn.attention_dropout} stays on eager attention"
        return kept, None, None
    dtype = _compute_dtype(lm, args)
    if dtype not in (torch.bfloat16, torch.float16):
        computes = f"run computes in {str(dtype).removeprefix('torch.')}"
        return f"{computes}; sink flex_attention takes float16/bfloat16", None, None
    window = getattr(lm.config.get_text_config(), "sliding_window", None)
    problem = _sink_problem(attn, window, dtype)
    if problem is not None:
        return f"{problem}; keeping transformers' eager attention", None, None
    register()
    lm.config._attn_implementation = SINKS
    return None, partial(_plan_sinks, window=window), aside


@functools.cache
def _flex() -> tuple[Any, Any]:
    """``flex_attention`` and its mask builder, each compiled once for every length."""
    import torch
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    from actuator.adapters.trl.fastpath import compile_cache

    compile_cache.load("sink_flex_attention", {"region": "sink_flex_attention", "dynamic": True})
    attend = torch.compile(flex_attention, dynamic=True)
    return attend, torch.compile(create_block_mask, dynamic=True)


@functools.cache
def _flex_options(device: Any) -> dict[str, Any]:
    """Smaller tiles on cards of up to 24 GB, where flex_attention's default does not fit."""
    import torch

    options: dict[str, Any] = {"FORCE_USE_FLEX_ATTENTION": True}
    gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    if gib <= 24:
        outer = 32 if gib <= 16 else 64
        sizes = {"": (outer, outer), "1": (32, outer), "2": (outer, 32)}
        for part, (queries, keys) in sizes.items():
            options[f"BLOCK_M{part}"] = queries
            options[f"BLOCK_N{part}"] = keys
    return options


@functools.cache
def _within(window: int | None) -> Any:
    """The rule of a causal mask, one function per window so that its compiled graph is found again."""

    def visible(batch: Any, head: Any, query: Any, key: Any) -> Any:
        causal = query >= key
        return causal if window is None else causal & (query - key < window)

    return visible


@functools.lru_cache(maxsize=4)
def _block_mask(window: int | None, length: int, device: Any, inference: bool) -> Any:
    return _flex()[1](_within(window), None, None, length, length, device=device)


def _plan_sinks(stack: Any, args: tuple, kwargs: dict[str, Any], *, window: int | None) -> Any:
    import torch

    tokens = _plain_rows(stack, args, kwargs)
    packed = kwargs.get("attention_mask") is None and kwargs.get("position_ids") is not None
    if tokens is None or packed or not stack.training or kwargs.get("output_attentions"):
        return None
    if tokens.device.type != "cuda":
        return None
    facts = (tokens.shape[1], tokens.device, torch.is_inference_mode_enabled())
    masks = {
        "full_attention": _block_mask(None, *facts),
        "sliding_attention": _block_mask(window or None, *facts),
    }
    return args, {**kwargs, "attention_mask": masks}


def sink_attention_forward(
    module: Any, query: Any, key: Any, value: Any, attention_mask: Any, **kwargs: Any
) -> tuple[Any, Any]:
    """gpt-oss attention, whose softmax has one learned logit per head beside the scores."""
    import torch
    from torch.nn.attention.flex_attention import AuxRequest, BlockMask

    if not isinstance(attention_mask, BlockMask):
        from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

        return eager_attention_forward(module, query, key, value, attention_mask, **kwargs)
    out, aux = _flex()[0](
        query.to(value.dtype),
        key.to(value.dtype),
        value,
        block_mask=attention_mask,
        score_mod=None,
        enable_gqa=module.num_key_value_groups != 1,
        scale=kwargs["scaling"],
        kernel_options=_flex_options(query.device),
        return_aux=AuxRequest(lse=True),
    )
    share = torch.sigmoid(aux.lse - module.sinks.unsqueeze(1)).unsqueeze(-1)
    return (out * share.to(out.dtype)).transpose(1, 2).contiguous(), None


def _sink_problem(attn: Any, window: int | None, dtype: Any) -> str | None:
    """Run flex_attention against the eager attention it replaces; what went wrong, or ``None``."""
    import torch

    device = attn.sinks.device
    generator = torch.Generator(device=device).manual_seed(0)
    draw = partial(torch.randn, generator=generator, device=device)
    heads = len(attn.sinks)
    shared = heads // attn.num_key_value_groups
    size = attn.head_dim
    long = max(160, (window or 0) + 32)

    def results(states: list[Any], upstream: Any, mask: Any) -> tuple[Any, ...]:
        leaves = [state.clone().requires_grad_() for state in states]
        module = SimpleNamespace(
            num_key_value_groups=attn.num_key_value_groups, sinks=leaves[3], training=True
        )
        out = sink_attention_forward(module, *leaves[:3], mask, scaling=attn.scaling)[0]
        return out, *torch.autograd.grad(out, leaves, upstream)

    try:
        with torch.autocast("cuda", enabled=False), torch.enable_grad():
            for span, length in {(None, long), (None, 32), (window or None, long)}:
                shapes = [(1, count, length, size) for count in (heads, shared, shared)]
                states = [draw(shape).to(dtype) for shape in (*shapes, (heads,))]
                upstream = draw((1, length, heads, size)).to(dtype)
                at = torch.arange(length, device=device)
                visible = _within(span)(None, None, at[:, None], at[None, :])
                dense = torch.where(visible, 0.0, float("-inf")).to(dtype)[None, None]
                block = _block_mask(span, length, device, torch.is_inference_mode_enabled())
                pairs = zip(
                    ("out", "dq", "dk", "dv", "dsinks"),
                    results(states, upstream, block),
                    results(states, upstream, dense),
                    strict=True,
                )
                for name, ours, eager in pairs:
                    if not torch.allclose(ours.float(), eager.float(), rtol=5e-2, atol=5e-2):
                        worst = (ours.float() - eager.float()).abs().max().item()
                        return f"flex_attention sink probe ({span}, {length}) {name} differed by {worst:.4g}"
    except Exception as exc:
        first = str(exc).strip().partition("\n")[0]
        detail = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
        return f"flex_attention sink probe failed ({detail})"
    return None
