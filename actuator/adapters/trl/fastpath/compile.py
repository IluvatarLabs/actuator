"""``compile_layers``: every decoder layer class compiled once and run by all its layers."""

from __future__ import annotations

import contextlib
import functools
import importlib
import os
from collections.abc import Iterator
from types import CellType, FunctionType, MethodType
from typing import Any

import sympy
import torch
import torch._functorch.config
import torch._inductor.config
import torch._inductor.ir as inductor_ir
from torch._dynamo.backends.registry import lookup_backend
from torch._dynamo.exc import FailOnRecompileLimitHit, TorchDynamoException
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

from actuator.adapters.trl.fastpath import checkpoint, compile_cache, lora
from actuator.adapters.trl.fastpath._patch import code_of, inactive, unwrapped_forward
from actuator.adapters.trl.fastpath.families import ASIDE, PRE_NORM, family
from actuator.errors import ActuatorDefect
from actuator.modeling.probes import _find_layer_lists

COLD_COMPILE_MIN_MICROBATCHES = 200
RECOMPILE_LIMIT = 16
_MIN_MICROBATCHES_ENV = "ACTUATOR_COMPILE_MIN_MICROBATCHES"
_BLOCKED = {
    "Gemma4TextDecoderLayer": (
        "Gemma4TextDecoderLayer is skipped until upstream resolves its compiled gradient "
        "discrepancy and cross-layer KV sharing"
    ),
    "DeepseekV41DecoderLayer": (
        "DeepseekV41DecoderLayer is skipped due to an upstream Inductor top-k gather backward bug"
    ),
}
_BLOCKED_IF_MIXED = {
    "GptOssDecoderLayer": (
        "GptOssDecoderLayer has heterogeneous sliding-window attention layers building per-layer "
        "masks"
    ),
}
_CACHE_KWARGS = ("past_key_values", "cache", "layer_past")
_SEEN_MASK = "actuator_region_mask"
_COMPILE_ERRORS = (TorchDynamoException, AssertionError, GuardOnDataDependentSymNode)
_ROTARY_ATTRS = (
    "apply_rotary_pos_emb",
    "apply_multimodal_rotary_pos_emb",
    "apply_rotary_pos_emb_vision",
)
_ORIG_ROTARY: dict[tuple[str, str], Any] = {}


def _rotary_slots(model: Any) -> Iterator[tuple[Any, str, Any]]:
    for name in dict.fromkeys(
        type(layer).__module__ for stack in _find_layer_lists(model) for layer in stack
    ):
        mod = importlib.import_module(name)
        for attr in _ROTARY_ATTRS:
            fn = getattr(mod, attr, None)
            if fn is not None:
                yield mod, attr, fn


def snapshot_rotary(model: Any) -> None:
    """Record untouched modeling-module rotary functions before Liger can monkey-patch them."""
    for mod, attr, fn in _rotary_slots(model):
        if not getattr(fn, "__module__", "").startswith("liger_kernel"):
            _ORIG_ROTARY.setdefault((mod.__name__, attr), fn)


def restore_rotary(model: Any) -> None:
    """Restore native transformers rotary functions if Liger monkey-patched module globals."""
    for mod, attr, fn in _rotary_slots(model):
        if (
            getattr(fn, "__module__", "").startswith("liger_kernel")
            and (
                mod.__name__,
                attr,
            )
            in _ORIG_ROTARY
        ):
            setattr(mod, attr, _ORIG_ROTARY[(mod.__name__, attr)])


def reset_compile_state(model: Any) -> None:
    """Undo module-global rotary patches and Dynamo state between in-process chain steps."""
    restore_rotary(model)
    torch._dynamo.reset()


def _one_line(error: BaseException) -> str:
    text = " ".join(f"{type(error).__name__}: {error}".split())
    return text if len(text) <= 400 else text[:397] + "..."


# --- Which layers can be compiled ---


def _mixer(layer: Any) -> Any:
    for name in ("self_attn", "linear_attn", "cross_attn", "attention", "mixer"):
        m = getattr(layer, name, None)
        if m is not None:
            return m
    return None


def _kind(layer: Any) -> tuple[Any, ...]:
    """What makes two layers of one class trace to different graphs."""
    mixer = _mixer(layer)
    facts = [getattr(mixer, name, None) for name in ("is_sliding", "sliding_window", "head_dim")]
    return type(mixer).__name__, getattr(layer, "attention_type", None), *facts


def _groups(layers: list[Any]) -> tuple[dict[type, list[Any]], list[str]]:
    """The layers to compile by class, and why others are not among them."""
    groups: dict[type, list[Any]] = {}
    blocked = []
    for layer in layers:
        name = type(layer).__name__
        if name in _BLOCKED:
            blocked.append(_BLOCKED[name])
        elif any(
            ("Mamba" in type(m).__name__ and type(m).__name__.endswith("Mixer"))
            or hasattr(m, "ssm_state_size")
            for m in layer.modules()
        ):
            blocked.append(f"{name} uses a Mamba/SSM mixer skipped from block compile")
        else:
            groups.setdefault(type(layer), []).append(layer)
    for cls, group in list(groups.items()):
        if cls.__name__ in _BLOCKED_IF_MIXED and len({_kind(layer) for layer in group}) > 1:
            blocked.append(_BLOCKED_IF_MIXED[cls.__name__])
            del groups[cls]
    return groups, blocked


# --- Installing ---


def install(
    model: Any,
    *,
    packed_rows: bool,
    packed_lengths: bool,
    liger_rotary: bool,
    checkpoint_skip: dict[str, Any] | None = None,
    compile_context: dict[str, Any] | None = None,
    planned_microbatches: int | None = None,
    force_compile: bool = False,
) -> dict[str, Any]:
    """Run every eligible decoder layer of ``model`` through ``torch.compile``."""
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    key = family(model.config) if hasattr(model, "config") else ""
    aside = ASIDE.get(key, {}).get("layer")
    every = list(dict.fromkeys(layer for stack in _find_layer_lists(model) for layer in stack))
    if not every:
        return inactive(
            aside or f"no decoder layer stack was found in this {key!r} model to compile"
        )
    groups, blocked = _groups(every)
    if not groups:
        return inactive(
            blocked[0] if blocked else aside or f"no eligible decoder layers for {key!r}"
        )
    layers = [layer for group in groups.values() for layer in group]
    first = next(layers[0].parameters())
    if first.device.type != "cuda":
        return inactive("the model is not on a CUDA device")
    issues = []
    if packed_rows and not packed_lengths:
        issues.append("padding-free rows run transformers' block-diagonal mask instead of varlen")
    if liger_rotary:
        issues.append("Liger's rotary embedding is marked torch.compiler.disable")
    if issues:
        return inactive("no layer could compile in training: " + "; and ".join(issues))
    restore_rotary(model)
    if torch._dynamo.config.disable or os.environ.get("TORCHDYNAMO_DISABLE", "") == "1":
        return inactive("torch.compile is disabled (TORCH_COMPILE_DISABLE or TORCHDYNAMO_DISABLE)")
    for cls, group in groups.items():
        module = importlib.import_module(cls.__module__)
        if (
            any(getattr(layer, "linear_attn", None) is not None for layer in group)
            and hasattr(module, "torch_chunk_gated_delta_rule")
            and hasattr(module, "causal_conv1d_fn")
        ):
            from actuator.adapters.trl.fastpath import deltanet

            problem = deltanet.install(cls.__module__, group)
            if problem is not None:
                return inactive(problem)
    replaced = [i for i, layer in enumerate(layers) if "forward" in vars(layer)]
    if replaced:
        raise ActuatorDefect(
            f"{len(replaced)} of {len(layers)} decoder layers already have an instance forward "
            f"(first: layer {replaced[0]})"
        )
    names = [cls.__name__ for cls in groups]
    layer_shapes: dict[str, list[Any]] = {}
    for cls, group in groups.items():
        g0 = group[0]
        found: list[Any] = [
            (n, list(t.shape), str(t.dtype))
            for n, t in (*g0.named_parameters(), *g0.named_buffers())
        ]
        for n, m in g0.named_modules():
            st = getattr(getattr(m, "weight", None), "quant_state", None)
            if st is not None:
                found.append((n, st.quant_type, st.blocksize))
        layer_shapes[cls.__name__] = found
    options = {
        "packed_rows": packed_rows,
        "packed_lengths": packed_lengths,
        "dtype": str(first.dtype),
        "layers": layer_shapes,
        **(compile_context or {}),
    }
    fewest = int(os.environ.get(_MIN_MICROBATCHES_ENV) or COLD_COMPILE_MIN_MICROBATCHES)
    short = planned_microbatches is not None and planned_microbatches < fewest
    if short and not force_compile and not compile_cache.has_cached_bundle(key, options):
        return inactive(
            f"short cold run ({planned_microbatches} planned micro-batches < {fewest} cold "
            "break-even with no cached bundle; set engine_args.compile_layers: true or "
            f"{_MIN_MICROBATCHES_ENV}=0)"
        )
    cache = compile_cache.load(key, options)
    uncompiled = ("not_training", "kv_cache", "checkpoint_warmup")
    running: dict[str, Any] = {
        "compiled_calls": 0,
        "graphs_compiled": 0,
        "uncompiled_calls": dict.fromkeys(uncompiled, 0),
        "stopped_compiling": None,
        "calls_after_stop": 0,
        "replays": 0,
        "down_skipped": 0,
    }
    llama_code = code_of(unwrapped_forward(LlamaDecoderLayer.forward))
    limits = []
    for cls, group in groups.items():
        limits.append(RECOMPILE_LIMIT * len({_kind(layer) for layer in group}))
        skip_down = key in PRE_NORM or code_of(unwrapped_forward(cls.forward)) == llama_code
        try:
            region = _Region(cls, limits[-1], running, skip_down)
        except RuntimeError as error:
            return inactive(f"torch.compile cannot run here: {_one_line(error)}")
        plain = unwrapped_forward(cls.forward)
        if plain is cls.forward:
            forward: Any = region
        else:
            cells = [
                CellType(region) if c.cell_contents is plain else c for c in cls.forward.__closure__
            ]
            forward = FunctionType(
                cls.forward.__code__, cls.forward.__globals__, closure=tuple(cells)
            )
        for layer in group:
            layer.forward = MethodType(forward, layer)
    return {
        "active": True,
        "modules": len(layers),
        "why_not": None,
        "layer": ", ".join(names),
        "recompile_limit": max(limits),
        "dropout_masks": "LoRA dropout draws from the eager RNG stream via fallback_random.",
        "running": running,
        "checkpoint_skip": checkpoint_skip
        or checkpoint.skip_report(len(layers), "checkpoint step inactive"),
        "compile_cache": cache,
    }


# --- Running a layer ---


class _Region:
    """The compiled forward of one layer class, and the eager one for calls it cannot take."""

    def __init__(self, cls: type, limit: int, running: dict[str, Any], skip_down: bool) -> None:
        self.eager = unwrapped_forward(cls.forward)
        self.limit = limit
        self.running = running
        self.skip_down = skip_down
        self.compiled = torch.compile(
            self.eager, backend=self._backend, fullgraph=True, recompile_limit=limit
        )

    def _backend(self, graph: Any, example_inputs: Any) -> Any:
        with (
            torch._functorch.config.patch(force_non_lazy_backward_lowering=True),
            torch._inductor.config.patch(fallback_random=True),
            _no_symbolic_alignment_guard(),
        ):
            compiled = lookup_backend("inductor")(graph, example_inputs)
        self.running["graphs_compiled"] += 1
        return compiled

    def __call__(self, layer: Any, *args: Any, **kwargs: Any) -> Any:
        running = self.running
        reason = (
            "not_training"
            if not layer.training
            else "kv_cache"
            if any(kwargs.get(name) is not None for name in _CACHE_KWARGS)
            else "checkpoint_warmup"
            if checkpoint.in_warmup(layer)
            else None
        )
        if reason is not None:
            running["uncompiled_calls"][reason] += 1
            return self.eager(layer, *args, **kwargs)
        hidden = args[0] if args else kwargs["hidden_states"]
        if hidden.dim() == 3 and hidden.shape[1] > 1:
            if "attention_mask" in kwargs:
                batch, length = hidden.shape[:2]
                mask = kwargs["attention_mask"]
                if mask is not None:
                    vars(layer)[_SEEN_MASK] = _mask_kind(mask, length)
                else:
                    kind = vars(layer).get(_SEEN_MASK)
                    causal = getattr(_mixer(layer), "is_causal", None)
                    if (
                        kind is not None
                        and kwargs.get("is_causal") is None
                        and not (kind[1] and causal is None)
                    ):
                        kwargs = {
                            **kwargs,
                            "attention_mask": _open_mask(
                                kind, causal, batch, length, hidden.device
                            ),
                        }
            _mark_dynamic(hidden.shape[0], hidden.shape[1], (args, kwargs))
        if running["stopped_compiling"] is not None:
            running["calls_after_stop"] += 1
            with torch.compiler.set_stance("eager_on_recompile"):
                return self.compiled(layer, *args, **kwargs)
        replay = checkpoint.replaying() is layer
        mlp = getattr(layer, "mlp", None)
        own = {} if mlp is None else vars(mlp)
        skip = bool(
            replay
            and self.skip_down
            and getattr(own.get("forward"), "__func__", None) is lora._fused_mlp_forward
            and own.get(lora._ACTIVATION) == "silu"
            and not (torch.nn.modules.module._global_forward_hooks or layer._forward_hooks)
            and not mlp._forward_hooks
        )
        before = lora.skip_down(skip)
        try:
            out = self.compiled(layer, *args, **kwargs)
        except FailOnRecompileLimitHit:
            why = f"reached limit of {self.limit} compiled graphs"
        except _COMPILE_ERRORS as error:
            why = f"compilation failed: {_one_line(error)}"
        else:
            running["compiled_calls"] += 1
            running["replays"] += replay
            running["down_skipped"] += skip
            return out
        finally:
            lora.skip_down(before)
        running["stopped_compiling"] = why
        print(
            f"compile_layers: {why}. Reusing existing graphs or running eager; training continues.",
            flush=True,
        )
        return self(layer, *args, **kwargs)


def _mark_dynamic(batch: int, length: int, value: Any) -> None:
    """Let one graph serve every batch size and length of the tensors in ``value``."""
    if isinstance(value, (tuple, list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            _mark_dynamic(batch, length, item)
    elif isinstance(value, torch.Tensor):
        width = value.dim() - 1 if value.dim() == 3 and value.is_floating_point() else None
        for dim, size in enumerate(value.shape):
            batched = dim == 0 and size == batch > 1 and value.dim() >= 2
            if batched or (size == length and dim != width):
                torch._dynamo.maybe_mark_dynamic(value, dim)


# --- Batches with and without padding ---


def _mask_kind(mask: Any, length: int) -> tuple[torch.dtype, int, bool, tuple[int, ...]] | None:
    """What an open mask must share with ``mask`` for one graph to take both: the dtype, the heads
    (0 for a ``(batch, length)`` mask), whether it is a view, and the dimensions it repeats."""
    if (
        not isinstance(mask, torch.Tensor)
        or mask.is_floating_point()
        or mask.shape[-1] != length
        or (mask._base is not None and mask._base.dim() != mask.dim())
    ):
        return None
    held = mask.shape if mask._base is None else mask._base.shape
    repeats = tuple(i for i, size in enumerate(mask.shape) if held[i] != size)
    if mask.dim() == 2:
        return mask.dtype, 0, mask._base is not None, repeats
    square = mask.dim() == 4 and mask.dtype == torch.bool and mask.shape[-2] == length
    return (mask.dtype, mask.shape[1], mask._base is not None, repeats) if square else None


@functools.lru_cache(maxsize=1)
def _open_mask(
    kind: tuple[torch.dtype, int, bool, tuple[int, ...]],
    causal: bool | None,
    batch: int,
    length: int,
    device: Any,
) -> torch.Tensor:
    dtype, heads, view, repeats = kind
    shape = (batch, heads, length, length) if heads else (batch, length)
    causal = bool(causal and heads)
    held = [1 if i in repeats and not (causal and i > 1) else size for i, size in enumerate(shape)]
    mask = torch.ones(held, dtype=dtype, device=device)
    mask = mask.tril_() if causal else mask
    return mask.expand(shape) if view else mask


@contextlib.contextmanager
def _no_symbolic_alignment_guard() -> Iterator[None]:
    """Keep Inductor from asking whether a length of unknown size is aligned, which would fix it."""
    original = getattr(inductor_ir, "is_aligned_realized_tensor", None)
    if original is None:
        yield
        return

    def only_static(x: Any, alignment: int) -> bool:
        strides = x.maybe_get_stride() if isinstance(x, inductor_ir.IRNode) else None
        if strides is None:
            return False
        for stride in strides[:-1]:
            if isinstance(stride, sympy.Expr) and stride.free_symbols:
                aligned = sympy.Eq(sympy.Mod(stride, alignment), 0)
                if not V.graph.sizevars.statically_known_true(aligned):
                    return False
        return original(x, alignment)

    inductor_ir.is_aligned_realized_tensor = only_static
    try:
        yield
    finally:
        inductor_ir.is_aligned_realized_tensor = original
