"""One compiled region per decoder layer: the ``compile_layers`` part of Actuator's own engine.

:func:`install` makes each decoder layer's training forward run as a ``torch.compile`` region.
The layer class's ``forward`` is compiled once per model and every layer calls that compiled
function with itself as ``self``. Dynamo guards a module by its type, not its identity, and
passes its weights to the graph as inputs (torch 2.13.0 ``torch/_dynamo/mutation_guard.py:111-124``,
``torch/_dynamo/variables/builder.py:2505-2565``), so layers whose forwards read the same
attributes share one graph. Inductor fuses the element-wise work between the matrix products
(residual additions, casts, the norms and the rotary embedding where transformers' own run, the
LoRA scale and addition where PEFT's own forward runs) and generates the backward of that work as
well. The method is regional compilation (PyTorch's recipe "Reducing torch.compile cold start
compilation time with regional compilation"; Ansel et al., "PyTorch 2", ASPLOS 2024).

**What a region holds.** The layer's ``forward`` as it runs at the first training call, captured
as one graph (``fullgraph=True``) or not compiled at all: the two norms, the attention module (its
projections, the rotary embedding, the attention function the model was loaded with, the output
projection), the MLP and the residual additions, together with whatever the fast path put in
place of a submodule's forward before that call (the fused LoRA functions; the engine's own
RMSNorm, which inside a region runs its transformers class's forward). Outside every region: the
gradient checkpoint, so a region runs inside the checkpoint, and which for the layers given a
region is the engine's (``fastpath.checkpoint``, below); the module hooks of
``nn.Module._call_impl``; the embedding, the final norm, the output head and the loss. Up to
transformers 5.20 the checkpoint wraps the layer's ``__call__`` (5.15.1
``modeling_layers.py:79-114``), outside the forward a region compiles. From 5.23 it wraps the
layer class's ``forward`` itself (Unsloth 2026.12.4 ``unsloth/models/_block_compile.py:3425-3432``;
5.20.1 wraps ``__call__``, 5.26.0 ``forward``, ``modeling_layers.py:83-126``), so a region compiled
from that ``forward`` traced torch's checkpoint, which Dynamo refuses ("HOP: Unsafe side
effect"), and no layer compiled. There, as Unsloth does (``_block_compile.py:3451-3478``,
``:3508-3513``, ``:4064``), the region compiles the ``forward`` transformers wrapped
(:func:`_unwrapped_forward`), and the forward set on each layer does what transformers' wrapper
does, outside the region: in training, with gradients on and checkpointing enabled, it clears the
cache arguments the wrapper clears and hands the region to the layer's checkpoint function.

**When no region is installed.** Some settings of a run leave no training call that a region could
compile. The package's ``install`` reads them off the trainer before training, and the part then
installs nothing: no layer goes through it, nothing is traced, nothing is printed, and the report
says which setting it was.

- *Every training batch is one row that carries no packed lengths*: the trainer's collator joins
  each batch's examples into one row (TRL 1.14.2's ``DataCollatorForLanguageModeling`` with
  ``padding_free``, ``trl/trainer/sft_trainer.py:496-516``, which SFT's padding-free batching and
  its bfd packing switch on, ``:1182``, ``:1244-1248``) on a run whose packed rows do not take
  the variable-length attention route (``fast_attention``'s ``varlen_why_not``).
- *Liger's rotary embedding is in every layer*: Liger's kernels, with their rotary kernel (the
  patch for each family with a decoder layer in ``families.FAMILIES`` applies it unless told not
  to, liger-kernel 0.8.4 ``transformers/monkey_patch.py:259``, ``:726``, ``:1753``, ``:1820``),
  replace the function ``apply_rotary_pos_emb`` in the model's transformers module, which every
  decoder layer's attention calls, with Liger's (``:289-290``, ``:756-757``, ``:1782-1783``,
  ``:1839-1840``), which calls ``dispatch`` (``transformers/rope.py:24``), a function wrapped in
  ``torch.compiler.disable`` (``backends/dispatch.py:331-332``). Dynamo does not trace a call to
  such a function (torch 2.13.0 ``torch/_dynamo/variables/functions.py:2290-2300``), so the first
  trace of a layer as one graph fails. On an SFT or a DPO trainer the package's ``install`` takes
  Liger's rotary kernel off wherever the regions install, so transformers' own rotary embedding
  runs inside each region, compiled with the rest of the layer, as in Unsloth's compiled blocks;
  on every other trainer whose arguments switch Liger on it stays, and so does no region (the
  package's ``_preference``).

**Dropout inside a region.** The regions are compiled with Inductor's ``fallback_random``
(``torch/_inductor/config.py:887-888``), so a LoRA dropout mask is drawn by the random operation
eager execution runs (``lowering.py:2746-2748``; ``fx_passes/replace_random.py:60-61``), from the
generator in program order, and not by random numbers Inductor generates per graph
(``replace_random.py:176-238``). That is what keeps the engine's checkpoint exact: its forward and
its replay are two compiled graphs, which with Inductor's own random numbers drew different masks
(measured: gradients 19 % apart at the median from the masks the loss used), while restoring the
generator's state gives both the forward's masks. So ``compile_layers`` on and off draw the same
masks from the same seed. Without dropout a graph has no random operation and the switch changes
nothing.

**When a call is not compiled.** A layer call runs uncompiled, and is counted by reason, when the
layer is not training (evaluation) or when it is given a KV cache (generation). TRL's padding-free
collator flattens every batch into one row whose position ids restart at each example (TRL 1.14.2
``trl/trainer/sft_trainer.py:486-517``);
on the variable-length attention route the decoder stack's hook hands every layer the examples'
cumulative lengths and the longest length (``attention.PACKED_ROWS_KWARG``), and such a call is
compiled: every size of the call that is the row's length is marked as one that changes from batch
to batch before the region is entered, and the lengths come marked the same way, so one graph
serves every batch's packed layout. Under a launch that shards
the model the fast path installs nothing (the package's ``install``).

**What the counts say.** Every layer call adds one to exactly one count before it runs anything:
an uncompiled reason, ``calls_after_stop``, or ``compiled_calls``. A compiled call is counted as it
enters the region, not when it returns, because under torch's non-reentrant checkpoint (where the
engine's hands a call back to it, ``fastpath.checkpoint``) a layer's recomputation leaves the
region by an exception after the compiled graph has run it: the recomputation stops once it has
saved again every tensor the forward saved, by raising ``_StopRecomputationError`` from its
saved-tensor hook (torch 2.13.0 ``torch/utils/checkpoint.py:1128-1131``), which checkpoint
catches around the whole recomputation (``:1178-1185``). A call that fails to compile ran nothing
and is moved to ``calls_after_stop``, where it then runs. So the decoder layers' calls since the
install equal ``compiled_calls`` plus the uncompiled calls plus ``calls_after_stop``. Beside them,
``replays`` counts the compiled calls that were the engine's checkpoint running a layer again in
the backward, and ``down_skipped`` those of them that left out the MLP's down product (below);
each is counted once its call has run.

**How recompilation is bounded.** Before every training call of more than one position:
every size of the call that is the row's length is marked dynamic, and so is the batch dimension
where the batch holds two rows or more (:func:`_mark_length`, :func:`_mark_batch`), so the first
graph is already symbolic and a new length or uneven last batch reuses it; and an attention mask
that is absent where the layer has seen one before is materialized as a no-op mask (all ones or
causal triangle in the recorded layout via :func:`_normalise_mask`), so unpadded batches reuse
the padded graph instead of triggering a recompile. ``dynamic=None`` would otherwise compile the first call with static
shapes and recompile at the first change of a length (torch 2.13.0 ``torch/__init__.py:2649-2655``,
``torch/_dynamo/config.py:181-187``).
``recompile_limit`` caps the region's graphs at :data:`RECOMPILE_LIMIT`
(``torch/__init__.py:2714-2717``); with one-graph capture a call that would exceed it raises
before it runs (``torch/_dynamo/convert_frame.py:1986-2033``).

**When compilation fails.** A failure, or the limit reached, stops the region compiling: one line
is printed, the reason goes in the report, and from then on every layer call runs under torch's
``eager_on_recompile`` stance, where a graph already compiled for the same input runs, any other
call runs uncompiled, and nothing is compiled again (``torch/_dynamo/eval_frame.py:258-260``). A
failure raises before the region runs, so the uncompiled call repeats no work: the forward is one
graph, compiled when the frame is entered, and its backward is compiled with it rather than at the
first backward (``force_non_lazy_backward_lowering``, read when the graph is compiled,
``torch/_functorch/aot_autograd.py:1194``; torch already does so for a graph that saves symbolic
sizes, ``torch/_functorch/_aot_autograd/graph_compile.py:2354-2370``).

**The checkpoint around a region.** Where transformers checkpoints the layers given a region,
:mod:`~actuator.adapters.trl.fastpath.checkpoint` runs them with host-offloaded reentrant
checkpointing: forward runs the region with gradients off (retaining nothing), and backward
replays the region with gradients on. During replay of a layer family whose layer only reads the
MLP output in ``residual + mlp(x)`` (:data:`MLP_OUTPUT_UNREAD`) and whose MLP runs fused SiLU
LoRA, the MLP's down projection and feeding activation product are skipped (``lora.skip_down``)
under a guard on that switch; the MLP backward recomputes them from saved inputs. A forward hook
on the layer or MLP keeps the down projection in (:func:`_skips_down`).

Keeping the graphs already compiled keeps a checkpointed layer exact. Non-reentrant checkpointing
(the engine's checkpoint hands it a call that asks for it) recomputes the layer in the backward and
checks that the recomputation saves the tensors its forward saved (``torch/utils/checkpoint.py``, ``_checkpoint_hook`` and ``_recomputation_hook``),
so a layer whose forward ran a compiled graph must be recomputed by that graph even after a later
call failed to compile (a preference method's reference pass runs between the policy's forward and
its backward, ``dpo_trainer.py:1366-1407``). The recomputation meets the forward's guards:
checkpoint restores the forward's autocast and gradient mode (``checkpoint.py:1657-1688``), its
saved-tensor hooks pass Dynamo's hook guard (``torch/_dynamo/guards.py:2524-2550``), and an
explicitly compiled function compiles inside checkpoint's ``torch._disable_dynamo``
(``eval_frame.py:1159``).

A compilation failure is told apart from what the layer itself raises by its type: Dynamo's own
exceptions and the assertion and data-dependent-guard errors it raises unwrapped while compiling
(``convert_frame.py:2146-2170``). An out-of-memory error, a CUDA error and checkpoint's early stop
of the recomputation (``_StopRecomputationError``, raised through the layer) pass through
untouched.

The graphs are compiled by torch's registered ``inductor`` backend with Inductor's defaults:
epilogue fusion and shape padding on, CUDA graphs and max-autotune off
(``torch/_inductor/config.py:274``, ``:514``, ``:1465``, ``:1810``).
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import inspect
import os
from collections.abc import Iterator
from types import MethodType
from typing import Any

from actuator.adapters.trl.fastpath import checkpoint, compile_cache, lora
from actuator.adapters.trl.fastpath.families import ASIDE, family
from actuator.errors import ActuatorDefect

__all__ = ["COLD_COMPILE_MIN_MICROBATCHES", "_BLOCKLIST", "_find_layer_lists", "install"]

COLD_COMPILE_MIN_MICROBATCHES = 200
"""Minimum planned micro-batches before cold-miss ``torch.compile`` pays back its compilation
overhead over Actuator's decoupled-checkpoint eager fast path.

Derived from measured cold-start break-even on Qwen3-4B (RTX PRO 6000 Blackwell, bs=1, ga=4:
QLoRA cold overhead 18.5s / 0.041s/mb = 454 mb; BF16 LoRA cold overhead 13.3s / 0.039-0.053s/mb
= 252-346 mb; larger batches/longer sequences halve the break-even to ~160-240 mb). Only applies
on a cold Mega-cache miss when the user did not explicitly set ``engine_args.compile_layers: true``
and is overridable via ``ACTUATOR_COMPILE_MIN_MICROBATCHES`` (``0`` disables)."""

_MIN_MICROBATCHES_ENV = "ACTUATOR_COMPILE_MIN_MICROBATCHES"


def _resolve_cold_min_microbatches() -> int:
    raw = os.environ.get(_MIN_MICROBATCHES_ENV, "").strip()
    if not raw:
        return COLD_COMPILE_MIN_MICROBATCHES
    try:
        return max(0, int(raw))
    except ValueError:
        return COLD_COMPILE_MIN_MICROBATCHES


_TOWER_SEGMENTS = (
    "vision",
    "visual",
    "image",
    "audio",
    "speech",
    "video",
    "encoder",
    "tower",
    "projector",
    "vqmodel",
    "vq_model",
)
"""Module path segments belonging to non-text towers skipped by :func:`_find_layer_lists`."""

_TEXT_EMBEDDINGS = (
    "embed_tokens",
    "wte",
    "embed_in",
    "word_embeddings",
    "tok_embeddings",
    "embeddings",
)
"""Embedding attribute names held on the text decoder parent beside its layer ``ModuleList``."""

_LAYER_SUFFIXES = ("DecoderLayer", "Block", "Layer")
"""Class-name suffixes recognized for remote-code decoder layers without
``GradientCheckpointingLayer``."""

_BLOCKLIST: dict[str, str] = {
    "Gemma4TextDecoderLayer": (
        "Gemma4TextDecoderLayer is skipped until upstream PyTorch/transformers resolves its "
        "compiled gradient discrepancy and cross-layer KV sharing"
    ),
    "DeepseekV41DecoderLayer": (
        "DeepseekV41DecoderLayer is skipped due to an upstream Inductor top-k gather backward bug"
    ),
}
"""Small explicit blocklist of decoder-layer classes with known upstream compile bugs."""

_HETEROGENEOUS_BLOCKLIST: dict[str, str] = {
    "GptOssDecoderLayer": (
        "GptOssDecoderLayer has heterogeneous sliding-window attention layers that build per-layer "
        "flex masks inside the block"
    ),
}
"""Decoder-layer classes skipped when their instances vary in sliding window or attention type."""

MLP_OUTPUT_UNREAD = frozenset({"llama", "mistral", "qwen2", "qwen3"})
"""Families whose decoder layer reads the MLP output only in ``residual + mlp(x)``, allowing
checkpoint replay to omit the MLP down projection."""

RECOMPILE_LIMIT = 16
"""Maximum compiled graphs per distinct layer kind (:func:`_kind`)."""

ONE_ROW_PER_EXAMPLE = frozenset({"sft", "distill", "grpo"})


_CACHE_KWARGS = ("past_key_values", "cache", "layer_past")
"""KV-cache keyword arguments accepted by decoder layers across transformers versions
(``past_key_values``, ``cache`` in 5.26+, and ``layer_past`` in older layers) that the
checkpoint wrapper clears during gradient-checkpointed training."""


def _gc_layer_class() -> type | None:
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:  # noqa: BLE001 - optional transformers base class
        return None
    return GradientCheckpointingLayer


def _unwrapped_forward(forward: Any) -> tuple[Any, tuple[bool, tuple[str, ...]] | None]:
    """``(the forward a region compiles, what transformers' checkpoint wrapper does)`` for a layer
    class's ``forward``.

    Where ``forward`` is transformers' checkpoint wrapper (5.23 and later, the module docstring),
    known as Unsloth knows it, by its function's name and the ``__wrapped__`` that
    ``functools.wraps`` leaves (``_block_compile.py:3425-3432``), the region compiles the function
    it wraps, and the second item is what the wrapper checks and clears, read off its code as
    Unsloth reads it (``_checkpoint_contract``, ``:3440-3448``): whether it checkpoints only with
    gradients on (5.24 and later; 5.23 also checkpoints a training layer without them), and which
    cache arguments it clears. Otherwise ``(forward, None)``: the checkpoint, if any, wraps the
    layer's ``__call__``, outside the region."""
    code = getattr(forward, "__code__", None)
    wrapped = getattr(forward, "__wrapped__", None)
    if code is None or code.co_name != "forward_with_checkpointing" or not callable(wrapped):
        return forward, None
    cleared = tuple(name for name in _CACHE_KWARGS if name in code.co_consts)
    return wrapped, ("is_grad_enabled" in code.co_names, cleared or _CACHE_KWARGS)


def _in_tower(name: str) -> bool:
    return any(segment in part for part in name.lower().split(".") for segment in _TOWER_SEGMENTS)


def _is_ssm_layer(layer: Any) -> bool:
    """Whether ``layer`` holds a Mamba/SSM mixer whose custom CUDA scan degrades under tracing."""
    for module in layer.modules():
        name = type(module).__name__
        if ("Mamba" in name and name.endswith("Mixer")) or hasattr(module, "ssm_state_size"):
            return True
    return False


def _find_layer_lists(model: Any) -> list[Any]:
    """Discover text decoder ``nn.ModuleList`` stacks generically by module traits.

    Follows Unsloth's ``_find_layer_lists`` pattern: walks ``model.named_modules()`` for non-empty
    ``nn.ModuleList``s, skips non-text towers (vision/audio/encoder), and accepts lists whose
    elements are all ``*DecoderLayer`` classes or sit beside a text embedding and subclass
    ``GradientCheckpointingLayer`` (or share one ``*DecoderLayer``/``*Block``/``*Layer`` class).
    """
    import torch

    gc_layer = _gc_layer_class()
    found: list[Any] = []
    prefixes: list[str] = []
    modules = dict(model.named_modules())
    for name, module in modules.items():
        if not isinstance(module, torch.nn.ModuleList) or len(module) == 0:
            continue
        if any(name.startswith(prefix) for prefix in prefixes):
            continue
        if _in_tower(name):
            continue
        classes = {type(m) for m in module}
        by_name = len(classes) == 1 and type(module[0]).__name__.endswith("DecoderLayer")
        if not by_name:
            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            parent = modules.get(parent_name)
            if not any(getattr(parent, key, None) is not None for key in _TEXT_EMBEDDINGS):
                continue
            if gc_layer is not None and all(issubclass(c, gc_layer) for c in classes):
                pass
            elif len(classes) == 1 and type(module[0]).__name__.endswith(_LAYER_SUFFIXES):
                pass
            else:
                continue
        found.append(module)
        prefixes.append(name + "." if name else "")
    return found


def _has_heterogeneous_window(layers: list[Any]) -> bool:
    """Whether ``layers`` differ in attention type or sliding window across the stack."""
    layouts = set()
    for layer in layers:
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
        layouts.add(
            (
                getattr(layer, "attention_type", None),
                getattr(attn, "is_sliding", None),
                getattr(attn, "sliding_window", None),
            )
        )
    return len(layouts) > 1


def _has_deltanet(layers: list[Any]) -> bool:
    """Whether any layer in ``layers`` is a Gated DeltaNet linear-attention layer."""
    if not any(getattr(layer, "linear_attn", None) is not None for layer in layers):
        return False
    mod = importlib.import_module(type(layers[0]).__module__)
    return hasattr(mod, "torch_chunk_gated_delta_rule") and hasattr(mod, "causal_conv1d_fn")


def _supports_skip_down(key: str | None, group: list[Any]) -> bool:
    """Whether checkpoint replays of ``group`` may safely omit the MLP down projection."""
    if any(
        hasattr(layer, "post_feedforward_layernorm") or hasattr(layer, "pre_feedforward_layernorm")
        for layer in group
    ):
        return False
    if key in MLP_OUTPUT_UNREAD:
        return True
    try:
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer

        # Each forward's own code, under transformers' checkpoint wrapper (5.23 and later) and
        # any other decorator, whose code is one function's for every class it wraps.
        ref = inspect.unwrap(LlamaDecoderLayer.forward).__code__
        code = getattr(inspect.unwrap(type(group[0]).forward), "__code__", None)
        if code is not None and code.co_code == ref.co_code and code.co_names == ref.co_names:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _layer_structure_fingerprint(by_class: dict[type, list[Any]]) -> str:
    """Deterministic SHA-256 over layer 0's sorted parameter/buffer shapes, dtypes, and
    quantization layout for each eligible layer class so distinct sizes/LoRA ranks/targets/quants
    within one model family never collide in Mega-cache."""
    h = hashlib.sha256()
    for cls in sorted(by_class, key=lambda c: f"{c.__module__}.{c.__qualname__}"):
        sample = by_class[cls][0]
        h.update(f"cls:{cls.__module__}.{cls.__qualname__}\n".encode("utf-8"))
        items: list[tuple[str, tuple[int, ...], str]] = []
        for name, param in sample.named_parameters():
            items.append((f"p:{name}", tuple(int(d) for d in param.shape), str(param.dtype)))
        for name, buf in sample.named_buffers():
            items.append((f"b:{name}", tuple(int(d) for d in buf.shape), str(buf.dtype)))
        items.sort()
        for name, shape, dtype in items:
            h.update(f"{name}:{shape}:{dtype}\n".encode("utf-8"))
        for mod_name, mod in sorted(sample.named_modules()):
            qs = getattr(mod, "quant_state", None)
            if qs is not None:
                qtype = getattr(qs, "quant_type", None)
                bsize = getattr(qs, "blocksize", None)
                h.update(f"q:{mod_name}:{qtype}:{bsize}\n".encode("utf-8"))
            gguf_w = getattr(mod, "_actuator_gguf_weight", None)
            if gguf_w is not None:
                qtype = getattr(gguf_w, "qtype", type(gguf_w).__name__)
                h.update(f"g:{mod_name}:{qtype}\n".encode("utf-8"))
    return h.hexdigest()[:32]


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
    """Give every eligible decoder layer of ``model`` a compiled region for its training forward.

    Discovers decoder stacks generically via :func:`_find_layer_lists`, guarded by the small
    explicit :data:`_BLOCKLIST` (and heterogeneous-window check for ``GptOssDecoderLayer``).
    Allows ``batch_size == 1`` (marking sequence length dynamic before call 1) rather than
    unconditionally de-optimizing single-row runs. Pre-loads persisted compile artifacts via
    :mod:`~actuator.adapters.trl.fastpath.compile_cache` before compiling. Activation
    checkpointing and ``checkpoint_skip`` are installed independently by ``fastpath``."""
    config = getattr(model, "config", None)
    key = None if config is None else family(config)
    layer_lists = _find_layer_lists(model)
    seen: set[int] = set()
    discovered: list[Any] = []
    for layer_list in layer_lists:
        for layer in layer_list:
            if id(layer) not in seen:
                seen.add(id(layer))
                discovered.append(layer)
    if not discovered:
        aside = ASIDE.get(key, {}).get("layer") if key else None
        return _inactive(
            aside or f"no decoder layer stack was found in this {key!r} model to compile"
        )
    # Partition discovered layers by class, applying the small explicit blocklist and SSM filter.
    by_class: dict[type, list[Any]] = {}
    blocked_reasons: list[str] = []
    for layer in discovered:
        cls = type(layer)
        cls_name = cls.__name__
        if cls_name in _BLOCKLIST:
            blocked_reasons.append(_BLOCKLIST[cls_name])
            continue
        if _is_ssm_layer(layer):
            blocked_reasons.append(f"{cls_name} uses a Mamba/SSM mixer skipped from block compile")
            continue
        by_class.setdefault(cls, []).append(layer)
    # Check heterogeneous sliding-window blocklist per class group.
    for cls in list(by_class):
        cls_name = cls.__name__
        if cls_name in _HETEROGENEOUS_BLOCKLIST and _has_heterogeneous_window(by_class[cls]):
            blocked_reasons.append(_HETEROGENEOUS_BLOCKLIST[cls_name])
            del by_class[cls]
    eligible_ids = {id(layer) for group in by_class.values() for layer in group}
    layers = [layer for layer in discovered if id(layer) in eligible_ids]
    if not layers:
        reason = blocked_reasons[0] if blocked_reasons else ASIDE.get(key, {}).get("layer")
        return _inactive(reason or f"no eligible decoder layers found for {key!r}")
    first_param = next(layers[0].parameters(), None)
    if first_param is None or first_param.device.type != "cuda":
        return _inactive(
            "the model is not on a CUDA device, and the compiled regions run on an NVIDIA GPU"
        )
    settings = []
    if packed_rows and not packed_lengths:
        settings.append(
            "every batch is one row of examples joined end to end (padding-free batching), and "
            "this run's packed rows take transformers' block-diagonal mask rather than the "
            "variable-length attention route"
        )
    if liger_rotary:
        settings.append(
            "Liger's kernels are on (training.use_liger_kernel), and the rotary embedding they "
            "put in every decoder layer calls a function marked never to be compiled "
            "(torch.compiler.disable), while a region compiles the whole layer or nothing"
        )
    if settings:
        return _inactive("no layer could compile in training: " + "; and ".join(settings))

    import torch
    import torch._functorch.config
    import torch._inductor.config
    from torch._dynamo.backends.registry import lookup_backend
    from torch._dynamo.exc import FailOnRecompileLimitHit, TorchDynamoException
    from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

    if torch._dynamo.config.disable or os.environ.get("TORCHDYNAMO_DISABLE", "") == "1":
        return _inactive(
            "torch.compile is switched off in this process (TORCH_COMPILE_DISABLE or "
            "TORCHDYNAMO_DISABLE)"
        )
    for cls, group in by_class.items():
        if _has_deltanet(group):
            from actuator.adapters.trl.fastpath import deltanet

            problem = deltanet.install(cls.__module__, group)
            if problem is not None:
                return _inactive(problem)
    replaced = [index for index, layer in enumerate(layers) if "forward" in vars(layer)]
    if replaced:
        raise ActuatorDefect(
            f"{len(replaced)} of the model's {len(layers)} decoder layers already have a forward "
            f"of their own (the first is layer {replaced[0]}); the compiled region replaces a "
            f"layer's forward, and nothing in the fast path sets one before it"
        )

    running: dict[str, Any] = {
        "compiled_calls": 0,
        "graphs_compiled": 0,
        "uncompiled_calls": {
            "not_training": 0,
            "kv_cache": 0,
            "one_row_batch": 0,
            "checkpoint_warmup": 0,
        },
        "stopped_compiling": None,
        "calls_after_stop": 0,
        "replays": 0,
        "down_skipped": 0,
    }
    inductor = lookup_backend("inductor")

    layer_names = [cls.__name__ for cls in by_class]
    has_quantized = any(
        getattr(mod, "quant_state", None) is not None or hasattr(mod, "_actuator_gguf_weight")
        for mod in layers[0].modules()
    )
    cache_options: dict[str, Any] = {
        "region": "decoder_layer",
        "layers": sorted(layer_names),
        "layer_signature": _layer_structure_fingerprint(by_class),
        "fullgraph": True,
        "fallback_random": True,
        "force_non_lazy_backward_lowering": True,
        "static_alignment_only": True,
        "packed_rows": bool(packed_rows),
        "packed_lengths": bool(packed_lengths),
        "liger_rotary": bool(liger_rotary),
        "dtype": str(first_param.dtype),
        "quantized": has_quantized,
        "skip_down": {
            cls.__name__: _supports_skip_down(key, group) for cls, group in by_class.items()
        },
        **(compile_context or {}),
    }
    cache_model_key = key or layer_names[0]
    min_microbatches = _resolve_cold_min_microbatches()
    if (
        not force_compile
        and min_microbatches > 0
        and planned_microbatches is not None
        and planned_microbatches < min_microbatches
        and not compile_cache.has_cached_bundle(cache_model_key, cache_options)
    ):
        return _inactive(
            f"short cold run ({planned_microbatches} planned micro-batches < {min_microbatches} "
            f"cold break-even with no cached compile bundle; set engine_args.compile_layers: true "
            f"or {_MIN_MICROBATCHES_ENV}=0 to force compilation)"
        )

    compile_cache.load(cache_model_key, cache_options)
    cache_state = compile_cache.status()

    def compile_graph(graph: Any, example_inputs: Any) -> Any:
        with (
            torch._functorch.config.patch(force_non_lazy_backward_lowering=True),
            torch._inductor.config.patch(fallback_random=True),
            _no_symbolic_alignment_guard(),
        ):
            compiled_graph = inductor(graph, example_inputs)
        running["graphs_compiled"] += 1
        return compiled_graph

    total_limit = 0
    for cls, group in by_class.items():
        limit = RECOMPILE_LIMIT * len({_kind(layer) for layer in group})
        total_limit = max(total_limit, limit)
        forward, checkpoint_outside = _unwrapped_forward(cls.forward)
        try:
            compiled = torch.compile(
                forward,
                backend=compile_graph,
                fullgraph=True,
                recompile_limit=limit,
            )
        except RuntimeError as exc:
            return _inactive(f"torch.compile cannot run here: {_one_line(exc)}")
        regions = _Regions(
            eager=forward,
            checkpoint_outside=checkpoint_outside,
            grad_enabled=torch.is_grad_enabled,
            compiled=compiled,
            limit=limit,
            running=running,
            skip_down=_supports_skip_down(key, group),
            compile_errors=(TorchDynamoException, AssertionError, GuardOnDataDependentSymNode),
            limit_error=FailOnRecompileLimitHit,
            set_stance=torch.compiler.set_stance,
            mark_dynamic=torch._dynamo.maybe_mark_dynamic,
        )
        for layer in group:
            layer.forward = regions.forward_for(layer)
    live_skip = (
        checkpoint_skip if checkpoint_skip is not None else checkpoint.live_summary_for(model)
    )
    if live_skip is None:
        live_skip = {
            "kept_layers": 0,
            "total_layers": len(layers),
            "skipped_replays": 0,
            "budget_mib": 0.0,
            "why_off": "checkpoint step inactive",
            "mode": "off",
            "dynamic_fallbacks": 0,
        }
    return {
        "active": True,
        "modules": len(layers),
        "why_not": None,
        "layer": layer_names[0] if len(layer_names) == 1 else ", ".join(layer_names),
        "recompile_limit": total_limit,
        "dropout_masks": (
            "Inside a compiled region each LoRA dropout mask is drawn by the dropout an uncompiled "
            "layer runs, from the same random state, so compile_layers on and off draw the same "
            "masks from the same seed."
        ),
        "running": running,
        "checkpoint_skip": live_skip,
        "compile_cache": {
            "enabled": cache_state["enabled"],
            "hit": cache_state["hit"],
            "key": cache_state["key"],
        },
    }


class _Regions:
    """The compiled ``forward`` every decoder layer of one model shares, the uncompiled one, and
    the counts in the report. One per :func:`install`."""

    def __init__(
        self,
        *,
        eager: Any,
        checkpoint_outside: tuple[bool, tuple[str, ...]] | None,
        grad_enabled: Any,
        compiled: Any,
        limit: int,
        running: dict[str, Any],
        skip_down: bool,
        compile_errors: tuple[type[BaseException], ...],
        limit_error: type[BaseException],
        set_stance: Any,
        mark_dynamic: Any,
    ) -> None:
        self.eager = eager
        self.checkpoint_outside = checkpoint_outside
        self.grad_enabled = grad_enabled
        self.compiled = compiled
        self.limit = limit
        self.running = running
        self.skip_down = skip_down
        self.compile_errors = compile_errors
        self.limit_error = limit_error
        self.set_stance = set_stance
        self.mark_dynamic = mark_dynamic

    def forward_for(self, layer: Any) -> Any:
        """The ``forward`` set on ``layer``: :meth:`call` with the layer. Where the region compiles
        the forward transformers' checkpoint wrapper wraps (``checkpoint_outside``, from
        :func:`_unwrapped_forward`), it first does what that wrapper does, as Unsloth's copy of it
        does (``_checkpointing``, ``_block_compile.py:3451-3478``): in training with checkpointing
        enabled (and, where the wrapper asks for it, gradients on), it clears ``use_cache`` and,
        unless the layer may keep its cache under checkpointing, the cache arguments the wrapper
        clears, and hands the region to the layer's checkpoint function, keyword arguments bound
        as transformers binds them. The region is handed bound to the layer, the form transformers
        5.15.1 hands ``__call__`` in (``modeling_layers.py:113``), by which the engine's
        checkpoint knows a layer it runs (``fastpath.checkpoint.checkpoint``). The forward set on
        a layer is the one its ``__call__`` runs, so it is always the outermost wrapper, which is
        the one transformers' wrapper checkpoints in."""

        def forward(*args: Any, **kwargs: Any) -> Any:
            return self.call(layer, args, kwargs)

        if self.checkpoint_outside is None:
            return forward
        needs_grad, cleared = self.checkpoint_outside
        grad_enabled = self.grad_enabled

        def region(bound: Any, *args: Any, **kwargs: Any) -> Any:
            return self.call(bound, args, kwargs)

        run = MethodType(region, layer)

        def checkpointed(*args: Any, **kwargs: Any) -> Any:
            if (
                layer.gradient_checkpointing
                and layer.training
                and (not needs_grad or grad_enabled())
            ):
                if kwargs.get("use_cache"):
                    kwargs["use_cache"] = False
                if not getattr(layer, "_can_checkpoint_with_cache", False):
                    for name in cleared:
                        if kwargs.get(name) is not None:
                            kwargs[name] = None
                return layer._gradient_checkpointing_func(functools.partial(run, **kwargs), *args)
            return self.call(layer, args, kwargs)

        return checkpointed

    def call(self, layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """One layer call: uncompiled where the module docstring says so; under the
        ``eager_on_recompile`` stance once the region has stopped compiling; else the compiled
        region. Every test reads a value already on the host (a flag, a key, a shape), so a call
        adds no device-to-host synchronisation, and a checkpointed forward and its recomputation,
        which receive the same arguments, take the same route. Each route is counted before it
        runs (the module docstring's "What the counts say")."""
        running = self.running
        uncompiled = running["uncompiled_calls"]
        if not layer.training:
            uncompiled["not_training"] += 1
            return self.eager(layer, *args, **kwargs)
        if any(kwargs.get(name) is not None for name in _CACHE_KWARGS):
            uncompiled["kv_cache"] += 1
            return self.eager(layer, *args, **kwargs)
        if checkpoint.in_warmup(layer):
            uncompiled["checkpoint_warmup"] += 1
            return self.eager(layer, *args, **kwargs)
        hidden_states = args[0] if args else kwargs["hidden_states"]
        if hidden_states.dim() == 3 and hidden_states.shape[1] > 1:
            kwargs = _normalise_mask(layer, hidden_states, kwargs)
            _mark_length(hidden_states.shape[1], (args, kwargs), self.mark_dynamic)
            if hidden_states.shape[0] > 1:
                _mark_batch(hidden_states.shape[0], (args, kwargs), self.mark_dynamic)
        replay = checkpoint.replaying() is layer
        if running["stopped_compiling"] is not None:
            running["calls_after_stop"] += 1
            with self.set_stance("eager_on_recompile"):
                return self._compiled(layer, args, kwargs, replay, skip=False)
        running["compiled_calls"] += 1
        try:
            skip = replay and self.skip_down and _skips_down(layer)
            return self._compiled(layer, args, kwargs, replay, skip=skip)
        except self.limit_error:
            reason = f"the layers reached the limit of {self.limit} compiled graphs"
            return self._stop(reason, layer, args, kwargs)
        except self.compile_errors as exc:
            return self._stop(f"compilation failed: {_one_line(exc)}", layer, args, kwargs)

    def _compiled(
        self, layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any], replay: bool, skip: bool
    ) -> Any:
        """The compiled region on this call; with ``skip``, a replay that leaves out the MLP's down
        product (``lora.skip_down``). A replay is counted once it has run, and so is a skip."""
        previous = lora.skip_down(True) if skip else False
        try:
            output = self.compiled(layer, *args, **kwargs)
        finally:
            if skip:
                lora.skip_down(previous)
        self.running["replays"] += replay
        self.running["down_skipped"] += skip
        return output

    def _stop(self, reason: str, layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        """Record why the region stops compiling, say so in one line, and run this call as every
        later one runs: a graph already compiled for the same input, or uncompiled. The call that
        raised ran nothing, since it raised while compiling, so it is taken back out of
        ``compiled_calls``, and the call below counts it under ``calls_after_stop``."""
        self.running["compiled_calls"] -= 1
        self.running["stopped_compiling"] = reason
        print(
            f"compile_layers: {reason}. The decoder layers compile nothing more and run a graph "
            f"already compiled for the same input, or run uncompiled; training goes on.",
            flush=True,
        )
        return self.call(layer, args, kwargs)


def _kind(layer: Any) -> tuple:
    """Signature distinguishing decoder layer kinds for graph sharing: token mixer class,
    attention type, sliding window, and head dimension."""
    mixer = (
        getattr(layer, "self_attn", None)
        or getattr(layer, "linear_attn", None)
        or getattr(layer, "cross_attn", None)
        or getattr(layer, "attention", None)
        or getattr(layer, "mixer", None)
    )
    return (
        type(mixer).__name__,
        getattr(layer, "attention_type", None),
        getattr(mixer, "is_sliding", None),
        getattr(mixer, "sliding_window", None),
        getattr(mixer, "head_dim", None),
    )


def _skips_down(layer: Any) -> bool:
    """Whether a replay of ``layer``, a layer of a family of :data:`MLP_OUTPUT_UNREAD`, may leave out
    its MLP's down product: its MLP runs the fused LoRA MLP with SiLU (fused SwiGLU) and no
    forward hook could read the output."""
    import torch

    mlp = getattr(layer, "mlp", None)
    forward = getattr(vars(mlp).get("forward") if mlp is not None else None, "__func__", None)
    return (
        forward is lora._fused_mlp_forward
        and vars(mlp).get(lora._ACTIVATION) == "silu"
        and not layer._forward_hooks
        and not mlp._forward_hooks
        and not torch.nn.modules.module._global_forward_hooks
    )


def _mark_length(length: int, value: Any, mark_dynamic: Any) -> None:
    """Mark every dimension of size ``length`` of every tensor in ``value`` (tensors, tuples,
    lists and dicts of them) as dynamic, excluding the last dimension of a 3D floating-point
    tensor (hidden width, even when it happens to equal sequence length)."""
    import torch

    if isinstance(value, (tuple, list)):
        for item in value:
            _mark_length(length, item, mark_dynamic)
    elif isinstance(value, dict):
        for item in value.values():
            _mark_length(length, item, mark_dynamic)
    elif isinstance(value, torch.Tensor):
        last = value.dim() - 1 if value.dim() == 3 and value.is_floating_point() else None
        for dim, size in enumerate(value.shape):
            if size == length and dim != last:
                mark_dynamic(value, dim)


def _mark_batch(batch: int, value: Any, mark_dynamic: Any) -> None:
    """Mark the batch dimension (dim 0) of every >=2D tensor in ``value`` whose dim 0 equals
    ``batch`` as dynamic."""
    import torch

    if isinstance(value, (tuple, list)):
        for item in value:
            _mark_batch(batch, item, mark_dynamic)
    elif isinstance(value, dict):
        for item in value.values():
            _mark_batch(batch, item, mark_dynamic)
    elif isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[0] == batch:
        mark_dynamic(value, 0)


_MASK = "attention_mask"
_MASK_SPEC = "actuator_region_mask_spec"
_MATERIALISED_ATTR = "actuator_region_materialised"
_MATERIALISED: list[Any] = [None]
_MATERIALISED_KEEP_BYTES = 1 << 28


def _normalise_mask(layer: Any, hidden_states: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Restore an absent attention mask as a no-op mask matching the layout ``layer`` last saw so
    unpadded batches reuse the compiled graph; when a real mask is present, record its layout."""
    if _MASK not in kwargs or hidden_states.dim() != 3:
        return kwargs
    mask = kwargs[_MASK]
    if mask is not None:
        if not getattr(mask, _MATERIALISED_ATTR, False):
            layout = _mask_layout(mask, hidden_states.shape[1])
            if layout is not None:
                layer.__dict__[_MASK_SPEC] = layout
            else:
                layer.__dict__.pop(_MASK_SPEC, None)
        return kwargs
    layout = layer.__dict__.get(_MASK_SPEC)
    if layout is None or kwargs.get("is_causal") is not None:
        return kwargs
    attention = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
    causal = getattr(attention, "is_causal", None)
    causal = causal if isinstance(causal, bool) else None
    if layout[0] == 4 and causal is None:
        return kwargs
    mask = _materialise_mask(
        layout, causal, hidden_states.shape[0], hidden_states.shape[1], hidden_states.device
    )
    return kwargs if mask is None else {**kwargs, _MASK: mask}


def _mask_layout(mask: Any, length: int) -> tuple | None:
    """Extract the canonical layout of an integer/boolean mask over ``length`` positions (rank,
    dtype, heads, broadcast dims, view flag), or ``None`` if unsupported."""
    import torch

    if not isinstance(mask, torch.Tensor) or mask.requires_grad or mask.is_floating_point():
        return None
    if mask.is_inference() or getattr(mask, "is_nested", False) or mask.shape[-1] != length:
        return None
    if mask.dim() == 2:
        heads = None
    elif mask.dim() == 4 and mask.dtype == torch.bool and mask.shape[-2] == length:
        heads = mask.shape[1]
    else:
        return None
    shape = mask.shape
    stride = mask.stride()
    broadcast = tuple(i for i in range(mask.dim()) if stride[i] == 0 and shape[i] > 1)
    expected = [0] * mask.dim()
    step = 1
    for i in reversed(range(mask.dim())):
        if i in broadcast:
            continue
        expected[i] = step
        step *= shape[i]
    if any(shape[i] > 1 and stride[i] != expected[i] for i in range(mask.dim())):
        return None
    view = mask._base is not None
    if view:
        base = mask._base
        stored = [1 if i in broadcast else shape[i] for i in range(mask.dim())]
        if list(base.shape) != stored or not base.is_contiguous():
            return None
    elif broadcast:
        return None
    return (mask.dim(), mask.dtype, heads, broadcast, view)


def _materialise_mask(
    layout: tuple, causal: bool | None, batch: int, length: int, device: Any
) -> Any:
    """Materialize a cached no-op mask for ``layout`` (causal triangle for 4D causal masks,
    all ones otherwise) so repeated calls of the same shape reuse one tensor."""
    import torch

    dim, dtype, heads, broadcast, view = layout
    key = (layout, causal, batch, length, device)
    cached = _MATERIALISED[0]
    if cached is not None and cached[0] == key:
        return cached[1]
    full = (batch, length) if dim == 2 else (batch, heads, length, length)
    stored = tuple(1 if i in broadcast else size for i, size in enumerate(full))
    if dim == 4 and causal:
        if 2 in broadcast or 3 in broadcast:
            return None
        mask = torch.empty(stored, dtype=torch.bool, device=device)
        mask.copy_(torch.ones((length, length), dtype=torch.bool, device=device).tril_())
    else:
        mask = torch.ones(stored, dtype=dtype if dim == 2 else torch.bool, device=device)
    if view:
        mask = mask.expand(full)
    setattr(mask, _MATERIALISED_ATTR, True)
    if mask.untyped_storage().nbytes() <= _MATERIALISED_KEEP_BYTES:
        _MATERIALISED[0] = (key, mask)
    return mask


@contextlib.contextmanager
def _no_symbolic_alignment_guard() -> Iterator[None]:
    """Prevent Inductor's SDPA alignment probe (``ir.is_aligned_realized_tensor``) from emitting
    a dynamic ``(seq_len % 8) == 0`` guard when the first compiled batch happens to have a
    multiple-of-8 length (which otherwise forces an unnecessary full-layer recompile on the first
    unaligned length). Statically aligned strides still take Inductor's fast path; symbolic strides
    not statically known divisible take Inductor's universal stride path with zero guard."""
    try:
        import sympy
        import torch._inductor.ir as inductor_ir
        from torch._inductor.virtualized import V
    except Exception:  # noqa: BLE001
        yield
        return
    orig = getattr(inductor_ir, "is_aligned_realized_tensor", None)
    if not callable(orig):
        yield
        return

    def _static_only_is_aligned(x: Any, alignment: int) -> bool:
        if not isinstance(x, inductor_ir.IRNode):
            return False
        strides = x.maybe_get_stride()
        if strides is None:
            return False
        for stride in strides[:-1]:
            if isinstance(stride, sympy.Expr) and stride.free_symbols:
                if not V.graph.sizevars.statically_known_true(
                    sympy.Eq(sympy.Mod(stride, alignment), 0)
                ):
                    return False
        return orig(x, alignment)

    inductor_ir.is_aligned_realized_tensor = _static_only_is_aligned
    try:
        yield
    finally:
        inductor_ir.is_aligned_realized_tensor = orig


def _inactive(why_not: str) -> dict[str, Any]:
    """The report of a part that does not apply here."""
    return {"active": False, "modules": 0, "why_not": why_not}


def _one_line(error: BaseException) -> str:
    """``error`` as one line of at most 400 characters, for the report and the terminal."""
    text = " ".join(f"{type(error).__name__}: {error}".split())
    return text if len(text) <= 400 else text[:397] + "..."
