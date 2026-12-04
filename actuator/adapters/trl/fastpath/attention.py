"""Actuator's attention function: torch's variable-length FlashAttention kernel for packed rows, no
padding mask for right-padded rows, and transformers' own SDPA attention for every other batch.

transformers lets a function registered under a name in its ``AttentionInterface`` (transformers
5.15.1 ``modeling_utils.py:5093-5127``) replace a model's attention when the model is loaded with
that name as ``attn_implementation``: every attention layer then calls it with its query, key and
value after the rotary embedding, the mask the model built and the forward's remaining keyword
arguments (``models/qwen2/modeling_qwen2.py:216-230``, ``models/llama/modeling_llama.py:264-277``).
:func:`register` registers :func:`attention_forward` there, and transformers' own SDPA mask builder
(``masking_utils.sdpa_mask``) beside it in ``AttentionMaskInterface``, because a name with no mask
builder gets no mask at all, the padding mask included (``masking_utils.py:819-820``). transformers
runs none of its support checks for such a name (``modeling_utils.py:1946-1963`` runs them for the
SDPA, FlashAttention and flex attention names only), so the function is loaded only for the
families in :data:`MODEL_TYPES`, each an SDPA model under transformers' default.

**Which families, and why the others are not.** A family is covered only where every one of its
layers that mixes positions is an attention layer whose arithmetic the routes below compute, so
that a packed row is exact in every layer: the packed route hands every layer an all-ones mask
and only the attention calls the examples' boundaries. A family with a layer that mixes positions
in another way (a convolution, a recurrence), or attends in a way the routes do not compute (a
sliding window, a learned sink in the softmax), has no decoder stack in ``families.FAMILIES``;
it keeps transformers' own attention, is not offered padding-free batching on this engine
(``fastpath.attention_model_problem``), and the part's report gives its clause
(``families.ASIDE``).

Which computation a batch gets is decided once per forward, before any layer runs, by a hook that
:func:`install` puts on the model's decoder stack, and only in training with no key-value cache:

1. **Packed rows**: one row holding several examples end to end, position ids starting at 0 and
   restarting at 0 at each example's first token, and no attention mask (TRL's padding-free batch,
   trl 1.14.2 ``sft_trainer.py:486-525``), on a model and run the kernel takes (below). The hook
   reads the position ids on the host, where they were before the batch was moved to the device
   (:func:`_carry_host_positions`; a batch that did not come through accelerate's data loader is
   copied back once), turns them into the examples' cumulative lengths and the longest length,
   and passes both, with the function that enters the kernel, to every
   attention call under :data:`PACKED_ROWS_KWARG`; each layer runs the kernel over them with a
   causal window, so no token attends to another example or to a later token. The longest length
   travels as the size of an empty tensor, and both tensors' lengths are marked as sizes that
   change from batch to batch, as Unsloth carries a packed row into its compiled decoder blocks
   (``unsloth/utils/attention_dispatch.py:1583-1643``, Unsloth 2026.11.9): a decoder layer
   compiled as one region (``compile_layers``) then reads both as symbolic sizes, and one graph
   serves every batch's layout instead of one compiled per longest length. The hook also hands
   transformers an attention mask of ones, so transformers neither looks for the packing again nor
   builds its block-diagonal mask from the position ids (``masking_utils.py:851-859``,
   ``:973-975``): the lengths carry the segmentation instead.
2. **No padding, or all padding on the right** (no row has a padded position before a real one):
   the hook hands transformers a mask of ones, transformers builds no mask
   (``masking_utils.py:268-269``), and transformers' SDPA function runs the kernel's own causal mask
   with grouped key and value heads (``integrations/sdpa_attention.py:97-120``), which lets the
   fastest SDPA backend run. The output is exact at every position whose mask entry is 1: under a
   causal mask a real token attends only to positions at or before it, which right padding keeps
   real, so no padded position reaches a real one in any layer. A padded position's own output
   differs from the masked computation's, and no loss reads it: TRL's SFT collator pads the labels
   with -100 where it pads the mask (``sft_trainer.py:510-525``), and DPO pads its completion mask
   with 0 where it pads the attention mask (``dpo_trainer.py:191-208``) and reads log-probabilities
   only under the completion mask (``dpo_trainer.py:1366-1370``; ``:1240-1244`` on its chunked
   path). Labels and completion masks never
   reach the decoder stack, so the hook checks the padding and the collators guarantee the rest.
3. **Everything else** (left or inner padding, evaluation, generation, a cache, a mask the caller
   built, packed rows of a model or run the kernel does not take, a call the two routes do not
   cover): nothing changes, and the function calls transformers' ``sdpa_attention_forward`` with
   the mask transformers built, which for packed rows is its block-diagonal mask
   (``masking_utils.py:851-861``, ``:973-975``).

**The kernel, and how a call enters it.** The kernel is the one torch's public function
``torch.nn.attention.varlen.varlen_attn`` runs. That function calls the custom operator
``torch_attn::_varlen_attn`` (torch 2.13.0 ``nn/attention/varlen.py:308``; the operator is
defined at ``:45-132``, its backward at ``:474-638``), whose forward calls the ATen operator
``aten::_flash_attention_forward`` (``:110-127``) and whose backward calls
``aten::_flash_attention_backward`` (``:554-572``). A packed-row call enters the ATen operator
directly, with the arguments the custom operator passes it, and its backward is torch's own
derivative of that operator (:func:`_attend`), so neither pass runs the custom operator's Python.
:func:`install` reads the operator's declared signature without running it, and only where it is
torch 2.13's (:data:`_OPERATOR_SIGNATURE`) is the operator called; where it is missing or declares
another, packed rows keep transformers' block-diagonal mask and the report's ``varlen_why_not``
says why. Nothing is decided by a call that fails.

**What the kernel takes, decided once.** Everything that is the same for every call of a run is
checked by :func:`install`:

- a CUDA build of torch with FlashAttention and a GPU of compute capability 8.0 or newer
  (:func:`unavailable`);
- a head size that is a multiple of 8 and at most 256, which the kernel requires and this entry
  does not pad to: torch's own variable-length call, on nested tensors, chooses the kernel only
  for such a head size and pads to a multiple of 8 before calling it
  (``nested/_internal/sdpa.py:89-112``, ``:250-259``, ``:623-638``, ``:773-808``), and the entry
  refuses another with "head_size must be a multiple of 8, this is ensured by padding!";
- no attention dropout in training, since a call enters the kernel with dropout 0, as the custom
  operator does (``varlen.py:118``);
- torch's own check for its FlashAttention kernel, ``torch.backends.cuda.can_use_flash_attention``,
  asked of tensors with the model's head counts and head size: the check torch makes beside the
  head-size check before that same nested-tensor call (``nested/_internal/sdpa.py:316``). It
  answers for ``scaled_dot_product_attention`` (``backends/cuda/__init__.py:591-608``) and
  accepts head sizes the variable-length entry refuses, so it is not asked for the head size;
- the dtype the run computes the attention in, which must be float16 or bfloat16, the dtypes
  torch's FlashAttention kernels take. Under autocast (the arguments' mixed precision is ``fp16``
  or ``bf16``) it is autocast's dtype: autocast casts every input of
  ``scaled_dot_product_attention`` to it before the call (torch 2.13.0
  ``include/ATen/autocast_mode.h:820-853`` lists the operator under the policy that does,
  ``:417-421``, ``:464-486``), so transformers' own attention computes in it on the masked route,
  whatever dtype the rotary embedding left the query and key in. Without autocast it is the
  model's own dtype, and a run that computes in float32 takes the masked route.

A model or run that fails one keeps transformers' block-diagonal mask for its packed rows, and the
report's ``varlen_why_not`` says why. On a call, only one thing is read: the dtype each of query,
key and value arrives in, to bring it to the run's dtype as autocast does. It depends on which
rotary embedding runs, not on anything install reads: transformers' leaves the query and key in
the dtype of its tables, float32 on a full-weight run beside a half-precision value
(``modeling_qwen2.py:102``, ``:133-134``), while Liger's writes into their own buffers and keeps
their dtype (liger-kernel 0.8.4 ``ops/rope.py:115-158``). :func:`counts` says how many calls took
each route, inside a compiled region or not.
"""

from __future__ import annotations

import functools
import types
import weakref
from collections.abc import Mapping
from functools import partial
from typing import Any

from actuator.adapters.trl.fastpath.families import ASIDE, FAMILIES, family
from actuator.errors import ActuatorDefect

__all__ = [
    "MODEL_TYPES",
    "NAME",
    "PACKED_ROWS_KWARG",
    "SINK_MODEL_TYPES",
    "attention_forward",
    "config_problem",
    "counts",
    "install",
    "register",
    "sdpa_unavailable",
    "unavailable",
]

NAME = "actuator"
"""The name :func:`register` gives the function in transformers' registries, and the model's
``attn_implementation``. transformers treats a name containing ``flash`` as a FlashAttention
request and one shaped ``owner/repo`` as a Hub kernel (``utils/generic.py:269-305``,
``integrations/hub_kernels.py:588-593``); this one is neither."""

PACKED_ROWS_KWARG = "actuator_packed_rows"
"""The keyword argument that carries a packed batch's ``(entry, cumulative lengths, carrier)``
from the decoder stack's hook to every attention call, the entry being :func:`_attend` as
:func:`install` bound it and the carrier an empty tensor whose length is the longest example's
(:func:`_plan`). A decoder layer's keyword arguments hold it exactly when the forward is on the
packed-rows route."""

_OPERATOR_SIGNATURE = (
    "aten::_flash_attention_forward(Tensor query, Tensor key, Tensor value, Tensor? cum_seq_q, "
    "Tensor? cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, bool is_causal, "
    "bool return_debug_mask, *, float? scale=None, SymInt? window_size_left=None, "
    "SymInt? window_size_right=None, Tensor? seqused_k=None, Tensor? alibi_slopes=None, "
    "Tensor? block_table=None, int? num_splits=None) -> (Tensor output, Tensor "
    "softmax_logsumexp, Tensor rng_state, Tensor unused, Tensor debug_attn_mask)"
)
"""The declared signature of ``aten::_flash_attention_forward`` in torch 2.13.0 (the
``torchgen/packaged/ATen/native/native_functions.yaml:14871`` its wheel installs), as its schema
prints it. The operator is called only where it declares exactly this."""

_AUTOCAST = {"fp16": "float16", "bf16": "bfloat16"}
"""The arguments' mixed precision under which a run trains under autocast, and autocast's dtype:
transformers hands ``mixed_precision`` to accelerate (transformers 5.15.1
``training_args.py:1568-1572``, ``trainer.py:715``), whose ``get_mixed_precision_context_manager``
opens ``torch.autocast`` in float16 for ``fp16`` and in bfloat16 for ``bf16`` around the model's
forward."""

MODEL_TYPES: frozenset[str] = frozenset(
    key for key, row in FAMILIES.items() if row.stack is not None
)
"""The families (``families.family``) the function is built and checked for: those with a decoder
stack in ``families.FAMILIES``, the class whose forward was read. It uses the attention mask only
to build the layers' mask and passes the position ids and its other keyword arguments to every
attention call (transformers 5.15.1 ``modeling_llama.py:367-411``, ``modeling_mistral.py:340-385``,
``modeling_qwen2.py:342-396``, ``modeling_qwen3.py:367-421``), and a checkpointed decoder layer
keeps those keyword arguments for its recomputation (``modeling_layers.py:79-114``). Each declares
SDPA attention (``_supports_sdpa = True``: ``modeling_llama.py:335``, ``modeling_mistral.py:251``,
``modeling_qwen2.py:309``, ``modeling_qwen3.py:334``), so a call the function leaves to
transformers' SDPA function computes what the model computes under transformers' default.
transformers runs none of its support checks for a registered name (``modeling_utils.py:1946-1963``),
so a model of another family loaded with this function would silently lose whatever its attention
passes that SDPA does not take. The actuator engine reads this set before it loads a model and
loads the function for these families only; :func:`install` refuses a model of another family
loaded with it."""

_MASKED_INSTEAD = "; packed rows run transformers' SDPA attention with its block-diagonal mask"
"""What a reason in ``varlen_why_not`` from :func:`_kernel_problem` or :func:`_entry` ends with."""

SINK_MODEL_TYPES: frozenset[str] = frozenset({"gpt_oss"})
"""Families whose attention adds a learned sink per head and alternates full causal and sliding
window layers (gpt-oss, transformers 5.15.1 ``models/gpt_oss/modeling_gpt_oss.py:249-336``). These
keep transformers' own load-time ``attn_implementation`` (never :data:`NAME`) and are not offered
padding-free batching, while :func:`install` accelerates their training attention with compiled
``flex_attention`` and exact sink scaling (``sigmoid(lse - sink)``), as Unsloth does
(``unsloth_zoo/flex_attention/attention_sink.py:165-260``, ``unsloth/models/gpt_oss.py:3458-3830``)."""

_COUNTS = {"varlen": 0, "causal": 0, "masked": 0}
_HOOKED: weakref.WeakSet = weakref.WeakSet()

_SINK_FLEX: Any = None
_SINK_MASK_BUILDER: Any = None
_SLIDING_MODS: dict[int, Any] = {}
_SINK_BLOCK_MASKS: dict[tuple[Any, ...], Any] = {}
_SINK_PROBED: dict[tuple[Any, ...], str | None] = {}

_HOST_POSITIONS = "_actuator_host_positions"
"""The attribute a batch's position ids carry on the device: the CPU tensor they were copied from
(:func:`_carry_host_positions`)."""

_HOST_RIGHT_PADDED = "_actuator_host_right_padded"
"""The attribute a moved 2-D integer/bool ``attention_mask`` carries on the device: a
``(right_padded, version)`` tuple where ``right_padded`` is ``True`` when the CPU mask was strictly
right-padded (no real token follows a padding token) and ``version`` is ``mask._version`` when
stamped, avoiding a device-to-host ``.any()`` synchronization while catching in-place mutations."""


def register() -> str:
    """Register :func:`attention_forward` in transformers' ``AttentionInterface`` and transformers'
    ``sdpa_mask`` in its ``AttentionMaskInterface``, both under :data:`NAME`, and return the name to
    load the model with as ``attn_implementation``. Each call writes the same two entries into the
    process-wide registries, so calling it again changes nothing."""
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    from transformers.modeling_utils import AttentionInterface

    AttentionInterface.register(NAME, attention_forward)
    AttentionMaskInterface.register(NAME, sdpa_mask)
    return NAME


def sdpa_unavailable() -> str | None:
    """Why Actuator's SDPA-backed fast attention cannot run on this machine, or ``None``.

    Unlike :func:`unavailable` (which checks for Ampere+ FlashAttention varlen kernels), this
    permits Turing (compute capability 7.5) GPUs so right-padded causal mask elision and PyTorch
    ``sdpa`` (mem-efficient/math) run cleanly on consumer GPUs without hard errors."""
    import torch

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    return None


def config_problem(config: Any) -> str | None:
    """Trait-based check of whether ``config``'s decoder layers all use uniform full causal SDPA
    attention (no hybrid linear/sliding layers, no learned softmax sinks), or the reason why not."""
    key = family(config)
    aside = ASIDE.get(key, {}).get("stack")
    if aside is not None:
        return f"this model is of the family {key!r}, and {aside}"
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    layer_types = getattr(text, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and any(t != "full_attention" for t in layer_types):
        non_full = sorted({str(t) for t in layer_types if t != "full_attention"})
        return (
            f"this model uses non-full attention layers ({', '.join(non_full)}), which Actuator's "
            f"attention route leaves to transformers' own attention"
        )
    if getattr(text, "num_attention_heads", None) is None:
        return f"this {key!r} config declares no num_attention_heads"
    return None


def unavailable() -> str | None:
    """Why torch's variable-length FlashAttention kernel cannot run here, or ``None``.

    When compute capability is below 8.0 (e.g. Turing / compute capability 7.5), returns a plain
    reason so :func:`install` cleanly falls back to PyTorch ``sdpa`` (mem-efficient/math) without
    failing."""
    import torch

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    try:
        import torch.nn.attention.varlen  # noqa: F401
    except ImportError:
        return (
            f"torch {torch.__version__} has no variable-length attention "
            f"(torch.nn.attention.varlen); falling back to PyTorch sdpa"
        )
    if not torch.backends.cuda.is_flash_attention_available():
        return (
            "this torch build has no FlashAttention for packed rows; falling back to PyTorch sdpa"
        )
    oldest = min(torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count()))
    if oldest < (8, 0):
        return (
            f"torch's variable-length FlashAttention needs compute capability 8.0 or newer, "
            f"and this GPU is {oldest[0]}.{oldest[1]}; falling back to PyTorch sdpa "
            f"(mem-efficient/math)"
        )
    return None


def counts() -> dict[str, int]:
    """How many attention calls took each route since the process started, on every model
    :func:`install` hooked (its report ``active: true``): ``varlen`` (torch's variable-length
    kernel over packed rows), ``causal`` (transformers' SDPA function given no mask, so the kernel
    applies causality itself: unpadded and right-padded batches) and ``masked`` (transformers' SDPA
    function given the mask transformers built, which for packed rows of a model or run the kernel
    does not take is its block-diagonal mask). One unit is one call of one decoder layer's
    attention: one per layer per forward, and one more per checkpointed layer's recomputation.

    Calls inside a ``torch.compile`` region count too, and no count is read in traced code, so
    none adds a guard, a recompilation or a graph break to a compiled layer: every call is counted
    by :func:`_count_call`, which runs before the layer's forward and so outside the region, as
    Unsloth counts its packed blocks where it routes them (``attention_dispatch.py:1638-1641``)."""
    return dict(_COUNTS)


def install(model: Any, args: Any) -> dict[str, Any]:
    """Put the per-forward hook on ``model``'s decoder stack and the counting hook
    (:func:`_count_call`) on each of its decoder layers, and report it. ``model`` is the trainer's
    model: the PEFT model once TRL has applied the adapter, or the transformers model of a
    full-weight run. ``args`` is the trainer's ``TrainingArguments``, read for the run's mixed
    precision. The report adds ``varlen_why_not``: why packed rows cannot take the variable-length
    kernel on this model and run, :func:`unavailable`'s reason for the machine, else
    :func:`_kernel_problem`'s for the model, else :func:`_entry`'s for the run's dtype or torch's
    operator (they then keep transformers' block-diagonal mask); ``None`` where they take it.

    The model's family is its text decoder's model type (``families.family``), and every field of
    its configuration read about the decoder is read from ``get_text_config()``. A model of a
    family outside :data:`MODEL_TYPES` reports ``active: false``, with its family's clause where
    the table holds one (``families.ASIDE``): it was loaded with transformers' own attention and
    keeps it. A model of these families that the routes do not cover (a sliding window, a decoder
    stack of another class) reports ``active: false``, and every one of its attention calls runs
    transformers' SDPA attention, uncounted. Raises :class:`ActuatorDefect` for a model of these
    families not loaded with :data:`NAME`, or one of another family loaded with it: the actuator
    engine loads neither. Installing twice adds no second hook."""
    language_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = language_model.config
    key = family(config)
    loaded_with = getattr(config, "_attn_implementation", None)
    if key in SINK_MODEL_TYPES and loaded_with != NAME:
        return _install_sink(language_model, args)
    problem = config_problem(config)
    if problem is not None and loaded_with != NAME:
        return _inactive(
            f"{problem}; the model keeps the attention transformers chose for it ({loaded_with!r})"
        )
    if loaded_with != NAME or problem is not None:
        raise ActuatorDefect(
            f"Actuator's attention hook was asked onto a model of the family {key!r} loaded with "
            f"attn_implementation {loaded_with!r} ({problem or 'mismatch'}); load eligible models "
            f"with {NAME!r} from register()"
        )
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    window = getattr(text_config, "sliding_window", None)
    if window is not None:
        return _inactive(
            f"this model attends through a sliding window of {window} tokens, which the attention "
            f"routes do not cover; every attention call runs transformers' own SDPA attention"
        )
    stack = getattr(language_model, "base_model", None)
    layers = getattr(stack, "layers", None)
    if stack is None or not layers or len(layers) == 0:
        return _inactive(
            f"the model's decoder stack ({type(stack).__name__}) exposes no layers list; "
            f"every attention call runs transformers' own SDPA attention"
        )
    if not getattr(language_model, "_supports_sdpa", True):
        return _inactive(
            f"{type(language_model).__name__} does not declare SDPA support; keeping transformers' "
            f"own attention"
        )
    attend = None
    varlen_why_not = unavailable() or _kernel_problem(stack)
    if varlen_why_not is None:
        attend, varlen_why_not = _entry(language_model, args)
    if attend is not None or stack not in _HOOKED:
        _carry_host_positions()
    if stack not in _HOOKED:
        stack.register_forward_pre_hook(partial(_plan, attend=attend), with_kwargs=True)
        for layer in layers:
            layer.register_forward_pre_hook(_count_call, with_kwargs=True)
        _HOOKED.add(stack)
    return {
        "active": True,
        "modules": len(layers),
        "why_not": None,
        "varlen_why_not": varlen_why_not,
    }


def _inactive(why_not: str) -> dict[str, Any]:
    return {"active": False, "modules": 0, "why_not": why_not, "varlen_why_not": None}


def _kernel_problem(stack: Any) -> str | None:
    """Why torch's variable-length kernel cannot take this model's attention, or ``None``: the
    head size, the attention dropout and torch's own check in the module docstring's list, read
    from the first decoder layer's attention module, whose head size and dropout every layer
    shares (transformers 5.15.1 ``modeling_qwen2.py:184-187``, ``modeling_llama.py:224-227``,
    ``modeling_mistral.py:129-132``, ``modeling_qwen3.py:219-222``), and from the model's head
    counts. Each layer passes ``dropout=0.0 if not self.training else self.attention_dropout`` to
    the attention function (``modeling_qwen2.py:226``, ``modeling_llama.py:274``,
    ``modeling_mistral.py:170``, ``modeling_qwen3.py:272``), so in training the dropout is the
    module's. torch's check is asked of probe tensors that need a gradient, as a training call's
    do, on the current CUDA device; it runs no kernel."""
    import torch
    from torch.backends.cuda import SDPAParams, can_use_flash_attention

    attention = stack.layers[0].self_attn
    size = attention.head_dim
    heads, shared = stack.config.num_attention_heads, stack.config.num_key_value_heads
    if size % 8 or size > 256:
        problem = (
            f"the model's attention heads are {size} wide, and torch's variable-length kernel "
            f"takes a head size that is a multiple of 8, at most 256"
        )
    elif attention.attention_dropout:
        problem = (
            f"the model trains with attention dropout {attention.attention_dropout}, and packed "
            f"rows enter torch's variable-length kernel with none"
        )
    else:
        probe = partial(torch.empty, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        with torch.enable_grad():
            params = SDPAParams(
                probe(1, heads, 8, size),
                probe(1, shared, 8, size),
                probe(1, shared, 8, size),
                None,
                0.0,
                True,
                heads != shared,
            )
            if can_use_flash_attention(params):
                return None
        problem = (
            f"torch's own check for its FlashAttention kernel (can_use_flash_attention) does not "
            f"take {heads} query heads and {shared} key-value heads {size} wide on this GPU"
        )
    return problem + _MASKED_INSTEAD


def _entry(language_model: Any, args: Any) -> tuple[Any, str | None]:
    """:func:`_attend` bound to torch's operator and to the dtype this run computes the attention
    in, with ``None``; or ``None`` with why packed rows cannot take the kernel on this run. The
    dtype is autocast's where the run trains under autocast (:data:`_AUTOCAST`), else the model's
    own (its first floating-point parameter's, transformers 5.15.1 ``modeling_utils.py:912-917``),
    the dtype the projections and the rotary tables then compute in (``modeling_qwen2.py:102``,
    ``:206-208``). The operator is torch 2.13's only where
    it declares :data:`_OPERATOR_SIGNATURE`: torch turns a missing operator or overload into
    ``AttributeError`` so that ``getattr`` with a default answers (torch 2.13.0
    ``_ops.py:1389-1400``, ``:1234-1260``), and the declared signature is read, not run."""
    import torch

    autocast = _AUTOCAST.get(args.mixed_precision)
    dtype = getattr(torch, autocast) if autocast is not None else language_model.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        return None, (
            f"this run computes in {str(dtype).removeprefix('torch.')} with no autocast (mixed "
            f"precision {args.mixed_precision!r}), and torch's variable-length kernel takes "
            f"float16 and bfloat16 only{_MASKED_INSTEAD}"
        )
    operator = getattr(getattr(torch.ops.aten, "_flash_attention_forward", None), "default", None)
    if operator is None:
        return None, (
            f"torch {torch.__version__} has no aten::_flash_attention_forward, the operator the "
            f"variable-length kernel is entered through{_MASKED_INSTEAD}"
        )
    if str(operator._schema) != _OPERATOR_SIGNATURE:
        return None, (
            f"aten::_flash_attention_forward, the operator the variable-length kernel is entered "
            f"through, does not declare in torch {torch.__version__} the signature it has in "
            f"torch 2.13, the one it is called with here{_MASKED_INSTEAD}"
        )
    return partial(_attend, operator=operator, dtype=dtype), None


def _plan(stack: Any, args: tuple, kwargs: dict[str, Any], *, attend: Any) -> Any:
    """The decoder stack's forward pre-hook: put this forward on the packed-rows or the causal
    route (the module docstring's first two cases) by returning changed keyword arguments, or leave
    it to transformers by returning ``None``. ``attend`` is the entry :func:`install` bound, or
    ``None`` where packed rows cannot take the kernel. Callers pass the stack's inputs by keyword
    (``Qwen2ForCausalLM.forward``; TRL's chunked SFT loss, ``sft_trainer.py:314-316``, and chunked
    DPO log-probabilities, ``dpo_trainer.py:1239``), so a positional call is left alone."""
    import torch

    if args:
        return None
    if kwargs.get("past_key_values") is not None or kwargs.get("use_cache") is not False:
        return None
    if kwargs.get("is_causal") is False or getattr(stack.config, "is_causal", None) is False:
        return None
    tokens = kwargs.get("input_ids")
    if tokens is None:
        tokens = kwargs.get("inputs_embeds")
    if tokens is None or tokens.dim() < 2:
        return None
    rows, length = tokens.shape[0], tokens.shape[1]
    mask = kwargs.get("attention_mask")
    positions = kwargs.get("position_ids")
    packed = None
    if not stack.training:
        # In eval/no-grad teacher-forced NLL scoring (use_cache=False, no KV cache), a strictly
        # right-padded 2-D mask is mathematically identical to unmasked causal attention for every
        # real token (no real token can attend past itself to trailing right-padding), so routing
        # it to FlashAttention causal avoids building a 4-D boolean mask. Left-padded generation
        # always fails both use_cache=False and the right-padding check below.
        if mask is None or positions is not None:
            return None
    if mask is None and positions is not None:
        if attend is None or rows != 1 or tokens.device.type != "cuda":
            return None
        if tuple(positions.shape) != (1, length):
            return None
        packed = _packed_lengths(positions, length, tokens.device)
        if packed is None:
            return None
    elif mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.dim() != 2 or mask.is_floating_point():
            return None
        if tuple(mask.shape) != (rows, length):
            return None
        stamped = getattr(mask, _HOST_RIGHT_PADDED, None)
        right_padded: bool | None = None
        if isinstance(stamped, tuple) and len(stamped) == 2:
            flag, ver = stamped
            if getattr(mask, "_version", None) == ver:
                right_padded = flag
        if right_padded is False:
            return None
        if right_padded is None:
            real = mask.bool()
            if bool((real[:, 1:] & ~real[:, :-1]).any()):
                return None
    routed = dict(kwargs)
    routed["attention_mask"] = torch.ones((rows, length), dtype=torch.bool, device=tokens.device)
    if isinstance(packed, tuple):
        cumulative, longest = packed
        # The longest length as an empty tensor's size, at least 2: torch specializes a size of 0
        # or 1, and a bound above the longest is exact for the kernel, which sizes its grid by it
        # (Unsloth's carrier, ``attention_dispatch.py:1631-1636``).
        carrier = torch.empty(max(longest, 2), dtype=torch.uint8, device=tokens.device)
        torch._dynamo.maybe_mark_dynamic(cumulative, 0)
        torch._dynamo.maybe_mark_dynamic(carrier, 0)
        routed[PACKED_ROWS_KWARG] = (attend, cumulative, carrier)
    return args, routed


def _packed_lengths(positions: Any, length: int, device: Any) -> Any:
    """``(cumulative lengths, int32 on device; longest length)`` for one row of packed examples;
    ``False`` when the row holds one example (the causal route is then exact); ``None`` when the
    position ids are not packed examples. Packed examples start at 0 and, from one token to the
    next, either rise by 1 or restart at 0; under that rule the examples are exactly the runs
    transformers' own packing detection finds (a new example wherever the position does not rise
    by 1, ``masking_utils.py:749-751``), so the kernel and transformers' mask agree on every
    example.

    The position ids are read where they already are on the host, the CPU tensor accelerate copied
    them from (:func:`_carry_host_positions`), and copied back from the device only for a batch
    that did not come through accelerate's data loader. The lengths go to the device from pinned
    memory without blocking. Either blocking copy, to the host or from it, waits until the device
    has run every kernel queued before it; so neither is made, and the host goes on queueing the
    micro-batch's work while the device is still on the last one's."""
    import torch

    host = getattr(positions, _HOST_POSITIONS, None)
    if host is None or tuple(host.shape) != tuple(positions.shape):
        host = positions.to("cpu")
    host = host.reshape(-1)
    if int(host[0]) != 0:
        return None
    later = host[1:]
    if not bool(((later - host[:-1] == 1) | (later == 0)).all()):
        return None
    starts = torch.nonzero(host == 0).flatten()
    if starts.numel() == 1:
        return False
    bounds = torch.cat((starts, torch.tensor([length]))).to(torch.int32)
    longest = int((bounds[1:] - bounds[:-1]).max())
    if device.type == "cuda":
        bounds = bounds.pin_memory()
    return bounds.to(device, non_blocking=True), longest


def _carry_host_positions() -> None:
    """Have accelerate's move of each training batch to the device keep the position ids readable
    on the host, so :func:`_packed_lengths` copies nothing back from the device.

    accelerate's prepared data loader moves each batch with ``send_to_device`` (accelerate 1.15.0
    ``data_loader.py:596``, ``:894``), the name this wraps in that module. The wrapper takes the
    batch's ``position_ids`` while they are still a CPU tensor and gives the tensor the move put on
    the device an attribute (:data:`_HOST_POSITIONS`) holding that CPU tensor: the values it was
    copied from, never written again. The batch, its move and what the move returns are otherwise
    unchanged, and a batch without CPU position ids passes as it is. It is the way Unsloth keeps a
    packed row's lengths on the host (Unsloth at commit ``ff50be5``, version 2026.11.7:
    ``unsloth/utils/packing.py:309-325`` wraps the same name, and ``:288-306`` reads the lengths of
    the batch it was given, after the move, and hangs them on the moved tensor), with one
    difference: this wrapper takes the position ids before the move, so a ``BatchEncoding``, which
    the move changes in place, carries them too, where Unsloth's test that the moved tensor is not
    the one it was given (``:297``) carries nothing for it. Installed once per process, by the
    first :func:`install` whose model and run take the kernel."""
    import accelerate.data_loader as loader
    import torch

    original = loader.send_to_device
    if getattr(original, "_actuator_carries_positions", False):
        return

    @functools.wraps(original)
    def send_to_device(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        # Taken before the move: a BatchEncoding moves its own tensors in place.
        host_pos = tensor.get("position_ids") if isinstance(tensor, Mapping) else None
        host_mask = tensor.get("attention_mask") if isinstance(tensor, Mapping) else None
        right_padded: bool | None = None
        if (
            isinstance(host_mask, torch.Tensor)
            and host_mask.device.type == "cpu"
            and host_mask.dim() == 2
            and not host_mask.is_floating_point()
        ):
            real = host_mask.bool()
            right_padded = not bool((real[:, 1:] & ~real[:, :-1]).any())
        moved = original(tensor, *args, **kwargs)
        if isinstance(moved, Mapping):
            if isinstance(host_pos, torch.Tensor) and host_pos.device.type == "cpu":
                after_pos = moved.get("position_ids")
                if isinstance(after_pos, torch.Tensor) and after_pos.device.type != "cpu":
                    setattr(after_pos, _HOST_POSITIONS, host_pos)
            if right_padded is not None:
                after_mask = moved.get("attention_mask")
                if (
                    isinstance(after_mask, torch.Tensor)
                    and after_mask.device.type != "cpu"
                    and not after_mask.is_floating_point()
                ):
                    setattr(after_mask, _HOST_RIGHT_PADDED, (right_padded, after_mask._version))
        return moved

    send_to_device._actuator_carries_positions = True  # type: ignore[attr-defined]
    loader.send_to_device = send_to_device


def attention_forward(
    module: Any, query: Any, key: Any, value: Any, attention_mask: Any, **kwargs: Any
) -> tuple[Any, None]:
    """The registered attention function. ``query`` is ``(batch, heads, tokens, head size)``,
    ``key`` and ``value`` ``(batch, key-value heads, tokens, head size)``; it returns the output as
    ``(batch, tokens, heads, head size)`` and no attention weights, as transformers' SDPA function
    does (``integrations/sdpa_attention.py:154-166``). With packed lengths it runs the entry the
    hook passed (:func:`_attend`), with the longest length read as the carrier's size; otherwise
    transformers' ``sdpa_attention_forward`` with the mask it was given. :func:`_count_call` has
    counted either call."""
    packed = kwargs.pop(PACKED_ROWS_KWARG, None)
    if packed is not None:
        attend, cumulative, carrier = packed
        return attend(query, key, value, cumulative, carrier.shape[0], kwargs.get("scaling")), None
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def _attend(
    query: Any,
    key: Any,
    value: Any,
    cumulative: Any,
    longest: int,
    scale: Any,
    *,
    operator: Any,
    dtype: Any,
) -> Any:
    """Causal attention over one row of packed examples in torch's variable-length kernel, through
    ``operator`` (``aten::_flash_attention_forward``), in ``dtype``, the dtype the run computes the
    attention in (:func:`_entry`). :func:`install` has checked what the kernel takes, and
    :func:`_plan` has made the call one row with no cache.

    A tensor that arrives in another dtype is cast to ``dtype``, as autocast casts each input of
    ``scaled_dot_product_attention`` whose dtype differs from its own, so the computation is the one
    transformers' attention makes on the masked route. The layout: ``(1, heads, tokens, head size)``
    becomes ``(tokens, heads, head size)``, tokens in row order, which is the order the cumulative
    lengths index; the head size is the innermost dimension of every layer's query, key and value
    (a ``view`` of the projection's output, ``modeling_qwen2.py:204-208``), which the rotary
    embedding and the cast keep, as the kernel requires (torch 2.13.0
    ``include/ATen/native/transformers/sdp_utils_cpp.h:511-553``). The output comes back as
    ``(tokens, heads, head size)`` (``nn/attention/varlen.py:199-203``, ``:246``) and is returned
    as ``(1, tokens, heads, head size)``, the layout transformers' SDPA function returns
    (``integrations/sdpa_attention.py:164``). Key and value keep their own head count: the kernel
    takes grouped heads as they are (``varlen.py:213-217``; torch 2.13.0
    ``include/ATen/native/transformers/cuda/flash_attn/flash_api.h:28-30``), so nothing is
    repeated.

    The call passes what the custom operator passes the ATen operator for ``window_size=(-1, 0)``:
    dropout 0, causal, the window ``(-1, 0)`` and no debug mask, cache lengths, block table or
    split count (``varlen.py:110-127``, ``:307``). ``scale`` is the ``scaling`` the attention module
    passes, its head size to the power -0.5, the value transformers' SDPA function gives SDPA
    (``modeling_qwen2.py:186``, ``:227``; ``sdpa_attention.py:160``). The backward is torch's
    derivative of the operator: its ``_flash_attention_backward`` with the forward's output,
    log-sum-exp, cumulative and longest lengths, dropout, causality, scale and window (the torch
    2.13.0 wheel's ``torchgen/packaged/autograd/derivatives.yaml:2931-2933``), the call the custom
    operator's backward makes with the same values (``varlen.py:554-572``) but two: the
    random-number state and the ``unused`` tensor are the forward's own, where the custom operator
    passes zeros and an empty tensor, which it can because dropout is 0 (``varlen.py:129-131``,
    ``:526``)."""
    if query.dtype != dtype:
        query = query.to(dtype)
    if key.dtype != dtype:
        key = key.to(dtype)
    if value.dtype != dtype:
        value = value.to(dtype)
    tokens = query.shape[2]
    output = operator(
        query.transpose(1, 2).reshape(tokens, query.shape[1], query.shape[3]),
        key.transpose(1, 2).reshape(tokens, key.shape[1], key.shape[3]),
        value.transpose(1, 2).reshape(tokens, value.shape[1], value.shape[3]),
        cumulative,
        cumulative,
        longest,
        longest,
        0.0,
        True,
        return_debug_mask=False,
        scale=scale,
        window_size_left=-1,
        window_size_right=0,
        seqused_k=None,
        block_table=None,
        num_splits=None,
    )[0]
    return output.unsqueeze(0)


def _count_call(layer: Any, args: tuple, kwargs: dict[str, Any]) -> None:
    """Each decoder layer's forward pre-hook: count a call that carries packed lengths
    (:data:`PACKED_ROWS_KWARG`) as ``varlen``, and any other as ``causal`` or ``masked`` by the
    attention mask the stack passes the layer by keyword (the stack
    forwards :data:`MODEL_TYPES` cites), which the layer and its attention module hand the attention
    function unchanged (transformers 5.15.1 ``modeling_llama.py:308-316``, ``:268-276``;
    ``modeling_mistral.py:224-232``, ``:164-172``; ``modeling_qwen2.py:282-290``, ``:220-230``;
    ``modeling_qwen3.py:307-315``, ``:266-274``). torch runs a module's forward pre-hooks before its
    forward (torch 2.13.0 ``nn/modules/module.py:1805-1832``), so this runs on the host before any
    compiled region the layer's forward enters, and again for a checkpointed layer's
    recomputation, which calls the layer through the same path (``modeling_layers.py:113``). On
    the attention module the hook would run inside the region, where the count would be traced
    and become a guard that fails on every call."""
    if PACKED_ROWS_KWARG in kwargs:
        _COUNTS["varlen"] += 1
    else:
        _COUNTS["causal" if kwargs.get("attention_mask") is None else "masked"] += 1


def _causal_mask(batch_idx: Any, head_idx: Any, q_idx: Any, kv_idx: Any) -> Any:
    return q_idx >= kv_idx


def _sliding_mask_mod(window: int) -> Any:
    """Stateless sliding-window causal mask matching transformers' ``sliding_window_overlay``
    (``masking_utils.py:98-99``: ``kv_idx > q_idx - window``) and causal mask."""
    cached = _SLIDING_MODS.get(window)
    if cached is None:

        def sliding_window_causal(batch_idx: Any, head_idx: Any, q_idx: Any, kv_idx: Any) -> Any:
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window)

        sliding_window_causal.__name__ = f"sliding_window_causal_{window}"
        _SLIDING_MODS[window] = cached = sliding_window_causal
    return cached


def _sink_flex() -> tuple[Any, Any]:
    """Compiled dynamic ``flex_attention`` and ``create_block_mask``, built once per process."""
    global _SINK_FLEX, _SINK_MASK_BUILDER
    if _SINK_FLEX is None:
        import torch
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        _SINK_FLEX = torch.compile(flex_attention, dynamic=True)
        _SINK_MASK_BUILDER = torch.compile(create_block_mask, dynamic=True)
    return _SINK_FLEX, _SINK_MASK_BUILDER


def _sink_kernel_options(device: Any) -> dict[str, Any]:
    """VRAM-tiered ``flex_attention`` tile options plus ``FORCE_USE_FLEX_ATTENTION`` so short
    queries under 128 tokens stay on the forward/backward flex kernel rather than switching to
    ``flex_decoding`` during checkpoint replay (``flex_attention/utils.py:42-73``)."""
    import torch

    index = device.index if device.index is not None else torch.cuda.current_device()
    vram_gib = torch.cuda.get_device_properties(index).total_memory / (1024**3)
    options: dict[str, Any] = {"FORCE_USE_FLEX_ATTENTION": True}
    if vram_gib <= 16:
        sizes = (32, 32, 32, 32, 32, 32)
    elif vram_gib <= 24:
        sizes = (64, 64, 32, 64, 64, 32)
    else:
        return options
    keys = [f"BLOCK_{axis}{suffix}" for suffix in ("", "1", "2") for axis in ("M", "N")]
    options.update(dict(zip(keys, sizes, strict=True)))
    return options


def _sink_block_mask(window: int | None, length: int, device: Any) -> Any:
    """Broadcast ``(B=None, H=None)`` ``BlockMask`` for one length, shared across all layers and
    checkpoint replays of the forward and freed when the sequence length changes
    (``flex_attention/utils.py:163-182``)."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (window, length, dev, torch.is_inference_mode_enabled())
    cached = _SINK_BLOCK_MASKS.get(key)
    if cached is None:
        for old in [k for k in _SINK_BLOCK_MASKS if k[1:] != key[1:]]:
            del _SINK_BLOCK_MASKS[old]
        _, build_mask = _sink_flex()
        mask_mod = _sliding_mask_mod(window) if window else _causal_mask
        cached = build_mask(mask_mod, None, None, length, length, device=dev)
        _SINK_BLOCK_MASKS[key] = cached
    return cached


def _probe_sink(
    stack: Any, dtype: Any, flex: Any, kernel_options: dict[str, Any]
) -> str | None:
    """Verify compiled ``flex_attention`` with sink scaling against ``eager_attention_forward``
    (forward output and query, key, value and sink gradients) for full causal and sliding window
    layers, at both long and sub-128 lengths, once per ``(device, dtype, heads, head_dim, window)``."""
    from types import SimpleNamespace

    import torch
    from torch.nn.attention.flex_attention import AuxRequest
    from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

    first = stack.layers[0].self_attn
    dev = first.sinks.device
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    heads = stack.config.num_attention_heads
    shared = stack.config.num_key_value_heads
    head_dim = first.head_dim
    window = getattr(stack.config, "sliding_window", None)
    key = (index, dtype, heads, shared, head_dim, window)
    if key in _SINK_PROBED:
        return _SINK_PROBED[key]
    problem: str | None = None
    try:
        aux_req = AuxRequest(lse=True)
        scale = first.scaling
        enable_gqa = first.num_key_value_groups != 1
        gen = torch.Generator(device=dev).manual_seed(0)
        long_len = max(160, (window or 0) + 32)
        cases = [(None, long_len), (None, 32)]
        if window:
            cases.append((window, long_len))
        with torch.autocast("cuda", enabled=False), torch.enable_grad():
            for win, length in cases:
                q0 = torch.randn(1, heads, length, head_dim, generator=gen, device=dev).to(dtype)
                k0 = torch.randn(1, shared, length, head_dim, generator=gen, device=dev).to(dtype)
                v0 = torch.randn(1, shared, length, head_dim, generator=gen, device=dev).to(dtype)
                s0 = torch.randn(heads, generator=gen, device=dev).to(dtype)
                up = torch.randn(1, length, heads, head_dim, generator=gen, device=dev).to(dtype)

                q1, k1, v1, s1 = (t.clone().requires_grad_(True) for t in (q0, k0, v0, s0))
                bmask = _sink_block_mask(win, length, dev)
                out1, aux = flex(
                    q1,
                    k1,
                    v1,
                    block_mask=bmask,
                    score_mod=None,
                    enable_gqa=enable_gqa,
                    scale=scale,
                    kernel_options=kernel_options,
                    return_aux=aux_req,
                )
                sink_scale = torch.sigmoid(aux.lse - s1.unsqueeze(1))
                out1 = (out1 * sink_scale.unsqueeze(-1).to(out1.dtype)).transpose(1, 2).contiguous()
                grads1 = torch.autograd.grad(out1, (q1, k1, v1, s1), up)

                q2, k2, v2, s2 = (t.clone().requires_grad_(True) for t in (q0, k0, v0, s0))
                pos = torch.arange(length, device=dev)
                allowed = pos[:, None] >= pos[None, :]
                if win:
                    allowed = allowed & ((pos[:, None] - pos[None, :]) < win)
                dense = torch.where(allowed, 0.0, float("-inf")).to(dtype)[None, None]
                mod = SimpleNamespace(
                    num_key_value_groups=heads // shared, sinks=s2, training=True
                )
                out2, _ = eager_attention_forward(
                    mod, q2, k2, v2, dense, scaling=scale, dropout=0.0
                )
                grads2 = torch.autograd.grad(out2, (q2, k2, v2, s2), up)

                for name, got, ref in (
                    ("out", out1, out2),
                    ("dq", grads1[0], grads2[0]),
                    ("dk", grads1[1], grads2[1]),
                    ("dv", grads1[2], grads2[2]),
                    ("dsinks", grads1[3], grads2[3]),
                ):
                    if not torch.allclose(got.float(), ref.float(), rtol=5e-2, atol=5e-2):
                        diff = (got.float() - ref.float()).abs().max().item()
                        problem = (
                            f"flex_attention sink probe ({win}, {length}) {name} differed by "
                            f"{diff:.4g}"
                        )
                        break
                if problem is not None:
                    break
    except Exception as exc:  # noqa: BLE001 - fall back to transformers' eager attention
        lines = str(exc).strip().splitlines()
        detail = f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__
        problem = f"flex_attention sink probe failed ({detail})"
    _SINK_PROBED[key] = problem
    return problem


def _plan_sink(stack: Any, args: tuple, kwargs: dict[str, Any], *, window: int | None) -> Any:
    """Decoder stack pre-hook for sink models: pass a mapping of broadcast ``BlockMask`` objects
    so ``GptOssModel.forward`` skips dense 4D mask materialization (``modeling_gpt_oss.py:466``)
    for unpadded and right-padded training batches with no cache."""
    import torch

    if args or not stack.training:
        return None
    if kwargs.get("past_key_values") is not None:
        return None
    use_cache = kwargs.get("use_cache")
    if use_cache is None:
        use_cache = getattr(stack.config, "use_cache", False)
    if use_cache:
        return None
    if kwargs.get("is_causal") is False or getattr(stack.config, "is_causal", None) is False:
        return None
    tokens = kwargs.get("input_ids")
    if tokens is None:
        tokens = kwargs.get("inputs_embeds")
    if tokens is None or tokens.dim() < 2 or tokens.device.type != "cuda":
        return None
    rows, length = tokens.shape[0], tokens.shape[1]
    mask = kwargs.get("attention_mask")
    if mask is None:
        if kwargs.get("position_ids") is not None:
            return None
    else:
        if not isinstance(mask, torch.Tensor) or mask.dim() != 2:
            return None
        if tuple(mask.shape) != (rows, length):
            return None
        if length > 1:
            real = mask.bool()
            if bool((real[:, 1:] & ~real[:, :-1]).any()):
                return None
    full_mask = _sink_block_mask(None, length, tokens.device)
    sliding_mask = _sink_block_mask(window, length, tokens.device) if window else full_mask
    routed = dict(kwargs)
    routed["attention_mask"] = {
        "full_attention": full_mask,
        "sliding_attention": sliding_mask,
    }
    return args, routed


def _count_sink_call(layer: Any, args: tuple, kwargs: dict[str, Any]) -> None:
    """Count each sink-model decoder layer call: ``causal`` when routed to flex attention via a
    ``BlockMask``, ``masked`` otherwise."""
    from torch.nn.attention.flex_attention import BlockMask

    _COUNTS["causal" if isinstance(kwargs.get("attention_mask"), BlockMask) else "masked"] += 1


def _make_sink_forward(flex: Any, kernel_options: dict[str, Any], dtype: Any) -> Any:
    """Build the bound ``GptOssAttention.forward`` that runs compiled ``flex_attention`` with exact
    learned-sink scaling when given a ``BlockMask`` in training and delegates to transformers' own
    forward everywhere else."""
    import torch
    from torch.nn.attention.flex_attention import AuxRequest, BlockMask
    from transformers.models.gpt_oss import modeling_gpt_oss

    aux_request = AuxRequest(lse=True)

    def _sink_attention_forward(
        self: Any,
        hidden_states: Any,
        position_embeddings: tuple[Any, Any],
        attention_mask: Any,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> tuple[Any, Any]:
        if (
            not self.training
            or past_key_values is not None
            or kwargs.get("output_attentions")
            or not isinstance(attention_mask, BlockMask)
        ):
            return type(self).forward(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values=past_key_values,
                **kwargs,
            )
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query, key = modeling_gpt_oss.apply_rotary_pos_emb(query, key, cos, sin)
        if query.dtype != dtype:
            query = query.to(dtype)
        if key.dtype != dtype:
            key = key.to(dtype)
        if value.dtype != dtype:
            value = value.to(dtype)
        attn_output, aux = flex(
            query,
            key,
            value,
            block_mask=attention_mask,
            score_mod=None,
            enable_gqa=self.num_key_value_groups != 1,
            scale=self.scaling,
            kernel_options=kernel_options,
            return_aux=aux_request,
        )
        sink_scale = torch.sigmoid(aux.lse - self.sinks.unsqueeze(1))
        attn_output = attn_output * sink_scale.unsqueeze(-1).to(attn_output.dtype)
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), None

    return _sink_attention_forward


def _install_sink(language_model: Any, args: Any) -> dict[str, Any]:
    """Install compiled ``flex_attention`` with learned sinks on a ``gpt_oss`` decoder stack."""
    import torch

    config = language_model.config
    key = family(config)
    if not torch.cuda.is_available():
        return _inactive("torch sees no CUDA device here")
    try:
        from torch.nn.attention.flex_attention import (  # noqa: F401
            AuxRequest,
            BlockMask,
            create_block_mask,
            flex_attention,
        )
    except ImportError:
        return _inactive(
            f"torch {torch.__version__} does not provide flex_attention with AuxRequest"
        )
    stack = language_model.base_model
    if type(stack).__name__ != "GptOssModel" or not getattr(stack, "layers", None):
        return _inactive(
            f"the model's decoder stack is {type(stack).__name__}, not GptOssModel"
        )
    first = stack.layers[0].self_attn
    if getattr(first, "sinks", None) is None:
        return _inactive("the model's attention layers carry no learned sinks")
    if first.sinks.device.type != "cuda":
        return _inactive("the model's attention layers are not on a CUDA device")
    dev_index = (
        first.sinks.device.index
        if first.sinks.device.index is not None
        else torch.cuda.current_device()
    )
    cap = torch.cuda.get_device_capability(dev_index)
    if cap < (8, 0):
        return _inactive(
            f"flex_attention needs a GPU of compute capability 8.0 or newer, not {cap[0]}.{cap[1]}"
        )
    if first.attention_dropout:
        return _inactive(
            f"the model trains with attention dropout {first.attention_dropout}, which sink "
            f"flex_attention leaves to transformers' eager attention"
        )
    autocast = _AUTOCAST.get(args.mixed_precision)
    dtype = getattr(torch, autocast) if autocast is not None else language_model.dtype
    if dtype not in (torch.bfloat16, torch.float16):
        return _inactive(
            f"this run computes in {str(dtype).removeprefix('torch.')} with no autocast (mixed "
            f"precision {args.mixed_precision!r}), and sink flex_attention takes float16 and "
            f"bfloat16 only"
        )
    flex, _ = _sink_flex()
    kernel_options = _sink_kernel_options(first.sinks.device)
    problem = _probe_sink(stack, dtype, flex, kernel_options)
    if problem is not None:
        return _inactive(f"{problem}; the model keeps transformers' eager attention")
    window = getattr(config.get_text_config(), "sliding_window", None)
    if stack not in _HOOKED:
        stack.register_forward_pre_hook(partial(_plan_sink, window=window), with_kwargs=True)
        sink_forward = _make_sink_forward(flex, kernel_options, dtype)
        for layer in stack.layers:
            layer.register_forward_pre_hook(_count_sink_call, with_kwargs=True)
            layer.self_attn.forward = types.MethodType(sink_forward, layer.self_attn)
        _HOOKED.add(stack)
    return {
        "active": True,
        "modules": len(stack.layers),
        "why_not": None,
        "varlen_why_not": ASIDE.get(key, {}).get("stack"),
    }
