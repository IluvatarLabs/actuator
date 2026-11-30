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
   causal window, so no token attends to another example or to a later token. The hook also hands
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
    "attention_forward",
    "counts",
    "install",
    "register",
    "unavailable",
]

NAME = "actuator"
"""The name :func:`register` gives the function in transformers' registries, and the model's
``attn_implementation``. transformers treats a name containing ``flash`` as a FlashAttention
request and one shaped ``owner/repo`` as a Hub kernel (``utils/generic.py:269-305``,
``integrations/hub_kernels.py:588-593``); this one is neither."""

PACKED_ROWS_KWARG = "actuator_packed_rows"
"""The keyword argument that carries a packed batch's ``(entry, cumulative lengths, longest
length)`` from the decoder stack's hook to every attention call, the entry being :func:`_attend`
as :func:`install` bound it. A decoder layer's keyword arguments hold it exactly when the forward
is on the packed-rows route."""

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

_COUNTS = {"varlen": 0, "causal": 0, "masked": 0}
_HOOKED: weakref.WeakSet = weakref.WeakSet()

_HOST_POSITIONS = "_actuator_host_positions"
"""The attribute a batch's position ids carry on the device: the CPU tensor they were copied from
(:func:`_carry_host_positions`)."""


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


def unavailable() -> str | None:
    """Why torch's variable-length attention, and so padding-free batching on this function, cannot
    run here, or ``None``. It reads the installed torch and the visible GPUs and loads no model.
    The kernel is torch's FlashAttention kernel (torch 2.13.0 ``nn/attention/varlen.py:109-127``),
    which needs a CUDA build of torch with FlashAttention (``backends/cuda/__init__.py:578-588``)
    and a GPU of compute capability 8.0 or newer (torch's own test of a platform that supports
    FlashAttention, ``testing/_internal/common_cuda.py:33``, ``:73-80``)."""
    import torch

    if not torch.cuda.is_available():
        return "torch sees no CUDA device here"
    try:
        import torch.nn.attention.varlen
    except ImportError:
        return (
            f"torch {torch.__version__} has no variable-length attention "
            f"(torch.nn.attention.varlen)"
        )
    if not torch.backends.cuda.is_flash_attention_available():
        return "this torch was built without FlashAttention, the kernel it needs for packed rows"
    oldest = min(torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count()))
    if oldest < (8, 0):
        return (
            f"torch's variable-length attention needs a GPU of compute capability 8.0 or newer, "
            f"and this machine has one of {oldest[0]}.{oldest[1]}"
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
    none adds a guard, a recompilation or a graph break to a compiled layer. A call without packed
    lengths is counted by :func:`_count_call`, which runs before the layer's forward and so
    outside the region. A call with packed lengths is counted by :func:`attention_forward`; such a
    call never runs compiled, since a packed batch is one row and the compiled regions run a
    one-row batch uncompiled (``compile.install``)."""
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
    if key not in MODEL_TYPES and loaded_with != NAME:
        aside = ASIDE.get(key, {}).get("stack")
        if aside is None:
            aside = (
                f"Actuator's attention function covers the families "
                f"{', '.join(sorted(MODEL_TYPES))}, not {key!r}"
            )
        return _inactive(
            f"{aside}; the model keeps the attention transformers chose for it ({loaded_with!r})"
        )
    if loaded_with != NAME or key not in MODEL_TYPES:
        raise ActuatorDefect(
            f"Actuator's attention hook was asked onto a model of the family {key!r} loaded with "
            f"attn_implementation {loaded_with!r}; the actuator engine loads the families "
            f"{', '.join(sorted(MODEL_TYPES))} with {NAME!r}, the name register() returns, and "
            f"no other family with it"
        )
    window = getattr(config.get_text_config(), "sliding_window", None)
    if window is not None:
        return _inactive(
            f"this model attends through a sliding window of {window} tokens, which the attention "
            f"routes do not cover; every attention call runs transformers' own SDPA attention"
        )
    stack = language_model.base_model
    expected = FAMILIES[key].stack
    if type(stack).__name__ != expected:
        return _inactive(
            f"the model's decoder stack is {type(stack).__name__}, not the {expected} the "
            f"attention routes were written for; every attention call runs transformers' own "
            f"SDPA attention"
        )
    attend = None
    varlen_why_not = unavailable() or _kernel_problem(stack)
    if varlen_why_not is None:
        attend, varlen_why_not = _entry(language_model, args)
    if attend is not None:
        _carry_host_positions()
    if stack not in _HOOKED:
        stack.register_forward_pre_hook(partial(_plan, attend=attend), with_kwargs=True)
        for layer in stack.layers:
            layer.register_forward_pre_hook(_count_call, with_kwargs=True)
        _HOOKED.add(stack)
    return {
        "active": True,
        "modules": len(stack.layers),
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

    if args or not stack.training:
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
    if mask is None and positions is not None:
        if attend is None or rows != 1 or tokens.device.type != "cuda":
            return None
        if tuple(positions.shape) != (1, length):
            return None
        packed = _packed_lengths(positions, length, tokens.device)
        if packed is None:
            return None
    elif mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.dim() != 2:
            return None
        if tuple(mask.shape) != (rows, length):
            return None
        real = mask.bool()
        if bool((real[:, 1:] & ~real[:, :-1]).any()):
            return None
    routed = dict(kwargs)
    routed["attention_mask"] = torch.ones((rows, length), dtype=torch.bool, device=tokens.device)
    if isinstance(packed, tuple):
        routed[PACKED_ROWS_KWARG] = (attend, *packed)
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
        host = tensor.get("position_ids") if isinstance(tensor, Mapping) else None
        moved = original(tensor, *args, **kwargs)
        if isinstance(host, torch.Tensor) and host.device.type == "cpu" and isinstance(moved, Mapping):
            after = moved.get("position_ids")
            if isinstance(after, torch.Tensor) and after.device.type != "cpu":
                setattr(after, _HOST_POSITIONS, host)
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
    hook passed (:func:`_attend`) and counts the call; otherwise transformers'
    ``sdpa_attention_forward`` with the mask it was given, a call :func:`_count_call` has
    counted."""
    packed = kwargs.pop(PACKED_ROWS_KWARG, None)
    if packed is not None:
        attend, cumulative, longest = packed
        _COUNTS["varlen"] += 1
        return attend(query, key, value, cumulative, longest, kwargs.get("scaling")), None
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
    """Each decoder layer's forward pre-hook: count a call that carries no packed lengths as
    ``causal`` or ``masked`` by the attention mask the stack passes the layer by keyword (the stack
    forwards :data:`MODEL_TYPES` cites), which the layer and its attention module hand the attention
    function unchanged (transformers 5.15.1 ``modeling_llama.py:308-316``, ``:268-276``;
    ``modeling_mistral.py:224-232``, ``:164-172``; ``modeling_qwen2.py:282-290``, ``:220-230``;
    ``modeling_qwen3.py:307-315``, ``:266-274``). torch runs a module's forward pre-hooks before its
    forward (torch 2.13.0 ``nn/modules/module.py:1805-1832``), so this runs on the host before any
    compiled region the layer's forward enters, and again for a checkpointed layer's
    recomputation, which calls the layer through the same path (``modeling_layers.py:113``). On
    the attention module the hook would run inside the region, where the count would be traced
    and become a guard that fails on every call."""
    if PACKED_ROWS_KWARG not in kwargs:
        _COUNTS["causal" if kwargs.get("attention_mask") is None else "masked"] += 1
