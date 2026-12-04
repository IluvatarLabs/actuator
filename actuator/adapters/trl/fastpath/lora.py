"""One autograd function, with its backward written out, for each LoRA group of a decoder layer.

``install(model)`` replaces, on a PEFT LoRA model, wherever the loaded class holds the classes of
the model's family (the text decoder's model type, ``families.family``):

* the forward of each MLP of the family's MLP class, ``down(act(gate(x)) * up(x))`` with an
  adapter on all three projections, where ``act`` is SiLU or the tanh approximation of GELU
  (transformers 5.15.1 ``models/qwen2/modeling_qwen2.py:46-48``; the Llama, Mistral, Qwen3 and
  Qwen3.5 MLPs compute the same with SiLU, ``models/qwen3_5/modeling_qwen3_5.py:715-717``, and the
  Gemma 4 MLP with GELU, ``models/gemma4/modeling_gemma4.py:1077-1081``), by
  :class:`FusedLoraMLPBody` and :class:`FusedLoraMLP`;
* the forward of each projection (query, key, value and output) of the family's attention class,
  with or without a bias on its base layer, by :class:`FusedLoraLinear`. A projection's map does
  not depend on what the attention does with its output (Qwen3.5's gate on the query's
  projection, Gemma 4's norms after the projections, gpt-oss's sinks), so every family's
  projections take it; a projection a layer does not have (a Gemma 4 layer that shares another's
  keys and values) is counted as not fused.

**Which classes.** A family in ``families.FAMILIES`` names its MLP and attention classes there. A
family outside it is taken by transformers' naming convention, the loaded class's module and its
name without the task suffix (``Qwen3_5ForCausalLM``: ``Qwen3_5MLP``, ``Qwen3_5Attention``), as
Axolotl attaches its LoRA kernels to any model type (:func:`_class_prefix`); where the convention
names no class the model holds, nothing is fused and the report says so. A class's name proves
nothing of its arithmetic, so every module is proved by its own checks before it is fused: an MLP
whose class's forward is the standard gated MLP's code (:func:`_standard_forward`), whose
activation is one the kernel computes, whose projections are LoRA layers without a base bias; a
projection that is a PEFT LoRA layer of the plain map. A family whose MLP is not that gated MLP
(gpt-oss, a mixture of experts) has its projections fused and each decoder layer's MLP counted as
not fused, with the clause ``families.ASIDE`` holds.

**The arithmetic.** A LoRA projection with frozen weight ``W`` (out x in), optional frozen bias
``b``, adapter ``A`` (r x in), ``B`` (out x r), scale ``s`` and, in training with dropout ``p``, a
mask ``M`` (the kept inputs times ``1 / (1 - p)``) maps rows ``x`` to

    y = x W^T + b + s ((x * M) A^T) B^T             (Hu et al., "LoRA", arXiv:2106.09685)

and for an upstream gradient ``G`` the matrix calculus gives

    dB = s G^T ((x * M) A^T),   dA = s (G B)^T (x * M),   dx = G W + (s (G B) A) * M.

Every product is associated so that its intermediate has r rows or r columns: no out x in matrix
is formed. The forward is the base product ``F.linear(x, W, b)`` and one low-rank product added
into its output by ``addmm_`` with ``alpha = s``, so the adapter's own N x out output never exists
as a tensor.

The MLP's gate and up projections read the same rows, so without dropout they share their
low-rank products, as Unsloth's LoRA MLP does (Unsloth at commit ``ff50be5``, version 2026.11.7,
which every Unsloth line cited in this module is: ``unsloth/kernels/fast_lora.py:569-571``,
``:723-733``): ``x A^T`` for both adapters is one product with their ``A`` matrices stacked, and in
the backward so are both ``dA``, the low-rank part of ``dx`` and the ``x A^T`` both ``dB`` read
(:func:`_shared_backward`). Inside a compiled region the forward computes the two apart, as
Unsloth's does. With dropout their masks differ, and each has its own products.

The MLP, with ``e = gate(x)``, ``u = up(x)``, ``f = act(e)`` computed in float32 and rounded to the
activation dtype before the product (as transformers' ``act_fn(gate) * up`` rounds it: torch's
``silu`` and ``gelu`` compute a half-precision input in float32 and round their result) and
``h = f u``, saves ``x``, ``e`` and ``u`` (and the dropout masks); ``h``, ``f`` and ``act'(e)`` are
recomputed, not saved. In eager mode the MLP runs as two autograd functions, the body (``x`` to
``h``, which saves everything the backward needs) and the down product (``h`` to the output, which
saves nothing). A gradient checkpoint recomputes a layer inside the backward to get the saved
tensors, and its non-reentrant form stops as soon as it has them all
(torch 2.13.0 ``torch/utils/checkpoint.py:1128-1131``, ``early_stop``, its default): where the
MLP is the last operation of the layer that saves, the recomputation stops at the body's last
saved tensor, and the down product, whose output the recomputation would throw away, is not
computed again. The rule is that nothing after the MLP in the layer saves a tensor, as in every
layer that returns ``residual + mlp(norm(x))``, whose addition saves none
(``modeling_qwen2.py:296-297``, ``modeling_llama.py:322-323``, ``modeling_mistral.py:238-239``,
``modeling_qwen3.py:321-322``; ``modeling_qwen3_5.py:790-791``). Where something does, as a norm
of the MLP's output saves its input (``modeling_gemma4.py:1416``, ``:1432``), the recomputation
goes on past the body and runs the down product too; so it does with early stop off, and under a
reentrant checkpoint. Inside a compiled region there is one function and no boundary to stop at;
there the engine's own checkpoint (``fastpath.checkpoint``), which runs the compiled layers, marks
its replay, and the region is compiled for the replay with the down product and the activation
product feeding it left out (:data:`_SKIP_DOWN`), as Unsloth's compiled replay leaves them out.
The body's backward computes the whole of the MLP's backward, from the MLP's
output gradient, which the down function hands it on the object the two share, after the saved
tensors have been read (a checkpointed layer's recomputation), so ``G W_down`` is not held while
the layer is recomputed. A layer that is not checkpointed, or whose last operation is another one,
computes the same numbers by the same products in the same order.
With the activation's derivative ``act'``,

    dh = G W_down + (s (G B_down) A_down) * M_down
    du = dh f
    de = dh u act'(e)

For SiLU, with ``sigma = sigmoid(e)``, ``silu(e) = e sigma`` and ``silu'(e) = sigma (1 + e (1 -
sigma))`` (Elfwing et al., arXiv:1702.03118). For the tanh approximation of GELU (Hendrycks and
Gimpel, arXiv:1606.08415; ``torch.nn.functional.gelu(..., approximate="tanh")``, which
transformers' ``GELUTanh`` calls, ``activations.py:31-51``), with ``b = sqrt(2 / pi)``,
``c = 0.044715`` and ``t = tanh(b (e + c e^3))``: ``gelu(e) = e (1 + t) / 2`` and
``gelu'(e) = (1 + t) / 2 + e (1 - t^2) b (1 + 3 c e^2) / 2``. Which activation an MLP computes is
read from its own ``act_fn`` when it is installed; any other leaves the MLP on its own forward.

On a CUDA device in eager mode, in bfloat16 or float16, one Triton kernel computes ``h`` in the
forward, and one computes ``h``, ``du`` and ``de`` in the backward, reading ``dh``, ``e`` and ``u``
and writing the three results over those same three buffers; ``e`` and ``u`` are then marked as
changed in place (``torch.autograd.graph.increment_version``), so a second backward through the
same graph raises rather than read them (a checkpointed layer recomputes them for each backward
instead). Elsewhere the same arithmetic runs as torch operations. For a family whose MLP class
``families.FAMILIES`` names, the MLP's input gradient is accumulated into the storage of its saved
input, the norm's output it is given, which no other operation reads after this backward (the
decoder layers of every such family feed that output to the MLP alone:
``modeling_qwen2.py:294-296``, the Llama, Mistral and Qwen3 layers alike;
``modeling_qwen3_5.py:788-790``; ``modeling_gemma4.py:1415-1416``). For a family taken by the
naming convention, whose decoder layer nobody read, it goes to a fresh buffer: a layer may hand
one normed input to its attention and its MLP side by side, and the attention's projections keep
that input for their own backward. A projection's input gradient always goes to a fresh buffer,
because the query, key and value projections share their input.

The adapter matrices are cast to the activation dtype for every product, so the low-rank products
run in the dtype of the base product whatever the autocast state; their gradients are returned in
each adapter's own dtype. A 4-bit base weight is decoded by ``fastpath.nf4.dequantize`` right
before each product that reads it, in the forward and again in the backward, and is not kept
(Dettmers et al., "QLoRA", arXiv:2305.14314). Dropout masks are drawn by each layer's own
``lora_dropout`` module, in the order PEFT draws them (gate, up, down; query, key, value), on a
tensor of the shape, dtype and device PEFT gives it, so in eager execution, under the same random
state, the masks are PEFT's own. Inside a compiled decoder layer they are drawn by the compiled
graph (``fastpath.compile`` says how those relate to eager execution's).

**When PEFT's forward runs instead.** ``install`` leaves a group on PEFT's forward, and counts it
by reason, when a projection is not PEFT's LoRA linear over a ``torch.nn.Linear`` or a
bitsandbytes 4-bit linear; when its forward or its base layer's forward is already replaced; when
a base layer trains; when an adapter is merged; when the layer has not exactly one active adapter;
for DoRA or any other LoRA variant; for a bias on the adapter; for a dropout module other than
``torch.nn.Dropout``; and, for the MLP, when its activation is neither SiLU nor transformers'
``GELUTanh`` on torch's own ``gelu``, a base layer carries a bias or its projections' adapters
differ. Each call also runs the replaced forward when the
adapters are disabled (a DPO reference forward) or another adapter is active, an adapter was
merged, the input's dtype differs from the active autocast dtype or from the base layer's dtype, a
base layer was made trainable, the forward gets extra arguments, or a projection is no longer a
LoRA layer that meets the conditions above (``merge_and_unload``). :func:`counts` counts every
call's choice, and the reason for each call that runs the replaced forward.

**Where no gradient is needed** (``torch.no_grad``, evaluation, generation, an input and adapters
that need none) every group runs the forward it replaced, whatever its base, but in the forward of
the engine's checkpoint (``checkpoint.forwarding``), which runs a layer with gradients off and
then again with them on in the backward: there the fused functions run, so both passes compute the
layer the same way, as Unsloth's LoRA functions do in both passes of its checkpoint. For a 4-bit base this
keeps bitsandbytes' own no-gradient path, which multiplies by the codes without decoding the whole
weight where it can (bitsandbytes 0.50.2 ``autograd/_functions.py:453-491``). For a plain base it
keeps what a model computes outside training exactly what PEFT computes, so evaluation and
generation in the training process give the numbers the saved adapter gives when PEFT loads it
anywhere else (outside autocast PEFT runs the low-rank product in the adapter's float32, this
module in the activation dtype); what the fused functions save is in the backward and the saved
activations, which such a call does not have.

Inside a ``torch.compile`` region both functions run as torch operations, out of place, for the
compiler to fuse; the Triton kernels and the write into the input's storage are for eager mode.
No branch reads a tensor's values, and nothing on the path breaks the graph: the count of each
call's choice is made by a function torch runs while tracing and keeps out of the graph
(:func:`_count_call`), so a compiled layer counts its choices once per trace. Each fused
module's forward is one shared function per group kind bound to that module, reading the adapter's
name from a string attribute, so the decoder layers of one model meet the same guards and can share
one compiled graph.
"""

from __future__ import annotations

import functools
import importlib.util
import sys
import types
from collections import Counter
from typing import Any

import torch

from actuator.adapters.trl.fastpath import checkpoint
from actuator.adapters.trl.fastpath.families import ASIDE, FAMILIES, family
from actuator.errors import ActuatorDefect

_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_HALF = (torch.bfloat16, torch.float16)
_DROPOUTS = (torch.nn.Dropout, torch.nn.Identity)
_BLOCK = 1024
_ADAPTER = "_fused_lora_adapter"
"""The attribute ``install`` sets on each fused module: the name of the adapter it fuses."""
_ACTIVATION = "_fused_lora_activation"
"""The attribute ``install`` sets on each fused MLP: the activation it computes, a key of
:data:`_LIGER_MLP`."""
_OVERWRITE = "_fused_lora_overwrite"
"""The attribute ``install`` sets on each fused MLP: whether its input gradient may take its
input's storage, true only for a family ``families.FAMILIES`` names (the module documentation)."""
_LIGER_MLP = {"silu": "swiglu", "gelu_tanh": "geglu"}
"""Each activation the fused MLP computes, and the switch of Liger's MLP kernel for it (Liger's
patches take ``swiglu`` for a SiLU MLP and ``geglu`` for a GELU one, liger-kernel 0.8.4
``transformers/monkey_patch.py:1757``, ``:1402``)."""
_TASK_SUFFIXES = (
    "ForCausalLM",
    "ForConditionalGeneration",
    "LMHeadModel",
    "ForSequenceClassification",
)
"""The task suffixes of a loaded model class's name (:func:`_class_prefix`): the causal and
image-text classes the training methods load, and the one-score head a reward model loads."""
_CODE_FIELDS = (
    "co_code",
    "co_names",
    "co_varnames",
    "co_consts",
    "co_argcount",
    "co_kwonlyargcount",
    "co_flags",
)
"""What two functions' code objects must share to compute the same thing (:func:`_standard_forward`):
their instructions, the names and constants those read, their arguments and flags; not where in a
file they were written."""
_GELU_B = 0.7978845608028654
"""``sqrt(2 / pi)``, the factor inside the tanh approximation of GELU."""
_GELU_C = 0.044715
"""The cubic coefficient inside the tanh approximation of GELU."""

_LORA_LINEAR: type | None = None
"""PEFT's LoRA linear class, set by ``install``."""
_LORA_CLASSES: tuple[type, ...] = ()
"""PEFT's LoRA linear, and its 4-bit one where bitsandbytes is loaded; set by ``install``."""
_LINEAR4BIT: type | None = None
"""bitsandbytes' 4-bit linear where bitsandbytes is loaded, else ``None``; set by ``install``."""

_kernels: tuple[Any, Any] | None = None
"""The forward and backward activation-product kernels, built on the first ``install`` that needs
them."""
_kernel_kinds: frozenset[tuple[torch.dtype, str]] = frozenset()
"""The dtypes and activations in which both kernels have run on this process's CUDA device."""

_SKIP_DOWN = False
"""Set around a compiled decoder layer's replay in the engine's checkpoint (:func:`skip_down`,
``fastpath.compile``): the fused MLP inside the region leaves out the down product and the
activation product feeding it, whose output the replay never reads (``fastpath.checkpoint``). A
module global the compiled MLP reads, so the compiler guards on it and compiles the replay apart,
as Unsloth's ``_BLOCK_SKIP_DOWN`` (Unsloth 2026.11.9 ``unsloth/kernels/fast_lora.py:539-549``,
``:675-691``)."""

_REASONS = ("no_gradient", "dtype", "other")
"""Why a call runs the forward ``install`` replaced, as :func:`counts` names it."""
_COUNTS = dict.fromkeys(
    (
        f"{mode}_{outcome}"
        for mode in ("eager", "traced")
        for outcome in ("fused", "peft", *(f"peft_{reason}" for reason in _REASONS))
    ),
    0,
)


def install(model: Any) -> dict[str, Any]:
    """Replace the forward of every eligible LoRA group of ``model`` by structural traits.

    Discovers gated MLPs generically by matching transformers' standard gated MLP bytecode
    (:func:`_standard_forward`), and discovers every other eligible PEFT ``Linear``/``Linear4bit``
    adapter across all architectures for :class:`FusedLoraLinear`. Also attaches separated dense
    expert adapters via :func:`mxfp4.install_dense`."""
    global _LORA_LINEAR, _LORA_CLASSES, _LINEAR4BIT
    get_base_model = getattr(model, "get_base_model", None)
    if get_base_model is None:
        return _inactive("The model carries no LoRA adapter, so there is no LoRA layer to fuse.")
    base = get_base_model()
    config = getattr(base, "config", None)
    key = None if config is None else family(config)
    row = FAMILIES.get(key)
    _LORA_LINEAR, _LORA_CLASSES = _lora_classes()
    _LINEAR4BIT = getattr(sys.modules.get("bitsandbytes.nn"), "Linear4bit", None)
    mlps: list[tuple[Any, str, str]] = []
    claimed: set[int] = set()
    projections: list[tuple[Any, str]] = []
    not_fused: Counter[str] = Counter()
    # Pass 1: discover standard gated MLPs structurally.
    for qualified, module in base.named_modules():
        if _standard_forward(module):
            reason, name, act = _mlp_problem(module)
            if reason is None:
                mlps.append((module, name, act))
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    child = getattr(module, attr, None)
                    if child is not None:
                        claimed.add(id(child))
            else:
                not_fused[f"mlp: {reason}"] += 1
        elif qualified.rpartition(".")[2] == "mlp":
            aside = ASIDE.get(key, {}).get("mlp") if key else None
            if aside is not None:
                not_fused[f"mlp: {aside}"] += 1
    # Pass 2: fuse every remaining PEFT LoRA Linear / Linear4bit generically.
    for qualified, module in base.named_modules():
        if id(module) in claimed or type(module) not in _LORA_CLASSES:
            continue
        reason, name = _projection_problem(module)
        if reason is None:
            projections.append((module, name))
        else:
            leaf = qualified.rpartition(".")[2] or "linear"
            not_fused[f"{leaf}: {reason}"] += 1
    from actuator.adapters.trl.fastpath import mxfp4

    experts = mxfp4.install_dense(model)
    groups = len(mlps) + len(projections) + experts + sum(not_fused.values())
    if not groups:
        return _inactive(
            f"No eligible LoRA MLP or linear layer was found in this {key!r} model."
        )
    if not mlps and not projections and not experts:
        reason, count = not_fused.most_common(1)[0]
        return _inactive(
            f"No LoRA layer meets the fused path's conditions (most often {reason}, in {count} of "
            f"{groups} groups).",
            not_fused=dict(not_fused),
        )
    activation = "not used: no MLP is fused"
    if mlps:
        kinds = {(_compute_dtype_of(mlp.gate_proj.base_layer), act) for mlp, _, act in mlps}
        activation = _prepare_kernels(kinds)
    for module, name in [(mlp, name) for mlp, name, _ in mlps] + projections:
        setattr(module, _ADAPTER, name)
    for mlp, _, act in mlps:
        setattr(mlp, _ACTIVATION, act)
        setattr(mlp, _OVERWRITE, row is not None and row.mlp is not None)
        mlp.forward = types.MethodType(_fused_mlp_forward, mlp)
    for projection, _ in projections:
        projection.forward = types.MethodType(_fused_projection_forward, projection)
    report: dict[str, Any] = {
        "active": True,
        "modules": len(mlps) + len(projections) + experts,
        "why_not": None,
        "mlp": len(mlps),
        "projections": len(projections),
        "not_fused": dict(not_fused),
        "activation": activation,
    }
    if experts:
        report["experts"] = experts
    return report


def _inactive(why_not: str, **extra: Any) -> dict[str, Any]:
    return {"active": False, "modules": 0, "why_not": why_not, **extra}


def liger_switches(model: Any) -> dict[str, bool]:
    """The switches of Liger's MLP kernels to turn off on ``model``, the trainer's model after
    :func:`install`: for each activation an MLP :func:`install` fused computes, its kernel
    (:data:`_LIGER_MLP`), which would otherwise rebind the fused forward when Liger is applied.
    Read from each fused MLP's own record of its activation."""
    return {
        _LIGER_MLP[act]: False
        for module in model.modules()
        if (act := vars(module).get(_ACTIVATION)) is not None
    }


def skip_down(value: bool) -> bool:
    """Set :data:`_SKIP_DOWN` and return what it was."""
    global _SKIP_DOWN
    previous, _SKIP_DOWN = _SKIP_DOWN, value
    return previous


def counts() -> dict[str, int]:
    """What the fused groups' forwards ran since the process started, one count per call of a
    group (an MLP, or one attention projection); a checkpointed layer's recomputation is a call.

    In eager execution, ``eager_fused`` counts the calls that ran :class:`FusedLoraMLP` or
    :class:`FusedLoraLinear`, and ``eager_peft`` the calls that ran the forward ``install``
    replaced (PEFT's LoRA forward; for an MLP, the MLP class's own over PEFT's layers). Three keys
    split ``eager_peft`` by reason and add up to it: ``eager_peft_no_gradient``, the call builds no
    graph for a backward (``torch.no_grad``, evaluation, generation, a preference method's
    reference forward); ``eager_peft_dtype``, the input's dtype is not the active autocast dtype or
    not the base layer's (a 4-bit base's compute dtype), as with a float32 checkpoint under
    bfloat16 autocast or a norm kept in float32 before the layer; ``eager_peft_other``, the forward
    got extra arguments, or with gradients on the adapter is disabled, merged or not the active
    one, or the layer no longer meets the conditions ``install`` checked.

    Inside a compiled decoder layer the choice is made when torch traces the layer, and the graph
    repeats it on every call it serves without running this module's Python: ``traced_fused``,
    ``traced_peft``, ``traced_peft_no_gradient``, ``traced_peft_dtype`` and ``traced_peft_other``
    count those choices, one per group each time a layer is traced, not calls; the compiled
    region's own report counts its calls."""
    return dict(_COUNTS)


@torch.compiler.assume_constant_result
def _count_call(traced: bool, reason: str | None) -> None:
    """Add one call to :func:`counts`: a fused one when ``reason`` is ``None``, else one that ran
    the replaced forward, for that reason. In eager execution it runs on every call. Its result is
    always ``None``, the constant ``assume_constant_result`` declares, so torch runs it while it
    traces a compiled layer, once for each group the trace meets, and keeps the result as a
    constant that carries no guard (torch 2.13.0 ``torch/_dynamo/variables/functions.py:855-858``,
    ``:1809-1845``; ``torch/_dynamo/source.py:1154-1155``): the layer's graph holds nothing of it
    and no guard reads the counts."""
    mode = "traced" if traced else "eager"
    if reason is None:
        _COUNTS[f"{mode}_fused"] += 1
    else:
        _COUNTS[f"{mode}_peft"] += 1
        _COUNTS[f"{mode}_peft_{reason}"] += 1


# ---------------------------------------------------------------------------
# Which groups are fused
# ---------------------------------------------------------------------------


def _lora_classes() -> tuple[type, tuple[type, ...]]:
    """PEFT's LoRA linear, and it with PEFT's 4-bit LoRA linear where bitsandbytes is loaded."""
    from peft.tuners.lora.layer import Linear

    four_bit = getattr(sys.modules.get("peft.tuners.lora.bnb"), "Linear4bit", None)
    return Linear, ((Linear,) if four_bit is None else (Linear, four_bit))


def _projection_problem(projection: Any) -> tuple[str | None, str | None]:
    """Why this projection keeps PEFT's forward, or ``(None, active adapter name)``.

    The conditions are those under which PEFT's ``Linear.forward`` computes the plain LoRA map
    (peft 0.21.2 ``tuners/lora/layer.py:1074-1115``; the 4-bit layer,
    ``tuners/lora/bnb.py:513-565``); :func:`_call_problem` checks the ones that can change on every
    call.
    """
    if projection is None or type(projection) not in _LORA_CLASSES:
        return "no PEFT LoRA adapter", None
    base = projection.base_layer
    if type(base) is not torch.nn.Linear and _packed(base) is None:
        return "a base layer that is neither a plain nor a 4-bit linear", None
    if "forward" in vars(projection) or "forward" in vars(base):
        return "its forward is already replaced", None
    if base.weight.requires_grad or (base.bias is not None and base.bias.requires_grad):
        return "a base layer that trains", None
    if projection.merged:
        return "an adapter merged into the base weight", None
    active = projection.active_adapters
    if len(active) != 1 or active[0] not in projection.lora_A:
        return "not exactly one active adapter", None
    name = active[0]
    if name in projection.lora_variant:
        return "DoRA or another LoRA variant", None
    if projection.lora_bias.get(name, False):
        return "a bias on the adapter", None
    if type(projection.lora_dropout[name]) not in _DROPOUTS:
        return "a dropout of another kind", None
    return None, name


def _class_prefix(name: str) -> str:
    """The family prefix of a loaded model class's name (``Qwen3_5ForCausalLM``: ``Qwen3_5``), by
    transformers' naming convention: the name without its task suffix, as Axolotl derives each
    model type's classes (its ``utils/callbacks/models.py:8-23``, used at
    ``monkeypatch/lora_kernels.py:240-243``). A name with none of the suffixes is kept whole, and
    then names no class the model holds."""
    for suffix in _TASK_SUFFIXES:
        if name.endswith(suffix):
            return name.removesuffix(suffix)
    return name


def _standard_forward(mlp: Any) -> bool:
    """Whether ``mlp``'s class computes transformers' standard gated MLP: its ``forward`` has the
    code of ``LlamaMLP.forward``, ``down_proj(act_fn(gate_proj(x)) * up_proj(x))`` (transformers
    5.15.1 ``models/llama/modeling_llama.py:174-176``), the same instructions over the same attribute
    names. transformers writes every family's copy of that MLP from one source, so the copies
    compile to the same code (those of Mistral, Qwen2, Qwen3, Qwen3.5 and Gemma 4 do at the pin;
    a fused gate-and-up projection or a mixture of experts does not)."""
    from transformers.models.llama.modeling_llama import LlamaMLP

    reference = LlamaMLP.forward.__code__
    code = getattr(type(mlp).forward, "__code__", None)
    return code is not None and all(
        getattr(code, field) == getattr(reference, field) for field in _CODE_FIELDS
    )


def _mlp_problem(mlp: Any) -> tuple[str | None, str | None, str | None]:
    """Why this MLP keeps its own forward, or ``(None, active adapter name, activation)``."""
    if "forward" in vars(mlp):
        return "its forward is already replaced", None, None
    if not _standard_forward(mlp):
        return "a forward other than transformers' gated MLP", None, None
    act = _activation_of(getattr(mlp, "act_fn", None))
    if act is None:
        return "an activation other than SiLU or GELU's tanh approximation", None, None
    names = set()
    for attr in ("gate_proj", "up_proj", "down_proj"):
        projection = getattr(mlp, attr, None)
        reason, name = _projection_problem(projection)
        if reason is not None:
            return reason, None, None
        if projection.base_layer.bias is not None:
            return "a bias on a base layer", None, None
        names.add(name)
    if len(names) != 1:
        return "different active adapters on its projections", None, None
    return None, names.pop(), act


def _activation_of(act_fn: Any) -> str | None:
    """``"silu"`` or ``"gelu_tanh"`` for the activations the fused MLP computes, else ``None``.
    SiLU is torch's module or transformers' ``SiLUActivation`` (``activations.py:93-105``, which
    calls torch's ``silu``); GELU's tanh approximation is transformers' ``GELUTanh`` on its
    default, torch's ``gelu`` with ``approximate="tanh"`` (``activations.py:40-51``), and not its
    Python formula, which rounds every step in the input's dtype."""
    from transformers.activations import GELUTanh, SiLUActivation

    if isinstance(act_fn, (torch.nn.SiLU, SiLUActivation)):
        return "silu"
    inner = getattr(act_fn, "act", None)
    if (
        type(act_fn) is GELUTanh
        and isinstance(inner, functools.partial)
        and inner.func is torch.nn.functional.gelu
        and not inner.args
        and inner.keywords == {"approximate": "tanh"}
    ):
        return "gelu_tanh"
    return None


def _compute_dtype_of(base: Any) -> torch.dtype | None:
    if _packed(base) is not None:
        return getattr(base, "compute_dtype", None)
    return base.weight.dtype


# ---------------------------------------------------------------------------
# The forwards ``install`` binds, and what each call checks
# ---------------------------------------------------------------------------


def _fused_mlp_forward(self: Any, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    """The forward ``install`` binds to an MLP: :class:`FusedLoraMLP` where every condition holds
    for this call, else the MLP class's own forward; the choice is counted (:func:`counts`)."""
    name = getattr(self, _ADAPTER)
    gate, up, down = self.gate_proj, self.up_proj, self.down_proj
    reason = _peft_reason(x, args, kwargs, name, (gate, up, down))
    if reason is None and (
        gate.base_layer.bias is not None
        or up.base_layer.bias is not None
        or down.base_layer.bias is not None
    ):
        reason = "other"
    _count_call(torch.compiler.is_compiling(), reason)
    if reason is None:
        bases = (gate.base_layer, up.base_layer, down.base_layer)
        # The masks are drawn in the order PEFT's layers are called: gate, up, down.
        keep_gate, drop_gate = _dropout_mask(gate, name, x, x.shape[-1])
        keep_up, drop_up = _dropout_mask(up, name, x, x.shape[-1])
        keep_down, drop_down = _dropout_mask(down, name, x, down.in_features)
        a_down, b_down = down.lora_A[name].weight, down.lora_B[name].weight
        packed = tuple(_packed(base) for base in bases)
        # Inside a compiled region one function computes the whole map: the graph keeps no function
        # boundary for the recomputation to stop at, and the two halves share a Python object.
        split = None
        if not torch.compiler.is_compiling():
            split = types.SimpleNamespace(
                grad=None, weight=_plain_weight(bases[2]), packed=packed[2]
            )
        body = FusedLoraMLPBody.apply(
            x,
            gate.lora_A[name].weight,
            gate.lora_B[name].weight,
            up.lora_A[name].weight,
            up.lora_B[name].weight,
            a_down,
            b_down,
            _plain_weight(bases[0]),
            _plain_weight(bases[1]),
            None if split is not None else _plain_weight(bases[2]),  # the body's split holds it
            keep_gate,
            keep_up,
            keep_down,
            packed,
            (gate.scaling[name], up.scaling[name], down.scaling[name]),
            (drop_gate, drop_up, drop_down),
            getattr(self, _ACTIVATION),
            getattr(self, _OVERWRITE),
            split,
        )
        if split is None:
            return body
        return FusedLoraMLP.apply(
            body,
            _plain_weight(bases[2]),
            keep_down,
            packed[2],
            (a_down, b_down),
            down.scaling[name],
            drop_down,
            split,
        )
    return type(self).forward(self, x, *args, **kwargs)


def _fused_projection_forward(
    self: Any, x: torch.Tensor, *args: Any, **kwargs: Any
) -> torch.Tensor:
    """The forward ``install`` binds to an attention projection's LoRA layer:
    :class:`FusedLoraLinear` where every condition holds for this call, else PEFT's forward; the
    choice is counted (:func:`counts`)."""
    name = getattr(self, _ADAPTER)
    reason = _peft_reason(x, args, kwargs, name, (self,))
    _count_call(torch.compiler.is_compiling(), reason)
    if reason is None:
        base = self.base_layer
        bias = base.bias
        if bias is not None and bias.dtype != x.dtype:
            bias = bias.to(x.dtype)  # bitsandbytes' 4-bit forward casts its bias the same way
        keep, drop = _dropout_mask(self, name, x, x.shape[-1])
        return FusedLoraLinear.apply(
            x,
            self.lora_A[name].weight,
            self.lora_B[name].weight,
            _plain_weight(base),
            bias,
            keep,
            _packed(base),
            self.scaling[name],
            drop,
        )
    return type(self).forward(self, x, *args, **kwargs)


def _packed(base: Any) -> Any:
    """The 4-bit base layer, which ``nf4.dequantize`` decodes, or ``None`` for a plain one."""
    return base if _LINEAR4BIT is not None and isinstance(base, _LINEAR4BIT) else None


def _plain_weight(base: Any) -> torch.Tensor | None:
    return None if _packed(base) is not None else base.weight


def _activation_dtype(x: torch.Tensor) -> torch.dtype | None:
    """The dtype every product of the call runs in, or ``None`` when the call is not fused.

    Under autocast the call is fused only when the autocast dtype is the input's own, so the base
    product runs in the same dtype as in PEFT's layer.
    """
    dtype = x.dtype
    if not dtype.is_floating_point:
        return None
    device = x.device.type
    if torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) != dtype:
        return None
    return dtype


def _peft_reason(
    x: torch.Tensor, args: tuple, kwargs: dict[str, Any], name: str, projections: tuple
) -> str | None:
    """Why this call runs the forward ``install`` replaced, as :func:`counts` names the reason, or
    ``None`` when every condition for the fused function holds for the call and ``projections``."""
    if not torch.is_grad_enabled() and not checkpoint.forwarding():
        return "no_gradient"
    if args or kwargs:
        return "other"
    dtype = _activation_dtype(x)
    if dtype is None:
        return "dtype"
    for projection in projections:
        reason = _call_problem(projection, name, dtype)
        if reason is not None:
            return reason
    if not _needs_gradient(x, name, *projections):
        return "no_gradient"
    return None


def _call_problem(projection: Any, name: str, dtype: torch.dtype) -> str | None:
    """Why PEFT's forward of ``projection`` does not compute the plain LoRA map in ``dtype`` now
    (``"dtype"`` or ``"other"``), or ``None`` when it does.

    Every condition of :func:`_projection_problem` that a module's state can change is read here
    on each call, from the module itself, so a projection replaced or changed after ``install``
    (``merge_and_unload``, another adapter, a merged or disabled one) gets its own forward.
    """
    if type(projection) not in _LORA_CLASSES:
        return "other"
    if projection.disable_adapters or projection.merged or projection.active_adapters != [name]:
        return "other"
    if (
        name in projection.lora_variant
        or projection.lora_bias.get(name, False)
        or type(projection.lora_dropout[name]) not in _DROPOUTS
    ):
        return "other"
    base = projection.base_layer
    weight, bias = base.weight, base.bias
    if weight.requires_grad or (bias is not None and bias.requires_grad):
        return "other"
    if type(base) is torch.nn.Linear:
        return None if weight.dtype == dtype else "dtype"
    if _packed(base) is not None:
        # bitsandbytes casts the input to its compute dtype (bitsandbytes 0.50.2
        # ``nn/modules.py:626-628``).
        return None if base.compute_dtype in (None, dtype) else "dtype"
    return "other"


def _needs_gradient(x: torch.Tensor, name: str, *projections: Any) -> bool:
    """Whether this call, made with grad mode on, builds a graph for a backward: the input or an
    adapter matrix of ``projections`` requires a gradient."""
    if x.requires_grad:
        return True
    for projection in projections:
        if (
            projection.lora_A[name].weight.requires_grad
            or projection.lora_B[name].weight.requires_grad
        ):
            return True
    return False


def _dropout_mask(
    projection: Any, name: str, x: torch.Tensor, width: int
) -> tuple[torch.Tensor | None, float]:
    """The adapter branch's kept inputs and their scale ``1 / (1 - p)``, or ``(None, 1.0)``.

    PEFT applies the layer's ``lora_dropout`` module to the branch input cast to the adapter's dtype
    (peft 0.21.2 ``tuners/lora/layer.py:1098-1102``); its 4-bit layer casts only outside autocast
    (``tuners/lora/bnb.py:543-549``). A dropout mask does not depend on the values it multiplies, so
    in eager execution the same module applied to ones of the same shape, dtype and device draws
    the same mask from the same random state. Nothing is drawn when PEFT draws nothing: dropout
    zero, or eval mode.
    """
    dropout = projection.lora_dropout[name]
    p = getattr(dropout, "p", 0.0)
    if not p or not dropout.training:
        return None, 1.0
    dtype = x.dtype
    peft_4bit = type(projection) is not _LORA_LINEAR
    if getattr(projection, "cast_input_dtype_enabled", True) and not (
        peft_4bit and torch.is_autocast_enabled()
    ):
        dtype = projection.lora_A[name].weight.dtype
    ones = torch.ones((*x.shape[:-1], width), dtype=dtype, device=x.device)
    return dropout(ones) != 0, (1.0 / (1.0 - p) if p < 1 else 0.0)


# ---------------------------------------------------------------------------
# The two autograd functions
# ---------------------------------------------------------------------------


class FusedLoraLinear(torch.autograd.Function):
    """``y = x W^T + b + s ((x * M) A^T) B^T`` for one LoRA projection, its backward written out.

    Arguments: ``x`` (..., in); the adapter matrices ``a`` (r x in) and ``b`` (out x r) as PEFT
    holds them; the base weight, or ``None`` for a 4-bit base, which ``packed`` holds; the base
    bias or ``None``; the dropout's kept inputs (shaped like ``x``) or ``None``; the scale; the
    dropout's survivor scale. Saves ``x``, the mask and references to the weights;
    ``(x * M) A^T`` is recomputed.
    """

    @staticmethod
    def forward(ctx, x, a, b, weight, bias, keep, packed, scale, drop):
        dtype = x.dtype
        rows = x.reshape(-1, x.shape[-1])
        y = _lora(
            rows,
            _weight(weight, packed, dtype),
            bias,
            a.to(dtype),
            b.to(dtype),
            scale,
            _rows(keep),
            drop,
        )
        ctx.save_for_backward(x, a, b, weight, keep)
        ctx.packed, ctx.scale, ctx.drop = packed, scale, drop
        return y.view(*x.shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        # Read once: a checkpointed layer's saved tensors can be unpacked only once
        # (torch 2.13.0 ``torch/utils/checkpoint.py:1191-1203``).
        x, a, b, weight, keep = ctx.saved_tensors
        need = ctx.needs_input_grad
        if need[3] or need[4]:
            raise ActuatorDefect("a fused LoRA projection was given a base layer that trains")
        dtype, scale, drop = x.dtype, ctx.scale, ctx.drop
        rows = x.reshape(-1, x.shape[-1])
        kept = _rows(keep)
        g = grad.reshape(-1, grad.shape[-1])
        a_c, b_c = a.to(dtype), b.to(dtype)
        gb = torch.mm(g, b_c)  # G B, N x r; the scale goes into each product's alpha
        dx = da = db = None
        if need[0]:
            dx = torch.mm(g, _weight(weight, ctx.packed, dtype))  # G W
            _add_low_rank(dx, gb, a_c, kept, drop, scale)  # + (s G B A) * M
            dx = dx.view(x.shape)
        if need[1] or need[2]:
            dropped = _dropped(rows, kept, drop)
            if need[1]:
                da = _scaled_mm(gb.t(), dropped, scale).to(a.dtype)  # s (G B)^T (x * M)
            if need[2]:
                db = _scaled_mm(g.t(), torch.mm(dropped, a_c.t()), scale).to(b.dtype)
        return dx, da, db, None, None, None, None, None, None


class FusedLoraMLP(torch.autograd.Function):
    """The MLP's output from its activation product ``h``: ``h W_down^T`` plus the down adapter's
    term, the last step of the MLP. It saves nothing for the backward, so in a checkpointed layer
    whose MLP is the layer's last operation the recomputation stops as soon as
    :class:`FusedLoraMLPBody` has saved its tensors, before this product (torch 2.13.0
    ``torch/utils/checkpoint.py:1128-1131``): the recomputed layer's output is never read, and
    the recomputation need not make it.

    Arguments: ``h`` (..., m), the body's output; the frozen base weight (``None`` for a 4-bit base,
    which ``packed`` holds); the down adapter branch's kept inputs, or ``None``; ``packed``; the
    down adapter's ``(A, B)``; its scale and survivor scale; ``split``, the object this call shares
    with its body. The backward only passes the MLP's output gradient ``G`` to the body on
    ``split``: the body, which holds the weights it needs, computes the whole of the MLP's backward
    from it, after it has read its saved tensors (a checkpointed layer's recomputation), so
    ``G W_down`` is not held while the layer is recomputed. The gradient it returns for ``h`` is a
    placeholder of ``h``'s shape that nothing reads: the body is ``h``'s only reader. The down base
    weight reaches the body's backward as a reference on ``split``, not as a saved tensor, so
    autograd's check for a tensor written in place between the forward and the backward covers the
    gate's and the up's base weights and not this one, which is read as it stands then."""

    @staticmethod
    def forward(ctx, h, weight, keep, packed, adapters, scale, drop, split):
        dtype = h.dtype
        a, b = adapters
        out = _lora(
            h.reshape(-1, h.shape[-1]),
            _weight(weight, packed, dtype),
            None,
            a.to(dtype),
            b.to(dtype),
            scale,
            _rows(keep),
            drop,
        )
        ctx.split, ctx.shape = split, h.shape
        return out.view(*h.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        if ctx.needs_input_grad[1]:
            raise ActuatorDefect("a fused LoRA MLP was given a base layer that trains")
        ctx.split.grad = grad.reshape(-1, grad.shape[-1])
        return grad.new_zeros(()).expand(ctx.shape), None, None, None, None, None, None, None


class FusedLoraMLPBody(torch.autograd.Function):
    """The MLP's activation product ``h = act(gate(x)) * up(x)`` with an adapter on each of its
    projections, and the MLP's whole backward. In eager mode (``split`` given) the MLP's output is
    :class:`FusedLoraMLP`'s, from ``h``, and the MLP's output gradient comes back on ``split``.
    Inside a compiled region, where ``split`` is ``None``, it computes the whole map and the output
    is the MLP's own.

    Arguments: ``x`` (..., d); each projection's adapter matrices as PEFT holds them (gate, up,
    down); the two base weights of gate and up, and the down weight in a compiled region (``None``
    for a 4-bit base, which ``packed`` holds); the three dropout masks or ``None``; ``packed``; the
    three scales; the three survivor scales; the activation (``"silu"`` or ``"gelu_tanh"``);
    whether the input gradient may take the input's storage; ``split``. Saves ``x``, ``e``, ``u``,
    the masks and references to the weights. Its backward reads them first, which is what starts a
    checkpointed layer's recomputation; where nothing after the MLP in the layer saves a tensor, the
    recomputation ends at them (the module documentation).
    """

    @staticmethod
    def forward(
        ctx, x, a_gate, b_gate, a_up, b_up, a_down, b_down, w_gate, w_up, w_down,
        keep_gate, keep_up, keep_down, packed, scales, drops, act, overwrite, split,
    ):
        dtype = x.dtype
        q_gate, q_up, q_down = packed
        s_gate, s_up, s_down = scales
        d_gate, d_up, d_down = drops
        rows = x.reshape(-1, x.shape[-1])
        xa_gate = xa_up = None
        if keep_gate is None and keep_up is None and not torch.compiler.is_compiling():
            # Gate and up read the same rows: one product serves both adapters (in eager mode, as
            # Unsloth's, ``unsloth/kernels/fast_lora.py:569-571``).
            xa_gate, xa_up = torch.mm(rows, _stacked((a_gate, a_up), dtype).t()).split(
                (a_gate.shape[0], a_up.shape[0]), 1
            )
        e = _lora(rows, _weight(w_gate, q_gate, dtype), None, a_gate, b_gate.to(dtype),
                  s_gate, _rows(keep_gate), d_gate, xa_gate)
        u = _lora(rows, _weight(w_up, q_up, dtype), None, a_up, b_up.to(dtype),
                  s_up, _rows(keep_up), d_up, xa_up)
        if split is None and _SKIP_DOWN:
            # A replay's output, which nothing reads (:data:`_SKIP_DOWN`); out of place, as
            # Unsloth's (``fast_lora.py:682-691``).
            out = rows.new_empty(rows.shape)
        else:
            h = _act_mul(e, u, act)
            out = h
            if split is None:
                out = _lora(h, _weight(w_down, q_down, dtype), None, a_down.to(dtype),
                            b_down.to(dtype), s_down, _rows(keep_down), d_down)
        ctx.save_for_backward(
            x, e, u, a_gate, b_gate, a_up, b_up, a_down, b_down, w_gate, w_up, w_down,
            keep_gate, keep_up, keep_down,
        )
        ctx.packed, ctx.scales, ctx.drops, ctx.act, ctx.split = packed, scales, drops, act, split
        # The input gradient may take the input's storage only for a family whose layer was read
        # (the module documentation), only in eager mode and only for an input an operation
        # produced, never a leaf the caller owns.
        ctx.overwrite = (
            overwrite and not torch.compiler.is_compiling() and x.grad_fn is not None
        )
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        # Read once: a checkpointed layer's saved tensors can be unpacked only once
        # (torch 2.13.0 ``torch/utils/checkpoint.py:1191-1203``).
        (x, e, u, a_gate, b_gate, a_up, b_up, a_down, b_down, w_gate, w_up, w_down,
         keep_gate, keep_up, keep_down) = ctx.saved_tensors
        need = ctx.needs_input_grad
        if need[7] or need[8] or need[9]:
            raise ActuatorDefect("a fused LoRA MLP was given a base layer that trains")
        q_gate, q_up, q_down = ctx.packed
        s_gate, s_up, s_down = ctx.scales
        d_gate, d_up, d_down = ctx.drops
        dtype = e.dtype
        rows = x.reshape(-1, x.shape[-1])
        kept_gate, kept_up, kept_down = _rows(keep_gate), _rows(keep_up), _rows(keep_down)
        a_d, b_d = a_down.to(dtype), b_down.to(dtype)
        split = ctx.split
        if split is None:
            g = grad.reshape(-1, grad.shape[-1])
        else:
            # The MLP's output gradient, from the function that made the output: ``grad`` is the
            # placeholder it returned for ``h``.
            g, split.grad = split.grad, None
            w_down, q_down = split.weight, split.packed
        dh = torch.mm(g, _weight(w_down, q_down, dtype))  # G W_down, N x m
        gb_d = torch.mm(g, b_d)  # G B_down, N x r; the scale goes into each product's alpha
        _add_low_rank(dh, gb_d, a_d, kept_down, d_down, s_down)
        h, du, de = _act_mul_backward(dh, e, u, ctx.act)
        # h is read only by the down adapter's gradients, so its dropout is applied in place.
        h_dropped = h if kept_down is None else h.mul_(kept_down).mul_(d_down)
        da_d = _scaled_mm(gb_d.t(), h_dropped, s_down) if need[5] else None
        db_d = _scaled_mm(g.t(), torch.mm(h_dropped, a_d.t()), s_down) if need[6] else None

        # The input gradient is written over the input only after every read of ``rows``.
        out = rows.detach() if need[0] and ctx.overwrite and _owns_storage(x) else None
        if kept_gate is None and kept_up is None:
            # Without dropout gate and up read the same rows, and share their products.
            (da_g, da_u), (db_g, db_u), dx = _shared_backward(
                rows, (de, du), (a_gate, a_up), (b_gate, b_up), (s_gate, s_up),
                (need[1], need[3]), (need[2], need[4]), need[0], out,
            )
            if dx is not None:
                dx.addmm_(du, _weight(w_up, q_up, dtype))
                dx.addmm_(de, _weight(w_gate, q_gate, dtype))
        else:
            a_g, b_g = a_gate.to(dtype), b_gate.to(dtype)
            a_u, b_u = a_up.to(dtype), b_up.to(dtype)
            gb_u = torch.mm(du, b_u)  # dL/du B_up
            gb_g = torch.mm(de, b_g)  # dL/de B_gate
            da_u = db_u = da_g = db_g = None
            if need[3] or need[4]:
                x_up = _dropped(rows, kept_up, d_up)
                da_u = _scaled_mm(gb_u.t(), x_up, s_up) if need[3] else None
                db_u = _scaled_mm(du.t(), torch.mm(x_up, a_u.t()), s_up) if need[4] else None
            if need[1] or need[2]:
                x_gate = _dropped(rows, kept_gate, d_gate)
                da_g = _scaled_mm(gb_g.t(), x_gate, s_gate) if need[1] else None
                db_g = _scaled_mm(de.t(), torch.mm(x_gate, a_g.t()), s_gate) if need[2] else None
            dx = None
            if need[0]:
                dx = torch.mm(du, _weight(w_up, q_up, dtype), out=out)
                _add_low_rank(dx, gb_u, a_u, kept_up, d_up, s_up)
                dx.addmm_(de, _weight(w_gate, q_gate, dtype))
                _add_low_rank(dx, gb_g, a_g, kept_gate, d_gate, s_gate)
        if dx is not None:
            dx = dx.view(x.shape)
        return (
            dx,
            _like(da_g, a_gate), _like(db_g, b_gate),
            _like(da_u, a_up), _like(db_u, b_up),
            _like(da_d, a_down), _like(db_d, b_down),
            None, None, None, None, None, None, None, None, None, None, None, None,
        )


def _lora(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    a: torch.Tensor,
    b: torch.Tensor,
    scale: float,
    keep: torch.Tensor | None,
    drop: float,
    xa: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x W^T + b + s ((x * M) A^T) B^T``: the base product, the low-rank one added into it.
    ``xa`` is ``(x * M) A^T`` where the caller already has it (:func:`_stacked`)."""
    y = torch.nn.functional.linear(x, weight, bias)
    if xa is None:
        xa = torch.mm(_dropped(x, keep, drop), a.to(x.dtype).t())
    return y.addmm_(xa, b.t(), alpha=scale)


def _stacked(adapters: tuple[torch.Tensor, ...], dtype: torch.dtype) -> torch.Tensor:
    """The ``A`` matrices of projections that read the same rows, one under another, in
    ``dtype``: a ``(sum r) x in`` matrix, so one product ``x A^T`` serves them all (Unsloth's
    ``_shared_XA``, ``unsloth/kernels/fast_lora.py:378-383``, which casts each matrix and then
    joins them; joined first, they are cast by one launch)."""
    return torch.cat(adapters).to(dtype)


def _shared_backward(
    rows: torch.Tensor,
    grads: tuple[torch.Tensor, ...],
    adapters: tuple[torch.Tensor, ...],
    factors: tuple[torch.Tensor, ...],
    scales: tuple[float, ...],
    need_a: tuple[bool, ...],
    need_b: tuple[bool, ...],
    need_x: bool,
    out: torch.Tensor | None,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None], torch.Tensor | None]:
    """The adapter gradients of projections that read the same rows ``x`` without dropout, and
    the low-rank part of their input gradient, by products the projections share (Unsloth's
    ``_shared_lora_backward``, ``unsloth/kernels/fast_lora.py:386-431``).

    With each projection's output gradient ``G_i``, its ``A_i``, ``B_i`` and scale ``s_i``, the
    blocks ``P_i = s_i G_i B_i`` side by side in one N x (sum r) matrix ``P``, and ``A`` the
    stacked ``A_i`` (:func:`_stacked`): ``dA = P^T x`` for every projection at once, the low-rank
    part of ``dx`` is ``P A`` (written into ``out`` where given, after every read of ``x``), and
    ``dB_i = s_i G_i^T (x A_i^T)`` from one product ``x A^T``. Each scale is in its own block of
    ``P``, so the scales may differ (Unsloth's takes this path only where they are equal,
    ``:723``). Returns the
    ``dA_i``, the ``dB_i`` (``None`` where not needed) and the low-rank part of ``dx`` (``None``
    where not needed), in the activation dtype."""
    dtype = rows.dtype
    ranks = [a.shape[0] for a in adapters]
    stacked = _stacked(adapters, dtype)
    factors = [b.to(dtype) for b in factors]
    if torch.compiler.is_compiling():
        # A compiled graph plans its own buffers: writes into slices would only add copies.
        p = torch.cat([torch.mm(g, b).mul_(s) for g, b, s in zip(grads, factors, scales)], 1)
    else:
        p = rows.new_empty((rows.shape[0], sum(ranks)))
        for block, g, b, s in zip(p.split(ranks, 1), grads, factors, scales):
            block.addmm_(g, b, beta=0, alpha=s)
    db: list[torch.Tensor | None] = [None] * len(ranks)
    if any(need_b):
        xa = torch.mm(rows, stacked.t()).split(ranks, 1)
        for i, (g, s) in enumerate(zip(grads, scales)):
            if need_b[i]:
                db[i] = _scaled_mm(g.t(), xa[i], s)
    da: list[torch.Tensor | None] = [None] * len(ranks)
    if any(need_a):
        blocks = torch.mm(p.t(), rows).split(ranks, 0)
        da = [block if need else None for block, need in zip(blocks, need_a)]
    dx = torch.mm(p, stacked, out=out) if need_x else None
    return da, db, dx


def _dropped(t: torch.Tensor, keep: torch.Tensor | None, drop: float) -> torch.Tensor:
    return t if keep is None else (t * keep).mul_(drop)


def _add_low_rank(
    target: torch.Tensor,
    gb: torch.Tensor,
    a: torch.Tensor,
    keep: torch.Tensor | None,
    drop: float,
    scale: float,
) -> None:
    """``target += s (gb A) * M``; without dropout, one ``addmm_`` with ``alpha = s``."""
    if keep is None:
        target.addmm_(gb, a, alpha=scale)
    else:
        target.add_(torch.mm(gb, a).mul_(keep), alpha=drop * scale)


def _scaled_mm(m1: torch.Tensor, m2: torch.Tensor, scale: float) -> torch.Tensor:
    """``s m1 m2`` by one launch: the scale is the product's ``alpha`` and ``beta = 0`` reads
    nothing of the fresh output (Unsloth's ``_lora_AB_grads``,
    ``unsloth/kernels/fast_lora.py:363-376``)."""
    return m1.new_empty((m1.shape[0], m2.shape[1])).addmm_(m1, m2, beta=0, alpha=scale)


def _rows(t: torch.Tensor | None) -> torch.Tensor | None:
    return None if t is None else t.reshape(-1, t.shape[-1])


def _like(gradient: torch.Tensor | None, parameter: torch.Tensor) -> torch.Tensor | None:
    return None if gradient is None else gradient.to(parameter.dtype)


def _weight(weight: torch.Tensor | None, packed: Any, dtype: torch.dtype) -> torch.Tensor:
    """The base weight in ``dtype``; a 4-bit one decoded now, to be read before the next decode."""
    if packed is None:
        return weight
    from actuator.adapters.trl.fastpath import nf4

    full = nf4.dequantize(packed)
    return full if full.dtype == dtype else full.to(dtype)


def _owns_storage(t: torch.Tensor) -> bool:
    """Whether ``t`` is the whole of its storage, so writing over it writes nothing else."""
    return (
        t.is_contiguous()
        and t.storage_offset() == 0
        and t.untyped_storage().nbytes() == t.numel() * t.element_size()
    )


# ---------------------------------------------------------------------------
# The activation product: a Triton kernel each way, or the same arithmetic as torch operations
# ---------------------------------------------------------------------------


def _act_mul(e: torch.Tensor, u: torch.Tensor, act: str) -> torch.Tensor:
    """``h = act(e) * u``, with ``act(e)`` rounded to the activation dtype before the product."""
    if _kernel_runs(act, e, u):
        h = torch.empty_like(e)
        n = e.numel()
        _kernels[0][_grid(n)](e, u, h, n, GELU=act == "gelu_tanh", BLOCK=_BLOCK)
        return h
    if act == "gelu_tanh":
        return torch.nn.functional.gelu(e, approximate="tanh").mul_(u)
    return torch.nn.functional.silu(e).mul_(u)


def _act_mul_backward(
    dh: torch.Tensor, e: torch.Tensor, u: torch.Tensor, act: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(h, dL/du, dL/de)`` from ``dL/dh``, ``e`` and ``u``; the kernel writes them over those."""
    if _kernel_runs(act, dh, e, u):
        n = dh.numel()
        _kernels[1][_grid(n)](dh, e, u, n, GELU=act == "gelu_tanh", BLOCK=_BLOCK)
        # The kernel wrote through pointers autograd does not see. ``e`` and ``u`` are saved
        # tensors, so their version is advanced as an in-place write's would be: a second backward
        # that unpacks them again fails autograd's version check instead of reading them.
        torch.autograd.graph.increment_version((e, u))
        return dh, e, u
    work = torch.float32 if e.dtype in _HALF else e.dtype
    e_work = e.to(work)
    if act == "gelu_tanh":
        t = torch.tanh(_GELU_B * (e_work + _GELU_C * (e_work * e_work * e_work)))
        f = (0.5 * e_work * (1 + t)).to(e.dtype)
        slope = 0.5 * (1 + t) + 0.5 * e_work * (1 - t * t) * _GELU_B * (
            1 + 3 * _GELU_C * e_work * e_work
        )
        de = (dh.to(work) * u.to(work) * slope).to(e.dtype)
    else:
        sigma = torch.sigmoid(e_work)
        f = (e_work * sigma).to(e.dtype)
        de = (dh.to(work) * u.to(work) * sigma * (1 + e_work * (1 - sigma))).to(e.dtype)
    return f * u, dh * f, de


def _kernel_runs(act: str, *tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return False
    first = tensors[0]
    return (
        (first.dtype, act) in _kernel_kinds
        and first.is_cuda
        and first.numel() > 0
        and first.device.index == torch.cuda.current_device()
        and all(t.is_contiguous() for t in tensors)
    )


def _grid(n: int) -> tuple[int]:
    return ((n + _BLOCK - 1) // _BLOCK,)


def _prepare_kernels(kinds: set[tuple[torch.dtype | None, str]]) -> str:
    """Build the two kernels and run each once per 16-bit dtype and activation the MLPs use; say
    what runs. The trial runs on fixed values, so installing draws nothing from the random number
    generator a seeded run's dropout masks come from."""
    global _kernels, _kernel_kinds
    wanted = sorted(
        ((dtype, act) for dtype, act in kinds if dtype in _HALF), key=lambda kind: str(kind)
    )
    if not wanted:
        return "torch operations: the MLPs compute in neither bfloat16 nor float16"
    if not torch.cuda.is_available():
        return "torch operations: there is no CUDA device"
    if importlib.util.find_spec("triton") is None:
        return "torch operations: Triton is not installed"
    failures = []
    for dtype, act in wanted:
        if (dtype, act) in _kernel_kinds:
            continue
        try:
            if _kernels is None:
                _kernels = _build_kernels()
            gelu = act == "gelu_tanh"
            e = torch.ones(4096, device="cuda", dtype=dtype)
            u = torch.ones_like(e)
            _kernels[0][_grid(e.numel())](
                e, u, torch.empty_like(e), e.numel(), GELU=gelu, BLOCK=_BLOCK
            )
            _kernels[1][_grid(e.numel())](
                torch.ones_like(e), e, u, e.numel(), GELU=gelu, BLOCK=_BLOCK
            )
            torch.cuda.synchronize()
        except Exception as error:  # noqa: BLE001 - a kernel that cannot run here is recorded
            first_line = (str(error).splitlines() or [""])[0][:200]
            failures.append(f"{dtype} {act}: {type(error).__name__}: {first_line}")
        else:
            _kernel_kinds = _kernel_kinds | {(dtype, act)}
    if failures:
        return "torch operations: the Triton kernel did not run here (" + "; ".join(failures) + ")"
    return "one Triton kernel each way"


def _build_kernels() -> tuple[Any, Any]:
    """The two activation-product kernels (Triton), defined on first use so this module imports
    without Triton. ``GELU`` chooses the activation when a kernel is compiled; its constants are
    :data:`_GELU_B` and :data:`_GELU_C`, written out because a kernel reads no Python global but a
    compile-time constant, and ``tanh`` is CUDA's own (libdevice's ``tanhf``, which Triton's
    generic stub resolves to on NVIDIA, triton 3.7.1 ``backends/nvidia/compiler.py:227``), the
    function torch's half-precision ``gelu`` kernels compute it with."""
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh

    @triton.jit
    def act_mul_forward(e_ptr, u_ptr, h_ptr, n, GELU: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        e = tl.load(e_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if GELU:
            f = 0.5 * e * (1.0 + tanh(0.7978845608028654 * (e + 0.044715 * (e * e * e))))
        else:
            f = e * tl.sigmoid(e)
        f = f.to(h_ptr.dtype.element_ty).to(tl.float32)
        tl.store(h_ptr + offsets, (f * u).to(h_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def act_mul_backward(dh_ptr, e_ptr, u_ptr, n, GELU: tl.constexpr, BLOCK: tl.constexpr):
        # Each program reads its three elements before writing any of them.
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        dh = tl.load(dh_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        e = tl.load(e_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if GELU:
            t = tanh(0.7978845608028654 * (e + 0.044715 * (e * e * e)))
            f = (0.5 * e * (1.0 + t)).to(dh_ptr.dtype.element_ty).to(tl.float32)
            slope = 0.5 * (1.0 + t) + 0.5 * e * (1.0 - t * t) * 0.7978845608028654 * (
                1.0 + 3.0 * 0.044715 * e * e
            )
            de = dh * u * slope
        else:
            sigma = tl.sigmoid(e)
            f = (e * sigma).to(dh_ptr.dtype.element_ty).to(tl.float32)
            de = dh * u * sigma * (1.0 + e * (1.0 - sigma))
        tl.store(dh_ptr + offsets, (f * u).to(dh_ptr.dtype.element_ty), mask=mask)  # h
        tl.store(e_ptr + offsets, (dh * f).to(e_ptr.dtype.element_ty), mask=mask)  # dL/du
        tl.store(u_ptr + offsets, de.to(u_ptr.dtype.element_ty), mask=mask)  # dL/de

    return act_mul_forward, act_mul_backward
