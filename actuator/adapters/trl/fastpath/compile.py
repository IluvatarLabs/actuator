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
gradient checkpoint, which transformers wraps around the layer's ``__call__`` (transformers
5.15.1 ``modeling_layers.py:79-114``), so a region runs inside the checkpoint; the module hooks of
``nn.Module._call_impl``; the embedding, the final norm, the output head and the loss.

**When no region is installed.** Some settings of a run leave no training call that a region could
compile. The package's ``install`` reads them off the trainer before training, and the part then
installs nothing: no layer goes through it, nothing is traced, nothing is printed, and the report
says which setting it was.

- *Every training batch is one row*, because the trainer's collator joins each batch's examples
  into one row (TRL 1.14.2's ``DataCollatorForLanguageModeling`` with ``padding_free``,
  ``trl/trainer/sft_trainer.py:496-516``, which SFT's padding-free batching and its bfd packing
  switch on, ``:1182``, ``:1244-1248``), or because the per-device batch is 1 on a method whose
  training forward holds one row per example (:data:`ONE_ROW_PER_EXAMPLE`). A one-row batch runs
  uncompiled (below). The per-device batch is the one the trainer's arguments hold: the
  dataloader's batch is that times the GPUs one process drives, which ``nn.DataParallel`` splits
  back into per-device batches (transformers 5.15.1 ``training_args.py:1774-1779``,
  ``trainer.py:609``, ``:896``, ``:2459-2465``); under a launch each process forwards its own;
  gradient accumulation runs more forwards, not wider ones; and ``auto_find_batch_size`` only
  ever lowers it (accelerate 1.14.0 ``utils/memory.py:157-186``).
- *Liger's rotary embedding is in every layer*: Liger's kernels, with their rotary kernel (the
  patch for each family with a decoder layer in ``families.FAMILIES`` applies it unless told not
  to, liger-kernel
  0.8.4 ``transformers/monkey_patch.py:259``, ``:726``, ``:1753``, ``:1820``), replace the
  function ``apply_rotary_pos_emb`` in the model's transformers module, which every decoder
  layer's attention calls, with Liger's (``:289-290``, ``:756-757``, ``:1782-1783``,
  ``:1839-1840``), which calls ``dispatch`` (``transformers/rope.py:24``), a function wrapped in
  ``torch.compiler.disable`` (``backends/dispatch.py:331-332``). Dynamo does not trace a call to
  such a function (torch 2.13.0 ``torch/_dynamo/variables/functions.py:2290-2300``), so the first
  trace of a layer as one graph fails. Liger's kernels are in place before the first training
  call, whether Actuator applies them at the end of the fast path's install or transformers
  applies them when training starts (``trainer.py:1391-1392``). On a DPO trainer the package's
  ``install`` takes Liger's rotary kernel off wherever the regions install, so it never stops
  them there, but where the layers are checkpointed and ``fused_lora`` replaced their MLPs: there
  the kernel stays and no region is installed, since outside a region a checkpointed layer's
  recomputation stops before the fused MLP's down product, which a region's recomputation runs
  again (the package's ``_preference``).

**Dropout inside a region.** A region draws each LoRA dropout mask from random numbers Inductor
generates, not with the dropout eager execution runs (torch 2.13.0 lowers dropout to
``rand_like(x) > p``, ``torch/_decomp/decompositions.py:1268-1290``, and replaces that ``rand``
with its own, ``torch/_inductor/fx_passes/replace_random.py:176-238``), so with LoRA dropout above
zero, ``compile_layers`` on and off draw different masks from the same seed and compute different
losses on the same batch.

**When a call is not compiled.** A layer call runs uncompiled, and is counted by reason, when the
layer is not training (evaluation), when it is given a KV cache (generation), or when its batch is
one row. TRL's padding-free collator flattens every batch into one row whose position ids restart
at each example (TRL 1.14.2 ``trl/trainer/sft_trainer.py:486-517``). The examples' lengths are
per-batch values the layer cannot see without reading the position ids on the host, so one row is
the mark of packed rows that costs nothing to read, and a one-row batch that is not packed only
goes without the region. Where every training batch is one row, no region is installed (above);
where regions are installed, this test keeps out any other one-row batch (a last batch of one
example). Under a launch that shards the model the fast path installs nothing (the package's
``install``).

**What the counts say.** Every layer call adds one to exactly one count before it runs anything:
an uncompiled reason, ``calls_after_stop``, or ``compiled_calls``. A compiled call is counted as it
enters the region, not when it returns, because a checkpointed layer's recomputation leaves the
region by an exception after the compiled graph has run it: the recomputation stops once it has
saved again every tensor the forward saved, by raising ``_StopRecomputationError`` from its
saved-tensor hook (torch 2.13.0 ``torch/utils/checkpoint.py:1128-1131``), which checkpoint
catches around the whole recomputation (``:1178-1185``). A call that fails to compile ran nothing
and is moved to ``calls_after_stop``, where it then runs. So the decoder layers' calls since the
install equal ``compiled_calls`` plus the uncompiled calls plus ``calls_after_stop``.

**How recompilation is bounded.** ``dynamic=None`` compiles the first call with static shapes
and, at the first change of a length, recompiles with that dimension symbolic; later lengths reuse
that graph (torch 2.13.0 ``torch/__init__.py:2649-2655``, ``torch/_dynamo/config.py:181-187``).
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

Keeping the graphs already compiled keeps a checkpointed layer exact. Non-reentrant checkpointing
recomputes the layer in the backward and checks that the recomputation saves the tensors its
forward saved (``torch/utils/checkpoint.py``, ``_checkpoint_hook`` and ``_recomputation_hook``),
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

import importlib
import os
from typing import Any

from actuator.adapters.trl.fastpath.families import ASIDE, FAMILIES, family
from actuator.errors import ActuatorDefect

__all__ = ["install"]

DECODER_LAYERS = frozenset(key for key, row in FAMILIES.items() if row.layer is not None)
"""The families (``families.family``) whose decoder-layer class, ``families.FAMILIES``' ``layer``
column, is given a region. Each of these forwards reads ``self.layer_idx`` only when given a KV
cache (transformers 5.15.1 ``modeling_qwen2.py:213-214``, ``modeling_llama.py:262``,
``modeling_mistral.py:158``, ``modeling_qwen3.py:260``), so in training the layers of one model
read the same attributes and share one graph. A family whose layers differ in what their forward
reads (a layer kind, an attention window, key-value sharing) has no decoder layer in the table,
and its clause (``families.ASIDE``) is the part's reason."""

RECOMPILE_LIMIT = 16
"""The most graphs a region compiles. The variants a training run meets: two gradient modes (a
training forward and its checkpointed recomputation run with gradients; a preference method's
reference pass runs without them, with the adapter disabled), an attention mask present or absent,
and for each the static first compile and the dynamic one after the first change of length: eight
graphs. Twice that leaves room for a batch dimension that changes too. A region that needs more is
recompiling on a value that changes from call to call, and from then on runs what it has
compiled."""

ONE_ROW_PER_EXAMPLE = frozenset({"sft", "distill", "grpo"})
"""The methods (``transform.kind``) whose training forward holds one row per example, so that a
per-device batch of 1 makes every training batch one row. SFT stacks the collator's examples
(TRL 1.14.2 ``trl/trainer/sft_trainer.py:493-526``), as off-policy distillation does through the
same trainer (``adapters/trl/distill.ActuatorDistillTrainer.compute_loss``). GRPO and on-policy
distillation forward a micro-batch of ``per_device_train_batch_size`` completions
(``grpo_config.py:1086-1099``, ``grpo_trainer.py:1639``; ``distillation_trainer.py:1801``), each
prompt joined to its completion along the sequence, not the batch (``grpo_trainer.py:3095``,
``distillation_trainer.py:1842``). DPO, ORPO and reward models are never one row: a pair's chosen
and rejected answers run as one batch (``dpo_trainer.py:1384``, the ORPO trainer's
``concatenated_inputs``, ``reward_trainer.py:209``). KTO takes no per-device batch below 2 (the
recipe's own check)."""


def install(
    model: Any, *, packed_rows: bool, batch_size: int, method: str, liger_rotary: bool
) -> dict[str, Any]:
    """Give every decoder layer of ``model`` (the trainer's model once TRL has applied the adapter,
    or the base model of a full-weight run) a compiled region for its training forward, and return
    the report: ``active``, ``modules`` (the layers given a region), ``why_not``, ``layer`` (their
    class), ``recompile_limit``, ``dropout_masks`` (what a region does to the LoRA dropout masks,
    in one sentence for the receipt), and ``running``, the counts the layers update as they run:
    ``compiled_calls`` (every call that entered the region while it still compiled, a checkpointed
    recomputation included; once it has stopped, a call that a graph already compiled serves is
    counted under ``calls_after_stop``), ``graphs_compiled``, ``uncompiled_calls`` by reason
    (``not_training``, ``kv_cache``, ``one_row_batch``), ``stopped_compiling`` (why the region
    stopped compiling, or ``None``) and ``calls_after_stop``. ``running`` is one mapping for the
    whole run, so a shallow copy of the report taken before training still reads the counts after
    it. Nothing is compiled here: the first training call of a layer compiles the region, after
    every other change to the model.

    The rest is what the trainer says of this run: ``packed_rows``, its collator joins every batch
    into one row; ``batch_size``, its arguments' ``per_device_train_batch_size``; ``method``, the
    recipe's ``transform.kind`` it was built for; ``liger_rotary``, Liger's rotary embedding will
    be in every decoder layer. Every batch being one row (packed, or a per-device batch of 1 on a
    method of :data:`ONE_ROW_PER_EXAMPLE`) or Liger's rotary embedding leaves no training call a
    region could compile (the module docstring's "When no region is installed"), so the part is
    not installed and its reason names which.

    Not active, with the reason: a family outside :data:`DECODER_LAYERS` (the text decoder's
    model type, ``families.family``; its clause where ``families.ASIDE`` holds one), a model
    without its layer class, a model not on a CUDA device, a setting above, ``torch.compile``
    switched off in the process (``TORCH_COMPILE_DISABLE``, ``TORCHDYNAMO_DISABLE``) or unable to
    run here. Raises :class:`ActuatorDefect` when a layer already has a forward of its own: the
    region replaces that forward, so this would be a second install or a change to the layers the
    fast path never makes."""
    config = getattr(model, "config", None)
    key = None if config is None else family(config)
    if key not in DECODER_LAYERS:
        aside = ASIDE.get(key, {}).get("layer")
        return _inactive(
            aside
            or f"compiled regions cover the decoder layers of the families "
            f"{', '.join(sorted(DECODER_LAYERS))}, and this model's family is {key!r}"
        )
    row = FAMILIES[key]
    name = row.layer
    layer_class = getattr(importlib.import_module(row.module), name)
    layers = [layer for layer in model.modules() if type(layer) is layer_class]
    if not layers:
        return _inactive(f"the model has no {name} to compile")
    if next(layers[0].parameters()).device.type != "cuda":
        return _inactive(
            "the model is not on a CUDA device, and the compiled regions run on an NVIDIA GPU"
        )
    settings = []
    one_row = ""
    if packed_rows:
        one_row = "every batch is one row of examples joined end to end (padding-free batching)"
    elif batch_size == 1 and method in ONE_ROW_PER_EXAMPLE:
        one_row = (
            "the per-device batch is 1 (training.per_device_train_batch_size), so every batch is "
            "one row"
        )
    if one_row:
        settings.append(f"{one_row}, and a compiled region takes only batches of two or more rows")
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
    from torch._dynamo.backends.registry import lookup_backend
    from torch._dynamo.exc import FailOnRecompileLimitHit, TorchDynamoException
    from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

    # torch's own switches (torch/_dynamo/config.py:284, torch/_dynamo/eval_frame.py:1752): with
    # either, every call would run uncompiled while the counts said compiled.
    if torch._dynamo.config.disable or os.environ.get("TORCHDYNAMO_DISABLE", "") == "1":
        return _inactive(
            "torch.compile is switched off in this process (TORCH_COMPILE_DISABLE or "
            "TORCHDYNAMO_DISABLE)"
        )
    replaced = [index for index, layer in enumerate(layers) if "forward" in vars(layer)]
    if replaced:
        raise ActuatorDefect(
            f"{len(replaced)} of the model's {len(layers)} {name} layers already have a forward "
            f"of their own (the first is layer {replaced[0]}); the compiled region replaces a "
            f"layer's forward, and nothing in the fast path sets one before it"
        )

    running: dict[str, Any] = {
        "compiled_calls": 0,
        "graphs_compiled": 0,
        "uncompiled_calls": {"not_training": 0, "kv_cache": 0, "one_row_batch": 0},
        "stopped_compiling": None,
        "calls_after_stop": 0,
    }
    inductor = lookup_backend("inductor")

    def compile_graph(graph: Any, example_inputs: Any) -> Any:
        """torch's inductor backend, with the backward compiled together with the forward (see the
        module docstring), counting each graph it compiles."""
        with torch._functorch.config.patch(force_non_lazy_backward_lowering=True):
            compiled_graph = inductor(graph, example_inputs)
        running["graphs_compiled"] += 1
        return compiled_graph

    try:
        compiled = torch.compile(
            layer_class.forward,
            backend=compile_graph,
            fullgraph=True,
            recompile_limit=RECOMPILE_LIMIT,
        )
    except RuntimeError as exc:
        return _inactive(f"torch.compile cannot run here: {_one_line(exc)}")
    regions = _Regions(
        eager=layer_class.forward,
        compiled=compiled,
        running=running,
        compile_errors=(TorchDynamoException, AssertionError, GuardOnDataDependentSymNode),
        limit_error=FailOnRecompileLimitHit,
        set_stance=torch.compiler.set_stance,
    )
    for layer in layers:
        layer.forward = regions.forward_for(layer)
    return {
        "active": True,
        "modules": len(layers),
        "why_not": None,
        "layer": name,
        "recompile_limit": RECOMPILE_LIMIT,
        "dropout_masks": (
            "Inside a compiled region each LoRA dropout mask is drawn from random numbers the "
            "compiler generates, not by the dropout an uncompiled layer runs, so with lora.dropout "
            "above zero, compile_layers on and off draw different masks from the same seed and "
            "compute different losses on the same batch."
        ),
        "running": running,
    }


class _Regions:
    """The compiled ``forward`` every decoder layer of one model shares, the uncompiled one, and
    the counts in the report. One per :func:`install`."""

    def __init__(
        self,
        *,
        eager: Any,
        compiled: Any,
        running: dict[str, Any],
        compile_errors: tuple[type[BaseException], ...],
        limit_error: type[BaseException],
        set_stance: Any,
    ) -> None:
        self.eager = eager
        self.compiled = compiled
        self.running = running
        self.compile_errors = compile_errors
        self.limit_error = limit_error
        self.set_stance = set_stance

    def forward_for(self, layer: Any) -> Any:
        """The ``forward`` set on ``layer``: :meth:`call` with the layer."""

        def forward(*args: Any, **kwargs: Any) -> Any:
            return self.call(layer, args, kwargs)

        return forward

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
        if kwargs.get("past_key_values") is not None:
            uncompiled["kv_cache"] += 1
            return self.eager(layer, *args, **kwargs)
        hidden_states = args[0] if args else kwargs["hidden_states"]
        if hidden_states.shape[0] == 1:
            uncompiled["one_row_batch"] += 1
            return self.eager(layer, *args, **kwargs)
        if running["stopped_compiling"] is not None:
            running["calls_after_stop"] += 1
            with self.set_stance("eager_on_recompile"):
                return self.compiled(layer, *args, **kwargs)
        running["compiled_calls"] += 1
        try:
            return self.compiled(layer, *args, **kwargs)
        except self.limit_error:
            reason = f"the layers reached the limit of {RECOMPILE_LIMIT} compiled graphs"
            return self._stop(reason, layer, args, kwargs)
        except self.compile_errors as exc:
            return self._stop(f"compilation failed: {_one_line(exc)}", layer, args, kwargs)

    def _stop(
        self, reason: str, layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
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


def _inactive(why_not: str) -> dict[str, Any]:
    """The report of a part that does not apply here."""
    return {"active": False, "modules": 0, "why_not": why_not}


def _one_line(error: BaseException) -> str:
    """``error`` as one line of at most 400 characters, for the report and the terminal."""
    text = " ".join(f"{type(error).__name__}: {error}".split())
    return text if len(text) <= 400 else text[:397] + "..."
