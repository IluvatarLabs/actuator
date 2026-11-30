"""The memory a training run needs, estimated from the model's ``config.json`` before any
weight is fetched.

One function computes it, :func:`estimate`, and one figure says what each GPU holds,
:func:`share` (one process and DDP: the whole training term; FSDP2: the shards plus what every
rank holds whole), which every reader uses: ``actuator train``
prints :func:`describe` of its recipe, the web app's model list renders :func:`model_list`,
``recipes/hardware.py`` picks the default model with it, and ``cli/launch.py`` chooses DDP or
FSDP2 with it (:func:`read_config`, :func:`settings_of`). It is an estimate and says so, and it
acts before anything is fetched, never after: what Actuator chose it fits
(``actuator train`` writes the largest of its default per-device batch and the default's
divisors whose figure fits the smallest card, with the accumulation raised by the same factor,
and where no batch fits in 16 bits, ``--low-memory``'s levers; :func:`fit_batch`); what the user
declared runs as declared, after one line that names what would fit; and a run is refused before the
download only when no batch can fit, its figure with no activations (``Share.floor``) above the
card. It is made for every model, in one of two ways. For the layouts it inventories
(:data:`LAYOUTS`) every term comes from the config's shapes. For any other model the weights,
gradients and optimizer terms come from its parameter count as the checkpoint's own safetensors
header gives it (huggingface_hub's ``get_safetensors_metadata``, its
``get_local_safetensors_metadata`` for a local folder or a cached snapshot; :func:`_count`), the
count accelerate's ``estimate-memory`` also starts from, and there is no activation term
(:attr:`Estimate.activations` ``None``): the floor still refuses a run no batch can fit, and
``actuator train`` writes the method's least per-device batch, with the accumulation raised to
keep the rows per optimizer step, since no larger batch can be shown to fit before training.
Where it cannot be made (the config or the header unreadable, a
method it does not model, Apple Silicon, padding-free batching without packing where no length
applies: on every engine but ``actuator``, and there with no ``training.max_length`` declared) it
raises :class:`Unavailable` with the reason, shown in its place, and the run proceeds as written.
On the ``actuator`` engine
padding-free batching truncates every row to a declared ``training.max_length`` before a
micro-batch's rows are joined into one sequence, so that sequence holds at most batch × length
tokens, the count the estimate takes every batch at.

The terms and their sources:

- **weights**: parameters times bytes per element, the dtype table of accelerate's
  ``estimate-memory`` (``accelerate/commands/estimate.py`` 1.14.0, ``gather_data``:
  float32 4, 16-bit 2); the parameter count derived from the config's shapes, or counted from
  the safetensors header (:func:`_count`: a packed format's values unpacked, two to a byte, as
  its own loader unpacks them). Under ``quantization: nf4``, and on a checkpoint stored in
  bitsandbytes 4-bit whatever the recipe declares (its own config governs), the linear layers'
  weights take 4.127 bits (QLoRA, Dettmers et al. 2023, section 3: 4-bit NormalFloat plus
  double-quantized constants, 8/64 + 32/(64·256) bits), and a mixture-of-experts model's expert
  tensors too where the run quantizes as it loads on one process; under FSDP2, and on a
  checkpoint stored in 4 bits, they stay in the load dtype (:attr:`_Count.experts`). On a
  checkpoint stored in MXFP4 only the experts take 4 bits under ``quantization: nf4``: its own
  config governs its load, and its linear layers stay in the load dtype (:func:`_held4`).
  Embeddings, output head and norms stay in the load dtype.
- **optimizer and gradients**, for the trainable parameters only: AdamW keeps two
  states shaped like each parameter (``torch.optim.AdamW``, ``zeros_like``); 8-bit AdamW
  2 bytes per parameter (transformers' "GPU memory usage" guide). LoRA adapters train in
  float32 (PEFT upcasts them), a 4-bit run's in bfloat16 (TRL casts them,
  ``sft_trainer.py:1166-1169``), full fine-tuning in the weights' dtype.
- **activations** at batch × length: the per-layer form of Korthikanti et al. 2022,
  "Reducing Activation Recomputation in Large Transformer Models", section 4.1 Eq. 1 and
  section 5
  (full recomputation keeps 2sbh per layer), rewritten for the Llama-family layer this
  stack trains, and the loss's own peak (TRL's chunked cross-entropy, which also bounds the
  actuator engine's own SFT loss, or Liger's fused loss); with checkpointing, the stored layer
  inputs plus the larger of one layer recomputed and the loss.
- **overhead**: the CUDA context and the caching allocator's reserve, measured.
- **the full-precision load**: the whole model in its load dtype on the training device: the
  measurements before and after training load it, the final one the exported model (merged in
  16 bits under ``quantization: nf4`` too, the artifact the user receives), and chat
  loads the same; on CUDA the held-out rows of a dense family
  (``schema.DENSE_UNSCALED_MODEL_TYPES``) are scored without a batch of full-vocabulary logits,
  while an ``lm-eval:<task>`` gate's own scoring, and every other model, still builds one.
  The peak is the larger of training and this load; neither scorer is counted.
- **the method**, each term from TRL 1.14.2's own data flow:
  DPO, ORPO and reward-model training forward each row's chosen and rejected answers as two
  sequences in one batch (``dpo_trainer.py:153-175``, the ORPO trainer's ``concatenated_forward``,
  ``reward_trainer.py:762-765``), so their tokens are twice the batch; DPO and KTO with full
  weights hold a frozen copy of the model as their reference (under LoRA the reference is the
  model with its adapter off, no copy), GRPO too when its ``beta`` is above 0
  (``grpo_trainer.py:979``); distillation holds the teacher's weights, in its checkpoint's
  precision (transformers 5.15 loads ``dtype="auto"``, ``modeling_utils.py:4136-4137``), and GRPO
  each ``rm:`` reward model's the same way, a sequence classifier with no output head.
  Without the chunked log-probabilities (``use_liger_kernel``: SFT, DPO and GRPO), DPO, KTO,
  ORPO and GRPO hold the full-vocabulary logits of the trained forward: two float32 copies (the
  logits and their log-softmax), fitted to runs without them of Qwen/Qwen2.5-7B-Instruct's LoRA
  DPO at 1 x 1024 and Qwen/Qwen2.5-0.5B-Instruct's LoRA GRPO, medians of three runs each on an
  RTX 3090 (about two copies of the completions' logits on GRPO); GRPO's only over the completions
  (``logits_to_keep``). ORPO holds
  half a copy more (:data:`METHOD_LOGITS`): TRL 1.14.2's ORPO takes the chosen half's NLL on a
  contiguous copy of that half's logits (``trl/experimental/orpo/orpo_trainer.py:772``, ``:777``,
  ``:795``) beside the log-probabilities over both halves (``:797``). KTO is counted as DPO is,
  one batch of sequences: its KL sequences are forwarded under ``torch.no_grad`` and their
  logits are freed when ``_compute_kl_logps`` returns (``kto_trainer.py:1403-1446``), before the
  policy's own forward (``:1462``, ``:1485``) and, under LoRA, before the reference's (``:1524``,
  ``:1533``), so no forward's logits are alive beside the two counted. A reward
  model scores each sequence with one number and holds no vocabulary logits. Distillation holds
  both models' full-vocabulary logits and their divergence, 40 bytes per token and vocabulary
  entry (``schema.training_defaults``' figure). GRPO and on-policy
  distillation count their completions at ``training.max_length`` and not their prompts, which
  TRL truncates nowhere and the estimate does not tokenize; the generation's cache is smaller
  than the training step's stored activations for these layouts and is not counted. A
  colocated vLLM engine's share of the GPU is set aside by the reader that knows the GPU
  (``recipes/hardware.fits``, :func:`actuator.recipes.hardware.colocated_share`).
- **each GPU's share** (:func:`share`), Unsloth Studio's per-GPU shape (the shardable parts
  divided by the GPUs, activations and overhead whole on each) plus what FSDP2 gathers whole.
  One process and DDP hold the whole training term on each GPU. Under FSDP2
  over N ranks the weights (a mixture's experts in the load dtype, :attr:`Estimate.experts`), the
  frozen reference or teacher (TRL shards a reference with
  ``prepare_fsdp``: ``dpo_trainer.py:973-974``, ``kto_trainer.py:974-975``,
  ``grpo_trainer.py:1146-1147``), the gradients and the optimizer state are divided by N; the
  activations, the loss's own tensors, :data:`OVERHEAD` and GRPO's ``rm:`` reward models (each rank
  loads one whole on its device, ``adapters/trl/methods.model_reward``) are whole on each; and
  :attr:`Estimate.gathered` adds the parameters every rank holds whole at the step's peak, each
  where torch 2.13 and accelerate 1.14.0 hold them (read; not measured): FSDP2 all-gathers a
  unit's parameters for its forward and again for its backward (``torch/distributed/fsdp/
  _fully_shard/_fully_shard.py:115-122``) into a flat buffer of the unit's whole size
  (``_fsdp_collectives.py:351-353``), and in the backward each unit prefetches the next one's
  all-gather (``_fsdp_param_group.py:576-585``, ``:829-831``), so two decoder layers are gathered
  while a layer is recomputed; accelerate makes the final norm and the output head one unit kept
  gathered from its forward (``reshard_after_forward: False``, ``accelerate/utils/fsdp_utils.py:
  751-768``) until its own backward reshards it (``_fsdp_param_group.py:609``, ``:638``), with the
  last decoder layer prefetched beside it, so the head and one layer are gathered while the loss
  runs; TRL's chunked DPO log-probabilities read that same head weight (``full_tensor()`` only
  where it is still a shard, ``dpo_trainer.py:1258-1263``), counted once. Each moment's units are
  added to that moment's activations, as the activation term takes the larger of one layer
  recomputed and the loss. Under ``--fsdp-offload`` the shards sit in CPU memory (torch's
  ``CPUOffloadPolicy``, ``_fsdp_api.py:183-189``) and each GPU holds the gathered units, the
  activations and the overhead. Every method under FSDP2 adds a per-GPU constant fitted to two
  measured FSDP2 runs, which these terms fall about 2 GiB short of at the runs'
  likely lengths, in part FSDP2's copy-out holding a unit's flat all-gather buffer beside its
  parameters' (:data:`FSDP2_UNEXPLAINED`). Not counted: a unit's unsharded gradient before its
  reduce-scatter (full fine-tuning's is one layer in size; LoRA's is the adapter's), and the
  gathered units are counted in the load dtype, under accelerate's bf16 mixed precision the
  dtype FSDP2 gathers a 16-bit checkpoint in (``utils/dataclasses.py:2117-2124``), twice it for
  full fine-tuning's float32 masters.
"""

from __future__ import annotations

import functools
import json
import math
import os
import subprocess
import sys
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, plain_error
from actuator.recipes import named
from actuator.recipes.hardware import detect
from actuator.recipes.schema import (
    DENSE_UNSCALED_MODEL_TYPES,
    TOGGLE_KINDS,
    ApplianceRecipe,
    hub_source,
    parse_recipe,
    training_defaults,
)

__all__ = [
    "Estimate", "Settings", "Share", "Unavailable", "as_loaded", "basis", "describe",
    "downloaded", "estimate", "fit_batch", "least_batch", "low_keys", "low_memory", "model_list",
    "read_config", "refittable", "settings_of", "share", "stored_quantization", "summary",
    "toggles", "train_default_settings", "weights",
]

GIB = 1024**3
_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
"""Bytes per element: accelerate's ``estimate-memory`` table (float32 = 4; float16 = /2)."""
NF4_BYTES = (4 + 8 / 64 + 32 / (64 * 256)) / 8
"""QLoRA, section 3: 4-bit NormalFloat, one 8-bit constant per 64 weights, one 32-bit constant
per 256 of those (double quantization): 4.127 bits per weight."""
AFFINE4_BYTES = (4 + 2 * 16 / 64) / 8
"""mlx-lm's ``affine4`` (``quantization: affine4``): 4 bits per weight and one 16-bit scale and
bias per group of 64 (mlx_lm 0.32.2 ``utils.py:1034-1042``, ``affine: (64, 4)``; mlx's
``quantized_matmul``, one scale and bias per group): 4.5 bits per weight."""
OVERHEAD = GIB
"""CUDA context plus allocator reserve. Measured (nvidia-smi
peak minus torch's reserved peak, then reserved minus allocated) on Qwen/Qwen2.5-7B-Instruct's
LoRA and QLoRA SFT at batch 2: the context 324 MiB on an RTX 3090 and 662 MiB on an RTX PRO 6000
Blackwell, the reserve 122-982 MiB (median 376) over twelve runs, three of each on each GPU;
662 + 376 rounds to 1 GiB."""
LOSS_CHUNK = 256
"""TRL 1.14.2's chunked cross-entropy works on 256 tokens at a time
(``_CHUNKED_LM_HEAD_CHUNK_SIZE``, ``trl/trainer/sft_trainer.py:88``)."""
LAYOUTS = ("llama", "mistral", "qwen2")
"""The model types whose decoder layer is the one inventoried in :func:`estimate`: separate
q, k, v and o projections, the gated MLP ``down(act(gate(x)) * up(x))``, two RMSNorms that
upcast to float32, no q/k norms (transformers 5.15 ``models/{llama,mistral,qwen2}``)."""
_FIELDS = ("vocab_size", "hidden_size", "num_hidden_layers", "intermediate_size",
           "num_attention_heads")
_PAIRED = ("dpo", "orpo", "reward")
"""The methods that forward each row's chosen and rejected answers as two sequences."""
_CHUNKED = ("sft", "dpo", "grpo")
"""The methods ``use_liger_kernel`` spares the full-vocabulary logits: Liger's fused loss on
SFT, TRL 1.14.2's chunked log-probabilities on DPO and GRPO; ORPO gets Liger's kernels only."""
FULL_LOGITS = 2
"""Float32 copies of the full-vocabulary logits a method holds without the chunked path (the
logits and their log-softmax), fitted to DPO and GRPO measurements (the module doc)."""
METHOD_LOGITS = {"orpo": 2.5}
"""A method's own count in place of :data:`FULL_LOGITS`, from its trainer's data flow: ORPO's
chosen half's NLL on a contiguous copy of that half's logits, half a copy more (TRL 1.14.2
``trl/experimental/orpo/orpo_trainer.py:777``, ``:795``). Not fitted: two measured ORPO peaks
of Qwen/Qwen2.5-0.5B-Instruct under LoRA at 1024 tokens, one run each (25.08 GiB allocated at
batch 8 on an RTX PRO 6000 Blackwell, 7.18 at batch 2 on an RTX 3090), agree with it within
0.1 GiB."""
FSDP2_UNEXPLAINED = int(2.07 * GIB)
"""Each GPU's bytes a run holds under FSDP2 beyond every term this module counts: a constant per
GPU, the same for every method, fitted as :data:`FULL_LOGITS`, SFT's count of five and
:data:`OVERHEAD` were. It rests on two measured FSDP2 runs, one of each method below,
Qwen/Qwen2.5-14B-Instruct@cf98f3b3 under LoRA on two RTX 3090s, each rank 0's peak allocated
(``torch.cuda.max_memory_allocated``), and on
their splits' token lengths by the 14B's chat template, as measured:

- the DPO, r 32, chunked log-probabilities, 2 x 1024: 21.38 GiB, 2.07 GiB above the terms with
  every row at 1024. Its split: 900 pairs, 40
  used; mean 346 tokens, p90 684, p99 931, max 1,050.
- the SFT, r 16, 4 x 2048: 21.61 GiB, 0.66 GiB below the terms with every
  row at 2048. Its split:
  1,800 rows, 80 used; mean 313 tokens, p50 249, p90 558, p99 1,350, max 2,633; 36 rows of
  1,024 tokens or more, 7 of 2,048 or more.

The estimate counts every row at ``max_length``, and both runs' rows ran shorter: at their
likely longest batches (the SFT's at 1,024-1,350 tokens, the DPO's at 931-1,024) the terms fall
1.7-2.8 GiB short of the SFT and 2.1-2.4 GiB short of the DPO. So the gap is FSDP2's, not one
method's, and the DPO run's full-length gap, the least it allows, is the constant. The likely
part of its cause, not shown to be all of it: FSDP2's copy-out holds a unit's flat all-gather
buffer (``torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py:351-353``) and the
per-parameter outputs it is copied into (``:457-491``) at once, about 1.45 GiB at the 14B's head
unit (152,064 x 5,120 in bf16). One process and DDP, which gather nothing, do not add it; there
the estimate meets measured one-GPU peaks within a few percent (Qwen/Qwen2.5-7B-Instruct's LoRA
DPO at 1 x 1024 on an RTX 3090, three runs each: chunked, 16,750-16,790 MiB process peak against
17,351 MiB with overhead; unchunked, 18,636-18,641 MiB allocated against 17,909). What would refit
it: rank 0's peak from FSDP2 runs whose every batch reaches ``max_length`` (packed rows, or rows
at least that long, so the convention is exact), at two batch sizes (a constant, or a term
growing with the tokens) and on a second model size (a constant, or a term growing with the
head unit, as the copy-out's part would)."""
DISTILL_BYTES = 40
"""Bytes per token and vocabulary entry distillation's loss holds (both models' logits and
their divergence; ``schema.training_defaults``)."""
_APPLE = ("calibrated on NVIDIA GPUs only; unverified on Apple Silicon, where the whole "
          "process footprint in unified memory is what must fit")
_COUNTED = "_actuator_counted"
"""The key :func:`read_config` adds to the config of a model whose layout it does not inventory:
the checkpoint's counted parameters (:class:`_Count`), or the :class:`Unavailable` that says why
they could not be counted, raised where the estimate needs them."""
_HEADER_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                 "U8": 1, "BOOL": 1}
"""Bytes per element of each safetensors dtype (the format's own list)."""
_HEADER_DTYPES = {"F32": "float32", "BF16": "bfloat16", "F16": "float16"}
_BNB_STATE = ".quant_state.bitsandbytes__"
"""How a bitsandbytes 4-bit checkpoint names a weight's quantization state, beside the packed
weight (transformers 5.15.1 ``quantizers/quantizer_bnb_4bit.py:173-181``: ``weight.absmax``,
``weight.quant_map``, ``weight.nested_absmax``, ``weight.nested_quant_map``,
``weight.quant_state.bitsandbytes__nf4`` or ``__fp4``)."""
_WEIGHT_FILES = (
    ("model.safetensors.index.json", "model.safetensors"),
    ("pytorch_model.bin.index.json", "pytorch_model.bin"),
)
"""A checkpoint's weights as transformers names them, safetensors first (5.15.1
``utils/__init__.py:279-282``): a sharded checkpoint's index, which lists its files, else the one
file."""


class Unavailable(Exception):
    """The estimate cannot be made; ``str()`` is the reason, shown in its place."""


class _Offline(Unavailable):
    """Offline, and the model's config.json is not on this computer."""


@dataclass(frozen=True)
class Settings:
    """What the estimate reads from a recipe, by the recipe's own names. ``dtype`` ``None``
    is the checkpoint's own; ``gradient_checkpointing`` and ``optim`` ``None`` are the
    trainer's defaults (on; AdamW)."""

    lora: bool
    dtype: str | None
    batch: int
    length: int
    lora_r: int = 0
    quantization: str | None = None
    gradient_checkpointing: bool | None = None
    optim: str | None = None
    activation_offloading: bool = False
    use_liger_kernel: bool = False
    kind: str = "sft"
    reference: bool = False
    """A frozen copy of the model beside it (DPO and KTO with full weights; GRPO with a beta)."""
    teacher: int = 0
    """Bytes of distillation's teacher, in its checkpoint's precision."""
    on_policy: bool = False
    """``length`` counts sampled completions (GRPO; on-policy distillation)."""
    reward_model: int = 0
    """Bytes of GRPO's ``rm:`` reward models, which score its completions on the training device."""
    engine: str | None = None
    """``training.engine``. On ``actuator``, SFT's ``use_liger_kernel`` switches on Liger's
    rotary kernel and RMSNorm only, never its loss, so the loss is counted as TRL's chunked
    cross-entropy, a bound on the engine's own SFT loss too (``engine_args.fused_loss``)."""
    modules_to_save: tuple[str, ...] = ()
    """``lora_args.modules_to_save``: the modules PEFT trains whole beside the adapter
    (:func:`_saved`); a string is taken as PEFT takes it, one name a character."""


@dataclass(frozen=True)
class Estimate:
    """Bytes per term of the training peak; ``scoring`` is the full-precision model's load on
    the same device, the measurements' before and after training (the final one the exported
    model, merged in 16 bits under nf4 too) and chat's. The peak is the larger."""

    dtype: str
    weights: int
    optimizer: int
    gradients: int
    activations: int | None
    """``None`` where the model's layer is not inventoried (:data:`LAYOUTS`): the count route
    has no activation term, so no batch is fitted by it (the module doc)."""
    overhead: int
    scoring: int
    frozen: int = 0
    """The frozen reference, teacher or reward model beside the trained model."""
    local: int = 0
    """Of ``frozen``, what each FSDP2 rank loads whole itself: GRPO's ``rm:`` reward models."""
    gathered: int = 0
    """Under FSDP2, the parameters every rank holds whole at the step's peak beside its shards,
    beyond the activations at that moment (the module doc, "each GPU's share")."""
    gathered_floor: int = 0
    """The same with no activations: the larger of two decoder layers and the head with one."""
    experts: int = 0
    """Under FSDP2, the bytes the expert tensors add to ``weights`` there, where it counts them in
    4 bits: FSDP2 holds them in the load dtype (:attr:`_Count.experts`)."""
    saved: int = 0
    """Parameters of the modules ``lora_args.modules_to_save`` trains whole (:func:`_saved`),
    whose copy, gradient and optimizer state are in ``weights``, ``gradients`` and ``optimizer``."""

    @property
    def floor(self) -> int:
        """The training term with no activations: the least any batch needs."""
        return self.weights + self.frozen + self.optimizer + self.gradients + self.overhead

    @property
    def training(self) -> int | None:
        """The training term at the run's batch; ``None`` where the activations are not
        estimated."""
        if self.activations is None:
            return None
        return self.floor + self.activations

    @property
    def peak(self) -> int:
        """The larger of training and the full-precision load; where the activations are not
        estimated, of the floor and that load, so a figure of at least what the run needs."""
        return max(self.floor if self.training is None else self.training, self.scoring)


@dataclass(frozen=True)
class Share:
    """What each GPU of a run holds by the estimate (:func:`share`): ``route`` ``one`` (one
    process), ``ddp`` (each GPU holds the whole model) or ``fsdp2`` (the GPUs share it),
    ``need`` the bytes at the run's batch, ``floor`` the same with no activations, the least
    any batch needs."""

    route: str
    need: int | None
    """``None`` where the estimate has no activation term (:attr:`Estimate.activations`)."""
    floor: int
    processes: int

    @property
    def where(self) -> str:
        """``on the GPU``, ``on each of the 2 GPUs (DDP)``, ``on each of the 2 GPUs (FSDP2)``."""
        if self.route == "one":
            return "on the GPU"
        return f"on each of the {self.processes} GPUs ({'DDP' if self.route == 'ddp' else 'FSDP2'})"


def share(e: Estimate, processes: int, card: int | None, *, offload: bool = False) -> Share:
    """Each GPU's share of the training under ``e``, on the route ``cli/launch.py`` takes for
    ``processes`` processes whose smallest card holds ``card`` bytes (``None``: unknown): one
    process, the whole training term; above one, DDP when the whole term fits the card or the
    card is unknown, FSDP2 when it does not or under ``--fsdp-offload`` (``offload``). The one
    figure the launcher and ``hardware.fits`` read; its terms and sources are the module doc's
    "each GPU's share". Where the activations are not estimated, the floor decides the route and
    ``need`` is ``None``."""
    whole, floor = e.training, e.floor
    if processes <= 1:
        return Share("one", whole, floor, 1)
    if not offload and (card is None or (floor if whole is None else whole) <= card):
        return Share("ddp", whole, floor, processes)
    shards = e.weights + e.experts + e.frozen - e.local + e.optimizer + e.gradients
    fixed = (0 if offload else shards // processes) + e.local + e.overhead + FSDP2_UNEXPLAINED
    need = None if e.activations is None else fixed + e.gathered + e.activations
    return Share("fsdp2", need, fixed + e.gathered_floor, processes)


def least_batch(kind: str) -> int:
    """The smallest per-device batch the method's trainer takes: 2 for KTO, whose KL term pairs
    the completions within a batch (TRL 1.14.2 ``kto_trainer.py:820-823``, under ``calculate_KL``,
    on for every loss but ``apo_zero_unpaired``, ``:791``; the schema refuses below 2 for every KTO
    recipe), else 1."""
    return 2 if kind == "kto" else 1


def refittable(kind: str, trainer_args: Mapping[str, Any] | None) -> bool:
    """Whether dividing the per-device batch by a whole factor and multiplying the accumulation by
    it leaves what the trainer derives from them unchanged. Everywhere the rows per optimizer step
    stay the same; GRPO's generation batch too, by TRL 1.14.2's rules (``grpo_config.py:1084-1103``,
    ``:1116-1121``): with neither of ``trainer_args``' ``generation_batch_size`` and
    ``steps_per_generation`` set, the generation batch is per-device batch × processes ×
    accumulation, unchanged; with ``generation_batch_size`` set, it stays whole batches of the
    smaller per-device batch, a divisor of the one it divided. With ``steps_per_generation`` set
    it would shrink with the batch and could break ``num_generations``' groups, so not then."""
    return not (kind == "grpo" and (trainer_args or {}).get("steps_per_generation") is not None)


def fit_batch(
    config: Mapping[str, Any],
    s: Settings,
    processes: int,
    card: int | None,
    room: int,
    *,
    offload: bool = False,
) -> tuple[Settings, Estimate, Share] | None:
    """The largest of ``s.batch``'s divisors, down to :func:`least_batch`, whose :func:`share` (on
    the route at that batch) is at most ``room`` bytes, with its estimate and share; ``None`` where
    none is. ``card`` decides the route, ``room`` is what the share must fit (the card less a
    colocated vLLM's share). A divisor, so the caller multiplies the accumulation by the whole
    factor ``s.batch // batch`` and the rows per optimizer step stay the same (``_fit_vllm``'s
    rule applied to the batch, ``recipes/train.py``); for a power of two, as ``train`` writes,
    the divisors are its halves. ``None`` too where the activations are not estimated, which no
    batch can be fitted by: ``train`` then writes the method's least (``recipes/train.py``)."""
    for batch in range(s.batch, least_batch(s.kind) - 1, -1):
        if s.batch % batch:
            continue
        fitted = replace(s, batch=batch)
        e = estimate(config, fitted)
        each = share(e, processes, card, offload=offload)
        if each.need is None:
            return None
        if each.need <= room:
            return fitted, e, each
    return None


@dataclass(frozen=True)
class _Shape:
    vocab: int
    hidden: int
    layers: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    tied: bool
    dtype: str
    stored4: bool = False
    """The checkpoint is stored in bitsandbytes 4-bit: its linear weights load in 4 bits."""

    def modules(self) -> dict[str, tuple[int, int]]:
        """(in, out) features of each projection in one layer."""
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        h, i = self.hidden, self.intermediate
        return {"q_proj": (h, q), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (q, h),
                "gate_proj": (h, i), "up_proj": (h, i), "down_proj": (i, h)}

    @property
    def linear(self) -> int:
        """The decoder layers' linear weights (biases are left out: under 0.01%)."""
        return self.layers * sum(a * b for a, b in self.modules().values())

    @property
    def parameters(self) -> int:
        embeddings = self.vocab * self.hidden * (1 if self.tied else 2)
        return embeddings + self.linear + (2 * self.layers + 1) * self.hidden


def stored_quantization(config: Mapping[str, Any]) -> str | None:
    """``nf4`` where the checkpoint is stored in bitsandbytes 4-bit (its config's
    ``quantization_config`` sets ``load_in_4bit``, the field transformers itself takes a checkpoint
    for bitsandbytes 4-bit by, whatever its ``quant_method`` says: 5.15.1 ``quantizers/auto.py:
    278-282``), which loads in 4 bits whatever a recipe declares and is counted as ``quantization:
    nf4`` is (4.127 bits a weight, nf4 or fp4 alike); else ``None``."""
    quantization = config.get("quantization_config")
    if isinstance(quantization, Mapping) and quantization.get("load_in_4bit"):
        return "nf4"
    return None


def as_loaded(config: Mapping[str, Any], s: Settings) -> Settings:
    """``s`` as the model loads: on a checkpoint stored in bitsandbytes 4-bit
    (:func:`stored_quantization`) a LoRA run's base is in 4 bits whatever the recipe declares (the
    checkpoint's own config governs), so its settings read ``quantization: nf4``, and neither the
    estimate's words nor ``--low-memory``'s levers (:func:`low_keys`) add a second quantization."""
    stored = stored_quantization(config)
    if stored is not None and s.lora and s.quantization is None:
        return replace(s, quantization=stored)
    return s


def _inventoried(config: Mapping[str, Any]) -> bool:
    """Whether the estimate reads every term from the config's shapes: a layout it inventories,
    in 16 or 32 bits or stored in bitsandbytes 4-bit."""
    return config.get("model_type") in LAYOUTS and (
        "quantization_config" not in config or stored_quantization(config) is not None
    )


def _shape(config: Mapping[str, Any]) -> _Shape:
    kind = config.get("model_type")
    if kind not in LAYOUTS:
        raise Unavailable(f"model type {kind!r} is not one whose layer it inventories "
                           f"({', '.join(LAYOUTS)})")
    stored4 = stored_quantization(config) is not None
    if "quantization_config" in config and not stored4:
        raise Unavailable("the checkpoint is stored quantized by a method the run does not train "
                           "from (its config's quantization_config)")
    missing = [key for key in _FIELDS if not isinstance(config.get(key), int)]
    dtype = config.get("dtype") or config.get("torch_dtype") or "float32"
    if missing or dtype not in _BYTES:
        raise Unavailable(f"the config lacks {', '.join(missing) or 'a dtype it reads'}")
    heads = config["num_attention_heads"]
    return _Shape(
        vocab=config["vocab_size"],
        hidden=config["hidden_size"],
        layers=config["num_hidden_layers"],
        intermediate=config["intermediate_size"],
        heads=heads,
        kv_heads=config.get("num_key_value_heads") or heads,
        head_dim=config.get("head_dim") or config["hidden_size"] // heads,
        # Absent, the head is counted untied: the larger count.
        tied=bool(config.get("tie_word_embeddings", False)),
        dtype=dtype,
        stored4=stored4,
    )


@dataclass(frozen=True)
class _Count:
    """What the count route reads of a checkpoint (:func:`_count`): its safetensors header, and
    the config's ``vocab_size``, ``hidden_size`` and ``num_hidden_layers``."""

    parameters: int
    """Every parameter as the load holds it, a packed format's values unpacked."""
    quantizable: int
    """Of them, those a 4-bit load may hold in 4 bits: the linear layers' weights (two dimensions,
    neither the vocabulary: not the embeddings or the output head) and every expert tensor; which
    it does hold is :func:`_held4`'s."""
    experts: int
    """Of ``quantizable``, the expert tensors' (:func:`_count`): held in 4 bits only where the run
    quantizes the checkpoint as it loads on one process. Under FSDP2, which shards no 4-bit expert
    parameter, and on a checkpoint stored in bitsandbytes 4-bit, whose quantization does not reach
    them, they stay in the load dtype (``adapters/trl/appliance._load_model``)."""
    adapted: int | None
    """In plus out features, summed over the linear weights PEFT's ``all-linear`` adapts (every
    linear layer but the output head; not an expert tensor, which transformers 5 holds fused in a
    parameter of its own, not a linear layer): an adapter of rank r holds r times this many.
    ``None`` where a packed format hides those shapes (bitsandbytes 4-bit)."""
    leaves: tuple[tuple[str, int], ...]
    """``(module name, parameters)`` of each tensor, a packed format's values unpacked: what
    :func:`_saved` matches ``modules_to_save`` against."""
    tied: bool
    """Its output layer shares the input embeddings' weight, stored once (:func:`_count`)."""
    stored4: bool
    mxfp4: bool
    """The checkpoint is stored in MXFP4, whose own config governs its load: transformers takes no
    second quantization config beside it (5.15.1 ``quantizers/auto.py:251-258``), so the load adds
    no bitsandbytes config and holds only the experts in 4 bits (:func:`_held4`)."""
    vocab: int
    hidden: int
    layers: int
    dtype: str


def _base(shape: _Shape, width: int, quantization: str | None) -> int:
    """The base model's weights in bytes: every parameter at ``width``, or the decoder's linear
    weights in 4 bits (:data:`NF4_BYTES` for ``nf4``, :data:`AFFINE4_BYTES` for ``affine4``)
    and the rest at ``width``."""
    if quantization is not None:
        per = AFFINE4_BYTES if quantization == "affine4" else NF4_BYTES
        return int(shape.linear * per + (shape.parameters - shape.linear) * width)
    return shape.parameters * width


def _counted(config: Mapping[str, Any]) -> _Count:
    """The count :func:`read_config` attached to a config it does not inventory, or the reason it
    could not be made, raised; a config read without it (a dictionary of one's own) has none."""
    counted = config.get(_COUNTED)
    if isinstance(counted, _Count):
        return counted
    if isinstance(counted, Unavailable):
        raise counted
    raise Unavailable(f"model type {config.get('model_type')!r} is not one whose layer it "
                       f"inventories ({', '.join(LAYOUTS)}), and its weights were not counted")


def _held4(c: _Count, quantization: str | None, *, sharded: bool) -> int:
    """Of ``c``'s parameters, those the load holds in 4 bits with the base in ``quantization``
    (``None``: none), as ``adapters/trl/appliance._load_model`` holds them: the linear layers'
    weights where bitsandbytes holds them, on a checkpoint stored in bitsandbytes 4-bit or one
    whose load adds ``quantization``'s config, never beside an MXFP4 checkpoint's own config
    (:attr:`_Count.mxfp4`); the experts where the load holds them as it loads, never on a
    checkpoint stored in bitsandbytes 4-bit, whose quantization does not reach them, nor under
    FSDP2 (``sharded``), which shards no 4-bit expert parameter (:attr:`_Count.experts`)."""
    if quantization is None:
        return 0
    linear = c.quantizable - c.experts if c.stored4 or not c.mxfp4 else 0
    return linear + (0 if c.stored4 or sharded else c.experts)


def _saved(leaves: Sequence[tuple[str, int]], targets: Sequence[str]) -> int:
    """Parameters of the modules ``lora_args.modules_to_save`` names (``targets``), each of which
    PEFT trains whole: it matches every module whose name ends with a target (peft 0.21.2
    ``utils/other.py`` ``_set_trainable``, ``key.endswith(target_key)``) and wraps it in a
    ``ModulesToSaveWrapper`` that keeps the original frozen and trains a copy, so the copy, its
    gradient and its optimizer state are what the run adds. A tensor counts once, under the
    module that holds it or any module above it that matches."""
    if not targets:
        return 0
    total = 0
    for module, count in leaves:
        parts = module.split(".")
        names = (".".join(parts[:end]) for end in range(len(parts), 0, -1))
        if any(name.endswith(tuple(targets)) for name in names):
            total += count
    return total


def _parted(leaves: Sequence[tuple[str, int]], targets: Sequence[str], layer: int) -> int:
    """Parameters the export of a tied model holds beyond the base's, where ``modules_to_save``
    trains its embeddings or its output layer (``layer`` parameters each) whole: PEFT trains each
    as a layer of its own, and the merged model is saved, and loaded again, with both."""
    return layer if _saved([leaf for leaf in leaves if leaf[1] == layer], targets) else 0


def _layout_leaves(shape: _Shape, reward: bool) -> tuple[tuple[str, int], ...]:
    """``(module name, parameters)`` of an inventoried layout's modules, by transformers 5's names
    for its causal model (``models/{llama,mistral,qwen2}``): the embeddings, each layer's
    projections and two norms, the final norm, and ``lm_head`` (a reward model's score head is a
    single row per label, left out)."""
    rows = [("model.embed_tokens", shape.vocab * shape.hidden), ("model.norm", shape.hidden)]
    for layer in range(shape.layers):
        for name, (a, b) in shape.modules().items():
            block = "self_attn" if name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            rows.append((f"model.layers.{layer}.{block}.{name}", a * b))
        for norm in ("input_layernorm", "post_attention_layernorm"):
            rows.append((f"model.layers.{layer}.{norm}", shape.hidden))
    if not reward:
        rows.append(("lm_head", shape.vocab * shape.hidden))
    return tuple(rows)


def weights(
    config: Mapping[str, Any],
    *,
    quantization: str | None = None,
    dtype: str | None = None,
    sharded: bool = False,
) -> int:
    """Bytes of a model's weights as loaded in ``dtype`` (``None``: its checkpoint's own
    precision), and under ``quantization`` at 4 bits what the load holds in 4 bits (:func:`_held4`,
    with ``sharded`` for FSDP2): what a second copy of the model (vLLM's beside training,
    mlx-lm-lora's reference) holds before any cache (``recipes/hardware``), and what a
    whole-model load holds (the measurements, the merge; ``cli/launch.py``). A checkpoint stored
    in 4 bits is counted in full precision unless ``quantization`` is given: the measurements and
    the merge load it dequantized; a caller counting its 4-bit load passes
    :func:`stored_quantization`."""
    if _inventoried(config):
        shape = _shape(config)
        return _base(shape, _BYTES[dtype or shape.dtype], quantization)
    c = _counted(config)
    width = _BYTES[dtype or c.dtype]
    if quantization is None:
        return c.parameters * width
    per = AFFINE4_BYTES if quantization == "affine4" else NF4_BYTES
    held = _held4(c, quantization, sharded=sharded)
    return int(held * per + (c.parameters - held) * width)


def checkpoint_dtype(config: Mapping[str, Any]) -> str:
    """The precision a checkpoint's weights are stored in, as :func:`weights` reads it."""
    return _shape(config).dtype if _inventoried(config) else _counted(config).dtype


def estimate(config: Mapping[str, Any], s: Settings) -> Estimate:
    """The estimate for one model ``config`` (a parsed ``config.json``, as :func:`read_config`
    reads it) under ``s``: every term from the config's shapes for a layout it inventories, else
    the count route (:func:`_counted_estimate`)."""
    if not _inventoried(config):
        return _counted_estimate(_counted(config), s)
    shape = _shape(config)
    if shape.stored4 and not s.lora:
        raise Unavailable("the checkpoint is stored in 4 bits, where only a LoRA adapter trains")
    dtype = s.dtype or shape.dtype
    width = _BYTES[dtype]  # weights and activations: the run computes in its load dtype
    modules = shape.modules()
    # The base's 4 bits: the recipe's under LoRA (the schema puts nf4 under lora: only), or a
    # stored checkpoint's own, which governs whether or not the caller applied as_loaded.
    base4 = (s.quantization or ("nf4" if shape.stored4 else None)) if s.lora else None
    quantized = base4 is not None
    adapters = shape.layers * s.lora_r * sum(a + b for a, b in modules.values()) if s.lora else 0
    trainable = adapters if s.lora else shape.parameters
    trained_width = (2 if quantized else 4) if s.lora else width
    base = _base(shape, width, base4)
    # The modules lora_args.modules_to_save trains whole: a copy each in the load dtype, with its
    # gradient and optimizer state (_saved).
    reward = s.kind == "reward"
    leaves = _layout_leaves(shape, reward)
    saved = _saved(leaves, s.modules_to_save) if s.lora else 0
    eight = s.optim is not None and "8bit" in s.optim
    weights = base + adapters * trained_width + saved * width
    gradients = trainable * trained_width + saved * width
    optimizer = (trainable * (2 if eight else 2 * trained_width)
                 + saved * (2 if eight else 2 * width))

    # Activations, bytes per token at the run's width (Korthikanti et al. Eq. 1, 16-bit
    # terms, rewritten for this layer): attention 2h +
    # 10q (its shared input; Q and K after rotary; K and V repeated to every head, which
    # transformers' sdpa path does when a padding mask is present; the kernel's own output
    # and the projection's contiguous input; no s^2 term: sdpa and FlashAttention keep only
    # a log-sum-exp), the gated MLP 2h + 8i (input, gate, its activation, up, product), and
    # two RMSNorms 12h (each keeps its float32 upcast and its 16-bit result; the engine's own,
    # engine_args.fused_norm, keeps its input and its result and no upcast, fastpath/norm.py, so
    # 12h bounds it). No dropout.
    sequences = 2 if s.kind in _PAIRED else 1
    tokens, h, i = s.batch * sequences * s.length, shape.hidden, shape.intermediate
    q = shape.heads * shape.head_dim
    layer = (2 * h + 10 * q + 2 * h + 8 * i + 12 * h) * width // 2
    if s.lora and not quantized and width == 2:
        # PEFT casts each adapted module's 16-bit input to its float32 adapter and keeps it.
        layer += 4 * sum(a for a, _ in modules.values())
    working = layer * tokens
    if quantized:  # bitsandbytes dequantizes one weight at a time for its matmul
        working += max(a * b for a, b in modules.values()) * width
    if s.kind == "reward":
        loss = 0  # one score per sequence: no vocabulary logits
    elif s.kind == "distill":
        loss = DISTILL_BYTES * tokens * shape.vocab
    elif _liger_loss(s):
        loss = 0  # Liger's fused loss: logits a few tokens at a time, never the whole head
    elif s.kind != "sft":  # the trained forward's full-vocabulary logits
        loss = int(METHOD_LOGITS.get(s.kind, FULL_LOGITS) * tokens * shape.vocab * 4)
    else:
        # TRL's chunked cross-entropy (sft_trainer.py:101-119): 256 x vocab float32 tensors:
        # logits, log-probabilities, their exponential and the product in the forward (the
        # negation follows .sum(dim=-1), a 256-vector), and their gradients in the backward.
        # The count of five is fitted: it is where the terms but the overhead meet torch's
        # allocated peak on OVERHEAD's twelve 7B SFT runs, not a count of named tensors.
        # No copy of the head: TRL 1.14 projects in the hidden states' dtype,
        # `(h @ w.to(h.dtype).t()).float()` (sft_trainer.py:106; TRL 1.13.0, PR #6863), and
        # the hidden states reach it in the weights' dtype, so `w.to(h.dtype)` is the head
        # itself at 16 and at 32 bits (read on TRL 1.14.2 inside train(), bf16 autocast on
        # and off). TRL 1.9.2 upcast a 16-bit head to float32 per chunk.
        # A float32 head under TRL's default bf16 autocast is copied to bf16 by autocast's own
        # cast of the chunk matmul (inside accelerate's autocast-wrapped forward), on the
        # forward and the recompute, with a bf16 gradient: not counted, so the full-weight
        # SFT figure for Qwen/Qwen2.5-0.5B-Instruct at batch 2 x 64 is about 1 GiB low
        # (derived from source; unmeasured).
        # The same term bounds the actuator engine's own SFT loss (engine_args.fused_loss): its
        # one buffer of logits holds at most 1024 bytes per vocabulary entry
        # (fastpath/loss.py's _ROW_BYTES), under the 5 x 256 x 4 counted here, and its two
        # buffers the size of the hidden states (their gradient, and its scaled copy in the
        # backward) are no more than TRL's route holds: its reordered copy of every position's
        # hidden state (sft_trainer.py:198-199) and that indexing's gradient.
        loss = 5 * LOSS_CHUNK * shape.vocab * 4
    # What stays alive through the backward pass, and what one layer's recompute adds at its own
    # moment; the activations are the first plus the larger of that and the loss.
    if s.activation_offloading:  # TRL keeps what the backward pass needs in CPU memory
        alive, during = 0, working
    elif s.gradient_checkpointing is not False:  # the layer inputs, then one layer recomputed
        alive, during = shape.layers * tokens * h * width, working
    else:  # every layer's activations are alive when the loss runs
        alive, during = shape.layers * layer * tokens, 0
    activations = alive + max(during, loss)
    # FSDP2's whole-held parameters at each of those moments (the module doc, "each GPU's
    # share"): two decoder layers while one is recomputed (the one computed and the one
    # prefetched), the head and the prefetched last layer while the loss runs; a layer's linear
    # weights in their stored width (4-bit under nf4) with its adapters, the head at the load
    # width. Only `share`'s FSDP2 route adds them; one process and DDP hold them in `weights`.
    per = (AFFINE4_BYTES if base4 == "affine4" else NF4_BYTES) if quantized else width
    unit = int(shape.linear / shape.layers * per) + adapters // shape.layers * trained_width
    head = shape.vocab * shape.hidden * width
    gathered = max(during + 2 * unit, loss + head + unit) - max(during, loss)
    # The full-precision load, the journey's largest beside training, which picks the model:
    # the measurements before and after training load the model in its load dtype, the final
    # one the exported model, which a quantized run exports merged in 16 bits (the artifact
    # the user receives), and chat loads the same. On CUDA the held-out scorer holds
    # no batch of full-vocabulary logits for a DENSE_UNSCALED_MODEL_TYPES family (Liger's
    # fused linear cross-entropy); lm-eval's own scoring and every other model still build one.
    # Neither scorer is counted here.
    parted = (_parted(leaves, s.modules_to_save, shape.vocab * shape.hidden)
              if shape.tied and not reward else 0)
    scoring = (shape.parameters + parted) * width + OVERHEAD
    frozen = s.teacher + s.reward_model + (base if s.reference else 0)
    return Estimate(dtype, weights, optimizer, gradients, activations, OVERHEAD, scoring, frozen,
                    local=s.reward_model, gathered=gathered,
                    gathered_floor=max(2 * unit, head + unit), saved=saved)


def _counted_estimate(c: _Count, s: Settings) -> Estimate:
    """The estimate of a model whose layer is not inventoried: :func:`estimate`'s terms but the
    activations, from the counted parameters (:class:`_Count`). Under LoRA the adapters, their
    gradients and their optimizer state come from ``adapted`` (rank × in plus out features, the
    count the inventoried route takes over its seven projections), the base in 4 bits under
    ``quantization`` or on a checkpoint stored so, as the load holds it (:func:`_held4`); full
    fine-tuning trains every parameter in the weights' dtype. The adapters train in bfloat16 where
    the linear layers are held in 4 bits (TRL casts them where bitsandbytes holds those,
    ``is_loaded_in_4bit``, ``sft_trainer.py:1002``, ``:1166-1169``), else in float32, as on an
    MXFP4 checkpoint under ``quantization: nf4``. No activation term (``None``), so
    :attr:`Estimate.training` is unknown and :attr:`Estimate.floor` the bound.
    :attr:`Estimate.experts` is what FSDP2 adds by holding the experts in the load dtype. FSDP2's
    gathered units are a decoder layer's share of the 4-bit-able weights, as FSDP2's load holds
    them, with its adapters, and the output head: two layers, or the head and one."""
    if c.stored4 and not s.lora:
        raise Unavailable("the checkpoint is stored in 4 bits, where only a LoRA adapter trains")
    if s.lora and c.adapted is None:
        raise Unavailable("the checkpoint stores its linear layers packed in bitsandbytes' 4 "
                           "bits, which hides the shapes the adapter's size is counted from")
    dtype = s.dtype or c.dtype
    width = _BYTES[dtype]
    # The base's 4 bits: the recipe's under LoRA, or a stored checkpoint's own.
    base4 = (s.quantization or ("nf4" if c.stored4 else None)) if s.lora else None
    # The linear layers held in 4 bits (bitsandbytes; mlx's affine4), never beside MXFP4's config.
    linear4 = base4 is not None and (c.stored4 or not c.mxfp4)
    adapters = s.lora_r * (c.adapted or 0) if s.lora else 0
    trainable = adapters if s.lora else c.parameters
    trained_width = (2 if linear4 else 4) if s.lora else width
    per = AFFINE4_BYTES if base4 == "affine4" else NF4_BYTES
    held = _held4(c, base4, sharded=False)
    sharded = _held4(c, base4, sharded=True)  # FSDP2 holds no expert in 4 bits
    base = int(held * per + (c.parameters - held) * width)
    # A reward model loads as a sequence classifier, with no output layer (lm_head) of its own:
    # the model's own names (the header's, less that layer).
    reward = s.kind == "reward"
    leaves = [(name, n) for name, n in c.leaves if not (reward and name.endswith("lm_head"))]
    saved = _saved(leaves, s.modules_to_save) if s.lora else 0  # trained whole (_saved)
    eight = s.optim is not None and "8bit" in s.optim
    weights = base + adapters * trained_width + saved * width
    gradients = trainable * trained_width + saved * width
    optimizer = (trainable * (2 if eight else 2 * trained_width)
                 + saved * (2 if eight else 2 * width))
    layer = (sharded * per + (c.quantizable - sharded) * width) / c.layers
    unit = int(layer) + adapters // c.layers * trained_width
    gathered = max(2 * unit, c.vocab * c.hidden * width + unit)
    parted = _parted(leaves, s.modules_to_save, c.vocab * c.hidden) if c.tied and not reward else 0
    frozen = s.teacher + s.reward_model + (base if s.reference else 0)
    return Estimate(dtype, weights, optimizer, gradients, None, OVERHEAD,
                    (c.parameters + parted) * width + OVERHEAD, frozen, local=s.reward_model,
                    gathered=gathered, gathered_floor=gathered,
                    experts=int((held - sharded) * (width - per)), saved=saved)


def _liger_loss(s: Settings) -> bool:
    """Whether the loss never holds the whole head's logits under ``s``: ``use_liger_kernel`` on
    a method :data:`_CHUNKED` names, except SFT on the actuator engine (:attr:`Settings.engine`)."""
    return s.use_liger_kernel and s.kind in _CHUNKED and not (
        s.kind == "sft" and s.engine == "actuator"
    )


def low_keys(s: Settings) -> dict[str, Any]:
    """``--low-memory``'s levers (the named recipe ``low-memory``, the one list) that are off
    under ``s`` and that its method takes, by the recipe key: the base in 4 bits under LoRA,
    an 8-bit optimizer, Liger where the method takes it (``schema.TOGGLE_KINDS``)."""
    low = {}
    for key, value in named.read("low-memory").items():
        field = key.removeprefix("training.")
        if (getattr(s, field) == value or (field == "quantization" and not s.lora)
                or (field == "optim" and "8bit" in (s.optim or ""))
                or (field == "use_liger_kernel"
                    and s.kind not in TOGGLE_KINDS["use_liger_kernel"][0])):
            continue
        low[key] = value
    return low


def low_memory(s: Settings) -> Settings:
    """``s`` with every ``--low-memory`` lever its method takes switched on: what the named
    recipe ``low-memory`` composes (``recipes/hardware.fits``' ``fits_low_memory``)."""
    return replace(s, **{key.removeprefix("training."): v for key, v in low_keys(s).items()})


def _lower(config: Mapping[str, Any], s: Settings) -> list[tuple[dict[str, Any], Estimate]]:
    """``({"key", "value", "peak_gib"}, estimate)`` for each of ``--low-memory``'s levers that is
    off and that the method takes (:func:`low_keys`), by its recipe key; then all of them at
    once, the named recipe ``low-memory`` (key ``recipe``, as a refusal's remedy names one); then
    gradient checkpointing when it is off and the activations are estimated, the one term it
    changes."""
    rows: list[tuple[str, Any, Estimate]] = []
    low = low_keys(s)
    for key, value in low.items():
        rows.append((key, value, estimate(config, replace(s, **{key.removeprefix("training."): value}))))
    if len(low) > 1:
        rows.append(("recipe", "low-memory", estimate(config, low_memory(s))))
    if s.gradient_checkpointing is False and _inventoried(config):
        rows.append(("training.gradient_checkpointing", True,
                     estimate(config, replace(s, gradient_checkpointing=True))))
    return [({"key": key, "value": value, "peak_gib": round(e.peak / GIB, 1)}, e)
            for key, value, e in rows]


def _estimated(
    document: Mapping[str, Any],
) -> tuple[Settings, Estimate, list[tuple[dict[str, Any], Estimate]]]:
    """The recipe's settings, its estimate and each toggle's (:func:`_lower`): the one
    computation :func:`describe`, :func:`toggles` and :func:`summary` read. Raises
    :class:`Unavailable` where the estimate cannot be made."""
    recipe = parse_recipe(document)
    config = read_config(recipe.model)
    s = as_loaded(config, settings_of(recipe))
    return s, estimate(config, s), _lower(config, s)


_UNCOUNTED = (
    "before the activations, which are not estimated for this model's layers, so whether a batch "
    "fits is found when training starts (actuator train writes the method's least per-device "
    "batch, with the accumulation that keeps the rows per optimizer step)"
)
"""What a count-route estimate (:attr:`Estimate.activations` ``None``) leaves out, in words."""


def _of(s: Settings, e: Estimate) -> str:
    """What an estimate is of, in words: :func:`basis` in its dtype, and what a count-route one
    leaves out (:data:`_UNCOUNTED`)."""
    return f"{basis(s)} in {e.dtype}" + ("" if e.activations is not None else f", {_UNCOUNTED}")


def toggles(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The rows :func:`describe` prints under "Peak with each toggle", as data: ``[{"key",
    "value", "peak_gib"}]``, the recipe key and the value that switches the toggle on, and the
    peak in GiB with it on; ``{"key": "recipe", "value": "low-memory"}`` is every
    ``--low-memory`` lever at once. Empty where every toggle is on; raises :class:`Unavailable`
    where the estimate cannot be made."""
    return [row for row, _ in _estimated(document)[2]]


def summary(document: Mapping[str, Any]) -> dict[str, Any]:
    """The estimate as data, ``{"peak_gib", "basis", "toggles"}``: the peak in GiB, what it is
    of (as :func:`model_list` says it) and :func:`toggles`; what ``actuator train --dry-run
    --json`` prints as its ``estimate``. Raises :class:`Unavailable` where it cannot be made."""
    s, main, rows = _estimated(document)
    return {
        "peak_gib": round(main.peak / GIB, 1),
        "basis": _of(s, main),
        "toggles": [row for row, _ in rows],
    }


def settings_of(recipe: ApplianceRecipe) -> Settings:
    """The recipe's :class:`Settings`, with the appliance's defaults for undeclared keys, read
    from the resolved device lane (``trainer_settings``: ``training:``, else ``sft:``). A
    distillation recipe's teacher, and each ``rm:`` reward model of a GRPO recipe
    (:func:`_reward_model`), is counted from its own ``config.json`` (:func:`read_config`),
    which raises :class:`Unavailable` when it cannot be read."""
    kind = recipe.transform.kind
    t = recipe.trainer_settings
    if t.device == "mps" or t.engine == "mlx":
        raise Unavailable(_APPLE)
    # A length the author set, in either spelling (the schema's own test beside padding-free).
    declared = any(
        getattr(block, "max_length", None) is not None for block in (recipe.training, recipe.sft)
    )
    if t.padding_free and not t.packing and not (t.engine == "actuator" and declared):
        # No length applies: on TRL's route (every engine but actuator, the appliance's own test
        # in `_sft`) no max_length reaches the trainer, and on the actuator engine none was
        # declared, so `t.max_length` is the fixture's 64, never applied. The collator joins each
        # micro-batch's rows into one sequence (sft_trainer.py:498-501), so the activations are
        # bounded by the sum of the batch's longest rows, which nothing here reads (the data step
        # does not tokenize); the other terms alone are no bound on the peak. On the actuator
        # engine a declared length truncates every row before that join, so the joined sequence
        # holds at most batch x max_length tokens: the count `estimate` takes, every row at the
        # full length.
        raise Unavailable(
            f"training.padding_free without training.packing, and with no training.max_length "
            f"declared, applies no length (TRL 1.14.2 joins each micro-batch's rows into one "
            f"sequence, sft_trainer.py:498-501), so the activations are bounded by the sum of "
            f"the training data's {t.per_device_train_batch_size} longest rows "
            f"(training.per_device_train_batch_size), which the estimate does not read; without "
            f"them the other terms are no bound on the peak")
    # The load's dtype, the appliance's rule (`_model_options`): the declared lane's dtype
    # (`training.dtype`, `sft.dtype` also accepted); float32 for full weights, TRL's own default
    # under its bf16 autocast, so the weights, gradients and AdamW's state at 4 bytes;
    # the checkpoint's own under LoRA. The measurements' term (counted at float32, though they
    # load the checkpoint's own) stays below the training term, so it never sets the peak.
    if t.dtype is not None:
        dtype = t.dtype
    else:
        dtype = None if recipe.lora is not None else "float32"
    lora = recipe.lora is not None
    passed = dict(recipe.lora_args) if lora else {}  # PEFT's own keys, as lora_args sets them
    teacher = 0
    if kind == "distill" and recipe.transform.teacher_model is not None:
        teacher = weights(read_config(recipe.transform.teacher_model))
    scorers = 0
    if kind == "grpo":  # only GRPO's trainer loads one; elsewhere only the gate reads a reward
        for item in (recipe.transform.reward or "").split(","):
            head, equals, _weight = item.rpartition("=")  # probes.reward's grammar (_entries)
            entry = (head if equals else item).strip()
            if entry.startswith("rm:") and entry.removeprefix("rm:").strip():
                scorers += _reward_model(entry.removeprefix("rm:").strip())
    return Settings(
        lora=lora,
        dtype=dtype,
        batch=t.per_device_train_batch_size,
        length=t.max_length,
        lora_r=0 if recipe.lora is None else recipe.lora.r,
        quantization=recipe.quantization,
        gradient_checkpointing=t.gradient_checkpointing,
        optim=t.optim,
        activation_offloading=t.activation_offloading,
        use_liger_kernel=t.use_liger_kernel,
        kind=kind,
        reference=not lora and (kind in ("dpo", "kto") or (kind == "grpo" and bool(t.beta))),
        teacher=teacher,
        on_policy=kind == "grpo" or (kind == "distill" and t.distill_on_policy),
        reward_model=scorers,
        engine=t.engine,
        modules_to_save=tuple(passed.get("modules_to_save") or ()),
    )


def _reward_model(model: str) -> int:
    """Bytes of an ``rm:`` reward model as ``adapters/trl/methods.model_reward`` loads it onto
    the training device: transformers' sequence classifier, in its checkpoint's precision
    (``from_pretrained``'s ``dtype="auto"``, transformers 5.15.1 ``modeling_utils.py:4136-4137``),
    the base model with its embeddings once and a one-number score head in place of the output
    head (``GenericForSequenceClassification``, ``modeling_layers.py:121-126``)."""
    config = read_config(model)
    if not _inventoried(config):  # counted with its head: a bound above it
        return weights(config)
    shape = replace(_shape(config), tied=True)
    return shape.parameters * _BYTES[shape.dtype]


def train_default_settings() -> Settings:
    """LoRA SFT at ``actuator train``'s defaults (``training_defaults``' SFT batch, length and
    rank): what a train job of the web app runs unless its form says otherwise."""
    train = {k.split(".")[-1]: v for k, (v, _) in training_defaults("sft", lora=True).items()}
    return Settings(lora=True, dtype=None, batch=train["per_device_train_batch_size"],
                    length=train["max_length"], lora_r=train["r"])


_METHOD_WORDS = {
    "dpo": "DPO", "kto": "KTO", "orpo": "ORPO", "grpo": "GRPO", "distill": "distillation",
    "reward": "reward-model training",
}


def basis(s: Settings) -> str:
    """What an estimate under ``s`` is of, in words: ``LoRA at batch 4 x 2048 tokens`` (SFT),
    ``DPO with LoRA at batch 8 x 1024 tokens, two sequences per row``."""
    method = "full fine-tuning" if not s.lora else "QLoRA" if s.quantization else "LoRA"
    if s.kind == "sft":
        return f"{method} at batch {s.batch} x {s.length} tokens"
    what = "completions" if s.on_policy else "tokens"
    pairs = ", two sequences per row (chosen and rejected)" if s.kind in _PAIRED else ""
    return f"{_METHOD_WORDS[s.kind]} with {method} at batch {s.batch} x {s.length} {what}{pairs}"


def read_config(model: str) -> dict[str, Any]:
    """The model's ``config.json`` (:func:`_config_json`); for a model whose layout the estimate
    does not inventory, with its parameters counted from its safetensors header (:func:`_count`)
    under a key of its own, or the reason they could not be, which the estimate raises where it
    needs them, so a reader of the config alone is never refused for the count."""
    config = _config_json(model)
    if _inventoried(config):
        return config
    try:
        counted: _Count | Unavailable = _count(model, config)
    except Unavailable as why:
        counted = why
    return {**config, _COUNTED: counted}


def _offline() -> bool:
    """huggingface_hub's offline switch, read when this runs as well as when it was imported."""
    from huggingface_hub import constants

    flag = os.environ.get("HF_HUB_OFFLINE", "").upper() in constants.ENV_VARS_TRUE_VALUES
    return flag or bool(constants.HF_HUB_OFFLINE)


def _config_json(model: str) -> dict[str, Any]:
    """The model's ``config.json``: a local directory's; else the Hugging Face cache's
    (huggingface_hub's ``try_to_load_from_cache``); else, online, that one file downloaded
    into the cache by ``hf_hub_download``, which honours ``HF_ENDPOINT`` and the token as the
    run's own load does. Never the weights. ``HF_HUB_OFFLINE`` is read when this runs as
    well as when huggingface_hub was imported, so setting it later still keeps it local."""
    local = Path(model).expanduser()
    if local.is_dir():
        return _load(local / "config.json")
    try:  # with the trl extra; the base install has none
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
    except ImportError:
        raise Unavailable("huggingface_hub is not installed") from None
    from huggingface_hub.errors import HFValidationError

    repo, revision = hub_source(model)
    try:
        cached = try_to_load_from_cache(repo, "config.json", revision=revision)
    except HFValidationError as exc:  # the library's own check of the name, the first one made
        raise ActuatorRefusal(plain_error(exc)) from None
    if isinstance(cached, str):
        return _load(Path(cached))
    if _offline():
        raise _Offline(f"offline (HF_HUB_OFFLINE), and {repo}'s config.json is not in the "
                       f"Hugging Face cache")
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return _load(Path(hf_hub_download(repo, "config.json", revision=revision)))
    except (LocalEntryNotFoundError, ConnectionError, TimeoutError):  # no network, not cached
        raise _Offline(f"offline (the Hub could not be reached), and {repo}'s config.json is "
                       f"not in the Hugging Face cache") from None
    except OSError as exc:  # the Hub answered (gated, private, misnamed), or the cache's disk
        # A plain reason, never the library's class or its request id (huggingface_hub's own
        # classes: a gated repository is one kind of the HTTP errors it raises).
        from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, HfHubHTTPError

        if isinstance(exc, GatedRepoError):
            why = f"the Hugging Face Hub keeps {repo} gated, and this computer has no access to it"
        elif isinstance(exc, EntryNotFoundError):
            why = f"{repo} holds no config.json"
        elif isinstance(exc, HfHubHTTPError):
            why = (f"the Hugging Face Hub did not give {repo}'s config.json: the model is "
                   f"private, or its name or revision is wrong")
        else:
            why = (f"{repo}'s config.json could not be saved in the Hugging Face cache "
                   f"({exc.strerror or 'the write failed'})")
        raise Unavailable(why) from None


def _count(model: str, config: Mapping[str, Any]) -> _Count:
    """The parameters of ``model`` as its load holds them, counted from its safetensors header
    (:func:`_tensors`), never its weights (O(KB) a file) and never by a model's name. Each tensor:

    - a packed format's values are unpacked as its own loader unpacks them: MXFP4's ``*_blocks``
      hold two values a byte, their ``*_scales`` one scale a block of 32 (transformers 5.15.1
      ``integrations/mxfp4.py:273-283``); a bitsandbytes 4-bit weight two values each byte of its
      storage dtype holds (bitsandbytes 0.50.2 ``backends/cuda/ops.py:392``), its quantization
      state (:data:`_BNB_STATE`) no parameters;
    - one of fewer than two dimensions (a norm, a bias) stays in the load dtype, and so does one
      with the vocabulary as a dimension (the embeddings, the output head), which neither
      bitsandbytes nor PEFT's ``all-linear`` takes;
    - an expert tensor (one under an ``experts`` module, ``.experts.`` in its name: the tensors
      transformers 5 loads fused into one stacked parameter of a layer's experts, 5.15.1
      ``conversion_mapping.py:523-531``, ``:791-799``, where bitsandbytes and PEFT's ``all-linear``
      take no linear layer; a shared expert stays one) carries no adapter; any other of two
      dimensions is a linear layer's weight, and adapted. Which of them a 4-bit load holds in 4
      bits is :func:`_held4`'s.

    Refused, as the run refuses them: a checkpoint stored quantized by any method but
    bitsandbytes 4-bit or MXFP4."""
    quantization = config.get("quantization_config")
    method = quantization.get("quant_method") if isinstance(quantization, Mapping) else None
    stored4 = stored_quantization(config) is not None
    if quantization is not None and not stored4 and method != "mxfp4":
        raise Unavailable(f"the checkpoint is stored quantized "
                           f"({method or 'by an unnamed method'}), which the run does not train "
                           f"from")
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    fields = {key: text.get(key) for key in ("vocab_size", "hidden_size", "num_hidden_layers")}
    missing = [key for key, value in fields.items() if not isinstance(value, int) or value < 1]
    if missing:  # stored under another name (GPT-2's n_embd), or left to its class's default
        read = _read_by_transformers(json.dumps(config, sort_keys=True), tuple(missing))
        if isinstance(read, str):
            raise Unavailable(f"the config has no {', '.join(missing)} by those names, and "
                               f"transformers, which reads the names each model stores them "
                               f"under, {read}")
        fields.update({key: read.get(key) for key in missing})
        missing = [key for key in missing if not isinstance(fields[key], int) or fields[key] < 1]
        if missing:
            raise Unavailable(f"transformers reads no {', '.join(missing)} from the config")
    vocab = fields["vocab_size"]
    tensors = _tensors(model)
    names = {name for name, _dtype, _shape in tensors}
    packed = {name.partition(_BNB_STATE)[0] for name in names if _BNB_STATE in name}
    parameters = quantizable = experts = adapted = 0
    hidden_shapes = False
    floats: dict[str, int] = {}
    leaves: list[tuple[str, int]] = []
    embeddings = 0
    for name, dtype, shape in tensors:
        numel = math.prod(shape)
        head, sep, _ = name.partition(".weight.")
        if sep and f"{head}.weight" in packed:  # that weight's quantization state
            continue
        module = name.rpartition(".")[0]
        if name in packed:  # bitsandbytes 4-bit: two values in each byte of its storage
            values = numel * _HEADER_BYTES.get(dtype, 1) * 2
            parameters, quantizable, hidden_shapes = parameters + values, quantizable + values, True
            leaves.append((module, values))
            continue
        stem, _, suffix = name.rpartition("_")
        if suffix == "scales" and f"{stem}_blocks" in names:  # MXFP4's block scales
            continue
        if suffix == "blocks" and f"{stem}_scales" in names:  # MXFP4: two values a byte
            parameters, quantizable = parameters + numel * 2, quantizable + numel * 2
            experts += numel * 2 if ".experts." in name else 0
            leaves.append((module, numel * 2))
            continue
        parameters += numel
        leaves.append((module, numel))
        if sorted(shape) == sorted((vocab, fields["hidden_size"])):  # an embedding layer's shape
            embeddings += 1
        if dtype in _HEADER_DTYPES:
            floats[dtype] = floats.get(dtype, 0) + numel
        # Norms and biases (a mixture's biases are stacked, two dimensions); the embeddings and the
        # output head.
        if len(shape) < 2 or name.endswith("bias") or vocab in shape:
            continue
        if ".experts." in name:
            quantizable, experts = quantizable + numel, experts + numel
        elif len(shape) == 2:
            quantizable += numel
            adapted += shape[0] + shape[1]
    declared = text.get("dtype") or text.get("torch_dtype") or config.get("dtype") or config.get(
        "torch_dtype"
    )
    dtype = declared if declared in _BYTES else (
        _HEADER_DTYPES[max(floats, key=floats.__getitem__)] if floats else None
    )
    if dtype is None or not parameters:
        raise Unavailable("its safetensors header holds no floating-point weights it counts")
    # A tied checkpoint stores the shared weight once; its output layer, lm_head in transformers'
    # causal models, is a module all the same. transformers 5.15.1 ties by the tie_word_embeddings
    # of the config the loaded class takes (modeling_utils.py get_expanded_tied_weights_keys): the
    # text config where the auto class swaps it in (models/auto/auto_factory.py, Qwen3.5's causal
    # model), the whole config for a composite class (Gemma 4's conditional generation). Its auto
    # mapping decides which, and this tier does not import it, so a tie either config states
    # counts; so does one embedding-shaped tensor with no lm_head weight stored, whose output
    # layer is tied or built afresh.
    own = any(  # a weight of its own, not only a bias, which a tied layer may store
        name.rpartition(".")[0].endswith("lm_head") and not name.endswith(".bias")
        for name in names
    )
    tied = not own and (
        embeddings == 1 or any(part.get("tie_word_embeddings") for part in (text, config))
    )
    if tied:
        leaves.append(("lm_head", vocab * fields["hidden_size"]))
    return _Count(
        parameters=parameters,
        quantizable=quantizable,
        experts=experts,
        leaves=tuple(leaves),
        adapted=None if hidden_shapes else adapted,
        tied=tied,
        stored4=stored4,
        mxfp4=method == "mxfp4",
        vocab=vocab,
        hidden=fields["hidden_size"],
        layers=fields["num_hidden_layers"],
        dtype=dtype,
    )


_CONFIG_READING = """\
import json, sys
try:
    from transformers import CONFIG_MAPPING, AutoConfig
except ImportError:
    raise SystemExit(print("null"))
raw = json.load(sys.stdin)
if raw.get("model_type") not in CONFIG_MAPPING:
    raise SystemExit(print(json.dumps(f"does not know model type {raw.get('model_type')!r}")))
try:
    config = AutoConfig.for_model(**raw).get_text_config()
except (KeyError, ValueError, TypeError):  # a config its class does not read
    raise SystemExit(print("{}"))
print(json.dumps({key: getattr(config, key, None) for key in sys.argv[1:]}))
"""


@functools.cache  # one child a config, as _tensors reads a header once a process
def _read_by_transformers(config: str, keys: tuple[str, ...]) -> dict[str, Any] | str:
    """``keys`` of ``config``'s text part as transformers reads them: the config class of its
    ``model_type`` (``AutoConfig.for_model``), which maps each to the name a family stores it
    under (its ``attribute_map``: GPT-2's ``n_embd`` for ``hidden_size``) and fills its class
    defaults, and that class's text config (``get_text_config``). Read in a child process, as
    :mod:`~actuator.recipes.hardware` reads the placement, since this package does not import
    transformers; else why it could not read them (the base install has none). ``config`` is
    the config as JSON."""
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CONFIG_READING, *keys],
            input=config,
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
        read = json.loads(done.stdout.splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return "could not be run to read them"
    return "is not installed" if read is None else read


@functools.cache
def _tensors(model: str) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    """``(name, safetensors dtype, shape)`` of every tensor ``model``'s checkpoint holds, read
    from its safetensors header once a process: a local folder's, or the Hugging Face cache's
    snapshot where every weight file is there (:func:`_cached_snapshot`), by huggingface_hub's
    ``get_local_safetensors_metadata``; else, online, the Hub's, by its
    ``get_safetensors_metadata``, which reads each file's header by a ranged request, never the
    weights (huggingface_hub 1.32.0 ``hf_api.py:6869``). Raises :class:`Unavailable`, or
    :class:`_Offline` where the Hub cannot be asked."""
    try:  # with the trl extra; the base install has none
        from huggingface_hub import get_local_safetensors_metadata, get_safetensors_metadata
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            NotASafetensorsRepoError,
            SafetensorsParsingError,
        )
    except ImportError:
        raise Unavailable("huggingface_hub is not installed") from None
    local = Path(model).expanduser()
    repo, revision = (str(local), None) if local.is_dir() else hub_source(model)
    folder = local if local.is_dir() else _cached_snapshot(repo, revision, _WEIGHT_FILES[:1])
    if folder is None and _offline():
        raise _Offline(f"offline (HF_HUB_OFFLINE), and {repo}'s weights are not in the Hugging "
                       f"Face cache to count")
    try:
        if folder is not None:
            metadata = get_local_safetensors_metadata(folder)
        else:
            metadata = get_safetensors_metadata(repo, revision=revision)
    except NotASafetensorsRepoError:
        raise Unavailable(f"{repo} holds no safetensors weights, whose header it counts") from None
    except (SafetensorsParsingError, ValueError):  # a header, or a sharded index, not as written
        raise Unavailable(f"{repo}'s safetensors header could not be read") from None
    except GatedRepoError:
        raise Unavailable(f"the Hugging Face Hub keeps {repo} gated, and this computer has no "
                           f"access to it") from None
    except HfHubHTTPError as exc:
        raise Unavailable(f"the Hugging Face Hub did not give {repo}'s weights' header: it answered "
                           f"{exc.response.status_code}") from None
    except OSError as exc:  # a file of the folder unreadable, or the network (an OSError there)
        raise _Offline(f"{repo}'s weights' header could not be read "
                       f"({exc.strerror or 'the Hub could not be reached'})") from None
    except Exception as exc:  # the Hub's client on a network failure (httpx's TransportError)
        from actuator.errors import refusal_record

        try:
            code = refusal_record(exc)["code"]
        except TypeError:  # no plain sentence names it: a defect, raised as it is
            raise exc from None
        if code not in ("hub_unreachable", "offline_missing"):
            raise
        raise _Offline(f"the Hub could not be reached, and {repo}'s weights are not in the "
                       f"Hugging Face cache to count") from None
    return tuple(
        (name, info.dtype, tuple(info.shape))
        for file in metadata.files_metadata.values()
        for name, info in file.tensors.items()
    )


def _cached_snapshot(
    repo: str, revision: str | None, names: Sequence[tuple[str, str]] = _WEIGHT_FILES
) -> Path | None:
    """The Hugging Face cache's folder of ``repo`` at ``revision`` where it holds every weight
    file of the first of ``names`` (a sharded checkpoint's index and each file it lists, else the
    one file) the cache knows, read through huggingface_hub's cache API
    (``try_to_load_from_cache``: no network, never a file's size); else ``None``."""
    from huggingface_hub import try_to_load_from_cache

    def cached(filename: str) -> str | None:
        found = try_to_load_from_cache(repo, filename, revision=revision)
        return found if isinstance(found, str) else None

    for index, single in names:
        found = cached(index)
        if found is not None:
            try:
                files = set(json.loads(Path(found).read_bytes())["weight_map"].values())
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return None
            return Path(found).parent if files and all(map(cached, files)) else None
        found = cached(single)
        if found is not None:
            return Path(found).parent
    return None


def downloaded(model: str) -> bool:
    """Whether ``model``'s weight files at its pinned revision are all in the Hugging Face cache
    (:func:`_cached_snapshot`, safetensors first, then ``.bin``, transformers' own names); a local
    model directory is on this computer. ``False`` where huggingface_hub is not installed, which
    is the cache's reader."""
    local = Path(model).expanduser()
    if local.is_dir():
        return True
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        return False
    repo, revision = hub_source(model)
    return _cached_snapshot(repo, revision) is not None


def _load(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise Unavailable(f"{path} could not be read as JSON: {exc.args[-1]}") from None
    if not isinstance(config, dict):
        raise Unavailable(f"{path} is not a JSON object")
    return config


def _gib(n: int) -> str:
    return f"{n / GIB:.1f}"


def describe(document: Mapping[str, Any]) -> str:
    """What ``actuator train`` prints before anything is fetched or run: YAML comment
    lines, so a dry run's output stays a recipe."""
    try:
        s, main, options = _estimated(document)
    except Unavailable as why:
        return _comment([f"Memory estimate: none here: {why}. The run proceeds as written."])
    gib = _gib
    held = " and ".join(name for name, present in (
        ("teacher", s.teacher), ("reward model", s.reward_model), ("reference", s.reference),
    ) if present)
    frozen = f" + the frozen {held} {gib(main.frozen)}" if main.frozen else ""
    overhead = (f" + overhead {gib(main.overhead)} (the GPU runtime and its allocator's reserve, "
                f"measured on CUDA).")
    if main.training is None:  # the count route: no activation term
        lines = [
            (f"Memory estimate, from the model's config.json and its weights' safetensors header "
             f"(an estimate, not a measurement): at least {gib(main.peak)} GiB on the training "
             f"device, {basis(s)} in {main.dtype}, {_UNCOUNTED}."),
            (f"Training before its activations {gib(main.floor)} GiB: weights "
             f"{gib(main.weights)}{frozen} + optimizer {gib(main.optimizer)} + gradients "
             f"{gib(main.gradients)}{overhead}"),
        ]
    else:
        lines = [
            (f"Memory estimate, from the model's config.json (an estimate, not a measurement): "
             f"about {gib(main.peak)} GiB on the training device at its peak, {basis(s)} in "
             f"{main.dtype}."),
            (f"Training {gib(main.training)} GiB: weights {gib(main.weights)}{frozen}"
             + f" + optimizer {gib(main.optimizer)} + gradients {gib(main.gradients)} + "
             f"activations {gib(main.activations)} ({_activations(s)}){overhead} "
             + (f"Every sampled completion is taken at the full {s.length} tokens; the prompts' "
                f"own tokens are not counted (TRL truncates no prompt, and the estimate does not "
                f"read the rows)." if s.on_policy
                else f"Every sequence is taken at the full {s.length} tokens.")),
        ]
    if s.lora and s.modules_to_save:
        named = ", ".join(s.modules_to_save)
        lines.append(
            f"lora_args.modules_to_save ({named}): PEFT trains a copy of each module it names "
            f"whole beside the adapter, here {main.saved:,} parameters, counted with their "
            f"gradients and optimizer state."
            if main.saved
            else f"lora_args.modules_to_save ({named}) names none of this model's modules as the "
            f"estimate reads them, so nothing is counted for it."
        )
    training = document.get("training") or {}
    if training.get("use_vllm") and training.get("vllm_mode") not in ("server", "async"):
        lines.append("vLLM, generating on the same GPU, takes its own share of the GPU's memory "
                     "besides this (TRL's vllm_gpu_memory_utilization, 0.3 by default).")
    if main.scoring > (main.floor if main.training is None else main.training):
        final = "the exported model, merged" if s.lora else "the exported model"
        families = ", ".join(sorted(DENSE_UNSCALED_MODEL_TYPES))
        lines.append(f"The measurements before and after training load the model in "
                     f"{main.dtype} on the same device (the final one {final}), as chat does: "
                     f"{gib(main.scoring)} GiB, the peak. On CUDA they score the held-out rows "
                     f"of a {families} model without a batch of full-vocabulary logits; an "
                     f"lm-eval task's own scoring, and every other model, still builds one, "
                     f"which this does not count.")
    if options:
        lines.append("Peak with each toggle (its recipe key). All but gradient checkpointing "
                     "need CUDA and the cuda extra:")
    rows = []
    for row, e in options:
        term = e.floor if e.training is None else e.training
        rows.append(f"    {row['peak_gib']:>5.1f} GiB  {_label(row)}"
                    + (f" (training {gib(term)}; the peak is the full-precision load)"
                       if e.scoring > term else ""))
    return _comment(lines, rows)


def _label(row: Mapping[str, Any]) -> str:
    """A toggle's row as :func:`describe` names it: ``training.optim: paged_adamw_8bit``, a
    boolean as YAML writes it, and every ``--low-memory`` lever at once as
    ``all of these: --low-memory``."""
    if row["key"] == "recipe":
        return f"all of these: --{row['value']}"
    value = row["value"]
    return f"{row['key']}: {str(value).lower() if isinstance(value, bool) else value}"


def _activations(s: Settings) -> str:
    """What the activation term holds under these settings, as :func:`estimate` adds it."""
    if s.kind == "reward" or _liger_loss(s):
        loss = ""
    elif s.kind == "distill":
        loss = "both models' full-vocabulary logits and their divergence"
    elif s.kind != "sft":
        loss = "the full-vocabulary logits"
    else:
        loss = "the loss's float32 tensors"
    if s.gradient_checkpointing is False and not s.activation_offloading:
        return "every layer's activations" + (f" plus {loss}" if loss else "")
    one = "one layer's activations" if s.activation_offloading else "one layer recomputed"
    peak = f"the larger of {one} and {loss}" if loss else one
    if s.activation_offloading:
        return f"{peak}; offloading keeps the rest in CPU memory"
    return f"the layer inputs kept for the backward pass plus {peak}"


def _comment(paragraphs: Sequence[str], rows: Sequence[str] = ()) -> str:
    """YAML comment lines: each paragraph wrapped at 88 columns, each row as it is."""
    wrap = {"break_long_words": False, "break_on_hyphens": False}
    lines = [line for text in paragraphs for line in
             textwrap.wrap(text, 88, initial_indent="# ", subsequent_indent="#   ", **wrap)]
    return "\n".join([*lines, *(f"# {row}" for row in rows)]) + "\n\n"


def model_list(models: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """For the web app's model list: each listed model's peak for what its train job runs,
    LoRA SFT at ``actuator train``'s defaults, its config read as the CLI reads it; absent,
    in plain words, on Apple Silicon's GPU lane (unverified there) and where it cannot be
    made."""
    if detect().kind == "mps":
        why = f"No memory estimate: {_APPLE}; the measured run beside it is the number to compare."
        return [{"id": entry["id"], "absent": why} for entry in models]
    out: list[dict[str, Any]] = []
    for entry in models:
        try:
            config = read_config(f"{entry['id']}@{entry['revision']}")
            s = as_loaded(config, train_default_settings())
            main = estimate(config, s)
        except _Offline:
            out.append({"id": entry["id"], "absent": "No memory estimate yet: this model's "
                        "details are not on this computer and it is offline."})
            continue
        except Unavailable as why:
            out.append({"id": entry["id"], "absent": f"No memory estimate: {why}."})
            continue
        out.append({"id": entry["id"], "gib": round(main.peak / GIB, 1), "basis": _of(s, main)})
    return out
