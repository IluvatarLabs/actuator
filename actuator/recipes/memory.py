"""The memory a training run needs, estimated generically from a model's ``config.json``
before any weight is fetched.

One function computes it, :func:`estimate`, and one figure says what each GPU holds, :func:`share`
(one process and DDP: the whole training term; FSDP2: the shards plus what every rank holds whole),
which every reader uses: ``actuator train`` prints :func:`describe` of its recipe,
``recipes/hardware.py`` picks the default model with it, and ``cli/launch.py`` chooses DDP or FSDP2
with it (:func:`read_config`, :func:`settings_of`).

Every term — weights, gradients, optimizer states, and activations — is derived generically
from standard Hugging Face ``config.json`` fields (reading ``text_config`` / ``decoder`` for
multimodal models and top-level fields for causal models): ``vocab_size``, ``hidden_size``,
``num_hidden_layers``, ``intermediate_size``, ``num_attention_heads``,
``num_key_value_heads``, ``head_dim``, ``sliding_window``, and mixture-of-experts fields
(``num_local_experts`` / ``n_routed_experts`` / ``num_experts``, ``num_experts_per_tok``,
``moe_intermediate_size``). When a checkpoint also carries vision/audio towers or packed
formats, :func:`read_config` reads the exact parameter breakdown from its safetensors headers
(:func:`_count`) while still computing activations generically from the text decoder config so
batch fitting works for every architecture.

Apple Silicon unified-memory runs (``training.engine: mlx`` or ``device: mps``) are estimated
natively, including ``quantization: affine4`` (4.5 bits/weight) and ``mlx-lm-lora`` reference
copies for DPO/GRPO. A Mac run must also fit its steps outside training
(:attr:`Estimate.after`): on the Mac engine, the adapter fused into a 16-bit copy of the model and
both models scored in 16 bits, whatever the bits it trained in; on the general engine, the load
on the CPU and the move to the GPU. The run's own check and the preview judge the larger figure.

By default (``strict_eval=False``), evaluation runs in-process on the already-loaded model
(toggling the LoRA adapter with zero extra VRAM spike), so 7B/8B QLoRA runs fit comfortably on
8-16 GiB consumer GPUs. Opt-in strict export verification (``strict_eval=True``) accounts for
the full-precision 16-bit merged reload (:attr:`Estimate.strict_scoring`).
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import subprocess
import sys
import textwrap
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, as_refusal
from actuator.recipes import named
from actuator.recipes.optimizers import (
    get_custom_optimizer,
    is_actgra_optimizer,
    is_custom_optimizer,
)
from actuator.recipes.schema import (
    TOGGLE_KINDS,
    ApplianceRecipe,
    ESSection,
    hub_source,
    is_gguf_source,
    offload_layers_active,
    parse_recipe,
    run_dtype,
    training_defaults,
)

__all__ = [
    "Estimate",
    "HarnessMemoryEstimate",
    "SHARED_BACKBONE_TARGET",
    "Settings",
    "Share",
    "Unavailable",
    "all_linear",
    "as_loaded",
    "basis",
    "bitsandbytes_4bit",
    "checkpoint_dtype",
    "describe",
    "downloaded",
    "estimate",
    "estimate_harness_memory",
    "experts_adapted",
    "fit_batch",
    "freezes_moe_router",
    "is_excluded_lora_target_name",
    "is_moe_router_name",
    "is_routed_expert_name",
    "is_shared_backbone_targets",
    "least_batch",
    "low_keys",
    "low_memory",
    "outside",
    "read_config",
    "refittable",
    "resolve_shared_backbone_modules",
    "settings_of",
    "share",
    "shared_backbone_linear",
    "stored_quantization",
    "summary",
    "toggles",
    "train_default_settings",
    "validate_init_adapter_envelope",
    "weights",
]

GIB = 1024**3
_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
"""Bytes per element: accelerate's ``estimate-memory`` table (float32 = 4; float16/bfloat16 = 2)."""
NF4_BYTES = (4 + 8 / 64 + 32 / (64 * 256)) / 8
"""QLoRA, section 3: 4-bit NormalFloat with double quantization: 4.127 bits per weight."""
AFFINE4_BYTES = (4 + 2 * 16 / 64) / 8
"""mlx-lm's ``affine4``: 4 bits per weight plus one 16-bit scale and bias per group of 64 (4.5 bits)."""
MXFP4_BYTES = 17 / 32
"""Bytes a value of an MXFP4 stack takes as stored: 4 bits plus one 8-bit scale per 32 values."""
OVERHEAD = GIB
"""CUDA context plus caching allocator reserve (measured ~1 GiB)."""
MLX_OVERHEAD = int(1.1 * GIB)
"""On the Mac engine, what runs beside the model's bytes: the Metal runtime and MLX's buffer pool
in the mlx-lm process that holds the model, and Actuator's own process, which starts it and
runs beside it (measured with Qwen3-0.6B and Qwen3-4B: at most 0.61 GiB and 0.42 GiB), rounded
up."""
FUSE_SHARD = 5 * GIB
"""mlx-lm's fuse loads the 16-bit model whole and saves the fused one in files of at most 5 GiB
(``utils.MAX_FILE_SIZE_GB``), computing each file's fused weights while the originals are still
held (``fuse.py``, ``utils.save_model(donate_model=False)``): at most one file's worth more
(measured: Qwen3-0.6B 2.8 GiB for its 1.1 GiB, Qwen3-4B 10.4 GiB for its 7.5 GiB)."""
MPS_LEFT = 0.27
"""On a Mac's general engine, of the weights' bytes, what the process keeps beside the model on the
GPU after loading it on the CPU and moving it there (``model.to("mps")``): measured on this Mac
0.22 (Qwen3-0.6B), 0.27 (Qwen3-4B), 0.13 (gemma-4-E2B-it), outside the GPU allocator's own
(``torch.mps.driver_allocated_memory`` is within 0.5 GiB of the weights)."""
LOSS_CHUNK = 256
"""Chunked cross-entropy chunk size in tokens (TRL / fused chunked CE)."""
_PAIRED = ("dpo", "orpo", "simpo", "reward")
"""The methods that forward each row's chosen and rejected answers as two sequences."""
_CHUNKED = ("sft", "dpo", "grpo")
"""The methods ``use_liger_kernel`` spares the full-vocabulary logits."""
FULL_LOGITS = 2
"""Float32 copies of full-vocabulary logits held without chunked log-probabilities."""
METHOD_LOGITS = {"orpo": 2.5}
"""Per-method override for full-vocabulary logit copies (ORPO holds chosen NLL beside both halves)."""
FSDP2_UNEXPLAINED = int(2.07 * GIB)
"""Measured per-GPU FSDP2 runtime overhead beyond sharded/gathered parameter and activation terms."""
DISTILL_BYTES = 40
"""Bytes per token and vocabulary entry distillation's loss holds."""
SELF_DISTILL_BYTES = 20
"""Bytes per sampled-answer token and vocabulary entry TRL's self-distillation loss holds
(``trl.experimental.sdft``): both models' scores in the run's precision, the float32 copies
autocast makes of each for ``logsumexp`` (an op it runs in float32) with its temporary, and the
backward pass's gradient and recomputed softmax. Measured: Qwen2.5-0.5B-Instruct, batch 2,
bfloat16 on an RTX 3090, peaked at 6.8 GiB with a 1,018-token answer and 7.72 GiB with a
1,169-token one, about 18 to 20 bytes per entry over the rest of the run's memory."""
_COUNTED = "_actuator_counted"
"""Optional key :func:`read_config` attaches for exact safetensors tensor counts."""
_HEADER_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}
_HEADER_DTYPES = {"F32": "float32", "BF16": "bfloat16", "F16": "float16"}
_BNB_STATE = ".quant_state.bitsandbytes__"
_WEIGHT_FILES = (
    ("model.safetensors.index.json", "model.safetensors"),
    ("pytorch_model.bin.index.json", "pytorch_model.bin"),
)
_EXPERT_COUNT_KEYS = ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts")
_TEXT_SECTIONS = ("text_config", "decoder", "generator")
_MULTIMODAL_KEYS = ("vision_config", "audio_config", "visual_config")


class Unavailable(Exception):
    """The estimate cannot be made; ``str()`` is the reason, shown in its place."""


class _Offline(Unavailable):
    """Offline, and the model's config.json is not on this computer."""


@dataclass(frozen=True)
class Settings:
    """What the estimate reads from a recipe, by the recipe's own names. ``dtype`` ``None``
    is the checkpoint's own; ``gradient_checkpointing`` and ``optim`` ``None`` are the
    trainer's defaults (on on CUDA; off on MLX; AdamW)."""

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
    """A frozen copy of the model beside it (full-weight DPO/KTO/GRPO, or MLX DPO/GRPO)."""
    teacher: int = 0
    """Bytes of distillation's teacher, in its checkpoint's precision."""
    on_policy: bool = False
    """``length`` counts sampled completions (GRPO; on-policy distillation)."""
    reward_model: int = 0
    """Bytes of GRPO's ``rm:`` reward models, which score its completions on the training device."""
    engine: str | None = None
    """``training.engine`` (``actuator``, ``trl``, ``unsloth``, ``mlx``)."""
    modules_to_save: tuple[str, ...] = ()
    """``lora_args.modules_to_save``: modules PEFT trains whole beside the adapter."""
    lora_targets: str | tuple[str, ...] = "all-linear"
    """``lora.targets``: the linear layers the adapter takes."""
    lora_experts: bool = False
    """Whether the adapter adapts a mixture of experts' expert weights."""
    vllm: bool = False
    """``training.use_vllm``: a vLLM copy of the model is synced."""
    device: str | None = None
    """Target device class (``cuda``, ``mps``, ``cpu``, or ``None``)."""
    strict_eval: bool = False
    """When True, ``Estimate.scoring`` reflects a full 16-bit merged reload (``--eval strict``);
    when False (default ``--eval fast``), evaluation runs in-process in loaded precision."""
    experts_in_4bit: bool | None = None
    """``training.experts_in_4bit``: explicit override for holding 3D MoE experts in 4-bit NF4."""
    gguf_packed: str | bool = "auto"
    """``training.gguf_packed``: ``auto``, ``True``, or ``False``."""
    offload_layers: str | int | None = None
    """``training.offload_layers``: ``none``, ``auto``, or integer count of offloaded layers."""
    engram_offload: str | None = None
    """``training.engram_offload``: ``auto``, ``gpu``, ``ram``, ``ssd``, or ``none``."""
    vram_limit_gb: float | None = None
    """Optional hard per-process CUDA VRAM cap in GiB."""
    gguf_source: bool = False
    """True when the recipe targets a packed GGUF model."""
    lora_merge_aware: str | None = None
    """Optional merge-aware LoRA mode (for example ``bf16``), disabling ``fused_lora``."""
    moe_router: str | None = None
    """Optional MoE router policy (``freeze`` excludes routers from ``all-linear``; ``train`` keeps them)."""
    graft_branch_width: int = 0
    """``training.graft_branch_width`` (>0 when ``training.route_flagged`` is active; 0 otherwise)."""
    actgra_rank: int = 128
    """``training.actgra_rank``: gradient projection basis rank for ActGRA."""
    actgra_remainder_bits: int = 4
    """``training.actgra_remainder_bits``: compact stochastic rounding remainder bits (4 or 8)."""
    vllm_weight_sharing: str | None = None
    """``training.vllm_weight_sharing``: single-GPU colocated vLLM sharing mode."""


@dataclass(frozen=True)
class Estimate:
    """Bytes per term of the training peak.

    ``scoring`` is the evaluation footprint for the selected eval mode (in-process loaded
    precision by default; full 16-bit merged reload when ``Settings.strict_eval`` is True).
    ``strict_scoring`` always records the full 16-bit merged reload footprint for ``--eval strict``.
    """

    dtype: str
    weights: int
    optimizer: int
    gradients: int
    activations: int | None
    overhead: int
    scoring: int
    frozen: int = 0
    """The frozen reference, teacher or reward model beside the trained model."""
    local: int = 0
    """Of ``frozen``, what each FSDP2 rank loads whole itself: GRPO's ``rm:`` reward models."""
    gathered: int = 0
    """Under FSDP2, the parameters every rank holds whole at the step's peak beside its shards."""
    gathered_floor: int = 0
    """The same with no activations: the larger of two decoder layers and the head with one."""
    experts: int = 0
    """Under FSDP2, the bytes the expert tensors add to ``weights`` there."""
    saved: int = 0
    """Parameters of the modules ``lora_args.modules_to_save`` trains whole."""
    strict_scoring: int = 0
    """Bytes for a standalone 16-bit full-precision reload (``--eval strict``)."""
    after: int = 0
    """The peak of the run's own steps outside training that hold the model in the same memory,
    which the run must fit as it must fit training (:func:`share`): on the Mac engine, fusing the
    adapter into a 16-bit copy of the model (the result it saves) and scoring the original and
    the fused model in 16 bits, each in a process of its own, beside Actuator's; on a Mac's
    general engine, loading the model on the CPU and moving it to the GPU, which holds the
    tensor being moved twice. ``0`` elsewhere: on CUDA the model is loaded where it trains and
    scored as it trained (``scoring``)."""
    host_ram_bytes: int = 0
    """Tier-2 pinned host RAM budget for offloaded decoder layers and RAM-hosted frozen tables."""
    ssd_mmap_bytes: int = 0
    """Tier-3 zero-copy SSD streaming / SSD-mmapped table bytes."""
    offloaded_layers: int = 0
    """Number of decoder layers streamed from Tier-2 RAM / Tier-3 SSD."""
    resident_layers: int = 0
    """Number of decoder layers kept resident in GPU VRAM."""

    @property
    def floor(self) -> int:
        """The training term with no activations: the least any batch needs."""
        return self.weights + self.frozen + self.optimizer + self.gradients + self.overhead

    @property
    def training(self) -> int | None:
        """The training term at the run's batch; ``None`` where activations are not estimated."""
        if self.activations is None:
            return None
        return self.floor + self.activations

    @property
    def peak(self) -> int:
        """The largest of training, the active scoring mode's footprint and :attr:`after`."""
        return max(self.floor if self.training is None else self.training, self.scoring, self.after)


@dataclass(frozen=True)
class Share:
    """What each GPU of a run holds by the estimate (:func:`share`): ``route`` ``one``, ``ddp``
    or ``fsdp2``, ``need`` the bytes at the run's batch, ``floor`` the least any batch needs."""

    route: str
    need: int | None
    floor: int
    processes: int

    @property
    def where(self) -> str:
        """``on the GPU``, ``on each of the 2 GPUs (DDP)``, ``on each of the 2 GPUs (FSDP2)``."""
        if self.route == "one":
            return "on the GPU"
        return f"on each of the {self.processes} GPUs ({'DDP' if self.route == 'ddp' else 'FSDP2'})"


def share(e: Estimate, processes: int, card: int | None, *, offload: bool = False) -> Share:
    """Each GPU's share of the training under ``e`` for ``processes`` processes whose smallest
    card holds ``card`` bytes (``None``: unknown)."""
    whole, floor = e.training, e.floor
    if processes <= 1:
        # The steps outside training (`Estimate.after`) hold the same memory: the run fits only
        # where they fit too, at any batch.
        return Share("one", None if whole is None else max(whole, e.after), max(floor, e.after), 1)
    if not offload and (card is None or (floor if whole is None else whole) <= card):
        return Share("ddp", whole, floor, processes)
    shards = e.weights + e.experts + e.frozen - e.local + e.optimizer + e.gradients
    fixed = (0 if offload else shards // processes) + e.local + e.overhead + FSDP2_UNEXPLAINED
    need = None if e.activations is None else fixed + e.gathered + e.activations
    return Share("fsdp2", need, fixed + e.gathered_floor, processes)


def least_batch(kind: str) -> int:
    """The smallest per-device batch the method's trainer takes: 2 for KTO, else 1."""
    return 2 if kind == "kto" else 1


def refittable(kind: str, trainer_args: Mapping[str, Any] | None) -> bool:
    """Whether dividing the per-device batch by a whole factor and multiplying accumulation by it
    preserves rows per optimizer step (and GRPO generation groups)."""
    if kind in ("es", "embed", "rerank"):
        return False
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
    """The largest of ``s.batch``'s divisors, down to :func:`least_batch`, whose :func:`share`
    is at most ``room`` bytes, with its estimate and share; ``None`` where none fits."""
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
    """Generic transformer decoder shape extracted from standard Hugging Face config fields."""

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
    mxfp4: bool = False
    num_experts: int = 0
    experts_per_tok: int = 0
    moe_intermediate: int = 0
    shared_experts: int = 0
    first_k_dense: int = 0
    sliding_window: int | None = None
    double_wide_mlp: bool = False
    global_head_dim: int = 0
    per_layer_input_hidden: int = 0
    per_layer_input_vocab: int = 0

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    @property
    def moe_layers(self) -> int:
        if not self.is_moe:
            return 0
        return max(self.layers - min(self.first_k_dense, self.layers), 0)

    @property
    def dense_layers(self) -> int:
        return self.layers - self.moe_layers

    def attn_modules(self) -> dict[str, tuple[int, int]]:
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        h = self.hidden
        return {
            "q_proj": (h, q),
            "k_proj": (h, kv),
            "v_proj": (h, kv),
            "o_proj": (q, h),
        }

    def mlp_modules(self, intermediate: int | None = None) -> dict[str, tuple[int, int]]:
        h = self.hidden
        i = self.intermediate if intermediate is None else intermediate
        return {"gate_proj": (h, i), "up_proj": (h, i), "down_proj": (i, h)}

    def modules(self) -> dict[str, tuple[int, int]]:
        """(in, out) features of each projection in one dense decoder layer."""
        return {**self.attn_modules(), **self.mlp_modules()}

    @property
    def active_intermediate(self) -> int:
        """Per-token active FFN intermediate width in a decoder layer (peak across layers)."""
        if not self.is_moe:
            return self.intermediate * 2 if self.double_wide_mlp else self.intermediate
        moe_i = self.moe_intermediate or self.intermediate
        active_tok = max(self.experts_per_tok, 1)
        moe_active = active_tok * moe_i + self.shared_experts * moe_i
        return max(moe_active, self.intermediate if self.dense_layers else 0)

    @property
    def expert_params(self) -> int:
        """Total routed expert linear parameters across all MoE layers."""
        if not self.is_moe:
            return 0
        moe_i = self.moe_intermediate or self.intermediate
        per_expert = sum(a * b for a, b in self.mlp_modules(moe_i).values())
        return self.moe_layers * self.num_experts * per_expert

    @property
    def dense_linear(self) -> int:
        """Non-expert linear weights across all decoder layers (attention, dense & shared MLPs)."""
        attn = self.layers * sum(a * b for a, b in self.attn_modules().values())
        dense_mlp = self.dense_layers * sum(a * b for a, b in self.mlp_modules().values())
        shared = 0
        if self.is_moe and self.shared_experts > 0:
            moe_i = self.moe_intermediate or self.intermediate
            shared = (
                self.moe_layers
                * self.shared_experts
                * sum(a * b for a, b in self.mlp_modules(moe_i).values())
            )
        return attn + dense_mlp + shared

    @property
    def linear(self) -> int:
        """All decoder layer linear weights (dense projections plus routed experts)."""
        return self.dense_linear + self.expert_params

    @property
    def parameters(self) -> int:
        embeddings = self.vocab * self.hidden * (1 if self.tied else 2)
        per_layer_input = (
            self.per_layer_input_vocab * self.per_layer_input_hidden * self.layers
            + self.layers * 2 * self.hidden * self.per_layer_input_hidden
            if self.per_layer_input_hidden > 0
            else 0
        )
        return embeddings + per_layer_input + self.linear + (2 * self.layers + 1) * self.hidden

    def max_linear_numel(self) -> int:
        """Largest single linear weight matrix in a decoder layer (for 4-bit dequant workspace)."""
        sizes = [a * b for a, b in self.attn_modules().values()]
        sizes.extend(a * b for a, b in self.mlp_modules().values())
        if self.is_moe:
            moe_i = self.moe_intermediate or self.intermediate
            sizes.extend(a * b for a, b in self.mlp_modules(moe_i).values())
        return max(sizes)

    def adapter_features(self, s: Settings, *, experts_held4: bool = False) -> int:
        """Sum of (in + out) features over adapted projections, multiplied by rank r."""
        targets = s.lora_targets
        is_shared_bb = is_shared_backbone_targets(targets)
        wanted_all = targets == "all-linear" or is_shared_bb
        target_set = set() if wanted_all else set(targets)

        def _take(name: str) -> bool:
            return wanted_all or name in target_set

        attn_feat = sum(a + b for name, (a, b) in self.attn_modules().items() if _take(name))
        mlp_feat = sum(a + b for name, (a, b) in self.mlp_modules().items() if _take(name))
        total = self.layers * attn_feat + self.dense_layers * mlp_feat
        if self.is_moe:
            moe_i = self.moe_intermediate or self.intermediate
            moe_mlp_feat = sum(
                a + b for name, (a, b) in self.mlp_modules(moe_i).items() if _take(name)
            )
            if self.shared_experts > 0:
                total += self.moe_layers * self.shared_experts * moe_mlp_feat
            if s.lora_experts and not experts_held4 and not is_shared_bb:
                total += self.moe_layers * self.num_experts * moe_mlp_feat
        return total


def _text_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """The text decoder configuration mapping inside a composite config, or ``config`` itself."""
    for key in _TEXT_SECTIONS:
        sub = config.get(key)
        if isinstance(sub, Mapping):
            return sub
    return config


def _is_multimodal(config: Mapping[str, Any]) -> bool:
    """Whether ``config`` declares vision or audio sub-configs beside its text decoder."""
    return any(isinstance(config.get(key), Mapping) for key in _MULTIMODAL_KEYS)


def stored_quantization(config: Mapping[str, Any]) -> str | None:
    """``nf4`` where the checkpoint is stored in bitsandbytes 4-bit, else ``None``."""
    quantization = config.get("quantization_config")
    if isinstance(quantization, Mapping) and quantization.get("load_in_4bit"):
        return "nf4"
    return None


def bitsandbytes_4bit(config: Mapping[str, Any], quantization: str | None) -> bool:
    """Whether a load with ``quantization`` puts this checkpoint's linear layers in bitsandbytes
    4-bit."""
    if stored_quantization(config) is not None:
        return True
    stored = config.get("quantization_config")
    method = stored.get("quant_method") if isinstance(stored, Mapping) else None
    return quantization == "nf4" and method != "mxfp4"


def as_loaded(config: Mapping[str, Any], s: Settings) -> Settings:
    """``s`` as the model loads: on a checkpoint stored in bitsandbytes 4-bit, a LoRA run's base
    loads in 4 bits whatever the recipe declares."""
    stored = stored_quantization(config)
    if stored is not None and s.lora and s.quantization is None:
        return replace(s, quantization=stored)
    return s


def _int_field(mapping: Mapping[str, Any], *keys: str) -> int | None:
    """First positive integer found across ``keys`` in ``mapping``."""
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _extract_shape(config: Mapping[str, Any]) -> _Shape | None:
    """Extract a generic :class:`_Shape` from standard Hugging Face config fields, or ``None``
    when core dimensions are absent."""
    text = _text_config(config)
    vocab = _int_field(text, "vocab_size") or _int_field(config, "vocab_size")
    hidden = _int_field(text, "hidden_size", "n_embd", "d_model")
    layers = _int_field(text, "num_hidden_layers", "n_layer", "num_layers")
    heads = _int_field(text, "num_attention_heads", "n_head")
    if not (vocab and hidden and layers and heads):
        return None
    num_experts = _int_field(text, *_EXPERT_COUNT_KEYS) or 0
    moe_intermediate = _int_field(text, "moe_intermediate_size") or 0
    intermediate = (
        _int_field(text, "intermediate_size", "n_inner", "ffn_dim", "d_ff")
        or moe_intermediate
        or 4 * hidden
    )
    if num_experts > 0 and not moe_intermediate:
        moe_intermediate = intermediate
    experts_per_tok = (
        _int_field(text, "num_experts_per_tok", "top_k") or (2 if num_experts > 0 else 0)
    )
    shared_experts = _int_field(text, "n_shared_experts", "num_shared_experts") or 0
    first_k = text.get("first_k_dense_replace")
    first_k_dense = first_k if isinstance(first_k, int) and first_k > 0 else 0
    kv_heads = _int_field(text, "num_key_value_heads", "num_kv_heads") or heads
    head_dim = _int_field(text, "head_dim") or max(hidden // heads, 1)
    global_head_dim = _int_field(text, "global_head_dim") or 0
    double_wide_mlp = bool(text.get("use_double_wide_mlp", False))
    per_layer_input_hidden = _int_field(text, "hidden_size_per_layer_input") or 0
    per_layer_input_vocab = (
        _int_field(text, "vocab_size_per_layer_input") or vocab
        if per_layer_input_hidden > 0
        else 0
    )
    sliding = text.get("sliding_window")
    sliding_window = sliding if isinstance(sliding, int) and sliding > 0 else None
    declared_dtype = (
        text.get("dtype")
        or text.get("torch_dtype")
        or config.get("dtype")
        or config.get("torch_dtype")
        or "float32"
    )
    if declared_dtype not in _BYTES:
        return None
    tied = bool(text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
    stored4 = stored_quantization(config) is not None
    qcfg = config.get("quantization_config")
    qmethod = qcfg.get("quant_method") if isinstance(qcfg, Mapping) else None
    mxfp4 = qmethod == "mxfp4"
    return _Shape(
        vocab=vocab,
        hidden=hidden,
        layers=layers,
        intermediate=intermediate,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        tied=tied,
        dtype=declared_dtype,
        stored4=stored4,
        mxfp4=mxfp4,
        num_experts=num_experts,
        experts_per_tok=experts_per_tok,
        moe_intermediate=moe_intermediate,
        shared_experts=shared_experts,
        first_k_dense=first_k_dense,
        sliding_window=sliding_window,
        double_wide_mlp=double_wide_mlp,
        global_head_dim=global_head_dim,
        per_layer_input_hidden=per_layer_input_hidden,
        per_layer_input_vocab=per_layer_input_vocab,
    )


def _check_stored_quantization(config: Mapping[str, Any]) -> None:
    """Raise :class:`Unavailable` for checkpoints stored in an unsupported quantized format."""
    qcfg = config.get("quantization_config")
    if qcfg is None:
        return
    method = qcfg.get("quant_method") if isinstance(qcfg, Mapping) else None
    if stored_quantization(config) is not None or method == "mxfp4":
        return
    raise Unavailable(
        f"the checkpoint is stored quantized ({method or 'by an unnamed method'}), "
        f"which the run does not train from"
    )


def _shape(config: Mapping[str, Any]) -> _Shape:
    """Generic :class:`_Shape` from ``config``, raising :class:`Unavailable` when missing."""
    _check_stored_quantization(config)
    shape = _extract_shape(config)
    if shape is None:
        raise Unavailable(
            "the config lacks standard transformer dimensions "
            "(vocab_size, hidden_size, num_hidden_layers, num_attention_heads) or a readable dtype"
        )
    return shape


_PARTS = "vision|image|visual|patch|language|text"
_BLOCKS = "self_attn|attention|attn|mixer|mlp|feed_forward|ffn|dense"

_GEMMA_EXTRAS = (
    r".*?(?:\baudio_tower\.(?:.*\.)?(?:q_proj|k_proj|v_proj|relative_k_proj|pos_proj|post"
    r"|ffw_layer_1|ffw_layer_2|linear_start|linear_end|input_proj_linear|output_proj)"
    r"|\bembed_audio\.embedding_projection|\bembed_vision\.embedding_projection"
    r"|\bvision_embedder\.patch_dense|\bvision_tower\.patch_embedder\.input_proj)(?:\.linear)?"
)

MLP_NAMES = frozenset(("gate_proj", "up_proj", "down_proj", "gate_up_proj"))

_MOE_ROUTER_SEGMENTS = frozenset(("router", "moe_router", "expert_router"))
_MOE_GATE_PARENTS = frozenset(
    (
        "mlp",
        "moe",
        "moe_block",
        "moe_layer",
        "block_sparse_moe",
        "sparse_moe",
        "sparse_moe_block",
        "feed_forward",
        "ffn",
        "switch_mlp",
    )
)
_ROUTER_LEAF_WRAPPERS = frozenset(("wg", "linear", "layer", "classifier", "proj"))
_ALWAYS_EXCLUDED_SEGMENTS = frozenset(
    ("shared_expert_gate", "indexer", "qsa_indexer", "sparse_indexer", "mtp")
)
_ALWAYS_EXCLUDED_LEAVES = frozenset(("shared_expert_gate", "index_qk_proj"))
SHARED_BACKBONE_TARGET = "shared-backbone"
_ROUTED_EXPERT_SEGMENTS = frozenset(("experts", "routed_experts", "local_experts", "routed_expert"))
_SHARED_BACKBONE_EXTRA_SEGMENTS = frozenset(
    (
        "shared_expert",
        "shared_experts",
        "shared_mlp",
        "shared_ffn",
        "linear_attn",
        "deltanet",
        "delta_net",
        "gated_delta_net",
        "gated_delta",
        "ssm",
        "mamba",
        "gla",
        "rwkv",
        "retnet",
        "input_mix",
        "block_inject",
        "residual_mix",
    )
)
_SHARED_BACKBONE_LEAF_PREFIXES = ("in_proj_", "input_mix_", "block_inject_")
_SHARED_BACKBONE_EXTRA_LEAVES = frozenset(
    (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv_proj",
        "out_proj",
        "in_proj",
        "key_proj",
        "value_proj",
        "query_proj",
        "input_mix",
        "block_inject",
        "residual_mix",
    )
)
_CODEC_EXCLUDED_SEGMENTS = frozenset(
    ("codec_model", "audio_tokenizer", "acoustic_tokenizer", "semantic_tokenizer")
)


def is_shared_backbone_targets(targets: Any) -> bool:
    """Return True when ``targets`` requests canonical ``shared-backbone`` MoE LoRA targeting."""
    return isinstance(targets, str) and targets == SHARED_BACKBONE_TARGET


def is_routed_expert_name(name: str) -> bool:
    """Return True when ``name`` structurally identifies a routed MoE expert subtree.

    Matches routed containers (``*.experts.*``, ``*.block_sparse_moe.experts.*``,
    ``*.mlp.experts.*``, ``*.routed_experts.*``, ``*.local_experts.*``, ``*.expert.<idx>.*``)
    while never matching ``shared_expert``, ``shared_experts``, or dense MLP projections.
    """
    parts = [part for part in name.strip().lower().split(".") if part]
    if parts and parts[-1] == "base_layer":
        parts = parts[:-1]
    if not parts:
        return False
    if any(part in _ROUTED_EXPERT_SEGMENTS for part in parts):
        return True
    for idx, part in enumerate(parts):
        if part == "expert" and idx + 1 < len(parts):
            nxt = parts[idx + 1]
            if nxt.isdigit() or nxt in MLP_NAMES or nxt in ("w1", "w2", "w3"):
                return True
    return False


def is_moe_router_name(name: str) -> bool:
    """Return True when ``name`` structurally identifies an MoE router linear module.

    Recognizes router containers (``*.router``, ``*.router.layer``, ``*.moe_router``) and bare
    MoE gating heads (``*.mlp.gate``, ``*.block_sparse_moe.gate``, ``*.feed_forward.gate``,
    ``*.moe.gate``, ``*.mlp.gate.wg``) while never matching dense SwiGLU projections such as
    ``gate_proj`` or ``gate_up_proj``.
    """
    parts = [part for part in name.strip().lower().split(".") if part]
    if parts and parts[-1] == "base_layer":
        parts = parts[:-1]
    if not parts:
        return False
    if any(part in _MOE_ROUTER_SEGMENTS for part in parts):
        return True
    if len(parts) >= 2 and parts[-1] == "gate" and parts[-2] in _MOE_GATE_PARENTS:
        return True
    if (
        len(parts) >= 3
        and parts[-1] in _ROUTER_LEAF_WRAPPERS
        and parts[-2] == "gate"
        and parts[-3] in _MOE_GATE_PARENTS
    ):
        return True
    return False


def freezes_moe_router(recipe: Any) -> bool:
    """Whether a run keeps an MoE model's routers frozen and out of its adapter:

    - Always True when ``lora.targets == "shared-backbone"`` across ALL training methods
      (SFT, DPO, KTO, ORPO, SimPO, GRPO, SDFT, SDPO, etc.).
    - Otherwise True on reinforcement learning (``transform.kind: grpo``) unless
      ``training.moe_router: train``.
    """
    lora = getattr(recipe, "lora", None)
    if lora is not None and is_shared_backbone_targets(getattr(lora, "targets", None)):
        return True
    return recipe.transform.kind == "grpo" and recipe.trainer_settings.moe_router != "train"


def is_excluded_lora_target_name(name: str, *, freeze_moe_router: bool = True) -> bool:
    """Return True when ``name`` must be excluded from ``all-linear`` LoRA targeting.

    Always excludes scalar ``shared_expert_gate`` modules, sparse-attention ``indexer``
    projections, and multi-token-prediction (``mtp``) heads; additionally excludes MoE router
    modules when ``freeze_moe_router=True``.
    """
    parts = [part for part in name.strip().lower().split(".") if part]
    if parts and parts[-1] == "base_layer":
        parts = parts[:-1]
    if not parts:
        return False
    if parts[-1] in _ALWAYS_EXCLUDED_LEAVES or any(
        part in _ALWAYS_EXCLUDED_SEGMENTS for part in parts
    ):
        return True
    if freeze_moe_router and is_moe_router_name(name):
        return True
    return False


def shared_backbone_linear(
    names: Iterable[str],
    kind: str = "",
    built: str = "",
) -> set[str]:
    """Canonical ``shared-backbone`` linear module selector over full dotted module paths.

    Selects non-routed linear modules: full attention (``q/k/v/o_proj``), linear-attention /
    DeltaNet (``in_proj_*``, ``out_proj``, ``key_proj``, ``value_proj``), residual-mix /
    block-inject (``input_mix_*``, ``block_inject_*``), and ``shared_expert*`` MLPs, while
    unconditionally excluding routed MoE expert subtrees (:func:`is_routed_expert_name`),
    MoE routers (:func:`is_moe_router_name`), ``_ALWAYS_EXCLUDED_SEGMENTS`` /
    ``_ALWAYS_EXCLUDED_LEAVES`` (``shared_expert_gate``, ``index_qk_proj``), and ``lm_head``.

    On dense models (no routed experts or routers), selects the exact same non-excluded linear
    modules as :func:`all_linear` (plus any residual-mix / linear-attention modules).
    """
    eligible: set[str] = set()
    for name in names:
        if not name:
            continue
        lower_parts = [part for part in name.strip().lower().split(".") if part]
        if not lower_parts or lower_parts[-1] == "lm_head":
            continue
        if is_excluded_lora_target_name(name, freeze_moe_router=True):
            continue
        if is_routed_expert_name(name):
            continue
        eligible.add(name)
    if not eligible:
        return set()

    chosen = all_linear(eligible, kind, built, exclude_moe_router=True)
    for name in eligible:
        if name in chosen:
            continue
        parts = [part for part in name.strip().lower().split(".") if part]
        if any(part in _CODEC_EXCLUDED_SEGMENTS for part in parts):
            continue
        leaf = parts[-1]
        if any(part in _SHARED_BACKBONE_EXTRA_SEGMENTS for part in parts):
            chosen.add(name)
            continue
        if any(leaf.startswith(prefix) for prefix in _SHARED_BACKBONE_LEAF_PREFIXES):
            chosen.add(name)
            continue
        if leaf in _SHARED_BACKBONE_EXTRA_LEAVES and re.search(r"\.\d+\.", name):
            chosen.add(name)
    return chosen


def _is_linear_like_module(module: Any) -> bool:
    """Return True if ``module`` is a linear-like layer without importing ``torch`` eagerly."""
    cls_name = type(module).__name__
    if cls_name == "ActuatorGGUFOutputHead" or getattr(module, "_actuator_gguf_output_head", False):
        return False
    if cls_name == "ActuatorGGUFLinear" or getattr(module, "_actuator_gguf_linear", False):
        return True
    gguf_mod = sys.modules.get("actuator.adapters.trl.fastpath.gguf_packed")
    if gguf_mod is not None:
        is_out = getattr(gguf_mod, "is_gguf_output_head", None)
        if callable(is_out) and is_out(module):
            return False
        is_lin = getattr(gguf_mod, "is_gguf_linear", None)
        if callable(is_lin) and is_lin(module):
            return True
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        nn = getattr(torch_mod, "nn", None)
        if nn is not None and isinstance(module, nn.Linear):
            return True
    if cls_name == "Conv1D" and hasattr(module, "weight") and getattr(module, "nf", None) is not None:
        return True
    if (
        cls_name != "Gemma4ClippableLinear"
        and hasattr(module, "in_features")
        and hasattr(module, "out_features")
    ):
        named_children = getattr(module, "named_children", None)
        if not callable(named_children) or not any(True for _ in named_children()):
            return True
    return False


def _matches_exclude_modules(exclude_modules: Any, name: str) -> bool:
    """Match PEFT ``exclude_modules`` (regex string or exact/suffix iterable)."""
    if not exclude_modules:
        return False
    if isinstance(exclude_modules, str):
        return bool(re.fullmatch(exclude_modules, name))
    return any(name == str(ex) or name.endswith(f".{ex}") for ex in exclude_modules)


def resolve_shared_backbone_modules(
    model: Any,
    *,
    exclude_modules: Any = None,
) -> set[str]:
    """Canonical single resolver for ``lora.targets: "shared-backbone"`` on a loaded ``model``.

    Returns exact full dotted module paths (never bare leaf names such as ``"gate_proj"``),
    preventing PEFT or ``experts_adapted`` from attaching LoRA to routed 2D or 3D MoE experts.
    Works without importing ``torch`` at module load time.
    """
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    candidates: list[str] = []
    for name, module in model.named_modules():
        if not name or module is out_emb:
            continue
        if _matches_exclude_modules(exclude_modules, name):
            continue
        if _is_linear_like_module(module):
            candidates.append(name)
    cfg = getattr(model, "config", None)
    kind = str(getattr(cfg, "model_type", "") or "")
    built = " ".join(getattr(cfg, "architectures", None) or [])
    return shared_backbone_linear(candidates, kind, built)


def all_linear(
    names: Iterable[str],
    kind: str,
    built: str,
    *,
    exclude_moe_router: bool = False,
) -> set[str]:
    """Select the linear modules PEFT's ``all-linear`` adapts (matching attention and MLP blocks).

    Structurally excludes scalar ``shared_expert_gate`` modules, sparse-attention ``indexer``
    projections, multi-token-prediction (``mtp``) heads, and (when ``exclude_moe_router=True``)
    MoE router linear modules while preserving dense SwiGLU projections such as ``gate_proj``
    and ``gate_up_proj``.
    """
    every = {
        name
        for name in names
        if not is_excluded_lora_target_name(name, freeze_moe_router=exclude_moe_router)
    }
    if not every:
        return set()
    counts = Counter(name.rpartition(".")[2] for name in every)
    stacked = {name.rpartition(".")[2] for name in every if re.search(r"\.\d+\.", name)}
    leaves = "|".join(re.escape(x) for x in sorted(counts) if counts[x] != 1 or x in stacked)
    if not leaves:
        return every
    inside = (
        rf".*?(?:{_PARTS}).*?(?:{_BLOCKS}).*?\.(?:{leaves})"
        rf"|model\.layers\.\d+(?!.*\.experts\.\d)\..*?(?:{_BLOCKS}).*?\.(?:{leaves})"
    )
    kind, built = kind.lower(), built.lower()
    if any(name in kind or name in built for name in ("gemma4", "gemma3n")) or (
        "embedding_gemma2" in kind or "embeddinggemma2" in built
    ):
        inside += f"|{_GEMMA_EXTRAS}"
    chosen = {name for name in every if re.fullmatch(inside, name)}
    if not chosen:
        unnamed = (
            r"(?!(?:.*\.)?(?:codec_model|audio_tokenizer|acoustic_tokenizer|semantic_tokenizer)\.)"
            rf".*?(?:{_BLOCKS}).*?\.(?:{leaves})"
        )
        chosen = {name for name in every if re.fullmatch(unnamed, name)}
    return chosen or every


def experts_adapted(targets: str | Sequence[str], dropout: float, args: Mapping[str, Any]) -> bool:
    """Whether a LoRA adapter adapts a mixture of experts' fused expert weights."""
    if is_shared_backbone_targets(targets):
        return False
    wanted = targets == "all-linear" or (
        not isinstance(targets, str) and any(t in MLP_NAMES for t in targets)
    )
    initialised = args.get("init_lora_weights", True)
    return bool(
        wanted
        and not dropout
        and "target_parameters" not in args
        and args.get("layers_to_transform") is None
        and not any(
            args.get(key)
            for key in ("use_dora", "lora_bias", "fan_in_fan_out", "velora_config", "kasa_config")
        )
        and (isinstance(initialised, bool) or initialised == "gaussian")
    )


def _normalize_quant_label(raw: Any, *, model_spec: str | None = None) -> str | None:
    """Normalize quantization labels across recipes, envelopes, and adapter configs."""
    if raw is not None:
        text = str(raw).strip().lower()
        if text in ("", "none", "null", "false", "16bit", "bf16", "fp16", "float16", "bfloat16", "fp32", "float32"):
            return "none"
        if text in ("nf4", "4bit", "4-bit", "bnb_4bit", "qlora", "fp4"):
            return "nf4"
        if text in ("affine4", "mlx-4bit", "mlx_4bit"):
            return "affine4"
        if text in ("gguf", "gguf_packed", "packed_gguf"):
            return "gguf_packed"
        if text in ("mxfp4",):
            return "mxfp4"
        return text
    if model_spec:
        low = str(model_spec).strip().lower()
        if low.endswith(".gguf"):
            return "gguf_packed"
        if any(tok in low for tok in ("-bnb-4bit", "-nf4", "-4bit")):
            return "nf4"
        if any(tok in low for tok in ("-mlx-4bit", "-affine4")):
            return "affine4"
    return None


def _normalize_model_ref(spec: str | None) -> tuple[str | None, str | None]:
    """Return ``(normalized_id, revision)`` for a Hub model id or local path."""
    if not spec or not isinstance(spec, str):
        return None, None
    cleaned = spec.strip()
    if not cleaned:
        return None, None
    repo, rev = hub_source(cleaned)
    repo_norm = repo.strip().rstrip("/")
    rev_norm = rev.strip() if isinstance(rev, str) and rev.strip() else None
    return repo_norm, rev_norm


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def validate_init_adapter_envelope(
    init_adapter_path: str | Path,
    recipe: Any,
    *,
    model_meta: Mapping[str, Any] | None = None,
    allow_mismatch: bool | None = None,
) -> dict[str, Any]:
    """Validate envelope parity between a Stage-1 PEFT adapter directory and a Stage-2 recipe.

    Checks ``adapter_config.json`` (and optional sibling envelope/tokenizer metadata when present):
    - ``base_model_name_or_path`` (model id and revision when recorded)
    - quantization mode
    - LoRA rank ``r`` and scaling ``lora_alpha``
    - ``target_modules`` and ``target_parameters`` (including strict ``shared-backbone`` checks)
    - ``vocab_size`` (when recorded in adapter metadata and ``model_meta``)
    - ``chat_template``, ``enable_thinking``, and ``assistant_only_loss`` compatibility

    Raises :class:`~actuator.errors.ActuatorRefusal` on missing/malformed adapter files (always
    fatal) or envelope mismatches (unless ``allow_mismatch=True`` or
    ``recipe.transform.allow_init_adapter_mismatch`` is True). Pure Python; zero ``torch`` imports.
    """
    target = Path(init_adapter_path).expanduser()
    cfg_path = target / "adapter_config.json"
    if not target.is_dir() or not cfg_path.is_file():
        raise ActuatorRefusal(
            f"Initial LoRA adapter path is missing or does not contain adapter_config.json: {target}",
            code="refused",
            facts={"init_adapter_path": str(target)},
        )
    try:
        adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Could not parse adapter_config.json in {target}: {exc}",
            code="refused",
            facts={"init_adapter_path": str(target)},
        ) from None
    if not isinstance(adapter_cfg, dict):
        raise ActuatorRefusal(
            f"adapter_config.json in {target} must be a JSON object",
            code="refused",
            facts={"init_adapter_path": str(target)},
        )

    # Read optional sibling metadata (envelope / receipt / tokenizer_config) when present.
    sibling_env: dict[str, Any] = {}
    for fname in ("actuator_envelope.json", "run_envelope.json", "receipt.json"):
        doc = _read_optional_json(target / fname)
        if doc:
            sibling_env.update(doc)
    tok_cfg = _read_optional_json(target / "tokenizer_config.json")

    def _from_recipe(attr: str, default: Any = None) -> Any:
        if isinstance(recipe, Mapping):
            return recipe.get(attr, default)
        return getattr(recipe, attr, default)

    transform = _from_recipe("transform")
    lora = _from_recipe("lora")
    lora_args = _from_recipe("lora_args") or {}
    training = _from_recipe("training")
    trainer_settings = getattr(recipe, "trainer_settings", None)
    meta = dict(model_meta or {})

    if allow_mismatch is None:
        allow_mismatch = bool(
            (transform.get("allow_init_adapter_mismatch") if isinstance(transform, Mapping) else getattr(transform, "allow_init_adapter_mismatch", False))
        )

    mismatches: list[dict[str, Any]] = []

    def _add_mismatch(field: str, expected: Any, actual: Any, message: str) -> None:
        mismatches.append(
            {
                "field": field,
                "expected": expected,
                "actual": actual,
                "message": message,
            }
        )

    # 1. Base model id + revision parity
    recipe_model_raw = meta.get("model_id") or _from_recipe("model")
    recipe_repo, recipe_rev = _normalize_model_ref(
        str(recipe_model_raw) if recipe_model_raw is not None else None
    )
    if meta.get("revision"):
        recipe_rev = str(meta["revision"]).strip()
    adapter_base_raw = adapter_cfg.get("base_model_name_or_path") or sibling_env.get("model")
    adapter_repo, adapter_rev = _normalize_model_ref(
        str(adapter_base_raw) if adapter_base_raw is not None else None
    )
    if not adapter_rev:
        raw_rev = adapter_cfg.get("revision") or sibling_env.get("revision")
        if isinstance(raw_rev, str) and raw_rev.strip():
            adapter_rev = raw_rev.strip()
    if recipe_repo and adapter_repo:
        same_model = recipe_repo == adapter_repo
        if not same_model:
            try:
                p_rec = Path(recipe_repo).expanduser()
                p_adp = Path(adapter_repo).expanduser()
                if p_rec.exists() and p_adp.exists() and p_rec.resolve() == p_adp.resolve():
                    same_model = True
            except OSError:
                pass
        if not same_model:
            _add_mismatch(
                "base_model_name_or_path",
                recipe_repo,
                adapter_repo,
                f"Base model mismatch: recipe uses {recipe_repo!r}, but init_adapter_path was "
                f"trained on {adapter_repo!r}.",
            )
    if recipe_rev and adapter_rev and recipe_rev != adapter_rev:
        _add_mismatch(
            "revision",
            recipe_rev,
            adapter_rev,
            f"Model revision mismatch: recipe pins revision {recipe_rev!r}, but init_adapter_path "
            f"recorded revision {adapter_rev!r}.",
        )

    # 2. Quantization parity
    recipe_gguf = _from_recipe("gguf_file")
    recipe_quant_raw = meta.get("quantization")
    if recipe_quant_raw is None:
        if recipe_model_raw and is_gguf_source(str(recipe_model_raw), recipe_gguf):
            recipe_quant_raw = "gguf_packed"
        else:
            recipe_quant_raw = _from_recipe("quantization")
            if recipe_quant_raw is None:
                recipe_quant_raw = "none"
    recipe_quant = _normalize_quant_label(recipe_quant_raw, model_spec=str(recipe_model_raw or ""))
    adapter_quant_raw = (
        adapter_cfg.get("quantization")
        or sibling_env.get("quantization")
        or (
            sibling_env.get("training", {}).get("quantization")
            if isinstance(sibling_env.get("training"), Mapping)
            else None
        )
    )
    if adapter_quant_raw is None and isinstance(adapter_cfg.get("quantization_config"), Mapping):
        qcfg = adapter_cfg["quantization_config"]
        adapter_quant_raw = "nf4" if qcfg.get("load_in_4bit") else qcfg.get("quant_method")
    adapter_quant = _normalize_quant_label(
        adapter_quant_raw,
        model_spec=str(adapter_base_raw or "") if adapter_quant_raw is None else None,
    )
    if adapter_quant is not None and recipe_quant is not None and adapter_quant != recipe_quant:
        _add_mismatch(
            "quantization",
            recipe_quant,
            adapter_quant,
            f"Quantization mismatch: recipe uses {recipe_quant!r}, but init_adapter_path "
            f"recorded {adapter_quant!r}.",
        )

    # 3. LoRA r and lora_alpha parity
    if lora is not None:
        recipe_r = lora.get("r") if isinstance(lora, Mapping) else getattr(lora, "r", None)
        recipe_alpha = (
            lora.get("alpha") if isinstance(lora, Mapping) else getattr(lora, "alpha", None)
        )
        adapter_r = adapter_cfg.get("r")
        adapter_alpha = adapter_cfg.get("lora_alpha")
        if recipe_r is not None and adapter_r is not None and int(adapter_r) != int(recipe_r):
            _add_mismatch(
                "r",
                int(recipe_r),
                int(adapter_r),
                f"LoRA rank mismatch: recipe sets lora.r={int(recipe_r)}, but init_adapter_path "
                f"has r={int(adapter_r)}. Set lora.r: {int(adapter_r)}.",
            )
        if (
            recipe_alpha is not None
            and adapter_alpha is not None
            and not math.isclose(float(adapter_alpha), float(recipe_alpha), rel_tol=1e-6, abs_tol=1e-9)
        ):
            _add_mismatch(
                "lora_alpha",
                float(recipe_alpha),
                float(adapter_alpha),
                f"LoRA alpha mismatch: recipe sets lora.alpha={float(recipe_alpha)}, but "
                f"init_adapter_path has lora_alpha={float(adapter_alpha)}. Set lora.alpha: {adapter_alpha}.",
            )

    # 4. target_modules / target_parameters parity
    raw_targets = (
        lora.get("targets")
        if isinstance(lora, Mapping)
        else getattr(lora, "targets", None)
    )
    adapter_tm = adapter_cfg.get("target_modules")
    adapter_tp = adapter_cfg.get("target_parameters")
    adapter_tm_list: list[str] | None = (
        [str(x) for x in adapter_tm]
        if isinstance(adapter_tm, (list, tuple, set))
        else None
    )
    adapter_tp_list: list[str] = (
        [str(x) for x in adapter_tp]
        if isinstance(adapter_tp, (list, tuple, set))
        else ([str(adapter_tp)] if isinstance(adapter_tp, str) and adapter_tp else [])
    )

    if is_shared_backbone_targets(raw_targets):
        if adapter_tp_list:
            _add_mismatch(
                "target_parameters",
                [],
                adapter_tp_list,
                "Target parameters mismatch: recipe uses lora.targets='shared-backbone' (which "
                f"forbids routed expert parameters), but init_adapter_path adapts target_parameters={adapter_tp_list!r}.",
            )
        if adapter_tm == "all-linear":
            _add_mismatch(
                "target_modules",
                "shared-backbone",
                "all-linear",
                "Target modules mismatch: recipe uses lora.targets='shared-backbone', but "
                "init_adapter_path declares target_modules='all-linear'.",
            )
        elif adapter_tm_list is not None:
            resolved_targets = meta.get("resolved_targets")
            model_module_names = meta.get("model_module_names")
            adapter_excl = adapter_cfg.get("exclude_modules")
            expanded_set: set[str] | None = None
            candidate_pool: list[str] | None = None
            if model_module_names is not None:
                candidate_pool = [str(x) for x in model_module_names]
            elif resolved_targets is not None:
                candidate_pool = [str(x) for x in resolved_targets]
            if candidate_pool is not None:
                # PEFT >= 0.22 compacts >= 20 full module paths into a minimal suffix set before
                # saving adapter_config.json. Expand saved target_modules using PEFT's suffix match
                # rule (name == t or name.endswith("." + t)) against the model's module names.
                expanded: set[str] = set()
                unmatched: set[str] = set()
                for target_pat in adapter_tm_list:
                    hits = [
                        name
                        for name in candidate_pool
                        if not _matches_exclude_modules(adapter_excl, name)
                        and (name == target_pat or name.endswith(f".{target_pat}"))
                    ]
                    if hits:
                        expanded.update(hits)
                    else:
                        unmatched.add(target_pat)
                expanded_set = expanded | unmatched

            names_to_check = sorted(expanded_set) if expanded_set is not None else adapter_tm_list
            bad_routed = [m for m in names_to_check if is_routed_expert_name(m)]
            bad_router = [m for m in names_to_check if is_moe_router_name(m)]
            bad_excl = [
                m
                for m in names_to_check
                if is_excluded_lora_target_name(m, freeze_moe_router=False)
            ]
            if bad_routed or bad_router or bad_excl:
                offenders = (bad_routed + bad_router + bad_excl)[:5]
                _add_mismatch(
                    "target_modules",
                    "shared-backbone",
                    offenders,
                    "Target modules mismatch: recipe uses lora.targets='shared-backbone', but "
                    f"init_adapter_path targets forbidden MoE/excluded modules: {offenders!r}.",
                )
            if resolved_targets is not None:
                expected_set = {str(x) for x in resolved_targets}
                actual_set = expanded_set if expanded_set is not None else set(adapter_tm_list)
                if actual_set != expected_set:
                    missing_t = sorted(expected_set - actual_set)[:5]
                    extra_t = sorted(actual_set - expected_set)[:5]
                    _add_mismatch(
                        "target_modules",
                        len(expected_set),
                        len(actual_set),
                        f"Resolved shared-backbone target_modules mismatch: missing={missing_t!r}, "
                        f"extra={extra_t!r}.",
                    )
    elif isinstance(raw_targets, (list, tuple)) and raw_targets:
        declared_leaves = {str(t) for t in raw_targets}
        if adapter_tm_list is not None:
            adapter_leaves = {m.rsplit(".", 1)[-1] for m in adapter_tm_list}
            declared_leaf_names = {t.rsplit(".", 1)[-1] for t in declared_leaves}
            if adapter_leaves != declared_leaf_names and set(adapter_tm_list) != declared_leaves:
                _add_mismatch(
                    "target_modules",
                    sorted(declared_leaves),
                    sorted(adapter_leaves),
                    f"LoRA target_modules mismatch: recipe declares lora.targets={sorted(declared_leaves)!r}, "
                    f"but init_adapter_path adapts {sorted(adapter_leaves)!r}.",
                )

    recipe_tp = lora_args.get("target_parameters") if isinstance(lora_args, Mapping) else None
    if recipe_tp is not None:
        expected_tp = (
            [str(recipe_tp)]
            if isinstance(recipe_tp, str)
            else sorted(str(x) for x in recipe_tp)
        )
        if sorted(adapter_tp_list) != sorted(expected_tp):
            _add_mismatch(
                "target_parameters",
                expected_tp,
                sorted(adapter_tp_list),
                f"LoRA target_parameters mismatch: recipe sets {expected_tp!r}, but "
                f"init_adapter_path has {sorted(adapter_tp_list)!r}.",
            )
    elif (
        lora is not None
        and raw_targets is not None
        and not is_shared_backbone_targets(raw_targets)
        and adapter_tp_list
    ):
        dropout = (
            float(lora.get("dropout", 0.0))
            if isinstance(lora, Mapping)
            else float(getattr(lora, "dropout", 0.0))
        )
        if not experts_adapted(raw_targets, dropout, lora_args if isinstance(lora_args, Mapping) else {}):
            _add_mismatch(
                "target_parameters",
                [],
                adapter_tp_list,
                "LoRA target_parameters mismatch: recipe does not adapt routed MoE experts, "
                f"but init_adapter_path has target_parameters={adapter_tp_list!r}.",
            )

    # 5. vocab_size parity (when recorded)
    adapter_vocab = (
        adapter_cfg.get("vocab_size")
        or sibling_env.get("vocab_size")
        or tok_cfg.get("vocab_size")
    )
    model_vocab = meta.get("vocab_size")
    if (
        isinstance(adapter_vocab, int)
        and not isinstance(adapter_vocab, bool)
        and isinstance(model_vocab, int)
        and not isinstance(model_vocab, bool)
        and adapter_vocab != model_vocab
    ):
        _add_mismatch(
            "vocab_size",
            model_vocab,
            adapter_vocab,
            f"Vocabulary size mismatch: loaded model/tokenizer has vocab_size={model_vocab}, "
            f"but init_adapter_path recorded vocab_size={adapter_vocab}.",
        )

    # 6. chat_template / enable_thinking / assistant_only_loss parity
    def _setting_val(key: str) -> Any:
        if key in meta and meta[key] is not None:
            return meta[key]
        if training is not None:
            val = training.get(key) if isinstance(training, Mapping) else getattr(training, key, None)
            if val is not None:
                return val
        if trainer_settings is not None:
            return getattr(trainer_settings, key, None)
        return None

    adapter_chat_tpl = (
        adapter_cfg.get("chat_template")
        or sibling_env.get("chat_template")
    )
    recipe_chat_tpl = _setting_val("chat_template")
    if (
        isinstance(adapter_chat_tpl, str)
        and adapter_chat_tpl.strip()
        and isinstance(recipe_chat_tpl, str)
        and recipe_chat_tpl.strip()
        and adapter_chat_tpl.strip() != recipe_chat_tpl.strip()
    ):
        _add_mismatch(
            "chat_template",
            recipe_chat_tpl.strip(),
            adapter_chat_tpl.strip(),
            f"Chat template mismatch: recipe uses training.chat_template={recipe_chat_tpl!r}, "
            f"but init_adapter_path recorded {adapter_chat_tpl!r}.",
        )

    adapter_thinking = (
        adapter_cfg.get("enable_thinking")
        if "enable_thinking" in adapter_cfg
        else sibling_env.get("enable_thinking")
    )
    recipe_thinking = _setting_val("enable_thinking")
    if (
        isinstance(adapter_thinking, bool)
        and isinstance(recipe_thinking, bool)
        and adapter_thinking != recipe_thinking
    ):
        _add_mismatch(
            "enable_thinking",
            recipe_thinking,
            adapter_thinking,
            f"Reasoning template mismatch: recipe resolves training.enable_thinking={recipe_thinking}, "
            f"but init_adapter_path was trained with enable_thinking={adapter_thinking}.",
        )

    adapter_aol = (
        adapter_cfg.get("assistant_only_loss")
        if "assistant_only_loss" in adapter_cfg
        else sibling_env.get("assistant_only_loss")
    )
    recipe_aol = (
        training.get("assistant_only_loss")
        if isinstance(training, Mapping)
        else getattr(training, "assistant_only_loss", None)
    )
    if recipe_aol is None and "assistant_only_loss" in meta:
        recipe_aol = meta["assistant_only_loss"]
    if (
        isinstance(adapter_aol, bool)
        and isinstance(recipe_aol, bool)
        and adapter_aol != recipe_aol
    ):
        _add_mismatch(
            "assistant_only_loss",
            recipe_aol,
            adapter_aol,
            f"Loss-masking mismatch: recipe sets training.assistant_only_loss={recipe_aol}, "
            f"but init_adapter_path recorded assistant_only_loss={adapter_aol}.",
        )

    if mismatches and not allow_mismatch:
        details = "\n".join(f"  - {m['message']}" for m in mismatches)
        raise ActuatorRefusal(
            f"Initial LoRA adapter envelope mismatch for {target}:\n{details}\n"
            "Align the Stage-2 recipe settings with the Stage-1 adapter (or set "
            "transform.allow_init_adapter_mismatch: true to override intentionally).",
            code="init_adapter_envelope_mismatch",
            facts={"init_adapter_path": str(target), "mismatches": mismatches},
            remedies=({"setting": "transform.allow_init_adapter_mismatch", "value": True},),
        )

    return {
        "ok": True,
        "overridden": bool(mismatches),
        "path": str(target.resolve()),
        "adapter_config": adapter_cfg,
        "mismatches": mismatches,
    }


def _targeted(name: str, targets: Sequence[str]) -> bool:
    names = (name, name.removesuffix(".linear")) if name.endswith(".linear") else (name,)
    return any(n == t or n.endswith(f".{t}") for n in names for t in targets)


@dataclass(frozen=True)
class _Count:
    """Exact tensor breakdown read from a checkpoint's safetensors header (:func:`_count`)."""

    parameters: int
    quantizable: int
    experts: int
    adapted: tuple[tuple[str, int], ...] | None
    expert_features: tuple[tuple[str, int], ...]
    kind: str
    leaves: tuple[tuple[str, int], ...]
    tied: bool
    stored4: bool
    mxfp4: bool
    vocab: int
    hidden: int
    layers: int
    dtype: str


def _per_4bit(quantization: str | None) -> float:
    return AFFINE4_BYTES if quantization == "affine4" else NF4_BYTES


def _base(
    shape: _Shape,
    width: int,
    quantization: str | None,
    *,
    sharded: bool = False,
    packed_mxfp4: bool = False,
    experts_4bit: bool | None = None,
) -> int:
    """The base model's weights in bytes from generic :class:`_Shape`."""
    experts_held = (experts_4bit is True) or (experts_4bit is None and quantization is not None)
    if quantization is None:
        if not experts_held or shape.stored4 or sharded:
            return shape.parameters * width
        held = shape.expert_params
        return int(held * NF4_BYTES + (shape.parameters - held) * width)
    if shape.mxfp4:
        held = 0 if (shape.stored4 or sharded or not experts_held) else shape.expert_params
        per = MXFP4_BYTES if packed_mxfp4 else _per_4bit(quantization)
        return int(held * per + (shape.parameters - held) * width)
    per = _per_4bit(quantization)
    held = shape.dense_linear + (
        0 if (shape.stored4 or sharded or not experts_held) else shape.expert_params
    )
    return int(held * per + (shape.parameters - held) * width)


def _has_counted(config: Mapping[str, Any]) -> bool:
    return isinstance(config.get(_COUNTED), _Count)


def _counted(config: Mapping[str, Any]) -> _Count:
    counted = config.get(_COUNTED)
    if isinstance(counted, _Count):
        return counted
    if isinstance(counted, Unavailable):
        raise counted
    raise Unavailable("the checkpoint's weights could not be counted from config or safetensors")


def _held4(
    c: _Count,
    quantization: str | None,
    *,
    sharded: bool,
    experts_4bit: bool | None = None,
) -> int:
    experts_held = (experts_4bit is True) or (experts_4bit is None and quantization is not None)
    if quantization is None:
        return 0 if (c.stored4 or sharded or not experts_held) else c.experts
    linear = c.quantizable - c.experts if c.stored4 or not c.mxfp4 else 0
    return linear + (0 if (c.stored4 or sharded or not experts_held) else c.experts)


def _saved(leaves: Sequence[tuple[str, int]], targets: Sequence[str]) -> int:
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
    return layer if _saved([leaf for leaf in leaves if leaf[1] == layer], targets) else 0


def _layout_leaves(shape: _Shape, reward: bool) -> tuple[tuple[str, int], ...]:
    rows = [("model.embed_tokens", shape.vocab * shape.hidden), ("model.norm", shape.hidden)]
    if shape.per_layer_input_hidden > 0:
        rows.append(
            (
                "model.embed_tokens_per_layer",
                shape.per_layer_input_vocab * shape.per_layer_input_hidden * shape.layers,
            )
        )
    for layer in range(shape.layers):
        for name, (a, b) in shape.attn_modules().items():
            rows.append((f"model.layers.{layer}.self_attn.{name}", a * b))
        if layer < shape.dense_layers:
            for name, (a, b) in shape.mlp_modules().items():
                rows.append((f"model.layers.{layer}.mlp.{name}", a * b))
        else:
            moe_i = shape.moe_intermediate or shape.intermediate
            rows.append(
                (
                    f"model.layers.{layer}.mlp.experts",
                    shape.num_experts * sum(a * b for a, b in shape.mlp_modules(moe_i).values()),
                )
            )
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
    experts_in_4bit: bool | None = None,
) -> int:
    """Bytes of a model's weights as loaded in ``dtype`` (``None``: checkpoint's precision)
    and optional 4-bit ``quantization`` / ``experts_in_4bit``."""
    gguf_meta = config.get(_GGUF_META)
    if isinstance(gguf_meta, Mapping):
        return int(gguf_meta.get("total_bytes", 0))
    if _has_counted(config):
        c = _counted(config)
        width = _BYTES[dtype or c.dtype]
        if quantization is None and experts_in_4bit is not True:
            return c.parameters * width
        per = _per_4bit(quantization)
        held = _held4(c, quantization, sharded=sharded, experts_4bit=experts_in_4bit)
        return int(held * per + (c.parameters - held) * width)
    shape = _shape(config)
    return _base(
        shape,
        _BYTES[dtype or shape.dtype],
        quantization,
        sharded=sharded,
        experts_4bit=experts_in_4bit,
    )


def checkpoint_dtype(config: Mapping[str, Any]) -> str:
    """The precision a checkpoint's weights are stored in, as :func:`weights` reads it."""
    if _has_counted(config):
        return _counted(config).dtype
    return _shape(config).dtype


def _activation_terms(
    shape: _Shape, s: Settings, width: int, *, quantized: bool
) -> tuple[int, int, int]:
    """Compute ``(activations, during, loss)`` generically from :class:`_Shape` and ``s``.

    Follows Korthikanti et al. (2022) per-layer activation footprint extended to GQA, MoE
    active-expert width, chunked cross-entropy, preference pairs, distillation, and Apple
    Silicon MLX unified memory.
    """
    sequences = 2 if s.kind in _PAIRED else 1
    tokens = s.batch * sequences * s.length
    h = shape.hidden
    q = shape.heads * max(shape.head_dim, shape.global_head_dim)
    active_i = shape.active_intermediate
    ple = shape.per_layer_input_hidden
    layer = (2 * h + 10 * q + 2 * h + 8 * active_i + 12 * h + 4 * ple) * width // 2
    if s.lora and not quantized and width == 2 and s.engine != "mlx":
        # PEFT upcasts adapted linear inputs to float32 for float32 adapters.
        adapted_in = sum(a for a, _ in shape.attn_modules().values()) + (
            sum(a for a, _ in shape.mlp_modules().values())
            if not shape.is_moe
            else 2 * h + active_i
        )
        layer += 4 * adapted_in
    if s.lora and s.lora_merge_aware == "bf16" and s.engine != "mlx":
        # Merge-aware BF16 LoRA disables fused_lora, keeping unmerged per-projection inputs.
        merge_in = sum(a for a, _ in shape.attn_modules().values()) + (
            sum(a for a, _ in shape.mlp_modules().values())
            if not shape.is_moe
            else 2 * h + active_i
        )
        layer += merge_in * width
    working = layer * tokens
    if quantized and s.engine != "mlx":
        # bitsandbytes dequantizes one weight matrix at a time for its matmul.
        working += shape.max_linear_numel() * width
    if s.lora and s.lora_merge_aware == "bf16" and s.engine != "mlx":
        # Materializes one BF16 merged weight plus FP32 accumulation scratch per active projection.
        working += shape.max_linear_numel() * (width + 4)
    if s.kind == "reward":
        loss = 0
    elif s.kind == "mopd" or (s.kind == "distill" and s.on_policy):
        # TRL 1.19 DistillationTrainer (_chunked_divergence_loss) and AsyncDistillationTrainer
        # compute divergence in fixed token chunks without materializing full (B, C, V) logits.
        loss = 5 * LOSS_CHUNK * shape.vocab * 4
    elif s.kind == "distill":
        loss = DISTILL_BYTES * tokens * shape.vocab
    elif s.kind in ("self_distill", "sdpo"):
        loss = SELF_DISTILL_BYTES * tokens * shape.vocab
    elif _liger_loss(s):
        loss = 0
    elif s.kind != "sft":
        loss = int(METHOD_LOGITS.get(s.kind, FULL_LOGITS) * tokens * shape.vocab * 4)
    elif s.engine == "mlx":
        # mlx-lm computes cross-entropy in-graph over the micro-batch logits in load precision.
        loss = min(tokens, LOSS_CHUNK) * shape.vocab * max(width, 2) * 2
    else:
        loss = 5 * LOSS_CHUNK * shape.vocab * 4
    # On MLX, gradient checkpointing defaults OFF unless explicitly enabled; on TRL/CUDA, ON.
    ckpt = bool(s.gradient_checkpointing) if s.engine == "mlx" else (s.gradient_checkpointing is not False)
    if s.activation_offloading:
        alive, during = 0, working
    elif ckpt:
        alive, during = shape.layers * tokens * (h + ple) * width, working
    else:
        alive, during = shape.layers * layer * tokens, 0
    return alive + max(during, loss), during, loss


def _es_activation_terms(shape: _Shape, s: Settings, width: int) -> int:
    """Forward-only inference KV cache plus one temporary FP32 perturbation layer tensor for ES."""
    kv_cache = 2 * shape.layers * shape.kv_heads * shape.head_dim * width * s.batch * s.length
    max_layer_fp32 = shape.max_linear_numel() * 4
    return kv_cache + max_layer_fp32


def _apply_3tier_budget(
    *,
    base_gpu: int,
    n_layers: int,
    non_layer_bytes: int,
    layer_sizes: Sequence[int],
    frozen_table_bytes: int,
    s: Settings,
    fixed_other_gpu: int,
) -> tuple[int, int, int, int, int]:
    """Compute ``(gpu_base_bytes, host_ram_bytes, ssd_mmap_bytes, resident_layers, offloaded_layers)``.

    Applies Tier-2/Tier-3 budgeting for ``engram_offload`` and ``offload_layers`` cleanly on both
    packed GGUF and standard HF checkpoints.
    """
    from actuator.recipes import hardware

    host_total = hardware.host_memory()
    gpu_cap_gib = hardware.vram_limit_gib(s.vram_limit_gb)
    if gpu_cap_gib is None:
        cards = hardware.training_cards(hardware.detect(), 1, vram_limit_gb=s.vram_limit_gb)
        gpu_cap_gib = cards[0] if cards else None
    gpu_budget = int(gpu_cap_gib * GIB) if gpu_cap_gib is not None else None

    host_ram = 0
    ssd_mmap = 0
    gpu_frozen = frozen_table_bytes
    if frozen_table_bytes > 0:
        engram_mode = s.engram_offload or ("auto" if s.gguf_source else "gpu")
        if engram_mode == "ram":
            host_ram += frozen_table_bytes
            gpu_frozen = 0
        elif engram_mode == "ssd":
            ssd_mmap += frozen_table_bytes
            gpu_frozen = 0
        elif engram_mode == "auto":
            if gpu_budget is not None and frozen_table_bytes <= int(gpu_budget * 0.05):
                gpu_frozen = frozen_table_bytes
            elif host_total is not None and frozen_table_bytes <= int(host_total * 0.50):
                host_ram += frozen_table_bytes
                gpu_frozen = 0
            else:
                ssd_mmap += frozen_table_bytes
                gpu_frozen = 0

    if not offload_layers_active(s.offload_layers) or n_layers <= 0 or not layer_sizes:
        total_gpu = (
            non_layer_bytes + sum(layer_sizes) + gpu_frozen
            if layer_sizes
            else max(0, base_gpu - (frozen_table_bytes - gpu_frozen))
        )
        return total_gpu, host_ram, ssd_mmap, n_layers, 0

    max_layer = max(layer_sizes)
    all_layers_bytes = sum(layer_sizes)
    fixed_cost = non_layer_bytes + gpu_frozen + fixed_other_gpu
    if isinstance(s.offload_layers, int) and not isinstance(s.offload_layers, bool):
        n_offloaded = min(max(0, s.offload_layers), n_layers)
        n_resident = n_layers - n_offloaded
    else:
        # "auto": pack as many layers as fit within ~90% of GPU budget leaving 2 streaming slots.
        if gpu_budget is not None:
            if fixed_cost + all_layers_bytes <= int(gpu_budget * 0.90):
                n_resident = n_layers
                n_offloaded = 0
            else:
                avail = max(0, int(gpu_budget * 0.90) - fixed_cost - 2 * max_layer)
                used = 0
                n_resident = 0
                for sz in layer_sizes:
                    if used + sz <= avail:
                        used += sz
                        n_resident += 1
                    else:
                        break
                n_offloaded = n_layers - n_resident
        else:
            n_resident = 0
            n_offloaded = n_layers

    resident_bytes = sum(layer_sizes[:n_resident])
    pool_bytes = (2 * max_layer) if n_offloaded > 0 else 0
    offloaded_bytes = sum(layer_sizes[n_resident:])
    if offloaded_bytes > 0:
        if host_total is not None:
            ram_cap = int(host_total * 0.75)
            ram_room = max(0, ram_cap - host_ram)
            tier2 = min(offloaded_bytes, ram_room)
            tier3 = offloaded_bytes - tier2
        else:
            tier2 = offloaded_bytes
            tier3 = 0
        host_ram += tier2
        ssd_mmap += tier3

    gpu_base = non_layer_bytes + gpu_frozen + resident_bytes + pool_bytes
    return gpu_base, host_ram, ssd_mmap, n_resident, n_offloaded


_TWO_LAYER_MLP_MODEL_TYPES = frozenset(
    {
        "gpt2",
        "gpt_neo",
        "gpt_neox",
        "gptj",
        "opt",
        "bloom",
        "falcon",
        "phi",
        "mpt",
        "codegen",
        "santacoder",
    }
)


def _graft_branch_projections(
    config: Mapping[str, Any] | None,
    leaves: Sequence[tuple[str, int]] | None = None,
) -> int:
    """Projections per GRAFT MLP branch: 3 for gated SwiGLU/GeGLU, 2 for dense 2-layer MLP."""
    if leaves:
        leaf_names = {name.rpartition(".")[2] for name, _ in leaves}
        if leaf_names & {"gate_proj", "w1", "w3"}:
            return 3
        if leaf_names & {"fc1", "c_fc", "dense_h_to_4h"}:
            return 2
    if config is not None:
        text = _text_config(config)
        model_type = str(text.get("model_type") or config.get("model_type") or "").strip().lower()
        if model_type in _TWO_LAYER_MLP_MODEL_TYPES:
            return 2
    return 3


def _graft_branch_params(
    layers: int,
    hidden: int,
    branch_width: int,
    *,
    config: Mapping[str, Any] | None = None,
    leaves: Sequence[tuple[str, int]] | None = None,
) -> int:
    """Exact trainable parameter count across GRAFT's ``retain_branch`` + ``forget_branch``."""
    if branch_width <= 0:
        return 0
    projs = _graft_branch_projections(config, leaves=leaves)
    return 2 * projs * layers * hidden * branch_width


def _actgra_memory_terms(
    shape: _Shape | None,
    c: _Count | None,
    s: Settings,
) -> tuple[int, int]:
    """Compute ``(gradients_bytes, optimizer_bytes)`` for ActGRA full-weight BF16 training.

    Projected decoder 2D linear matrices hold:
    - Projected FP32 gradient buffers: ``sum(out * min(rank, out, in) * 4)``
    - Compact stochastic rounding remainder: ``projected_params * (0.5 if 4-bit else 1.0)``
    - Projected Adam state + basis: ``sum(out * r * 2 + out * 4 + in * r * 2)`` (BF16 momentum,
      FP32 row variance, BF16 basis)
    Tiny 1D norms/biases use standard FP32 gradients (``4 B/param``) and FP32 Adam masters/moments
    (``12 B/param``). Embeddings and ``lm_head`` remain frozen.
    """
    rank = max(1, int(s.actgra_rank))
    rem_bytes = 0.5 if int(s.actgra_remainder_bits) == 4 else 1.0
    if shape is not None:
        projected_params = shape.dense_linear
        grad_proj = 0
        opt_proj = 0
        attn_mods = list(shape.attn_modules().values())
        for in_f, out_f in attn_mods:
            r = min(rank, in_f, out_f)
            grad_proj += shape.layers * out_f * r * 4
            opt_proj += shape.layers * (out_f * r * 2 + out_f * 4 + in_f * r * 2)
        if shape.dense_layers > 0:
            for in_f, out_f in shape.mlp_modules().values():
                r = min(rank, in_f, out_f)
                grad_proj += shape.dense_layers * out_f * r * 4
                opt_proj += shape.dense_layers * (out_f * r * 2 + out_f * 4 + in_f * r * 2)
        if shape.is_moe and shape.shared_experts > 0 and shape.moe_layers > 0:
            moe_i = shape.moe_intermediate or shape.intermediate
            count = shape.moe_layers * shape.shared_experts
            for in_f, out_f in shape.mlp_modules(moe_i).values():
                r = min(rank, in_f, out_f)
                grad_proj += count * out_f * r * 4
                opt_proj += count * (out_f * r * 2 + out_f * 4 + in_f * r * 2)
        norm_1d = (2 * shape.layers + 1) * shape.hidden
        gradients = grad_proj + norm_1d * 4
        optimizer = int(projected_params * rem_bytes) + opt_proj + norm_1d * 12
        return gradients, optimizer
    if c is not None:
        projected_params = c.quantizable
        sum_in_out = sum(feat for _, feat in (c.adapted or ()))
        if sum_in_out <= 0 and c.layers > 0 and c.hidden > 0:
            sum_in_out = c.layers * 14 * c.hidden
        est_out = sum_in_out // 2
        grad_proj = est_out * rank * 4
        opt_proj = sum_in_out * rank * 2 + est_out * 4
        norm_1d = (2 * c.layers + 1) * c.hidden
        gradients = grad_proj + norm_1d * 4
        optimizer = int(projected_params * rem_bytes) + opt_proj + norm_1d * 12
        return gradients, optimizer
    return 0, 0


def estimate(config: Mapping[str, Any], s: Settings) -> Estimate:
    """Estimate memory terms in bytes for ``config`` under ``s``.

    Computes all terms including activations generically from standard HF config fields for
    dense, GQA, MoE, and multimodal models, on both CUDA GPUs and Apple Silicon MLX, as well
    as packed GGUF checkpoints and 3-tier VRAM / host-RAM / SSD layer streaming.
    """
    _check_stored_quantization(config)
    if _has_counted(config):
        return _counted_estimate(_counted(config), s, config=config)
    shape = _shape(config)
    gguf_meta = config.get(_GGUF_META) if isinstance(config.get(_GGUF_META), Mapping) else None
    use_gguf_packed = gguf_meta is not None and s.gguf_packed is not False
    if (shape.stored4 or use_gguf_packed) and not s.lora:
        raise Unavailable(
            "a packed GGUF checkpoint trains LoRA adapters only (add lora: {})"
            if use_gguf_packed
            else "the checkpoint is stored in 4 bits, where only a LoRA adapter trains"
        )
    is_mlx = s.engine == "mlx"
    is_graft = (not s.lora) and s.graft_branch_width > 0
    is_actgra = (not s.lora) and is_actgra_optimizer(s.optim)
    dtype = "bfloat16" if (is_actgra and s.dtype is None) else (s.dtype or shape.dtype)
    width = _BYTES[dtype]
    experts_4bit = s.experts_in_4bit if s.lora else False
    base4 = (s.quantization or ("nf4" if shape.stored4 else None)) if s.lora else None
    quantized = base4 is not None or use_gguf_packed
    packed = shape.mxfp4 and base4 == "nf4" and s.engine == "actuator" and experts_4bit is not False
    linear4 = (base4 is not None and (shape.stored4 or not shape.mxfp4)) or use_gguf_packed
    experts_held4 = (experts_4bit is True) or (experts_4bit is None and quantized)
    experts_unadapted = experts_held4 and not shape.stored4 and not use_gguf_packed and (not packed or s.vllm)
    adapters = (
        s.lora_r * shape.adapter_features(s, experts_held4=experts_unadapted) if s.lora else 0
    )
    graft_params = (
        _graft_branch_params(shape.layers, shape.hidden, s.graft_branch_width, config=config)
        if is_graft
        else 0
    )
    trainable = adapters if s.lora else (graft_params if is_graft else shape.parameters)
    if is_mlx:
        trained_width = 4 if s.lora else width
    elif s.lora:
        trained_width = 2 if linear4 else 4
    elif is_graft:
        trained_width = 4 if dtype == "float16" else width
    else:
        trained_width = width
    if use_gguf_packed and gguf_meta is not None:
        base = int(gguf_meta.get("total_bytes", 0))
        base_sharded = base
    else:
        base = _base(
            shape, width, base4, sharded=False, packed_mxfp4=packed, experts_4bit=experts_4bit
        )
        base_sharded = _base(
            shape, width, base4, sharded=True, packed_mxfp4=False, experts_4bit=experts_4bit
        )
    reward = s.kind == "reward"
    leaves = _layout_leaves(shape, reward)
    saved = _saved(leaves, s.modules_to_save) if s.lora else 0
    eight = (not is_mlx) and s.optim is not None and "8bit" in s.optim
    if s.kind == "es":
        gradients = 0
        optimizer = 0
        activations = _es_activation_terms(shape, s, width)
        during = 0
        loss = 0
    elif is_graft:
        # GRAFT freezes base weights and trains only retain_branch + forget_branch MLP sub-branches,
        # holding routed (.grad) + pre-routing (_graft_pre_grad) gradients and float32
        # SplitMomentAdamW (exp_avg + exp_avg_sq = 8 B/param) states on branch params only.
        gradients = 2 * trainable * trained_width
        optimizer = trainable * 8
        activations, during, loss = _activation_terms(shape, s, width, quantized=quantized)
    elif is_actgra:
        gradients, optimizer = _actgra_memory_terms(shape, None, s)
        activations, during, loss = _activation_terms(shape, s, width, quantized=quantized)
    else:
        gradients = trainable * trained_width + saved * width
        optimizer = trainable * (2 if eight else 2 * trained_width) + saved * (
            2 if eight else 2 * width
        )
        activations, during, loss = _activation_terms(shape, s, width, quantized=quantized)
        # Layer streaming offloads inter-layer checkpoint activations to pinned host RAM
        # (OffloadedCheckpoint), keeping only active-layer working activations on GPU.
        if offload_layers_active(s.offload_layers) and activations is not None:
            activations = max(during, loss)
    whole = base if use_gguf_packed else shape.parameters * width
    overhead, after = _outside(
        s, base=base, whole=whole, largest=max(n for _, n in leaves) * width, width=width
    )
    if use_gguf_packed and gguf_meta is not None:
        raw_layer_map = gguf_meta.get("layer_bytes") or {}
        layer_sizes = [int(raw_layer_map.get(i, 0)) for i in range(shape.layers)]
        non_layer_bytes = int(gguf_meta.get("non_layer_bytes", 0))
        frozen_table_bytes = int(gguf_meta.get("frozen_table_bytes", 0))
    else:
        embed_bytes = shape.vocab * shape.hidden * width * (1 if shape.tied else 2)
        non_layer_bytes = min(base, embed_bytes)
        per_layer = max(0, (base - non_layer_bytes) // max(1, shape.layers))
        layer_sizes = [per_layer] * shape.layers
        frozen_table_bytes = 0
    gpu_base, host_ram_bytes, ssd_mmap_bytes, resident_layers, offloaded_layers = (
        _apply_3tier_budget(
            base_gpu=base,
            n_layers=shape.layers,
            non_layer_bytes=non_layer_bytes,
            layer_sizes=layer_sizes,
            frozen_table_bytes=frozen_table_bytes,
            s=s,
            fixed_other_gpu=(
                (adapters + graft_params) * trained_width
                + saved * width
                + gradients
                + optimizer
                + (activations or 0)
                + overhead
            ),
        )
    )
    weights_bytes = gpu_base + (adapters + graft_params) * trained_width + saved * width
    unit_linear = (
        max(layer_sizes, default=0)
        if use_gguf_packed
        else (
            int(shape.dense_linear / shape.layers * (_per_4bit(base4) if linear4 else width))
            + int(shape.expert_params / shape.layers * width)
        )
    )
    unit = unit_linear + (adapters + graft_params) // max(1, shape.layers) * trained_width
    head = shape.vocab * shape.hidden * width
    gathered = max(during + 2 * unit, loss + head + unit) - max(during, loss)
    parted = (
        _parted(leaves, s.modules_to_save, shape.vocab * shape.hidden)
        if shape.tied and not reward and not use_gguf_packed
        else 0
    )
    strict_scoring = (gpu_base if use_gguf_packed else (shape.parameters + parted) * width) + overhead
    # The Mac engine scores the original and the fused model as stored (16 bits), not the 4 bits
    # it may train on (adapters/mlx `evaluate_pair`).
    fast_scoring = (whole if is_mlx else gpu_base) + overhead
    scoring = strict_scoring if s.strict_eval else fast_scoring
    frozen = s.teacher + s.reward_model + (gpu_base if s.reference else 0)
    experts_delta = max(base_sharded - base, 0)
    return Estimate(
        dtype=dtype,
        weights=weights_bytes,
        optimizer=optimizer,
        gradients=gradients,
        activations=activations,
        overhead=overhead,
        scoring=scoring,
        frozen=frozen,
        local=s.reward_model,
        gathered=gathered,
        gathered_floor=max(2 * unit, head + unit),
        experts=experts_delta,
        saved=saved,
        strict_scoring=strict_scoring,
        after=after,
        host_ram_bytes=host_ram_bytes,
        ssd_mmap_bytes=ssd_mmap_bytes,
        offloaded_layers=offloaded_layers,
        resident_layers=resident_layers,
    )


@dataclass(frozen=True)
class HarnessMemoryEstimate:
    """Memory budget for loop-owning harness RL (vLLM rollout GPU, trainer GPU, host RAM).

    Models:
    - Rollout GPU (GPU 0) vLLM budget:
      ``base_weights + max_loras * lora_bytes * 1.25 + graph_overhead + min_concurrent_seqs * seq_len * kv_bytes_per_tok``
    - Trainer GPU budget divided across ``concurrent_trainers_on_gpu``
    - 1x 24 GB sleep-level-2 context ceilings derived from model parameter count
      (<=2.5B -> 32k, <=5.5B -> 24k, <=10B -> 16k)
    - Container host-RAM budget (``max_concurrent_containers * container_memory_mb`` + reserve).
    """

    dtype: str
    base_weights_bytes: int
    lora_bytes: int
    lora_pool_bytes: int
    graph_overhead_bytes: int
    kv_bytes_per_tok: int
    kv_cache_bytes: int
    vllm_total_bytes: int
    trainer_single_bytes: int
    trainer_total_bytes: int
    concurrent_trainers_on_gpu: int
    trainer_gpu_budget_per_trainer_bytes: int | None
    trainer_fits: bool | None
    seq_len: int
    recommended_max_seq_len_1gpu_24g: int
    exceeds_1gpu_24g_ceiling: bool
    container_host_ram_bytes: int
    host_ram_reserve_bytes: int
    total_host_ram_needed_bytes: int
    max_concurrent_containers: int
    container_memory_mb: int
    host_ram_available_bytes: int | None
    host_ram_fits: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "base_weights_gib": round(self.base_weights_bytes / GIB, 3),
            "lora_mib": round(self.lora_bytes / (1024**2), 2),
            "lora_pool_gib": round(self.lora_pool_bytes / GIB, 3),
            "graph_overhead_gib": round(self.graph_overhead_bytes / GIB, 3),
            "kv_bytes_per_tok": self.kv_bytes_per_tok,
            "kv_cache_gib": round(self.kv_cache_bytes / GIB, 3),
            "vllm_total_gib": round(self.vllm_total_bytes / GIB, 3),
            "trainer_single_gib": round(self.trainer_single_bytes / GIB, 3),
            "trainer_total_gib": round(self.trainer_total_bytes / GIB, 3),
            "concurrent_trainers_on_gpu": self.concurrent_trainers_on_gpu,
            "trainer_gpu_budget_per_trainer_gib": (
                None
                if self.trainer_gpu_budget_per_trainer_bytes is None
                else round(self.trainer_gpu_budget_per_trainer_bytes / GIB, 3)
            ),
            "trainer_fits": self.trainer_fits,
            "seq_len": self.seq_len,
            "recommended_max_seq_len_1gpu_24g": self.recommended_max_seq_len_1gpu_24g,
            "exceeds_1gpu_24g_ceiling": self.exceeds_1gpu_24g_ceiling,
            "container_host_ram_gib": round(self.container_host_ram_bytes / GIB, 2),
            "total_host_ram_needed_gib": round(self.total_host_ram_needed_bytes / GIB, 2),
            "max_concurrent_containers": self.max_concurrent_containers,
            "container_memory_mb": self.container_memory_mb,
            "host_ram_available_gib": (
                None
                if self.host_ram_available_bytes is None
                else round(self.host_ram_available_bytes / GIB, 2)
            ),
            "host_ram_fits": self.host_ram_fits,
        }


def _recommended_1gpu_24g_context_ceiling(total_params: int) -> int:
    """Honest 1x 24 GB sleep-level-2 context ceiling from model parameter count.

    Matches verified ceilings: ~1.7B <= 32768, ~4B <= 24576, ~8B <= 16384.
    """
    params_b = total_params / 1e9
    if params_b <= 2.5:
        return 32768
    if params_b <= 5.5:
        return 24576
    if params_b <= 10.0:
        return 16384
    if params_b <= 16.0:
        return 8192
    return 4096


def estimate_harness_memory(
    config: Mapping[str, Any],
    *,
    seq_len: int = 16384,
    lora_r: int = 16,
    max_loras: int = 2,
    min_concurrent_seqs: int = 2,
    quantization: str | None = None,
    dtype: str | None = None,
    graph_overhead_bytes: int = int(1.5 * GIB),
    trainer_settings: Settings | None = None,
    trainer_gpu_bytes: int | None = None,
    concurrent_trainers_on_gpu: int = 1,
    max_concurrent_containers: int = 4,
    container_memory_mb: int = 4096,
    host_ram_reserve_bytes: int = 4 * GIB,
    host_ram_bytes: int | None = None,
) -> HarnessMemoryEstimate:
    """Estimate GPU and host-RAM budgets for external-harness RL and co-optimization.

    Rollout GPU (GPU 0) vLLM budget:
        ``base_weights + max_loras * lora_bytes * 1.25 + graph_overhead + min_concurrent_seqs * seq_len * kv_bytes_per_tok``

    Trainer GPU budget is divided across ``concurrent_trainers_on_gpu`` when
    multiple harness adapters share one training GPU. Also checks 1x 24 GB
    sleep-level-2 context ceilings and container host-RAM requirements.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if lora_r < 1:
        raise ValueError(f"lora_r must be >= 1, got {lora_r}")
    if max_loras < 0:
        raise ValueError(f"max_loras must be >= 0, got {max_loras}")
    if min_concurrent_seqs < 1:
        raise ValueError(f"min_concurrent_seqs must be >= 1, got {min_concurrent_seqs}")
    if concurrent_trainers_on_gpu < 1:
        raise ValueError(
            f"concurrent_trainers_on_gpu must be >= 1, got {concurrent_trainers_on_gpu}"
        )

    _check_stored_quantization(config)
    shape = _extract_shape(config)
    if shape is None and not _has_counted(config):
        raise Unavailable(
            "the config lacks standard transformer dimensions "
            "(vocab_size, hidden_size, num_hidden_layers, num_attention_heads) or a readable dtype"
        )

    resolved_dtype = dtype or (shape.dtype if shape is not None else _counted(config).dtype)
    if resolved_dtype not in _BYTES:
        raise Unavailable(f"unsupported dtype {resolved_dtype!r} for harness memory estimation")
    width = _BYTES[resolved_dtype]

    base_weights_bytes = weights(config, quantization=quantization, dtype=resolved_dtype)

    lora_probe = Settings(
        lora=True,
        dtype=resolved_dtype,
        batch=1,
        length=seq_len,
        lora_r=lora_r,
        quantization=quantization,
        kind="grpo",
        on_policy=True,
        device="cuda",
    )
    if shape is not None:
        adapter_params = lora_r * shape.adapter_features(lora_probe)
        kv_bytes_per_tok = 2 * shape.layers * shape.kv_heads * shape.head_dim * width
        total_params = _counted(config).parameters if _has_counted(config) else shape.parameters
    else:
        counted = _counted(config)
        adapter_params = lora_r * _adapted(counted, lora_probe, False)
        # Conservative fallback when kv_heads/head_dim are unavailable in config.
        kv_bytes_per_tok = 2 * counted.layers * counted.hidden * width
        total_params = counted.parameters

    lora_bytes = adapter_params * width
    lora_pool_bytes = math.ceil(max_loras * lora_bytes * 1.25)
    kv_cache_bytes = int(min_concurrent_seqs) * int(seq_len) * int(kv_bytes_per_tok)
    vllm_total_bytes = (
        base_weights_bytes + lora_pool_bytes + int(graph_overhead_bytes) + kv_cache_bytes
    )

    ts = trainer_settings or Settings(
        lora=True,
        dtype=resolved_dtype,
        batch=1,
        length=seq_len,
        lora_r=lora_r,
        quantization=quantization,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if quantization == "nf4" else "adamw_torch_fused",
        use_liger_kernel=True,
        kind="grpo",
        on_policy=True,
        device="cuda",
    )
    trainer_est = estimate(config, as_loaded(config, ts))
    trainer_single_bytes = trainer_est.peak
    slots = int(concurrent_trainers_on_gpu)
    trainer_total_bytes = trainer_single_bytes * slots
    per_slot_budget = (int(trainer_gpu_bytes) // slots) if trainer_gpu_bytes is not None else None
    trainer_fits = (
        (trainer_single_bytes <= per_slot_budget) if per_slot_budget is not None else None
    )

    ceiling = _recommended_1gpu_24g_context_ceiling(total_params)
    exceeds_ceiling = seq_len > ceiling

    container_host_ram_bytes = (
        max(0, int(max_concurrent_containers)) * max(0, int(container_memory_mb)) * (1024**2)
    )
    total_host_ram_needed_bytes = container_host_ram_bytes + max(0, int(host_ram_reserve_bytes))
    avail_host = host_ram_bytes
    if avail_host is None:
        from actuator.recipes import hardware

        avail_host = hardware.host_memory()
    host_ram_fits = (
        (total_host_ram_needed_bytes <= avail_host) if avail_host is not None else None
    )

    return HarnessMemoryEstimate(
        dtype=resolved_dtype,
        base_weights_bytes=base_weights_bytes,
        lora_bytes=lora_bytes,
        lora_pool_bytes=lora_pool_bytes,
        graph_overhead_bytes=int(graph_overhead_bytes),
        kv_bytes_per_tok=int(kv_bytes_per_tok),
        kv_cache_bytes=kv_cache_bytes,
        vllm_total_bytes=vllm_total_bytes,
        trainer_single_bytes=trainer_single_bytes,
        trainer_total_bytes=trainer_total_bytes,
        concurrent_trainers_on_gpu=slots,
        trainer_gpu_budget_per_trainer_bytes=per_slot_budget,
        trainer_fits=trainer_fits,
        seq_len=int(seq_len),
        recommended_max_seq_len_1gpu_24g=ceiling,
        exceeds_1gpu_24g_ceiling=exceeds_ceiling,
        container_host_ram_bytes=container_host_ram_bytes,
        host_ram_reserve_bytes=max(0, int(host_ram_reserve_bytes)),
        total_host_ram_needed_bytes=total_host_ram_needed_bytes,
        max_concurrent_containers=max(0, int(max_concurrent_containers)),
        container_memory_mb=max(0, int(container_memory_mb)),
        host_ram_available_bytes=avail_host,
        host_ram_fits=host_ram_fits,
    )


def _outside(
    s: Settings, *, base: int, whole: int, largest: int, width: int
) -> tuple[int, int]:
    """``(overhead, after)``: what runs beside the model's bytes while it trains, and
    :attr:`Estimate.after`. ``base`` is the model as it trains, ``whole`` as stored (as loaded, in
    16 bits), ``largest`` its largest module's bytes, ``width`` the bytes of one of its values."""
    if s.engine == "mlx":
        fused = min(whole, FUSE_SHARD) if s.lora else 0
        after = whole + fused + MLX_OVERHEAD
        if s.strict_eval:
            # --eval strict scores the original and the saved model in fresh processes with torch
            # on the Mac's GPU in float32 (flows._scoring_numerics), each loaded on the CPU and
            # moved there, as the general engine loads (below).
            ratio = _BYTES["float32"] / width
            loaded = int(whole * ratio)
            after = max(after, loaded + int(largest * ratio) + OVERHEAD + int(loaded * MPS_LEFT))
        return MLX_OVERHEAD, after
    if s.device == "mps":
        overhead = OVERHEAD + int(base * MPS_LEFT)
        return overhead, base + largest + overhead
    return OVERHEAD, 0


def outside(s: Settings) -> str:
    """:attr:`Estimate.after`'s steps, in words, as the subject of a sentence."""
    if s.engine == "mlx":
        scored = (
            "in 32 bits for the strict check, each read on the CPU and moved to this Mac's GPU,"
            if s.strict_eval
            else "in 16 bits,"
        )
        return (
            f"fusing the trained adapter into a 16-bit copy of the model, the result it saves, "
            f"and scoring both models {scored}"
            if s.lora
            else f"scoring the original and the trained model {scored}"
        )
    return "loading the model, which is read on the CPU and moved to this Mac's GPU,"


def _counted_estimate(
    c: _Count, s: Settings, *, config: Mapping[str, Any] | None = None
) -> Estimate:
    """Estimate using exact safetensors tensor counts for weights/adapters, paired with generic
    HF text-config activation estimation whenever text dimensions are available."""
    if c.stored4 and not s.lora:
        raise Unavailable("the checkpoint is stored in 4 bits, where only a LoRA adapter trains")
    if s.lora and c.adapted is None:
        raise Unavailable(
            "the checkpoint stores its linear layers packed in bitsandbytes' 4 "
            "bits, which hides the shapes the adapter's size is counted from"
        )
    is_mlx = s.engine == "mlx"
    is_graft = (not s.lora) and s.graft_branch_width > 0
    is_actgra = (not s.lora) and is_actgra_optimizer(s.optim)
    dtype = "bfloat16" if (is_actgra and s.dtype is None) else (s.dtype or c.dtype)
    width = _BYTES[dtype]
    experts_4bit = s.experts_in_4bit if s.lora else False
    base4 = (s.quantization or ("nf4" if c.stored4 else None)) if s.lora else None
    linear4 = base4 is not None and (c.stored4 or not c.mxfp4)
    packed = c.mxfp4 and base4 == "nf4" and s.engine == "actuator" and experts_4bit is not False
    experts_held4 = (experts_4bit is True) or (experts_4bit is None and base4 is not None)
    unadapted = experts_held4 and not c.stored4 and (not packed or s.vllm)
    adapters = s.lora_r * _adapted(c, s, unadapted) if s.lora else 0
    graft_params = (
        _graft_branch_params(
            c.layers, c.hidden, s.graft_branch_width, config=config, leaves=c.leaves
        )
        if is_graft
        else 0
    )
    trainable = adapters if s.lora else (graft_params if is_graft else c.parameters)
    if is_mlx:
        trained_width = 4 if s.lora else width
    elif s.lora:
        trained_width = 2 if linear4 else 4
    elif is_graft:
        trained_width = 4 if dtype == "float16" else width
    else:
        trained_width = width
    per = _per_4bit(base4)
    held = _held4(c, base4, sharded=False, experts_4bit=experts_4bit)
    sharded = _held4(c, base4, sharded=True, experts_4bit=experts_4bit)
    base = int(held * (MXFP4_BYTES if packed else per) + (c.parameters - held) * width)
    reward = s.kind == "reward"
    leaves = [(name, n) for name, n in c.leaves if not (reward and name.endswith("lm_head"))]
    saved = _saved(leaves, s.modules_to_save) if s.lora else 0
    eight = (not is_mlx) and s.optim is not None and "8bit" in s.optim
    weights_bytes = base + (adapters + graft_params) * trained_width + saved * width
    gpu_base = base
    host_ram_bytes = 0
    ssd_mmap_bytes = 0
    resident_layers = c.layers
    offloaded_layers = 0
    if offload_layers_active(s.offload_layers) and c.layers > 0:
        embed_bytes = min(base, c.vocab * c.hidden * width * (1 if c.tied else 2))
        per_layer = max(0, (base - embed_bytes) // c.layers)
        gpu_base, host_ram_bytes, ssd_mmap_bytes, resident_layers, offloaded_layers = (
            _apply_3tier_budget(
                base_gpu=base,
                n_layers=c.layers,
                non_layer_bytes=embed_bytes,
                layer_sizes=[per_layer] * c.layers,
                frozen_table_bytes=0,
                s=s,
                fixed_other_gpu=(adapters + graft_params) * trained_width + saved * width + OVERHEAD,
            )
        )
        weights_bytes = gpu_base + (adapters + graft_params) * trained_width + saved * width
    whole = c.parameters * width
    overhead, after = _outside(
        s,
        base=base,
        whole=whole,
        largest=max((n for _, n in leaves), default=0) * width,
        width=width,
    )
    shape = _extract_shape(config) if config is not None else None
    if s.kind == "es":
        gradients = 0
        optimizer = 0
        if shape is not None:
            activations = _es_activation_terms(shape, s, width)
        else:
            activations = max((n for _, n in leaves), default=0) * 4
        during, loss = 0, 0
    elif is_graft:
        gradients = 2 * trainable * trained_width
        optimizer = trainable * 8
        if shape is not None:
            activations, during, loss = _activation_terms(
                shape, s, width, quantized=base4 is not None
            )
        else:
            activations, during, loss = None, 0, 0
    elif is_actgra:
        gradients, optimizer = _actgra_memory_terms(shape, c, s)
        if shape is not None:
            activations, during, loss = _activation_terms(
                shape, s, width, quantized=base4 is not None
            )
        else:
            activations, during, loss = None, 0, 0
    else:
        gradients = trainable * trained_width + saved * width
        optimizer = trainable * (2 if eight else 2 * trained_width) + saved * (
            2 if eight else 2 * width
        )
        if shape is not None:
            activations, during, loss = _activation_terms(
                shape, s, width, quantized=base4 is not None
            )
            if offload_layers_active(s.offload_layers) and activations is not None:
                activations = max(during, loss)
        else:
            activations, during, loss = None, 0, 0
    layer_bytes = (sharded * per + (c.quantizable - sharded) * width) / c.layers
    unit = int(layer_bytes) + (adapters + graft_params) // c.layers * trained_width
    head = c.vocab * c.hidden * width
    gathered_floor = max(2 * unit, head + unit)
    gathered = (
        max(during + 2 * unit, loss + head + unit) - max(during, loss)
        if activations is not None
        else gathered_floor
    )
    parted = _parted(leaves, s.modules_to_save, c.vocab * c.hidden) if c.tied and not reward else 0
    strict_scoring = (c.parameters + parted) * width + overhead
    fast_scoring = (whole if is_mlx else gpu_base) + overhead
    scoring = strict_scoring if s.strict_eval else fast_scoring
    frozen = s.teacher + s.reward_model + (gpu_base if s.reference else 0)
    return Estimate(
        dtype=dtype,
        weights=weights_bytes,
        optimizer=optimizer,
        gradients=gradients,
        activations=activations,
        overhead=overhead,
        scoring=scoring,
        frozen=frozen,
        local=s.reward_model,
        gathered=gathered,
        gathered_floor=gathered_floor,
        experts=int((held - sharded) * (width - per)),
        saved=saved,
        strict_scoring=strict_scoring,
        after=after,
        host_ram_bytes=host_ram_bytes,
        ssd_mmap_bytes=ssd_mmap_bytes,
        offloaded_layers=offloaded_layers,
        resident_layers=resident_layers,
    )


def _liger_loss(s: Settings) -> bool:
    return (
        s.use_liger_kernel
        and s.graft_branch_width <= 0
        and s.kind in _CHUNKED
        and not (s.kind == "sft" and s.engine == "actuator")
    )


MLX_LOW: dict[str, Any] = {"quantization": "affine4", "training.gradient_checkpointing": True}
"""``--low-memory`` on the mlx engine: the base held in mlx-lm's 4 bits and gradient
checkpointing. The named recipe ``low-memory``'s own keys are its CUDA levers (bitsandbytes'
``nf4``, the paged 8-bit optimizer, Liger), which that engine does not take; ``actuator train``
writes these in their place (``train.compile_train``), so the figure :func:`low_memory` gives is
the run ``--low-memory`` starts."""


def low_keys(s: Settings) -> dict[str, Any]:
    """``--low-memory``'s levers that are off under ``s`` and applicable to its method/engine."""
    if is_custom_optimizer(s.optim):
        # Custom full-weight optimizers (such as ActGRA) manage their own low-memory state;
        # replacing them with paged_adamw_8bit would increase full-weight VRAM.
        return {}
    if s.graft_branch_width > 0:
        # GRAFT requires unquantized 16-bit base weights, forbids use_liger_kernel, and always
        # trains branch parameters with SplitMomentAdamW, so none of --low-memory's levers apply.
        return {}
    if s.kind == "es":
        if not s.lora or s.quantization is not None:
            return {}
        if s.engine == "mlx":
            return {"quantization": "affine4"}
        if s.device in (None, "cuda"):
            return {"quantization": "nf4"}
        return {}
    if s.engine == "mlx":
        low = dict(MLX_LOW)
        if not s.lora or s.quantization is not None:
            del low["quantization"]
        if s.gradient_checkpointing is True:
            del low["training.gradient_checkpointing"]
        return low
    if s.device not in (None, "cuda"):
        # The named recipe's levers are CUDA's (bitsandbytes' 4 bits and paged optimizer, Liger's
        # Triton kernels), which a run on a Mac's GPU or the CPU refuses: none is offered there.
        return {}
    low = {}
    for key, value in named.read("low-memory").items():
        field = key.removeprefix("training.")
        if (
            getattr(s, field) == value
            or (field == "quantization" and not s.lora)
            or (field == "optim" and "8bit" in (s.optim or ""))
            or (
                field == "use_liger_kernel"
                and s.kind not in TOGGLE_KINDS["use_liger_kernel"][0]
            )
        ):
            continue
        low[key] = value
    return low


def low_memory(s: Settings) -> Settings:
    """``s`` with every ``--low-memory`` lever its method takes switched on."""
    return replace(s, **{key.removeprefix("training."): v for key, v in low_keys(s).items()})


def _lower(config: Mapping[str, Any], s: Settings) -> list[tuple[dict[str, Any], Estimate]]:
    rows: list[tuple[str, Any, Estimate]] = []
    low = low_keys(s)
    for key, value in low.items():
        rows.append(
            (key, value, estimate(config, replace(s, **{key.removeprefix("training."): value})))
        )
    if len(low) > 1:
        rows.append(("recipe", "low-memory", estimate(config, low_memory(s))))
    if s.gradient_checkpointing is False and _extract_shape(config) is not None:
        rows.append(
            (
                "training.gradient_checkpointing",
                True,
                estimate(config, replace(s, gradient_checkpointing=True)),
            )
        )
    return [
        ({"key": key, "value": value, "peak_gib": round(e.peak / GIB, 1)}, e)
        for key, value, e in rows
    ]


def _estimated(
    document: Mapping[str, Any],
) -> tuple[Settings, Estimate, list[tuple[dict[str, Any], Estimate]]]:
    recipe = parse_recipe(document)
    config = read_config(recipe.model, gguf_file=recipe.gguf_file)
    s = as_loaded(config, settings_of(recipe))
    return s, estimate(config, s), _lower(config, s)


_UNCOUNTED = (
    "before the activations, which are not estimated for this model's layers, so whether a batch "
    "fits is found when training starts (actuator train writes the method's least per-device "
    "batch, with the accumulation that keeps the rows per optimizer step)"
)


def _of(s: Settings, e: Estimate) -> str:
    return f"{basis(s)} in {e.dtype}" + ("" if e.activations is not None else f", {_UNCOUNTED}")


def toggles(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [row for row, _ in _estimated(document)[2]]


def summary(document: Mapping[str, Any]) -> dict[str, Any]:
    s, main, rows = _estimated(document)
    return {
        "peak_gib": round(main.peak / GIB, 1),
        "basis": _of(s, main),
        "toggles": [row for row, _ in rows],
    }


def settings_of(
    recipe: ApplianceRecipe,
    *,
    strict_eval: bool = False,
    device: str | None = None,
    read_hub: bool = True,
) -> Settings:
    """The recipe's :class:`Settings`, covering CUDA, Apple Silicon MLX/MPS, and CPU. ``device``:
    the device a recipe that declares none trains on, for its dtype (``schema.run_dtype``);
    ``None``, this machine's, as the engine takes it (CUDA where ``hardware.detect`` finds an
    NVIDIA GPU, else the processor)."""
    kind = recipe.transform.kind
    t = recipe.trainer_settings
    declared = getattr(recipe.training, "max_length", None) is not None
    if t.padding_free and not t.packing and not (t.engine == "actuator" and declared):
        raise Unavailable(
            f"training.padding_free without training.packing, and with no training.max_length "
            f"declared, applies no length (TRL joins each micro-batch's rows into one "
            f"sequence), so the activations are bounded by the sum of the training data's "
            f"{t.per_device_train_batch_size} longest rows "
            f"(training.per_device_train_batch_size), which the estimate does not read; without "
            f"them the other terms are no bound on the peak"
        )
    is_graft = bool(t.route_flagged)
    graft_branch_width = (
        int(t.graft_branch_width)
        if getattr(t, "graft_branch_width", None) is not None
        else 128
    ) if is_graft else 0
    custom_opt = get_custom_optimizer(t.optim)
    if t.dtype is not None:
        dtype = t.dtype
    elif custom_opt is not None and custom_opt.requires_bf16_weights:
        dtype = "bfloat16"
    elif t.engine == "mlx":
        dtype = None
    else:
        # The engine's rule (schema.run_dtype) on the device the run takes undeclared: CUDA
        # where this machine has an NVIDIA GPU, else the processor (appliance.appliance_device).
        from actuator.recipes import hardware

        here = device or ("cuda" if hardware.detect().kind == "cuda" else "cpu")
        dtype = run_dtype(
            None, t.device or here, fast_bfloat16=hardware.processor_bfloat16()
        ) or (None if (recipe.lora is not None or kind == "es" or is_graft) else "float32")
    lora = recipe.lora is not None
    passed = dict(recipe.lora_args) if lora else {}
    teacher = 0
    if kind == "mopd":
        # Teacher model(s) run on dedicated external/managed teacher vLLM server(s), never on the training GPU.
        teacher = 0
    elif kind == "distill" and recipe.transform.teacher_models:
        seen_teachers: set[str] = set()
        for spec in recipe.transform.teacher_models.values():
            if spec in seen_teachers:
                continue
            seen_teachers.add(spec)
            teacher_cfg = (
                read_config(spec) if read_hub else read_config(spec, read_hub=False)
            )
            teacher += weights(teacher_cfg)
    elif kind in ("distill", "grpo") and recipe.transform.teacher_model is not None:
        teacher_cfg = (
            read_config(recipe.transform.teacher_model)
            if read_hub
            else read_config(recipe.transform.teacher_model, read_hub=False)
        )
        teacher = weights(teacher_cfg)
    scorers = 0
    if kind in ("grpo", "es", "sdpo"):
        for item in (recipe.transform.reward or "").split(","):
            head, equals, _weight = item.rpartition("=")
            entry = (head if equals else item).strip()
            if entry.startswith("rm:") and entry.removeprefix("rm:").strip():
                scorers += _reward_model(entry.removeprefix("rm:").strip(), read_hub=read_hub)
    grpo_beta = recipe.effective_grpo_beta() if kind == "grpo" else 0.0
    # Full-weight self-distillation / SDPO scores with a frozen copy for the base and ema teachers
    # (adapters.trl.self_distill); under LoRA they are the adapter switched off or a second one.
    self_distill_copy = kind in ("self_distill", "sdpo") and (
        getattr(recipe.transform, "teacher_model_kind", None) or "ema"
    ) in ("base", "ema")
    precompute_ref = bool((recipe.trainer_args or {}).get("precompute_ref_log_probs", False))
    reference = (
        False
        if kind == "es"
        else (
            (t.engine == "mlx" and kind in ("dpo", "grpo"))
            or (
                not lora
                and (
                    (kind == "dpo" and not precompute_ref)
                    or kind == "kto"
                    or (kind == "grpo" and (bool(t.beta) or grpo_beta > 0.0))
                    or self_distill_copy
                )
            )
        )
    )
    if kind == "es":
        es_cfg = recipe.transform.es or ESSection()
        batch = es_cfg.mini_batch_size or min(es_cfg.batch_size, 16)
        length = es_cfg.max_new_tokens
    else:
        batch = t.per_device_train_batch_size
        length = t.max_length
    return Settings(
        lora=lora,
        dtype=dtype,
        batch=batch,
        length=length,
        lora_r=0 if recipe.lora is None else recipe.lora.r,
        quantization=recipe.quantization,
        gradient_checkpointing=t.gradient_checkpointing,
        optim=t.optim,
        activation_offloading=t.activation_offloading,
        use_liger_kernel=t.use_liger_kernel,
        kind=kind,
        reference=reference,
        teacher=teacher,
        on_policy=kind in ("grpo", "es", "self_distill", "sdpo", "mopd")
        or (kind == "distill" and t.distill_on_policy),
        reward_model=scorers,
        engine=t.engine,
        modules_to_save=tuple(passed.get("modules_to_save") or ()),
        lora_targets=recipe.lora.targets if lora else "all-linear",
        lora_experts=lora and experts_adapted(recipe.lora.targets, recipe.lora.dropout, passed),
        vllm=bool(t.use_vllm),
        device=t.device,
        strict_eval=strict_eval or recipe.eval_mode == "strict",
        experts_in_4bit=t.experts_in_4bit,
        gguf_packed=t.gguf_packed,
        offload_layers=t.offload_layers,
        engram_offload=t.engram_offload,
        vram_limit_gb=t.vram_limit_gb,
        gguf_source=is_gguf_source(recipe.model, recipe.gguf_file),
        lora_merge_aware=getattr(t, "lora_merge_aware", None),
        moe_router=getattr(t, "moe_router", None),
        graft_branch_width=graft_branch_width,
        actgra_rank=int(t.actgra_rank) if getattr(t, "actgra_rank", None) is not None else 128,
        actgra_remainder_bits=(
            int(t.actgra_remainder_bits)
            if getattr(t, "actgra_remainder_bits", None) is not None
            else 4
        ),
        vllm_weight_sharing=getattr(t, "vllm_weight_sharing", None),
    )


def _reward_model(model: str, *, read_hub: bool = True) -> int:
    config = read_config(model) if read_hub else read_config(model, read_hub=False)
    if _has_counted(config):
        return weights(config)
    shape = replace(_shape(config), tied=True)
    return shape.parameters * _BYTES[shape.dtype]


def train_default_settings(
    *, engine: str | None = None, device: str | None = None, strict_eval: bool = False
) -> Settings:
    """LoRA SFT at ``actuator train``'s defaults, as it writes them: no
    ``training.gradient_checkpointing``, which is the trainer's own default (on with TRL; off
    with mlx-lm, ``adapters/mlx``)."""
    train = {k.split(".")[-1]: v for k, (v, _) in training_defaults("sft", lora=True).items()}
    return Settings(
        lora=True,
        dtype="float32" if device == "mps" and engine != "mlx" else None,
        batch=train["per_device_train_batch_size"],
        length=train["max_length"],
        lora_r=train["r"],
        gradient_checkpointing=None,
        lora_targets=train["targets"],
        lora_experts=experts_adapted(train["targets"], train["dropout"], {}),
        engine=engine,
        device=device,
        strict_eval=strict_eval,
    )


_METHOD_WORDS = {
    "dpo": "DPO",
    "kto": "KTO",
    "orpo": "ORPO",
    "simpo": "SimPO",
    "grpo": "GRPO",
    "sdpo": "SDPO",
    "mopd": "MOPD",
    "es": "Evolution Strategies",
    "embed": "embedding fine-tuning",
    "rerank": "reranker fine-tuning",
    "distill": "distillation",
    "self_distill": "self-distillation",
    "reward": "reward-model training",
    "cartridge": "KV-cache cartridge training",
    "circuit_breaker": "circuit-breaker training",
}


def basis(s: Settings) -> str:
    """What an estimate under ``s`` is of, in words."""
    method = (
        (
            "full-parameter"
            if s.kind == "es"
            else f"GRAFT (branch width {s.graft_branch_width})"
            if s.graft_branch_width > 0
            else f"full fine-tuning (ActGRA rank {s.actgra_rank}, {s.actgra_remainder_bits}-bit remainder)"
            if is_actgra_optimizer(s.optim)
            else "full fine-tuning"
        )
        if not s.lora
        else "QLoRA"
        if s.quantization
        else "LoRA"
    )
    where = " (MLX)" if s.engine == "mlx" else ""
    if s.kind == "sft":
        return f"{method}{where} at batch {s.batch} x {s.length} tokens"
    what = "completions" if s.on_policy else "tokens"
    pairs = ", two sequences per row (chosen and rejected)" if s.kind in _PAIRED else ""
    label = _METHOD_WORDS.get(s.kind, s.kind)
    return f"{label} with {method}{where} at batch {s.batch} x {s.length} {what}{pairs}"


_GGUF_META = "_actuator_gguf_meta"
_GGUF_BLK_RE = re.compile(r"^blk\.(\d+)\.")
_GGUF_FROZEN_TABLE_TOKENS = (
    "per_layer_token_embd",
    "embed_tokens_per_layer",
    "engram",
    "ngram_embedding",
)


def _gguf_kv_int(kv_map: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        entry = kv_map.get(key)
        if entry is None:
            continue
        try:
            val = entry.decode()
            if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 0:
                return int(val)
        except Exception:  # noqa: BLE001
            continue
    return None


def _gguf_kv_int_list(kv_map: Mapping[str, Any], *keys: str) -> list[int]:
    for key in keys:
        entry = kv_map.get(key)
        if entry is None:
            continue
        try:
            val = entry.decode()
            if isinstance(val, (list, tuple)):
                return [int(x) for x in val if isinstance(x, (int, float)) and not isinstance(x, bool)]
        except Exception:  # noqa: BLE001
            continue
    return []


def _read_gguf_config(
    model: str, *, gguf_file: str | None = None, read_hub: bool = True
) -> dict[str, Any]:
    """Synthesize a model config + exact packed layer byte counts from local/cached ``.gguf`` headers."""
    from actuator.compress._gguf_contracts import resolve_gguf_shard_paths
    from actuator.compress._gguf_io import read_gguf_header

    shards: tuple[Path, ...] = ()
    local = Path(model).expanduser()
    if local.is_file() and local.suffix.lower() == ".gguf":
        shards = resolve_gguf_shard_paths(local)
    elif local.is_dir():
        target = (local / gguf_file) if gguf_file else local
        shards = resolve_gguf_shard_paths(target)
    elif gguf_file:
        try:
            from huggingface_hub import try_to_load_from_cache

            repo, revision = hub_source(model)
            cached = try_to_load_from_cache(repo, gguf_file, revision=revision)
            if isinstance(cached, str) and Path(cached).is_file():
                shards = resolve_gguf_shard_paths(Path(cached))
        except Exception:  # noqa: BLE001
            shards = ()

    if not shards:
        raise Unavailable(
            f"{model} ({gguf_file or 'GGUF'}) is not downloaded locally yet; packed GGUF header "
            "memory counts are computed once the shard is available locally"
        )

    kv_map: dict[str, Any] = {}
    layer_bytes: dict[int, int] = {}
    non_layer_bytes = 0
    frozen_table_bytes = 0
    total_bytes = 0
    param_count = 0
    ple_layers: set[int] = set()
    engram_layers: set[int] = set()
    type_bytes: Counter[str] = Counter()
    has_output_weight = False

    for shard in shards:
        try:
            hdr = read_gguf_header(shard)
        except Exception as exc:  # noqa: BLE001
            raise Unavailable(f"could not read GGUF header from {shard.name}: {exc}") from None
        for k, v in hdr.kv_map.items():
            kv_map.setdefault(k, v)
        for t in hdr.tensors:
            if t.name == "output.weight":
                has_output_weight = True
            total_bytes += t.nbytes
            param_count += math.prod(int(d) for d in t.dims) if t.dims else 0
            type_bytes[t.type_name] += t.nbytes
            lower_name = t.name.lower()
            blk_match = _GGUF_BLK_RE.match(t.name)
            is_frozen = any(tok in lower_name for tok in _GGUF_FROZEN_TABLE_TOKENS)
            if is_frozen:
                frozen_table_bytes += t.nbytes
                if blk_match is not None:
                    idx = int(blk_match.group(1))
                    if "engram" in lower_name or "ngram" in lower_name:
                        engram_layers.add(idx)
                    else:
                        ple_layers.add(idx)
            elif blk_match is not None:
                idx = int(blk_match.group(1))
                layer_bytes[idx] = layer_bytes.get(idx, 0) + t.nbytes
            else:
                non_layer_bytes += t.nbytes

    arch_entry = kv_map.get("general.architecture")
    arch = str(arch_entry.decode()).strip().lower() if arch_entry is not None else "llama"
    raw_block_count = _gguf_kv_int(kv_map, f"{arch}.block_count")
    nextn = (
        (_gguf_kv_int(kv_map, f"{arch}.nextn_predict_layers") or 0)
        if arch == "qwen4exp"
        else 0
    )
    n_layers = (
        max(1, raw_block_count - nextn)
        if raw_block_count is not None
        else (max(layer_bytes) + 1 if layer_bytes else 1)
    )
    if nextn > 0:
        layer_bytes = {k: v for k, v in layer_bytes.items() if k < n_layers}
    hidden = _gguf_kv_int(kv_map, f"{arch}.embedding_length") or 4096
    inter = _gguf_kv_int(kv_map, f"{arch}.feed_forward_length") or hidden * 4
    heads = _gguf_kv_int(kv_map, f"{arch}.attention.head_count") or max(1, hidden // 128)
    kv_heads = _gguf_kv_int(kv_map, f"{arch}.attention.head_count_kv") or heads
    head_dim = _gguf_kv_int(kv_map, f"{arch}.attention.key_length") or max(1, hidden // heads)
    vocab = _gguf_kv_int(kv_map, f"{arch}.vocab_size")
    if vocab is None:
        tok_entry = kv_map.get("tokenizer.ggml.tokens")
        if tok_entry is not None:
            try:
                vocab = len(tok_entry.decode())
            except Exception:  # noqa: BLE001
                vocab = None
    vocab = vocab or 32000
    n_experts = _gguf_kv_int(kv_map, f"{arch}.expert_count")
    experts_used = _gguf_kv_int(kv_map, f"{arch}.expert_used_count")
    moe_inter = _gguf_kv_int(kv_map, f"{arch}.expert_feed_forward_length")

    kv_ple = _gguf_kv_int_list(kv_map, f"{arch}.ple_layer_ids", f"{arch}.ple.layers")
    kv_engram = _gguf_kv_int_list(kv_map, f"{arch}.engram_layer_ids")
    ple_ids = sorted(ple_layers | set(kv_ple))
    engram_ids = sorted(engram_layers | set(kv_engram))
    dominant_quant = type_bytes.most_common(1)[0][0] if type_bytes else "gguf"

    cfg: dict[str, Any] = {
        "model_type": arch,
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": not has_output_weight,
        _GGUF_META: {
            "arch": arch,
            "total_bytes": total_bytes,
            "non_layer_bytes": non_layer_bytes,
            "layer_bytes": layer_bytes,
            "frozen_table_bytes": frozen_table_bytes,
            "param_count": param_count,
            "quant_summary": dominant_quant,
            "shard_count": len(shards),
        },
    }
    if n_experts:
        cfg["num_local_experts"] = n_experts
    if experts_used:
        cfg["num_experts_per_tok"] = experts_used
    if moe_inter:
        cfg["moe_intermediate_size"] = moe_inter
    if ple_ids:
        cfg["ple_layer_ids"] = ple_ids
    if engram_ids:
        cfg["engram_layer_ids"] = engram_ids
    return cfg


def read_config(
    model: str, *, read_hub: bool = True, gguf_file: str | None = None
) -> dict[str, Any]:
    """Read ``model``'s ``config.json`` (or packed ``.gguf`` shard headers); attach exact
    safetensors header counts when the checkpoint is multimodal, stored in MXFP4, or lacks
    standard config shape fields. With ``read_hub=False`` (dry runs), reads only local folders
    and the local Hugging Face cache."""
    if is_gguf_source(model, gguf_file):
        return _read_gguf_config(model, gguf_file=gguf_file, read_hub=read_hub)
    config = _config_json(model, read_hub=read_hub)
    shape = _extract_shape(config)
    needs_count = (
        shape is None
        or _is_multimodal(config)
        or shape.mxfp4
        or (
            "quantization_config" in config
            and stored_quantization(config) is None
        )
    )
    if not needs_count:
        return config
    try:
        counted: _Count | Unavailable = _count(model, config, read_hub=read_hub)
    except Unavailable as why:
        if shape is not None:
            return config
        counted = why
    return {**config, _COUNTED: counted}


def _offline() -> bool:
    from huggingface_hub import constants

    flag = os.environ.get("HF_HUB_OFFLINE", "").upper() in constants.ENV_VARS_TRUE_VALUES
    return flag or bool(constants.HF_HUB_OFFLINE)


def _config_json(model: str, *, read_hub: bool = True) -> dict[str, Any]:
    local = Path(model).expanduser()
    if local.is_dir():
        return _load(local / "config.json")
    try:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
    except ImportError:
        raise Unavailable("huggingface_hub is not installed") from None
    from huggingface_hub.errors import HFValidationError

    repo, revision = hub_source(model)
    try:
        cached = try_to_load_from_cache(repo, "config.json", revision=revision)
    except HFValidationError as exc:
        raise as_refusal(exc) or ActuatorRefusal(str(exc)) from None
    if isinstance(cached, str):
        return _load(Path(cached))
    if not read_hub:
        raise _Offline(
            f"{repo}'s config.json is not in the Hugging Face cache (dry run skips Hub downloads)"
        )
    if _offline():
        raise _Offline(
            f"offline (HF_HUB_OFFLINE), and {repo}'s config.json is not in the Hugging Face cache"
        )
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return _load(Path(hf_hub_download(repo, "config.json", revision=revision)))
    except (LocalEntryNotFoundError, ConnectionError, TimeoutError):
        raise _Offline(
            f"offline (the Hub could not be reached), and {repo}'s config.json is "
            f"not in the Hugging Face cache"
        ) from None
    except OSError as exc:
        from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, HfHubHTTPError

        if isinstance(exc, GatedRepoError):
            why = f"the Hugging Face Hub keeps {repo} gated, and this computer has no access to it"
        elif isinstance(exc, EntryNotFoundError):
            why = f"{repo} holds no config.json"
        elif isinstance(exc, HfHubHTTPError):
            why = (
                f"the Hugging Face Hub did not give {repo}'s config.json: the model is "
                f"private, or its name or revision is wrong"
            )
        else:
            why = (
                f"{repo}'s config.json could not be saved in the Hugging Face cache "
                f"({exc.strerror or 'the write failed'})"
            )
        raise Unavailable(why) from None


def _expert(features: dict[str, int], name: str, count: int) -> None:
    if is_excluded_lora_target_name(name, freeze_moe_router=False):
        return
    leaf = name.rpartition(".")[2]
    if leaf in MLP_NAMES:
        features[leaf] = features.get(leaf, 0) + count


def _adapted(c: _Count, s: Settings, experts_held: bool) -> int:
    if c.adapted is None:
        return 0
    names = {name for name, _features in c.adapted}
    is_shared_bb = is_shared_backbone_targets(s.lora_targets)
    if is_shared_bb:
        kind, _, built = c.kind.partition(" ")
        taken = shared_backbone_linear(names, kind, built)
    elif s.lora_targets == "all-linear":
        kind, _, built = c.kind.partition(" ")
        frozen = s.kind == "grpo" and s.moe_router != "train"  # freezes_moe_router's rule
        taken = all_linear(names, kind, built, exclude_moe_router=frozen)
    else:
        taken = {name for name in names if _targeted(name, s.lora_targets)}
    total = sum(features for name, features in c.adapted if name in taken)
    if s.lora_experts and not experts_held and not is_shared_bb:
        wanted = MLP_NAMES if s.lora_targets == "all-linear" else MLP_NAMES & set(s.lora_targets)
        for leaf, features in c.expert_features:
            if leaf == "down_proj":
                total += features if "down_proj" in wanted else 0
            elif leaf == "gate_up_proj":
                total += features if wanted - {"down_proj"} else 0
            else:
                total += features if wanted & {leaf, "gate_up_proj"} else 0
    return total


def _count(model: str, config: Mapping[str, Any], *, read_hub: bool = True) -> _Count:
    _check_stored_quantization(config)
    quantization = config.get("quantization_config")
    method = quantization.get("quant_method") if isinstance(quantization, Mapping) else None
    stored4 = stored_quantization(config) is not None
    text = _text_config(config)
    fields = {key: text.get(key) for key in ("vocab_size", "hidden_size", "num_hidden_layers")}
    missing = [key for key, value in fields.items() if not isinstance(value, int) or value < 1]
    if missing:
        read = _read_by_transformers(json.dumps(config, sort_keys=True), tuple(missing))
        if isinstance(read, str):
            raise Unavailable(
                f"the config has no {', '.join(missing)} by those names, and "
                f"transformers, which reads the names each model stores them under, {read}"
            )
        fields.update({key: read.get(key) for key in missing})
        missing = [key for key in missing if not isinstance(fields[key], int) or fields[key] < 1]
        if missing:
            raise Unavailable(f"transformers reads no {', '.join(missing)} from the config")
    vocab = fields["vocab_size"]
    tensors = _tensors(model, read_hub=read_hub)
    names = {name for name, _dtype, _shape in tensors}
    packed = {name.partition(_BNB_STATE)[0] for name in names if _BNB_STATE in name}
    parameters = quantizable = experts = 0
    adapted: list[tuple[str, int]] = []
    expert_features: dict[str, int] = {}
    hidden_shapes = False
    floats: dict[str, int] = {}
    leaves: list[tuple[str, int]] = []
    embeddings = 0
    for name, dtype, shape in tensors:
        numel = math.prod(shape)
        head, sep, _ = name.partition(".weight.")
        if sep and f"{head}.weight" in packed:
            continue
        module = name.rpartition(".")[0]
        if name in packed:
            values = numel * _HEADER_BYTES.get(dtype, 1) * 2
            parameters, quantizable, hidden_shapes = parameters + values, quantizable + values, True
            leaves.append((module, values))
            continue
        stem, _, suffix = name.rpartition("_")
        if suffix == "scales" and f"{stem}_blocks" in names:
            continue
        if suffix == "blocks" and f"{stem}_scales" in names:
            parameters, quantizable = parameters + numel * 2, quantizable + numel * 2
            experts += numel * 2 if ".experts." in name else 0
            leaves.append((module, numel * 2))
            if ".experts." in name and len(shape) == 4:
                _expert(expert_features, stem, shape[0] * (shape[1] + shape[2] * 32))
            continue
        parameters += numel
        leaves.append((module, numel))
        if sorted(shape) == sorted((vocab, fields["hidden_size"])):
            embeddings += 1
        if dtype in _HEADER_DTYPES:
            floats[dtype] = floats.get(dtype, 0) + numel
        if len(shape) < 2 or name.endswith("bias") or vocab in shape:
            continue
        if ".experts." in name:
            quantizable, experts = quantizable + numel, experts + numel
            if len(shape) == 3:
                _expert(expert_features, name, shape[0] * (shape[1] + shape[2]))
            else:
                _expert(expert_features, module, shape[0] + shape[1])
        elif len(shape) == 2:
            quantizable += numel
            adapted.append((module, shape[0] + shape[1]))
    declared = (
        text.get("dtype")
        or text.get("torch_dtype")
        or config.get("dtype")
        or config.get("torch_dtype")
    )
    dtype = (
        declared
        if declared in _BYTES
        else (_HEADER_DTYPES[max(floats, key=floats.__getitem__)] if floats else None)
    )
    if dtype is None or not parameters:
        raise Unavailable("its safetensors header holds no floating-point weights it counts")
    own = any(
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
        adapted=None if hidden_shapes else tuple(adapted),
        expert_features=tuple(sorted(expert_features.items())),
        kind=" ".join(
            [str(text.get("model_type") or config.get("model_type") or "")]
            + list(config.get("architectures") or [])
        ),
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
except (KeyError, ValueError, TypeError):
    raise SystemExit(print("{}"))
print(json.dumps({key: getattr(config, key, None) for key in sys.argv[1:]}))
"""


@functools.cache
def _read_by_transformers(config: str, keys: tuple[str, ...]) -> dict[str, Any] | str:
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
def _tensors(model: str, read_hub: bool = True) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
    try:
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
    if folder is None and not read_hub:
        raise _Offline(
            f"{repo}'s weights are not in the Hugging Face cache to count (dry run skips Hub downloads)"
        )
    if folder is None and _offline():
        raise _Offline(
            f"offline (HF_HUB_OFFLINE), and {repo}'s weights are not in the Hugging Face cache to count"
        )
    try:
        if folder is not None:
            metadata = get_local_safetensors_metadata(folder)
        else:
            metadata = get_safetensors_metadata(repo, revision=revision)
    except NotASafetensorsRepoError:
        raise Unavailable(
            f"{repo} holds no safetensors weights, whose header it counts"
        ) from None
    except (SafetensorsParsingError, ValueError):
        raise Unavailable(f"{repo}'s safetensors header could not be read") from None
    except GatedRepoError:
        raise Unavailable(
            f"the Hugging Face Hub keeps {repo} gated, and this computer has no access to it"
        ) from None
    except HfHubHTTPError as exc:
        raise Unavailable(
            f"the Hugging Face Hub did not give {repo}'s weights' header: it answered "
            f"{exc.response.status_code}"
        ) from None
    except OSError as exc:
        raise _Offline(
            f"{repo}'s weights' header could not be read "
            f"({exc.strerror or 'the Hub could not be reached'})"
        ) from None
    except Exception as exc:
        from actuator.errors import refusal_record

        try:
            code = refusal_record(exc)["code"]
        except TypeError:
            raise exc from None
        if code not in ("hub_unreachable", "offline_missing"):
            raise
        raise _Offline(
            f"the Hub could not be reached, and {repo}'s weights are not in the Hugging "
            f"Face cache to count"
        ) from None
    return tuple(
        (name, info.dtype, tuple(info.shape))
        for file in metadata.files_metadata.values()
        for name, info in file.tensors.items()
    )


def _cache_file(repo: str, filename: str, revision: str | None) -> str | None:
    """The path of ``filename`` of ``repo`` at ``revision`` in the Hugging Face cache, or
    ``None``: huggingface_hub's ``try_to_load_from_cache``, and where huggingface_hub is not
    installed (no training engine yet) the same lookup by its rules (``file_download.py`` and
    ``constants.py``, 1.x): the cache ``HF_HUB_CACHE`` names, else ``HUGGINGFACE_HUB_CACHE``,
    else ``HF_HOME/hub``, else ``XDG_CACHE_HOME/huggingface/hub``, else
    ``~/.cache/huggingface/hub``; the repository's folder ``models--owner--name``; a branch read
    from its ``refs``; the file in ``snapshots/<commit>``."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        pass
    else:
        found = try_to_load_from_cache(repo, filename, revision=revision)
        return found if isinstance(found, str) else None
    environ = os.environ
    home = environ.get("HF_HOME") or os.path.join(
        environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "huggingface",
    )
    cache = environ.get("HF_HUB_CACHE") or environ.get("HUGGINGFACE_HUB_CACHE")
    folder = Path(os.path.expandvars(os.path.expanduser(cache or os.path.join(home, "hub"))))
    folder /= "models--" + repo.replace("/", "--")
    commit = revision or "main"
    try:
        commit = (folder / "refs" / commit).read_text(encoding="utf-8").strip() or commit
    except OSError:  # no such branch: the revision is a commit
        pass
    path = folder / "snapshots" / commit / filename
    return str(path) if path.is_file() else None


def _cached_snapshot(
    repo: str, revision: str | None, names: Sequence[tuple[str, str]] = _WEIGHT_FILES
) -> Path | None:
    def cached(filename: str) -> str | None:
        return _cache_file(repo, filename, revision)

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
    local = Path(model).expanduser()
    if local.is_dir():
        return True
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


def describe(document: Mapping[str, Any], *, gpus: int = 1) -> str:
    """What ``actuator train`` prints before anything is fetched or run: YAML comment lines."""
    try:
        s, main, options = _estimated(document)
    except Unavailable as why:
        return _comment([f"Memory estimate: none here: {why}. The run proceeds as written."])
    gib = _gib
    held = " and ".join(
        name
        for name, present in (
            ("teacher", s.teacher),
            ("reward model", s.reward_model),
            ("reference", s.reference),
        )
        if present
    )
    frozen = f" + the frozen {held} {gib(main.frozen)}" if main.frozen else ""
    runtime_kind = (
        "the Mac engine's runtime and Actuator's own process beside it"
        if s.engine == "mlx"
        else "GPU runtime and allocator reserve, and what moving the model from the CPU to this "
        "Mac's GPU leaves held"
        if s.device == "mps"
        else "GPU runtime and allocator reserve"
    )
    overhead = f" + overhead {gib(main.overhead)} ({runtime_kind})."
    device_label = "unified memory" if s.engine == "mlx" else "the training device"
    if main.training is None:
        lines = [
            (
                f"Memory estimate, from the model's config.json and safetensors header "
                f"(an estimate, not a measurement): at least {gib(main.peak)} GiB on {device_label}, "
                f"{basis(s)} in {main.dtype}, {_UNCOUNTED}."
            ),
            (
                f"Training before its activations {gib(main.floor)} GiB: weights "
                f"{gib(main.weights)}{frozen} + optimizer {gib(main.optimizer)} + gradients "
                f"{gib(main.gradients)}{overhead}"
            ),
        ]
    else:
        lines = [
            (
                f"Memory estimate, from the model's config.json (an estimate, not a measurement): "
                f"about {gib(main.peak)} GiB on {device_label} at its peak, {basis(s)} in "
                f"{main.dtype}."
            ),
            (
                f"Training {gib(main.training)} GiB: weights {gib(main.weights)}{frozen}"
                + f" + optimizer {gib(main.optimizer)} + gradients {gib(main.gradients)} + "
                f"activations {gib(main.activations)} ({_activations(s)}){overhead} "
                + (
                    f"Every sampled completion is taken at the full {s.length} tokens; the prompts' "
                    f"own tokens are not counted."
                    if s.on_policy
                    else f"Every sequence is taken at the full {s.length} tokens."
                )
            ),
        ]
    if main.host_ram_bytes or main.ssd_mmap_bytes:
        tier_parts = [f"VRAM {gib(main.weights)} GiB"]
        if main.host_ram_bytes:
            tier_parts.append(f"Tier-2 host RAM {gib(main.host_ram_bytes)} GiB")
        if main.ssd_mmap_bytes:
            tier_parts.append(f"Tier-3 SSD mmap/stream {gib(main.ssd_mmap_bytes)} GiB")
        if main.offloaded_layers:
            tier_parts.append(
                f"layers: {main.resident_layers} resident / {main.offloaded_layers} streamed"
            )
        lines.append("3-tier memory placement: " + ", ".join(tier_parts) + ".")
    if s.lora and s.modules_to_save:
        named_mods = ", ".join(s.modules_to_save)
        lines.append(
            f"lora_args.modules_to_save ({named_mods}): PEFT trains a copy of each module it names "
            f"whole beside the adapter, here {main.saved:,} parameters, counted with their "
            f"gradients and optimizer state."
            if main.saved
            else f"lora_args.modules_to_save ({named_mods}) names none of this model's modules as "
            f"the estimate reads them, so nothing is counted for it."
        )
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm, is_sequential_vllm

    training = document.get("training") or {}
    if is_colocated_vllm(training.get("use_vllm"), training.get("vllm_mode")):
        lines.append(
            "vLLM, generating on the same GPU, takes its own share of the GPU's memory "
            "besides this (TRL's vllm_gpu_memory_utilization, 0.3 by default)."
        )
    elif is_sequential_vllm(training.get("vllm_mode"), use_vllm=training.get("use_vllm")):
        lines.append(
            "vLLM runs sequentially (stop-and-swap) on this GPU while training is paused on CPU, "
            "so it takes zero colocated GPU VRAM share alongside training."
        )
    term = main.floor if main.training is None else main.training
    if main.after > term or s.engine == "mlx" or s.device == "mps":
        lines.append(
            f"{outside(s)[0].upper()}{outside(s)[1:-1]}: {gib(main.after)} GiB"
            + (", the peak." if main.after >= main.peak and main.after > term else ".")
        )
    elif main.scoring > term:
        final = "the exported model, merged" if s.lora else "the exported model"
        lines.append(
            f"Strict evaluation loads {final} in {main.dtype} on the same device: "
            f"{gib(main.scoring)} GiB, the peak."
        )
    fit_note = _hardware_fit_note(document, s, main, gpus=gpus)
    if fit_note:
        lines.append(fit_note)
    if options:
        lines.append("Peak with each toggle (its recipe key):")
    rows = []
    for row, e in options:
        term = e.floor if e.training is None else e.training
        rows.append(
            f"    {row['peak_gib']:>5.1f} GiB  {_label(row)}"
            + (
                f" (training {gib(term)}; the peak is "
                + (
                    "the full-precision load"
                    if e.scoring >= e.after
                    else "the fuse and scoring after training"
                    if s.engine == "mlx"
                    else "loading the model"
                )
                + ")"
                if max(e.scoring, e.after) > term
                else ""
            )
        )
    return _comment(lines, rows)


def _hardware_fit_note(
    document: Mapping[str, Any], s: Settings, main: Estimate, *, gpus: int = 1
) -> str | None:
    """Plain-English fit warning for :func:`describe` against the detected GPU(s) or Apple Silicon
    unified-memory room when the plan exceeds what fits here; ``None`` when it fits or hardware
    memory is not checked."""
    from actuator.recipes import hardware

    machine = hardware.detect()
    if machine.kind == "cpu":
        return None
    if machine.kind == "mps":
        if s.engine != "mlx" and s.device != "mps":
            return None
        card = hardware.mac_room()
        if card is None:
            return None
        room = card
        where = f"the {_gib(card)} GiB this Mac lets its graphics use"
        processes = 1
    else:
        if s.device not in (None, "cuda") or not machine.gpu_memory_gib:
            return None
        from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

        training = document.get("training") or {}
        serves_vllm = is_dedicated_vllm_server(
            training.get("vllm_mode"), use_vllm=training.get("use_vllm")
        )
        requested = max(1, int(gpus))
        processes = max(1, requested - 1) if serves_vllm and requested > 1 else requested
        cards = list(machine.gpu_memory_gib)
        if serves_vllm and len(cards) > 1:
            cards = cards[:-1]
        used_cards = cards[:processes] or list(machine.gpu_memory_gib)
        card = int(min(used_cards) * GIB)
        vllm, _ = hardware.colocated_share(document)
        room = int(card * (1 - vllm))
        where = (
            f"each GPU's {_gib(card)} GiB across {processes} GPUs"
            if processes > 1
            else f"this GPU's {_gib(card)} GiB"
        )
    each = share(main, processes, card)
    if each.floor > room:
        return (
            f"Warning: this plan needs at least {_gib(each.floor)} GiB, more than {where}, "
            f"so the run will be refused before the download."
        )
    if each.need is not None and each.need > room:
        remedy = (
            "lower the per-device batch size or enable --low-memory"
            if low_keys(s)
            else "lower the per-device batch size"
        )
        return (
            f"Warning: this plan needs about {_gib(each.need)} GiB, more than {where}; "
            f"{remedy}."
        )
    return None


def _label(row: Mapping[str, Any]) -> str:
    if row["key"] == "recipe":
        return f"all of these: --{row['value']}"
    value = row["value"]
    return f"{row['key']}: {str(value).lower() if isinstance(value, bool) else value}"


def _activations(s: Settings) -> str:
    if s.kind == "es":
        return (
            "inference KV cache plus one temporary FP32 perturbation layer "
            "(zero gradients, zero optimizer state)"
        )
    if s.kind == "reward" or _liger_loss(s):
        loss = ""
    elif s.kind == "distill":
        loss = "both models' full-vocabulary logits and their divergence"
    elif s.kind == "self_distill":
        loss = "both scorings' full-vocabulary scores over the sampled answers"
    elif s.kind != "sft":
        loss = "the full-vocabulary logits"
    else:
        loss = "the chunked loss's tensors"
    ckpt = bool(s.gradient_checkpointing) if s.engine == "mlx" else (s.gradient_checkpointing is not False)
    if not ckpt and not s.activation_offloading:
        return "every layer's activations" + (f" plus {loss}" if loss else "")
    one = "one layer's activations" if s.activation_offloading else "one layer recomputed"
    peak = f"the larger of {one} and {loss}" if loss else one
    if s.activation_offloading:
        return f"{peak}; offloading keeps the rest in CPU memory"
    return f"the layer inputs kept for the backward pass plus {peak}"


def _comment(paragraphs: Sequence[str], rows: Sequence[str] = ()) -> str:
    wrap = {"break_long_words": False, "break_on_hyphens": False}
    lines = [
        line
        for text in paragraphs
        for line in textwrap.wrap(
            text, 88, initial_indent="# ", subsequent_indent="#   ", **wrap
        )
    ]
    return "\n".join([*lines, *(f"# {row}" for row in rows)]) + "\n\n"
