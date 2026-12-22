"""Core memory estimation constants, dataclasses, and Hugging Face config shape extraction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

GIB = 1024**3
_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
NF4_BYTES = (4 + 8 / 64 + 32 / (64 * 256)) / 8
AFFINE4_BYTES = (4 + 2 * 16 / 64) / 8
MXFP4_BYTES = 17 / 32
OVERHEAD = GIB
MLX_OVERHEAD = int(1.1 * GIB)
FUSE_SHARD = 5 * GIB
MPS_LEFT = 0.27
LOSS_CHUNK = 256
_PAIRED = ("dpo", "orpo", "simpo", "reward")
_CHUNKED = ("sft", "dpo", "grpo")
FULL_LOGITS = 2
METHOD_LOGITS = {"orpo": 2.5}
FSDP2_UNEXPLAINED = int(2.07 * GIB)
DISTILL_BYTES = 40
SELF_DISTILL_BYTES = 20
_COUNTED = "_actuator_counted"
_GGUF_META = "_actuator_gguf_meta"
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
    """Raised when memory cannot be estimated; ``str()`` explains why."""


class _Offline(Unavailable):
    """Offline and the model's config.json is not cached locally."""


@dataclass(frozen=True)
class Settings:
    """Recipe knobs read by the memory estimator."""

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
    teacher: int = 0
    on_policy: bool = False
    reward_model: int = 0
    engine: str | None = None
    modules_to_save: tuple[str, ...] = ()
    lora_targets: str | tuple[str, ...] = "all-linear"
    lora_experts: bool = False
    vllm: bool = False
    device: str | None = None
    strict_eval: bool = False
    experts_in_4bit: bool | None = None
    gguf_packed: str | bool = "auto"
    offload_layers: str | int | None = None
    engram_offload: str | None = None
    vram_limit_gb: float | None = None
    gguf_source: bool = False
    lora_merge_aware: str | None = None
    moe_router: str | None = None
    graft_branch_width: int = 0
    actgra_rank: int = 128
    actgra_remainder_bits: int = 4
    vllm_weight_sharing: str | None = None
    export_mode: str = "adapter"
    export_format: str | None = None


@dataclass(frozen=True)
class Estimate:
    """Per-component memory breakdown in bytes."""

    dtype: str
    weights: int
    optimizer: int
    gradients: int
    activations: int | None
    overhead: int
    scoring: int
    frozen: int = 0
    local: int = 0
    gathered: int = 0
    gathered_floor: int = 0
    experts: int = 0
    saved: int = 0
    strict_scoring: int = 0
    after: int = 0
    host_ram_bytes: int = 0
    ssd_mmap_bytes: int = 0
    offloaded_layers: int = 0
    resident_layers: int = 0

    @property
    def floor(self) -> int:
        return self.weights + self.frozen + self.optimizer + self.gradients + self.overhead

    @property
    def training(self) -> int | None:
        return None if self.activations is None else self.floor + self.activations

    @property
    def peak(self) -> int:
        return max(self.floor if self.training is None else self.training, self.scoring, self.after)


@dataclass(frozen=True)
class Share:
    """Per-GPU memory share across ``one``, ``ddp``, or ``fsdp2``."""

    route: str
    need: int | None
    floor: int
    processes: int

    @property
    def where(self) -> str:
        return (
            "on the GPU"
            if self.route == "one"
            else (
                f"on each of the {self.processes} GPUs ("
                f"{'DDP' if self.route == 'ddp' else 'FSDP2'})"
            )
        )


def share(e: Estimate, processes: int, card: int | None, *, offload: bool = False) -> Share:
    """Each GPU's share of ``e`` across ``processes`` cards (smallest ``card`` bytes)."""
    whole = e.training
    floor = e.floor
    if processes <= 1:
        return Share("one", None if whole is None else max(whole, e.after), max(floor, e.after), 1)
    if not offload and (card is None or (floor if whole is None else whole) <= card):
        return Share("ddp", whole, floor, processes)
    shards = e.weights + e.experts + e.frozen - e.local + e.optimizer + e.gradients
    fixed = (0 if offload else shards // processes) + e.local + e.overhead + FSDP2_UNEXPLAINED
    need = None if e.activations is None else fixed + e.gathered + e.activations
    return Share("fsdp2", need, fixed + e.gathered_floor, processes)


def least_batch(kind: str) -> int:
    """Smallest per-device batch the method's trainer accepts: 2 for KTO, else 1."""
    return 2 if kind == "kto" else 1


def refittable(kind: str, trainer_args: Mapping[str, Any] | None) -> bool:
    """Whether halving per-device batch and scaling grad accumulation preserves optimizer steps."""
    return kind not in ("embed", "rerank") and not (
        kind == "grpo" and (trainer_args or {}).get("steps_per_generation") is not None
    )


@dataclass(frozen=True)
class _Count:
    """Exact tensor breakdown read from safetensors headers."""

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
    def moe_i(self) -> int:
        return self.moe_intermediate or self.intermediate

    @property
    def moe_layers(self) -> int:
        return 0 if not self.is_moe else max(self.layers - min(self.first_k_dense, self.layers), 0)

    @property
    def dense_layers(self) -> int:
        return self.layers - self.moe_layers

    def attn_modules(self) -> dict[str, tuple[int, int]]:
        q = self.heads * self.head_dim
        kv = self.kv_heads * self.head_dim
        h = self.hidden
        return {"q_proj": (h, q), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (q, h)}

    def mlp_modules(self, intermediate: int | None = None) -> dict[str, tuple[int, int]]:
        h = self.hidden
        i = self.intermediate if intermediate is None else intermediate
        return {"gate_proj": (h, i), "up_proj": (h, i), "down_proj": (i, h)}

    def modules(self) -> dict[str, tuple[int, int]]:
        return {**self.attn_modules(), **self.mlp_modules()}

    @property
    def active_intermediate(self) -> int:
        if not self.is_moe:
            return self.intermediate * 2 if self.double_wide_mlp else self.intermediate
        moe_active = (max(self.experts_per_tok, 1) + self.shared_experts) * self.moe_i
        return max(moe_active, self.intermediate if self.dense_layers else 0)

    @property
    def expert_params(self) -> int:
        if not self.is_moe:
            return 0
        return (
            self.moe_layers
            * self.num_experts
            * sum(a * b for a, b in self.mlp_modules(self.moe_i).values())
        )

    @property
    def dense_linear(self) -> int:
        attn = self.layers * sum(a * b for a, b in self.attn_modules().values())
        dense_mlp = self.dense_layers * sum(a * b for a, b in self.mlp_modules().values())
        shared = (
            self.moe_layers
            * self.shared_experts
            * sum(a * b for a, b in self.mlp_modules(self.moe_i).values())
            if (self.is_moe and self.shared_experts > 0)
            else 0
        )
        return attn + dense_mlp + shared

    @property
    def linear(self) -> int:
        return self.dense_linear + self.expert_params

    @property
    def parameters(self) -> int:
        embeddings = self.vocab * self.hidden * (1 if self.tied else 2)
        ple = (
            self.per_layer_input_vocab * self.per_layer_input_hidden * self.layers
            + self.layers * 2 * self.hidden * self.per_layer_input_hidden
            if self.per_layer_input_hidden > 0
            else 0
        )
        return embeddings + ple + self.linear + (2 * self.layers + 1) * self.hidden

    def max_linear_numel(self) -> int:
        mods = [*self.attn_modules().values(), *self.mlp_modules().values()]
        if self.is_moe:
            mods.extend(self.mlp_modules(self.moe_i).values())
        return max(a * b for a, b in mods)

    def adapter_features(self, s: Settings, *, experts_held4: bool = False) -> int:
        from actuator.recipes.memory.lora_targets import is_shared_backbone_targets

        targets = s.lora_targets
        is_shared_bb = is_shared_backbone_targets(targets)
        wanted_all = targets == "all-linear" or is_shared_bb
        target_set = set() if wanted_all else set(targets)

        def _sum_feat(mods: Mapping[str, tuple[int, int]]) -> int:
            return sum(a + b for name, (a, b) in mods.items() if wanted_all or name in target_set)

        total = self.layers * _sum_feat(self.attn_modules()) + self.dense_layers * _sum_feat(
            self.mlp_modules()
        )
        if self.is_moe:
            moe_feat = _sum_feat(self.mlp_modules(self.moe_i))
            if self.shared_experts > 0:
                total += self.moe_layers * self.shared_experts * moe_feat
            if s.lora_experts and not experts_held4 and not is_shared_bb:
                total += self.moe_layers * self.num_experts * moe_feat
        return total


@dataclass(frozen=True)
class HarnessMemoryEstimate:
    """Memory budget for loop-owning harness RL (vLLM rollout GPU, trainer GPU, host RAM)."""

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
        def _g(n: int, digits: int = 3) -> float:
            return round(n / GIB, digits)

        return {
            "dtype": self.dtype,
            "base_weights_gib": _g(self.base_weights_bytes),
            "lora_mib": round(self.lora_bytes / (1024**2), 2),
            "lora_pool_gib": _g(self.lora_pool_bytes),
            "graph_overhead_gib": _g(self.graph_overhead_bytes),
            "kv_bytes_per_tok": self.kv_bytes_per_tok,
            "kv_cache_gib": _g(self.kv_cache_bytes),
            "vllm_total_gib": _g(self.vllm_total_bytes),
            "trainer_single_gib": _g(self.trainer_single_bytes),
            "trainer_total_gib": _g(self.trainer_total_bytes),
            "concurrent_trainers_on_gpu": self.concurrent_trainers_on_gpu,
            "trainer_gpu_budget_per_trainer_gib": None
            if self.trainer_gpu_budget_per_trainer_bytes is None
            else _g(self.trainer_gpu_budget_per_trainer_bytes),
            "trainer_fits": self.trainer_fits,
            "seq_len": self.seq_len,
            "recommended_max_seq_len_1gpu_24g": self.recommended_max_seq_len_1gpu_24g,
            "exceeds_1gpu_24g_ceiling": self.exceeds_1gpu_24g_ceiling,
            "container_host_ram_gib": _g(self.container_host_ram_bytes, 2),
            "total_host_ram_needed_gib": _g(self.total_host_ram_needed_bytes, 2),
            "max_concurrent_containers": self.max_concurrent_containers,
            "container_memory_mb": self.container_memory_mb,
            "host_ram_available_gib": None
            if self.host_ram_available_bytes is None
            else _g(self.host_ram_available_bytes, 2),
            "host_ram_fits": self.host_ram_fits,
        }


def _text_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return next(
        (sub for key in _TEXT_SECTIONS if isinstance(sub := config.get(key), Mapping)), config
    )


def _is_multimodal(config: Mapping[str, Any]) -> bool:
    return any(isinstance(config.get(key), Mapping) for key in _MULTIMODAL_KEYS)


def stored_quantization(config: Mapping[str, Any]) -> str | None:
    """Return ``'nf4'`` when checkpoint is stored in bitsandbytes 4-bit, else ``None``."""
    qcfg = config.get("quantization_config")
    return "nf4" if (isinstance(qcfg, Mapping) and qcfg.get("load_in_4bit")) else None


def bitsandbytes_4bit(config: Mapping[str, Any], quantization: str | None) -> bool:
    """Whether loading with ``quantization`` holds linear layers in bitsandbytes 4-bit."""
    if stored_quantization(config) is not None:
        return True
    stored = config.get("quantization_config")
    method = stored.get("quant_method") if isinstance(stored, Mapping) else None
    return quantization == "nf4" and method != "mxfp4"


def as_loaded(config: Mapping[str, Any], s: Settings) -> Settings:
    """Reflect a checkpoint's stored 4-bit quantization onto ``s`` for LoRA runs."""
    stored = stored_quantization(config)
    return (
        replace(s, quantization=stored)
        if (stored is not None and s.lora and s.quantization is None)
        else s
    )


def _int_field(mapping: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return None


def _extract_shape(config: Mapping[str, Any]) -> _Shape | None:
    text = _text_config(config)
    vocab = _int_field(text, "vocab_size") or _int_field(config, "vocab_size")
    hidden = _int_field(text, "hidden_size", "n_embd", "d_model")
    layers = _int_field(text, "num_hidden_layers", "n_layer", "num_layers")
    heads = _int_field(text, "num_attention_heads", "n_head")
    if not (vocab and hidden and layers and heads):
        return None
    num_experts = _int_field(text, *_EXPERT_COUNT_KEYS) or 0
    moe_inter = _int_field(text, "moe_intermediate_size") or 0
    inter = (
        _int_field(text, "intermediate_size", "n_inner", "ffn_dim", "d_ff")
        or moe_inter
        or 4 * hidden
    )
    if num_experts > 0 and not moe_inter:
        moe_inter = inter
    ple_h = _int_field(text, "hidden_size_per_layer_input") or 0
    declared_dtype = (
        text.get("dtype")
        or text.get("torch_dtype")
        or config.get("dtype")
        or config.get("torch_dtype")
        or "float32"
    )
    if declared_dtype not in _BYTES:
        return None
    qcfg = config.get("quantization_config")
    qmethod = qcfg.get("quant_method") if isinstance(qcfg, Mapping) else None
    return _Shape(
        vocab=vocab,
        hidden=hidden,
        layers=layers,
        intermediate=inter,
        heads=heads,
        kv_heads=_int_field(text, "num_key_value_heads", "num_kv_heads") or heads,
        head_dim=_int_field(text, "head_dim") or max(hidden // heads, 1),
        tied=bool(text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))),
        dtype=declared_dtype,
        stored4=stored_quantization(config) is not None,
        mxfp4=qmethod == "mxfp4",
        num_experts=num_experts,
        experts_per_tok=_int_field(text, "num_experts_per_tok", "top_k")
        or (2 if num_experts > 0 else 0),
        moe_intermediate=moe_inter,
        shared_experts=_int_field(text, "n_shared_experts", "num_shared_experts") or 0,
        first_k_dense=_int_field(text, "first_k_dense_replace") or 0,
        sliding_window=_int_field(text, "sliding_window"),
        double_wide_mlp=bool(text.get("use_double_wide_mlp", False)),
        global_head_dim=_int_field(text, "global_head_dim") or 0,
        per_layer_input_hidden=ple_h,
        per_layer_input_vocab=(_int_field(text, "vocab_size_per_layer_input") or vocab)
        if ple_h > 0
        else 0,
    )


def _mlx_stored_bits(config: Mapping[str, Any]) -> tuple[int, int] | None:
    from actuator.adapters.mlx import is_prequantized_mlx_config

    if not is_prequantized_mlx_config(config):
        return None
    raw = (
        config.get("quantization")
        if isinstance(config.get("quantization"), Mapping)
        else config.get("quantization_config")
    )
    if not isinstance(raw, Mapping):
        return None
    bits = _int_field(raw, "bits")
    if bits is None:
        layer_bits = [
            b
            for v in raw.values()
            if isinstance(v, Mapping) and (b := _int_field(v, "bits")) is not None
        ]
        bits = layer_bits[0] if layer_bits else 4
    return int(bits), int(_int_field(raw, "group_size") or 64)


def _mlx_stored_bytes_per_param(bits: int, group_size: int) -> float:
    return (bits / 8.0) + (4.0 / max(1, group_size))


def _check_stored_quantization(config: Mapping[str, Any], *, engine: str | None = None) -> None:
    if engine == "mlx" and _mlx_stored_bits(config) is not None:
        return
    qcfg = config.get("quantization_config")
    if qcfg is None:
        if engine != "mlx" and _mlx_stored_bits(config) is not None:
            raise Unavailable(
                (
                    "the checkpoint is stored in MLX quantized format, which only "
                    "training.engine: mlx trains from"
                )
            )
        return
    method = qcfg.get("quant_method") if isinstance(qcfg, Mapping) else None
    if stored_quantization(config) is not None or method == "mxfp4":
        return
    raise Unavailable(
        (
            f"the checkpoint is stored quantized ({method or 'by an unnamed method'}), which "
            "the run does not train from"
        )
    )


def _shape(config: Mapping[str, Any], *, engine: str | None = None) -> _Shape:
    _check_stored_quantization(config, engine=engine)
    shape = _extract_shape(config)
    if shape is None:
        raise Unavailable(
            "the config lacks standard transformer dimensions "
            "(vocab_size, hidden_size, num_hidden_layers, num_attention_heads) or a readable dtype"
        )
    return shape


def _has_counted(config: Mapping[str, Any]) -> bool:
    return isinstance(config.get(_COUNTED), _Count)


def _counted(config: Mapping[str, Any]) -> _Count:
    counted = config.get(_COUNTED)
    if isinstance(counted, _Count):
        return counted
    if isinstance(counted, Unavailable):
        raise counted
    raise Unavailable("the checkpoint's weights could not be counted from config or safetensors")


def _per_4bit(quantization: str | None) -> float:
    return AFFINE4_BYTES if quantization == "affine4" else NF4_BYTES


def _held4(
    c: _Count, quantization: str | None, *, sharded: bool, experts_4bit: bool | None = None
) -> int:
    experts_held = (experts_4bit is True) or (experts_4bit is None and quantization is not None)
    if quantization is None:
        return 0 if (c.stored4 or sharded or not experts_held) else c.experts
    linear = c.quantizable - c.experts if (c.stored4 or not c.mxfp4) else 0
    return linear + (0 if (c.stored4 or sharded or not experts_held) else c.experts)


def _saved(leaves: Sequence[tuple[str, int]], targets: Sequence[str]) -> int:
    if not targets:
        return 0
    target_tuple = tuple(targets)
    return sum(
        count
        for module, count in leaves
        if any(
            ".".join(parts[:end]).endswith(target_tuple)
            for parts in (module.split("."),)
            for end in range(len(parts), 0, -1)
        )
    )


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
    expert_sz = shape.num_experts * sum(a * b for a, b in shape.mlp_modules(shape.moe_i).values())
    for layer in range(shape.layers):
        rows.extend(
            (f"model.layers.{layer}.self_attn.{n}", a * b)
            for n, (a, b) in shape.attn_modules().items()
        )
        if layer < shape.dense_layers:
            rows.extend(
                (f"model.layers.{layer}.mlp.{n}", a * b)
                for n, (a, b) in shape.mlp_modules().items()
            )
        else:
            rows.append((f"model.layers.{layer}.mlp.experts", expert_sz))
        rows.extend(
            (f"model.layers.{layer}.{norm}", shape.hidden)
            for norm in ("input_layernorm", "post_attention_layernorm")
        )
    if not reward:
        rows.append(("lm_head", shape.vocab * shape.hidden))
    return tuple(rows)


def _liger_loss(s: Settings) -> bool:
    return (
        s.use_liger_kernel
        and s.graft_branch_width <= 0
        and s.kind in _CHUNKED
        and not (s.kind == "sft" and s.engine == "actuator")
    )


def _mlx_will_fuse(s: Settings) -> bool:
    return bool(s.lora) and (s.export_mode == "merged" or s.export_format == "gguf")
