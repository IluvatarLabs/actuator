"""Architecture conversion: a dense transformer becomes a Gated DeltaNet hybrid (RADLADS)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Annotated, Any

from pydantic import BeforeValidator

from actuator.errors import ActuatorRefusal
from actuator.recipes.schema.fields import Count, Number, Whole, option
from actuator.recipes.schema.options import Word, one_of

DEFAULT_WEB_DATA = "hf:mlfoundations/dclm-baseline-1.0-parquet"
DEFAULT_CHAT_DATA = "hf:a-m-team/AM-Qwen3-Distilled"
MIN_PASSKEY_LENGTH = 512
MAX_PASSKEY_LENGTH = 32_768
STAGES = ("stage1", "stage2", "chat")
_TOKENS = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([kKmMbB]?)\s*$")
_SCALE = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}
# Settings that change where or how a conversion runs, not what it trains: a resumed run may differ
_FREE = {"free": True}

CONVERT_BLOCK_SPEC: dict[str, Any] = {
    "name": "convert",
    "category": "architecture_transform",
    "backends": ("radlads-hybrid",),
    "input_topology": ("dense_hf",),
    "output_topology": "hybrid_hf",
    "output_model_type": "qwen3_5_text",
    "requires_precision": ("bf16", "fp16", "fp32"),
    "refused_inputs": ("quantized_4bit", "quantized_8bit", "hybrid_hf", "ssm_hf", "moe_hf"),
    "recommended_before": ("merge", "abliterate"),
    "must_precede": ("quantize", "export"),
    "compatible_after": ("sft", "lora", "dpo", "export_gguf", "export_vllm", "export_mlx"),
    "refused_after": ("train_mlx",),
    "verdict_gates": ("chat_behaviour", "long_context_niah", "paired_verdict"),
    "refusal_message": (
        "Architecture conversion requires an unquantized dense Hugging Face transformer "
        "(BF16/FP16/FP32). Run merge or abliterate before convert; run task LoRA/SFT, "
        "quantization or export (GGUF, vLLM, TorchAO, or MLX for fixed-interval layouts) after it."
    ),
}

_STANDARD = {
    "stage1_tokens": 100_000_000,
    "stage1_seq_len": 512,
    "stage1_batch": 32,
    "stage2_tokens": 600_000_000,
    "stage2_seq_len": 4096,
    "stage2_batch": 32,
    "chat_tokens": 0,
    "chat_seq_len": 4096,
    "chat_batch": 64,
}
PRESETS: dict[str, dict[str, Any]] = {
    "standard": dict(_STANDARD),
    "thorough": {**_STANDARD, "chat_tokens": 500_000_000},
}

CHOICES = {
    "preset": tuple(PRESETS),
    "stage2_mode": ("full", "linear_only"),
    "linear_key_head_mode": ("kv", "full"),
    "optimizer": ("auto", "adamw", "adamw8bit"),
    "dtype": ("bf16", "fp16", "fp32"),
}


def passkey_lengths(declared_context: int | None) -> tuple[int, ...]:
    top = min(MAX_PASSKEY_LENGTH, int(declared_context or MAX_PASSKEY_LENGTH))
    return tuple(n for n in (2048 << i for i in range(5)) if n <= top)


def read_checkpoint_state(folder: Path) -> dict[str, Any] | None:
    """A checkpoint's ``state.json``, when every file it lists is there."""
    from actuator.recipes.traits import _read_json_dict

    state = _read_json_dict(folder / "state.json")
    if state is None:
        return None
    listed = state.get("files") if isinstance(state.get("files"), list) else None
    return state if all((folder / str(n)).is_file() for n in listed or ["student.pt"]) else None


def parse_tokens(raw: str | int, flag: str) -> int:
    """A token count such as ``100M`` or ``50000``."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    found = None if isinstance(raw, bool) else _TOKENS.match(str(raw))
    if found is None:
        raise ActuatorRefusal(f"{flag}: expected token count like 100M or 50000, got {raw!r}.")
    return int(round(float(found.group(1)) * _SCALE[found.group(2).lower()]))


_Tokens = Annotated[int, BeforeValidator(lambda said: parse_tokens(said, "tokens"))]


def fixed_interval(layer_types: list[str] | tuple[str, ...]) -> int | None:
    """``k`` when every ``k``-th layer, and only those, is full attention."""
    full = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]
    if not full:
        return None
    every = full[0] + 1
    return every if full == list(range(every - 1, len(layer_types), every)) else None


def select_full_attention_layers(
    num_layers: int,
    *,
    full_attn_ratio: float = 0.25,
    explicit_layers: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """The layers kept as full attention: evenly spread, always including the last."""
    if num_layers < 1:
        raise ActuatorRefusal(f"convert: model needs >= 1 layer, got {num_layers}.")
    if explicit_layers is not None:
        chosen = tuple(sorted({int(i) for i in explicit_layers}))
        if any(not 0 <= i < num_layers for i in chosen):
            raise ActuatorRefusal(f"convert: --full-attn-layers out of 0..{num_layers - 1}.")
        return chosen
    if not 0.0 <= full_attn_ratio <= 1.0:
        raise ActuatorRefusal(f"convert: --full-attn-ratio not in [0, 1]: {full_attn_ratio}.")
    if full_attn_ratio == 0.0:
        return ()
    count = max(1, min(num_layers, round(num_layers * full_attn_ratio)))
    picked = {
        min(num_layers - 1, max(0, round((i + 1) * num_layers / count) - 1)) for i in range(count)
    }
    if num_layers - 1 not in picked:
        picked.discard(max(picked))
        picked.add(num_layers - 1)
    for layer in range(num_layers - 2, -1, -1):
        if len(picked) < count:
            picked.add(layer)
    return tuple(sorted(picked))


@dataclass
class ConvertConfig:
    """Configuration for one RADLADS dense-to-hybrid conversion run."""

    model: str
    out: Path = field(metadata=_FREE)
    preset: Annotated[one_of(*CHOICES["preset"]), option("How long it trains.")] = "standard"
    distill_data: str | None = None
    chat_data: Annotated[str | None, option("Conversations to learn from.")] = None
    chat_share: float = 0.10
    data: str | None = field(default=None, metadata=_FREE)
    full_attn_ratio: Annotated[Number, option("Share of the layers that keep full attention.")] = (
        0.25
    )
    full_attn_layers: Annotated[
        tuple[Whole, ...] | None, option("The layers that keep it, by number.")
    ] = None
    linear_key_head_mode: str = "kv"
    conv_kernel_size: int = 4
    stage1_tokens: Annotated[_Tokens, option("Tokens of the first stage.")] = _STANDARD[
        "stage1_tokens"
    ]
    stage1_seq_len: int = _STANDARD["stage1_seq_len"]
    stage1_batch: int = _STANDARD["stage1_batch"]
    stage1_lr: float = 1e-3
    stage1_lr_final: float = 1e-5
    stage2_tokens: Annotated[_Tokens, option("Tokens of the second stage.")] = _STANDARD[
        "stage2_tokens"
    ]
    stage2_seq_len: int = _STANDARD["stage2_seq_len"]
    stage2_batch: int = _STANDARD["stage2_batch"]
    stage2_lr: float = 1e-5
    stage2_mixer_lr: float = 1e-4
    stage2_mode: Annotated[
        one_of(*CHOICES["stage2_mode"]), option("What the second stage trains.")
    ] = "full"
    chat_tokens: Annotated[_Tokens, option("Tokens of conversations at the end.")] = _STANDARD[
        "chat_tokens"
    ]
    chat_seq_len: int = _STANDARD["chat_seq_len"]
    chat_batch: int = _STANDARD["chat_batch"]
    chat_lr: float = 2.5e-5
    micro_batch: int = field(default=0, metadata=_FREE)
    optimizer: str = "auto"
    grad_checkpointing: bool = field(default=True, metadata=_FREE)
    kl_chunk_size: int = field(default=256, metadata=_FREE)
    dtype: Annotated[one_of(*CHOICES["dtype"], auto="bf16"), option("Number format.")] = "bf16"
    device: Annotated[Word | None, option("Where it runs.")] = field(default=None, metadata=_FREE)
    seed: int = 42
    checkpoint_minutes: float = field(default=30.0, metadata=_FREE)
    val_blocks: int = 16
    chat_check_prompts: Annotated[Count, option("Held-out conversations for the chat check.")] = (
        field(default=64, metadata=_FREE)
    )
    niah_lengths: tuple[int, ...] = field(default_factory=tuple, metadata=_FREE)
    niah_depths: tuple[float, ...] = field(default=(0.1, 0.5, 0.9), metadata=_FREE)
    niah_max_drop: float = field(default=0.15, metadata=_FREE)
    niah_samples_per_cell: int = field(default=5, metadata=_FREE)

    def validate(self) -> None:
        from actuator.recipes.compat import check, inspect_model_traits

        if not str(self.model or "").strip():
            raise ActuatorRefusal("convert: model must be non-empty.")
        layers = {"full_attn_layers": self.full_attn_layers} if self.full_attn_layers else {}
        model = inspect_model_traits(str(self.model))
        check("convert", model=model, options=layers).raise_if_incompatible()
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ActuatorRefusal(
                    f"convert: invalid {name}={getattr(self, name)!r}; "
                    f"expected one of {list(allowed)}."
                )
        rates = (self.stage1_lr, self.stage1_lr_final, self.stage2_lr, self.stage2_mixer_lr)
        counts = (self.conv_kernel_size, self.val_blocks, self.chat_check_prompts)
        sound = (
            0.0 <= self.chat_share < 1.0,
            0.0 <= self.full_attn_ratio <= 1.0,
            0.0 <= self.niah_max_drop <= 1.0,
            min(*counts, self.niah_samples_per_cell) >= 1,
            self.micro_batch >= 0,
            self.kl_chunk_size >= 16,
            min(*rates, self.chat_lr, self.checkpoint_minutes) > 0,
            *(getattr(self, f"{stage}_tokens") >= 0 for stage in STAGES),
            *(getattr(self, f"{stage}_seq_len") >= 16 for stage in STAGES),
            *(getattr(self, f"{stage}_batch") >= 1 for stage in STAGES),
            all(MIN_PASSKEY_LENGTH <= n <= MAX_PASSKEY_LENGTH for n in self.niah_lengths),
            all(0.0 <= depth <= 1.0 for depth in self.niah_depths),
        )
        if not all(sound):
            raise ActuatorRefusal("convert: invalid numeric ConvertConfig parameter values.")

    def fingerprint(self) -> dict[str, Any]:
        """The settings a checkpoint must have been trained with to be resumed."""
        kept = (spec.name for spec in fields(self) if not spec.metadata.get("free"))
        values = {name: getattr(self, name) for name in kept}
        return {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()}


def plan_conversion(cfg: ConvertConfig) -> dict[str, Any]:
    from actuator.doors.convert._plan import inspect_config_and_plan

    cfg.validate()
    return inspect_config_and_plan(cfg)
