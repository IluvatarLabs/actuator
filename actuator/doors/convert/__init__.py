"""Architecture conversion door: a dense transformer becomes a Gated DeltaNet hybrid (RADLADS).

Stdlib-only at import time so :mod:`actuator.doors.convert_cli` and :mod:`actuator.cli._main`
keep the base install's import purity. ``torch``, ``transformers``, ``datasets`` and the optional
``flash-linear-attention`` are imported inside :mod:`actuator.doors.convert.radlads`,
:mod:`~actuator.doors.convert.data`, :mod:`~actuator.doors.convert.kernels`,
:mod:`~actuator.doors.convert.chat_check` and :mod:`~actuator.doors.convert.niah`.

The recipe is copied from published conversions, never invented:

- the stages, learning rates, batch sizes and token budgets of RADLADS (arXiv 2505.03005v4,
  Table 2; its released ``configs/distill1.yaml`` and, for step 2a, ``configs/distill2.yaml`` as
  it stood at commit ``85e55b1``);
- the 10% chat and reasoning share of the corpus (RADLADS section 6);
- the optional closing completion-only KL stage on chat answers with the kept attention and the
  input embeddings frozen (GenDistill, arXiv 2603.26556v3, Table 8 Stage 3b and Appendix D),
  in the ``thorough`` preset.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "CONVERT_BLOCK_SPEC",
    "DEFAULT_CHAT_DATA",
    "DEFAULT_WEB_DATA",
    "MAX_PASSKEY_LENGTH",
    "PRESETS",
    "ConvertConfig",
    "convert_model",
    "fixed_interval",
    "parse_tokens",
    "passkey_lengths",
    "plan_conversion",
    "read_checkpoint_state",
    "select_full_attention_layers",
]

DEFAULT_WEB_DATA = "hf:mlfoundations/dclm-baseline-1.0-parquet"
"""General web text, streamed: DCLM, the corpus RADLADS used for every step (section 5; its
``configs/distill1.yaml:10`` reads ``data/dclm-10B``). The parquet copy streams with stock
``datasets``; the ``.jsonl.zst`` original needs ``zstandard``."""

DEFAULT_CHAT_DATA = "hf:a-m-team/AM-Qwen3-Distilled"
"""Chat and reasoning conversations, streamed and rendered through the source model's own chat
template: Qwen3-written replies with their reasoning, the instruction set GenDistill found best
"by a wide margin" (arXiv 2603.26556, section 5.2, Table 3) and trained its Stage 3b on (Table 8).
RADLADS mixed reasoning traces in at 10% to stop looping in reasoning (section 6: "a mixture of
90% DCLM and 10% OpenThoughts")."""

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
    # Fixed-interval layouts export to MLX via qwen3_5 staging; custom non-interval layouts are
    # refused by export_mlx because mlx-lm hardcodes full_attention_interval.
    "compatible_after": ("sft", "lora", "dpo", "export_gguf", "export_vllm", "export_mlx"),
    "refused_after": ("train_mlx",),
    "verdict_gates": ("chat_behaviour", "long_context_niah", "paired_verdict"),
    "refusal_message": (
        "Architecture conversion requires an unquantized dense Hugging Face transformer "
        "(BF16/FP16/FP32). Run merge or abliterate before convert; run task LoRA/SFT, "
        "quantization or export (GGUF, vLLM, TorchAO, or Apple Silicon MLX for fixed-interval "
        "layouts) after it. Custom non-interval full-attention layouts cannot export to --mlx, "
        "and Mac MLX training refuses converted models."
    ),
}

PRESETS: dict[str, dict[str, Any]] = {
    # RADLADS steps 1 and 2a, exactly. Step 2a is "an optional replacement for steps 2 and 3"
    # (arXiv 2505.03005v4, section 4.4) at the same 700M tokens in all as steps 1 + 2 + 3 (Table 3:
    # 100M + 500M + 100M), and the only path with a reported passkey result (Table 10 footnote:
    # "distilled using only steps 1 and 2a"; passkey to 8k tokens for the converted Qwen2.5-7B).
    # A step-2 model at 512 tokens "suffers from lack of context usage" until step 3 or 2a
    # (section 4.3). RADLADS has no chat stage; its chat comes from the instruct teacher and the
    # 10% reasoning share (section 6).
    "standard": {
        "stage1_tokens": 100_000_000,  # Table 2 step 1; distill1.yaml:11 my_exit_tokens
        "stage1_seq_len": 512,  # Table 2 step 1; distill1.yaml:2 ctx_len
        "stage1_batch": 32,  # Table 2 step 1; distill1.yaml:48,51 (8 devices x micro_bsz 4)
        "stage2_tokens": 600_000_000,  # Table 2 step 2a; distill2.yaml at 85e55b1
        "stage2_seq_len": 4096,  # Table 2 step 2a
        "stage2_batch": 32,  # Table 2 step 2a
        "chat_tokens": 0,  # no chat stage in RADLADS
        "chat_seq_len": 4096,  # GenDistill Table 8 Stage 3b, should --chat-tokens add one
        "chat_batch": 64,  # GenDistill Table 8 Stage 3b effective batch (2 x 16 accumulation)
    },
    # The same, then GenDistill's Stage 3b exactly (arXiv 2603.26556v3, Table 8: AM-Qwen3-Distilled,
    # completion-only, 500M tokens at 4,096, effective batch 64, forward KL, attention frozen).
    "thorough": {
        "stage1_tokens": 100_000_000,
        "stage1_seq_len": 512,
        "stage1_batch": 32,
        "stage2_tokens": 600_000_000,
        "stage2_seq_len": 4096,
        "stage2_batch": 32,
        "chat_tokens": 500_000_000,  # GenDistill Table 8, Stage 3b tokens
        "chat_seq_len": 4096,  # GenDistill Table 8, Stage 3b sequence length
        "chat_batch": 64,  # GenDistill Table 8, Stage 3b effective batch size
    },
}

_TOKENS_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([kKmMbB]?)\s*$")

MAX_PASSKEY_LENGTH = 32_768
"""The longest context the passkey test measures, however long a model's declared context."""


def passkey_lengths(declared_context: int | None) -> tuple[int, ...]:
    """The passkey test's default lengths: every doubling from 2,048 up to the source model's own
    declared context, at most :data:`MAX_PASSKEY_LENGTH` (2,048 to 32,768 for a model that declares
    32,768 tokens; 2,048 and 4,096 for one that declares 4,096)."""
    top = min(MAX_PASSKEY_LENGTH, int(declared_context or MAX_PASSKEY_LENGTH))
    return tuple(n for n in (2048 << i for i in range(5)) if n <= top)


def read_checkpoint_state(folder: Path) -> dict[str, Any] | None:
    """The state a checkpoint folder holds, or ``None`` where it is not whole: ``state.json`` (the
    file a save writes last) must read, and every file it names must be there. A state written
    before files were named names the weights only."""
    try:
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    names = state.get("files")
    names = names if isinstance(names, list) and names else ["student.pt"]
    if any(not (folder / str(name)).is_file() for name in names):
        return None
    return state


def parse_tokens(raw: str | int, flag: str) -> int:
    """``100M``, ``8.2M``, ``50k``, ``1.5B`` or a plain integer, as a whole token count."""
    if isinstance(raw, bool):
        raise ActuatorRefusal(
            f"{flag}: expected a token count like 100M, 8.2M or 50000, got {raw!r}."
        )
    if isinstance(raw, int):
        return raw
    match = _TOKENS_RE.match(str(raw))
    if not match:
        raise ActuatorRefusal(
            f"{flag}: expected a token count like 100M, 8.2M or 50000, got {raw!r}."
        )
    scale = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[match.group(2).lower()]
    return int(round(float(match.group(1)) * scale))


def fixed_interval(layer_types: list[str] | tuple[str, ...]) -> int | None:
    """The interval ``k`` for which a layer is full attention exactly when ``(index + 1) % k == 0``
    (the rule mlx-lm 0.32.2 applies, ``models/qwen3_5.py:212``, and transformers' default when a
    config names no ``layer_types``, ``configuration_qwen3_5.py:113-117``), or ``None`` when the
    layout follows no such interval."""
    n = len(layer_types)
    full = [i for i, kind in enumerate(layer_types) if kind == "full_attention"]
    if not full:
        return None
    k = full[0] + 1
    expected = [i for i in range(n) if (i + 1) % k == 0]
    return k if expected == full else None


def select_full_attention_layers(
    num_layers: int,
    *,
    full_attn_ratio: float = 0.25,
    explicit_layers: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Which decoder layers keep full softmax attention: ``explicit_layers`` as given, else
    ``full_attn_ratio`` of them spaced evenly, ending at the final layer (a 28-layer 25% hybrid
    keeps ``[3, 7, 11, 15, 19, 23, 27]``, Qwen3.5's own 3:1 cadence and the layout mlx-lm and
    transformers assume when a config names none). Jet-Nemotron (arXiv 2508.15884v3, section 2.2)
    finds better placements by a search per base model and task; such a result goes in through
    ``explicit_layers`` (``--full-attn-layers``)."""
    if num_layers < 1:
        raise ActuatorRefusal(f"convert: model must have >= 1 decoder layer, got {num_layers}.")

    if explicit_layers is not None:
        unique = tuple(sorted({int(idx) for idx in explicit_layers}))
        bad = [idx for idx in unique if idx < 0 or idx >= num_layers]
        if bad:
            raise ActuatorRefusal(
                f"convert: --full-attn-layers contains out-of-range indices {bad} "
                f"for a {num_layers}-layer model (valid: 0..{num_layers - 1})."
            )
        return unique

    if not (0.0 <= full_attn_ratio <= 1.0):
        raise ActuatorRefusal(
            f"convert: --full-attn-ratio must be in [0.0, 1.0], got {full_attn_ratio}."
        )
    if full_attn_ratio == 0.0:
        return ()
    count = max(1, min(num_layers, int(round(num_layers * full_attn_ratio))))
    if count == num_layers:
        return tuple(range(num_layers))
    if count == 1:
        return (num_layers - 1,)

    step = num_layers / count
    picked = sorted(
        {min(num_layers - 1, max(0, int(round((i + 1) * step)) - 1)) for i in range(count)}
    )
    if (num_layers - 1) not in picked:
        picked[-1] = num_layers - 1
    cand = num_layers - 2
    while len(picked) < count and cand >= 0:
        if cand not in picked:
            picked.append(cand)
        cand -= 1
    return tuple(sorted(picked))


@dataclass
class ConvertConfig:
    """One conversion: the source, the layout, the stages (tokens, length, batch, learning
    rates), the data, and the gates. Token counts, lengths and batches default to
    :data:`PRESETS` ``"standard"``; every learning rate's source is beside it."""

    model: str
    out: Path
    preset: str = "standard"
    distill_data: str | None = None
    chat_data: str | None = None
    chat_share: float = 0.10  # RADLADS section 6: "90% DCLM and 10% OpenThoughts"
    data: str | None = None
    full_attn_ratio: float = 0.25
    full_attn_layers: tuple[int, ...] | None = None
    linear_key_head_mode: str = "kv"
    conv_kernel_size: int = 4  # Qwen3.5's linear_conv_kernel_dim; fla GatedDeltaNet conv_size
    stage1_tokens: int = PRESETS["standard"]["stage1_tokens"]
    stage1_seq_len: int = PRESETS["standard"]["stage1_seq_len"]
    stage1_batch: int = PRESETS["standard"]["stage1_batch"]
    stage1_lr: float = 1e-3  # RADLADS Table 2 step 1; distill1.yaml:40 lr_init
    stage1_lr_final: float = 1e-5  # RADLADS Table 2 step 1 (cosine); distill1.yaml:41 lr_final
    stage2_tokens: int = PRESETS["standard"]["stage2_tokens"]
    stage2_seq_len: int = PRESETS["standard"]["stage2_seq_len"]
    stage2_batch: int = PRESETS["standard"]["stage2_batch"]
    # RADLADS Table 2 step 2a: the rest flat at 1e-5 (section 4.4: "1e-5 or 7e-6"; the released
    # step-2a config, distill2.yaml:21-22 at 85e55b1, uses 7e-6); the new layers at 1e-4, annealed
    # to it between 83.3% and 87.5% of the stage (Table 2 note a; that config's lines 18-19, 23-24)
    stage2_lr: float = 1e-5
    stage2_mixer_lr: float = 1e-4
    stage2_mode: str = "full"
    chat_tokens: int = PRESETS["standard"]["chat_tokens"]
    chat_seq_len: int = PRESETS["standard"]["chat_seq_len"]
    chat_batch: int = PRESETS["standard"]["chat_batch"]
    chat_lr: float = 2.5e-5  # GenDistill Table 8, Stage 3b learning rate
    micro_batch: int = 0  # 0: per stage, the most sequences per pass that fit (radlads._micro)
    optimizer: str = "auto"
    grad_checkpointing: bool = True
    kl_chunk_size: int = 256
    dtype: str = "bf16"
    device: str | None = None
    seed: int = 42
    checkpoint_minutes: float = 30.0
    val_blocks: int = 16
    chat_check_prompts: int = 64
    niah_lengths: tuple[int, ...] = field(default_factory=tuple)  # empty: passkey_lengths()
    niah_depths: tuple[float, ...] = field(default_factory=lambda: (0.1, 0.5, 0.9))
    niah_max_drop: float = 0.15
    niah_samples_per_cell: int = 5  # needles in each (length, depth) cell, each at its own depth

    def validate(self) -> None:
        """Fail fast on invalid settings before anything is downloaded."""
        if not self.model or not str(self.model).strip():
            raise ActuatorRefusal("convert: model identifier or directory is required.")
        if self.preset not in PRESETS:
            raise ActuatorRefusal(
                f"convert: unknown preset {self.preset!r}; expected one of {sorted(PRESETS)}."
            )
        choices = {
            "linear_key_head_mode": ("kv", "full"),
            "stage2_mode": ("full", "linear_only"),
            "optimizer": ("auto", "adamw", "adamw8bit"),
            "dtype": ("bf16", "fp16", "fp32"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ActuatorRefusal(
                    f"convert: {name} must be one of {allowed}, got {getattr(self, name)!r}."
                )
        if self.conv_kernel_size < 1:
            raise ActuatorRefusal(
                f"convert: conv_kernel_size must be >= 1, got {self.conv_kernel_size}."
            )
        for stage in ("stage1", "stage2", "chat"):
            tokens = getattr(self, f"{stage}_tokens")
            seq_len = getattr(self, f"{stage}_seq_len")
            batch = getattr(self, f"{stage}_batch")
            if tokens < 0:
                raise ActuatorRefusal(f"convert: {stage}_tokens must be >= 0, got {tokens}.")
            if seq_len < 16:
                raise ActuatorRefusal(f"convert: {stage}_seq_len must be >= 16, got {seq_len}.")
            if batch < 1:
                raise ActuatorRefusal(f"convert: {stage}_batch must be >= 1, got {batch}.")
        for name in ("stage1_lr", "stage1_lr_final", "stage2_lr", "stage2_mixer_lr", "chat_lr"):
            if getattr(self, name) <= 0.0:
                raise ActuatorRefusal(f"convert: {name} must be > 0, got {getattr(self, name)}.")
        if self.micro_batch < 0:
            raise ActuatorRefusal(
                f"convert: micro_batch must be >= 0 (0 chooses it), got {self.micro_batch}."
            )
        if not (0.0 <= self.chat_share < 1.0):
            raise ActuatorRefusal(
                f"convert: chat_share must be in [0.0, 1.0), got {self.chat_share}."
            )
        if self.kl_chunk_size < 16:
            raise ActuatorRefusal(
                f"convert: kl_chunk_size must be >= 16, got {self.kl_chunk_size}."
            )
        if self.checkpoint_minutes <= 0:
            raise ActuatorRefusal(
                f"convert: checkpoint_minutes must be > 0, got {self.checkpoint_minutes}."
            )
        if self.val_blocks < 1 or self.chat_check_prompts < 1:
            raise ActuatorRefusal("convert: val_blocks and chat_check_prompts must be >= 1.")
        for length in self.niah_lengths:
            if length < 32:
                raise ActuatorRefusal(f"convert: niah_lengths entries must be >= 32, got {length}.")
            if length > MAX_PASSKEY_LENGTH:
                raise ActuatorRefusal(
                    f"convert: niah_lengths entries must be <= {MAX_PASSKEY_LENGTH}, got {length}."
                )
        if self.niah_samples_per_cell < 1:
            raise ActuatorRefusal(
                f"convert: niah_samples_per_cell must be >= 1, got {self.niah_samples_per_cell}."
            )
        for depth in self.niah_depths:
            if not (0.0 <= depth <= 1.0):
                raise ActuatorRefusal(
                    f"convert: niah_depths entries must be in [0.0, 1.0], got {depth}."
                )
        if not (0.0 <= self.niah_max_drop <= 1.0):
            raise ActuatorRefusal(
                f"convert: niah_max_drop must be in [0.0, 1.0], got {self.niah_max_drop}."
            )
        if not (0.0 <= self.full_attn_ratio <= 1.0):
            raise ActuatorRefusal(
                f"convert: full_attn_ratio must be in [0.0, 1.0], got {self.full_attn_ratio}."
            )

    def fingerprint(self) -> dict[str, Any]:
        """The settings a resumed run must share with the run it continues: everything that
        decides the weights (source, layout, stages, data, seed). Gates, the checkpoint
        cadence, and how a step is computed (sequences per pass, gradient checkpointing, the KL
        head's chunk: the same sums in another order) may change between runs, so a run stopped
        by running out of memory continues with less, and a saved model is checked again under
        other gate settings."""
        free = {
            "out",
            "data",
            "device",
            "checkpoint_minutes",
            "micro_batch",
            "grad_checkpointing",
            "kl_chunk_size",
            "chat_check_prompts",
            "niah_lengths",
            "niah_depths",
            "niah_max_drop",
            "niah_samples_per_cell",
        }
        return {
            f.name: (list(v) if isinstance(v := getattr(self, f.name), tuple) else v)
            for f in fields(self)
            if f.name not in free
        }


def plan_conversion(cfg: ConvertConfig) -> dict[str, Any]:
    """Read the source's ``config.json`` only (no weights) and return the conversion plan:
    layout, stages, data, and the memory estimate against this machine."""
    cfg.validate()
    from actuator.doors.convert.radlads import inspect_config_and_plan

    return inspect_config_and_plan(cfg)


def convert_model(cfg: ConvertConfig) -> dict[str, Any]:
    """Run (or resume) the conversion and save a native ``Qwen3_5ForCausalLM`` at
    ``cfg.out/model``."""
    cfg.validate()
    from actuator.doors.convert.radlads import run_radlads_conversion

    return run_radlads_conversion(cfg)
