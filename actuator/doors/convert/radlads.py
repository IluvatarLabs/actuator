"""RADLADS dense-to-hybrid conversion emitting a native ``Qwen3_5ForCausalLM``.

A dense Hugging Face causal transformer (Qwen3, Qwen2, Llama, Mistral) becomes a
``model_type: "qwen3_5_text"`` model of Gated DeltaNet layers and the full-attention layers it
keeps, loadable by stock transformers, vLLM and llama.cpp with no remote code.

* **Setup (weights transfer).** Embeddings, MLPs and norms are copied (Qwen3.5's norms compute
  ``x * (1 + w)``, so ``w = w_src - 1``). A kept attention layer is exact: Qwen3.5's gated query
  projection gets the source's query in its first half and zeros in the gate half, so the gate is
  ``sigmoid(0) = 0.5``, undone by doubling ``o_proj``. A converted layer takes the source's
  Q/K/V/O into ``in_proj_qkv`` and ``out_proj`` (RADLADS section 4.1: "When equivalent parameters
  are available ... we initialize them to the teacher weights") with an identity causal
  convolution; parameters with no teacher equivalent take their standard pretraining
  initialisation (the same section), fla's reference Gated DeltaNet layer's for the decay
  (``A_log``, ``dt_bias``; ``fla/layers/gated_deltanet.py:151-168`` at fla 0.4.2, ``:154-166`` at
  0.6.1; the same values in Jet-Nemotron's ``jet_block.py:118-135``), not transformers'
  ``dt_bias = 1``, which leaves the layer with almost no memory.
* **Stage 1, attention-output alignment** (RADLADS step 1): only the new layers train, each
  matching its teacher attention output under an L2 loss on the teacher's own inputs.
* **Stage 2, logit distillation** (RADLADS step 2a): the model distils the teacher's next-token
  distribution by forward KL at 4,096 tokens, the new layers at a higher learning rate annealed
  late, the rest at a flat low one; the kept attention layers (and a tied embedding) stay frozen
  (:func:`_stage_scope`).
* **Stage 3, chat answers** (GenDistill Stage 3b; only where ``--preset thorough`` or
  ``--chat-tokens`` asks for it): completion-only forward KL on conversations rendered through
  the model's own template, kept attention and input embeddings frozen.

Training keeps float32 master weights for every trainable parameter and computes in bfloat16
under autocast ("Stuck on A" section 7: with bf16 parameters and moments "a norm weight
initialized at 1.0 remains exactly 1.0 after 1,000 steps ... Stages 2/3 use FP32 master weights
and moments"; GenDistill trains in "bf16 mixed precision". RADLADS casts its model to bfloat16,
``src/lit.py:116-120``, and gets float32 masters only where it runs DeepSpeed ZeRO, as its step-1
config does). Frozen parameters stay in bfloat16.
The run checkpoints its weights, optimiser and data position at every stage boundary and every
``checkpoint_minutes``; running the same command again continues from there.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from actuator.doors.convert import (
    CONVERT_BLOCK_SPEC,
    DEFAULT_CHAT_DATA,
    DEFAULT_WEB_DATA,
    ConvertConfig,
    fixed_interval,
    passkey_lengths,
    read_checkpoint_state,
    select_full_attention_layers,
)
from actuator.errors import ActuatorRefusal

_HYBRID_MODEL_TYPE_TOKENS = (
    "qwen3_5",
    "qwen3_next",
    "mamba",
    "rwkv",
    "jamba",
    "zamba",
    "bamba",
    "nemotron_h",
    "hybrid",
    "falcon_h1",
    "lfm2",
    "granitemoehybrid",
)
_UNSUPPORTED_LAYER_ATTRS = ("linear_attn", "mamba", "ssm", "delta_net", "conv1d", "rwkv")
_SUPPORTED_HIDDEN_ACTS = frozenset({"silu", "swiglu"})
_GIB = 1024**3
STAGES = ("stage1", "stage2", "chat")
_STAGE_WORDS = {
    "stage1": "align the new layers",
    "stage2": "distil the whole model",
    "chat": "distil chat answers",
}
WARMUP_STEPS = 50  # RADLADS distill1.yaml:42 and distill2.yaml:25 warmup_steps
ADAM_BETAS = (0.9, 0.95)  # RADLADS Table 2, distill1.yaml:43-44; GenDistill Appendix D
ADAM_EPS = 1e-8  # RADLADS Table 2; distill1.yaml:45
# RADLADS configs.py:132 gradient_clip_val, passed at train.py:212; GenDistill Appendix D 1.0
CLIP_NORM = 1.0
# GenDistill Appendix D: "weight decay 0.1" in every stage. Its grouping is unpublished (no
# training code); applied to every trainable parameter, as "Stuck on A"'s released
# scripts/kd_e2e.py:403-405 does, A_log and dt_bias included.
CHAT_WEIGHT_DECAY = 0.1
RADLADS_WEIGHT_DECAY = 0.0  # RADLADS distill1.yaml:46, distill2.yaml:29 weight_decay: 0
# RADLADS Table 2 note a: step 2a's attention rate decays "between 83.3% and 87.5% of the tokens
# trained"; distill2.yaml:18-19 at commit 85e55b1 (lr_wait, lr_endpoint), progress after warmup
# (src/lit.py:683-685).
STAGE2_MIXER_WAIT, STAGE2_MIXER_END = 0.833, 0.875
NONFINITE_STEPS = 3
"""Steps in a row with a non-finite loss or gradient that end a stage. A numerical fault on one
batch is dropped; one that repeats is the run's to stop on."""


class Stopped(Exception):
    """The run was asked to stop (Ctrl-C or SIGTERM) and saved a checkpoint first."""

    def __init__(self, signum: int, where: str) -> None:
        super().__init__(where)
        self.signum, self.where = signum, where


# --------------------------------------------------------------------------------- source


def _resolve_device(device: str | None) -> torch.device:
    if device:
        try:
            resolved = torch.device(device)
        except (RuntimeError, ValueError):
            raise ActuatorRefusal(
                f"convert: --device {device!r} is not a device this PyTorch knows (cuda, cuda:0, "
                f"mps, cpu). Nothing was run."
            ) from None
        if resolved.type == "cuda":
            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            index = 0 if resolved.index is None else resolved.index
            if index >= count:
                have = (
                    "cannot use a CUDA GPU here (no NVIDIA driver, or this PyTorch was not built "
                    "with CUDA)"
                    if count == 0
                    else f"sees {count} CUDA GPU(s) here (cuda:0 to cuda:{count - 1})"
                )
                raise ActuatorRefusal(
                    f"convert: --device {device!r} names a CUDA GPU this computer does not have: "
                    f"this PyTorch {have}. Nothing was run."
                )
        return resolved
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "fp32" or device.type == "cpu":
        return torch.float32
    if dtype_name == "fp16":
        return torch.float16
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def _extract_rope_parameters(cfg: Any) -> dict[str, Any]:
    """The source's RoPE (with its scaling: Llama 3.1, YaRN), rotating every dimension."""
    rope_params = getattr(cfg, "rope_parameters", None)
    rope_scaling = getattr(cfg, "rope_scaling", None)
    out: dict[str, Any] = {}
    if isinstance(rope_params, dict):
        out.update(copy.deepcopy(rope_params))
    elif isinstance(rope_scaling, dict):
        out.update(copy.deepcopy(rope_scaling))
    if "rope_type" not in out:
        out["rope_type"] = out.pop("type") if "type" in out else "default"
    theta = out.get("rope_theta", getattr(cfg, "rope_theta", None))
    out["rope_theta"] = float(theta) if theta is not None else 10000.0
    prf = out.get("partial_rotary_factor", getattr(cfg, "partial_rotary_factor", None))
    out["partial_rotary_factor"] = float(prf) if prf is not None else 1.0
    return out


def _validate_source_config(cfg: Any, model_ref: str) -> dict[str, Any]:
    """The source's geometry, refused for anything the conversion cannot take."""
    text_cfg = getattr(cfg, "text_config", None) or cfg
    model_type = str(getattr(text_cfg, "model_type", "") or "").lower()
    if (
        getattr(cfg, "quantization_config", None) is not None
        or getattr(text_cfg, "quantization_config", None) is not None
    ):
        raise ActuatorRefusal(
            f"convert: {model_ref} is pre-quantized (quantization_config present). Conversion "
            f"needs unquantized BF16/FP16/FP32 weights; convert first, then quantize or export."
        )
    if any(tok in model_type for tok in _HYBRID_MODEL_TYPE_TOKENS):
        raise ActuatorRefusal(
            f"convert: {model_ref} already uses a hybrid/SSM architecture (model_type="
            f"{model_type!r}). Conversion applies to dense softmax transformers only."
        )
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types and any(str(lt) not in ("full_attention",) for lt in layer_types):
        raise ActuatorRefusal(
            f"convert: {model_ref} already declares non-full-attention layers "
            f"({sorted(set(map(str, layer_types)))}). Conversion applies to dense softmax "
            f"transformers only."
        )
    if getattr(text_cfg, "num_local_experts", None) or getattr(text_cfg, "num_experts", None):
        raise ActuatorRefusal(
            f"convert: {model_ref} is a Mixture-of-Experts model; conversion supports dense MLP "
            f"transformers."
        )
    hidden_act = str(getattr(text_cfg, "hidden_act", "silu") or "silu").lower()
    if hidden_act not in _SUPPORTED_HIDDEN_ACTS:
        raise ActuatorRefusal(
            f"convert: {model_ref} uses hidden_act={hidden_act!r}; Qwen3_5ForCausalLM needs "
            f"SwiGLU/SiLU MLP layers."
        )
    required = (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
    )
    missing = [k for k in required if getattr(text_cfg, k, None) is None]
    if missing:
        raise ActuatorRefusal(f"convert: {model_ref} config is missing {missing}.")
    hidden_size = int(text_cfg.hidden_size)
    num_heads = int(text_cfg.num_attention_heads)
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", None) or num_heads)
    head_dim = int(getattr(text_cfg, "head_dim", None) or (hidden_size // num_heads))
    if num_heads % num_kv_heads != 0:
        raise ActuatorRefusal(
            f"convert: num_attention_heads ({num_heads}) must be divisible by "
            f"num_key_value_heads ({num_kv_heads})."
        )
    # Qwen2/Qwen2.5 hard-code q/k/v biases without setting config.attention_bias.
    attention_bias = bool(getattr(text_cfg, "attention_bias", False)) or model_type in (
        "qwen2",
        "qwen2_5",
    )
    return {
        "model_type": model_type,
        "vocab_size": int(text_cfg.vocab_size),
        "hidden_size": hidden_size,
        "intermediate_size": int(text_cfg.intermediate_size),
        "num_hidden_layers": int(text_cfg.num_hidden_layers),
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": int(
            getattr(text_cfg, "max_position_embeddings", 32768) or 32768
        ),
        "rms_norm_eps": float(getattr(text_cfg, "rms_norm_eps", 1e-6) or 1e-6),
        "tie_word_embeddings": bool(
            getattr(cfg, "tie_word_embeddings", False)
            or getattr(text_cfg, "tie_word_embeddings", False)
        ),
        "attention_bias": attention_bias,
        "has_qk_norm": model_type.startswith("qwen3"),
        "rope_parameters": _extract_rope_parameters(text_cfg),
        "bos_token_id": getattr(text_cfg, "bos_token_id", None),
        "eos_token_id": getattr(text_cfg, "eos_token_id", None),
        "pad_token_id": getattr(text_cfg, "pad_token_id", None),
    }


def _build_target_qwen35_config(
    geom: dict[str, Any], cfg: ConvertConfig
) -> tuple[Any, tuple[int, ...], list[str]]:
    """The native ``Qwen3_5TextConfig`` for the source's geometry and the chosen layout."""
    try:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    except ImportError as exc:
        raise ActuatorRefusal(
            f"convert: Qwen3_5ForCausalLM needs transformers>=5.15. Import failed: {exc}"
        ) from exc
    num_layers = geom["num_hidden_layers"]
    full_layers = select_full_attention_layers(
        num_layers,
        full_attn_ratio=cfg.full_attn_ratio,
        explicit_layers=cfg.full_attn_layers,
    )
    full_set = set(full_layers)
    layer_types = [
        "full_attention" if i in full_set else "linear_attention" for i in range(num_layers)
    ]
    rope = copy.deepcopy(geom["rope_parameters"])
    extra: dict[str, Any] = {
        # Qwen3_5TextConfig sets a top-level partial_rotary_factor of 0.25 unless given one
        # (configuration_qwen3_5.py:111), beside rope_parameters' own; keep the two equal.
        "partial_rotary_factor": rope["partial_rotary_factor"],
    }
    interval = fixed_interval(layer_types)
    if interval is not None:
        # Runtimes that place layers by interval (mlx-lm, llama.cpp's metadata) read this.
        extra["full_attention_interval"] = interval
    dst_cfg = Qwen3_5TextConfig(
        vocab_size=geom["vocab_size"],
        hidden_size=geom["hidden_size"],
        intermediate_size=geom["intermediate_size"],
        num_hidden_layers=num_layers,
        num_attention_heads=geom["num_attention_heads"],
        num_key_value_heads=geom["num_key_value_heads"],
        head_dim=geom["head_dim"],
        hidden_act="silu",
        max_position_embeddings=geom["max_position_embeddings"],
        rms_norm_eps=geom["rms_norm_eps"],
        tie_word_embeddings=geom["tie_word_embeddings"],
        attention_bias=geom["attention_bias"],
        rope_parameters=rope,
        layer_types=layer_types,
        linear_conv_kernel_dim=cfg.conv_kernel_size,
        linear_key_head_dim=geom["head_dim"],
        linear_value_head_dim=geom["head_dim"],
        linear_num_key_heads=(
            geom["num_key_value_heads"]
            if cfg.linear_key_head_mode == "kv"
            else geom["num_attention_heads"]
        ),
        linear_num_value_heads=geom["num_attention_heads"],
        bos_token_id=geom["bos_token_id"],
        eos_token_id=geom["eos_token_id"],
        pad_token_id=geom["pad_token_id"],
        **extra,
    )
    return dst_cfg, full_layers, layer_types


# ------------------------------------------------------------------------------ memory fit


def _param_counts(geom: dict[str, Any], dst_cfg: Any, layer_types: list[str]) -> dict[str, int]:
    """Parameter counts by part, from the configs alone (no weights)."""
    h, i, v = geom["hidden_size"], geom["intermediate_size"], geom["vocab_size"]
    nh, nkv, hd = geom["num_attention_heads"], geom["num_key_value_heads"], geom["head_dim"]
    nk, nv = int(dst_cfg.linear_num_key_heads), int(dst_cfg.linear_num_value_heads)
    conv_dim = 2 * nk * hd + nv * hd
    mlp = 3 * h * i + 2 * h
    teacher_attn = h * nh * hd + 2 * h * nkv * hd + nh * hd * h
    kept_attn = h * 2 * nh * hd + 2 * h * nkv * hd + nh * hd * h + 2 * hd
    linear = (
        h * conv_dim
        + h * nv * hd
        + 2 * h * nv
        + nv * hd * h
        + conv_dim * int(dst_cfg.linear_conv_kernel_dim)
        + 2 * nv
        + hd
    )
    n_full = sum(1 for t in layer_types if t == "full_attention")
    n_lin = len(layer_types) - n_full
    embed = v * h
    head = 0 if geom["tie_word_embeddings"] else v * h
    return {
        "teacher": embed + head + len(layer_types) * (teacher_attn + mlp) + h,
        "embed": embed,
        "head": head,
        "mlp_norms": len(layer_types) * mlp + h,
        "norms": (2 * len(layer_types) + 1) * h,
        "kept_attn": n_full * kept_attn,
        "linear": n_lin * linear,
        "student": embed + head + len(layer_types) * mlp + h + n_full * kept_attn + n_lin * linear,
    }


def _trainable_counts(
    counts: dict[str, int], cfg: ConvertConfig, tied: bool, kept_exact: bool = True
) -> dict[str, int]:
    """Trainable parameters per stage, by the scopes :func:`_stage_scope` sets."""
    emb = counts["embed"]
    full = counts["student"] - counts["kept_attn"] - (emb if tied else 0)
    if not kept_exact:  # kept attention layers that are not exact copies train (see _stage_scope)
        full += counts["kept_attn"]
    stage2 = full if cfg.stage2_mode == "full" else counts["linear"] + counts["norms"]
    chat = counts["student"] - counts["kept_attn"] - emb
    if not kept_exact:
        chat += counts["kept_attn"]
    return {"stage1": counts["linear"], "stage2": stage2, "chat": chat}


def estimate_memory(
    geom: dict[str, Any],
    dst_cfg: Any,
    layer_types: list[str],
    cfg: ConvertConfig,
    *,
    optimizer: str,
    micro: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Peak memory each stage allocates on the device, in GiB, from the configs alone: frozen
    bfloat16 weights (the teacher and the student's frozen part), float32 master weights and
    gradients for the trainable part, the optimiser's two moments (8 bytes a parameter for
    AdamW, 2 for 8-bit AdamW), and activations at the stage's length times its sequences per
    pass (``micro``, one where not given) with gradient checkpointing, and, where a step takes
    several passes, autocast's 16-bit copy of the trainable weights. Stage 1 keeps only the new
    layers of the student on the device."""
    counts = _param_counts(geom, dst_cfg, layer_types)
    tied = geom["tie_word_embeddings"]
    trainable = _trainable_counts(counts, cfg, tied, geom.get("has_qk_norm", True))
    opt_bytes = 8 if optimizer == "adamw" else 2
    h, i, v = geom["hidden_size"], geom["intermediate_size"], geom["vocab_size"]
    nh, hd = geom["num_attention_heads"], geom["head_dim"]
    nk, nv = int(dst_cfg.linear_num_key_heads), int(dst_cfg.linear_num_value_heads)
    widest = max(3 * i, 3 * (2 * nk * hd + nv * hd) + 2 * nh * hd)
    n_layers = len(layer_types)
    out: dict[str, Any] = {
        "optimizer": optimizer,
        "params": counts,
        "trainable": trainable,
        "stages": {},
    }
    teacher = counts["teacher"] * 2
    for stage in STAGES:
        tokens = getattr(cfg, f"{stage}_tokens")
        if tokens <= 0 or counts["linear"] == 0:  # no layer converted: no stage runs
            continue
        per_pass = (micro or {}).get(stage, 1)
        t = getattr(cfg, f"{stage}_seq_len") * per_pass
        train = trainable[stage]
        if stage == "stage1":
            frozen_on_device = 0
            acts = t * widest * 2 * 3 + t * h * 4 * 4 + t * nv * hd * 4 * 4
        else:
            frozen_on_device = counts["student"] - train
            ckpt = (n_layers if cfg.grad_checkpointing else 4 * n_layers) * t * h * 4
            layer = t * widest * 2 * 4
            kl = cfg.kl_chunk_size * v * 4 * 6 + 2 * t * h * 4
            acts = ckpt + layer + kl + t * 3 * i * 2
        weights = train * (4 + 4 + opt_bytes) + frozen_on_device * 2
        if stage != "stage1" and cfg.dtype != "fp32" and per_pass < getattr(cfg, f"{stage}_batch"):
            # autocast's 16-bit copy of every trainable weight, held through a forward pass while
            # the earlier passes' gradients are kept (measured: Qwen3-1.7B's stage 2 at one
            # sequence a pass peaked 1.07 GiB above the estimate without it)
            weights += train * 2
        peak = teacher + weights + acts
        out["stages"][stage] = {
            "micro_batch": per_pass,
            "trainable_params": train,
            "teacher_gib": round(teacher / _GIB, 2),
            "weights_gib": round(weights / _GIB, 2),
            "activations_gib": round(acts / _GIB, 2),
            "peak_gib": round(peak / _GIB, 2),
        }
    out["peak_gib"] = max((s["peak_gib"] for s in out["stages"].values()), default=0.0)
    return out


def _free_gib(device: torch.device) -> float | None:
    """The memory a run on ``device`` may fill, in GiB: a CUDA GPU's free memory; on an Apple
    Silicon Mac, Metal's recommended working set less what this process holds there (the room
    ``recipes/hardware.mac_room`` judges a training plan against, past which the Mac pages memory
    out); on the processor, this computer's memory (``recipes/hardware.host_memory``)."""
    if device.type == "cuda":
        free, _total = torch.cuda.mem_get_info(device)
        return free / _GIB
    if device.type == "mps":
        room = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        return max(0.0, room / _GIB)
    if device.type == "cpu":
        from actuator.recipes.hardware import host_memory

        total = host_memory()
        return None if total is None else total / _GIB
    return None


def _pass_room(device: torch.device, free: float | None) -> float | None:
    """The memory :func:`_micro` sizes a forward pass against: a CUDA GPU's free memory only.
    Elsewhere a pass takes one sequence (MPS reports no free memory of its own to size by)."""
    return free if device.type == "cuda" else None


def _room_words(device: torch.device, free: float) -> str:
    if device.type == "mps":
        return f"this Mac lets its graphics use {free:.1f} GiB (Metal's recommended working set)"
    if device.type == "cpu":
        return f"this computer has {free:.1f} GiB of memory"
    return f"{free:.1f} GiB is free"


def _choose_optimizer(
    geom: dict[str, Any],
    dst_cfg: Any,
    layer_types: list[str],
    cfg: ConvertConfig,
    device: torch.device,
) -> tuple[str, dict[str, Any], float | None]:
    """The optimiser (AdamW where it fits, else 8-bit AdamW where bitsandbytes is installed)
    and its memory estimate; refused, with what would fit, when neither fits the free memory."""
    import importlib.util

    free = _free_gib(device)
    have_bnb = device.type == "cuda" and importlib.util.find_spec("bitsandbytes") is not None
    choices = (
        [cfg.optimizer]
        if cfg.optimizer != "auto"
        else (["adamw", "adamw8bit"] if have_bnb else ["adamw"])
    )
    if cfg.optimizer == "adamw8bit" and not have_bnb:
        raise ActuatorRefusal(
            "convert: --optimizer adamw8bit needs bitsandbytes on a CUDA GPU. Nothing was run."
        )
    est = estimate_memory(geom, dst_cfg, layer_types, cfg, optimizer=choices[0])
    for name in choices:
        est = estimate_memory(geom, dst_cfg, layer_types, cfg, optimizer=name)
        if free is None or _needed(est) <= free:
            return name, est, free
    worst = max(est["stages"].items(), key=lambda kv: kv[1]["peak_gib"])
    # A lighter plan is named only when its own estimate fits the free memory; the two together
    # only when neither fits alone.
    words = {
        "stage2_mode": (
            "--stage2-mode linear_only",
            "stage 2 then trains only the new layers and the norms; RADLADS found freezing the "
            "rest in its step 2 costs quality, section 8",
        ),
        "chat_tokens": (
            "--chat-tokens 0",
            "no closing chat stage, as in --preset standard",
        ),
    }
    changes = {}
    if cfg.stage2_mode == "full":
        changes["stage2_mode"] = "linear_only"
    if cfg.chat_tokens > 0:
        changes["chat_tokens"] = 0

    def fitting(change: dict[str, Any]) -> str | None:
        trial = estimate_memory(
            geom, dst_cfg, layer_types, replace(cfg, **change), optimizer=choices[-1]
        )
        if _needed(trial) > free:
            return None
        flags = " ".join(words[k][0] for k in change)
        why = "; ".join(words[k][1] for k in change)
        return f"{flags} ({why}; about {_needed(trial):.1f} GiB)"

    remedies = [r for k, v in changes.items() if (r := fitting({k: v})) is not None]
    if not remedies and len(changes) == 2 and (both := fitting(changes)) is not None:
        remedies.append(both)
    if not have_bnb and device.type == "cuda":
        remedies.append("installing bitsandbytes for 8-bit AdamW")
    remedies.append(f"an NVIDIA GPU with at least {_needed(est):.1f} GiB free (--device cuda:N)")
    raise ActuatorRefusal(
        f"convert: this conversion needs about {_needed(est):.1f} GiB on {device} at its peak "
        f"({worst[0]}: {worst[1]['teacher_gib']} GiB teacher, {worst[1]['weights_gib']} GiB "
        f"weights, gradients and optimiser, {worst[1]['activations_gib']} GiB activations), and "
        f"{_room_words(device, free)}. Options: "
        + "; ".join(remedies)
        + ". Nothing was downloaded.",
        code="out_of_memory",
        facts={
            "device": device.type,
            "need_gib": round(_needed(est), 1),
            "free_gib": round(free, 1),
            "optimizer": choices[-1],
            "stage": worst[0],
        },
    )


def _needed(est: dict[str, Any]) -> float:
    """What a run's peak needs free: the estimate plus 10% and 0.5 GiB for the allocator's
    fragmentation and kernels' workspaces."""
    return est["peak_gib"] * 1.10 + 0.5


def _oom_refusal(
    run: _Run,
    geom: dict[str, Any],
    dst_cfg: Any,
    layer_types: list[str],
    stage: str,
    why: BaseException,
) -> ActuatorRefusal:
    """The refusal for a graphics card that ran out of memory while training: what is kept, and
    what would really fit, each remedy named only after its own estimate was compared with the
    memory the card will have free. A continued run keeps its settings (they are its
    checkpoint's), so what can change is how many sequences a pass it takes; anything else needs a
    new ``--out``."""
    cfg, device = run.cfg, run.device
    state = read_checkpoint_state(run.ckpt_dir)
    at = run.at if run.at and run.at[0] == stage else None  # a step of this stage begun
    kept = (
        f"the last checkpoint is kept ({state.get('stage')} step {state.get('step')} in "
        f"{run.ckpt_dir}), and the same command continues from it"
        if state is not None and not state.get("done")
        else "no checkpoint of this run has been saved yet, so the same command would start "
        "again from its first step"
    )
    free = _free_gib(device)
    if device.type == "cuda" and free is not None:
        # What this process still holds (its models, the allocator's cache) is released when the
        # command ends, which is before any remedy runs: the card's room then is its free memory
        # now plus that.
        torch.cuda.empty_cache()
        free += torch.cuda.memory_reserved(device) / _GIB
    passed = run.micro.get(stage, 1)

    def need(change: dict[str, Any]) -> float | None:
        trial = estimate_memory(
            geom, dst_cfg, layer_types, replace(cfg, **change), optimizer=run.optimizer_name
        )
        return _needed(trial) if trial["stages"].get(stage) is not None else None

    options: list[str] = []
    fits = False
    one = need({})
    if one is not None:
        fits = free is None or one <= free
        options.append(
            "the same command with --micro-batch 1 (continues from that checkpoint; about "
            f"{one:.1f} GiB at its peak"
            + (f"; {_room_words(device, free)})" if fits else ", more than is free now)")
        )
    if not fits:
        import importlib.util

        light = (
            need({"stage2_mode": "linear_only"})
            if stage == "stage2" and cfg.stage2_mode == "full"
            else None
        )
        if light is not None and (free is None or light <= free):
            options.append(
                f"a new --out with --stage2-mode linear_only (about {light:.1f} GiB; stage 2 "
                "then trains only the new layers and the norms, which costs quality)"
            )
        if device.type == "cuda" and importlib.util.find_spec("bitsandbytes") is None:
            options.append("installing bitsandbytes for 8-bit AdamW, then a new --out")
        options.append(
            f"an NVIDIA GPU with at least {one:.1f} GiB free (--device cuda:N)"
            if one is not None
            else "an NVIDIA GPU with more free memory (--device cuda:N)"
        )
    reason = ". ".join(str(why).split(". ")[:2]).strip()
    if reason and not reason.endswith("."):
        reason += "."
    raise ActuatorRefusal(
        f"convert: the graphics card ran out of memory in {stage} with {passed} "
        f"{'sequence' if passed == 1 else 'sequences'} a pass"
        + (f" at step {at[1]}" if at else " before its first step")
        + f" ({reason}) {kept[0].upper()}{kept[1:]}. Options: "
        + "; ".join(options)
        + ". Nothing more was trained.",
        code="out_of_memory",
        facts={
            "device": device.type,
            "stage": stage,
            "step": at[1] if at else None,
            "sequences_per_pass": passed,
            "need_gib_at_one_sequence": None if one is None else round(one, 1),
            "free_gib": None if free is None else round(free, 1),
            "checkpoint_step": None if state is None else state.get("step"),
        },
    )


_MAX_PASS_TOKENS = 32_768
"""The most tokens a forward pass takes when the sequences per pass are chosen. Fewer, larger
passes cut the kernel launches a step makes (Qwen3-0.6B's stage 1 on an RTX PRO 6000 ran 1,850
tokens/s at one 512-token sequence a pass, bound by launching, and 14,700 at 32); past this many
tokens a pass of these models keeps the GPU busy and more only costs memory."""


def _micro(
    geom: dict[str, Any],
    dst_cfg: Any,
    layer_types: list[str],
    cfg: ConvertConfig,
    optimizer: str,
    free: float | None,
    device: torch.device | None = None,
    fit_room: float | None = None,
) -> tuple[dict[str, int], dict[str, Any]]:
    """The sequences each stage puts through one forward pass, and the memory estimate at them.
    ``--micro-batch N`` is a ceiling: each stage takes the largest divisor of its batch at most N.
    Otherwise, where the free memory is known (CUDA), the largest divisor of the batch whose
    estimate fits it, at most :data:`_MAX_PASS_TOKENS` tokens a pass; elsewhere one. The batch,
    and so the step and the data each step reads, never changes: the passes of a step add up
    the same sums.

    ``free`` is the room a pass is sized against (CUDA only). ``fit_room`` is the device's free
    memory where it is known (CUDA, a Mac's graphics, the processor): a forced pass size whose
    estimate does not fit it is refused on any of them, never only on a card."""
    micro: dict[str, int] = {}
    for stage in STAGES:
        batch, seq = getattr(cfg, f"{stage}_batch"), getattr(cfg, f"{stage}_seq_len")
        options = [d for d in range(batch, 0, -1) if batch % d == 0]
        if cfg.micro_batch > 0:
            micro[stage] = next(d for d in options if d <= cfg.micro_batch)
            continue
        micro[stage] = 1
        if free is None:
            continue
        for d in options:
            if d > 1 and d * seq > _MAX_PASS_TOKENS:
                continue
            est = estimate_memory(
                geom, dst_cfg, layer_types, cfg, optimizer=optimizer, micro={stage: d}
            )
            at = est["stages"].get(stage)
            if at is None or at["peak_gib"] * 1.10 + 0.5 <= free:
                micro[stage] = d
                break
    est = estimate_memory(geom, dst_cfg, layer_types, cfg, optimizer=optimizer, micro=micro)
    if cfg.micro_batch > 0 and fit_room is not None and _needed(est) > fit_room:
        raise _forced_pass_refusal(
            geom, dst_cfg, layer_types, cfg, optimizer, fit_room, micro, est, device
        )
    return micro, est


def _forced_pass_refusal(
    geom: dict[str, Any],
    dst_cfg: Any,
    layer_types: list[str],
    cfg: ConvertConfig,
    optimizer: str,
    free: float,
    micro: dict[str, int],
    est: dict[str, Any],
    device: torch.device | None,
) -> ActuatorRefusal:
    """A forced ``--micro-batch`` over the free memory: refused with the largest pass size whose
    estimate fits, so a step is never sized past what the device can hold. The refusal carries the
    pass sizes and the estimate that refused, so a dry run shows them beside its verdict."""
    worst = max(est["stages"].items(), key=lambda kv: kv[1]["peak_gib"])
    room = _room_words(device, free) if device is not None else f"{free:.1f} GiB is free"
    fits = None
    for ceiling in range(cfg.micro_batch - 1, 0, -1):
        trial_micro, trial = _micro(
            geom, dst_cfg, layer_types, replace(cfg, micro_batch=ceiling), optimizer, None
        )
        if _needed(trial) <= free:
            fits = f"--micro-batch {max(trial_micro.values())} (about {_needed(trial):.1f} GiB)"
            break
    remedies = [fits] if fits else []
    remedies.append(
        f"a graphics card or computer with at least {_needed(est):.1f} GiB free "
        "(--device cuda:N on an NVIDIA card)"
    )
    return ActuatorRefusal(
        f"convert: --micro-batch {cfg.micro_batch} needs about {_needed(est):.1f} GiB at its peak "
        f"({worst[0]}: {worst[1]['activations_gib']} GiB activations), and {room}. "
        f"Options: " + "; ".join(remedies) + ". Nothing was downloaded.",
        code="out_of_memory",
        facts={
            "need_gib": round(_needed(est), 1),
            "free_gib": round(free, 1),
            "stage": worst[0],
            "micro": dict(micro),
            "peak_gib": est["peak_gib"],
            "stages": est["stages"],
        },
    )


# ------------------------------------------------------------------------------- the plan


def _stage_plan(cfg: ConvertConfig, n_linear: int) -> list[dict[str, Any]]:
    """The stages that run: those with tokens, none when no layer is converted."""
    plan: list[dict[str, Any]] = []
    for stage in STAGES:
        tokens = getattr(cfg, f"{stage}_tokens")
        if tokens <= 0 or n_linear == 0:
            continue
        seq_len, batch = getattr(cfg, f"{stage}_seq_len"), getattr(cfg, f"{stage}_batch")
        per_step = seq_len * batch
        plan.append(
            {
                "stage": stage,
                "what": _STAGE_WORDS[stage],
                "tokens": tokens,
                "seq_len": seq_len,
                "batch": batch,
                "tokens_per_step": per_step,
                "steps": max(1, math.ceil(tokens / per_step)),
            }
        )
    return plan


def _sources(cfg: ConvertConfig) -> dict[str, Any]:
    return {
        "web": cfg.distill_data or DEFAULT_WEB_DATA,
        "chat": cfg.chat_data or DEFAULT_CHAT_DATA,
        "chat_share": cfg.chat_share,
    }


def inspect_config_and_plan(cfg: ConvertConfig) -> dict[str, Any]:
    """The dry run: the source's ``config.json`` only, the layout, the stages, the data and the
    memory estimate against this machine's free memory (no weights loaded)."""
    from transformers import AutoConfig

    src_cfg = AutoConfig.from_pretrained(cfg.model)
    geom = _validate_source_config(src_cfg, cfg.model)
    dst_cfg, full_layers, layer_types = _build_target_qwen35_config(geom, cfg)
    n_full = len(full_layers)
    n_linear = len(layer_types) - n_full
    device = _resolve_device(cfg.device)
    micro: dict[str, int] = {}
    fits: Any = True
    try:
        optimizer, est, free = _choose_optimizer(geom, dst_cfg, layer_types, cfg, device)
    except ActuatorRefusal as exc:
        # The estimate the refusal states: the lightest optimiser it tried.
        lightest = str(exc.facts.get("optimizer") or "adamw")
        optimizer, est, free, fits = (
            None,
            estimate_memory(geom, dst_cfg, layer_types, cfg, optimizer=lightest),
            _free_gib(device),
            str(exc),
        )
    else:
        try:
            micro, est = _micro(
                geom,
                dst_cfg,
                layer_types,
                cfg,
                optimizer,
                _pass_room(device, free),
                device=device,
                fit_room=free,
            )
        except ActuatorRefusal as exc:
            # A forced pass size over the free memory: the plan shows the estimate that refused.
            fits = str(exc)
            micro = dict(exc.facts.get("micro") or {})
            est = {**est, "peak_gib": exc.facts["peak_gib"], "stages": exc.facts["stages"]}
    stages = _stage_plan(cfg, n_linear)
    for p in stages:
        p["micro"] = micro.get(p["stage"], 1)
    state_mib = round(
        n_linear
        * dst_cfg.linear_num_value_heads
        * dst_cfg.linear_key_head_dim
        * dst_cfg.linear_value_head_dim
        * 2
        / 2**20,
        2,
    )
    lengths = list(cfg.niah_lengths or passkey_lengths(geom["max_position_embeddings"]))
    return {
        "source_model": cfg.model,
        "source_model_type": geom["model_type"],
        "source_declared_context": geom["max_position_embeddings"],
        "checks": {
            "chat_check_prompts": cfg.chat_check_prompts,
            "passkey_lengths": lengths,
            "passkey_depths": list(cfg.niah_depths),
            "needles_per_model": len(lengths) * len(cfg.niah_depths) * cfg.niah_samples_per_cell,
            "needles_per_cell": cfg.niah_samples_per_cell,
            "max_recall_drop": cfg.niah_max_drop,
        },
        "target_model_type": "qwen3_5_text",
        "target_architecture": "Qwen3_5ForCausalLM",
        "trust_remote_code_required": False,
        "num_layers": len(layer_types),
        "num_full_attention_layers": n_full,
        "num_linear_attention_layers": n_linear,
        "full_attention_layers": list(full_layers),
        "layer_types": layer_types,
        "full_attention_interval": fixed_interval(layer_types),
        "kv_cache_reduction_factor": None if n_full == 0 else round(len(layer_types) / n_full, 2),
        "fixed_recurrent_state_mib_bf16": state_mib,
        "tied_embeddings": geom["tie_word_embeddings"],
        "preset": cfg.preset,
        "stages": stages,
        "data": _sources(cfg),
        "device": str(device),
        "optimizer": optimizer,
        "memory": est,
        "free_gib": None if free is None else round(free, 2),
        "fits": fits,
        "block_spec": CONVERT_BLOCK_SPEC,
    }


# ------------------------------------------------------------------------- weights transfer


def _discover_dense_modules(
    src_model: nn.Module, model_ref: str
) -> tuple[nn.ModuleList, nn.Module, nn.Module, nn.Module]:
    """``(layers, embed_tokens, final_norm, lm_head)`` of a standard decoder, or refused."""
    backbone = getattr(src_model, "model", None)
    if backbone is None:
        raise ActuatorRefusal(
            f"convert: {model_ref} ({type(src_model).__name__}) does not expose a standard `.model` backbone."
        )
    layers = getattr(backbone, "layers", None)
    embed_tokens = getattr(backbone, "embed_tokens", None)
    final_norm = getattr(backbone, "norm", None)
    lm_head = getattr(src_model, "lm_head", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or embed_tokens is None
        or final_norm is None
        or lm_head is None
    ):
        raise ActuatorRefusal(f"convert: {model_ref} is missing standard decoder parts.")
    for idx, layer in enumerate(layers):
        for bad in _UNSUPPORTED_LAYER_ATTRS:
            if hasattr(layer, bad):
                raise ActuatorRefusal(f"convert: {model_ref} layer {idx} already has {bad!r}.")
        attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
        if attn is None or mlp is None:
            raise ActuatorRefusal(
                f"convert: {model_ref} layer {idx} is missing `self_attn` or `mlp`."
            )
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(attn, proj_name, None)
            if proj is None or not hasattr(proj, "weight"):
                raise ActuatorRefusal(
                    f"convert: {model_ref} layer {idx} has no linear `{proj_name}`."
                )
            if any(tag in type(proj).__name__.lower() for tag in ("4bit", "8bit", "bnb")):
                raise ActuatorRefusal(f"convert: {model_ref} layer {idx}.{proj_name} is quantized.")
        for mlp_name in ("gate_proj", "up_proj", "down_proj"):
            if getattr(mlp, mlp_name, None) is None:
                raise ActuatorRefusal(f"convert: {model_ref} layer {idx}.mlp has no `{mlp_name}`.")
    return layers, embed_tokens, final_norm, lm_head


def _init_decay(linear_attn: nn.Module, generator: torch.Generator) -> None:
    """fla's reference Gated DeltaNet initialisation of the decay (``fla/layers/
    gated_deltanet.py:151-168`` at 0.4.2, ``:154-166`` at 0.6.1): ``A`` uniform on (0, 16),
    ``A_log = log(A)``; ``dt`` log-uniform on (0.001, 0.1), floored at 1e-4, and ``dt_bias`` its
    inverse softplus."""
    n = linear_attn.A_log.numel()
    a = torch.empty(n, dtype=torch.float32).uniform_(0, 16, generator=generator)
    linear_attn.A_log.copy_(torch.log(a))
    dt_min, dt_max, dt_floor = 0.001, 0.1, 1e-4
    dt = torch.exp(
        torch.rand(n, generator=generator) * (math.log(dt_max) - math.log(dt_min))
        + math.log(dt_min)
    )
    dt = torch.clamp(dt, min=dt_floor)
    linear_attn.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))


@torch.no_grad()
def build_hybrid_qwen35_from_dense(
    src_model: nn.Module, cfg: ConvertConfig
) -> tuple[nn.Module, dict[str, Any]]:
    """A float32 ``Qwen3_5ForCausalLM`` on the CPU initialised from ``src_model``. With
    ``full_attn_ratio=1.0`` on a Qwen3 source (which has ``q_norm``/``k_norm``) its logits equal
    the source's."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    geom = _validate_source_config(src_model.config, cfg.model)
    src_layers, src_embed, src_norm, src_lm_head = _discover_dense_modules(src_model, cfg.model)
    source_has_o_proj_bias = any(
        getattr(layer.self_attn.o_proj, "bias", None) is not None for layer in src_layers
    )
    if any(
        getattr(getattr(layer.self_attn, p), "bias", None) is not None
        for layer in src_layers
        for p in ("q_proj", "k_proj", "v_proj", "o_proj")
    ):
        geom["attention_bias"] = True
    dst_cfg, full_layers, layer_types = _build_target_qwen35_config(geom, cfg)
    student = Qwen3_5ForCausalLM(dst_cfg).to(dtype=torch.float32)
    f32 = {"dtype": torch.float32, "device": "cpu"}

    student.model.embed_tokens.weight.copy_(src_embed.weight.to(**f32))
    student.model.norm.weight.copy_(src_norm.weight.to(**f32) - 1.0)
    if dst_cfg.tie_word_embeddings:
        student.tie_weights()
    else:
        student.lm_head.weight.copy_(src_lm_head.weight.to(**f32))

    nh, nkv, hd, h = (
        geom["num_attention_heads"],
        geom["num_key_value_heads"],
        geom["head_dim"],
        geom["hidden_size"],
    )
    gqa = nh // nkv
    has_qk_norm_all = True
    generator = torch.Generator().manual_seed(cfg.seed)
    for idx, (s_layer, d_layer) in enumerate(zip(src_layers, student.model.layers)):
        d_layer.input_layernorm.weight.copy_(s_layer.input_layernorm.weight.to(**f32) - 1.0)
        d_layer.post_attention_layernorm.weight.copy_(
            s_layer.post_attention_layernorm.weight.to(**f32) - 1.0
        )
        for name in ("gate_proj", "up_proj", "down_proj"):
            sp, dp = getattr(s_layer.mlp, name), getattr(d_layer.mlp, name)
            dp.weight.copy_(sp.weight.to(**f32))
            if dp.bias is not None and sp.bias is not None:
                dp.bias.copy_(sp.bias.to(**f32))
        s_attn = s_layer.self_attn
        if layer_types[idx] == "full_attention":
            d_attn = d_layer.self_attn
            # Qwen3_5Attention's q_proj is [heads, 2, head_dim]: query, then gate. Gate 0 gives
            # sigmoid(0) = 0.5, undone by doubling o_proj.
            q = d_attn.q_proj.weight.view(nh, 2, hd, h)
            q.zero_()
            q[:, 0].copy_(s_attn.q_proj.weight.to(**f32).view(nh, hd, h))
            if d_attn.q_proj.bias is not None:
                qb = d_attn.q_proj.bias.view(nh, 2, hd)
                qb.zero_()
                if s_attn.q_proj.bias is not None:
                    qb[:, 0].copy_(s_attn.q_proj.bias.to(**f32).view(nh, hd))
            for name in ("k_proj", "v_proj"):
                dp, sp = getattr(d_attn, name), getattr(s_attn, name)
                dp.weight.copy_(sp.weight.to(**f32))
                if dp.bias is not None:
                    dp.bias.copy_(sp.bias.to(**f32)) if sp.bias is not None else dp.bias.zero_()
            d_attn.o_proj.weight.copy_(s_attn.o_proj.weight.to(**f32) * 2.0)
            if d_attn.o_proj.bias is not None:  # added after the 0.5 x 2 product: copied as is
                (
                    d_attn.o_proj.bias.copy_(s_attn.o_proj.bias.to(**f32))
                    if s_attn.o_proj.bias is not None
                    else d_attn.o_proj.bias.zero_()
                )
            s_qn, s_kn = getattr(s_attn, "q_norm", None), getattr(s_attn, "k_norm", None)
            if s_qn is not None and s_kn is not None:
                d_attn.q_norm.weight.copy_(s_qn.weight.to(**f32) - 1.0)
                d_attn.k_norm.weight.copy_(s_kn.weight.to(**f32) - 1.0)
            else:
                has_qk_norm_all = False
                d_attn.q_norm.weight.zero_()
                d_attn.k_norm.weight.zero_()
        else:
            d_lin = d_layer.linear_attn
            q_w = s_attn.q_proj.weight.to(**f32).view(nh, hd, h)
            k_w = s_attn.k_proj.weight.to(**f32).view(nkv, hd, h)
            v_w = s_attn.v_proj.weight.to(**f32).view(nkv, hd, h)
            if d_lin.num_k_heads == nkv:
                q_init, k_init = q_w.view(nkv, gqa, hd, h).mean(dim=1), k_w
            else:
                q_init, k_init = q_w, k_w.repeat_interleave(gqa, dim=0)
            v_init = v_w.repeat_interleave(gqa, dim=0)
            d_lin.in_proj_qkv.weight.copy_(
                torch.cat(
                    [
                        q_init.reshape(d_lin.key_dim, h),
                        k_init.reshape(d_lin.key_dim, h),
                        v_init.reshape(d_lin.value_dim, h),
                    ],
                    dim=0,
                )
            )
            d_lin.out_proj.weight.copy_(s_attn.o_proj.weight.to(**f32))
            d_lin.conv1d.weight.zero_()
            d_lin.conv1d.weight[:, :, -1] = 1.0  # causal identity at step 0
            d_lin.norm.weight.fill_(1.0)  # Qwen3_5RMSNormGated uses weight directly; fla inits ones
            _init_decay(d_lin, generator)

    src_gen = getattr(src_model, "generation_config", None)
    if src_gen is not None and getattr(student, "generation_config", None) is not None:
        for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
            val = getattr(src_gen, attr, None)
            if val is not None:
                setattr(student.generation_config, attr, copy.deepcopy(val))
    info = {
        "source_model_type": geom["model_type"],
        "target_model_type": "qwen3_5_text",
        "num_layers": geom["num_hidden_layers"],
        "full_attention_layers": list(full_layers),
        "linear_attention_layers": [
            i for i, t in enumerate(layer_types) if t == "linear_attention"
        ],
        "layer_types": layer_types,
        "full_attention_interval": fixed_interval(layer_types),
        "exact_step0_full_attn": has_qk_norm_all,
        "tied_embeddings": bool(dst_cfg.tie_word_embeddings),
        "linear_num_key_heads": int(dst_cfg.linear_num_key_heads),
        "linear_num_value_heads": int(dst_cfg.linear_num_value_heads),
        "linear_head_dim": int(dst_cfg.linear_key_head_dim),
        "decay_init": "fla GatedDeltaNet reference (fla/layers/gated_deltanet.py:151-168)",
        "source_has_o_proj_bias": source_has_o_proj_bias,
    }
    return student, info


# -------------------------------------------------------------------------- the schedules


def radlads_lr(
    step: int, total: int, *, lr_init: float, lr_final: float, wait: float = 0.0, end: float = 1.0
) -> float:
    """RADLADS's schedule (``src/trainer.py:47-76``, progress from ``src/lit.py:679-687``) in
    optimiser steps (equal to its token progress at a fixed batch): a quarter-cosine from
    ``lr_init`` to ``lr_final`` over the progress between ``wait`` and ``end``, flat outside it,
    times a linear warmup from 1% over the first 50 steps (a tenth of a run shorter than 500)."""
    warmup = min(WARMUP_STEPS, max(1, total // 10))
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    lr_progress = min(1.0, max(0.0, (progress - wait) / (end - wait)))
    lr = lr_final + (lr_init - lr_final) * math.cos(math.pi / 2 * lr_progress)
    if step < warmup:
        lr *= 0.01 + 0.99 * step / warmup
    return lr


def wsd_lr(step: int, total: int, *, peak: float) -> float:
    """GenDistill's warmup-stable-decay schedule (appendix: "10% warmup, 10% decay, minimum LR
    ratio 0.02"), decaying linearly."""
    warm, decay, floor = max(1, int(total * 0.1)), max(1, int(total * 0.1)), 0.02
    if step < warm:
        return peak * (step + 1) / warm
    if step >= total - decay:
        frac = max(0.0, (total - step) / decay)
        return peak * (floor + (1.0 - floor) * frac)
    return peak


# --------------------------------------------------------------------------- the training


def _stage_scope(
    student: nn.Module,
    stage: str,
    cfg: ConvertConfig,
    linear_idx: list[int],
    full_idx: list[int],
    kept_exact: bool = True,
    freeze_o_proj_bias: bool = False,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """``(mixer, main)`` trainable parameters of ``stage``; every other parameter is frozen.

    - stage 1: the new layers only (RADLADS section 4.2; its ``models/qwen2.py:1272-1295``).
    - stage 2: every weight (RADLADS section 4.3; section 8: freezing "the MLPs and embeddings
      ... during step 2 ... results in significantly reduced model performance") but two:
      the kept attention layers, which RADLADS (keeping none) is silent on and both hybrid
      conversions that keep them freeze in this stage (GenDistill Appendix D, Stages 3a and 3b:
      "Both stages freeze the attention layers to prevent catastrophic forgetting"; "Stuck on A"
      section 3.3: "the 7 attention layers stay frozen"); and a tied embedding (and so the tied
      head), which both of those, converting the tied Qwen3-0.6B, freeze (GenDistill section
      3.2.3: "We freeze the attention layers and input embeddings, training all other
      parameters"; "Stuck on A" section 3.3: "embeddings, tied lm_head, and the 7 attention layers
      stay frozen"). RADLADS distilled untied models only; its untie-and-retie workaround for tied
      ones is listed under what did not work (section 8). ``linear_only`` trains the new layers
      and the norms.
    - chat: everything but the kept attention layers and the input embeddings (GenDistill
      Table 8, Stage 3b: "Frozen parameters: Attention layers"; section 3.2.3; freezing the
      attention there improved generation by 5.2 points at 0.6B, Table 2, and 1.4 at 1.7B,
      Table 20).

    Freezing the kept attention layers keeps what the teacher gave them, which holds only where
    they are exact copies of the source's. Qwen3.5's attention always normalises its queries and
    keys, so for a source without query and key norms (Llama, Mistral, Qwen2) they are not: there
    the kept layers train with the rest in stages 2 and chat (``kept_exact`` false), as RADLADS
    trains every layer. ``linear_only`` leaves them as they are in either case.
    """
    layers = student.model.layers
    for p in student.parameters():
        p.requires_grad_(False)
    mixer = [p for i in linear_idx for p in layers[i].linear_attn.parameters()]
    main: list[nn.Parameter] = []
    if stage == "stage2" and cfg.stage2_mode == "linear_only":
        for layer in layers:
            main += list(layer.input_layernorm.parameters()) + list(
                layer.post_attention_layernorm.parameters()
            )
        main += list(student.model.norm.parameters())
    elif stage in ("stage2", "chat"):
        embed = student.model.embed_tokens.weight
        tied = student.lm_head.weight is embed
        skip = {id(embed)}
        if kept_exact:
            skip |= {id(p) for i in full_idx for p in layers[i].self_attn.parameters()}
        elif freeze_o_proj_bias:
            # Qwen2/Qwen2.5 have q/k/v biases but no o_proj bias. Transformers creates o_proj.bias
            # whenever attention_bias=True, while llama.cpp's qwen35 loader rejects attn_output.bias.
            # Keep synthetic o_proj.bias frozen at exact zero so GGUF export can omit it losslessly.
            for i in full_idx:
                ob = getattr(layers[i].self_attn.o_proj, "bias", None)
                if ob is not None:
                    skip.add(id(ob))
        if stage == "stage2" and not tied:
            skip.discard(id(embed))
        seen = {id(p) for p in mixer}
        for p in student.parameters():
            if id(p) not in skip and id(p) not in seen:
                main.append(p)
                seen.add(id(p))
    for p in mixer + main:
        p.requires_grad_(True)
    return mixer, main


def _set_dtypes(module: nn.Module, compute: torch.dtype) -> None:
    """Float32 master weights for what trains; the compute type for frozen matrices. Frozen
    vectors (norms, biases, decay) stay float32: they cost nothing, and Qwen3.5's ``1 + w`` norms
    lose a small weight's precision in bfloat16."""
    for p in module.parameters():
        want = torch.float32 if (p.requires_grad or p.dim() < 2) else compute
        if p.dtype != want:
            p.data = p.data.to(want)


def _make_optimizer(
    groups: list[dict[str, Any]], name: str, device: torch.device, weight_decay: float
) -> torch.optim.Optimizer:
    groups = [g for g in groups if g["params"]]
    if name == "adamw8bit":
        import bitsandbytes as bnb  # type: ignore[import-not-found]

        return bnb.optim.AdamW8bit(
            groups, betas=ADAM_BETAS, eps=ADAM_EPS, weight_decay=weight_decay
        )
    kwargs: dict[str, Any] = {"betas": ADAM_BETAS, "eps": ADAM_EPS, "weight_decay": weight_decay}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, **kwargs)


def _autocast(device: torch.device, dtype: torch.dtype) -> Any:
    """A factory of autocast contexts (one instance must not be entered twice at once)."""
    if dtype == torch.float32:
        return lambda: torch.autocast(device_type=device.type, enabled=False)
    return lambda: torch.autocast(device_type=device.type, dtype=dtype)


def _chunked_kl_backward(
    t_hidden: torch.Tensor,
    s_hidden: torch.Tensor,
    t_head: torch.Tensor,
    s_head: torch.Tensor,
    mask: torch.Tensor,
    *,
    chunk: int,
    denom: float,
    autocast: Any,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Forward KL(teacher || student) over the masked next-token positions, summed and divided
    by ``denom`` (the step's masked token count), backpropagated chunk by chunk through the
    head without materialising ``[B, T, V]`` logits. Returns the KL sum."""
    t_h = t_hidden[:, :-1, :].reshape(-1, t_hidden.shape[-1])
    s_h = s_hidden[:, :-1, :].reshape(-1, s_hidden.shape[-1])
    m = mask[:, 1:].reshape(-1)
    keep = m.nonzero(as_tuple=True)[0]
    if keep.numel() == 0:
        return 0.0
    t_h, s_sel = t_h.index_select(0, keep), s_h.index_select(0, keep)
    leaf = s_sel.detach().requires_grad_(True)
    total = 0.0
    with autocast():  # one region: the head's low-precision copy is cast once, not per chunk
        for start in range(0, leaf.shape[0], chunk):
            end = min(leaf.shape[0], start + chunk)
            with torch.no_grad():
                t_logp = F.log_softmax(F.linear(t_h[start:end], t_head).float(), dim=-1)
            s_logp = F.log_softmax(F.linear(leaf[start:end], s_head).float(), dim=-1)
            kl = (t_logp.exp() * (t_logp - s_logp)).sum()
            total += float(kl.detach())
            loss = kl / denom
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
    s_sel.backward(leaf.grad)
    return total


class _StageSource:
    """A stage's blocks (a :class:`~actuator.doors.convert.data.Packer` over the mixture, or the
    chat stage's :class:`~actuator.doors.convert.data.ChatBlocks`) with the mixture's streams,
    saved and restored together, and the chat stream on its own where the mixture does not hold
    it (``--chat-share 0``), so a continued chat stage reads on from where it stopped."""

    def __init__(self, blocks: Any, mixture: Any, chat: Any = None) -> None:
        self.blocks, self.mixture = blocks, mixture
        self.chat = chat if mixture.chat is None else None

    def block(self) -> Any:
        return self.blocks.block()

    def state(self) -> dict[str, Any]:
        state = {"blocks": self.blocks.state(), "mixture": self.mixture.state()}
        if self.chat is not None:
            state["chat"] = self.chat.state()
        return state

    def restore(self, state: dict[str, Any]) -> None:
        self.blocks.restore(state["blocks"])
        self.mixture.restore(state["mixture"])
        if self.chat is not None and state.get("chat") is not None:
            self.chat.restore(state["chat"])


def _written(write: Any, path: Path) -> None:
    """``write()`` then fsync ``path``, so that a file is whole on disk before the next is begun
    and ``state.json`` (written last) never names one that a power loss can still truncate."""
    write()
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


class _Run:
    """One conversion's training state: models, data, optimiser, checkpointing and progress."""

    def __init__(
        self,
        cfg: ConvertConfig,
        device: torch.device,
        compute: torch.dtype,
        out: Path,
        optimizer: str,
    ) -> None:
        self.cfg, self.device, self.compute, self.out = cfg, device, compute, out
        self.optimizer_name = optimizer
        self.ckpt_dir = out / "checkpoint"
        self.progress_path = out / "progress.jsonl"
        self.stop_signal: int | None = None
        self.last_ckpt = time.monotonic()
        self.speeds: dict[str, float] = {}
        self.peaks: dict[str, float] = {}
        self.reports: dict[str, Any] = {}
        self.elapsed: dict[str, float] = {}
        self.done_stages: set[str] = set()
        self.kept_exact = True  # kept attention layers are exact copies of the source's
        self.freeze_o_proj_bias = False  # keep synthetic o_proj.bias at exact 0.0 for GGUF parity
        self.stage: str | None = None  # the stage being set up or trained
        self.at: tuple[str, int] | None = None  # the last step begun, for a refusal to name
        self.micro: dict[str, int] = {}  # sequences a pass, by stage

    # ---------------------------------------------------------------- signals & progress

    def install_signals(self) -> dict[int, Any]:
        previous = {}

        def ask(signum: int, _frame: Any) -> None:
            if self.stop_signal is not None:
                raise KeyboardInterrupt
            self.stop_signal = signum
            print(
                f"\n  Stopping after this step and saving a checkpoint (signal {signum}); "
                f"press Ctrl-C again to stop without one.",
                flush=True,
            )

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, ask)
        return previous

    def emit(self, row: dict[str, Any]) -> None:
        row = {"time": round(time.time(), 3), **row}
        with self.progress_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    # ---------------------------------------------------------------------- checkpoints

    def save(
        self,
        student: nn.Module,
        opt: torch.optim.Optimizer | None,
        state: dict[str, Any],
        *,
        scaler: torch.amp.GradScaler | None = None,
    ) -> None:
        """Write ``checkpoint.tmp`` whole (each file fsynced as it is written; ``state.json`` last,
        naming the files it expects), then swap it in: ``checkpoint`` aside to ``checkpoint.old``,
        ``checkpoint.tmp`` into ``checkpoint``, the old one deleted. A process that dies between
        the two renames leaves no ``checkpoint/``; :func:`load_state` then puts back the newer
        complete ``checkpoint.tmp``, so the next run continues instead of starting over."""
        tmp = self.out / "checkpoint.tmp"
        old = self.out / "checkpoint.old"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        names = ["student.pt"]
        _written(lambda: torch.save(student.state_dict(), tmp / "student.pt"), tmp / "student.pt")
        if opt is not None:
            names.append("optimizer.pt")
            _written(
                lambda: torch.save(opt.state_dict(), tmp / "optimizer.pt"), tmp / "optimizer.pt"
            )
        if scaler is not None and scaler.is_enabled():
            names.append("scaler.pt")
            _written(
                lambda: torch.save(scaler.state_dict(), tmp / "scaler.pt"), tmp / "scaler.pt"
            )
        state = {
            **state,
            "files": list(names),
            "fingerprint": self.cfg.fingerprint(),
            "speeds": self.speeds,
            "peaks": self.peaks,
            "reports": self.reports,
            "elapsed": self.elapsed,
            "optimizer_name": self.optimizer_name,
            "done_stages": sorted(self.done_stages),
            "saved_at": time.time(),
        }
        _written(
            lambda: (tmp / "state.json").write_text(json.dumps(state) + "\n", encoding="utf-8"),
            tmp / "state.json",
        )
        # The directory entry too, where the file system allows it (not a network mount's to give).
        try:
            fd = os.open(tmp, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass
        if self.ckpt_dir.exists():
            shutil.rmtree(old, ignore_errors=True)
            self.ckpt_dir.rename(old)
        tmp.rename(self.ckpt_dir)
        shutil.rmtree(old, ignore_errors=True)
        self.last_ckpt = time.monotonic()

    def load_state(self) -> dict[str, Any] | None:
        state = read_checkpoint_state(self.ckpt_dir)
        if state is None:
            # A save cut between its two renames leaves no whole `checkpoint/`: put back the newer
            # complete `checkpoint.tmp`, else the complete `checkpoint.old` it moved aside.
            for beside in (self.out / "checkpoint.tmp", self.out / "checkpoint.old"):
                if (found := read_checkpoint_state(beside)) is not None:
                    if self.ckpt_dir.exists():
                        self.ckpt_dir.rename(self.out / f"checkpoint.unreadable-{int(time.time())}")
                    beside.rename(self.ckpt_dir)
                    state = found
                    print(
                        f"  Restored the checkpoint an interrupted save left in {beside.name} "
                        f"(at {state.get('stage')} step {state.get('step')}).",
                        flush=True,
                    )
                    break
            if state is None:
                if self.ckpt_dir.exists():
                    raise ActuatorRefusal(
                        f"convert: the checkpoint in {self.ckpt_dir} cannot be read (its state.json "
                        f"is missing or damaged, and neither checkpoint.tmp nor checkpoint.old "
                        f"beside it is whole). Pass a new --out to convert again; the model saved "
                        f"in {self.out / 'model'}, if any, is untouched. Nothing was changed."
                    )
                return None
        theirs, mine = state.get("fingerprint", {}), self.cfg.fingerprint()
        differ = sorted(k for k in set(theirs) | set(mine) if theirs.get(k) != mine.get(k))
        if differ:
            shown = ", ".join(
                f"{k}: {theirs.get(k)!r} then, {mine.get(k)!r} now" for k in differ[:6]
            )
            raise ActuatorRefusal(
                f"convert: {self.out} holds a conversion checkpoint made with other settings "
                f"({shown}). Re-run with the same settings to continue it, or pass a new --out. "
                f"Nothing was changed."
            )
        self.speeds = dict(state.get("speeds") or {})
        self.peaks = dict(state.get("peaks") or {})
        self.reports = dict(state.get("reports") or {})
        self.elapsed = dict(state.get("elapsed") or {})
        self.done_stages = set(state.get("done_stages") or [])
        return state


def _blocks_to_tensor(rows: list[list[int]], device: torch.device) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long, device=device)


@torch.no_grad()
def _eval_stage1(
    teacher: nn.Module,
    student: nn.Module,
    linear_idx: list[int],
    blocks: list[list[int]],
    device: torch.device,
    autocast: Any,
) -> dict[str, Any]:
    """Held-out per-token RMS error and cosine of the new layers against the teacher's attention."""
    l2, cos = [], []
    hooks = []

    def make(i: int) -> Any:
        def hook(_m: nn.Module, args: tuple, kwargs: dict, output: Any) -> None:
            x = kwargs.get("hidden_states", args[0] if args else None)
            y_t = (output[0] if isinstance(output, tuple) else output).float()
            with autocast():
                y_s = student.model.layers[i].linear_attn(x.detach())
            y_s = y_s.float()
            l2.append(float(((y_s - y_t).pow(2).mean(-1) + 1e-12).sqrt().mean()))
            cos.append(float(F.cosine_similarity(y_s, y_t, dim=-1).mean()))

        return hook

    try:
        for i in linear_idx:
            hooks.append(
                teacher.model.layers[i].self_attn.register_forward_hook(make(i), with_kwargs=True)
            )
        for blk in blocks:
            with autocast():
                teacher.model(input_ids=_blocks_to_tensor([blk], device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    if not l2:
        return {"val_l2": None, "val_cosine": None}  # nothing held out: no number, not a zero
    return {"val_l2": sum(l2) / len(l2), "val_cosine": sum(cos) / len(cos)}


@torch.no_grad()
def _eval_kl(
    teacher: nn.Module,
    student: nn.Module,
    blocks: list[tuple[list[int], list[int]]],
    device: torch.device,
    autocast: Any,
    chunk: int,
) -> dict[str, Any]:
    """Held-out forward KL (masked positions), the student's and teacher's cross-entropy; every
    figure ``None`` when no held-out position was scored."""
    kl = ce = t_ce = 0.0
    n = 0
    for ids, mask in blocks:
        x = _blocks_to_tensor([ids], device)
        m = torch.tensor(mask[1:], device=device).bool()
        with autocast():
            s_h = student.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1][m]
            t_h = teacher.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1][m]
        y = x[0, 1:][m]
        for s in range(0, y.numel(), chunk):
            e = min(y.numel(), s + chunk)
            with autocast():
                sl = F.linear(s_h[s:e], student.lm_head.weight)
                tl = F.linear(t_h[s:e], teacher.lm_head.weight)
            s_logp, t_logp = F.log_softmax(sl.float(), -1), F.log_softmax(tl.float(), -1)
            kl += float((t_logp.exp() * (t_logp - s_logp)).sum())
            ce += float(F.nll_loss(s_logp, y[s:e], reduction="sum"))
            t_ce += float(F.nll_loss(t_logp, y[s:e], reduction="sum"))
        n += int(y.numel())
    if n == 0:
        # Nothing held out to score: no number, never a perfect-looking 0.0 nats and perplexity 1.
        return {
            "val_kl": None,
            "val_ce": None,
            "teacher_val_ce": None,
            "val_ppl": None,
            "teacher_val_ppl": None,
            "val_tokens": 0,
        }
    return {
        "val_kl": kl / n,
        "val_ce": ce / n,
        "teacher_val_ce": t_ce / n,
        "val_ppl": math.exp(min(20.0, ce / n)),
        "teacher_val_ppl": math.exp(min(20.0, t_ce / n)),
        "val_tokens": n,
    }


def _memory_gib(device: torch.device) -> float | None:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / _GIB
    return None


def _fmt_tokens(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}k"
    return str(int(n))


def _duration(seconds: float) -> str:
    from actuator.cli.live import _duration as dur

    return dur(seconds)


def _run_stage(
    run: _Run,
    stage: str,
    plan: dict[str, Any],
    plan_all: list[dict[str, Any]],
    teacher: nn.Module,
    student: nn.Module,
    linear_idx: list[int],
    full_idx: list[int],
    source: Any,
    val: Any,
    resume: dict[str, Any] | None,
) -> dict[str, Any]:
    """Train one stage to its token budget, checkpointing as it goes. ``source`` yields the
    stage's blocks (``block()``) and has ``state()``/``restore()``."""
    cfg, device, compute = run.cfg, run.device, run.compute
    run.stage = stage  # named by an out-of-memory refusal, from its first allocation on
    autocast = _autocast(device, compute)
    steps, per_step = plan["steps"], plan["tokens_per_step"]
    micro = int(plan.get("micro", 1))
    accum = plan["batch"] // micro
    index = [p["stage"] for p in plan_all].index(stage)

    mixer, main = _stage_scope(
        student,
        stage,
        cfg,
        linear_idx,
        full_idx,
        run.kept_exact,
        freeze_o_proj_bias=run.freeze_o_proj_bias,
    )
    if stage == "stage1":
        student.to("cpu")
        _set_dtypes(student, compute if device.type != "cpu" else torch.float32)
        for i in linear_idx:
            student.model.layers[i].linear_attn.to(device)
        student.model.layers.train()
    else:
        _set_dtypes(student, compute)
        student.to(device)
        student.train()
        if cfg.grad_checkpointing:
            student.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    weight_decay = CHAT_WEIGHT_DECAY if stage == "chat" else RADLADS_WEIGHT_DECAY
    opt = _make_optimizer(
        [{"params": mixer, "name": "mixer"}, {"params": main, "name": "main"}],
        run.optimizer_name,
        device,
        weight_decay,
    )
    use_scaler = device.type == "cuda" and compute == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    step = 0
    if resume is not None and resume.get("stage") == stage:
        step = int(resume["step"])
        opt_path = run.ckpt_dir / "optimizer.pt"
        if opt_path.is_file():
            # Tensors and plain scalars only: a file planted in --out must not run code here.
            opt.load_state_dict(torch.load(opt_path, map_location=device, weights_only=True))
        scaler_path = run.ckpt_dir / "scaler.pt"
        if use_scaler and scaler_path.is_file():
            scaler.load_state_dict(torch.load(scaler_path, map_location=device, weights_only=True))
        source.restore(resume["data"])
    run.reports.setdefault(stage, {})
    run.reports[stage]["kept_attention"] = (
        "frozen (exact copies of the source's)"
        if run.kept_exact
        else "trained: not exact copies of the source's (it has no query and key norms)"
    )

    def lrs(at: int) -> dict[str, float]:
        if stage == "stage1":
            lr = radlads_lr(at, steps, lr_init=cfg.stage1_lr, lr_final=cfg.stage1_lr_final)
            return {"mixer": lr, "main": lr}
        if stage == "stage2":
            return {
                "mixer": radlads_lr(
                    at,
                    steps,
                    lr_init=cfg.stage2_mixer_lr,
                    lr_final=cfg.stage2_lr,
                    wait=STAGE2_MIXER_WAIT,
                    end=STAGE2_MIXER_END,
                ),
                "main": radlads_lr(at, steps, lr_init=cfg.stage2_lr, lr_final=cfg.stage2_lr),
            }
        lr = wsd_lr(at, steps, peak=cfg.chat_lr)
        return {"mixer": lr, "main": lr}

    def evaluate() -> dict[str, float]:
        student.eval()
        try:
            if stage == "stage1":
                return _eval_stage1(teacher, student, linear_idx, val, device, autocast)
            return _eval_kl(teacher, student, val, device, autocast, cfg.kl_chunk_size)
        finally:
            student.train() if stage != "stage1" else student.model.layers.train()

    if step == 0:
        run.reports[stage]["init"] = evaluate()
        _say_eval(stage, index, len(plan_all), "before", run.reports[stage]["init"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    eval_every = max(1, steps // 10)
    t_stage = time.monotonic()
    window: list[tuple[float, int]] = []
    last_print = 0.0
    loss = 0.0
    bad = 0
    n_linear = float(max(1, len(linear_idx)))
    while step < steps:
        t0 = time.monotonic()
        for group in opt.param_groups:
            group["lr"] = lrs(step)[group["name"]]
        opt.zero_grad(set_to_none=True)
        batches = []
        for _ in range(accum):
            rows = [source.block() for _ in range(micro)]
            if any(r is None for r in rows):
                raise ActuatorRefusal(f"convert: the {stage} data ran out at step {step}.")
            batches.append(rows)

        loss_sum = 0.0
        if stage == "stage1":
            for rows in batches:
                ids = _blocks_to_tensor([r for r in rows], device)
                hooks = []
                acc = [0.0]

                def make(i: int) -> Any:
                    def hook(_m: nn.Module, args: tuple, kwargs: dict, output: Any) -> None:
                        x = kwargs.get("hidden_states", args[0] if args else None)
                        y_t = output[0] if isinstance(output, tuple) else output
                        with torch.enable_grad(), autocast():
                            y_s = student.model.layers[i].linear_attn(x.detach())
                        # RADLADS src/lit.py:488-490: L2 norm of the difference per token, scaled
                        # by D^-0.5 (the per-token RMS), averaged.
                        with torch.enable_grad():
                            diff = y_s.float() - y_t.detach().float()
                            rms = (diff.pow(2).mean(-1) + 1e-12).sqrt().mean()
                            scaler.scale(rms / (n_linear * accum)).backward()
                        acc[0] += float(rms.detach()) / n_linear

                    return hook

                try:
                    for i in linear_idx:
                        hooks.append(
                            teacher.model.layers[i].self_attn.register_forward_hook(
                                make(i), with_kwargs=True
                            )
                        )
                    with torch.no_grad(), autocast():
                        teacher.model(input_ids=ids, use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()
                loss_sum += acc[0] / accum
        else:
            masked = [isinstance(r, tuple) for rows in batches for r in rows]
            if all(masked):
                denom = float(sum(sum(r[1][1:]) for rows in batches for r in rows))
            else:
                denom = float(sum(len(r) - 1 for rows in batches for r in rows))
            for rows in batches:
                ids = _blocks_to_tensor([r[0] if isinstance(r, tuple) else r for r in rows], device)
                mask = (
                    torch.tensor([r[1] for r in rows], device=device)
                    if isinstance(rows[0], tuple)
                    else torch.ones_like(ids)
                )
                with torch.no_grad(), autocast():
                    t_h = teacher.model(input_ids=ids, use_cache=False).last_hidden_state
                with autocast():
                    s_h = student.model(input_ids=ids, use_cache=False).last_hidden_state
                loss_sum += _chunked_kl_backward(
                    t_h,
                    s_h,
                    teacher.lm_head.weight,
                    student.lm_head.weight,
                    mask,
                    chunk=cfg.kl_chunk_size,
                    denom=max(1.0, denom),
                    autocast=autocast,
                    scaler=scaler,
                ) / max(1.0, denom)
                del t_h, s_h
        run.at = (stage, step + 1)
        params = mixer + main
        has_grads = any(p.grad is not None for p in params)
        if has_grads:
            scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, CLIP_NORM))
        if not (math.isfinite(loss_sum) and math.isfinite(grad_norm)):
            # Never step on a number that is not finite: the weights on the card would be
            # corrupted, and a run resumed from its last checkpoint would read the same rows and
            # meet the same step again. The batch is dropped and said so (RADLADS raises on a
            # non-finite loss before its step, src/lit.py:658-667); three in a row end the run.
            prev_scale = scaler.get_scale()
            opt.zero_grad(set_to_none=True)
            if has_grads and use_scaler:
                scaler.update()
            new_scale = scaler.get_scale()
            backed_off = (
                use_scaler
                and math.isfinite(loss_sum)
                and new_scale < prev_scale
                and new_scale >= 1.0
            )
            if not backed_off:
                bad += 1
            reason = (
                f"fp16 gradient overflow; loss scale lowered {prev_scale:g} -> {new_scale:g}"
                if backed_off
                else "the loss or the gradient was not finite; no update was made"
            )
            run.emit(
                {
                    "stage": stage,
                    "at_step": step + 1,
                    "skipped_step": reason,
                    "loss": loss_sum if math.isfinite(loss_sum) else str(loss_sum),
                    "grad_norm": grad_norm if math.isfinite(grad_norm) else str(grad_norm),
                }
            )
            print(
                f"  Step {step + 1} of {stage} skipped: loss {loss_sum}, gradient norm "
                f"{grad_norm} ({reason}).",
                flush=True,
            )
            if bad >= NONFINITE_STEPS:
                raise ActuatorRefusal(
                    f"convert: the {stage} loss or gradient was not finite on {bad} steps in a "
                    f"row (at step {step + 1}); the last checkpoint is kept in {run.ckpt_dir}. "
                    f"Nothing more was trained."
                )
            continue
        bad = 0
        if has_grads:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        loss = loss_sum
        step += 1
        dt = time.monotonic() - t0
        window = (window + [(dt, per_step)])[-20:]
        tps = sum(n for _, n in window) / max(1e-9, sum(d for d, _ in window))
        run.speeds[stage] = tps
        if device.type == "cuda":
            run.peaks[stage] = max(run.peaks.get(stage, 0.0), _memory_gib(device) or 0.0)
        now = time.monotonic()
        if now - last_print >= 30 or step == steps or step <= 2:
            last_print = now
            _say_step(run, stage, index, plan_all, step, steps, per_step, loss, lrs(step - 1), tps)
        if step % eval_every == 0 and step < steps:
            ev = evaluate()
            run.reports[stage].setdefault("evals", []).append({"step": step, **ev})
            _say_eval(stage, index, len(plan_all), f"step {step}", ev)
        due = (time.monotonic() - run.last_ckpt) >= cfg.checkpoint_minutes * 60
        if (due or run.stop_signal is not None) and step < steps:
            run.elapsed[stage] = run.elapsed.get(stage, 0.0) + (time.monotonic() - t_stage)
            t_stage = time.monotonic()
            run.save(
                student,
                opt,
                {"stage": stage, "step": step, "data": source.state(), "done": False},
                scaler=scaler if use_scaler else None,
            )
            print(
                f"  Checkpoint saved at {stage} step {step} of {steps} ({run.ckpt_dir}).",
                flush=True,
            )
            if run.stop_signal is not None:
                raise Stopped(run.stop_signal, f"{stage} step {step} of {steps}")
    run.elapsed[stage] = run.elapsed.get(stage, 0.0) + (time.monotonic() - t_stage)
    final = evaluate()
    run.reports[stage].update(
        {
            "final": final,
            "steps": steps,
            "tokens": steps * per_step,
            "tokens_per_second": round(run.speeds.get(stage, 0.0), 1),
            "peak_memory_gib": round(run.peaks.get(stage, 0.0), 2)
            if device.type == "cuda"
            else None,
            "elapsed_sec": round(run.elapsed.get(stage, 0.0), 1),
            "final_train_loss": round(loss, 5),
        }
    )
    _say_eval(stage, index, len(plan_all), "after", final)
    if cfg.grad_checkpointing and stage != "stage1":
        student.gradient_checkpointing_disable()
    del opt
    return run.reports[stage]


def _say_step(
    run: _Run,
    stage: str,
    index: int,
    plan_all: list[dict[str, Any]],
    step: int,
    steps: int,
    per_step: int,
    loss: float,
    lrs: dict[str, float],
    tps: float,
) -> None:
    """The progress line, in ``actuator train``'s full-status style (``cli/live.py``)."""
    tokens = step * per_step
    total = plan_all[index]["tokens_per_step"] * steps
    left = (total - tokens) / max(1e-9, tps)
    later = 0.0
    known = True
    for p in plan_all[index + 1 :]:
        speed = run.speeds.get(p["stage"]) or next(
            (
                run.speeds[q["stage"]]
                for q in plan_all
                if q["seq_len"] == p["seq_len"] and q["stage"] in run.speeds
            ),
            None,
        )
        if speed is None:
            known = False
            break
        later += p["steps"] * p["tokens_per_step"] / speed
    lr = (
        f"lr {lrs['mixer']:.2e}"
        if abs(lrs["mixer"] - lrs["main"]) < 1e-15
        else f"lr {lrs['mixer']:.2e} new / {lrs['main']:.2e} rest"
    )
    name = "l2" if stage == "stage1" else "kl"
    mem = _memory_gib(run.device)
    parts = [
        f"step {step}/{steps}",
        f"{_fmt_tokens(tokens)} of {_fmt_tokens(total)} tokens",
        f"{name} {loss:.4g}",
        lr,
        f"{tps:,.0f} tokens/s",
        f"ETA {_duration(left)}",
    ]
    if index + 1 < len(plan_all):
        parts.append(
            f"whole run {_duration(left + later)}" if known else "whole run: not yet timed"
        )
    if mem is not None:
        parts.append(f"{mem:.1f} GiB")
    print(f"  Stage {index + 1}/{len(plan_all)}  " + " · ".join(parts), flush=True)
    run.emit(
        {
            "stage": stage,
            "stage_index": index + 1,
            "stages": len(plan_all),
            "step": step,
            "steps": steps,
            "tokens": tokens,
            "stage_tokens": total,
            "loss": loss,
            "lr": lrs,
            "tokens_per_second": round(tps, 1),
            "eta_s": round(left, 1),
            "run_eta_s": round(left + later, 1) if known else None,
            "memory_gib": None if mem is None else round(mem, 2),
        }
    )


def _say_eval(stage: str, index: int, stages: int, when: str, ev: dict[str, Any]) -> None:
    nothing = "no held-out block to evaluate, so nothing was measured here"
    if stage == "stage1":
        text = (
            f"held-out l2 {ev['val_l2']:.4f} · cosine {ev['val_cosine']:.4f}"
            if ev.get("val_l2") is not None
            else nothing
        )
    else:
        text = (
            f"held-out kl {ev['val_kl']:.4f} nats/token · perplexity {ev['val_ppl']:.2f} "
            f"(teacher {ev['teacher_val_ppl']:.2f})"
            if ev.get("val_kl") is not None
            else nothing
        )
    print(f"  Stage {index + 1}/{stages}  {when}: {text}", flush=True)


# ---------------------------------------------------------------------------- the run


def _held_out(renderer: Any, web: Any, chat: Any, cfg: ConvertConfig) -> dict[str, Any]:
    """Validation blocks per stage and the chat check's conversations, from held-out rows."""
    from actuator.doors.convert.data import (
        ChatBlocks,
        ListStream,
        Mixture,
        Packer,
        heldout_chat_rows,
    )

    web_rows = web.heldout() if web is not None else []
    chat_rows = chat.heldout() if chat is not None else []
    gate_rows, val_chat_rows = heldout_chat_rows(chat_rows, cfg.chat_check_prompts)
    out: dict[str, Any] = {
        "gate_rows": gate_rows,
        "web_rows": len(web_rows),
        "chat_rows": len(chat_rows),
    }
    for stage in ("stage1", "stage2"):
        mix = Mixture(
            renderer,
            ListStream(web_rows) if web is not None else None,
            ListStream(val_chat_rows) if chat is not None and val_chat_rows else None,
            share=cfg.chat_share,
        )
        packer = Packer(mix.next_doc, getattr(cfg, f"{stage}_seq_len"))
        blocks = []
        while len(blocks) < cfg.val_blocks:
            blk = packer.block()
            if blk is None:
                break
            blocks.append(blk if stage == "stage1" else (blk, [1] * len(blk)))
        out[stage] = blocks
    chat_val = []
    if val_chat_rows:
        cb = ChatBlocks(renderer, ListStream(val_chat_rows), cfg.chat_seq_len)
        while len(chat_val) < cfg.val_blocks:
            blk = cb.block()
            if blk is None:
                break
            chat_val.append(blk)
    out["chat"] = chat_val
    return out


def run_radlads_conversion(cfg: ConvertConfig) -> dict[str, Any]:
    """Run, or continue, the conversion and write ``cfg.out/model`` and its manifest."""
    cfg.validate()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(cfg.device)
    compute = _compute_dtype(cfg.dtype, device)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    from actuator.doors.convert import kernels

    kernel_report = kernels.bind(device, dtype=compute)
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from actuator.cli._render import labelled
    from actuator.doors.convert.data import (
        ChatBlocks,
        Mixture,
        Packer,
        Renderer,
        RowStream,
        describe_source,
    )

    src_cfg = AutoConfig.from_pretrained(cfg.model)
    geom = _validate_source_config(src_cfg, cfg.model)
    dst_cfg, full_layers, layer_types = _build_target_qwen35_config(geom, cfg)
    optimizer, est, free = _choose_optimizer(geom, dst_cfg, layer_types, cfg, device)
    run = _Run(cfg, device, compute, out, optimizer)
    resume = run.load_state()
    if resume is not None and resume.get("optimizer_name"):
        run.optimizer_name = resume["optimizer_name"]
    micro, est = _micro(
        geom,
        dst_cfg,
        layer_types,
        cfg,
        run.optimizer_name,
        _pass_room(device, free),
        device=device,
        fit_room=free,
    )

    linear_idx = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    full_idx = list(full_layers)
    plan_all = _stage_plan(cfg, len(linear_idx))
    for p in plan_all:
        p["micro"] = micro[p["stage"]]
    src = _sources(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    renderer = Renderer(tokenizer)
    kv = (
        "no KV cache"
        if not full_idx
        else f"KV cache {len(layer_types) / len(full_idx):.1f}x smaller"
    )
    lines = [
        f"{cfg.model} into a hybrid: {len(linear_idx)} Gated DeltaNet layers + {len(full_idx)} "
        f"full-attention layers ({kv})"
    ]
    for line in labelled("Convert", lines):
        print(line, flush=True)
    plan_lines = [
        f"stage {n}  {p['what']:<22} {_fmt_tokens(p['tokens'])} tokens at {p['seq_len']:,} "
        f"({p['steps']:,} steps of {p['tokens_per_step']:,} tokens, {p['micro']} "
        f"{'sequence' if p['micro'] == 1 else 'sequences'} a pass)"
        for n, p in enumerate(plan_all, 1)
    ] or [
        "nothing to train (no layer is converted)"
        if not linear_idx
        else "nothing to train (every stage has 0 tokens): the new layers keep their starting "
        "weights"
    ]
    for line in labelled("Plan", plan_lines):
        print(line, flush=True)
    think = "thinking on and off" if renderer.thinking else "its template has no thinking switch"
    data_lines = [
        f"{100 - cfg.chat_share * 100:.0f}% {describe_source(src['web'])}, "
        f"{cfg.chat_share * 100:.0f}% {describe_source(src['chat'])} through the model's chat template "
        f"({think}); streamed; documents separated by {renderer.separator}"
    ]
    for line in labelled("Data", data_lines):
        print(line, flush=True)
    opt_words = {"adamw": "AdamW", "adamw8bit": "8-bit AdamW"}[run.optimizer_name]
    mem_line = (
        f"about {est['peak_gib']:.1f} GiB at its peak (float32 master weights, {opt_words})"
        + (f"; {_room_words(device, free)} ({device})" if free is not None else f" on {device}")
    )
    for line in labelled("Memory", [mem_line]):
        print(line, flush=True)
    for line in labelled("Kernels", [kernels.sentence(kernel_report)]):
        print(line, flush=True)
    if resume is not None:
        where = (
            "saving the model"
            if resume.get("done")
            else f"{resume.get('stage')} step {resume.get('step')}"
        )
        for line in labelled(
            "Resume", [f"continuing from the checkpoint at {where} ({run.ckpt_dir})"]
        ):
            print(line, flush=True)

    t_start = time.monotonic()
    print(f"  Loading {cfg.model} ...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        cfg.model, dtype=compute if device.type != "cpu" else torch.float32
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student, transfer_info = build_hybrid_qwen35_from_dense(teacher, cfg)
    run.kept_exact = bool(transfer_info["exact_step0_full_attn"])
    run.freeze_o_proj_bias = not bool(transfer_info.get("source_has_o_proj_bias", False))
    run.micro = dict(micro)
    if resume is not None:
        sd = torch.load(run.ckpt_dir / "student.pt", map_location="cpu", weights_only=True)
        for name, p in student.named_parameters():
            if name in sd:
                p.data = sd[name].to(p.device)
        missing = [n for n, _ in student.named_parameters() if n not in sd]
        if missing and not (missing == ["lm_head.weight"] and transfer_info["tied_embeddings"]):
            raise ActuatorRefusal(f"convert: the checkpoint lacks {missing[:3]}; pass a new --out.")
        if transfer_info["tied_embeddings"]:
            student.tie_weights()
    teacher.to(device)

    web = RowStream(src["web"], reserve=256) if cfg.chat_share < 1.0 else None
    chat = RowStream(src["chat"], reserve=128)
    held = _held_out(renderer, web, chat, cfg)
    chat_stage = any(p["stage"] == "chat" and p["tokens"] > 0 for p in plan_all)
    if (cfg.chat_share > 0 or chat_stage) and not held["gate_rows"]:
        # Said before the first step, not days later at the chat check.
        raise ActuatorRefusal(
            "convert: the chat data holds no conversation (a row needs `messages`, "
            "`conversations`, or `prompt` with `completion`), so the chat share would train on "
            "plain text and the chat check would have nothing to check. Pass --chat-data with "
            "conversations, or --chat-share 0 with no chat stage. Nothing was trained."
        )
    from actuator.doors.convert.data import gate_prompts

    (out / "chat_check_prompts.json").write_text(
        json.dumps(gate_prompts(renderer, held["gate_rows"], cfg.chat_check_prompts), indent=1)
        + "\n",
        encoding="utf-8",
    )
    mixture = Mixture(renderer, web, chat if cfg.chat_share > 0 else None, share=cfg.chat_share)
    if resume is not None and resume.get("mixture"):
        mixture.restore(resume["mixture"])

    previous = run.install_signals()
    try:
        for p in plan_all:
            stage = p["stage"]
            if stage in run.done_stages:
                continue
            if stage == "chat":
                blocks: Any = ChatBlocks(renderer, chat, p["seq_len"])
                val = held["chat"]
            else:
                blocks = Packer(mixture.next_doc, p["seq_len"])
                val = held[stage]
            stage_source = _StageSource(blocks, mixture, chat if stage == "chat" else None)
            stage_resume = (
                resume
                if (
                    resume is not None
                    and resume.get("stage") == stage
                    and stage not in run.done_stages
                )
                else None
            )
            _run_stage(
                run,
                stage,
                p,
                plan_all,
                teacher,
                student,
                linear_idx,
                full_idx,
                stage_source,
                val,
                stage_resume,
            )
            run.done_stages.add(stage)
            resume = None
            run.save(
                student,
                None,
                {
                    "stage": stage,
                    "step": p["steps"],
                    "done": False,
                    "mixture": mixture.state(),
                    "data": stage_source.state(),
                },
            )
            print(
                f"  Checkpoint saved after stage {plan_all.index(p) + 1} ({run.ckpt_dir}).",
                flush=True,
            )
            if run.stop_signal is not None:
                # Asked to stop in this stage's last step, where no periodic checkpoint was due:
                # the one just saved is its place, and the run stops here as it said it would.
                raise Stopped(run.stop_signal, f"{stage} step {p['steps']} of {p['steps']}")
    except torch.cuda.OutOfMemoryError as why:
        stage = run.stage or (plan_all[0]["stage"] if plan_all else "stage1")
        raise _oom_refusal(run, geom, dst_cfg, layer_types, stage, why) from why
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model_dir = out / "model"
    out_dtype = (
        torch.float32
        if cfg.dtype == "fp32"
        else (torch.float16 if cfg.dtype == "fp16" else torch.bfloat16)
    )
    _save_model(student, tokenizer, model_dir, out_dtype)
    config_sha = hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest()
    manifest = {
        "schema_version": 2,
        "block_spec": CONVERT_BLOCK_SPEC,
        "source_model": cfg.model,
        "output_model_dir": str(model_dir),
        "device": str(device),
        "compute_dtype": str(compute).replace("torch.", ""),
        "precision": "float32 master weights for trainable parameters, frozen parameters and "
        "compute in " + str(compute).replace("torch.", "") + " (autocast)",
        "saved_dtype": str(out_dtype).replace("torch.", "")
        + " (A_log float32, as Qwen3.5 checkpoints store it)",
        "optimizer": run.optimizer_name,
        "kernels": kernel_report,
        "memory_estimate": est,
        "free_gib_at_start": None if free is None else round(free, 2),
        "data": {
            **src,
            "separator": renderer.separator,
            "chat_template_thinking_switch": renderer.thinking,
            "tokens_seen": mixture.tokens,
            "chat_rows_rendered": mixture.chat_rows,
            "rows_skipped": mixture.skipped,
            "heldout_rows": {"web": held["web_rows"], "chat": held["chat_rows"]},
        },
        "transfer": transfer_info,
        "kv_cache_reduction_factor": None
        if not full_idx
        else round(len(layer_types) / len(full_idx), 2),
        "config_sha256": config_sha,
        "plan": plan_all,
        "stages": run.reports,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "elapsed_sec": round(time.monotonic() - t_start, 1),
        "trained_sec": round(sum(run.elapsed.values()), 1),
    }
    (out / "convert_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    run.save(
        student,
        None,
        {"stage": "saved", "step": 0, "done": True, "done_stages": [p["stage"] for p in plan_all]},
    )
    del student
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  Saved the converted model to {model_dir}.", flush=True)
    return manifest


def chat_check_conversations(out: Path, cfg: ConvertConfig) -> list[list[dict[str, Any]]]:
    """The chat check's conversations: ``out/chat_check_prompts.json`` where it holds at least as
    many as the current settings ask for, else written again from the chat source's held-out rows
    (the same rows, in the same order, as a conversion reads before it trains). So a check that
    was skipped, or whose report was deleted to run it under other settings, runs on the
    conversations of the settings in force."""
    path = out / "chat_check_prompts.json"
    try:
        prompts = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prompts = None
    if isinstance(prompts, list) and prompts and len(prompts) >= cfg.chat_check_prompts:
        return prompts[: cfg.chat_check_prompts]
    from transformers import AutoTokenizer

    from actuator.doors.convert.data import (
        CHAT_RESERVE,
        RowStream,
        Renderer,
        gate_prompts,
        heldout_chat_rows,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    rows = RowStream(cfg.chat_data or DEFAULT_CHAT_DATA, reserve=CHAT_RESERVE).heldout()
    gate_rows, _ = heldout_chat_rows(rows, cfg.chat_check_prompts)
    prompts = gate_prompts(Renderer(tokenizer), gate_rows, cfg.chat_check_prompts)
    if not prompts:
        raise ActuatorRefusal(
            "convert: the chat data held no conversation to hold out for the chat check. Pass "
            "--chat-data with conversations, or --skip-chat-check."
        )
    path.write_text(json.dumps(prompts, indent=1) + "\n", encoding="utf-8")
    return prompts


def _save_model(student: nn.Module, tokenizer: Any, model_dir: Path, dtype: torch.dtype) -> None:
    """The model in ``dtype`` (``A_log`` in float32, as Qwen3.5's own checkpoints store it) with
    its tokenizer, and a ``config.json`` whose two RoPE fractions agree."""
    student.to("cpu")
    student.eval()
    for name, p in student.named_parameters():
        p.requires_grad_(False)
        want = torch.float32 if name.endswith("A_log") else dtype
        if p.dtype != want:
            p.data = p.data.to(want)
    if getattr(student.config, "tie_word_embeddings", False):
        student.tie_weights()
    student.config.dtype = str(dtype).replace("torch.", "")
    shutil.rmtree(model_dir, ignore_errors=True)
    model_dir.mkdir(parents=True)
    student.save_pretrained(str(model_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(model_dir))
    cfg_path = model_dir / "config.json"
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    rope = saved.get("rope_parameters") or {}
    if (
        "partial_rotary_factor" in rope
        and saved.get("partial_rotary_factor") != rope["partial_rotary_factor"]
    ):
        saved["partial_rotary_factor"] = rope["partial_rotary_factor"]
        cfg_path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")


def finished(out: Path) -> bool:
    """Whether ``out`` holds a conversion whose model is saved (its checkpoint says done)."""
    state = out / "checkpoint" / "state.json"
    if not state.is_file():
        return False
    try:
        return bool(json.loads(state.read_text(encoding="utf-8")).get("done"))
    except (OSError, ValueError):
        return False


if __name__ == "__main__":  # pragma: no cover - not a script
    sys.exit("run `actuator convert` instead")
