"""RADLADS conversion planning, source config validation, memory sizing, and weight transfer."""

from __future__ import annotations

import copy
import importlib.util
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    import torch
    from torch import nn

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
_MAX_PASS_TOKENS = 32_768


def _resolve_device(device: str | None) -> torch.device:
    import torch

    if device:
        try:
            resolved = torch.device(device)
        except (RuntimeError, ValueError):
            raise ActuatorRefusal(
                f"convert: --device {device!r} is not a device this PyTorch knows (cuda, cuda:0, "
                "mps, cpu). Nothing was run."
            ) from None
        if resolved.type == "cuda":
            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            index = 0 if resolved.index is None else resolved.index
            if index >= count:
                have = (
                    (
                        "cannot use a CUDA GPU here (no NVIDIA driver, or this PyTorch was "
                        "not built with CUDA)"
                    )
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
    import torch

    if dtype_name == "fp32" or device.type == "cpu":
        return torch.float32
    if dtype_name == "fp16":
        return torch.float16
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


def _extract_rope_parameters(cfg: Any) -> dict[str, Any]:
    """Extract the source RoPE configuration (including Llama 3.1 / YaRN scaling)."""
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
    """Validate source transformer geometry and refuse unsupported architectures."""
    text_cfg = getattr(cfg, "text_config", None) or cfg
    model_type = str(getattr(text_cfg, "model_type", "") or "").lower()
    if (
        getattr(cfg, "quantization_config", None) is not None
        or getattr(text_cfg, "quantization_config", None) is not None
    ):
        raise ActuatorRefusal(
            f"convert: {model_ref} is pre-quantized (quantization_config present). Conversion "
            "needs unquantized BF16/FP16/FP32 weights; convert first, then quantize or export."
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
            f"({sorted(set(map(str, layer_types)))}). Conversion applies to dense softmax transformers only."
        )
    if getattr(text_cfg, "num_local_experts", None) or getattr(text_cfg, "num_experts", None):
        raise ActuatorRefusal(
            (
                f"convert: {model_ref} is a Mixture-of-Experts model; conversion supports "
                "dense MLP transformers."
            )
        )
    hidden_act = str(getattr(text_cfg, "hidden_act", "silu") or "silu").lower()
    if hidden_act not in _SUPPORTED_HIDDEN_ACTS:
        raise ActuatorRefusal(
            (
                f"convert: {model_ref} uses hidden_act={hidden_act!r}; Qwen3_5ForCausalLM "
                "needs SwiGLU/SiLU MLP layers."
            )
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
            (
                f"convert: num_attention_heads ({num_heads}) must be divisible by "
                f"num_key_value_heads ({num_kv_heads})."
            )
        )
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
    """Construct native ``Qwen3_5TextConfig`` matching source geometry and chosen layout."""
    try:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    except ImportError as exc:
        raise ActuatorRefusal(
            f"convert: Qwen3_5ForCausalLM needs transformers>=5.15. Import failed: {exc}"
        ) from exc
    num_layers = geom["num_hidden_layers"]
    full_layers = select_full_attention_layers(
        num_layers, full_attn_ratio=cfg.full_attn_ratio, explicit_layers=cfg.full_attn_layers
    )
    full_set = set(full_layers)
    layer_types = [
        "full_attention" if i in full_set else "linear_attention" for i in range(num_layers)
    ]
    rope = copy.deepcopy(geom["rope_parameters"])
    extra: dict[str, Any] = {"partial_rotary_factor": rope["partial_rotary_factor"]}
    interval = fixed_interval(layer_types)
    if interval is not None:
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


def _param_counts(geom: dict[str, Any], dst_cfg: Any, layer_types: list[str]) -> dict[str, int]:
    """Parameter counts by component from configs alone (without loading weights)."""
    h = geom["hidden_size"]
    i = geom["intermediate_size"]
    v = geom["vocab_size"]
    nh = geom["num_attention_heads"]
    nkv = geom["num_key_value_heads"]
    hd = geom["head_dim"]
    nk = int(dst_cfg.linear_num_key_heads)
    nv = int(dst_cfg.linear_num_value_heads)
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
    emb = counts["embed"]
    full = (
        counts["student"]
        - counts["kept_attn"]
        - (emb if tied else 0)
        + (0 if kept_exact else counts["kept_attn"])
    )
    stage2 = full if cfg.stage2_mode == "full" else counts["linear"] + counts["norms"]
    chat = (
        counts["student"] - counts["kept_attn"] - emb + (0 if kept_exact else counts["kept_attn"])
    )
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
    """Estimate peak device memory per stage (GiB) from configs alone."""
    counts = _param_counts(geom, dst_cfg, layer_types)
    trainable = _trainable_counts(
        counts, cfg, geom["tie_word_embeddings"], geom.get("has_qk_norm", True)
    )
    opt_bytes = 8 if optimizer == "adamw" else 2
    h = geom["hidden_size"]
    i = geom["intermediate_size"]
    v = geom["vocab_size"]
    nh = geom["num_attention_heads"]
    hd = geom["head_dim"]
    nk = int(dst_cfg.linear_num_key_heads)
    nv = int(dst_cfg.linear_num_value_heads)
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
        if getattr(cfg, f"{stage}_tokens") <= 0 or counts["linear"] == 0:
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
            acts = (
                ckpt
                + t * widest * 2 * 4
                + cfg.kl_chunk_size * v * 4 * 6
                + 2 * t * h * 4
                + t * 3 * i * 2
            )
        weights = train * (4 + 4 + opt_bytes) + frozen_on_device * 2
        if stage != "stage1" and cfg.dtype != "fp32" and per_pass < getattr(cfg, f"{stage}_batch"):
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
    import torch

    if device.type == "cuda":
        free, _total = torch.cuda.mem_get_info(device)
        return free / _GIB
    if device.type == "mps":
        return max(
            0.0, (torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()) / _GIB
        )
    if device.type == "cpu":
        from actuator.recipes.hardware import host_memory

        total = host_memory()
        return None if total is None else total / _GIB
    return None


def _pass_room(device: torch.device, free: float | None) -> float | None:
    return free if device.type == "cuda" else None


def _room_words(device: torch.device, free: float) -> str:
    if device.type == "mps":
        return f"this Mac lets its graphics use {free:.1f} GiB (Metal's recommended working set)"
    if device.type == "cpu":
        return f"this computer has {free:.1f} GiB of memory"
    return f"{free:.1f} GiB is free"


def _needed(est: dict[str, Any]) -> float:
    return est["peak_gib"] * 1.10 + 0.5


def _choose_optimizer(
    geom: dict[str, Any],
    dst_cfg: Any,
    layer_types: list[str],
    cfg: ConvertConfig,
    device: torch.device,
) -> tuple[str, dict[str, Any], float | None]:
    """Select AdamW or 8-bit AdamW based on device memory, refusing loudly if neither fits."""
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
    words = {
        "stage2_mode": (
            "--stage2-mode linear_only",
            (
                "stage 2 then trains only the new layers and the norms; RADLADS found "
                "freezing the rest in its step 2 costs quality, section 8"
            ),
        ),
        "chat_tokens": ("--chat-tokens 0", "no closing chat stage, as in --preset standard"),
    }
    changes: dict[str, Any] = {}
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
    if (not remedies) and (len(changes) == 2):
        both = fitting(changes)
        if both is not None:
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


def _oom_refusal(
    run: Any,
    geom: dict[str, Any],
    dst_cfg: Any,
    layer_types: list[str],
    stage: str,
    why: BaseException,
) -> ActuatorRefusal:
    """Build an actionable OOM refusal naming preserved checkpoints and fitting remedies."""
    import torch

    cfg = run.cfg
    device = run.device
    state = read_checkpoint_state(run.ckpt_dir)
    at = run.at if run.at and run.at[0] == stage else None
    kept = (
        f"the last checkpoint is kept ({state.get('stage')} step {state.get('step')} in {run.ckpt_dir}), "
        "and the same command continues from it"
        if state is not None and not state.get("done")
        else (
            "no checkpoint of this run has been saved yet, so the same command would start "
            "again from its first step"
        )
    )
    free = _free_gib(device)
    if device.type == "cuda" and free is not None:
        torch.cuda.empty_cache()
        free += torch.cuda.memory_reserved(device) / _GIB
    passed = run.micro.get(stage, 1)

    def need(change: dict[str, Any]) -> float | None:
        trial = estimate_memory(
            geom, dst_cfg, layer_types, replace(cfg, **change), optimizer=run.optimizer_name
        )
        return _needed(trial) if trial["stages"].get(stage) is not None else None

    options: list[str] = []
    one = need({})
    fits = one is not None and (free is None or one <= free)
    if one is not None:
        tail = (
            f"; {_room_words(device, free)})"
            if (fits and free is not None)
            else (")" if fits else ", more than is free now)")
        )
        options.append(
            (
                "the same command with --micro-batch 1 (continues from that checkpoint; "
                f"about {one:.1f} GiB at its peak{tail}"
            )
        )
    if not fits:
        light = (
            need({"stage2_mode": "linear_only"})
            if stage == "stage2" and cfg.stage2_mode == "full"
            else None
        )
        if light is not None and (free is None or light <= free):
            options.append(
                (
                    f"a new --out with --stage2-mode linear_only (about {light:.1f} GiB; "
                    "stage 2 then trains only the new layers and the norms, which costs "
                    "quality)"
                )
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
    return ActuatorRefusal(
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
    remedies = ([fits] if fits else []) + [
        (
            f"a graphics card or computer with at least {_needed(est):.1f} GiB free (--device "
            "cuda:N on an NVIDIA card)"
        )
    ]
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
    """Choose micro-batch divisor per stage that fits available memory."""
    micro: dict[str, int] = {}
    for stage in STAGES:
        batch = getattr(cfg, f"{stage}_batch")
        seq = getattr(cfg, f"{stage}_seq_len")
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


def _stage_plan(cfg: ConvertConfig, n_linear: int) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for stage in STAGES:
        tokens = getattr(cfg, f"{stage}_tokens")
        if tokens <= 0 or n_linear == 0:
            continue
        seq_len = getattr(cfg, f"{stage}_seq_len")
        batch = getattr(cfg, f"{stage}_batch")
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
    """Dry-run plan from source ``config.json`` only (no weights loaded)."""
    from transformers import AutoConfig

    src_cfg = AutoConfig.from_pretrained(cfg.model)
    geom = _validate_source_config(src_cfg, cfg.model)
    dst_cfg, full_layers, layer_types = _build_target_qwen35_config(geom, cfg)
    n_full = len(full_layers)
    n_linear = len(layer_types) - len(full_layers)
    device = _resolve_device(cfg.device)
    micro: dict[str, int] = {}
    fits: Any = True
    try:
        optimizer, est, free = _choose_optimizer(geom, dst_cfg, layer_types, cfg, device)
    except ActuatorRefusal as exc:
        lightest = str(exc.facts.get("optimizer") or "adamw")
        optimizer = None
        est = estimate_memory(geom, dst_cfg, layer_types, cfg, optimizer=lightest)
        free = _free_gib(device)
        fits = str(exc)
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


def _discover_dense_modules(
    src_model: nn.Module, model_ref: str
) -> tuple[nn.ModuleList, nn.Module, nn.Module, nn.Module]:
    from torch import nn

    backbone = getattr(src_model, "model", None)
    if backbone is None:
        raise ActuatorRefusal(
            (
                f"convert: {model_ref} ({type(src_model).__name__}) does not expose a "
                "standard `.model` backbone."
            )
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
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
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
    """fla Gated DeltaNet decay init: A ~ U(0,16), dt ~ log-uniform(0.001, 0.1) floored at 1e-4."""
    import torch

    n = linear_attn.A_log.numel()
    a = torch.empty(n, dtype=torch.float32).uniform_(0, 16, generator=generator)
    linear_attn.A_log.copy_(torch.log(a))
    dt = torch.exp(
        torch.rand(n, generator=generator) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
    )
    dt = torch.clamp(dt, min=1e-4)
    linear_attn.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))


def _transfer_full_attn(
    s_attn: Any, d_attn: Any, geom: dict[str, Any], f32: dict[str, Any]
) -> bool:
    nh = geom["num_attention_heads"]
    hd = geom["head_dim"]
    h = geom["hidden_size"]
    q = d_attn.q_proj.weight.view(nh, 2, hd, h)
    q.zero_()
    q[:, 0].copy_(s_attn.q_proj.weight.to(**f32).view(nh, hd, h))
    if d_attn.q_proj.bias is not None:
        qb = d_attn.q_proj.bias.view(nh, 2, hd)
        qb.zero_()
        if s_attn.q_proj.bias is not None:
            qb[:, 0].copy_(s_attn.q_proj.bias.to(**f32).view(nh, hd))
    for name in ("k_proj", "v_proj"):
        dp = getattr(d_attn, name)
        sp = getattr(s_attn, name)
        dp.weight.copy_(sp.weight.to(**f32))
        if dp.bias is not None:
            dp.bias.copy_(sp.bias.to(**f32)) if sp.bias is not None else dp.bias.zero_()
    d_attn.o_proj.weight.copy_(s_attn.o_proj.weight.to(**f32) * 2.0)
    if d_attn.o_proj.bias is not None:
        d_attn.o_proj.bias.copy_(
            s_attn.o_proj.bias.to(**f32)
        ) if s_attn.o_proj.bias is not None else d_attn.o_proj.bias.zero_()
    s_qn = getattr(s_attn, "q_norm", None)
    s_kn = getattr(s_attn, "k_norm", None)
    if s_qn is not None and s_kn is not None:
        d_attn.q_norm.weight.copy_(s_qn.weight.to(**f32) - 1.0)
        d_attn.k_norm.weight.copy_(s_kn.weight.to(**f32) - 1.0)
        return True
    d_attn.q_norm.weight.zero_()
    d_attn.k_norm.weight.zero_()
    return False


def _transfer_linear_attn(
    s_attn: Any, d_lin: Any, geom: dict[str, Any], f32: dict[str, Any], generator: torch.Generator
) -> None:
    import torch

    nh = geom["num_attention_heads"]
    nkv = geom["num_key_value_heads"]
    hd = geom["head_dim"]
    h = geom["hidden_size"]
    gqa = nh // nkv
    q_w = s_attn.q_proj.weight.to(**f32).view(nh, hd, h)
    k_w = s_attn.k_proj.weight.to(**f32).view(nkv, hd, h)
    v_w = s_attn.v_proj.weight.to(**f32).view(nkv, hd, h)
    if d_lin.num_k_heads == nkv:
        q_init = q_w.view(nkv, gqa, hd, h).mean(dim=1)
        k_init = k_w
    else:
        q_init = q_w
        k_init = k_w.repeat_interleave(gqa, dim=0)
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
    d_lin.conv1d.weight[:, :, -1] = 1.0
    d_lin.norm.weight.fill_(1.0)
    _init_decay(d_lin, generator)


def build_hybrid_qwen35_from_dense(
    src_model: nn.Module, cfg: ConvertConfig
) -> tuple[nn.Module, dict[str, Any]]:
    """Create a float32 CPU ``Qwen3_5ForCausalLM`` initialized from dense ``src_model``."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    with torch.no_grad():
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

        has_qk_norm_all = True
        generator = torch.Generator().manual_seed(cfg.seed)
        for idx, (s_layer, d_layer) in enumerate(zip(src_layers, student.model.layers)):
            d_layer.input_layernorm.weight.copy_(s_layer.input_layernorm.weight.to(**f32) - 1.0)
            d_layer.post_attention_layernorm.weight.copy_(
                s_layer.post_attention_layernorm.weight.to(**f32) - 1.0
            )
            for name in ("gate_proj", "up_proj", "down_proj"):
                sp = getattr(s_layer.mlp, name)
                dp = getattr(d_layer.mlp, name)
                dp.weight.copy_(sp.weight.to(**f32))
                if dp.bias is not None and sp.bias is not None:
                    dp.bias.copy_(sp.bias.to(**f32))
            if layer_types[idx] == "full_attention":
                if not _transfer_full_attn(s_layer.self_attn, d_layer.self_attn, geom, f32):
                    has_qk_norm_all = False
            else:
                _transfer_linear_attn(s_layer.self_attn, d_layer.linear_attn, geom, f32, generator)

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
