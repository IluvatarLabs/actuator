"""What a conversion will build and whether it fits: the hybrid's config, the device, the memory
each stage needs, and the stages' steps."""

from __future__ import annotations

import copy
import importlib.util
import math
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

from actuator.doors.convert import (
    CONVERT_BLOCK_SPEC,
    DEFAULT_CHAT_DATA,
    DEFAULT_WEB_DATA,
    STAGES,
    ConvertConfig,
    fixed_interval,
    passkey_lengths,
    select_full_attention_layers,
)
from actuator.errors import ActuatorRefusal
from actuator.recipes.contracts import CompatFinding, refuse

_GIB = 1024**3
_WORDS = {"stage1": "align new layers", "stage2": "distil model", "chat": "distil chat"}
_COPIED = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
)


def _resolve_device(device: str | None) -> Any:
    import torch

    from actuator.adapters.trl.measure import _device

    if not device:
        return torch.device(_device())
    try:
        chosen = torch.device(device)
    except (RuntimeError, ValueError):
        raise ActuatorRefusal(f"convert: invalid --device {device!r}.") from None
    cards = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if chosen.type == "cuda" and (chosen.index or 0) >= cards:
        raise ActuatorRefusal(f"convert: --device {device!r} unavailable.")
    return chosen


def _compute_dtype(dtype_name: str, dev: Any) -> Any:
    import torch

    if dtype_name == "fp32" or dev.type == "cpu":
        return torch.float32
    if dtype_name == "fp16" or (dev.type == "cuda" and not torch.cuda.is_bf16_supported()):
        return torch.float16
    return torch.bfloat16


def _free_gib(dev: Any) -> float | None:
    import torch

    if dev.type == "cuda":
        return torch.cuda.mem_get_info(dev)[0] / _GIB
    if dev.type == "mps":
        spare = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        return max(0.0, spare / _GIB)
    if dev.type == "cpu":
        from actuator.recipes.hardware import host_memory

        total = host_memory()
        return None if total is None else total / _GIB
    return None


def problems(step: Any) -> Iterator[CompatFinding]:
    """Whether the method knows the layers of a model, and the model has those it is to keep."""
    model = step.model
    layers = step.options.full_attn_layers or ()
    if (model.hidden_act or "silu").lower() not in ("silu", "swiglu"):
        yield refuse(
            "convert_requires_swiglu",
            f"`convert` knows models with SwiGLU layers, and this one has `{model.hidden_act}`.",
            "Use such a model, as Qwen, Llama and Mistral models are.",
        )
    if model.num_hidden_layers and max(layers, default=0) >= model.num_hidden_layers:
        yield refuse(
            "convert_layer_out_of_range",
            f"`full_attn_layers` names layer {max(layers)}, and the model has layers 0 to "
            f"{model.num_hidden_layers - 1}.",
            "Name layers that it has.",
        )


def _build_target_config(
    src_cfg: Any, cfg: ConvertConfig, *, attn_bias_override: bool = False
) -> tuple[Any, tuple[int, ...], str]:
    """The hybrid's ``Qwen3_5TextConfig``, its full-attention layers, and the source's type."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    text = getattr(src_cfg, "text_config", None) or src_cfg
    kind = str(getattr(text, "model_type", "") or "").lower()
    missing = [k for k in _COPIED[:5] if getattr(text, k, None) is None]
    if missing:
        raise ActuatorRefusal(f"convert: {cfg.model} config missing {missing}.")
    heads = int(text.num_attention_heads)
    kv_heads = int(getattr(text, "num_key_value_heads", None) or heads)
    if heads % kv_heads:
        raise ActuatorRefusal(
            f"convert: num_attention_heads ({heads}) not divisible by {kv_heads}."
        )
    head_dim = int(getattr(text, "head_dim", None) or int(text.hidden_size) // heads)
    count = int(text.num_hidden_layers)
    full = select_full_attention_layers(
        count, full_attn_ratio=cfg.full_attn_ratio, explicit_layers=cfg.full_attn_layers
    )
    layer_types = ["full_attention" if i in full else "linear_attention" for i in range(count)]
    given = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None)
    rope = copy.deepcopy(given) if isinstance(given, dict) else {}
    rope.setdefault("rope_type", rope.pop("type", "default"))
    rope["rope_theta"] = float(rope.get("rope_theta", getattr(text, "rope_theta", None)) or 1e4)
    rotary = rope.get("partial_rotary_factor", getattr(text, "partial_rotary_factor", None))
    rope["partial_rotary_factor"] = float(rotary or 1.0)
    tied = getattr(src_cfg, "tie_word_embeddings", False) or getattr(
        text, "tie_word_embeddings", False
    )
    biased = bool(getattr(text, "attention_bias", False)) or kind in ("qwen2", "qwen2_5")
    every = fixed_interval(layer_types)
    target = Qwen3_5TextConfig(
        **{k: getattr(text, k, None) for k in _COPIED},
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        hidden_act="silu",
        max_position_embeddings=int(getattr(text, "max_position_embeddings", 32768) or 32768),
        rms_norm_eps=float(getattr(text, "rms_norm_eps", 1e-6) or 1e-6),
        tie_word_embeddings=bool(tied),
        attention_bias=attn_bias_override or biased,
        rope_parameters=rope,
        partial_rotary_factor=rope["partial_rotary_factor"],
        layer_types=layer_types,
        linear_conv_kernel_dim=cfg.conv_kernel_size,
        linear_key_head_dim=head_dim,
        linear_value_head_dim=head_dim,
        linear_num_key_heads=kv_heads if cfg.linear_key_head_mode == "kv" else heads,
        linear_num_value_heads=heads,
        **({} if every is None else {"full_attention_interval": every}),
    )
    return target, full, kind


def _mem_est(
    dst: Any, cfg: ConvertConfig, opt: str, micro: dict[str, int] | None, has_qk: bool
) -> dict[str, Any]:
    """Peak GiB of each stage: teacher, trained weights with their optimizer state, activations."""
    h = int(dst.hidden_size)
    inner = int(dst.intermediate_size)
    hd = int(dst.head_dim)
    heads = int(dst.num_attention_heads)
    kv = int(dst.num_key_value_heads)
    vocab = int(dst.vocab_size)
    layers = len(dst.layer_types)
    full = sum(kind == "full_attention" for kind in dst.layer_types)
    linear = layers - full
    tied = bool(dst.tie_word_embeddings)
    embed = vocab * h
    attention = h * (3 * heads + 2 * kv) * hd
    mixer = h * (2 * int(dst.linear_num_key_heads) + 3 * heads) * hd
    shared = embed * (1 if tied else 2) + layers * 3 * h * inner
    teacher = 2 * (shared + layers * h * 2 * (heads + kv) * hd)
    student = shared + full * attention + linear * mixer
    kept = full * attention if has_qk else 0
    state = 8 if opt == "adamw" else 2
    whole = student - kept - (embed if tied else 0)
    trained = {
        "stage1": linear * mixer,
        "stage2": whole if cfg.stage2_mode == "full" else linear * mixer,
        "chat": student - kept - embed,
    }
    stages: dict[str, Any] = {}
    for stage in STAGES:
        if getattr(cfg, f"{stage}_tokens") <= 0 or linear == 0:
            continue
        batch = (micro or {}).get(stage, 1)
        tokens = getattr(cfg, f"{stage}_seq_len") * batch
        if stage == "stage1":
            acts = tokens * (18 * inner + 20 * h)
            weights = trained[stage] * (8 + state)
        else:
            saved = layers if cfg.grad_checkpointing else 4 * layers
            acts = saved * tokens * h * 4 + tokens * (24 * inner + 12 * h)
            acts += cfg.kl_chunk_size * vocab * 24
            weights = trained[stage] * (8 + state) + (student - trained[stage]) * 2
        gib = round((teacher + weights + acts) / _GIB, 2)
        stages[stage] = {"micro_batch": batch, "peak_gib": gib}
    peak = max((s["peak_gib"] for s in stages.values()), default=0.0)
    return {"optimizer": opt, "stages": stages, "peak_gib": peak}


def _need_gib(est: dict[str, Any]) -> float:
    return float(est["peak_gib"]) * 1.10 + 0.5


def _micro_batches(
    dst: Any, cfg: ConvertConfig, dev: Any, opt: str, free: float | None, has_qk: bool
) -> dict[str, int]:
    micro = {}
    for stage in STAGES:
        batch = getattr(cfg, f"{stage}_batch")
        divisors = [d for d in range(batch, 0, -1) if batch % d == 0]
        if cfg.micro_batch > 0:
            micro[stage] = next(d for d in divisors if d <= cfg.micro_batch)
            continue
        micro[stage] = 1
        if dev.type != "cuda" or free is None:
            continue
        for size in divisors:
            if size != 1 and size * getattr(cfg, f"{stage}_seq_len") > 32_768:
                continue
            at = _mem_est(dst, cfg, opt, {stage: size}, has_qk)["stages"].get(stage)
            if at is None or _need_gib(at) <= free:
                micro[stage] = size
                break
    return micro


def _plan_memory(
    dst: Any, cfg: ConvertConfig, dev: Any, has_qk: bool
) -> tuple[str, dict[str, int], dict[str, Any], float | None]:
    free = _free_gib(dev)
    has_bnb = dev.type == "cuda" and importlib.util.find_spec("bitsandbytes") is not None
    if cfg.optimizer == "adamw8bit" and not has_bnb:
        raise ActuatorRefusal("convert: --optimizer adamw8bit requires bitsandbytes on CUDA.")
    options = (
        [cfg.optimizer]
        if cfg.optimizer != "auto"
        else (["adamw", "adamw8bit"] if has_bnb else ["adamw"])
    )

    def need(c: ConvertConfig, opt: str, micro: dict[str, int] | None = None) -> float:
        return _need_gib(_mem_est(dst, c, opt, micro, has_qk))

    def fits(opt: str, micro: dict[str, int] | None = None) -> bool:
        return free is None or need(cfg, opt, micro) <= free

    chosen = next((opt for opt in options if fits(opt)), None)
    if chosen is None:
        alts = (
            ("--stage2-mode linear_only", {"stage2_mode": "linear_only"}),
            ("--chat-tokens 0", {"chat_tokens": 0}),
        )
        hints = []
        for flag, ch in alts:
            alt = replace(cfg, **ch)
            if alt == cfg:
                continue
            req = need(alt, options[-1])
            if req <= free:
                hints.append(f"{flag} (about {req:.1f} GiB)")
        msg = (
            f"convert: needs ~{need(cfg, options[-1]):.1f} GiB on {dev}, {free:.1f} GiB free. "
            f"Options: {'; '.join(hints or ['larger GPU'])}."
        )
        raise ActuatorRefusal(msg, code="out_of_memory", facts={"optimizer": options[-1]})
    micro = _micro_batches(dst, cfg, dev, chosen, free, has_qk)
    est = _mem_est(dst, cfg, chosen, micro, has_qk)
    if cfg.micro_batch > 0 and not fits(chosen, micro):
        hint = "larger GPU"
        for sz in range(cfg.micro_batch - 1, 0, -1):
            micro_map = {s: min(sz, getattr(cfg, f"{s}_batch")) for s in STAGES}
            req = need(cfg, chosen, micro_map)
            if req <= free:
                hint = f"--micro-batch {sz} (about {req:.1f} GiB)"
                break
        msg = (
            f"convert: --micro-batch {cfg.micro_batch} needs ~{_need_gib(est):.1f} GiB, "
            f"{free:.1f} GiB free. Options: {hint}."
        )
        raise ActuatorRefusal(msg, code="out_of_memory", facts={"micro": micro})
    return chosen, micro, est, free


def _stage_plan(cfg: ConvertConfig, n_lin: int, micro: dict[str, int]) -> list[dict[str, Any]]:
    rows = []
    for stage in STAGES:
        tokens = getattr(cfg, f"{stage}_tokens")
        if n_lin <= 0 or tokens <= 0:
            continue
        seq = getattr(cfg, f"{stage}_seq_len")
        batch = getattr(cfg, f"{stage}_batch")
        rows.append(
            {
                "stage": stage,
                "what": _WORDS[stage],
                "tokens": tokens,
                "seq_len": seq,
                "batch": batch,
                "tokens_per_step": seq * batch,
                "steps": max(1, math.ceil(tokens / (seq * batch))),
                "micro": micro.get(stage, 1),
            }
        )
    return rows


def inspect_config_and_plan(cfg: ConvertConfig) -> dict[str, Any]:
    """The conversion plan ``--dry-run`` prints, read from the model's config alone."""
    from transformers import AutoConfig

    dst, full, kind = _build_target_config(AutoConfig.from_pretrained(cfg.model), cfg)
    layer_types = list(dst.layer_types)
    linear = len(layer_types) - len(full)
    dev = _resolve_device(cfg.device)
    has_qk = kind.startswith("qwen3")
    fits: Any = True
    try:
        opt, micro, mem, free = _plan_memory(dst, cfg, dev, has_qk)
    except ActuatorRefusal as exc:
        fits = str(exc)
        opt = None
        free = _free_gib(dev)
        micro = dict(exc.facts.get("micro") or {})
        mem = _mem_est(dst, cfg, str(exc.facts.get("optimizer") or "adamw"), micro or None, has_qk)
    lengths = list(cfg.niah_lengths or passkey_lengths(dst.max_position_embeddings))
    return {
        "source_model": cfg.model,
        "source_model_type": kind,
        "target_model_type": "qwen3_5_text",
        "num_layers": len(layer_types),
        "num_full_attention_layers": len(full),
        "num_linear_attention_layers": linear,
        "full_attention_layers": list(full),
        "layer_types": layer_types,
        "full_attention_interval": fixed_interval(layer_types),
        "kv_cache_reduction_factor": round(len(layer_types) / len(full), 2) if full else None,
        "preset": cfg.preset,
        "stages": _stage_plan(cfg, linear, micro),
        "data": {
            "web": cfg.distill_data or DEFAULT_WEB_DATA,
            "chat": cfg.chat_data or DEFAULT_CHAT_DATA,
            "chat_share": cfg.chat_share,
        },
        "checks": {"chat_check_prompts": cfg.chat_check_prompts, "passkey_lengths": lengths},
        "device": str(dev),
        "optimizer": opt,
        "memory": mem,
        "free_gib": None if free is None else round(free, 2),
        "fits": fits,
        "block_spec": CONVERT_BLOCK_SPEC,
    }
