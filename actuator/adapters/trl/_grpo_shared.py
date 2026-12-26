"""What the GRPO trainers share: advantages, the off-policy loss, and LoRA files for vLLM."""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.schema import ASYNC_DEFAULT_LOSS, ASYNC_LOSSES, TRL_GRPO_LOSSES
from actuator.runtime.vllm_server import round_vllm_lora_rank


def slug_name(raw: str | None, limit: int = 64, default: str = "item", *, sep: str = "-") -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]", sep, (raw or "").strip()).strip("-_")
    return clean[:limit] or default


def resolve_off_policy_loss_type(args: dict[str, Any], default: str = ASYNC_DEFAULT_LOSS) -> str:
    loss = str(args.pop("loss_type", default)).strip().lower()
    if loss in TRL_GRPO_LOSSES:
        args["loss_type"] = loss
    return loss


def record_off_policy_metrics(
    logged: Any, metrics: dict[str, float], *, plain: tuple[str, ...] = ()
) -> None:
    for name, value in metrics.items():
        logged[name if name in plain else f"async/{name}"].append(value)


def run_async(value: Any) -> Any:
    """``value``, awaited first when a function handed back a coroutine."""
    if not inspect.isawaitable(value):
        return value
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    async def finish() -> Any:
        return await value

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(finish())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, finish()).result()


@dataclass(frozen=True)
class OffPolicyLossConfig:
    """One of :data:`ASYNC_LOSSES` and the ratio band it masks or clips at."""

    loss_type: str = "icepop"
    ratio_low: float = 0.5
    ratio_high: float = 2.0
    max_importance_ratio: float = 10.0
    beta: float = 0.0
    seq_veto_threshold: float = 1e-4
    ipo_eps: float = 0.2


def build_off_policy_loss_config(
    args: Any, loss_type: str, *, seq_veto_threshold: float = 1e-4
) -> OffPolicyLossConfig:
    """The loss ``loss_type`` names, with TRL's own ``epsilon``, ``beta`` and ratio-cap settings."""
    name = loss_type if loss_type in ASYNC_LOSSES else "icepop"
    band = {}
    if name not in ("icepop", "ipo"):
        low = args.epsilon or 0.2
        band = {"ratio_low": max(1e-6, 1.0 - low), "ratio_high": 1.0 + (args.epsilon_high or low)}
    cap = args.vllm_importance_sampling_clip_max
    return OffPolicyLossConfig(
        loss_type=name,
        max_importance_ratio=cap if cap and cap > 0 else 10.0,
        beta=float(getattr(args, "beta", 0.0) or 0.0),
        seq_veto_threshold=seq_veto_threshold,
        **band,
    )


def group_advantages(
    rewards: Sequence[float], *, scale: str = "group", eps: float = 1e-6
) -> list[float]:
    """Each reward less its group's mean, over the group's spread; an unscored one gets 0."""
    scored = [r for r in rewards if math.isfinite(r)]
    if not scored:
        return [0.0] * len(rewards)
    mean, spread = mean_and_std(scored)
    if len(scored) == 1:
        spread = 1.0
    if scale == "none":
        eps = 0.0
        spread = 1.0
    elif spread < eps:
        return [0.0] * len(rewards)
    return [(r - mean) / (spread + eps) if math.isfinite(r) else 0.0 for r in rewards]


def mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))


def rollout_drift(
    logps: Any, sampled: Any, mask: Any, veto_threshold: float = 0.0
) -> tuple[Any, dict[str, float]]:
    """How far the policy moved since sampling each row, and the rows still fit to train on."""
    import torch

    gap = logps.detach().float() - sampled.detach().float()
    finite = torch.isfinite(gap)
    bad = mask & ~finite
    if veto_threshold > 0.0:
        bad |= mask & (gap < math.log(veto_threshold))
    dropped = bad.any(dim=1)
    gap = torch.where(mask & finite, gap, 0.0)
    count = (mask & finite).sum().clamp(min=1)
    near = gap.clamp(-20.0, 20.0)
    metrics = {
        "kl_sample_train": (torch.expm1(near) - near).sum() / count,
        "mismatch_mean": gap.abs().sum() / count,
        "mismatch_max": gap.abs().max(),
        "pre_rs_token_count": mask.sum().float(),
        "veto_seq_count": dropped.sum().float(),
        "veto_seq_fraction": dropped.float().mean(),
    }
    return ~dropped, dict(zip(metrics, torch.stack(list(metrics.values())).tolist(), strict=True))


def compute_off_policy_loss(
    logps: Any,
    sampled: Any,
    advantages: Any,
    mask: Any,
    config: OffPolicyLossConfig,
    *,
    normalizer: Any,
    ref_logps: Any = None,
) -> tuple[Any, dict[str, float]]:
    """The policy loss over ``mask``'s tokens divided by ``normalizer``, and what it did to them.

    ``logps`` and ``sampled`` are (rows, tokens) log-probabilities now and at sampling time.
    """
    import torch

    mask = mask.bool()
    kept, drift = rollout_drift(logps, sampled, mask, config.seq_veto_threshold)
    used = mask & kept.unsqueeze(1)
    if not used.any():
        nothing = torch.nan_to_num(logps, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0
        stats = {"is_masked": 1.0, "is_clipped": 0.0, "mean_ratio": 1.0}
        return nothing, {**stats, "mismatch_kl": drift["kl_sample_train"], **drift}
    adv = advantages.unsqueeze(1).expand_as(logps)[used]
    new = logps[used]
    gap = new - sampled[used]
    moved = gap.detach()
    cap = math.log(max(config.max_importance_ratio, 1.0))
    ratio = torch.exp(moved.clamp(max=cap) + gap - moved)
    low = config.ratio_low
    high = config.ratio_high
    outside = (moved < math.log(low)) | (moved > math.log(high))
    masked = clipped = torch.zeros_like(outside)
    if config.loss_type == "icepop":
        masked = outside
        loss = -adv * ratio
    elif config.loss_type == "ipo":
        masked = (new.detach().exp() - sampled[used].exp()).abs() > config.ipo_eps
        loss = -adv * ratio
    elif config.loss_type == "cispo":
        clipped = outside
        loss = -adv * moved.exp().clamp(low, high) * new
    else:
        clipped = ((adv > 0) & (ratio > high)) | ((adv < 0) & (ratio < low))
        loss = -torch.minimum(adv * ratio, adv * ratio.clamp(low, high))
    total = (loss * ~masked).sum() / normalizer
    near = moved.clamp(-20.0, 20.0)
    stats = {
        "is_masked": masked.float().mean(),
        "is_clipped": clipped.float().mean(),
        "mismatch_kl": (torch.expm1(near) - near).mean(),
        "mean_ratio": moved.clamp(-10.0, 10.0).exp().mean(),
    }
    if config.beta > 0.0 and ref_logps is not None:
        away = ref_logps[used] - new
        near = away.clamp(max=2.0)  # past 2 the divergence goes on along its tangent
        kl = torch.expm1(near) - near + math.expm1(2.0) * (away - near)
        total = total + config.beta * kl.sum() / normalizer
        stats["kl"] = kl.detach().mean()
    values = torch.stack([v.float() for v in stats.values()]).tolist()
    return total, {**dict(zip(stats, values, strict=True)), **drift}


def validate_lora_for_vllm(model: Any) -> int:
    """The rank vLLM must allow for the active adapter; a refusal when it cannot serve it."""
    from trl.trainer.async_grpo_trainer import validate_lora_for_vllm_sync

    try:
        config = validate_lora_for_vllm_sync(model)
    except ValueError as exc:
        raise ActuatorRefusal(f"vLLM cannot serve LoRA: {exc}", code="compat_conflict") from exc
    rank = max(config.r, *(config.rank_pattern or {}).values(), 1)
    round_vllm_lora_rank(rank)
    return rank


def load_checked_lora_adapter(
    load: Callable[[str, str], Any], name: str, folder: str | Path
) -> Any:
    """Have vLLM load the adapter in ``folder``, refusing one that changed while it was read."""
    from actuator.io.safe_tree import compute_tree_manifest

    written = compute_tree_manifest(folder, label="adapter")
    out = load(name, str(folder))
    if compute_tree_manifest(folder, label="adapter") != written:
        raise ActuatorRefusal(f"Adapter in {folder} mutated during vLLM load.", code="refused")
    return out


def save_active_adapter_only(model: Any, folder: str | Path) -> Path:
    """Save the adapter being trained, without the frozen reference beside it."""
    active = model.active_adapters[0]
    name = "default" if active == "reference" else active
    model.save_pretrained(str(folder), selected_adapters=[name])
    return Path(folder)


def write_gguf_manifest(model: Any, folder: Path) -> bool:
    """Save beside an adapter which packed GGUF it was trained on; ``False`` when it was not."""
    from actuator.adapters.trl.fastpath._patch import base_of

    manifest = getattr(base_of(model), "_actuator_gguf_manifest", None)
    if manifest is not None:
        from actuator.compress._gguf_contracts import write_gguf_base_manifest

        write_gguf_base_manifest(folder, manifest)
    return manifest is not None
