"""Deterministic run planner extending ``--dry-run`` with VRAM breakdown, opt-in auto-LR,
honest USD/ETA estimates, pre-spend cost refusal, and an optional lazy 2x2 device probe.

Pure stdlib + Pydantic at import time (ZERO top-level ``torch`` imports).
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from actuator.audit.spend import SpendLedger, UnknownPriceError
from actuator.recipes import hardware, memory
from actuator.recipes.schema import ApplianceRecipe, parse_recipe, training_defaults

__all__ = [
    "CALIBRATED_LR",
    "DEFAULT_EFFECTIVE_BATCH",
    "DEFAULT_LR_REFERENCE_BATCH",
    "MIN_AUTO_LR",
    "PLAN_SCHEMA",
    "RunPlan",
    "compute_auto_lr",
    "default_reference_batch",
    "plan_recipe",
    "probe_local_device",
    "resolve_auto_lr_recipe",
    "resolve_effective_learning_rate",
]

PLAN_SCHEMA = "actuator.plan/v1"
DEFAULT_LR_REFERENCE_BATCH = 8
"""Fallback reference effective batch size matching standard SFT/DPO/GRPO defaults (``2 * 4 == 8``)."""
DEFAULT_EFFECTIVE_BATCH: dict[str, int] = {
    "sft": 8,
    "dpo": 8,
    "orpo": 8,
    "kto": 8,
    "simpo": 8,
    "grpo": 8,
    "reward": 8,
    "reward_head": 64,
    "distill": 8,
    "self_distill": 8,
    "sdft": 8,
    "sdpo": 8,
    "mopd": 8,
    "cartridge": 8,
    "decision": 64,
    "router": 64,
    "embed": 16,
    "rerank": 16,
    "circuit_breaker": 4,
}
"""Per-method default effective batch size (``per_device_batch * grad_accum`` from
:func:`actuator.recipes.schema.training_defaults`) at which :data:`CALIBRATED_LR` is anchored."""
MIN_AUTO_LR = 1.0e-7
"""Lower floor for :func:`compute_auto_lr` so tiny single-sample batches never underflow LR."""
_GIB = float(memory.GIB)

CALIBRATED_LR: dict[str, float] = {
    "sft": 2.0e-4,
    "sft_lora": 2.0e-4,
    "sft_full": 2.0e-5,
    "dpo": 1.0e-5,
    "dpo_lora": 1.0e-5,
    "dpo_full": 1.0e-6,
    "orpo": 1.0e-5,
    "orpo_lora": 1.0e-5,
    "orpo_full": 1.0e-6,
    "kto": 1.0e-5,
    "kto_lora": 1.0e-5,
    "kto_full": 1.0e-6,
    "simpo": 1.0e-5,
    "simpo_lora": 1.0e-5,
    "simpo_full": 1.0e-6,
    "grpo": 5.0e-6,
    "grpo_lora": 5.0e-6,
    "grpo_full": 1.0e-6,
    "reward": 1.0e-4,
    "reward_lora": 1.0e-4,
    "reward_full": 1.0e-5,
    "reward_head": 1.0e-3,
    "distill": 1.5e-4,
    "distill_lora": 1.5e-4,
    "distill_full": 2.0e-5,
    "distill_on_policy": 1.0e-5,
    "distill_on_policy_lora": 1.0e-5,
    "distill_on_policy_full": 1.0e-6,
    "self_distill": 1.0e-5,
    "self_distill_lora": 1.0e-5,
    "self_distill_full": 1.0e-6,
    "sdft": 1.0e-5,
    "sdft_lora": 1.0e-5,
    "sdft_full": 1.0e-6,
    "sdpo": 5.0e-6,
    "sdpo_lora": 5.0e-6,
    "sdpo_full": 1.0e-6,
    "mopd": 1.0e-6,
    "mopd_lora": 1.0e-6,
    "mopd_full": 1.0e-6,
    "cartridge": 1.0e-2,
    "decision": 1.0e-3,
    "router": 1.0e-3,
    "embed": 1.0e-4,
    "embed_lora": 1.0e-4,
    "embed_full": 2.0e-5,
    "rerank": 1.0e-4,
    "rerank_lora": 1.0e-4,
    "rerank_full": 2.0e-5,
    "circuit_breaker": 1.0e-4,
}


def default_reference_batch(
    recipe_kind: str,
    *,
    lora: bool = True,
    on_policy: bool = False,
) -> int:
    """Return the calibrated reference effective batch size for ``recipe_kind``."""
    kind = str(recipe_kind or "sft").strip().lower()
    if kind in DEFAULT_EFFECTIVE_BATCH:
        return int(DEFAULT_EFFECTIVE_BATCH[kind])
    defaults = training_defaults(kind, lora=lora, on_policy=on_policy)
    per_dev = int(defaults["training.per_device_train_batch_size"][0])
    grad_acc = int(defaults["training.gradient_accumulation_steps"][0])
    return max(1, per_dev * grad_acc)


def _round_sig(value: float, sig: int = 3) -> float:
    if value == 0.0 or not math.isfinite(value):
        return value
    magnitude = math.floor(math.log10(abs(value)))
    decimals = sig - 1 - magnitude
    return round(value, decimals)


def _gib_opt(byte_count: int | None) -> float | None:
    if byte_count is None:
        return None
    return round(float(byte_count) / _GIB, 3)


def compute_auto_lr(
    recipe_kind: str,
    batch_size: int,
    base_lr: float | None = None,
    *,
    lora: bool = True,
    on_policy: bool = False,
    reference_batch: int | None = None,
    min_lr: float = MIN_AUTO_LR,
) -> float:
    """Opt-in square-root batch-size learning-rate scaling rounded to 3 significant figures.

    Computes ``max(min_lr, calibrated_lr[kind] * sqrt(batch_size / reference_batch))``.
    When ``reference_batch`` is omitted, anchors to each method's own default effective batch size
    (:data:`DEFAULT_EFFECTIVE_BATCH`, e.g. ``8`` for SFT/DPO/GRPO, ``16`` for embed/rerank, ``64``
    for specialist heads) so at the method's default batch size ``auto`` yields its exact
    calibrated default LR, scaling up/down cleanly by ``sqrt(batch_size / reference_batch)``.
    Strictly opt-in: callers invoke this only when ``lr_mode == "auto"``.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    ref_batch = (
        default_reference_batch(recipe_kind, lora=lora, on_policy=on_policy)
        if reference_batch is None
        else reference_batch
    )
    if isinstance(ref_batch, bool) or not isinstance(ref_batch, int) or ref_batch < 1:
        raise ValueError(f"reference_batch must be an integer >= 1, got {reference_batch!r}")
    if (
        isinstance(min_lr, bool)
        or not isinstance(min_lr, (int, float))
        or not math.isfinite(float(min_lr))
        or float(min_lr) < 0.0
    ):
        raise ValueError(f"min_lr must be a non-negative finite number, got {min_lr!r}")

    if base_lr is not None:
        if isinstance(base_lr, bool) or not isinstance(base_lr, (int, float)):
            raise ValueError(f"base_lr must be a positive finite number, got {base_lr!r}")
        calibrated = float(base_lr)
        if not math.isfinite(calibrated) or calibrated <= 0.0:
            raise ValueError(f"base_lr must be a positive finite number, got {base_lr!r}")
    else:
        kind = str(recipe_kind or "sft").strip().lower()
        mode_suffix = "lora" if lora else "full"
        lookup_keys: list[str] = []
        if kind == "distill" and on_policy:
            lookup_keys.append(f"distill_on_policy_{mode_suffix}")
            if lora:
                lookup_keys.append("distill_on_policy")
        lookup_keys.append(f"{kind}_{mode_suffix}")
        lookup_keys.append(kind)
        calibrated = next(
            (CALIBRATED_LR[k] for k in lookup_keys if k in CALIBRATED_LR),
            float(
                training_defaults(kind, lora=lora, on_policy=on_policy)["training.learning_rate"][0]
            ),
        )

    scaled = max(float(min_lr), calibrated * math.sqrt(float(batch_size) / float(ref_batch)))
    return _round_sig(scaled, 3)


def resolve_auto_lr_recipe(
    recipe: ApplianceRecipe,
    *,
    gpus: int | None = None,
) -> ApplianceRecipe:
    """Resolve ``training.learning_rate`` via :func:`compute_auto_lr` whenever
    ``training.lr_mode == 'auto'`` and ``training.learning_rate`` was not explicitly declared.

    Zero-torch shared helper called by ``recipes/pipeline.py``, ``adapters/trl/appliance.py``,
    and ``adapters/mlx/__init__.py`` so both pipeline runs and direct adapter callers get the
    exact same auto-scaled learning rate.
    """
    training = getattr(recipe, "training", None)
    if training is None or getattr(training, "lr_mode", "fixed") != "auto":
        return recipe
    if training.learning_rate is not None:
        return recipe
    settings = recipe.trainer_settings
    if gpus is None:
        try:
            world = max(1, int(os.environ.get("WORLD_SIZE", "1") or "1"))
        except ValueError:
            world = 1
    else:
        world = max(1, int(gpus))
    per_dev = int(settings.per_device_train_batch_size or 1)
    grad_acc = int(settings.gradient_accumulation_steps or 1)
    eff_batch = max(1, per_dev * grad_acc * world)
    on_policy = bool(getattr(training, "distill_on_policy", False)) or bool(
        recipe.transform.kind == "distill"
        and getattr(recipe.transform, "distillation_mode", None) == "on_policy"
    )
    auto_lr = compute_auto_lr(
        recipe.transform.kind,
        eff_batch,
        lora=recipe.lora is not None,
        on_policy=on_policy,
    )
    return recipe.model_copy(
        update={"training": training.model_copy(update={"learning_rate": auto_lr})}
    )


def resolve_effective_learning_rate(
    recipe: ApplianceRecipe,
    *,
    gpus: int | None = None,
) -> float:
    """Return the effective learning rate for ``recipe``, resolving ``lr_mode == 'auto'``."""
    resolved = resolve_auto_lr_recipe(recipe, gpus=gpus)
    return float(resolved.trainer_settings.learning_rate)


@dataclass(frozen=True)
class RunPlan:
    """Deterministic pre-run plan extending ``--dry-run``."""

    ok: bool
    refusal_reason: str | None
    recipe_id: str | None
    model: str
    transform_kind: str
    device: str
    gpus: int
    per_device_batch_size: int
    gradient_accumulation_steps: int
    effective_batch_size: int
    max_length: int
    compiled_steps: int | None
    estimated_tokens: int | None
    learning_rate: float
    lr_mode: str
    vram: dict[str, Any]
    cost: dict[str, Any]
    device_probe: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    schema: str = PLAN_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)


def _load_recipe(
    recipe_or_doc: ApplianceRecipe | Mapping[str, Any] | str | Path,
) -> ApplianceRecipe:
    if isinstance(recipe_or_doc, ApplianceRecipe):
        return recipe_or_doc
    if isinstance(recipe_or_doc, Mapping):
        return parse_recipe(dict(recipe_or_doc))
    path = Path(recipe_or_doc).expanduser()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path}: recipe YAML must be a mapping.")
    return parse_recipe(dict(raw))


def _resolve_card_and_room(
    mach: hardware.Machine,
    *,
    gpus: int,
    vram_limit_gb: float | None = None,
) -> tuple[int | None, int | None]:
    if mach.kind == "cuda":
        cards = hardware.training_cards(mach, max(1, gpus))
        valid = [c for c in cards if c is not None]
        if not valid:
            return None, None
        card_gib = hardware.apply_vram_cap_gib(min(valid), vram_limit_gb)
        if card_gib is None:
            return None, None
        card_bytes = int(card_gib * _GIB)
        return card_bytes, card_bytes
    if mach.kind == "mps":
        mem_gib = min(mach.gpu_memory_gib, default=None)
        if mem_gib is None:
            return None, None
        card_bytes = int(mem_gib * _GIB)
        return card_bytes, card_bytes
    return None, None


def plan_recipe(
    recipe_or_doc: ApplianceRecipe | Mapping[str, Any] | str | Path,
    *,
    model_config: Mapping[str, Any] | None = None,
    machine: hardware.Machine | None = None,
    dataset_rows: int | None = None,
    gpus: int = 1,
    lr_mode: str = "default",
    base_lr: float | None = None,
    gpu_hourly_usd: float | None = None,
    seconds_per_step: float | None = None,
    api_calls: int = 0,
    api_model: str | None = None,
    api_input_tokens_per_call: int = 0,
    api_output_tokens_per_call: int = 0,
    price_table: Mapping[str, Any] | None = None,
    max_cost_usd: float | None = None,
    strict_eval: bool = False,
    read_hub: bool = False,
    probe_device: bool = False,
) -> RunPlan:
    """Build a deterministic :class:`RunPlan` for ``recipe_or_doc`` without loading weights."""
    if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
        raise ValueError(f"gpus must be an integer >= 1, got {gpus!r}")
    if lr_mode not in ("default", "explicit", "auto"):
        raise ValueError(f"lr_mode must be 'default', 'explicit', or 'auto', got {lr_mode!r}")
    if dataset_rows is not None and (isinstance(dataset_rows, bool) or dataset_rows < 0):
        raise ValueError(f"dataset_rows must be >= 0, got {dataset_rows!r}")
    if seconds_per_step is not None and (
        isinstance(seconds_per_step, bool)
        or not math.isfinite(float(seconds_per_step))
        or float(seconds_per_step) <= 0.0
    ):
        raise ValueError(
            f"seconds_per_step must be a positive finite number, got {seconds_per_step!r}"
        )
    if gpu_hourly_usd is not None and (
        isinstance(gpu_hourly_usd, bool)
        or not math.isfinite(float(gpu_hourly_usd))
        or float(gpu_hourly_usd) < 0.0
    ):
        raise ValueError(
            f"gpu_hourly_usd must be a non-negative finite number, got {gpu_hourly_usd!r}"
        )
    if max_cost_usd is not None and (
        isinstance(max_cost_usd, bool)
        or not math.isfinite(float(max_cost_usd))
        or float(max_cost_usd) < 0.0
    ):
        raise ValueError(f"max_cost_usd must be a non-negative finite number, got {max_cost_usd!r}")

    recipe = _load_recipe(recipe_or_doc)
    mach = machine if machine is not None else hardware.detect()
    settings_view = recipe.trainer_settings
    kind = str(recipe.transform.kind)
    is_lora = recipe.lora is not None
    on_policy = bool(getattr(recipe.training, "distill_on_policy", False)) or bool(
        kind == "distill" and getattr(recipe.transform, "distillation_mode", None) == "on_policy"
    )

    per_device_batch = int(settings_view.per_device_train_batch_size)
    grad_accum = int(settings_view.gradient_accumulation_steps)
    effective_batch = per_device_batch * grad_accum * gpus
    max_length = int(settings_view.max_length)

    # Compiled steps and tokens
    compiled_steps: int | None = None
    notes: list[str] = []
    if recipe.budget is not None:
        if recipe.budget.steps is not None:
            compiled_steps = int(recipe.budget.steps)
        elif recipe.budget.epochs is not None and dataset_rows is not None:
            steps_per_epoch = max(1, math.ceil(dataset_rows / max(1, effective_batch)))
            compiled_steps = int(steps_per_epoch * int(recipe.budget.epochs))
        elif recipe.budget.epochs is not None:
            notes.append(
                "Compiled steps require dataset row count when budget is declared in epochs."
            )
    estimated_tokens = (
        compiled_steps * effective_batch * max_length if compiled_steps is not None else None
    )

    # Learning rate: NEVER mutate default LR unless lr_mode == "auto"
    explicit_lr = getattr(recipe.training, "learning_rate", None)
    recipe_auto = getattr(recipe.training, "lr_mode", "fixed") == "auto"
    if lr_mode == "auto" or (lr_mode == "default" and recipe_auto and explicit_lr is None):
        effective_lr = compute_auto_lr(
            kind,
            effective_batch,
            base_lr=base_lr,
            lora=is_lora,
            on_policy=on_policy,
        )
        effective_lr_mode = "auto"
    elif explicit_lr is not None:
        effective_lr = float(explicit_lr)
        effective_lr_mode = "explicit"
    else:
        effective_lr = float(settings_view.learning_rate)
        effective_lr_mode = "default"

    # VRAM estimation via memory.estimate() + hardware.judge()
    vram_info: dict[str, Any] = {
        "weights_gib": None,
        "optimizer_gib": None,
        "gradients_gib": None,
        "activations_gib": None,
        "overhead_gib": None,
        "frozen_gib": None,
        "scoring_gib": None,
        "peak_gib": None,
        "floor_gib": None,
        "host_ram_gib": None,
        "ssd_mmap_gib": None,
        "route": None,
        "fit": "not_checked",
        "low_memory_gib": None,
        "available_gib": None,
        "unavailable_reason": None,
    }
    try:
        cfg = (
            dict(model_config)
            if model_config is not None
            else memory.read_config(
                recipe.model,
                read_hub=read_hub,
                gguf_file=getattr(recipe, "gguf_file", None),
            )
        )
        mem_settings = memory.settings_of(
            recipe,
            strict_eval=strict_eval,
            device=mach.kind,
            read_hub=read_hub,
        )
        loaded_settings = memory.as_loaded(cfg, mem_settings)
        est = memory.estimate(cfg, loaded_settings)
        card_bytes, room_bytes = _resolve_card_and_room(
            mach,
            gpus=gpus,
            vram_limit_gb=getattr(settings_view, "vram_limit_gb", None),
        )
        vram_info.update(
            {
                "dtype": est.dtype,
                "weights_gib": _gib_opt(est.weights),
                "optimizer_gib": _gib_opt(est.optimizer),
                "gradients_gib": _gib_opt(est.gradients),
                "activations_gib": _gib_opt(est.activations),
                "overhead_gib": _gib_opt(est.overhead),
                "frozen_gib": _gib_opt(est.frozen),
                "scoring_gib": _gib_opt(est.scoring),
                "peak_gib": _gib_opt(est.peak),
                "floor_gib": _gib_opt(est.floor),
                "host_ram_gib": _gib_opt(est.host_ram_bytes),
                "ssd_mmap_gib": _gib_opt(est.ssd_mmap_bytes),
                "available_gib": _gib_opt(room_bytes),
            }
        )
        if card_bytes is not None and room_bytes is not None:
            judged = hardware.judge(cfg, loaded_settings, card_bytes, room_bytes, processes=gpus)
            vram_info["fit"] = judged.fit
            vram_info["route"] = judged.here.route
            vram_info["per_gpu_need_gib"] = _gib_opt(
                judged.here.floor if judged.here.need is None else judged.here.need
            )
            if judged.low is not None:
                vram_info["low_memory_gib"] = _gib_opt(
                    judged.low.floor if judged.low.need is None else judged.low.need
                )
        else:
            share = memory.share(est, gpus, None)
            vram_info["route"] = share.route
            vram_info["per_gpu_need_gib"] = _gib_opt(
                share.floor if share.need is None else share.need
            )
    except memory.Unavailable as exc:
        vram_info["unavailable_reason"] = str(exc)
        notes.append(f"VRAM estimate unavailable: {exc}")

    # Honest ETA & USD calculation (never fabricate prices!)
    cost_notes: list[str] = []
    estimated_seconds: float | None = None
    if seconds_per_step is not None and compiled_steps is not None:
        estimated_seconds = round(float(seconds_per_step) * compiled_steps, 3)
    else:
        cost_notes.append(
            "ETA is unknown without an explicit seconds_per_step measurement; not fabricated."
        )

    estimated_gpu_usd: float | None = None
    if gpu_hourly_usd is None:
        cost_notes.append(
            "GPU USD is omitted (null) because --gpu-hourly-usd was not supplied; never fabricated."
        )
    elif estimated_seconds is None:
        cost_notes.append(
            "GPU USD is omitted (null) because compiled steps or seconds_per_step is unknown."
        )
    else:
        estimated_gpu_usd = round((estimated_seconds / 3600.0) * float(gpu_hourly_usd) * gpus, 6)

    estimated_api_usd: float | None = 0.0
    ok = True
    refusal_reason: str | None = None

    if api_calls > 0:
        if not api_model:
            estimated_api_usd = None
            cost_notes.append("API USD is omitted (null): api_calls > 0 without api_model.")
            if max_cost_usd is not None:
                ok = False
                refusal_reason = "unknown_api_price"
        else:
            ledger = SpendLedger(max_cost_usd=max_cost_usd, price_table=price_table)
            try:
                price = ledger.resolve_price(api_model)
                if price is None:
                    if max_cost_usd is not None:
                        raise UnknownPriceError(
                            f"Unknown pricing for planned API model {api_model!r}."
                        )
                    estimated_api_usd = None
                    cost_notes.append(
                        f"API USD is omitted (null): no declared pricing for {api_model!r}."
                    )
                else:
                    total_in = int(api_calls) * max(0, int(api_input_tokens_per_call))
                    total_out = int(api_calls) * max(0, int(api_output_tokens_per_call))
                    estimated_api_usd = round(price.cost_usd(total_in, total_out), 6)
            except UnknownPriceError as exc:
                estimated_api_usd = None
                ok = False
                refusal_reason = "unknown_api_price"
                cost_notes.append(str(exc))

    # Combine total USD honestly
    known_parts = [p for p in (estimated_gpu_usd, estimated_api_usd) if p is not None]
    if estimated_gpu_usd is None and api_calls == 0:
        estimated_total_usd: float | None = None
    elif known_parts and not (api_calls > 0 and estimated_api_usd is None):
        estimated_total_usd = round(sum(known_parts), 6)
    else:
        estimated_total_usd = None

    # Pre-spend refusal check
    if (
        ok
        and max_cost_usd is not None
        and estimated_total_usd is not None
        and estimated_total_usd > float(max_cost_usd) + 1e-12
    ):
        ok = False
        refusal_reason = "planned_cost_exceeds_max_cost_usd"
        cost_notes.append(
            (
                f"Planned cost ${estimated_total_usd:.6f} exceeds --max-cost-usd=$"
                f"{float(max_cost_usd):.6f}."
            )
        )

    probe_result: dict[str, Any] | None = None
    if probe_device:
        probe_result = probe_local_device(device=mach.kind)

    cost_info: dict[str, Any] = {
        "estimated_seconds": estimated_seconds,
        "gpu_hourly_usd": gpu_hourly_usd,
        "estimated_gpu_usd": estimated_gpu_usd,
        "estimated_api_usd": estimated_api_usd,
        "estimated_total_usd": estimated_total_usd,
        "max_cost_usd": max_cost_usd,
        "notes": cost_notes,
    }

    return RunPlan(
        ok=ok,
        refusal_reason=refusal_reason,
        recipe_id=recipe.run.id if recipe.run is not None else None,
        model=recipe.model,
        transform_kind=kind,
        device=mach.kind,
        gpus=gpus,
        per_device_batch_size=per_device_batch,
        gradient_accumulation_steps=grad_accum,
        effective_batch_size=effective_batch,
        max_length=max_length,
        compiled_steps=compiled_steps,
        estimated_tokens=estimated_tokens,
        learning_rate=effective_lr,
        lr_mode=effective_lr_mode,
        vram=vram_info,
        cost=cost_info,
        device_probe=probe_result,
        notes=notes,
    )


def probe_local_device(device: str | None = None) -> dict[str, Any]:
    """Optional lazy 2x2 SGD forward+backward+step smoke probe.

    NEVER called on import or default dry-run; only executes when explicitly requested.
    """
    started = time.perf_counter()
    try:
        import torch
    except ImportError as exc:
        return {
            "ok": False,
            "device": device or "unknown",
            "error": f"PyTorch is not installed: {exc}",
        }

    try:
        if device is None:
            if torch.cuda.is_available():
                target = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                target = "mps"
            else:
                target = "cpu"
        else:
            target = str(device).strip().lower()

        dev = torch.device(target)
        gen = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randn((2, 2), generator=gen, dtype=torch.float32).to(dev)
        y = torch.randn((2, 2), generator=gen, dtype=torch.float32).to(dev)
        layer = torch.nn.Linear(2, 2, bias=True).to(dev)
        opt = torch.optim.SGD(layer.parameters(), lr=0.1)

        pred_before = layer(x)
        loss_before = torch.nn.functional.mse_loss(pred_before, y)
        loss_before_val = float(loss_before.detach().cpu().item())

        opt.zero_grad()
        loss_before.backward()
        opt.step()

        with torch.no_grad():
            loss_after_val = float(torch.nn.functional.mse_loss(layer(x), y).detach().cpu().item())

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "ok": math.isfinite(loss_before_val) and math.isfinite(loss_after_val),
            "device": str(dev),
            "loss_before": round(loss_before_val, 6),
            "loss_after": round(loss_after_val, 6),
            "elapsed_ms": elapsed_ms,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "device": device or "unknown",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
        }
