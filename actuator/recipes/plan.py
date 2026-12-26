"""``actuator train --plan``: what a run holds in memory, its learning rate, time and cost."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from actuator.audit.spend import SpendLedger
from actuator.recipes import hardware, memory
from actuator.recipes.schema import ApplianceRecipe, load_recipe, parse_recipe

PLAN_SCHEMA = "actuator.plan/v1"
MIN_AUTO_LR = 1.0e-7
_UNSET: Any = object()
_PLAN_OPTIONS = frozenset(
    {
        "model_config",
        "lr_mode",
        "base_lr",
        "api_calls",
        "api_model",
        "api_input_tokens_per_call",
        "api_output_tokens_per_call",
        "price_table",
        "probe_device",
    }
)
_VRAM_FIELDS = {
    "weights_gib": "weights",
    "optimizer_gib": "optimizer",
    "gradients_gib": "gradients",
    "activations_gib": "activations",
    "overhead_gib": "overhead",
    "frozen_gib": "frozen",
    "scoring_gib": "scoring",
    "peak_gib": "peak",
    "floor_gib": "floor",
    "host_ram_gib": "host_ram",
    "ssd_mmap_gib": "ssd_mmap",
}


def _gib(size: int | None) -> float | None:
    return None if size is None else round(size / memory.GIB, 3)


# The learning rate of a batch


def _rows_a_step(settings: Any, gpus: int) -> int:
    each = (settings.per_device_train_batch_size or 1) * (settings.gradient_accumulation_steps or 1)
    return max(1, each * gpus)


def auto_rate(
    recipe: ApplianceRecipe, gpus: int, *, base_lr: float | None = None
) -> tuple[float, str]:
    """The method's usual rate scaled by the square root of the batch, and the sum in words."""
    usual = {path: value for path, (value, _) in recipe.defaults.items()}
    set_at = usual["training.per_device_train_batch_size"]
    set_at *= usual["training.gradient_accumulation_steps"]
    batch = _rows_a_step(recipe.trainer_settings, gpus)
    base = float(base_lr) if base_lr is not None else usual["training.learning_rate"]
    rate = max(MIN_AUTO_LR, base * math.sqrt(batch / set_at))
    rate = round(rate, 2 - math.floor(math.log10(rate)))
    return rate, f"--lr-mode auto: {base:g} x sqrt({batch} rows a step / {set_at})"


def resolve_auto_lr_recipe(recipe: ApplianceRecipe, *, gpus: int | None = None) -> ApplianceRecipe:
    """``recipe`` with its learning rate filled in when ``lr_mode: auto`` leaves it open."""
    said = recipe.training
    if said is None or said.lr_mode != "auto" or said.learning_rate is not None:
        return recipe
    gpus = gpus or int(os.environ.get("WORLD_SIZE", "1"))
    training = said.model_copy(update={"learning_rate": auto_rate(recipe, gpus)[0]})
    return recipe.model_copy(update={"training": training})


@dataclass(frozen=True)
class RunPlan:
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
    max_length: int | None
    compiled_steps: int | None
    estimated_tokens: int | None
    learning_rate: float | None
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


def _memory(found: hardware.Fit) -> dict[str, Any]:
    known = {
        "fit": found.verdict,
        "available_gib": _gib(found.card),
        "unavailable_reason": None,
    }
    if found.estimate is None:
        return {
            **dict.fromkeys(_VRAM_FIELDS),
            "per_gpu_need_gib": None,
            "low_memory_gib": None,
            "dtype": None,
            "route": None,
            **known,
            "unavailable_reason": found.unknown or found.reason or None,
        }
    here = found.here or memory.share(found.estimate, found.gpus, None, offload=found.offload)
    low = found.levers().get("low-memory") if found.here is not None else None
    low = low and found.way("low-memory", low)
    return {
        **{name: _gib(getattr(found.estimate, term)) for name, term in _VRAM_FIELDS.items()},
        "per_gpu_need_gib": _gib(here.need),
        "low_memory_gib": _gib(low.need) if low else None,
        "dtype": found.estimate.dtype,
        "route": here.route,
        **known,
    }


def _api_cost(
    options: Mapping[str, Any], max_cost_usd: float | None
) -> tuple[float | None, str | None, list[str]]:
    calls = options.get("api_calls", 0)
    if isinstance(calls, bool) or not isinstance(calls, int) or calls < 0:
        raise ValueError(f"api_calls must be a non-negative integer, got {calls!r}")
    if calls == 0:
        return 0.0, None, []
    model = options.get("api_model")
    if not model:
        reason = "unknown_api_price" if max_cost_usd is not None else None
        return None, reason, ["API USD is omitted (null): api_calls > 0 without api_model."]
    ledger = SpendLedger(max_cost_usd=max_cost_usd, price_table=options.get("price_table"))
    price = ledger.resolve_price(str(model))
    if price is None:
        reason = "unknown_api_price" if max_cost_usd is not None else None
        return None, reason, [f"API USD is omitted (null): no declared pricing for {model!r}."]
    in_tok = calls * max(0, int(options.get("api_input_tokens_per_call", 0)))
    out_tok = calls * max(0, int(options.get("api_output_tokens_per_call", 0)))
    return round(price.cost_usd(in_tok, out_tok), 6), None, []


def _cost(
    steps: int | None,
    gpus: int,
    each_s: float | None,
    hourly: float | None,
    most: float | None,
    options: Mapping[str, Any] = (),
) -> tuple[dict[str, Any], str | None]:
    """The time and money of a run, as far as it is told what a step takes and an hour costs, and
    any refusal reason when it exceeds the declared budget."""
    opts = dict(options) if not isinstance(options, Mapping) else options
    said: list[str] = []
    seconds = gpu_usd = None
    if each_s is None or steps is None:
        said.append("ETA is unknown without an explicit seconds_per_step measurement.")
    else:
        seconds = round(each_s * steps, 3)
    if hourly is None:
        said.append("GPU USD is omitted (null) because --gpu-hourly-usd was not supplied.")
    elif seconds is None:
        said.append("GPU USD is omitted (null) because the steps or seconds_per_step is unknown.")
    else:
        gpu_usd = round(seconds / 3600.0 * hourly * gpus, 6)
    api_usd, refusal, api_notes = _api_cost(opts, most)
    said.extend(api_notes)
    calls = int(opts.get("api_calls", 0) or 0)
    parts = [p for p in (gpu_usd, api_usd) if p is not None]
    if gpu_usd is None and calls == 0:
        total = None
    elif parts and not (calls > 0 and api_usd is None):
        total = round(sum(parts), 6)
    else:
        total = None
    if refusal is None and None not in (most, total) and total > most + 1e-12:
        refusal = "planned_cost_exceeds_max_cost_usd"
        said.append(f"Planned cost ${total:.6f} exceeds --max-cost-usd=${most:.6f}.")
    known = {
        "estimated_seconds": seconds,
        "gpu_hourly_usd": hourly,
        "estimated_gpu_usd": gpu_usd,
        "estimated_api_usd": api_usd,
    }
    return {**known, "estimated_total_usd": total, "max_cost_usd": most, "notes": said}, refusal


def probe_local_device(device: str | None = None) -> dict[str, Any]:
    """Optional lazy 2x2 SGD forward+backward+step smoke probe (never runs on import)."""
    started = time.perf_counter()
    try:
        import torch
    except ImportError as exc:
        return {"ok": False, "device": device or "unknown", "error": f"PyTorch missing: {exc}"}
    try:
        if device is None:
            has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            target = "cuda" if torch.cuda.is_available() else "mps" if has_mps else "cpu"
        else:
            target = str(device).strip().lower()
        dev = torch.device(target)
        gen = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randn((2, 2), generator=gen, dtype=torch.float32).to(dev)
        y = torch.randn((2, 2), generator=gen, dtype=torch.float32).to(dev)
        layer = torch.nn.Linear(2, 2, bias=True).to(dev)
        opt = torch.optim.SGD(layer.parameters(), lr=0.1)
        loss_before = torch.nn.functional.mse_loss(layer(x), y)
        before = float(loss_before.detach().cpu().item())
        opt.zero_grad()
        loss_before.backward()
        opt.step()
        with torch.no_grad():
            after = float(torch.nn.functional.mse_loss(layer(x), y).detach().cpu().item())
        return {
            "ok": True,
            "device": target,
            "loss_before": before,
            "loss_after": after,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
        }
    except Exception as exc:
        return {
            "ok": False,
            "device": device or "unknown",
            "error": f"{type(exc).__name__}: {exc}",
        }


def plan_recipe(
    recipe_or_doc: ApplianceRecipe | Mapping[str, Any] | str | Path = _UNSET,
    *,
    machine: hardware.Machine | None = None,
    dataset_rows: int | None = None,
    gpus: int = 1,
    gpu_hourly_usd: float | None = None,
    seconds_per_step: float | None = None,
    max_cost_usd: float | None = None,
    strict_eval: bool = False,
    read_hub: bool = False,
    **options: Any,
) -> RunPlan:
    """Work out a run before it starts, without loading weights; unknowns stay ``None``."""
    has_recipe = "recipe" in options
    given_recipe = options.pop("recipe", _UNSET)
    if recipe_or_doc is not _UNSET and has_recipe:
        raise TypeError("plan_recipe() got multiple values for argument 'recipe_or_doc'")
    recipe = given_recipe if has_recipe else recipe_or_doc
    if recipe is _UNSET or recipe is None:
        raise TypeError("plan_recipe() missing 1 required argument: 'recipe_or_doc'")
    unknown = sorted(set(options) - _PLAN_OPTIONS)
    if unknown:
        raise TypeError(f"plan_recipe() got unexpected keyword argument(s): {', '.join(unknown)}")
    lr_mode = options.get("lr_mode", "default")
    if lr_mode not in ("default", "explicit", "auto"):
        raise ValueError(f"lr_mode must be 'default', 'explicit', or 'auto', got {lr_mode!r}")
    base_lr = options.get("base_lr")
    for name, value, least in (
        ("gpus", gpus, 1),
        ("dataset_rows", dataset_rows, 0),
        ("base_lr", base_lr, 1e-12),
        ("seconds_per_step", seconds_per_step, 1e-9),
        ("gpu_hourly_usd", gpu_hourly_usd, 0),
        ("max_cost_usd", max_cost_usd, 0),
    ):
        if value is not None and (
            isinstance(value, bool) or not (math.isfinite(value) and value >= least)
        ):
            raise ValueError(f"{name} must be a finite number of at least {least:g}, got {value!r}")
    if isinstance(recipe, Mapping):
        recipe = parse_recipe(recipe)
    elif not isinstance(recipe, ApplianceRecipe):
        recipe = load_recipe(recipe)
    machine = machine or hardware.detect()
    s = recipe.trainer_settings
    batch = _rows_a_step(s, gpus)
    notes: list[str] = []
    steps = recipe.budget and recipe.budget.steps
    if steps is None and recipe.budget and recipe.budget.epochs:
        if dataset_rows is None:
            notes.append("The steps of a budget in epochs are counted from the dataset's rows.")
        else:
            steps, _ = recipe.steps_over(dataset_rows, processes=gpus)
    stated = recipe.training is not None and recipe.training.learning_rate is not None
    if lr_mode == "auto" or (lr_mode == "default" and s.lr_mode == "auto" and not stated):
        effective_lr = auto_rate(recipe, gpus, base_lr=base_lr)[0]
        effective_lr_mode = "auto"
    elif stated or (lr_mode == "explicit" and base_lr is not None):
        effective_lr = (
            float(base_lr) if (lr_mode == "explicit" and base_lr is not None) else s.learning_rate
        )
        effective_lr_mode = "explicit"
    else:
        effective_lr = s.learning_rate
        effective_lr_mode = "default"
    vram = _memory(
        hardware.fit(
            recipe,
            machine,
            gpus=gpus,
            config=options.get("model_config"),
            strict=strict_eval,
            read_hub=read_hub,
        )
    )
    why = vram["unavailable_reason"]
    if why:
        notes.append(f"VRAM estimate unavailable: {why}")
    cost, refusal = _cost(steps, gpus, seconds_per_step, gpu_hourly_usd, max_cost_usd, options)
    probe = probe_local_device(machine.kind) if options.get("probe_device") else None
    return RunPlan(
        ok=refusal is None,
        refusal_reason=refusal,
        recipe_id=recipe.run.id,
        model=recipe.model,
        transform_kind=recipe.transform.kind,
        device=machine.kind,
        gpus=gpus,
        per_device_batch_size=s.per_device_train_batch_size,
        gradient_accumulation_steps=s.gradient_accumulation_steps,
        effective_batch_size=batch,
        max_length=s.max_length,
        compiled_steps=steps,
        estimated_tokens=steps * batch * s.max_length if steps and s.max_length else None,
        learning_rate=effective_lr,
        lr_mode=effective_lr_mode,
        vram=vram,
        cost=cost,
        device_probe=probe,
        notes=notes,
    )
