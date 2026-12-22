"""Model fit judgement, default model selection, and vLLM memory checks."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from typing import Any

from actuator.recipes.hardware.detect import (
    _GIB,
    _WORDS,
    Machine,
    detect,
    mac_room,
    spill_bound,
    training_cards,
    vram_limit_gib,
)

TRL_VLLM_SHARE = 0.3
UNSLOTH_VLLM_SHARE = 0.5
SERVER_VLLM_SHARE = 0.80
_VLLM_HARNESS_FITS_OPTIONS = frozenset(
    {"gpu_memory_utilization", "graph_overhead_bytes", "sleep_wake_1gpu", "read_hub"}
)


def _listed() -> list[dict[str, Any]]:
    return list(
        json.loads(resources.files("actuator.ui").joinpath("models.json").read_text()).get(
            "models", ()
        )
    )


def _spec(entry: Mapping[str, Any]) -> str:
    return f"{entry['id']}@{entry['revision']}" if entry.get("revision") else str(entry["id"])


def _candidates(machine: Machine) -> list[dict[str, Any]]:
    return sorted(
        (e for e in _listed() if machine.kind in e.get("hardware", ())),
        key=lambda e: e.get("parameters", 0),
        reverse=True,
    )


def _row(entry: Mapping[str, Any], fit: str, peak: float | None, reason: str) -> dict[str, Any]:
    from actuator.recipes import memory

    return {
        "id": entry["id"],
        "revision": entry["revision"],
        "fit": fit,
        "peak_gib": None if peak is None else round(peak, 1),
        "reason": reason,
        "downloaded": memory.downloaded(_spec(entry)),
    }


def _trains(row: Mapping[str, Any], kind: str | None) -> bool:
    from actuator.recipes import memory

    try:
        config = memory.read_config(_spec(row))
    except memory.Unavailable:
        return True
    from actuator.adapters.loading import trains

    return trains(config, kind) is not False


def _parsed(document: Mapping[str, Any]) -> Any:
    from actuator.recipes import memory
    from actuator.recipes.schema import RecipeValidationError, parse_recipe

    try:
        return parse_recipe(document)
    except RecipeValidationError as exc:
        raise memory.Unavailable(f"the recipe does not validate: {exc}") from None


def default_model(
    machine: Machine,
    document: Mapping[str, Any] | None = None,
    *,
    processes: int = 1,
    strict_eval: bool = False,
    plain: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Return ``(models.json entry, why)`` for the largest listed model fitting ``machine``."""
    words = _WORDS[machine.kind]
    kind = ((document or {}).get("transform") or {}).get("kind")
    judged = [
        (row, whole)
        for row, whole in _fits(machine, document, processes, strict_eval=strict_eval)
        if _trains(row, kind)
    ]
    listed = [row for row, _ in judged]
    here = {"mps": "this Mac", "cuda": "this computer's graphics card", "cpu": "this computer"}[
        machine.kind
    ]
    if not listed:
        return None, (
            "Actuator lists no model for this computer that can train these examples; choose one."
            if plain
            else f"Actuator lists no model for {words} that can train these examples; choose one "
            "(--model owner/repo@revision, a Hugging Face model, pinned, or a local model directory)"
        )
    entries = {e["id"]: e for e in _candidates(machine)}
    smallest = entries[listed[-1]["id"]]
    other = "--model owner/repo@revision trains another"
    if machine.kind == "cpu":
        return smallest, (
            "The smallest model Actuator lists, since this computer trains on its processor."
            if plain
            else f"the smallest of the models Actuator lists for {words}; {other}"
        )
    for index, (row, whole) in enumerate(judged):
        if row["fit"] == "fits" and whole:
            if plain:
                return entries[row["id"]], (
                    f"The largest model Actuator lists whose training, by the memory estimate, "
                    f"fits {here} (about {row['peak_gib']:g} GiB)."
                )
            floor = [r["id"] for r, w in judged[:index] if r["fit"] == "fits" and not w]
            passed = (
                f" ({', '.join(floor)}, larger, {'is' if len(floor) == 1 else 'are'} estimated "
                f"only before {'its' if len(floor) == 1 else 'their'} activations, so not chosen)"
                if floor
                else ""
            )
            return (
                entries[row["id"]],
                (
                    f"the largest of the models Actuator lists for {words} whose "
                    f"{row['reason']}{passed}; {other}"
                ),
            )
    larger_low = any(row["fit"] == "fits_low_memory" for row in listed[:-1])
    this_low = listed[-1]["fit"] == "fits_low_memory"
    if plain:
        suffix = (
            " (a larger one fits with Low Memory)."
            if larger_low
            else (" (it fits with Low Memory)." if this_low else ".")
        )
        return (
            smallest,
            f"The smallest model Actuator lists, since none is known to fit {here}{suffix}",
        )
    reasons = {row["reason"] for row in listed}
    said = (
        next(iter(reasons))
        if len(reasons) == 1
        else "; ".join(f"{r['id']}: {r['reason']}" for r in listed)
    )
    low = (
        "; --low-memory makes a larger one fit"
        if larger_low
        else ("; --low-memory makes it fit" if this_low else "")
    )
    return (
        smallest,
        (
            f"the smallest of the models Actuator lists for {words}: none is known to fit ("
            f"{said}){low}; {other}"
        ),
    )


def fits(
    machine: Machine,
    document: Mapping[str, Any] | None = None,
    *,
    processes: int = 1,
    strict_eval: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate fit status for every model listed in ``models.json`` for ``machine``."""
    return [row for row, _ in _fits(machine, document, processes, strict_eval=strict_eval)]


@dataclass(frozen=True)
class Fit:
    """Fit judgement: ``fit`` status plus current (``here``) and ``--low-memory`` (``low``) shares."""

    fit: str
    here: Any
    low: Any | None


def judge(
    config: Mapping[str, Any],
    s: Any,
    card: int,
    room: int,
    processes: int = 1,
    *,
    offload: bool = False,
) -> Fit:
    """Judge whether a training plan fits ``room`` bytes across ``processes`` devices."""
    from actuator.recipes import memory

    here = memory.share(memory.estimate(config, s), processes, card, offload=offload)
    low = (
        memory.share(
            memory.estimate(config, memory.low_memory(s)), processes, card, offload=offload
        )
        if memory.low_keys(s)
        else None
    )
    if here.need is not None and here.need <= room:
        status = "fits"
    elif here.need is None and here.floor <= room:
        status = "not_checked"
    elif low is not None and low.need is not None and low.need <= room:
        status = "fits_low_memory"
    else:
        status = "too_big"
    return Fit(status, here, low)


def _fits(
    machine: Machine,
    document: Mapping[str, Any] | None,
    processes: int,
    *,
    strict_eval: bool = False,
) -> list[tuple[dict[str, Any], bool]]:
    candidates = _candidates(machine)
    if machine.kind == "cpu":
        return [
            (
                _row(e, "not_checked", None, "training on the CPU, whose memory is not estimated"),
                False,
            )
            for e in candidates
        ]
    cards = training_cards(machine, processes) if machine.kind == "cuda" else []
    memory_gib = (
        (None if not cards or None in cards else min(cards))
        if machine.kind == "cuda"
        else min(machine.gpu_memory_gib, default=None)
    )
    if memory_gib is None:
        return [
            (_row(e, "not_checked", None, "this machine did not report its GPU memory"), False)
            for e in candidates
        ]
    if machine.kind == "mps":
        graphics = mac_room() if machine == detect() else int(memory_gib * _GIB)
        return [_mps_fit(e, document, memory_gib, graphics) for e in candidates]
    return _cuda_fits(
        candidates,
        document,
        [c for c in cards if c is not None],
        processes,
        strict_eval=strict_eval,
    )


def _mps_fit(
    entry: Mapping[str, Any],
    document: Mapping[str, Any] | None,
    memory_gib: float,
    graphics: int | None,
) -> tuple[dict[str, Any], bool]:
    from actuator.recipes import memory

    if graphics is None:
        engine = any(importlib.util.find_spec(name) is not None for name in ("mlx", "torch"))
        why = (
            "this Mac did not say how much of its memory its graphics may use"
            if engine
            else "how much memory each model needs is known once the training engine is "
            "installed: the app's Training Engine, or pip install 'actuator-train[mlx]'"
        )
        return _row(entry, "not_checked", None, why), False
    try:
        settings = (
            memory.train_default_settings(engine="mlx", device="mps")
            if document is None
            else memory.settings_of(_parsed(document))
        )
        config = memory.read_config(_spec(entry))
        loaded = memory.as_loaded(config, settings)
        judged = judge(config, loaded, graphics, graphics)
    except memory.Unavailable as why:
        return _row(entry, "not_checked", None, f"no estimate ({why})"), False
    here = judged.here
    low = judged.low
    figure = here.floor if here.need is None else here.need
    said = (
        f"estimated unified-memory peak, {'at least ' if here.need is None else ''}{figure / _GIB:.1f} GiB "
        f"({memory.basis(loaded)}{'; its activations are not counted' if here.need is None else ''})"
    )
    mac = (
        f"the {graphics / _GIB:.1f} GiB of its {memory_gib:.1f} GiB of unified memory this "
        "Mac lets its graphics use"
    )
    if judged.fit == "fits":
        reason = f"{said}, fits {mac}"
    elif judged.fit == "not_checked":
        reason = f"{said}, within {mac}; whether its batch fits is found when training starts"
    elif judged.fit == "fits_low_memory" and low is not None and low.need is not None:
        reason = (
            f"{said}, does not fit {mac}; with --low-memory ("
            f"{memory.basis(memory.low_memory(loaded))}) it is {low.need / _GIB:.1f} GiB, "
            "which fits"
        )
    else:
        reason = f"{said}, does not fit {mac}"
    return _row(entry, judged.fit, figure / _GIB, reason), here.need is not None


def _explicit_batch(document: Mapping[str, Any] | None) -> bool:
    return bool(document) and any(
        isinstance(b := document.get(sec), Mapping)
        and b.get("per_device_train_batch_size") is not None
        for sec in ("training", "sft")
    )


def _best_cuda_fit(
    config: Mapping[str, Any],
    s: Any,
    e: Any,
    *,
    processes: int,
    card_bytes: int,
    target_room: float,
    can_refit: bool,
) -> tuple[Any, int]:
    from actuator.recipes import memory

    each = memory.share(e, processes, card_bytes)
    used = each.floor if each.need is None else each.need
    if used <= target_room or not can_refit:
        return s, used
    found = memory.fit_batch(config, s, processes, card_bytes, int(target_room))
    if found is None:
        return s, used
    return found[0], (found[2].floor if found[2].need is None else found[2].need)


def _cuda_fits(
    candidates: list[dict[str, Any]],
    document: Mapping[str, Any] | None,
    cards: list[float],
    processes: int,
    *,
    strict_eval: bool = False,
) -> list[tuple[dict[str, Any], bool]]:
    from actuator.recipes import memory

    card_gib = min(cards)
    card_bytes = int(card_gib * _GIB)
    card = (
        f"the {card_gib:.1f} GiB of the GPU it trains on"
        if processes <= 1
        else f"the smallest of the {processes} GPUs it trains on, {card_gib:.1f} GiB"
    )
    hold = "the GPU holds" if processes <= 1 else f"the {processes} GPUs hold"
    if document is None:
        settings = memory.train_default_settings(strict_eval=strict_eval)
    else:
        try:
            settings = memory.settings_of(_parsed(document), strict_eval=strict_eval, device="cuda")
        except memory.Unavailable as why:
            msg = f"the memory estimate cannot be made for this recipe ({why})"
            return [(_row(e, "not_checked", None, msg), False) for e in candidates]
    can_refit = (not _explicit_batch(document)) and memory.refittable(
        settings.kind, (document or {}).get("trainer_args")
    )
    share_frac, whose = colocated_share(document)
    if share_frac:
        card += f", less the {share_frac:g} of it {whose}"
    per = " per GPU" if processes > 1 else ""
    bound_gib = spill_bound(cards)
    auto_sharing = ((document or {}).get("training") or {}).get("vllm_weight_sharing") == "auto"

    out: list[dict[str, Any]] = []
    whole: dict[str, bool] = {}
    for entry in candidates:
        try:
            config = memory.read_config(_spec(entry))
            loaded = memory.as_loaded(config, settings)
            e = memory.estimate(config, loaded)
            cand_share, cand_whose = (
                colocated_share(document, config=config) if auto_sharing else (share_frac, whose)
            )
            cand_room = card_gib * _GIB * (1 - cand_share)
            copy = memory.weights(config, quantization=loaded.quantization) if cand_share else 0
        except memory.Unavailable as why:
            out.append(_row(entry, "not_checked", None, f"no estimate ({why})"))
            continue
        whole[entry["id"]] = e.activations is not None
        eff_s, training = _best_cuda_fit(
            config,
            loaded,
            e,
            processes=processes,
            card_bytes=card_bytes,
            target_room=cand_room,
            can_refit=can_refit,
        )
        strict_load = e.strict_scoring or e.scoring
        peak = (max(training, strict_load) if (strict_eval and processes <= 1) else training) / _GIB
        if copy > cand_share * card_gib * _GIB:
            out.append(
                _row(
                    entry,
                    "too_big",
                    peak,
                    (
                        f"vLLM's copy of it needs {copy / _GIB:.1f} GiB for its weights, more "
                        f"than {cand_whose}: {cand_share:g} of the GPU's {card_gib:.1f} GiB"
                    ),
                )
            )
            continue
        said = (
            f"estimated training peak, {'' if e.activations is not None else 'at least '}{training / _GIB:.1f} GiB{per} "
            f"({memory.basis(eff_s)}{'' if e.activations is not None else '; its activations are not counted'})"
        )
        also = ""
        if strict_eval:
            measuring = f"strict 16-bit evaluation loads {strict_load / _GIB:.1f} GiB"
            if strict_load > bound_gib * _GIB:
                out.append(
                    _row(
                        entry,
                        "too_big",
                        peak,
                        f"{said}; {measuring}, more than {hold} for it, {bound_gib:.1f} GiB",
                    )
                )
                continue
            also = f"; {measuring}, which {hold} ({bound_gib:.1f} GiB)" if processes > 1 else ""
        if training <= cand_room:
            out.append(_row(entry, "fits", peak, f"{said}, fits {card}{also}"))
            continue
        lowered = memory.low_memory(loaded)
        low_s, low = (
            _best_cuda_fit(
                config,
                lowered,
                memory.estimate(config, lowered),
                processes=processes,
                card_bytes=card_bytes,
                target_room=cand_room,
                can_refit=can_refit,
            )
            if lowered != loaded
            else (eff_s, training)
        )
        if low <= cand_room:
            out.append(
                _row(
                    entry,
                    "fits_low_memory",
                    peak,
                    (
                        f"{said}, does not fit {card}; with --low-memory ("
                        f"{memory.basis(low_s)}) it is {low / _GIB:.1f} GiB{per}, which fits"
                    ),
                )
            )
        else:
            out.append(
                _row(
                    entry,
                    "too_big",
                    peak,
                    f"{said}, does not fit {card}, nor with --low-memory ({low / _GIB:.1f} GiB)",
                )
            )
    return [(row, whole.get(row["id"], False)) for row in out]


def _valid_vllm_share(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    share = float(value)
    return share if (math.isfinite(share) and 0.0 < share <= 1.0) else None


def _declared_vllm_share(document: Mapping[str, Any] | None) -> float | None:
    return _valid_vllm_share(
        ((document or {}).get("trainer_args") or {}).get("vllm_gpu_memory_utilization")
    )


def colocated_share(
    document: Mapping[str, Any] | None, *, config: Mapping[str, Any] | None = None
) -> tuple[float, str]:
    """GPU fraction reserved for colocated vLLM, or ``(0.0, '')`` when unused/shared/dedicated."""
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm

    training = (document or {}).get("training") or {}
    if not is_colocated_vllm(training.get("use_vllm"), training.get("vllm_mode")):
        return 0.0, ""
    raw_sh = training.get("vllm_weight_sharing")
    sharing = raw_sh.strip().lower() if isinstance(raw_sh, str) else raw_sh
    if sharing == "shared":
        return 0.0, ""
    if sharing == "auto":
        from actuator.recipes.optimizers import resolve_vllm_weight_sharing_auto

        cfg = config
        if cfg is None:
            model = (document or {}).get("model")
            if (isinstance(model, str)) and (model.strip()):
                from actuator.recipes import memory

                try:
                    cfg = memory.read_config(
                        model, read_hub=False, gguf_file=(document or {}).get("gguf_file")
                    )
                except (memory.Unavailable, OSError, ValueError):
                    cfg = None
        if resolve_vllm_weight_sharing_auto(cfg, document) == "shared":
            return 0.0, ""
    passed = _declared_vllm_share(document)
    if training.get("engine") == "unsloth":
        return (
            passed or UNSLOTH_VLLM_SHARE,
            "the share Unsloth gives its vLLM engine (gpu_memory_utilization)",
        )
    return (
        passed or TRL_VLLM_SHARE,
        "the share TRL gives its colocated vLLM engine (vllm_gpu_memory_utilization)",
    )


def _check_shared_vllm_fits(
    document: Mapping[str, Any],
    training: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    model: str,
    weights: int,
    card_gib: float,
    processes: int,
) -> tuple[bool, str | None]:
    """Check zero-copy shared vLLM fit; returns ``(handled, refusal_or_None)``."""
    from actuator.recipes import memory
    from actuator.recipes.optimizers import resolve_vllm_weight_sharing_auto

    raw = training.get("vllm_weight_sharing")
    sh = raw.strip().lower() if isinstance(raw, str) else None
    eff = (
        resolve_vllm_weight_sharing_auto(
            config, {**document, "training": {**training, "use_vllm": True}}, gpus=processes
        )
        if sh == "auto"
        else sh
    )
    if eff != "shared":
        return False, None
    if processes > 1:
        return (
            True,
            (
                f"training.vllm_weight_sharing: shared requires a single GPU, not {processes} "
                "processes; use --gpus 1 or training.vllm_mode: async"
            ),
        )
    vram_cap = vram_limit_gib(training.get("vram_limit_gb"))
    eff_card = min(card_gib, vram_cap) if vram_cap is not None else card_gib
    kv_floor = int(1.5 * _GIB)
    try:
        est = memory.estimate(
            config,
            memory.as_loaded(
                config, memory.settings_of(_parsed(document), device="cuda", read_hub=False)
            ),
        )
        shared_w = est.weights
        other = est.frozen + est.optimizer + est.overhead
    except memory.Unavailable:
        shared_w = weights
        other = memory.OVERHEAD
    need = shared_w + other + kv_floor
    if need <= eff_card * _GIB:
        return True, None
    return True, (
        f"zero-copy shared vLLM for {model} needs {need / _GIB:.1f} GiB during rollout "
        f"({shared_w / _GIB:.1f} GiB weights + {other / _GIB:.1f} GiB persistent state/overhead "
        f"+ {kv_floor / _GIB:.1f} GiB KV cache floor), more than the GPU's {eff_card:.1f} GiB"
    )


def vllm_fits(machine: Machine, document: Mapping[str, Any], *, processes: int = 1) -> str | None:
    """Return why vLLM's copy of the model does not fit on ``machine``, or ``None`` when it fits."""
    from actuator.adapters.trl.vllm_placement import (
        is_dedicated_vllm_server,
        is_sequential_vllm,
        uses_dedicated_vllm_memory_share,
    )
    from actuator.recipes import memory

    training = document.get("training") or {}
    vllm_mode = training.get("vllm_mode")
    server = is_dedicated_vllm_server(vllm_mode, use_vllm=True)
    sequential = is_sequential_vllm(vllm_mode, use_vllm=True)
    full_share = uses_dedicated_vllm_memory_share(vllm_mode, use_vllm=True)
    every = training_cards(machine, len(machine.gpu_ids) or len(machine.gpu_memory_gib))
    cards = every[-1:] if server else training_cards(machine, processes)
    if machine.kind != "cuda" or not cards or None in cards:
        return "this machine reports no memory for the NVIDIA GPU vLLM would use (nvidia-smi)"
    card_gib = min(cards)
    if full_share:
        passed = _declared_vllm_share(document)
        share, whose = (
            (
                passed,
                "the share given to the vLLM server (trainer_args.vllm_gpu_memory_utilization)",
            )
            if passed is not None
            else (
                SERVER_VLLM_SHARE,
                "Actuator's default share for sequential stop-and-swap vLLM"
                if sequential
                else "Actuator's default share for the vLLM server GPU",
            )
        )
    else:
        share, whose = colocated_share({**document, "training": {**training, "use_vllm": True}})
    model = str(document.get("model", ""))
    if training.get("experts_in_4bit") is True:
        return (
            "training.experts_in_4bit holds 3D MoE expert weights in 4-bit parametrized form, "
            "which vLLM weight sync cannot accept; GRPO samples with the model being trained "
            "instead (several times slower)"
        )
    try:
        config = memory.read_config(model)
        quant = document.get("quantization") or memory.stored_quantization(config)
        weights = memory.weights(config, quantization=quant)
    except memory.Unavailable as why:
        return f"the weights of {model} could not be counted to check they fit vLLM's share ({why})"
    held = memory.bitsandbytes_4bit(config, quant)
    stored_q = memory.stored_quantization(config)
    transform = document.get("transform")
    t_kind = (
        str(transform.get("kind") or "").strip().lower() if isinstance(transform, Mapping) else ""
    )
    disk_lora_sync = bool(
        (
            server
            and isinstance(transform, Mapping)
            and (
                transform.get("harness") or (t_kind == "mopd" and document.get("lora") is not None)
            )
        )
        or (sequential and document.get("lora") is not None and not stored_q)
    )
    if held:
        cannot = vllm_4bit_unavailable(server=full_share, disk_lora_sync=disk_lora_sync)
        if cannot:
            return (
                f"the base is held in 4 bits, and {cannot}; GRPO samples with the model being "
                "trained instead (several times slower)"
            )
    if not full_share:
        handled, shared_err = _check_shared_vllm_fits(
            document,
            training,
            config,
            model=model,
            weights=weights,
            card_gib=card_gib,
            processes=processes,
        )
        if handled:
            return shared_err
    room = share * card_gib * _GIB
    if weights <= room:
        return None
    return (
        f"vLLM's copy of {model} needs {weights / _GIB:.1f} GiB for its weights, more than "
        f"{whose}: {share:g} of the GPU's {card_gib:.1f} GiB is {room / _GIB:.1f} GiB; GRPO "
        "samples with the model being trained instead (several times slower)"
    )


def vllm_harness_fits(
    machine: Machine,
    model_or_config: str | Mapping[str, Any],
    *,
    seq_len: int = 16384,
    lora_r: int = 16,
    max_loras: int = 2,
    min_concurrent_seqs: int = 2,
    quantization: str | None = None,
    dtype: str | None = None,
    **options: Any,
) -> str | None:
    """Return why a vLLM harness rollout server does not fit on ``machine``, or ``None``."""
    unknown = set(options) - _VLLM_HARNESS_FITS_OPTIONS
    if unknown:
        raise TypeError(
            f"vllm_harness_fits() got unexpected keyword argument(s): {', '.join(sorted(unknown))}"
        )
    gpu_util = options.get("gpu_memory_utilization", SERVER_VLLM_SHARE)
    graph_overhead_bytes = options.get("graph_overhead_bytes")
    sleep_wake_1gpu = bool(options.get("sleep_wake_1gpu", False))
    read_hub = bool(options.get("read_hub", True))

    from actuator.recipes import memory

    if machine.kind != "cuda":
        return "vLLM harness rollout serving requires an NVIDIA CUDA GPU"
    every = training_cards(machine, len(machine.gpu_ids) or len(machine.gpu_memory_gib))
    cards = every[:1] if (sleep_wake_1gpu or len(every) <= 1) else every[-1:]
    if not cards or None in cards:
        return "this machine reports no memory for the NVIDIA GPU vLLM would use (nvidia-smi)"
    card_gib = float(cards[0])
    util = _valid_vllm_share(gpu_util)
    if util is None:
        return f"invalid gpu_memory_utilization={gpu_util!r}; expected (0, 1]"
    try:
        config = (
            dict(model_or_config)
            if isinstance(model_or_config, Mapping)
            else memory.read_config(str(model_or_config), read_hub=read_hub)
        )
        extra = (
            {"graph_overhead_bytes": graph_overhead_bytes}
            if graph_overhead_bytes is not None
            else {}
        )
        est = memory.estimate_harness_memory(
            config,
            seq_len=seq_len,
            lora_r=lora_r,
            max_loras=max_loras,
            min_concurrent_seqs=min_concurrent_seqs,
            quantization=quantization,
            dtype=dtype,
            **extra,
        )
    except (memory.Unavailable, ValueError) as why:
        return f"vLLM harness memory could not be estimated ({why})"
    if sleep_wake_1gpu and card_gib <= 26.0 and est.exceeds_1gpu_24g_ceiling:
        return (
            f"requested seq_len={seq_len} exceeds the 1x 24 GB sleep-level-2 ceiling "
            f"({est.recommended_max_seq_len_1gpu_24g} tokens) for this model size; "
            f"lower max_length to <= {est.recommended_max_seq_len_1gpu_24g} or use 2 GPUs"
        )
    room = int(util * card_gib * _GIB)
    if est.vllm_total_bytes <= room:
        return None
    return (
        f"vLLM harness server needs {est.vllm_total_bytes / _GIB:.1f} GiB "
        f"(weights {est.base_weights_bytes / _GIB:.1f} + LoRA pool {est.lora_pool_bytes / _GIB:.2f} "
        f"+ graph {est.graph_overhead_bytes / _GIB:.1f} + KV cache {est.kv_cache_bytes / _GIB:.1f} GiB "
        f"for {min_concurrent_seqs}x{seq_len} tokens), exceeding {util:g} of the {card_gib:.1f} GiB GPU "
        f"({room / _GIB:.1f} GiB)"
    )


def vllm_4bit_unavailable(*, server: bool, disk_lora_sync: bool = False) -> str | None:
    """Return why vLLM cannot generate from a bitsandbytes 4-bit base here, or ``None``."""
    if server:
        return (
            None
            if disk_lora_sync
            else (
                "vLLM's server holds the model in full precision, while TRL's weight sync would send "
                "it each weight in 4 bits, the adapter merged in"
            )
        )
    try:
        served = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return None
    major, _, rest = served.partition(".")
    minor = rest.partition(".")[0]
    older = major.isdigit() and minor.isdigit() and (int(major), int(minor)) < (0, 28)
    if older or importlib.util.find_spec("vllm_bnb_plugin"):
        return None
    return (
        f"vLLM {served} loads bitsandbytes 4-bit weights only through its separate "
        "vllm-bnb-plugin package, which is not installed"
    )
