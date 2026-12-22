"""Pre-download memory fit, whole-load checks, GPU count checks, and FSDP2/DDP routing."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Any

from actuator.cli.launch._fit_memory import (
    _FIT_WARNED as _FIT_WARNED,
    _SPECIALIST_KINDS,
    _admitted as _admitted,
    _check_eval_placement as _check_eval_placement,
    _colocated_doc,
    _refuse_floor_overflow,
    _refuse_whole_loads,
    _warn_fit_once,
    _warn_over_budget,
)
from actuator.cli.launch.process import inside_launch, visible_gpus
from actuator.cli.launch.vllm import (
    _generates_with_vllm,
    _serves,
    _uses_sleep_wake_1gpu,
    _validate_vllm_gpu_memory_utilization,
)
from actuator.errors import ActuatorRefusal, install_command

logger = logging.getLogger(__name__)


def _refuse_count(needed: int, asked: str, cards: list[tuple[str, int | None]]) -> None:
    if needed > len(cards):
        seen = {0: "none is", 1: "1 is"}.get(len(cards), f"{len(cards)} are")
        raise ActuatorRefusal(
            (
                f"This run needs {needed} GPUs ({asked}), but {seen} visible here. Ask for "
                "fewer, or make more visible (CUDA_VISIBLE_DEVICES). Nothing was run."
            )
        )


def check_gpus(gpus: int | None, *, fsdp_offload: bool = False) -> None:
    count = 1 if gpus is None else gpus
    if count < 1:
        raise ActuatorRefusal(
            f"--gpus {gpus}: give the number of GPUs to train on, 1 or more. Nothing was run."
        )
    if fsdp_offload and count == 1:
        raise ActuatorRefusal(
            (
                "--fsdp-offload keeps the model's parameters in CPU memory while several "
                "GPUs share it (FSDP2), so it needs --gpus 2 or more. Add --gpus N, or leave "
                "out --fsdp-offload (on one GPU, the low-memory recipe, --low-memory, lowers "
                "memory instead). Nothing was run."
            )
        )
    if count > 1:
        _refuse_count(count, f"--gpus {count}", visible_gpus())


def _offload_problem(recipe: Any, count: int) -> str | None:
    if recipe.trainer_settings.engine == "unsloth":
        return (
            "--fsdp-offload shares the model between the GPUs (FSDP2), which runs on the "
            "actuator and trl engines; the unsloth engine (training.engine: unsloth) trains "
            f"on {count} GPUs with the whole model on each (DDP). Leave out --fsdp-offload, "
            "or train on Actuator's own engine (training.engine: actuator). Nothing was run."
        )
    if recipe.transform.kind == "sft" and recipe.trainer_args.get("loss_type") == "chunked_nll":
        return (
            "--fsdp-offload keeps the output head's weight in CPU memory until the head's "
            "forward runs, and trainer_args.loss_type: chunked_nll reads that weight without "
            "calling the head, so the first step would fail. Remove loss_type to use the "
            "offload's nll default, choose the safe explicit nll or dft loss, or leave out "
            "--fsdp-offload. Nothing was run."
        )
    if recipe.trainer_settings.use_liger_kernel:
        return (
            "--fsdp-offload keeps the output head's weight in CPU memory until the head's "
            "forward runs, and training.use_liger_kernel reads that weight without calling "
            "the head, so the first step would fail. Switch it off, or leave out "
            "--fsdp-offload. Nothing was run."
        )
    from actuator.recipes.optimizers import get_custom_optimizer

    custom_opt = get_custom_optimizer(recipe.trainer_settings.optim)
    if custom_opt is not None and not custom_opt.fsdp2_safe:
        return (
            "--fsdp-offload shares the model between the GPUs as PyTorch DTensors (FSDP2), "
            f"and training.optim: {custom_opt.name} does not support FSDP2. Set "
            "training.optim: adamw_torch, or train with DDP without --fsdp-offload. Nothing "
            "was run."
        )
    optim = str(recipe.trainer_settings.optim or "").strip().lower()
    if optim and ("bnb" in optim or "8bit" in optim or optim.startswith("paged_")):
        return (
            "--fsdp-offload shares the model between the GPUs as PyTorch DTensors (FSDP2), "
            f"and training.optim: {recipe.trainer_settings.optim} is a bitsandbytes optimizer "
            "that fails on DTensors on the first step. Set training.optim: adamw_torch, or "
            "leave out --fsdp-offload. Nothing was run."
        )
    return None


def _refuse_vllm(recipe: Any) -> None:
    if not _generates_with_vllm(recipe) or inside_launch():
        return
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return
    from actuator.adapters.trl.methods import vllm_unavailable

    reason = vllm_unavailable(recipe)
    if reason:
        raise ActuatorRefusal(reason)


def _refuse_before_spending(recipe: Any, args: Any) -> None:
    cli_export = getattr(args, "export_mode", None)
    if cli_export is not None and hasattr(recipe, "model_copy"):
        recipe = recipe.model_copy(update={"export_mode": cli_export})
    gpus = 1 if (raw_g := getattr(args, "gpus", None)) is None else raw_g
    try:
        from actuator.recipes import pipeline as _mod
    except ImportError:
        _mod = None
    if _mod is not None:
        validate_fn = getattr(_mod, "validate_document", None)
        if validate_fn is not None:
            validate_fn(recipe, processes=gpus)
        refuse_engine = getattr(_mod, "refuse_unavailable_engine", None)
        if refuse_engine is not None:
            refuse_engine(recipe)
    kind = getattr(getattr(recipe, "transform", None), "kind", None)
    if kind in ("embed", "rerank"):
        from actuator.adapters.embed import refuse_unavailable_embed

        refuse_unavailable_embed(recipe)
        return
    if kind in _SPECIALIST_KINDS:
        from actuator.adapters.specialist import refuse_unavailable_specialist

        refuse_unavailable_specialist(recipe)
        return
    if getattr(getattr(recipe, "transform", None), "backend", "trl") != "trl":
        return
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        eng = getattr(getattr(recipe, "trainer_settings", None), "engine", None)
        if eng == "mlx":
            return
        from actuator.engine import refusal

        raise refusal(eng)
    from actuator.adapters.trl.appliance import refuse_unavailable

    refuse_unavailable(recipe)


def check(
    recipe: Any,
    gpus: int | None,
    *,
    fsdp_offload: bool = False,
    check_fit: bool = True,
    read_hub: bool = True,
) -> list[tuple[str, int | None]]:
    """Refuse an unrunnable launch before spending and return visible GPUs used."""
    check_gpus(gpus, fsdp_offload=fsdp_offload)
    _validate_vllm_gpu_memory_utilization(recipe)
    count = 1 if gpus is None else gpus
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm
    from actuator.recipes.optimizers import get_custom_optimizer
    from actuator.recipes.schema import offload_layers_active

    s = getattr(recipe, "trainer_settings", None)
    if count > 1 and offload_layers_active(getattr(s, "offload_layers", None)):
        raise ActuatorRefusal(
            (
                "training.offload_layers is single-GPU 3-tier layer streaming and cannot "
                f"combine with --gpus {count} (FSDP2/DDP). Use --gpus 1 with --offload-layers "
                "auto, or use --fsdp-offload for multi-GPU sharded CPU offload. Nothing was "
                "run."
            ),
            code="compat_conflict",
        )
    custom_opt = get_custom_optimizer(getattr(s, "optim", None))
    if count > 1 and custom_opt is not None and not custom_opt.ddp_safe:
        raise ActuatorRefusal(
            (
                f"training.optim: {custom_opt.name} is single-GPU only and cannot combine "
                f"with --gpus {count} (FSDP2/DDP). Use --gpus 1 with training.optim: "
                f"{custom_opt.name}, or switch to a multi-GPU optimizer such as adamw_torch. "
                "Nothing was run."
            ),
            code="compat_conflict",
        )
    if count > 1:
        sharing = getattr(s, "vllm_weight_sharing", None)
        if sharing in ("shared", "sleep"):
            raise ActuatorRefusal(
                (
                    f"training.vllm_weight_sharing: {sharing} applies to single-GPU colocated "
                    f"vLLM and cannot combine with --gpus {count}. Use --gpus 1 with "
                    f"training.vllm_weight_sharing: {sharing}, or use training.vllm_mode: async "
                    "across multiple GPUs. Nothing was run."
                ),
                code="compat_conflict",
            )
    if count > 1 and is_sequential_vllm(
        getattr(s, "vllm_mode", None), use_vllm=getattr(s, "use_vllm", False)
    ):
        raise ActuatorRefusal(
            (
                "training.vllm_mode: sequential is single-GPU stop-and-swap GRPO and cannot "
                f"combine with --gpus {count}. Use --gpus 1 for vllm_mode: sequential, or use "
                "training.vllm_mode: async across multiple GPUs. Nothing was run."
            ),
            code="compat_conflict",
        )
    _refuse_vllm(recipe)
    server = _serves(recipe)
    cards: list[tuple[str, int | None]] = []
    if count > 1 or server:
        if fsdp_offload:
            problem = _offload_problem(recipe, count)
            if problem:
                raise ActuatorRefusal(problem)
        cards = visible_gpus()
        if server:
            if getattr(getattr(recipe, "transform", None), "kind", None) == "mopd":
                _refuse_count(
                    max(2, count + 1),
                    (
                        f"{count} to train on and at least 1 for MOPD student/teacher vLLM "
                        "servers (transform.kind: mopd)"
                    ),
                    cards,
                )
            elif _uses_sleep_wake_1gpu(recipe, cards, count):
                _refuse_count(
                    count,
                    "1 GPU shared by the trainer and sleep-mode vLLM (sleep/wake harness mode)",
                    cards,
                )
            else:
                _refuse_count(
                    count + 1,
                    (
                        f"{count} to train on and 1 for the vLLM server that writes the "
                        "model's answers (training.vllm_mode: "
                        f"{recipe.trainer_settings.vllm_mode})"
                    ),
                    cards,
                )
    if check_fit and all(size is None or size >= 1024 * 1024 for _, size in cards):
        check_before_download(
            recipe,
            cards,
            count,
            offload=fsdp_offload,
            eval_mode=getattr(recipe, "eval_mode", "fast"),
            **({} if read_hub else {"read_hub": False}),
        )
    return cards


def _refuse_unsloth_fsdp2(recipe: Any, count: int, name: str, line: str) -> None:
    if name == "fsdp2" and recipe.trainer_settings.engine == "unsloth":
        raise ActuatorRefusal(
            (
                f"On {count} GPUs, {line}, and the unsloth engine (training.engine: unsloth) "
                "trains with the whole model on each GPU (DDP); sharing it (FSDP2) runs on "
                "the actuator and trl engines. Train on Actuator's own engine "
                "(training.engine: actuator), or a smaller model. Nothing was run."
            )
        )


def _refuse_custom_optim_fsdp2(recipe: Any, count: int, name: str, line: str) -> None:
    if name != "fsdp2":
        return
    from actuator.recipes.optimizers import get_custom_optimizer

    custom_opt = get_custom_optimizer(getattr(recipe.trainer_settings, "optim", None))
    if custom_opt is not None and not custom_opt.fsdp2_safe:
        raise ActuatorRefusal(
            (
                f"On {count} GPUs, {line}, and training.optim: {custom_opt.name} trains with "
                "the whole model on each GPU (DDP) rather than FSDP2 sharding. Lower batch "
                "size or max_length so each GPU fits DDP, or switch training.optim to "
                "adamw_torch for FSDP2. Nothing was run."
            ),
            code="compat_conflict",
        )


def _resumes_fsdp(recipe: Any) -> Path | None:
    ckpt = getattr(getattr(recipe, "trainer_settings", None), "resume_from_checkpoint", None)
    if not (ckpt):
        return None
    from actuator.recipes.pipeline import is_fsdp_checkpoint

    path = Path(str(ckpt))
    return path if is_fsdp_checkpoint(path) else None


def _shared_or_whole(
    recipe: Any, cards: list[tuple[str, int | None]], *, read_hub: bool = True
) -> tuple[str, str]:
    from actuator.recipes import memory

    fsdp_ckpt = _resumes_fsdp(recipe)
    if fsdp_ckpt is not None:
        return (
            "fsdp2",
            f"resuming FSDP checkpoint {fsdp_ckpt.name}, so the GPUs share the model with FSDP2",
        )
    sizes = [size for _, size in cards]
    smallest = min(sizes) if sizes and None not in sizes else None
    try:
        gguf_file = getattr(recipe, "gguf_file", None)
        config = (
            memory.read_config(recipe.model, gguf_file=gguf_file)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False, gguf_file=gguf_file)
        )
        settings = (
            memory.settings_of(recipe) if read_hub else memory.settings_of(recipe, read_hub=False)
        )
        need = memory.estimate(config, settings)
    except memory.Unavailable as why:
        return "multi_gpu", f"each GPU holds the whole model (no memory estimate: {why})"
    if smallest is None:
        return (
            "multi_gpu",
            "each GPU holds the whole model (nvidia-smi did not report the GPUs' memory)",
        )
    each = memory.share(need, len(cards), smallest)
    takes = (
        f"about {need.training / memory.GIB:.1f} GiB"
        if need.training is not None
        else f"at least {need.floor / memory.GIB:.1f} GiB before its activations"
    )
    if each.route == "ddp":
        return (
            "multi_gpu",
            (
                f"training takes {takes}, which fits the smallest GPU's "
                f"{smallest / memory.GIB:.1f} GiB, so each GPU holds the whole model"
            ),
        )
    on_each = each.floor if each.need is None else each.need
    return (
        "fsdp2",
        (
            f"training takes {takes}, more than the smallest GPU's {smallest / memory.GIB:.1f}"
            " GiB, so the GPUs share the model, "
            f"{'at least' if each.need is None else 'about'} {on_each / memory.GIB:.1f} GiB "
            "on each"
        ),
    )


def _accelerate_config(
    recipe: Any, cards: list[tuple[str, int | None]], *, offload: bool = False, plain: bool
) -> Path:
    trl = importlib.util.find_spec("trl")
    if (
        trl is None
        or not trl.submodule_search_locations
        or not importlib.util.find_spec("accelerate")
    ):
        from actuator import engine

        raise ActuatorRefusal(
            (
                "--gpus needs the trl extra (accelerate and TRL's launch configs): "
                f"{install_command('trl', 'cuda')}. Nothing was run."
            ),
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        )
    configs = Path(next(iter(trl.submodule_search_locations))) / "accelerate_configs"
    count = len(cards)
    if offload:
        name = "fsdp2"
        line = (
            "the GPUs share the model and keep its parameters in CPU memory "
            "(--fsdp-offload); the loss goes through the output head, so long rows take more "
            "GPU memory"
        )
    else:
        name, line = _shared_or_whole(recipe, cards)
    _refuse_unsloth_fsdp2(recipe, count, name, line)
    _refuse_custom_optim_fsdp2(recipe, count, name, line)
    print(
        f"Training on {count} GPUs: {line}."
        if plain
        else (
            f"Training on {count} GPUs with {'DDP' if name == 'multi_gpu' else 'FSDP2'} "
            f"(TRL's {name}.yaml): {line}."
        ),
        flush=True,
    )
    return configs / f"{name}.yaml"


def _resolve_launch_vllm_weight_sharing(recipe: Any, *, gpus: int = 1, config: Any = None) -> str:
    settings = getattr(recipe, "trainer_settings", None)
    if settings is None or not getattr(settings, "use_vllm", False) or gpus > 1:
        return "none"
    raw = getattr(settings, "vllm_weight_sharing", None)
    if raw in ("shared", "sleep"):
        return str(raw)
    if raw != "auto":
        return "none"
    cfg = config
    if cfg is None:
        try:
            from actuator.recipes import memory

            cfg = memory.read_config(
                recipe.model, read_hub=False, gguf_file=getattr(recipe, "gguf_file", None)
            )
        except (OSError, ValueError, RuntimeError, ActuatorRefusal) as exc:
            logger.debug("Skipping local config read for auto vllm_weight_sharing: %s", exc)
            cfg = None
    from actuator.recipes.optimizers import resolve_vllm_weight_sharing_auto

    return resolve_vllm_weight_sharing_auto(cfg, recipe, gpus=gpus)


def _disable_expandable_segments_in_env(env: dict[str, str]) -> None:
    for var in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        raw = env.get(var)
        if not raw:
            continue
        parts = []
        changed = False
        for token in raw.split(","):
            stripped = token.strip()
            if not stripped:
                continue
            key, sep, val = stripped.partition(":")
            if (
                key.strip().lower() == "expandable_segments"
                and sep
                and val.strip().lower() == "true"
            ):
                parts.append("expandable_segments:False")
                changed = True
            else:
                parts.append(stripped)
        if changed:
            env[var] = ",".join(parts)


def _check_fit(
    recipe: Any, cards: list[tuple[str, int | None]], *, offload: bool, read_hub: bool = True
) -> dict[str, Any]:
    """Check pre-download per-GPU (or Apple Silicon) memory fit and return a structured verdict."""
    from actuator.recipes import hardware, memory

    gib = memory.GIB
    settings = recipe.trainer_settings
    mac = not cards and hardware.detect().kind == "mps"
    vram_cap = hardware.vram_limit_gib(getattr(settings, "vram_limit_gb", None))
    cap_b = int(vram_cap * gib) if vram_cap is not None else None
    sizes = (
        [hardware.mac_room()]
        if (mac and (settings.engine == "mlx" or settings.device == "mps"))
        else [(min(sz, cap_b) if (sz is not None and cap_b is not None) else sz) for _, sz in cards]
    )

    def verdict(
        fit: str, figure: int | None, reason: str, card_bytes: int | None = None
    ) -> dict[str, Any]:
        shown = None if offload or figure is None else round(figure / gib, 1)
        return {
            "fit": fit,
            "peak_gib": shown,
            "memory_gib": None if card_bytes is None else round(card_bytes / gib, 1),
            "reason": reason,
            "basis": None if shown is None else "estimated",
        }

    if recipe.transform.backend != "trl" or recipe.transform.kind in _SPECIALIST_KINDS:
        return verdict("not_checked", None, "this run's backend is not checked for memory")
    if not sizes:
        return verdict(
            "not_checked", None, "this run trains on the processor, whose memory is not checked"
        )
    if None in sizes:
        return verdict(
            "not_checked",
            None,
            "this Mac did not say how much of its memory its graphics may use"
            if mac
            else "the graphics card did not report its memory",
        )
    if not mac and settings.device not in (None, "cuda"):
        return verdict(
            "not_checked",
            None,
            f"this run trains on {settings.device}, whose memory is not checked",
        )

    processes = len(sizes)
    card = min(sz for sz in sizes if sz is not None)
    try:
        gguf_file = getattr(recipe, "gguf_file", None)
        config = (
            memory.read_config(recipe.model, gguf_file=gguf_file)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False, gguf_file=gguf_file)
        )
        vllm, whose = hardware.colocated_share(_colocated_doc(recipe, settings), config=config)
        room = int(card * (1 - vllm))
        s = memory.as_loaded(
            config,
            memory.settings_of(recipe) if read_hub else memory.settings_of(recipe, read_hub=False),
        )
        judged = hardware.judge(config, s, card, room, processes, offload=offload)
    except memory.Unavailable as why:
        if processes == 1:
            print(
                (
                    f"No memory check before the download: no memory estimate ({why}); the "
                    "run proceeds as written."
                ),
                flush=True,
            )
        return verdict("not_checked", None, f"there is no memory estimate for it ({why})", card)

    e = memory.estimate(config, s)
    here = judged.here
    low = judged.low
    where = "in this Mac's unified memory" if mac else here.where
    figure = here.floor if here.need is None else here.need
    takes = (
        "is held "
        if offload
        else f"takes {'at least' if here.need is None else 'about'} {figure / gib:.1f} GiB "
    )
    said = f"By the memory estimate, this plan ({memory.basis(s)}) {takes}{where}" + (
        " before its activations, which the estimate does not count for this model"
        if here.need is None
        else ""
    )
    against = (
        f"the {card / gib:.1f} GiB of memory this Mac lets its graphics use"
        if mac
        else (
            f"{'the GPU' if processes == 1 else 'the smallest GPU'}'s {card / gib:.1f} GiB"
            + (f" less the {vllm:g} of it {whose}" if vllm else "")
        )
    )
    if judged.fit == "fits":
        return verdict("fits", here.need, f"{said}, within {against}.", card)

    off = (
        memory.share(e, processes, card, offload=True)
        if processes > 1 and not offload and _offload_problem(recipe, processes) is None
        else None
    )
    ctx = {
        "config": config,
        "s": s,
        "e": e,
        "here": here,
        "low": low,
        "off": off,
        "judged": judged,
        "card": card,
        "room": room,
        "processes": processes,
        "mac": mac,
        "offload": offload,
        "vllm": vllm,
        "where": where,
        "against": against,
        "said": said,
        "read_hub": read_hub,
        "verdict": verdict,
    }
    if here.floor > room:
        _refuse_floor_overflow(recipe, cards, ctx)
    if here.need is None:
        if not recipe.trainer_args.get("auto_find_batch_size"):
            least = memory.least_batch(s.kind)
            floor = next((b for b in range(least, s.batch + 1) if s.batch % b == 0), s.batch)
            steps = (settings.gradient_accumulation_steps or 1) * (s.batch // floor)
            rung = (
                (
                    f"; --per-device-train-batch-size {floor} --gradient-accumulation-steps "
                    f"{steps} (training.per_device_train_batch_size: {floor}, "
                    f"training.gradient_accumulation_steps: {steps} in a recipe) keeps the "
                    f"{floor * steps * processes} rows per optimizer step at the method's "
                    "least batch"
                )
                if floor < s.batch and memory.refittable(s.kind, recipe.trainer_args)
                else ""
            )
            _warn_fit_once(
                ("no_act", recipe.run.id, recipe.model, s.batch, card, room, processes, offload),
                (
                    "The memory estimate counts no activations for this model's layers, so "
                    f"whether {s.batch} "
                    f"{'example at a time fits' if s.batch == 1 else 'examples at a time fit'}"
                    f" {where} is found when training starts{rung}. Proceeding as written."
                ),
            )
        return verdict(
            "not_checked",
            here.floor,
            (
                f"{said}, within {against}; whether {s.batch} "
                f"{'example at a time fits' if s.batch == 1 else 'examples at a time fit'} is "
                "found when training starts."
            ),
            card,
        )
    return _warn_over_budget(recipe, ctx)


def check_before_download(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    gpus: int,
    *,
    offload: bool,
    eval_mode: str = "fast",
    read_hub: bool = True,
) -> dict[str, Any]:
    fsdp_ckpt = _resumes_fsdp(recipe)
    if fsdp_ckpt is not None and gpus < 2:
        raise ActuatorRefusal(
            (
                f"training.resume_from_checkpoint: {fsdp_ckpt} is an FSDP checkpoint, which "
                "can only resume under FSDP on 2 or more GPUs (--gpus 2 or more). Pass "
                "--gpus 2 (or more), or remove resume_from_checkpoint to start fresh. "
                "Nothing was run."
            )
        )
    dedicated = _serves(recipe) and not _uses_sleep_wake_1gpu(recipe, cards, gpus)
    train_on = (cards[:-1] if dedicated else cards)[:gpus]
    used = train_on or visible_gpus()[:1]
    route = (
        _shared_or_whole(recipe, train_on, read_hub=read_hub) if gpus > 1 and not offload else None
    )
    sharded = gpus > 1 and (offload or (route is not None and route[0] == "fsdp2"))
    verdict = _check_fit(recipe, used, offload=offload, read_hub=read_hub)
    _refuse_whole_loads(
        recipe,
        used,
        sharded=sharded,
        offload=offload,
        quantization=getattr(recipe, "quantization", None),
        eval_mode=eval_mode,
        read_hub=read_hub,
    )
    if route is not None:
        _refuse_unsloth_fsdp2(recipe, len(train_on), route[0], route[1])
        _refuse_custom_optim_fsdp2(recipe, len(train_on), route[0], route[1])
    return verdict
