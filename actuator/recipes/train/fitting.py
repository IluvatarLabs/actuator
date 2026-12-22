"""Engine selection, named-recipe composition, vLLM placement, and automatic memory fitting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from actuator.errors import install_command
from actuator.recipes import hardware, named
from actuator.recipes.schema import (
    ENGINE_KINDS,
    HARBOR,
    async_loss_problem,
    is_gguf_source,
    offload_layers_active,
    parse_recipe,
    vllm_weight_sharing_active,
)
from actuator.recipes.train.constants import (
    _ACTUATOR_WHY,
    _ASYNC_WHY,
    _CHUNKED_LOGPS_WHY,
    _MLX_WHY,
    _OFF_MLX,
    _PADDING_FREE_WHY,
    _SFT_LIGER_WHY,
    _VISION_REFUSED,
    _VISION_WHY,
    RECIPE_FILENAME,
    Note,
    _as_typed,
    _is_mlx_incompatible,
    _not_dense_unscaled,
    _not_taken_by,
    _put,
)


def _engine(
    kind: str,
    typed: dict[str, Any],
    comments: list[str],
    warned: list[Note],
    *,
    apple: bool,
    no_cuda: str | None,
    trl_rows: str | None = None,
    mac_lacks: Sequence[tuple[str, str, str, str]] = (),
) -> str | None:
    key = "training.engine"
    if apple:
        if kind not in ENGINE_KINDS["mlx"][0]:
            return None
        if trl_rows:
            comments.append(f"{key}: not mlx: {trl_rows}")
            return None
        if typed.get("quantization") == "nf4":
            comments.append(
                (
                    f"{key}: not mlx: quantization: nf4 holds the base in bitsandbytes' 4 "
                    "bits, and the mlx engine holds it in mlx-lm's (quantization: affine4)"
                )
            )
            return None
        if mac_lacks:
            from actuator.adapters.mlx import joined

            shown = joined([f"{what} ({flag})" for what, flag, _, _ in mac_lacks], "or")
            flags = joined(list(dict.fromkeys(name for _, _, _, name in mac_lacks)), "and")
            said = list(dict.fromkeys(what for what, _, _, _ in mac_lacks))
            comments.append(f"{key}=trl: the mlx engine (mlx-lm's own loop) cannot {shown}")
            warned.append(
                (
                    f"{_OFF_MLX}mlx-lm cannot {shown}; leave out {flags} to train with mlx-lm",
                    (
                        "This run trains with the general engine instead of the Mac engine, "
                        f"because the Mac engine cannot {joined(said, 'or')}; turn "
                        f"{'them' if len(said) > 1 else 'it'} off to train with the Mac "
                        "engine."
                    ),
                )
            )
            return "trl"
        trl_only = [
            named.flag(name)
            for name, value in typed.items()
            if _is_mlx_incompatible(name, value)
            or (name in ("trainer_args", "lora_args", "model_args") and value)
            or (name == "lora.targets" and value not in (None, "all-linear"))
        ]
        if trl_only:
            comments.append(
                (
                    f"{key}: not mlx: you typed {', '.join(trl_only)}, which the mlx engine "
                    "(mlx-lm's own loop) has no counterpart for"
                )
            )
            warned.append(
                (
                    (
                        f"{_OFF_MLX}you typed {', '.join(trl_only)}, which mlx-lm has no "
                        f"counterpart for; leave {'them' if len(trl_only) > 1 else 'it'} out "
                        "to train with mlx-lm"
                    ),
                    (
                        "This run trains with the general engine instead of the Mac engine, "
                        "because some of its settings have no counterpart there; leave them "
                        "at their defaults to train with the Mac engine."
                    ),
                )
            )
            return None
        from actuator.adapters.mlx import mlx_unavailable

        why = mlx_unavailable()
        if why:
            comments.append(f"{key}: not mlx: {why}")
            warned.append(
                (
                    f"{_OFF_MLX}mlx-lm is not installed here; {install_command('mlx')} installs it",
                    (
                        "This run trains with the general engine instead of the Mac engine, "
                        "which is not installed on this Mac."
                    ),
                )
            )
            return None
        comments.append(f"{key}=mlx: {_MLX_WHY}")
        return "mlx"
    if no_cuda is not None:
        return None
    comments.append(f"{key}=actuator: {_ACTUATOR_WHY}")
    return "actuator"


def _mlx_refusal(document: dict[str, Any], split: Path, source: Path) -> str | None:
    recipe = parse_recipe(
        {**document, "transform": {**document["transform"], "dataset": str(split)}},
        source=str(source),
    )
    from actuator.adapters.mlx import mlx_unavailable

    return mlx_unavailable(recipe)


def _apply_engine_defaults(
    document: dict[str, Any],
    comments: list[str],
    composed: dict[str, tuple[Any, str]],
    typed: dict[str, Any],
    kind: str,
    engine: str | None,
    available: dict[str, Callable[[], str | None]],
    *,
    images: bool,
) -> None:
    liger = "training.use_liger_kernel"
    why = _CHUNKED_LOGPS_WHY.get(kind) if kind == "dpo" or engine != "unsloth" else None
    if why and liger not in typed:
        composed.pop(liger, None)
        why_not = available[liger]()
        why_not = (
            f"Liger cannot run here: {why_not}"
            if why_not
            else _not_dense_unscaled(str(document["model"]))
        )
        if why_not:
            comments.append(f"{liger}: not written: {why_not}")
        else:
            _put(document, liger, True)
            comments.append(f"{liger}=True: {why}")
    if engine == "actuator" and kind == "sft":
        for key, lever, why_on in (
            ("training.padding_free", "padding-free batching", _PADDING_FREE_WHY),
            (liger, "Liger", _SFT_LIGER_WHY),
        ):
            if key in typed:
                continue
            composed.pop(key, None)
            if images and key in _VISION_REFUSED:
                comments.append(
                    (
                        f"{key}: not written: the actuator engine's default for SFT, but "
                        f"{_VISION_WHY.format(lever)}"
                    )
                )
            else:
                why_not = available[key]()
                if why_not:
                    comments.append(f"{key}: not written: {lever} cannot run here: {why_not}")
                else:
                    _put(document, key, True)
                    comments.append(f"{key}=True: {why_on}")
    if images:
        for key, lever in _VISION_REFUSED.items():
            if key not in typed and composed.get(key, (False,))[0]:
                comments.append(
                    (
                        f"{key}: not written: named recipe {composed.pop(key)[1]} sets it, "
                        f"but {_VISION_WHY.format(lever)}"
                    )
                )
    if engine == "unsloth" and composed.pop(liger, None):
        comments.append(
            f"{liger}: not written: the unsloth engine patches the same layers with its own kernels"
        )
    if engine == "mlx" and composed.pop("training.select_best", None):
        comments.append(
            (
                "training.select_best: not written: the mlx engine trains with mlx-lm's own "
                "loop, which keeps its last adapter rather than the best on the development "
                "rows"
            )
        )


def _put_named(
    document: dict[str, Any],
    comments: list[str],
    composed: dict[str, tuple[Any, str]],
    names: list[str],
    typed: dict[str, Any],
    kind: str,
    engine: str | None,
    available: dict[str, Callable[[], str | None]],
    warned: list[Note],
    *,
    images: bool = False,
) -> None:
    _apply_engine_defaults(
        document, comments, composed, typed, kind, engine, available, images=images
    )
    for key, lever in (
        ("training.use_liger_kernel", "Liger"),
        ("training.padding_free", "padding-free batching"),
        ("training.expandable_segments", "the CUDA allocator's expandable segments"),
        ("training.use_vllm", "vLLM generation"),
    ):
        taken = _not_taken_by(document, kind, engine, key) is None
        asked = key == "training.use_vllm" and (
            "training.vllm_mode" in typed
            or vllm_weight_sharing_active(typed.get("training.vllm_weight_sharing"))
        )
        if (composed.get(key, (False,))[0]) and (key not in typed) and (taken) and (not asked):
            why_not = available[key]()
            if why_not:
                composed.pop(key)
                comments.append(f"{key}: not written: {lever} cannot run here: {why_not}")
    for key, (value, name) in composed.items():
        if key in typed:
            continue
        refuser = _not_taken_by(document, kind, engine, key, value)
        if refuser:
            comments.append(
                (
                    f"{key}: not written: named recipe {name} sets it where the method takes "
                    f"it; {refuser} does not"
                )
            )
            continue
        _put(document, key, value)
        comments.append(f"{key}={value}: named recipe {name}: {named.summary(key)}")
    for key, value in typed.items():
        if value is None:
            comments.append(f"{key}: not written: {_as_typed(key, value)} leaves it out")
            continue
        off = value is False
        if off:
            refuser = _not_taken_by(document, kind, engine, key, value)
            if refuser:
                comments.append(
                    (
                        f"{key}: not written: {_as_typed(key, value)} switches off what {refuser} "
                        "does not take"
                    )
                )
                continue
        _put(document, key, value)
        comments.append(
            (
                f"{key}={value}: {_as_typed(key, value)}: "
                f"{'switched off' if off else named.summary(key)}"
            )
        )
    if (
        "training.use_vllm" not in typed
        and not document.get("training", {}).get("use_vllm")
        and _not_taken_by(document, kind, engine, "training.use_vllm", True) is None
    ):
        if vllm_weight_sharing_active(typed.get("training.vllm_weight_sharing")):
            _put(document, "training.use_vllm", True)
            comments.append(
                (
                    "training.use_vllm=True: enabled by --vllm-weight-sharing "
                    f"{typed['training.vllm_weight_sharing']}"
                )
            )
        elif typed.get("training.vllm_mode") == "sequential":
            _put(document, "training.use_vllm", True)
            comments.append("training.use_vllm=True: enabled by --vllm-mode sequential")
    engine_args = document.get("engine_args", {})
    if (
        engine == "actuator"
        and "attn_implementation" in document.get("model_args", {})
        and "fast_attention" not in engine_args
    ):
        document["engine_args"] = {**engine_args, "fast_attention": False}
        comments.append(
            "engine_args.fast_attention=False: you typed model_args.attn_implementation, the "
            "attention the model loads with, and this engine takes a typed attention only with "
            "Actuator's attention function switched off, so the model loads with the one you typed"
        )
    training = document.get("training", {})
    length = "training.max_length"
    if (
        engine != "actuator"
        and training.get("padding_free")
        and not training.get("packing")
        and length not in typed
    ):
        default = training.pop("max_length", None)
        comments[:] = [c for c in comments if not c.startswith(f"{length}={default}: default")]
        comments.append(
            f"{length}: not written: training.padding_free without packing runs TRL's own "
            "route, which applies no length (TRL 1.14.2 sft_trainer.py:1669-1684), and a "
            "declared one is refused beside it; rows longer than the model's context are yours "
            "to truncate (--packing keeps a length; --no-padding-free writes the default)"
        )
        warned.append(
            (
                (
                    f"rows are not cut to a length (padding-free batching without packing on the "
                    f"{engine or 'trl'} engine), so shorten any row longer than the model can read; "
                    "--packing or --no-padding-free keeps a length"
                ),
                (
                    "Examples are not cut to a length with these settings, so shorten any "
                    "example longer than the model can read."
                ),
            )
        )
    document["named_recipes"] = {"names": names, "overrides": typed}
    overrides = ", ".join(f"{k}={v}" for k, v in typed.items()) or "none"
    comments.append(
        f"named_recipes: {', '.join(names)}, applied in this order (`actuator recipes` lists "
        f"them), then the keys you typed ({overrides}). "
        + " ".join(f"{n}: {named.about(n)}" for n in names)
    )


def _fit_vllm(
    document: dict[str, Any], comments: list[str], typed: dict[str, Any], machine: Any, gpus: int
) -> None:
    tr = document.get("training", {})
    if (
        not tr.get("use_vllm")
        or ({"training.use_vllm", "training.vllm_mode"} & set(typed))
        or typed.get("training.vllm_weight_sharing") in ("shared", "sleep")
    ):
        return
    why_not = hardware.vllm_fits(machine, document, processes=gpus)
    if why_not:
        _leave_out_vllm(document, comments, why_not)


def _leave_out_vllm(document: dict[str, Any], comments: list[str], why: str) -> None:
    document["training"].pop("use_vllm")
    comments[:] = [c for c in comments if not c.startswith("training.use_vllm=")]
    comments.append(f"training.use_vllm: not written: {why}")


def _one_process(
    document: dict[str, Any],
    machine: Any,
    gpus: int,
    out: Path,
    accumulation: int,
    *,
    strict_eval: bool = False,
) -> str | None:
    from actuator.adapters.trl.methods import group_size_problem
    from actuator.recipes import memory

    cards = hardware.training_cards(
        machine, gpus, vram_limit_gb=(document.get("training") or {}).get("vram_limit_gb")
    )
    if not cards or None in cards:
        return (
            "this machine reports no memory for its GPUs (nvidia-smi), so no GPU is known to "
            "hold the training"
        )
    tr = {**document["training"], "vllm_mode": "async", "gradient_accumulation_steps": accumulation}
    recipe = parse_recipe(
        {**document, "training": tr, "report": str(out), "budget": {"steps": 1}},
        source=str(out / RECIPE_FILENAME),
    )
    try:
        config = memory.read_config(str(document["model"]), gguf_file=document.get("gguf_file"))
        e = memory.estimate(
            config, memory.as_loaded(config, memory.settings_of(recipe, strict_eval=strict_eval))
        )
    except memory.Unavailable as why:
        return f"the memory estimate cannot say one GPU holds the training ({why})"
    if memory.share(e, gpus, int(min(cards) * memory.GIB)).route != "ddp":
        return (
            "by the memory estimate one GPU does not hold the training, so the two share the model"
        )
    problem = group_size_problem(recipe, 1)
    return (
        None
        if problem is None
        else f"on one TRL would refuse it: {problem.removesuffix(' Nothing was run.')}"
    )


def _fit_two_gpus(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    machine: Any,
    gpus: int,
    *,
    kind: str,
    engine: str | None,
    offload: bool,
    out: Path,
    strict_eval: bool = False,
) -> None:
    training = document.get("training", {})
    if kind != "grpo" or gpus != 2 or not training.get("use_vllm") or "training.vllm_mode" in typed:
        return
    ta = document.get("trainer_args") or {}
    correction = ta.get("vllm_importance_sampling_correction")
    loss_type = ta.get("loss_type")
    steps_key = "training.gradient_accumulation_steps"
    accumulation = int(training.get("gradient_accumulation_steps") or 1) * gpus
    env_spec = document["transform"].get("environment")
    why_not = (
        "the unsloth engine generates with vLLM inside its training process"
        if engine == "unsloth"
        else "a container task set's episodes are played as each batch is generated"
        if isinstance(env_spec, str)
        and env_spec.startswith(HARBOR)
        and not document["transform"].get("harness")
        else "trainer_args.vllm_importance_sampling_correction is off, which async needs"
        if correction is not None and not correction
        else f"trainer_args.loss_type is {loss_type!r}, which async does not run"
        if ("loss_type" in ta and async_loss_problem(loss_type) is not None)
        else "--fsdp-offload shares the model between the GPUs"
        if offload
        else (
            f"--gradient-accumulation-steps {typed[steps_key]} sets the rows per optimizer "
            f"step of {gpus} training processes, which one would train only by changing it"
        )
        if steps_key in typed
        else _one_process(document, machine, gpus, out, accumulation, strict_eval=strict_eval)
    )
    if why_not:
        comments.append(
            (
                "training.vllm_mode: not written: TRL's default, colocate, with vLLM in each "
                f"of the two training processes, since async trains in one and {why_not}"
            )
        )
        return
    training["vllm_mode"] = "async"
    before, training["gradient_accumulation_steps"] = accumulation // gpus, accumulation
    comments[:] = [c for c in comments if not c.startswith(f"{steps_key}=")]
    comments.append(f"training.vllm_mode=async: {_ASYNC_WHY}")
    comments.append(
        f"{steps_key}={accumulation}: {gpus} times {before}, so the one training process trains "
        f"the rows per optimizer step the {gpus} would (per-device batch × accumulation × "
        "processes), and with them the steps a pass and the learning rate's meaning"
    )


def _processes(document: Mapping[str, Any], gpus: int, *, typed: Mapping[str, Any] = ()) -> int:
    return (
        1
        if (
            (document.get("training") or {}).get("vllm_mode") == "async"
            and "training.vllm_mode" not in typed
        )
        else gpus
    )


@dataclass
class _FitContext:
    document: dict[str, Any]
    comments: list[str]
    typed: dict[str, Any]
    machine: Any
    gpus: int
    kind: str
    engine: str | None
    offload: bool
    available: dict[str, Callable[[], str | None]]
    out: Path
    warned: list[Note]
    strict_eval: bool = False


def _update_batch_accum(
    document: dict[str, Any], comments: list[str], s_batch: int, new_batch: int, gpus: int
) -> tuple[int, int, str]:
    batch_key = "training.per_device_train_batch_size"
    steps_key = "training.gradient_accumulation_steps"
    training = document["training"]
    steps = int(training.get("gradient_accumulation_steps", 1)) * (s_batch // new_batch)
    rows = new_batch * steps * gpus
    reason = next((c for c in comments if c.startswith(f"{batch_key}=")), "").partition(
        ": default chosen because "
    )[2]
    training["per_device_train_batch_size"], training["gradient_accumulation_steps"] = (
        new_batch,
        steps,
    )
    comments[:] = [c for c in comments if not c.startswith((f"{batch_key}=", f"{steps_key}="))]
    note = f"{batch_key}={new_batch}, {steps_key}={steps}: the default is {s_batch} per device" + (
        f" ({reason})" if reason else ""
    )
    return steps, rows, note


def _apply_batch_and_levers(
    fc: _FitContext, s: Any, fitted: Any, levers: Mapping[str, Any]
) -> tuple[int, int, str]:
    steps = int(fc.document["training"].get("gradient_accumulation_steps", 1))
    rows = fitted.batch * steps * fc.gpus
    batch_note = ""
    if s.batch // fitted.batch > 1:
        steps, rows, batch_note = _update_batch_accum(
            fc.document, fc.comments, s.batch, fitted.batch, fc.gpus
        )
        where = "this GPU" if fc.gpus == 1 else "these GPUs"
        said = (
            f"to fit {where}, it trains on {fitted.batch} examples at a time"
            f"{' on each GPU' if fc.gpus > 1 else ''} instead of {s.batch}, {steps} times for each "
            f"step, so each step still learns from {rows} examples"
        )
        fc.warned.append((said, said[0].upper() + said[1:] + "."))
    for key, value in levers.items():
        _put(fc.document, key, value)
    return steps, rows, batch_note


def _fit_gguf_offload(
    fc: _FitContext,
    config: Mapping[str, Any],
    s: Any,
    first: Any,
    *,
    card: int,
    room: int,
    against: str,
    batch_typed: bool,
) -> None:
    from actuator.recipes import memory

    if (
        not offload_layers_active((fc.document.get("training") or {}).get("offload_layers"))
        or not s.lora
    ):
        return
    gguf_levers: dict[str, Any] = {}
    skipped: list[str] = []
    cand = s
    if "training.optim" not in fc.typed and "8bit" not in (cand.optim or ""):
        why_opt = fc.available["training.optim"]()
        if why_opt:
            skipped.append(f"training.optim ({why_opt})")
        else:
            gguf_levers["training.optim"] = "paged_adamw_8bit"
            cand = replace(cand, optim="paged_adamw_8bit")

    def _try(c_set: Any) -> Any:
        if batch_typed or first.need is None:
            c_est = memory.estimate(config, c_set)
            c_sh = memory.share(c_est, fc.gpus, card, offload=fc.offload)
            ok = (
                c_sh.floor <= room
                if first.need is None
                else (c_sh.need is not None and c_sh.need <= room)
            )
            return (c_set, c_est, c_sh) if ok else None
        return memory.fit_batch(config, c_set, fc.gpus, card, room, offload=fc.offload)

    found = _try(cand) if gguf_levers else None
    if found is None and "lora.targets" not in fc.typed and cand.lora_targets == "all-linear":
        arch = str(
            (config.get("_actuator_gguf_meta") or {}).get("arch") or config.get("model_type") or ""
        ).lower()
        attn = (
            ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
            if arch in ("deepseek41", "deepseek_v41")
            else ("q_proj", "k_proj", "v_proj", "o_proj")
        )
        found_attn = _try(replace(cand, lora_targets=attn, lora_experts=False))
        if found_attn is not None:
            found, gguf_levers["lora.targets"] = found_attn, list(attn)
    if found is None or not gguf_levers:
        return
    fitted, _, each = found
    steps, rows, batch_note = _apply_batch_and_levers(fc, s, fitted, gguf_levers)
    where = "this GPU" if fc.gpus == 1 else "these GPUs"
    if "lora.targets" in gguf_levers:
        t_list = ", ".join(str(t) for t in gguf_levers["lora.targets"])
        fc.warned.append(
            (
                (
                    f"all-linear MoE LoRA exceeds {where}'s VRAM budget under packed-GGUF layer offloading, "
                    f"so LoRA targets narrowed to attention projections ({t_list}); pass --lora-targets to override"
                ),
                (
                    f"To fit {where} with layer offloading, LoRA adapts attention projections "
                    "instead of every MoE expert."
                ),
            )
        )
    val = each.need if each.need is not None else each.floor
    about = "" if fc.offload or val is None else f" about {val / memory.GIB:.1f} GiB"
    written = ", ".join(f"{k}={v}" for k, v in gguf_levers.items())
    fc.comments.append(
        f"{written}: packed-GGUF offloaded MoE tight-VRAM fit against {against} "
        f"(needs{about} {each.where}; override with --optim / --lora-targets)"
        + (f"; not written: {', '.join(skipped)}" if skipped else "")
    )
    if batch_note:
        fc.comments.append(
            (
                f"{batch_note}; with the packed-GGUF tight-VRAM levers {fitted.batch} at a "
                f"time and {steps} accumulation steps fit, keeping {rows} rows per optimizer "
                "step"
            )
        )
    if first.need is None and not batch_typed:
        _floor_batch(fc.document, fc.comments, fc.warned, fitted, fc.kind, fc.gpus)


def _fit_4bit_fallback(
    fc: _FitContext,
    config: Mapping[str, Any],
    s: Any,
    first: Any,
    *,
    cards: list[float],
    card: int,
    room: int,
) -> tuple[Any, dict[str, Any], list[str], str, bool]:
    """Attempt 4-bit QLoRA fallback. Returns ``(found, levers, skipped, spill, restarted)``."""
    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server, is_sequential_vllm
    from actuator.recipes import memory

    tr = fc.document.get("training") or {}
    if (
        "quantization" in fc.typed
        or s.quantization is not None
        or tr.get("qat_scheme") is not None
        or tr.get("fp8_training") is not None
    ):
        return None, {}, [], "", False
    served = is_dedicated_vllm_server(tr.get("vllm_mode"), use_vllm=True)
    sequential = is_sequential_vllm(tr.get("vllm_mode"), use_vllm=True)
    cannot = (
        tr.get("use_vllm")
        and memory.bitsandbytes_4bit(config, "nf4")
        and hardware.vllm_4bit_unavailable(
            server=(served or sequential),
            disk_lora_sync=(sequential and fc.document.get("lora") is not None),
        )
    )
    if cannot:
        if ({"training.use_vllm", "training.vllm_mode"} & set(fc.typed)) or tr.get("vllm_mode"):
            return None, {}, [], "", False
        _leave_out_vllm(
            fc.document,
            fc.comments,
            (
                f"the training fits this GPU only with its base in 4 bits, and {cannot}; GRPO "
                "samples with the model being trained instead (several times slower)"
            ),
        )
        _fit_memory(fc)
        return None, {}, [], "", True
    levers: dict[str, Any] = {}
    skipped: list[str] = []
    for key, value in memory.low_keys(s).items():
        if (
            key in fc.typed
            or _not_taken_by(fc.document, fc.kind, fc.engine, key, value)
            or (fc.engine == "unsloth" and key == "training.use_liger_kernel")
        ):
            continue
        why_not = fc.available[key]()
        if why_not:
            skipped.append(f"{key} ({why_not})")
        else:
            levers[key] = value
    if "quantization" not in levers:
        return None, {}, skipped, "", False
    low = replace(s, **{k.removeprefix("training."): v for k, v in levers.items()})
    if first.need is None:
        low_est = memory.estimate(config, low)
        each_low = memory.share(low_est, fc.gpus, card, offload=fc.offload)
        found = (low, low_est, each_low) if each_low.floor <= room else None
    else:
        found = memory.fit_batch(config, low, fc.gpus, card, room, offload=fc.offload)
    if found is None:
        return None, levers, skipped, "", False
    spill = ""
    if fc.strict_eval and found[1].scoring > int(hardware.spill_bound(cards) * memory.GIB):
        placed = hardware.placement_memory(fc.machine.gpu_ids[: fc.gpus])
        if placed is None or found[1].scoring > sum(placed):
            return None, levers, skipped, "", False
        spill = ", part of it in host RAM, so strict evaluation runs slower"
    return found, levers, skipped, spill, False


def _fit_memory(fc: _FitContext) -> None:
    """Fit per-device batch and (if needed) 4-bit QLoRA / GGUF levers to GPU VRAM."""
    from actuator.recipes import memory

    batch_typed = bool(
        {"training.per_device_train_batch_size", "training.gradient_accumulation_steps"}
        & set(fc.typed)
    )
    tr = fc.document.get("training") or {}
    is_gguf_off = is_gguf_source(
        str(fc.document.get("model", "")), fc.document.get("gguf_file")
    ) and offload_layers_active(tr.get("offload_layers"))
    if (
        fc.machine.kind != "cuda"
        or fc.engine == "mlx"
        or (batch_typed and not is_gguf_off)
        or (fc.typed.get("trainer_args") or {}).get("auto_find_batch_size")
    ):
        return
    cards = hardware.training_cards(fc.machine, fc.gpus, vram_limit_gb=tr.get("vram_limit_gb"))
    if not cards or None in cards:
        return
    card_list = [float(c) for c in cards if c is not None]
    card = int(min(card_list) * memory.GIB)
    recipe = parse_recipe(
        {**fc.document, "report": str(fc.out), "budget": {"steps": 1}},
        source=str(fc.out / RECIPE_FILENAME),
    )
    refit = memory.refittable(fc.kind, fc.document.get("trainer_args"))
    try:
        config = memory.read_config(
            str(fc.document["model"]), gguf_file=fc.document.get("gguf_file")
        )
        vllm, whose = hardware.colocated_share(fc.document, config=config)
        room = int(card * (1 - vllm))
        s = memory.as_loaded(config, memory.settings_of(recipe, strict_eval=fc.strict_eval))
        first = memory.share(memory.estimate(config, s), fc.gpus, card, offload=fc.offload)
    except memory.Unavailable:
        return
    if first.need is not None and first.need <= room:
        return
    if first.need is None and first.floor <= room:
        if refit and not batch_typed:
            _floor_batch(fc.document, fc.comments, fc.warned, s, fc.kind, fc.gpus)
        return
    if not refit:
        return
    against = f"{'the GPU' if fc.gpus == 1 else 'the smallest GPU'}'s {min(card_list):.1f} GiB" + (
        f" less the {vllm:g} of it {whose}" if vllm else ""
    )
    found = (
        None
        if batch_typed
        else memory.fit_batch(config, s, fc.gpus, card, room, offload=fc.offload)
    )
    levers: dict[str, Any] = {}
    skipped: list[str] = []
    spill = ""
    if found is None:
        if s.gguf_source and s.gguf_packed is not False:
            _fit_gguf_offload(
                fc, config, s, first, card=card, room=room, against=against, batch_typed=batch_typed
            )
            return
        if batch_typed:
            return
        found, levers, skipped, spill, restarted = _fit_4bit_fallback(
            fc, config, s, first, cards=card_list, card=card, room=room
        )
        if restarted or found is None:
            return
    fitted, _, each = found
    steps, rows, batch_note = _apply_batch_and_levers(fc, s, fitted, levers)
    if levers:
        where = "this GPU" if fc.gpus == 1 else "these GPUs"
        fc.warned.append(
            (
                (
                    f"training does not fit {where} in 16 bits, so the model's weights are "
                    "held in 4 bits while it trains (QLoRA); --quant null keeps 16 bits"
                ),
                (
                    f"Training does not fit {where} at full precision, so the model is held "
                    "in 4 bits while it trains."
                ),
            )
        )

    def about(val: int | None) -> str:
        return "" if fc.offload or val is None else f" about {val / memory.GIB:.1f} GiB"

    if not levers:
        fc.comments.append(
            f"{batch_note}; by the memory estimate {s.batch} at a time needs{about(first.need)} "
            f"{first.where}, more than {against}, and {fitted.batch} at a time with {steps} "
            f"accumulation steps{about(each.need)} {each.where}, which fits: the same {rows} rows "
            "per optimizer step, so the learning rate and the step count are unchanged "
            "(--per-device-train-batch-size and --gradient-accumulation-steps set them yourself)"
        )
        return
    written = ", ".join(f"{k}={v}" for k, v in levers.items())
    skip_txt = f"; not written: {', '.join(skipped)}" if skipped else ""
    if first.need is None:
        fc.comments.append(
            f"{written}: --low-memory's levers (the named recipe low-memory; the base held in 4 "
            f"bits, QLoRA), written because before any batch is counted 16-bit training needs"
            f"{about(first.floor)} {first.where}, more than {against}, and with them"
            f"{about(each.floor)} {each.where} ({memory.basis(fitted)}), which fits; the "
            f"measurements before and after training still score the 16-bit model{spill}; --quant "
            f"null keeps 16 bits, and the launch then names what fits{skip_txt}"
        )
        _floor_batch(fc.document, fc.comments, fc.warned, fitted, fc.kind, fc.gpus)
        return
    least = memory.least_batch(fc.kind)
    at_least = memory.share(
        memory.estimate(config, replace(s, batch=least)), fc.gpus, card, offload=fc.offload
    )
    fc.comments.append(
        f"{written}: --low-memory's levers (the named recipe low-memory; the base held in 4 bits, "
        f"QLoRA), written because no per-device batch down to {least} fits in 16 bits: at "
        f"{least} 16-bit training needs{about(at_least.need)} {at_least.where}, more "
        f"than {against}, and with them {fitted.batch} at a time needs{about(each.need)} "
        f"{each.where} ({memory.basis(fitted)}), which fits; the "
        f"measurements before and after training still score the 16-bit model{spill}; --quant "
        f"null keeps 16 bits, and the launch then names what fits{skip_txt}"
    )
    if batch_note:
        fc.comments.append(
            f"{batch_note}; with the 4-bit levers {fitted.batch} at a time and {steps} accumulation "
            f"steps fit, the same {rows} rows per optimizer step, so the learning rate and the step count are unchanged"
        )


def _floor_batch(
    document: dict[str, Any], comments: list[str], warned: list[Note], s: Any, kind: str, gpus: int
) -> None:
    from actuator.recipes import memory

    batch = next(
        (b for b in range(memory.least_batch(kind), s.batch + 1) if s.batch % b == 0), None
    )
    if batch is None or batch == s.batch:
        return
    steps, rows, batch_note = _update_batch_accum(document, comments, s.batch, batch, gpus)
    comments.append(
        f"{batch_note}; the memory estimate counts no activations for this model's layers, so no larger "
        "batch can be shown to fit before training, and the method's least is written, with the "
        f"accumulation raised to keep the same {rows} rows per optimizer step, so the learning "
        "rate and the step count are unchanged (--per-device-train-batch-size and --gradient-accumulation-steps set them yourself)"
    )
    said = (
        f"how much memory this model's activations take is not estimated, so it trains on "
        f"{batch} example{'' if batch == 1 else 's'} at a time"
        f"{' on each GPU' if gpus > 1 else ''} instead of {s.batch}, {steps} times for each "
        f"step, so each step still learns from {rows} examples"
    )
    warned.append((said, said[0].upper() + said[1:] + "."))
