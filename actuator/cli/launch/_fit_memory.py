"""Memory fit diagnostics, overflow refusals, eval placement, and whole-load checks."""

from __future__ import annotations

import importlib.util
from dataclasses import replace as _dc_replace
from types import SimpleNamespace
from typing import Any

from actuator.cli.launch.process import visible_gpus
from actuator.cli.launch.vllm import _serves
from actuator.errors import ActuatorRefusal

_FIT_WARNED: set[tuple[Any, ...]] = set()
_SPECIALIST_KINDS = ("decision", "router", "cartridge", "reward_head")


def _warn_fit_once(key: tuple[Any, ...], message: str) -> None:
    if key not in _FIT_WARNED:
        _FIT_WARNED.add(key)
        print(message, flush=True)


def _colocated_doc(recipe: Any, settings: Any) -> dict[str, Any]:
    return {
        "model": getattr(recipe, "model", None),
        "gguf_file": getattr(recipe, "gguf_file", None),
        "lora": getattr(recipe, "lora", None),
        "quantization": getattr(recipe, "quantization", None),
        "transform": {
            "kind": getattr(getattr(recipe, "transform", None), "kind", None),
            "harness": getattr(getattr(recipe, "transform", None), "harness", None),
        },
        "training": {
            "use_vllm": settings.use_vllm,
            "vllm_mode": settings.vllm_mode,
            "vllm_weight_sharing": getattr(settings, "vllm_weight_sharing", None),
            "engine": settings.engine,
            "dtype": settings.dtype,
            "optim": settings.optim,
            "distill_on_policy": getattr(settings, "distill_on_policy", False),
            "gguf_packed": getattr(settings, "gguf_packed", "auto"),
            "experts_in_4bit": getattr(settings, "experts_in_4bit", None),
            "engram_offload": getattr(settings, "engram_offload", None),
            "ple_cpu_offload": getattr(settings, "ple_cpu_offload", None),
            "chat_template": getattr(settings, "chat_template", None),
            "qat_scheme": getattr(settings, "qat_scheme", None),
            "fp8_training": getattr(settings, "fp8_training", None),
        },
        "trainer_args": dict(recipe.trainer_args),
    }


def _fmt_gib(share: int | None, lead: str, *, offload: bool, gib: int) -> str:
    return "" if offload or share is None else f"{lead}{share / gib:.1f} GiB"


def _refuse_floor_overflow(
    recipe: Any, cards: list[tuple[str, int | None]], ctx: dict[str, Any]
) -> None:
    from actuator.recipes import memory
    from actuator.recipes.schema import offload_layers_active

    gib = memory.GIB
    c = SimpleNamespace(**ctx)
    named: list[str] = []
    quantized = recipe.quantization or memory.stored_quantization(c.config)
    lowered = memory.low_keys(c.s).get("quantization", quantized)
    if (
        c.low
        and c.low.floor <= c.room
        and _admitted(recipe, cards, c.low, c.offload, lowered, read_hub=c.read_hub)
    ):
        named.append(
            f"--low-memory{_fmt_gib(c.low.floor, ' needs at least ', offload=c.offload, gib=gib)}"
        )
    suggest_offload_layers = False
    if (
        c.processes == 1
        and not c.mac
        and not offload_layers_active(recipe.trainer_settings.offload_layers)
        and recipe.trainer_settings.engine != "unsloth"
        and recipe.lora is not None
    ):
        try:
            streamed = memory.share(
                memory.estimate(
                    c.config, _dc_replace(c.s, offload_layers="auto", gradient_checkpointing=True)
                ),
                1,
                c.card,
            )
            if streamed.floor <= c.room:
                suggest_offload_layers = True
                named.append(
                    "--offload-layers auto"
                    f"{_fmt_gib(streamed.floor, ' streams layers in about ', offload=c.offload, gib=gib)}"
                )
        except memory.Unavailable:
            pass
    if (
        c.off
        and c.off.floor <= c.room
        and _admitted(recipe, cards, c.off, True, quantized, read_hub=c.read_hub)
    ):
        named.append("--fsdp-offload keeps the parameters in CPU memory")
    every = [] if c.mac else visible_gpus()[: -1 if _serves(recipe) else None]
    wide = [sz for _, sz in every]
    if not c.offload and len(every) > c.processes and None not in wide:
        more = memory.share(c.e, len(every), min(wide))
        if more.floor <= int(min(wide) * (1 - c.vllm)) and _admitted(
            recipe, every, more, False, quantized, read_hub=c.read_hub
        ):
            named.append("more GPUs share the model's weights and states (--gpus N, FSDP2)")

    held = (
        (
            "the layers FSDP2 gathers whole and the GPU runtime; --fsdp-offload keeps the "
            "rest in CPU memory"
        )
        if c.offload
        else (
            (
                "each GPU's shard of the weights, any frozen copy, the optimizer state and "
                "the gradients, the layers FSDP2 gathers whole and the GPU runtime"
            )
            if c.here.route == "fsdp2"
            else (
                "the weights, any frozen copy, the optimizer state, the gradients and the "
                "GPU runtime"
            )
        )
    )
    remedies = "; ".join([*named, "or train a smaller model"]) if named else "Train a smaller model"
    figures = (
        {"memory_gib": round(c.card / gib, 1)} if c.mac else {"gpu_gib": round(c.card / gib, 1)}
    )
    step = memory.outside(c.s) if c.processes == 1 and c.e.after > c.e.floor else None
    at_floor = _fmt_gib(c.here.floor, " at least ", offload=c.offload, gib=gib)
    said_step = (
        (
            f"training takes{at_floor} {c.where} before any batch is "
            f"counted ({held}), more than {c.against}, so no per-device batch fits and the run "
            "would fail after the download"
        )
        if step is None
        else f"{step} takes{at_floor} {c.where}, more than {c.against}, so "
        + (
            "the run would stop after training, before its result is saved and judged"
            if c.s.engine == "mlx"
            else "the run would fail as it loads the model, after the download"
        )
    )
    raise ActuatorRefusal(
        f"By the memory estimate, {said_step}. {remedies}. Nothing was run.",
        code="out_of_memory",
        facts={"device": "mps" if c.mac else "cuda"}
        | figures
        | ({} if c.offload else {"need_gib": round(c.here.floor / gib, 1)}),
        remedies=(
            [{"recipe": "low-memory"}] if any(n.startswith("--low-memory") for n in named) else []
        )
        + ([{"set": {"training.offload_layers": "auto"}}] if suggest_offload_layers else [])
        + [{"choose": "model"}],
    )


def _warn_over_budget(recipe: Any, ctx: dict[str, Any]) -> dict[str, Any]:
    from actuator.recipes import memory
    from actuator.recipes.schema import offload_layers_active

    gib = memory.GIB
    c = SimpleNamespace(**ctx)
    steps = recipe.trainer_settings.gradient_accumulation_steps or 1
    found = (
        memory.fit_batch(c.config, c.s, c.processes, c.card, c.room, offload=c.offload)
        if memory.refittable(c.s.kind, recipe.trainer_args)
        else None
    )
    if not memory.refittable(c.s.kind, recipe.trainer_args):
        pair = (
            "the per-device batch is not lowered here: trainer_args.steps_per_generation "
            "fixes GRPO's generation batch to it"
        )
    elif found is None:
        pair = (
            f"no per-device batch that divides {c.s.batch}, down to {memory.least_batch(c.s.kind)}"
            ", fits"
        )
    else:
        batch = found[0].batch
        factor = c.s.batch // found[0].batch
        pair = (
            f"--per-device-train-batch-size {batch} --gradient-accumulation-steps "
            f"{steps * factor} (training.per_device_train_batch_size: {batch}, "
            f"training.gradient_accumulation_steps: {steps * factor} in a recipe) keeps the "
            f"{c.s.batch * steps * c.processes} rows per optimizer step"
            f"{_fmt_gib(found[2].need, ' in about ', offload=c.offload, gib=gib) or ' and fits'}"
        )
    named = [pair] + (
        [f"--low-memory{_fmt_gib(c.low.need, ': about ', offload=c.offload, gib=gib)}"]
        if c.low
        else []
    )
    if (
        c.processes == 1
        and not c.mac
        and not offload_layers_active(recipe.trainer_settings.offload_layers)
        and recipe.trainer_settings.engine != "unsloth"
        and recipe.lora is not None
    ):
        named.append("--offload-layers auto streams decoder layers from RAM/SSD to fit in VRAM")
    if c.off:
        named.append("--fsdp-offload keeps the parameters in CPU memory")
    _warn_fit_once(
        ("over", recipe.run.id, recipe.model, c.s.batch, c.card, c.room, c.processes, c.offload),
        (
            f"By the memory estimate, training needs{_fmt_gib(c.here.need, ' about ', offload=c.offload, gib=gib)} "
            f"{c.where} ({memory.basis(c.s)}), more than {c.against}, so it may run out of "
            f"{'memory' if c.mac else 'GPU memory'} once training starts, after the download "
            f"and the original model's measurement. {'; '.join(named)}. Proceeding as written."
        ),
    )
    ways = []
    if found is not None:
        batch = found[0].batch
        factor = c.s.batch // found[0].batch
        ways.append(
            (
                f"{batch} {'example' if batch == 1 else 'examples'} at a time with "
                f"{steps * factor} steps of accumulation"
                f"{_fmt_gib(found[2].need, ' take about ', offload=c.offload, gib=gib)}"
            )
            + (", which fits" if not c.offload else " fits")
        )
    if c.judged.fit == "fits_low_memory" and c.low is not None and c.low.need is not None:
        ways.append(
            f"with Low Memory it takes{_fmt_gib(c.low.need, ' about ', offload=c.offload, gib=gib)}, which fits"
        )
    return c.verdict(
        c.judged.fit,
        c.here.need,
        f"{c.said}, more than {c.against}, so it may run out of memory once training starts"
        + (f"; {'; '.join(ways)}" if ways else "")
        + ".",
        c.card,
    )


def _admitted(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    run: Any,
    offload: bool,
    quantization: str | None,
    *,
    read_hub: bool = True,
) -> bool:
    try:
        _refuse_whole_loads(
            recipe,
            cards,
            sharded=offload or run.route == "fsdp2",
            offload=offload,
            quantization=quantization,
            quiet=True,
            read_hub=read_hub,
        )
    except ActuatorRefusal:
        return False
    return True


def _check_eval_placement(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    *,
    measured: int,
    device: str,
    dtype: str | None,
    eval_mode: str,
    quiet: bool,
) -> bool:
    from actuator.eval.spec import lm_eval_task
    from actuator.recipes import hardware, memory

    sizes = [sz for _, sz in cards]
    strict_reload = eval_mode == "strict"
    vllm_lm_eval = (
        strict_reload
        and getattr(recipe, "evaluation", None) is not None
        and recipe.evaluation.vllm
        and any(lm_eval_task(e.probe) is not None for e in getattr(recipe, "preserve", ()))
    )
    if vllm_lm_eval:
        first = sizes[0] if sizes else None
        if (first is not None) and (measured > first):
            raise ActuatorRefusal(
                (
                    "evaluation.vllm runs the lm-eval checks on the first selected GPU alone "
                    "(lm-eval's vLLM backend defaults to tensor parallelism 1), but measuring "
                    f"this model takes about {measured / memory.GIB:.1f} GiB and that GPU has "
                    f"{first / memory.GIB:.1f} GiB. Use a smaller model or a larger first GPU, or "
                    "switch evaluation.vllm off so the Transformers measurement can spread "
                    "across the selected GPUs. Adding GPUs alone does not change this vLLM "
                    "limit. Nothing was run."
                ),
                code="out_of_memory",
                facts={
                    "device": "cuda",
                    "need_gib": round(measured / memory.GIB, 1),
                    "gpu_gib": round(first / memory.GIB, 1),
                },
                remedies=({"choose": "model"}, {"set": {"evaluation.vllm": False}}),
            )
    bound = hardware.spill_bound(sizes) if sizes and None not in sizes else None
    spills = strict_reload and device == "cuda" and bound is not None and measured > bound
    if spills:
        held = "the GPU" if len(sizes) == 1 else f"the {len(sizes)} GPUs"
        hold = "holds" if len(sizes) == 1 else "hold"
        precision = dtype or "its checkpoint precision"
        room = hardware.placement_memory([c for c, _ in cards])
        if (room) is not None and measured > sum(room):
            free, host = room
            raise ActuatorRefusal(
                (
                    "Measuring the model before and after training loads it whole in "
                    f"{precision}, about {measured / memory.GIB:.1f} GiB, more than the "
                    f"{free / memory.GIB:.1f} GiB free on {held} this run uses and the "
                    f"{host / memory.GIB:.1f} GiB of this computer's memory the measurements "
                    "may fill (90% of what is free) together, so the run could not be "
                    "judged. Train a smaller model, or run on more GPUs or larger ones "
                    "(--gpus N measures the model across them), or free some of this "
                    "computer's memory, or run on one with more. Nothing was run."
                ),
                code="out_of_memory",
                facts={
                    "need_gib": round(measured / memory.GIB, 1),
                    "gpu_free_gib": round(free / memory.GIB, 1),
                    "host_gib": round(host / memory.GIB, 1),
                },
                remedies=({"choose": "model"},),
            )
        if not quiet:
            print(
                (
                    "Measuring the model before and after training loads it whole in "
                    f"{precision}, about {measured / memory.GIB:.1f} GiB, more than the "
                    f"{bound / memory.GIB:.1f} GiB {held} this run uses {hold} for it, so the "
                    "rest sits in this computer's memory and the measurements run slower."
                ),
                flush=True,
            )
    return spills


def _refuse_whole_loads(
    recipe: Any,
    cards: list[tuple[str, int | None]],
    *,
    sharded: bool,
    offload: bool,
    quantization: str | None,
    quiet: bool = False,
    eval_mode: str = "fast",
    read_hub: bool = True,
) -> None:
    if (
        recipe.transform.backend != "trl"
        or recipe.transform.kind in _SPECIALIST_KINDS
        or importlib.util.find_spec("torch") is None
    ):
        return
    from actuator.recipes import hardware, memory
    from actuator.recipes.pipeline import _scoring_numerics
    from actuator.recipes.schema import is_gguf_source, offload_layers_active

    settings = recipe.trainer_settings
    gguf_file = getattr(recipe, "gguf_file", None)
    if (
        is_gguf_source(recipe.model, gguf_file) and settings.gguf_packed is not False
    ) or offload_layers_active(settings.offload_layers):
        return
    try:
        config = (
            memory.read_config(recipe.model, gguf_file=gguf_file)
            if read_hub
            else memory.read_config(recipe.model, read_hub=False, gguf_file=gguf_file)
        )
        quantization = quantization or memory.stored_quantization(config)
        device, dtype = _scoring_numerics(recipe)
        loaded = memory.weights(config, dtype=dtype)
        base = settings.dtype or (None if recipe.lora is not None else "float32")
        built = memory.weights(config, dtype=base, quantization=quantization, sharded=sharded)
        if settings.engram_offload in ("auto", "ram", "ssd") and isinstance(
            config.get(memory._GGUF_META), dict
        ):
            frozen_b = int(config[memory._GGUF_META].get("frozen_table_bytes", 0))
            loaded = max(0, loaded - frozen_b)
            built = max(0, built - frozen_b)
    except memory.Unavailable:
        return

    spills = _check_eval_placement(
        recipe,
        cards,
        measured=loaded + memory.OVERHEAD,
        device=device,
        dtype=dtype,
        eval_mode=eval_mode,
        quiet=quiet,
    )
    whole: list[tuple[int, str, str]] = []
    if sharded and quantization is None:
        casts = base is not None and base != memory.checkpoint_dtype(config)
        copies = max(1, len(cards) - 1 + casts)
        whole.append(
            (
                built * copies,
                (
                    "under FSDP2 every process but the first fills a copy of the whole model "
                    "here with zeros until the first one's weights reach the GPUs"
                    f"{f', and the first converts its own to {base}' if casts else ''} ("
                    f"{copies} whole {'copy' if copies == 1 else 'copies'})"
                ),
                (
                    "train a LoRA adapter on a 4-bit base (lora: {} with quantization: nf4), "
                    "whose FSDP2 load stays on the GPUs"
                ),
            )
        )
    else:
        if sharded:
            held = [
                k
                for k, on in (
                    ("training.select_best", settings.select_best),
                    ("training.save_steps", settings.save_steps),
                    ("--fsdp-offload", offload),
                )
                if on
            ]
            if held:
                whole.append(
                    (
                        built,
                        f"under quantization: nf4, {' and '.join(held)} hold the 4-bit model here",
                        f"leave out {' and '.join(held)}",
                    )
                )
    if settings.chat_template is not None and spills:
        whole.append(
            (
                loaded,
                (
                    "training.chat_template has the measurements, and a merge where one "
                    "runs, load the whole model here to resize its embeddings before placing "
                    "it, since the GPUs cannot hold it"
                ),
                (
                    "leave out training.chat_template, run on more GPUs or larger ones that "
                    "hold the model (--gpus N)"
                ),
            )
        )
    if memory.stored_quantization(config) is not None:
        whole.append(
            (
                loaded,
                (
                    "the checkpoint is stored in 4 bits, so the measurements, and the merge "
                    "after training, load it whole here and dequantize it to full precision "
                    "before placing it"
                ),
                "train from the model's 16-bit checkpoint (--low-memory holds it in 4 bits)",
            )
        )
    host = hardware.host_memory()
    over = [item for item in whole if host is not None and item[0] > host]
    if over:
        loads = "; ".join(f"{w}, about {sz / memory.GIB:.1f} GiB" for sz, w, _ in over)
        remedies = ", ".join(r for _, _, r in over)
        raise ActuatorRefusal(
            (
                "This run would hold the whole model in this computer's memory, more than "
                f"its {host / memory.GIB:.1f} GiB: {loads}. Train a smaller model, {remedies}"
                ", or run on a computer with more memory. Nothing was run."
            ),
            code="out_of_memory",
            facts={
                "need_gib": round(max(sz for sz, _, _ in over) / memory.GIB, 1),
                "host_gib": round(host / memory.GIB, 1),
            },
            remedies=({"choose": "model"},),
        )
