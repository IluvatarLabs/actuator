"""Recipe-to-Settings conversion, low-memory toggles, and human-readable memory descriptions."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from actuator.recipes import named
from actuator.recipes.memory.config_io import read_config
from actuator.recipes.memory.estimate import estimate, outside, weights
from actuator.recipes.memory.lora_targets import experts_adapted
from actuator.recipes.memory.types import (
    _BYTES,
    _PAIRED,
    GIB,
    Estimate,
    Settings,
    Unavailable,
    _extract_shape,
    _has_counted,
    _liger_loss,
    _mlx_will_fuse,
    _shape,
    as_loaded,
    share,
)
from actuator.recipes.optimizers import (
    get_custom_optimizer,
    is_actgra_optimizer,
    is_custom_optimizer,
)
from actuator.recipes.schema import (
    TOGGLE_KINDS,
    ApplianceRecipe,
    is_gguf_source,
    parse_recipe,
    run_dtype,
    training_defaults,
)

MLX_LOW: dict[str, Any] = {"quantization": "affine4", "training.gradient_checkpointing": True}
_UNCOUNTED = (
    "before the activations, which are not estimated for this model's layers, so whether a batch "
    "fits is found when training starts (actuator train writes the method's least per-device "
    "batch, with the accumulation that keeps the rows per optimizer step)"
)
_METHOD_WORDS = {
    "dpo": "DPO",
    "kto": "KTO",
    "orpo": "ORPO",
    "simpo": "SimPO",
    "grpo": "GRPO",
    "sdpo": "SDPO",
    "mopd": "MOPD",
    "embed": "embedding fine-tuning",
    "rerank": "reranker fine-tuning",
    "distill": "distillation",
    "self_distill": "self-distillation",
    "reward": "reward-model training",
    "cartridge": "KV-cache cartridge training",
    "circuit_breaker": "circuit-breaker training",
}


def low_keys(s: Settings) -> dict[str, Any]:
    """Applicable ``--low-memory`` levers that are currently off under ``s``."""
    if is_custom_optimizer(s.optim) or s.graft_branch_width > 0:
        return {}
    if s.engine == "mlx":
        return {
            k: v
            for k, v in MLX_LOW.items()
            if not (k == "quantization" and (not s.lora or s.quantization is not None))
            and not (k == "training.gradient_checkpointing" and s.gradient_checkpointing is True)
        }
    if s.device not in (None, "cuda"):
        return {}
    return {
        k: v
        for k, v in named.read("low-memory").items()
        for f in (k.removeprefix("training."),)
        if not (
            getattr(s, f) == v
            or (f == "quantization" and not s.lora)
            or (f == "optim" and "8bit" in (s.optim or ""))
            or (f == "use_liger_kernel" and s.kind not in TOGGLE_KINDS["use_liger_kernel"][0])
        )
    }


def low_memory(s: Settings) -> Settings:
    """Apply every applicable ``--low-memory`` lever to ``s``."""
    return replace(s, **{key.removeprefix("training."): v for key, v in low_keys(s).items()})


def _lower(config: Mapping[str, Any], s: Settings) -> list[tuple[dict[str, Any], Estimate]]:
    low = low_keys(s)
    rows: list[tuple[str, Any, Estimate]] = [
        (k, v, estimate(config, replace(s, **{k.removeprefix("training."): v})))
        for k, v in low.items()
    ]
    if len(low) > 1:
        rows.append(("recipe", "low-memory", estimate(config, low_memory(s))))
    if s.gradient_checkpointing is False and _extract_shape(config) is not None:
        rows.append(
            (
                "training.gradient_checkpointing",
                True,
                estimate(config, replace(s, gradient_checkpointing=True)),
            )
        )
    return [({"key": k, "value": v, "peak_gib": round(e.peak / GIB, 1)}, e) for k, v, e in rows]


def _estimated(
    document: Mapping[str, Any],
) -> tuple[Settings, Estimate, list[tuple[dict[str, Any], Estimate]]]:
    recipe = parse_recipe(document)
    config = read_config(recipe.model, gguf_file=recipe.gguf_file)
    s = as_loaded(config, settings_of(recipe))
    return s, estimate(config, s), _lower(config, s)


def _of(s: Settings, e: Estimate) -> str:
    return f"{basis(s)} in {e.dtype}" + ("" if e.activations is not None else f", {_UNCOUNTED}")


def toggles(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [row for row, _ in _estimated(document)[2]]


def summary(document: Mapping[str, Any]) -> dict[str, Any]:
    s, main, rows = _estimated(document)
    return {
        "peak_gib": round(main.peak / GIB, 1),
        "basis": _of(s, main),
        "toggles": [row for row, _ in rows],
    }


def _reward_model(model: str, *, read_hub: bool = True) -> int:
    config = read_config(model, read_hub=read_hub)
    if _has_counted(config):
        return weights(config)
    shape = replace(_shape(config), tied=True)
    return shape.parameters * _BYTES[shape.dtype]


def settings_of(
    recipe: ApplianceRecipe,
    *,
    strict_eval: bool = False,
    device: str | None = None,
    read_hub: bool = True,
) -> Settings:
    """Convert ``recipe`` into estimator :class:`Settings`."""
    kind = recipe.transform.kind
    t = recipe.trainer_settings
    declared = getattr(recipe.training, "max_length", None) is not None
    if t.padding_free and not t.packing and not (t.engine == "actuator" and declared):
        raise Unavailable(
            f"training.padding_free without training.packing, and with no training.max_length "
            f"declared, applies no length (TRL joins each micro-batch's rows into one "
            f"sequence), so the activations are bounded by the sum of the training data's "
            f"{t.per_device_train_batch_size} longest rows "
            "(training.per_device_train_batch_size), which the estimate does not read; without "
            "them the other terms are no bound on the peak"
        )
    is_graft = bool(t.route_flagged)
    graft_width = (
        (int(t.graft_branch_width) if getattr(t, "graft_branch_width", None) is not None else 128)
        if is_graft
        else 0
    )
    custom_opt = get_custom_optimizer(t.optim)
    if t.dtype is not None:
        dtype = t.dtype
    elif custom_opt is not None and custom_opt.requires_bf16_weights:
        dtype = "bfloat16"
    elif t.engine == "mlx":
        dtype = None
    else:
        from actuator.recipes import hardware

        here = device or ("cuda" if hardware.detect().kind == "cuda" else "cpu")
        dtype = run_dtype(None, t.device or here, fast_bfloat16=hardware.processor_bfloat16()) or (
            None if (recipe.lora is not None or is_graft) else "float32"
        )
    lora = recipe.lora is not None
    passed = dict(recipe.lora_args) if lora else {}
    teacher = 0
    if kind == "distill" and recipe.transform.teacher_models:
        teacher = sum(
            weights(read_config(spec, read_hub=read_hub))
            for spec in dict.fromkeys(recipe.transform.teacher_models.values())
        )
    elif kind in ("distill", "grpo") and recipe.transform.teacher_model is not None:
        teacher = weights(read_config(recipe.transform.teacher_model, read_hub=read_hub))
    scorers = 0
    if kind in ("grpo", "sdpo"):
        for item in (recipe.transform.reward or "").split(","):
            head, eq, _ = item.rpartition("=")
            entry = (head if eq else item).strip()
            if entry.startswith("rm:"):
                rm_spec = entry.removeprefix("rm:").strip()
                if rm_spec:
                    scorers += _reward_model(rm_spec, read_hub=read_hub)
    grpo_beta = recipe.effective_grpo_beta() if kind == "grpo" else 0.0
    self_copy = kind in ("self_distill", "sdpo") and (
        getattr(recipe.transform, "teacher_model_kind", None) or "ema"
    ) in ("base", "ema")
    precompute_ref = bool((recipe.trainer_args or {}).get("precompute_ref_log_probs", False))
    reference = (t.engine == "mlx" and kind in ("dpo", "grpo")) or (
        not lora
        and (
            (kind == "dpo" and not precompute_ref)
            or kind == "kto"
            or (kind == "grpo" and (bool(t.beta) or grpo_beta > 0.0))
            or self_copy
        )
    )
    exp_cfg = getattr(recipe, "export", None)
    exp_fmt = (
        (str(getattr(exp_cfg, "format", "") or "").strip().lower() or None)
        if exp_cfg is not None
        else None
    )
    if t.engine == "mlx":
        from actuator.adapters.mlx import is_prequantized_mlx_base

        prequant = is_prequantized_mlx_base(recipe.model, read_hub=read_hub)
        eff_export = (
            "merged"
            if (
                prequant
                or recipe.export_mode == "merged"
                or recipe.transform.merge_back is not None
            )
            else "adapter"
        )
    else:
        eff_export = recipe.export_mode
    return Settings(
        lora=lora,
        dtype=dtype,
        batch=t.per_device_train_batch_size,
        length=t.max_length,
        lora_r=0 if recipe.lora is None else recipe.lora.r,
        quantization=recipe.quantization,
        gradient_checkpointing=t.gradient_checkpointing,
        optim=t.optim,
        activation_offloading=t.activation_offloading,
        use_liger_kernel=t.use_liger_kernel,
        kind=kind,
        reference=reference,
        teacher=teacher,
        on_policy=kind in ("grpo", "self_distill", "sdpo", "mopd")
        or (kind == "distill" and t.distill_on_policy),
        reward_model=scorers,
        engine=t.engine,
        modules_to_save=tuple(passed.get("modules_to_save") or ()),
        lora_targets=recipe.lora.targets if lora else "all-linear",
        lora_experts=lora and experts_adapted(recipe.lora.targets, recipe.lora.dropout, passed),
        vllm=bool(t.use_vllm),
        device=t.device,
        strict_eval=strict_eval or recipe.eval_mode == "strict",
        experts_in_4bit=t.experts_in_4bit,
        gguf_packed=t.gguf_packed,
        offload_layers=t.offload_layers,
        engram_offload=t.engram_offload,
        vram_limit_gb=t.vram_limit_gb,
        gguf_source=is_gguf_source(recipe.model, recipe.gguf_file),
        lora_merge_aware=getattr(t, "lora_merge_aware", None),
        moe_router=getattr(t, "moe_router", None),
        graft_branch_width=graft_width,
        actgra_rank=int(t.actgra_rank) if getattr(t, "actgra_rank", None) is not None else 128,
        actgra_remainder_bits=int(t.actgra_remainder_bits)
        if getattr(t, "actgra_remainder_bits", None) is not None
        else 4,
        vllm_weight_sharing=getattr(t, "vllm_weight_sharing", None),
        export_mode=eff_export,
        export_format=exp_fmt,
    )


def train_default_settings(
    *, engine: str | None = None, device: str | None = None, strict_eval: bool = False
) -> Settings:
    """Default LoRA SFT :class:`Settings` matching ``actuator train``."""
    tr = {k.split(".")[-1]: v for k, (v, _) in training_defaults("sft", lora=True).items()}
    return Settings(
        lora=True,
        dtype="float32" if device == "mps" and engine != "mlx" else None,
        batch=tr["per_device_train_batch_size"],
        length=tr["max_length"],
        lora_r=tr["r"],
        gradient_checkpointing=None,
        lora_targets=tr["targets"],
        lora_experts=experts_adapted(tr["targets"], tr["dropout"], {}),
        engine=engine,
        device=device,
        strict_eval=strict_eval,
    )


def basis(s: Settings) -> str:
    """Human-readable summary of what ``s`` estimates."""
    method = (
        f"GRAFT (branch width {s.graft_branch_width})"
        if (not s.lora and s.graft_branch_width > 0)
        else (
            f"full fine-tuning (ActGRA rank {s.actgra_rank}, {s.actgra_remainder_bits}-bit "
            "remainder)"
        )
        if (not s.lora and is_actgra_optimizer(s.optim))
        else "full fine-tuning"
        if not s.lora
        else "QLoRA"
        if s.quantization
        else "LoRA"
    )
    where = " (MLX)" if s.engine == "mlx" else ""
    if s.kind == "sft":
        return f"{method}{where} at batch {s.batch} x {s.length} tokens"
    what = "completions" if s.on_policy else "tokens"
    pairs = ", two sequences per row (chosen and rejected)" if s.kind in _PAIRED else ""
    return (
        f"{_METHOD_WORDS.get(s.kind, s.kind)} with {method}{where} at batch {s.batch} x "
        f"{s.length} {what}{pairs}"
    )


def _gib(n: int) -> str:
    return f"{n / GIB:.1f}"


def describe(document: Mapping[str, Any], *, gpus: int = 1) -> str:
    """Format a YAML comment block summarizing memory estimates and toggle trade-offs."""
    try:
        s, main, options = _estimated(document)
    except Unavailable as why:
        return _comment([f"Memory estimate: none here: {why}. The run proceeds as written."])
    held = " and ".join(
        n
        for n, on in (
            ("teacher", s.teacher),
            ("reward model", s.reward_model),
            ("reference", s.reference),
        )
        if on
    )
    frozen = f" + the frozen {held} {_gib(main.frozen)}" if main.frozen else ""
    runtime_kind = (
        "the Mac engine's runtime and Actuator's own process beside it"
        if s.engine == "mlx"
        else (
            "GPU runtime and allocator reserve, and what moving the model from the CPU to "
            "this Mac's GPU leaves held"
        )
        if s.device == "mps"
        else "GPU runtime and allocator reserve"
    )
    overhead = f" + overhead {_gib(main.overhead)} ({runtime_kind})."
    device_label = "unified memory" if s.engine == "mlx" else "the training device"
    if main.training is None:
        lines = [
            (
                "Memory estimate, from the model's config.json and safetensors header (an "
                f"estimate, not a measurement): at least {_gib(main.peak)} GiB on "
                f"{device_label}, {basis(s)} in {main.dtype}, {_UNCOUNTED}."
            ),
            (
                f"Training before its activations {_gib(main.floor)} GiB: weights "
                f"{_gib(main.weights)}{frozen} + optimizer {_gib(main.optimizer)} + gradients "
                f"{_gib(main.gradients)}{overhead}"
            ),
        ]
    else:
        tail = (
            (
                f"Every sampled completion is taken at the full {s.length} tokens; the "
                "prompts' own tokens are not counted."
            )
            if s.on_policy
            else f"Every sequence is taken at the full {s.length} tokens."
        )
        lines = [
            (
                "Memory estimate, from the model's config.json (an estimate, not a "
                f"measurement): about {_gib(main.peak)} GiB on {device_label} at its peak, "
                f"{basis(s)} in {main.dtype}."
            ),
            (
                f"Training {_gib(main.training)} GiB: weights {_gib(main.weights)}{frozen} + "
                f"optimizer {_gib(main.optimizer)} + gradients {_gib(main.gradients)} + "
                f"activations {_gib(main.activations)} ({_activations(s)}){overhead} {tail}"
            ),
        ]
    if main.host_ram_bytes or main.ssd_mmap_bytes:
        parts = [f"VRAM {_gib(main.weights)} GiB"]
        if main.host_ram_bytes:
            parts.append(f"Tier-2 host RAM {_gib(main.host_ram_bytes)} GiB")
        if main.ssd_mmap_bytes:
            parts.append(f"Tier-3 SSD mmap/stream {_gib(main.ssd_mmap_bytes)} GiB")
        if main.offloaded_layers:
            parts.append(
                f"layers: {main.resident_layers} resident / {main.offloaded_layers} streamed"
            )
        lines.append("3-tier memory placement: " + ", ".join(parts) + ".")
    if s.lora and s.modules_to_save:
        named_mods = ", ".join(s.modules_to_save)
        lines.append(
            (
                f"lora_args.modules_to_save ({named_mods}): PEFT trains a copy of each module "
                f"it names whole beside the adapter, here {main.saved:,} parameters, counted "
                "with their gradients and optimizer state."
            )
            if main.saved
            else (
                f"lora_args.modules_to_save ({named_mods}) names none of this model's modules "
                "as the estimate reads them, so nothing is counted for it."
            )
        )
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm, is_sequential_vllm

    training = document.get("training") or {}
    if is_colocated_vllm(training.get("use_vllm"), training.get("vllm_mode")):
        lines.append(
            (
                "vLLM, generating on the same GPU, takes its own share of the GPU's memory "
                "besides this (TRL's vllm_gpu_memory_utilization, 0.3 by default)."
            )
        )
    elif is_sequential_vllm(training.get("vllm_mode"), use_vllm=training.get("use_vllm")):
        lines.append(
            (
                "vLLM runs sequentially (stop-and-swap) on this GPU while training is paused "
                "on CPU, so it takes zero colocated GPU VRAM share alongside training."
            )
        )
    term = main.floor if main.training is None else main.training
    if main.after > term or s.engine == "mlx" or s.device == "mps":
        out_txt = outside(s)
        lines.append(
            f"{out_txt[0].upper()}{out_txt[1:-1]}: {_gib(main.after)} GiB"
            + (", the peak." if main.after >= main.peak and main.after > term else ".")
        )
    elif main.scoring > term:
        lines.append(
            (
                "Strict evaluation loads "
                f"{'the exported model, merged' if s.lora else 'the exported model'} in "
                f"{main.dtype} on the same device: {_gib(main.scoring)} GiB, the peak."
            )
        )
    fit_note = _hardware_fit_note(document, s, main, gpus=gpus)
    if fit_note:
        lines.append(fit_note)
    if options:
        lines.append("Peak with each toggle (its recipe key):")
    rows = []
    for row, e in options:
        t_val = e.floor if e.training is None else e.training
        peak_note = ""
        if max(e.scoring, e.after) > t_val:
            peak_why = (
                "the full-precision load"
                if e.scoring >= e.after
                else (
                    "the fuse and scoring after training"
                    if _mlx_will_fuse(s)
                    else "the scoring after training"
                )
                if s.engine == "mlx"
                else "loading the model"
            )
            peak_note = f" (training {_gib(t_val)}; the peak is {peak_why})"
        rows.append(f"    {row['peak_gib']:>5.1f} GiB  {_label(row)}{peak_note}")
    return _comment(lines, rows)


def _hardware_fit_note(
    document: Mapping[str, Any], s: Settings, main: Estimate, *, gpus: int = 1
) -> str | None:
    from actuator.recipes import hardware

    machine = hardware.detect()
    if machine.kind == "cpu":
        return None
    if machine.kind == "mps":
        if s.engine != "mlx" and s.device != "mps":
            return None
        card = hardware.mac_room()
        if card is None:
            return None
        room = card
        processes = 1
        where = f"the {_gib(card)} GiB this Mac lets its graphics use"
    else:
        if s.device not in (None, "cuda") or not machine.gpu_memory_gib:
            return None
        from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

        tr = document.get("training") or {}
        serves_vllm = is_dedicated_vllm_server(tr.get("vllm_mode"), use_vllm=tr.get("use_vllm"))
        req = max(1, int(gpus))
        processes = max(1, req - 1) if serves_vllm and req > 1 else req
        cards = list(
            machine.gpu_memory_gib[:-1]
            if (serves_vllm and len(machine.gpu_memory_gib) > 1)
            else machine.gpu_memory_gib
        )
        card = int(min(cards[:processes] or machine.gpu_memory_gib) * GIB)
        room = int(card * (1 - hardware.colocated_share(document)[0]))
        where = (
            f"each GPU's {_gib(card)} GiB across {processes} GPUs"
            if processes > 1
            else f"this GPU's {_gib(card)} GiB"
        )
    each = share(main, processes, card)
    if each.floor > room:
        return (
            f"Warning: this plan needs at least {_gib(each.floor)} GiB, more than {where}, so "
            "the run will be refused before the download."
        )
    if each.need is not None and each.need > room:
        remedy = (
            "lower the per-device batch size or enable --low-memory"
            if low_keys(s)
            else "lower the per-device batch size"
        )
        return f"Warning: this plan needs about {_gib(each.need)} GiB, more than {where}; {remedy}."
    return None


def _label(row: Mapping[str, Any]) -> str:
    if row["key"] == "recipe":
        return f"all of these: --{row['value']}"
    val = row["value"]
    return f"{row['key']}: {str(val).lower() if isinstance(val, bool) else val}"


def _activations(s: Settings) -> str:
    loss = (
        ""
        if (s.kind == "reward" or _liger_loss(s))
        else "both models' full-vocabulary logits and their divergence"
        if s.kind == "distill"
        else "both scorings' full-vocabulary scores over the sampled answers"
        if s.kind == "self_distill"
        else "the full-vocabulary logits"
        if s.kind != "sft"
        else "the chunked loss's tensors"
    )
    ckpt = (
        bool(s.gradient_checkpointing)
        if s.engine == "mlx"
        else (s.gradient_checkpointing is not False)
    )
    if not ckpt and not s.activation_offloading:
        return "every layer's activations" + (f" plus {loss}" if loss else "")
    one = "one layer's activations" if s.activation_offloading else "one layer recomputed"
    peak = f"the larger of {one} and {loss}" if loss else one
    return (
        f"{peak}; offloading keeps the rest in CPU memory"
        if s.activation_offloading
        else f"the layer inputs kept for the backward pass plus {peak}"
    )


def _comment(paragraphs: Sequence[str], rows: Sequence[str] = ()) -> str:
    wrap = {"break_long_words": False, "break_on_hyphens": False}
    lines = [
        line
        for text in paragraphs
        for line in textwrap.wrap(text, 88, initial_indent="# ", subsequent_indent="#   ", **wrap)
    ]
    return "\n".join([*lines, *(f"# {row}" for row in rows)]) + "\n\n"
