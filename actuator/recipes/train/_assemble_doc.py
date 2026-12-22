"""Base recipe document construction, engine/defaults configuration, budget, and comments."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes import hardware
from actuator.recipes.optimizers import is_actgra_optimizer
from actuator.recipes.schema import training_defaults
from actuator.recipes.train.constants import (
    _ALWAYS,
    _DISTILL_TEMPERATURE,
    _DISTILL_WEIGHT,
    _OFF_MLX,
    _OFF_MLX_PLAIN,
    _ON_POLICY_TEMPERATURE,
    _VISION_WHY,
    DEFAULT_EVAL,
    FULL_FINETUNING_WHY,
    Note,
    _put,
    _reward,
)
from actuator.recipes.train.fitting import _engine


def _enable_control_preserve(document: dict[str, Any], updates: Mapping[str, Any]) -> None:
    ctrl_doc = dict(document.get("control") or {})
    ctrl_doc["enabled"] = True
    ctrl_doc["preserve"] = {**dict(ctrl_doc.get("preserve") or {}), **updates}
    document["control"] = ctrl_doc


def _build_base_document(
    ctx: Any, model: str, comments: list[str]
) -> tuple[dict[str, Any], str | None]:
    no_src = (ctx.managed_env is not None or ctx.kind == "circuit_breaker") and not ctx.sources
    if no_src:
        dataset_target = None
    elif ctx.dry_run or (
        ctx.skip_split
        and len(ctx.sources) == 1
        and ctx.locals_[0] is not None
        and not ctx.system_prompt
        and not ctx.columns
    ):
        dataset_target = (
            (str(ctx.locals_[0].resolve()) if ctx.locals_[0] is not None else ctx.data[0])
            if len(ctx.data) == 1
            else str(ctx.train_rows.resolve())
        )
    else:
        dataset_target = str(ctx.train_rows.resolve())
    transform_block: dict[str, Any] = {
        "kind": ctx.kind,
        **({"dataset": dataset_target} if dataset_target is not None else {}),
    }
    preserve_block = (
        [{"probe": ctx.eval_spec, "setpoint": "no-regression"}]
        if (ctx.eval_mode != "none" and not (ctx.skip_split and ctx.eval_spec == DEFAULT_EVAL))
        else []
    )
    canary_val: bool | str = (
        True if ctx.canary_suites == ("general",) else ",".join(ctx.canary_suites)
    )
    gguf_file = ctx.typed.get("gguf_file") or getattr(ctx.args, "gguf_file", None)
    document: dict[str, Any] = {
        "run": {},
        "model": model,
        **({"gguf_file": gguf_file} if gguf_file else {}),
        "transform": transform_block,
        "budget": {},
        "eval_mode": ctx.eval_mode,
        **({"strict_gate": True} if ctx.strict_gate else {}),
        **({"export_mode": ctx.export_mode} if ctx.export_mode != "adapter" else {}),
        **({"canary": canary_val} if ctx.canary_suites else {}),
        **({"safety_audit": True} if ctx.safety_audit else {}),
        **({"epistemic": True} if ctx.epistemic else {}),
        **({"judge": ctx.judge} if ctx.judge else {}),
        "preserve": preserve_block,
    }
    if ctx.managed_env is not None:
        transform_block["environment"] = ctx.managed_env
    elif ctx.tasks:
        transform_block["environment"] = ctx.data[0]
    for key, val, msg in (
        (
            "harness",
            ctx.eff_harness,
            f"transform.harness={ctx.eff_harness}: external agent harness owning the tool loop",
        ),
        (
            "guard",
            True if ctx.eff_guard else None,
            "transform.guard=True: ATIF tool-call guard proxy enabled",
        ),
        (
            "efficiency_shaping",
            True if ctx.eff_efficiency_shaping else None,
            "transform.efficiency_shaping=True: success-gated tool-call efficiency shaping enabled",
        ),
    ):
        if val is not None:
            transform_block[key] = val
            comments.append(msg)
    if ctx.reward:
        transform_block["reward"] = _reward(ctx.reward)
        if ctx.picked is not None:
            comments.append(
                f"transform.reward={ctx.picked[0]}: inferred from dataset columns ({ctx.picked[1]})"
            )
    if ctx.kind == "distill":
        resolved_t = model if ctx.self_teacher else ctx.teacher
        transform_block["teacher_model"] = resolved_t
        if ctx.self_teacher:
            comments.append(
                (
                    f"transform.teacher_model={resolved_t}: resolved from self-teacher "
                    "(--distill-teacher self) for frozen 16-bit distillation"
                )
            )
        temp = _ON_POLICY_TEMPERATURE if ctx.on_policy else _DISTILL_TEMPERATURE
        transform_block["temperature"] = temp
        comments.append(
            (
                f"transform.temperature={temp}: "
                f"{'on-policy sampling temperature' if ctx.on_policy else 'logit distillation temperature'}"
            )
        )
    elif ctx.kind == "mopd":
        if ctx.teacher is not None:
            transform_block["teacher_model"] = ctx.teacher
            comments.append(
                f"transform.teacher_model={ctx.teacher}: typed --teacher for MOPD teacher server"
            )
        transform_block["temperature"] = _ON_POLICY_TEMPERATURE
        comments.append(
            f"transform.temperature={_ON_POLICY_TEMPERATURE}: MOPD rollout sampling temperature"
        )
    elif ctx.kind in ("grpo", "embed") and ctx.teacher is not None:
        transform_block["teacher_model"] = ctx.teacher
        comments.append(
            (
                f"transform.teacher_model={ctx.teacher}: typed --teacher "
                f"{'for GRPO advantage-level guidance' if ctx.kind == 'grpo' else 'guide model for GIST embedding loss'}"
            )
        )
    if ctx.kind in ("self_distill", "sdpo"):
        from actuator.adapters.trl.self_distill import DEFAULT_TEACHER

        tmk = ctx.teacher_model_kind_arg or DEFAULT_TEACHER
        transform_block["teacher_model_kind"], transform_block["temperature"] = (
            tmk,
            _ON_POLICY_TEMPERATURE,
        )
        comments.append(
            f"transform.teacher_model_kind={tmk}: "
            + (
                "typed --teacher-model-kind"
                if ctx.teacher_model_kind_arg is not None
                else (
                    "a moving average of the trained weights scores the answers (base: the "
                    "original weights; live: the trained weights themselves)"
                )
            )
        )
        comments.append(
            f"transform.temperature={_ON_POLICY_TEMPERATURE}: on-policy sampling temperature"
        )
    for key, val, flag in (
        (
            "teacher_weight",
            float(ctx.teacher_weight) if ctx.teacher_weight is not None else None,
            "--teacher-weight",
        ),
        ("rubric_mode", ctx.rubric_mode, "--rubric-mode"),
        (
            "reward_normalization",
            ("per_reward" if ctx.reward_normalization == "gdpo" else ctx.reward_normalization)
            if ctx.reward_normalization is not None
            else None,
            "--reward-normalization",
        ),
    ):
        if val is not None:
            transform_block[key] = val
            comments.append(f"transform.{key}={val}: typed {flag}")
    if ctx.allow_high_lr:
        document["pre_flight"] = {"allow_high_lr": True}
        comments.append(
            (
                "pre_flight.allow_high_lr=True: typed --allow-high-lr override for QLoRA "
                "GRPO learning-rate guard"
            )
        )
    return document, gguf_file


def _build_lever_availability_and_named(
    ctx: Any,
    document: dict[str, Any],
    model: str,
    gguf_file: str | None,
    engine: str | None,
    comments: list[str],
) -> tuple[dict[str, Callable[[], str | None]], dict[str, tuple[Any, str]]]:
    shared = {
        k: v for k, v in (ctx.typed.get("model_args") or {}).items() if k == "trust_remote_code"
    }
    device = ctx.typed.get("training.device")
    off_cuda = (
        f"you typed --device {device}, and the run takes it on CUDA only"
        if device not in (None, "cuda")
        else None
    )
    fsdp_off = getattr(ctx.args, "fsdp_offload", False)

    def bitsandbytes() -> str | None:
        return off_cuda or ctx.cuda_levers_unavailable(
            liger=False, bitsandbytes=True, padding_free=False, model=model, engine=engine
        )

    available: dict[str, Callable[[], str | None]] = {
        "training.use_liger_kernel": lambda: (
            off_cuda
            or (
                (
                    "--fsdp-offload keeps the output head's weight in CPU memory until the "
                    "head's forward runs, and Liger reads that weight without calling the "
                    "head"
                )
                if fsdp_off
                else ctx.cuda_levers_unavailable(
                    liger=True,
                    bitsandbytes=False,
                    padding_free=False,
                    model=model,
                    engine=engine,
                    gguf_file=gguf_file,
                    **shared,
                )
            )
        ),
        "training.padding_free": lambda: (
            off_cuda
            or ctx.cuda_levers_unavailable(
                liger=False,
                bitsandbytes=False,
                padding_free=True,
                model=model,
                engine=engine,
                gguf_file=gguf_file,
                **shared,
            )
        ),
        "training.expandable_segments": lambda: off_cuda or ctx.no_cuda,
        "training.use_vllm": ctx.vllm_unavailable,
        "quantization": bitsandbytes,
        "training.optim": lambda: (
            (
                "--fsdp-offload shares weights as PyTorch DTensors (FSDP2), which "
                "bitsandbytes 8-bit/paged optimizers do not support"
            )
            if fsdp_off
            else bitsandbytes()
        ),
    }
    if ctx.on_policy:
        _put(document, "training.distill_on_policy", True)
    mine = dict(ctx.composed)
    if engine == "mlx" and "low-memory" in ctx.names:
        from actuator.recipes import memory

        mine = {k: v for k, v in mine.items() if v[1] != "low-memory"}
        mine.update({k: (v, "low-memory") for k, v in memory.MLX_LOW.items()})
        comments.append(
            (
                "named recipe low-memory on the mlx engine: the base held in mlx-lm's 4 bits "
                "(quantization: affine4) and gradient checkpointing, in place of its CUDA "
                "levers (bitsandbytes' nf4, the paged 8-bit optimizer, Liger), which this "
                "engine does not take"
            )
        )
    if ctx.kind in ("embed", "rerank"):
        for sk in (
            "training.use_liger_kernel",
            "training.padding_free",
            "training.expandable_segments",
            "training.gradient_checkpointing",
        ):
            mine.pop(sk, None)
    if ctx.kind in ("decision", "router"):
        for sk in [
            k
            for k in mine
            if k.startswith("lora.")
            or k
            in (
                "quantization",
                "training.optim",
                "training.use_liger_kernel",
                "training.padding_free",
                "training.expandable_segments",
                "training.gradient_checkpointing",
            )
        ]:
            mine.pop(sk, None)
    return available, mine


def _configure_engine_and_defaults(
    ctx: Any,
    document: dict[str, Any],
    model: str,
    gguf_file: str | None,
    refused: tuple[str, str] | None,
    comments: list[str],
    warned: list[Note],
) -> tuple[str | None, dict[str, Callable[[], str | None]], dict[str, tuple[Any, str]]]:
    from actuator.adapters.mlx import MLX_CANNOT, is_prequantized_mlx_base, mlx_refusal

    engine = ctx.typed.get("training.engine")
    if "training.engine" not in ctx.typed:
        if refused is not None:
            engine = "trl"
            comments.append(f"training.engine=trl: fallback from {refused[0]} ({refused[1]})")
            warned.append((f"{_OFF_MLX}mlx-lm cannot train this run: {refused[1]}", _OFF_MLX_PLAIN))
        else:
            extra_trl = (
                "external agent harness runs require CUDA / TRL rather than mlx-lm"
                if ctx.eff_harness is not None
                else "--full-finetuning trains all weights; MLX trains LoRA only"
                if ctx.full
                else (
                    f"--optim {ctx.custom_opt.name} trains full BF16 weights on CUDA; MLX "
                    "trains LoRA only"
                )
                if ctx.actgra_full
                else None
            )
            engine = _engine(
                ctx.kind,
                ctx.typed,
                comments,
                warned,
                apple=ctx.apple,
                no_cuda=ctx.no_cuda,
                trl_rows=ctx.trl_rows or extra_trl,
                mac_lacks=ctx.mac_lacks,
            )
        if engine is not None:
            _put(document, "training.engine", engine)
    if engine == "mlx" and is_prequantized_mlx_base(model, read_hub=not ctx.dry_run):
        if ctx.explicit_export_mode in ("adapter", "lora-gguf"):
            raise ActuatorRefusal(
                f"model: {model} is a pre-quantized MLX checkpoint (config.json declares MLX quantization), "
                f"so --export {ctx.explicit_export_mode} cannot produce a portable PEFT or GGUF LoRA adapter "
                "(PEFT/PyTorch and llama.cpp cannot load MLX-packed quantized base weights). "
                "Use --export merged to fuse and dequantize into export-native/, or train a 16-bit Hugging Face "
                "base model with quantization: affine4. Nothing was written.",
                code="compat_conflict",
                facts={
                    "model": model,
                    "export_mode": ctx.explicit_export_mode,
                    "prequantized_mlx": True,
                },
                remedies=(
                    {"flag": "--export merged"},
                    {"note": "or use a 16-bit Hugging Face base model with quantization: affine4"},
                ),
            )
        document["export_mode"] = "merged"
        comments.append(
            "export_mode=merged: pre-quantized MLX base fuses and dequantizes into export-native/"
        )
    if ctx.kind in ("embed", "rerank"):
        ec = ctx.embed_cfg
        embed_doc: dict[str, Any] = {
            "loss": ec["embed_loss"] or "auto",
            "mini_batch_size": ec["embed_mini_batch"] if ec["embed_mini_batch"] is not None else 16,
            **{
                k: ec[k]
                for k in ("matryoshka_dims", "query_prefix", "document_prefix")
                if ec[k] not in (None, "")
            },
        }
        document["transform"]["embed"] = embed_doc
        comments.append(
            f"transform.embed: {ctx.kind} (loss={embed_doc['loss']}"
            + (f", matryoshka_dims={ec['matryoshka_dims']}" if ec["matryoshka_dims"] else "")
            + ")"
        )
    for key, (value, why) in _ALWAYS.items():
        if key == "control" and (
            engine == "mlx" or ctx.kind in ("embed", "rerank", "decision", "router")
        ):
            comments.append(
                "control: omitted on MLX engine"
                if engine == "mlx"
                else f"control: omitted on {ctx.kind}"
            )
            continue
        _put(document, key, dict(value) if isinstance(value, Mapping) else value)
        comments.append(f"{key}={value}: {why}")
    if ctx.preserve_safety and engine != "mlx":
        updates: dict[str, Any] = {"safety_anchor": True}
        if ctx.safety_data is not None:
            updates["safety_dataset"] = str(Path(str(ctx.safety_data)).expanduser().resolve())
        _enable_control_preserve(document, updates)
        comments.append(
            (
                "control.preserve.safety_anchor=True: interleaves Safe-SFT safety KL "
                "anchoring (--preserve-safety) and enables the paired 2x2 safety calibration "
                "audit"
            )
        )
    if getattr(ctx.args, "agem", False):
        if engine == "mlx":
            raise ActuatorRefusal(
                mlx_refusal(
                    [(MLX_CANNOT["preserve"], "--agem", "leave out", "--agem")],
                    engine="Leave out --engine mlx",
                    ends="Nothing was written.",
                )
            )
        _enable_control_preserve(document, {"project_conflicts": True})
        comments.append(
            (
                "control.preserve.project_conflicts=True: A-GEM gradient conflict projection "
                "requested via --agem"
            )
        )
    defaults = training_defaults(ctx.kind, lora=ctx.use_lora, on_policy=ctx.on_policy)
    if is_actgra_optimizer(ctx.chosen_optim if isinstance(ctx.chosen_optim, str) else None):
        if ctx.kind == "sft":
            defaults["training.learning_rate"] = (
                3e-6,
                "full-weight ActGRA SFT learning rate (scaled for projected-basis updates)",
            )
        elif ctx.kind in ("orpo", "dpo"):
            defaults["training.learning_rate"] = (
                1e-6,
                f"full-weight ActGRA {ctx.kind.upper()} learning rate",
            )
        defaults.setdefault(
            "training.gradient_checkpointing",
            (True, "ActGRA low-memory full-weight training keeps activation memory bounded"),
        )
    typed_ta = ctx.typed.get("trainer_args") or {}
    for key, (value, why) in defaults.items():
        if key not in ctx.typed and not (
            key.startswith("trainer_args.") and key.removeprefix("trainer_args.") in typed_ta
        ):
            _put(document, key, value)
            comments.append(f"{key}={value}: default chosen because {why}")
    if ctx.full:
        comments.append(f"lora: not written: {FULL_FINETUNING_WHY}")
    elif ctx.actgra_full:
        comments.append(
            (
                f"lora: not written: --optim {ctx.custom_opt.name} trains all model weights "
                "with no LoRA adapter"
            )
        )
    if ctx.kind == "distill" and not ctx.on_policy and "training.distill_weight" not in ctx.typed:
        _put(document, "training.distill_weight", _DISTILL_WEIGHT)
        comments.append(
            (
                f"training.distill_weight={_DISTILL_WEIGHT}: the teacher-fidelity weight, "
                "fixed (no controller); a starting point with no published source"
            )
        )
    available, mine = _build_lever_availability_and_named(
        ctx, document, model, gguf_file, engine, comments
    )
    return engine, available, mine


def _apply_budget_and_auto_lr(
    ctx: Any, document: dict[str, Any], comments: list[str], processes: int
) -> None:
    for attr, key, flag, label in (
        ("max_cost_usd", "max_cost_usd", "--max-cost-usd", "hard USD spend cap (--max-cost-usd)"),
        (
            "gpu_hourly_usd",
            "gpu_hourly_usd",
            "--gpu-hourly-usd",
            "hourly GPU compute rate (--gpu-hourly-usd)",
        ),
    ):
        raw_val = getattr(ctx.args, attr, None)
        if raw_val is not None:
            if isinstance(raw_val, bool) or float(raw_val) <= 0.0:
                raise ActuatorRefusal(
                    (
                        f"{flag} must be a positive "
                        f"{'USD amount' if attr == 'max_cost_usd' else 'USD/hr rate'}, got "
                        f"{raw_val!r}. Nothing was written."
                    )
                )
            document.setdefault("budget", {})[key] = float(raw_val)
            comments.append(f"budget.{key}={float(raw_val):g}: {label}")
    raw_lr_mode = (
        ctx.typed.get("training.lr_mode")
        or getattr(ctx.args, "lr_mode", None)
        or (document.get("training") or {}).get("lr_mode")
    )
    if raw_lr_mode is None:
        return
    norm = str(raw_lr_mode).strip().lower()
    if norm not in ("fixed", "auto"):
        raise ActuatorRefusal(
            f"--lr-mode must be 'fixed' or 'auto', got {raw_lr_mode!r}. Nothing was written."
        )
    if norm != "auto":
        return
    from actuator.recipes.plan import compute_auto_lr, default_reference_batch

    _put(document, "training.lr_mode", "auto")
    if not any(c.startswith("training.lr_mode=") for c in comments):
        comments.append(
            "training.lr_mode=auto: opt-in automatic learning-rate scaling (--lr-mode auto)"
        )
    if "training.learning_rate" not in ctx.typed:
        tr_doc = document.get("training") or {}
        has_lora = document.get("lora") is not None
        lr_def = training_defaults(ctx.kind, lora=has_lora, on_policy=ctx.on_policy)
        bs = int(
            tr_doc.get("per_device_train_batch_size")
            or lr_def["training.per_device_train_batch_size"][0]
        )
        acc = int(
            tr_doc.get("gradient_accumulation_steps")
            or lr_def["training.gradient_accumulation_steps"][0]
        )
        eff_batch = max(1, bs * acc * max(1, int(processes)))
        ref_batch = default_reference_batch(ctx.kind, lora=has_lora, on_policy=ctx.on_policy)
        auto_lr = compute_auto_lr(
            ctx.kind, eff_batch, lora=has_lora, on_policy=ctx.on_policy, reference_batch=ref_batch
        )
        _put(document, "training.learning_rate", auto_lr)
        comments[:] = [c for c in comments if not c.startswith("training.learning_rate=")]
        comments.append(
            (
                f"training.learning_rate={auto_lr:g}: auto-scaled via sqrt(effective_batch="
                f"{eff_batch} / {ref_batch}) (--lr-mode auto)"
            )
        )


def _append_device_and_prompt_comments(
    ctx: Any, document: dict[str, Any], engine: str | None, comments: list[str]
) -> None:
    if ctx.apple and engine != "mlx" and ctx.mps is not False:
        for k, v in (("training.device", "mps"), ("training.dtype", "float32")):
            if k not in ctx.typed:
                _put(document, k, v)
        comments.append(
            "training.device=mps, training.dtype=float32: this Mac's GPU"
            + ("" if ctx.mps else ", if it is available (torch is not installed here to ask)")
            + "; float32 without autocast is the precision MPS reproduces at a fixed seed"
        )
    elif engine != "mlx":
        comments.append(
            (
                "the device: CUDA when present, else the CPU, unless training.device "
                "declares one (with training.dtype)"
            )
            + ("; torch cannot use this Mac's GPU here" if ctx.apple else "")
            + (
                (
                    "; on the CPU the model loads, trains and is judged in float32 with no "
                    "autocast unless training.dtype declares another, since PyTorch computes "
                    "bfloat16 several times slower on this processor"
                )
                if ctx.no_cuda is not None and not hardware.processor_bfloat16()
                else ""
            )
        )
    if ctx.kind == "sft" and "training.assistant_only_loss" not in ctx.typed:
        comments.append(
            (
                "training.assistant_only_loss: undeclared: off, since "
                f"{_VISION_WHY.format('assistant-only loss')}; the receipt records it"
            )
            if ctx.images
            else (
                "training.assistant_only_loss: undeclared: the mlx engine trains on the "
                "answer only (mlx-lm's mask_prompt, the last turn of a conversation); the "
                "receipt records it"
            )
            if engine == "mlx"
            else (
                "training.assistant_only_loss: undeclared: trains on the assistant's turns "
                "only wherever TRL supports it; the receipt records it"
            )
        )
    if (
        ctx.rows is not None
        and ctx.rows.shape
        in ("prompt-completion", "preference", "unpaired-preference", "prompt-only")
        and not ctx.images
    ):
        comments.append(
            (
                "your text prompts and answers train and are judged as chat turns through "
                "the model's chat template, the form chat and every export ask it in; a "
                "model with no chat template, or a file whose prompts were mostly written "
                "with its chat markup, trains them as written"
            )
        )
    if (
        ctx.kind in ("sft", "distill", "dpo", "kto", "orpo", "simpo", "reward")
        and not ctx.on_policy
    ):
        if "training.enable_thinking" not in ctx.typed:
            comments.append(
                "training.enable_thinking: undeclared: where the model's chat template can turn thinking on and off "
                "and no answer in your data holds reasoning, the run is judged and chats with thinking off, so both "
                "models answer directly, and trains with thinking off too, on exactly what it is judged on; where the "
                "template's default writes that same text (Qwen3's), it trains at the default, on each whole answer "
                "as the template writes it, its empty thinking block included, so the model answers directly however "
                "it is asked; otherwise the template's own default; the receipt records it"
            )
        comments.append(
            (
                "the verdict's checked replies: greedy (the most likely next token each "
                "time), the same for both models, up to each model's own longest reply (at "
                "least 1024 tokens)"
            )
        )
