"""The receipt's ``training`` block, read off a trained TRL trainer.

Every value but ``method`` comes from objects transformers, accelerate, TRL and PEFT
resolved, or Actuator's own engine installed (its fast path's reports), read right after
``train()`` returns and before anything moves the model;
``method`` is the kind the recipe declared, which the trainer was built from. Two are
derived: the arguments' digest, and ``autocast`` (accelerate's mixed-precision mode is
not ``"no"``).

The trainer's final log row carries transformers' training-loop time; the trainer logs at
TRL's own cadence (``logging_steps``, every 10 optimizer steps), each row TRL's metrics
averaged since the row before. ``tokens_seen`` is TRL's ``num_tokens``, a running total, as
the last row that has it holds it: the non-padding input tokens on SFT, DPO and KTO (the
attention-mask sum, or the flattened length when padding-free), the prompt-plus-completion
tokens on GRPO. ORPO logs none, so it is ``null`` with the reason under ``unmeasured``.
``reward`` and ``reward_std`` are present on GRPO only: TRL's run means of each step's
mean reward and of its spread across completions, the logged means weighted by the
optimizer steps each covers (TRL records one value per generation batch, by default one
per step). A ``reward_std`` of 0 means every step's rewards were equal, so no completion
had an advantage to learn from. ``shortcuts``, also GRPO's, is what the run's watch for answers
passing by a shortcut saw while it trained (``probes.integrity.OnlineShortcutMonitor.summary``:
the answers watched, each sign's count, its warnings in words). ``pairs_shortened`` and
``pairs_dropped`` are present on ORPO
only: the training pairs with an answer cut to fit ``max_length`` and the pairs left out
because their prompt alone fills it (``methods.pairs_within``, stamped on the trainer).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from actuator.audit.evidence import digest_bytes

__all__ = ["per_device_batch", "read_back"]


def read_back(trainer: Any, method: str) -> dict[str, Any]:
    """The ``training`` mapping, called right after ``train()`` returns.

    ``method`` is the recipe's ``transform.kind``, which the trainer was built from: passed
    in, not read back. Precision is the
    model's state when this is called, so a caller that moves the model to score it
    calls this first; the device is the one this process trained on (the arguments'), since
    the model's reads ``cpu`` under the FSDP2 offload. Checkpointing is the arguments'
    ``gradient_checkpointing``, the setting the run's checkpointing is switched on from:
    transformers switches the model's on from it when training starts (5.15.1
    ``trainer.py:1400-1401``), and the unsloth engine passes the same setting to Unsloth's loader
    (``unsloth._arguments``). The model's own module flags are not read: a training loop may clear
    them before ``train()`` returns. ``beta`` is the configured starting value; a
    controller's writes to the live coefficient are the receipt's interventions. ``distill_weight``
    is likewise the weight the trainer was built with (a controller's writes are the
    interventions). ``max_length`` is the
    completion length on GRPO and on-policy distillation (``max_completion_length``;
    ``GRPOConfig`` and ``DistillationConfig`` have no ``max_length``) and the sequence length
    elsewhere; null on SFT's padding-free route
    without packing, which TRL runs with none (no row truncated on the TRL engine; Unsloth's
    ``max_seq_length`` on its own), the reason under ``unmeasured``; the actuator engine applies a
    ``training.max_length`` the recipe declares there and reads it back, and with none declared
    truncates nothing and reads null with its reason (``appliance._sft``). ``packing`` is the
    arguments' where the config has one (SFT's). A key a
    method does not have is absent, not null.

    ``trainer_args_sha256`` identifies the trainer's arguments object: two runs of one
    recipe on one control path digest equal. It does not identify the model, the data,
    or a coefficient held outside ``args`` (the distillation temperature and weight),
    and ``attach`` forces ``restore_callback_states_from_checkpoint``, so a run with
    control omitted digests differently from the same recipe attached.

    The memory and speed toggles are read off the objects that apply them: ``optim`` is the
    arguments' resolved name and ``optimizer_class`` the module-qualified class of the
    optimizer that stepped (unwrapped from accelerate's); bitsandbytes' 8-bit and paged
    AdamW is ``bitsandbytes.optim.adamw.AdamW``, whose bits and paging transformers sets
    from the name. ``padding_free`` is the trainer's own resolved flag where it keeps one
    (SFT turns it on for bfd packing; DPO turns it off), ``activation_offloading`` and
    ``use_liger_kernel`` the arguments'; a method whose config has no ``padding_free`` or
    ``activation_offloading`` has no such key here. ``liger_kernel_config`` is the arguments'
    too, present only where one was passed: every kernel ``false`` on DPO beside the unsloth
    engine (``appliance.LIGER_KERNELS_OFF``), where ``use_liger_kernel`` selects only TRL's
    chunked log-probabilities and Unsloth's kernels stay; on the actuator engine, ``swiglu``
    ``false`` where the fused LoRA replaced an MLP's forward and ``rms_norm`` ``false`` where
    the engine's own RMSNorm is active (``fastpath.install``), and on SFT the config the fast
    path applied itself (``appliance.SFT_LIGER_KERNELS``: the loss kernels off, the rest Liger's
    family defaults, with those two switched off; stamped on the trainer), with
    ``use_liger_kernel`` read as on. It is absent on the TRL engine,
    where Liger applies its own defaults. ``attn_implementation`` is the model
    config's. ``quantization`` is ``None`` for a model loaded unquantized, else read from
    the model's own quantization config; on a 4-bit base ``precision.dtype`` is that of the
    first floating-point parameter, the unquantized embeddings in the load dtype (TRL casts
    the trainable adapter to bfloat16 whatever ``sft.dtype`` is, ``sft_trainer.py:1166-1169``),
    the 4-bit weights being described by ``quantization``.

    ``training_engine`` (``trl``, ``actuator`` or ``unsloth``) is, like ``method``, what the
    trainer was built with (``appliance.build_trainer`` stamps it on the trainer); ``versions``
    names the engine stack's installed packages, Unsloth's two with the ``unsloth`` engine. On
    the ``actuator`` engine, ``fast_path`` is each part's report as its install returned it
    (``fastpath.install``: ``active``, the ``modules`` it changed, ``why_not`` when it is not
    active, and the part's own keys), which says what was installed. What ran is ``calls``, from
    this trainer's install to this read-back, under the three parts that count it, where each is
    active. Under ``fast_attention``: how many decoder-layer attention calls took each route
    (one per layer per forward, compiled or not, one more per checkpointed recomputation;
    ``fastpath.attention.counts``). Under ``fused_lora``: how many forwards of a LoRA group (an
    MLP, or one attention projection) ran the fused function (``eager_fused``) and how many ran
    PEFT's forward instead (``eager_peft``), split by why: no gradient was needed
    (``eager_peft_no_gradient``: evaluation, generation, a reference forward), the input's dtype
    is not one the fused function takes (``eager_peft_dtype``), or another reason
    (``eager_peft_other``); the ``traced_`` keys are the same choices made when a compiled layer
    was traced, counted per trace, not per call (``fastpath.lora.counts``). A run whose training
    forwards all fell back reads ``eager_fused`` and ``traced_fused`` 0 beside ``active: true``.
    Under ``fused_nf4``: how many 4-bit weights Actuator's kernel decoded (``eager_kernel``) and
    how many bitsandbytes' own decode did outside a compiled graph (``eager_bitsandbytes``: a layer
    the part did not switch, another CUDA stream, or a CUDA graph being captured), and how many
    forwards of a switched layer ran bitsandbytes' own forward (``eager_bitsandbytes_forward``: no
    gradient was needed, as in evaluation, generation or a reference forward), one count per call;
    inside a compiled graph a switched layer's decode is the kernel's (``traced_kernel``) and any
    other layer's is bitsandbytes' (``traced_bitsandbytes``), and those two and
    ``traced_bitsandbytes_forward`` count the decodes and those forwards a compiled layer's trace
    holds, per trace, not per call (``fastpath.nf4.counts``). A run whose training forwards all
    ran compiled reads ``eager_kernel`` 0 beside ``active: true``.
    Beside it,
    ``logging_nan_inf_filter``, the arguments' (off beside ``lean_step`` on SFT and DPO, where one
    non-finite micro-batch loss makes every later logged ``loss`` and the final ``train_loss``
    non-finite, ``fastpath.lean_step_arguments``). The
    schedule and regularisation are the arguments': ``warmup_ratio`` is transformers'
    ``warmup_steps``, which reads a value below 1 as a fraction of the steps
    (``training_args.py:220-223``), ``lr_scheduler_type``, ``weight_decay``, ``seed``,
    ``load_best_model_at_end`` (``training.select_best``), and where the method's config has
    them ``assistant_only_loss`` as the appliance resolved it (SFT) and ``use_vllm`` and
    ``vllm_mode`` (GRPO; Unsloth sets both on its engine when vLLM shares the weights), the mode
    read as ``async`` where the trainer is ``async_grpo.AsyncAgenticGRPOTrainer``, whose config TRL
    knows as ``server``.
    ``per_device_train_batch_size`` is the batch the run trained with (:func:`per_device_batch`);
    where transformers' batch search lowered it, ``batch_search_lowered_from`` is the batch
    declared.
    ``trainer_args`` maps each key the recipe passed through to the value the arguments hold.
    ``expandable_segments`` is the CUDA allocator's setting in force, as PyTorch itself
    records it (``appliance.expandable_segments_on``). On the unsloth engine
    ``max_seq_length`` is the bound Unsloth truncates each row's tokens to (prompt and
    completion together on GRPO), read off the model's attribute: the recipe's
    ``max_length``, or Unsloth's default where TRL sets none.

    Further settings, each read off the object that applies it or, where none holds it, off
    what ``appliance.build_trainer`` stamped: ``report_to`` (the trackers the arguments
    report to, ``[]`` for none); ``save_steps`` and ``save_total_limit`` when the run kept
    checkpoints as it trained (``save_steps`` is ``None`` otherwise); ``metric_for_best_model``
    where the best checkpoint was kept; ``resume_from_checkpoint``, the checkpoint the run
    continued from, else ``None``; ``early_stopping_patience`` where early stopping watched the
    run; ``stopped``, how the run ended before its last step, ``{"by": "early_stopping" |
    "stop_request", "step": N}`` (transformers' ``EarlyStoppingCallback`` used up its patience,
    or ``<run>/stop`` appeared, ``progress.StopFileCallback``), else ``None``; the
    passthroughs: ``lora_args`` each as PEFT's adapter config holds it, ``model_args`` and
    ``engine_args`` as passed to the loader (transformers and Unsloth keep no record of them);
    ``qat_scheme``, ``chat_template`` and ``enable_thinking`` as the recipe set them.
    """
    from transformers import EarlyStoppingCallback

    from actuator.adapters.trl.appliance import expandable_segments_on

    args, model = trainer.args, trainer.model
    engine = getattr(trainer, "actuator_engine", "trl")
    max_length = getattr(args, "max_length", None) or getattr(args, "max_completion_length", None)
    training: dict[str, Any] = {
        "method": method,
        "learning_rate": args.learning_rate,
        # The field the method's config holds it in: GRPOConfig, DistillationConfig and
        # SDFTConfig have max_completion_length and no max_length (methods.build_method_trainer).
        "max_length": max_length,
        "per_device_train_batch_size": per_device_batch(trainer),
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        # A run with control omitted has no contract section, so these two are the
        # receipt's only record of how far it trained against its resolved budget.
        "steps": trainer.state.global_step,
        "max_steps": args.max_steps,
    }
    if training["per_device_train_batch_size"] != args.per_device_train_batch_size:
        training["batch_search_lowered_from"] = args.per_device_train_batch_size
    if hasattr(args, "padding_free"):  # the trainer's resolved flag where it keeps one
        training["padding_free"] = getattr(trainer, "padding_free", args.padding_free)
    if hasattr(args, "packing"):
        training["packing"] = args.packing
    if hasattr(args, "activation_offloading"):
        training["activation_offloading"] = args.activation_offloading
    distill = getattr(trainer, "actuator_distill", None)
    if distill is not None:
        training["temperature"] = distill.temperature
        training["distill_weight"] = distill.start_weight
        if getattr(distill, "self_distill", False):
            training["self_distill"] = True
    elif hasattr(args, "teacher_model_kind"):  # SDFTConfig / SDPOConfig
        training["teacher_model_kind"] = args.teacher_model_kind
        training["temperature"] = args.temperature
    elif hasattr(args, "beta"):
        training["beta"] = args.beta
        if method in ("mopd", "distill") and hasattr(args, "temperature"):
            training["temperature"] = args.temperature
    for key in ("assistant_only_loss", "use_vllm", "vllm_mode"):  # where the config has them
        if hasattr(args, key):
            training[key] = getattr(args, key)
    from actuator.adapters.trl.vllm_placement import resolve_readback_vllm_mode

    resolved_use_vllm, resolved_vllm_mode = resolve_readback_vllm_mode(trainer, training)
    if resolved_use_vllm is not None:
        training["use_vllm"] = resolved_use_vllm
    if resolved_vllm_mode is not None:
        training["vllm_mode"] = resolved_vllm_mode
    training.update(getattr(trainer, "actuator_pairs", {}))  # ORPO's (methods.pairs_within)
    history = trainer.state.log_history
    # transformers' final log row: its training-loop time (before on_train_begin to
    # before on_train_end, the one timer every HF-Trainer-based tool records).
    final = next((row for row in reversed(history) if "train_runtime" in row), {})
    if method == "grpo":
        training["reward"] = _run_mean(history, "reward")
        training["reward_std"] = _run_mean(history, "reward_std")
        from actuator.adapters.trl.environments import unscored

        training.update(unscored(trainer))  # a container task set's answers not scored
        watch = getattr(trainer, "actuator_shortcuts", None)  # progress.ShortcutsCallback's
        if watch is not None:
            training["shortcuts"] = watch.summary()
    tokens = next((row["num_tokens"] for row in reversed(history) if "num_tokens" in row), None)
    unmeasured = {}
    if tokens is None:
        unmeasured["tokens_seen"] = f"TRL's {type(trainer).__name__} logs no num_tokens"
    bound = getattr(model, "max_seq_length", None) if engine == "unsloth" else None
    if bound is not None:
        training["max_seq_length"] = bound
    if training["max_length"] is None and training.get("padding_free"):
        unmeasured["max_length"] = (
            "padding-free batching without packing, and the recipe declares no "
            "training.max_length, so no row was truncated"
            if engine == "actuator"
            else "padding-free batching without packing: TRL takes no max_length beside it "
            "(sft_trainer.py:1286-1291), "
            + (
                f"and Unsloth truncated each row at its max_seq_length, {bound} tokens"
                if bound is not None
                else "so no row was truncated"
            )
        )
    resolved = args.to_dict()
    # The trainer's per-build scratch directory (the appliance's TemporaryDirectory) differs
    # between two builds of one recipe, so it is not part of the identity.
    resolved.pop("output_dir")
    # Async GRPO keeps TRL's GRPOConfig on a TRL-known loss (defaulting async-only losses
    # icepop/ipo/ppo to TRL's default dapo so eval() does not crash); record the actual
    # off-policy loss that trained so training.trainer_args.loss_type and trainer_args_sha256
    # reflect what ran.
    async_cfg = getattr(trainer, "async_config", None)
    off_policy = getattr(async_cfg, "off_policy_loss", None)
    if off_policy is not None:
        if getattr(off_policy, "loss_type", "trl") != "trl":
            resolved["loss_type"] = off_policy.loss_type
        elif isinstance(getattr(trainer, "loss_type", None), str):
            resolved["loss_type"] = trainer.loss_type
    seq_cfg = getattr(trainer, "sequential_config", None)
    if seq_cfg is not None:
        if getattr(seq_cfg, "rollout_backend_kind", "vllm") == "vllm":
            resolved["use_vllm"] = True
            resolved["vllm_mode"] = "sequential"
        if getattr(seq_cfg, "loss_type", None):
            resolved["loss_type"] = seq_cfg.loss_type
    custom_optim = getattr(trainer, "actuator_custom_optim", None)
    if custom_optim is not None:
        resolved["optim"] = custom_optim
    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)  # accelerate's wrapper
    cls = type(optimizer)
    # Liger's kernels the fast path applied itself on the actuator engine (SFT), else None.
    liger = getattr(trainer, "actuator_liger_kernel_config", None)
    raw_attn = model.config._attn_implementation
    training.update(
        training_engine=engine,
        versions=_versions(engine),
        warmup_ratio=args.warmup_steps,
        lr_scheduler_type=getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type),
        weight_decay=args.weight_decay,
        seed=args.seed,
        load_best_model_at_end=args.load_best_model_at_end,
        trainer_args={
            key: resolved.get(key) for key in getattr(trainer, "actuator_trainer_args", ())
        },
        expandable_segments=expandable_segments_on(),
        optim=(
            custom_optim
            if custom_optim is not None
            else getattr(args.optim, "value", args.optim)
        ),
        optimizer_class=None if optimizer is None else f"{cls.__module__}.{cls.__qualname__}",
        use_liger_kernel=args.use_liger_kernel or liger is not None,
        attn_implementation=raw_attn,
        quantization=_quantization(model),
        gradient_checkpointing=bool(args.gradient_checkpointing),
        precision={
            "dtype": str(model.dtype).removeprefix("torch."),
            "autocast": trainer.accelerator.mixed_precision != "no",
        },
        device=args.device.type,  # the model's reads cpu under the FSDP2 offload
        lora=_lora(model),
        tokens_seen=None if tokens is None else int(tokens),
        train_runtime_s=final.get("train_runtime"),
        trainer_args_sha256=digest_bytes(json.dumps(resolved, sort_keys=True).encode()),
        unmeasured=unmeasured or None,
    )
    # Passed beside the unsloth engine (DPO) and by the actuator engine's fast path.
    if args.liger_kernel_config is not None:
        training["liger_kernel_config"] = args.liger_kernel_config
    elif liger is not None:
        training["liger_kernel_config"] = liger
    if engine == "actuator":
        training["fast_path"] = _fast_path(trainer)
        training["logging_nan_inf_filter"] = args.logging_nan_inf_filter
    moe_chunk = getattr(trainer, "actuator_moe_chunk", None)
    if moe_chunk is not None:
        training["moe_chunk"] = dict(moe_chunk)
    callbacks = trainer.callback_handler.callbacks
    stopping = next((c for c in callbacks if isinstance(c, EarlyStoppingCallback)), None)
    periodic = getattr(args.save_strategy, "value", args.save_strategy) == "steps"
    loaded = getattr(trainer, "actuator_loaded", {})
    qat_state = getattr(trainer, "actuator_qat_state", None)
    qat_scheme = loaded.get("qat_scheme")
    training.update(
        report_to=list(args.report_to or ()),
        save_steps=args.save_steps if periodic else None,
        save_total_limit=args.save_total_limit if periodic else None,
        metric_for_best_model=args.metric_for_best_model if args.load_best_model_at_end else None,
        resume_from_checkpoint=getattr(trainer, "actuator_train_kwargs", {}).get(
            "resume_from_checkpoint"
        ),
        early_stopping_patience=None if stopping is None else stopping.early_stopping_patience,
        stopped=_stopped(trainer, stopping),
        lora_args=_lora_args(model, getattr(trainer, "actuator_lora_args", ())),
        model_args=dict(loaded.get("model_args", {})),
        engine_args=dict(loaded.get("engine_args", {})),
        qat_scheme=qat_scheme,
        chat_template=loaded.get("chat_template"),
        enable_thinking=loaded.get("enable_thinking"),
    )
    if qat_scheme is not None or qat_state is not None:
        warmup = (
            int(qat_state.get("warmup_steps", 0))
            if isinstance(qat_state, dict)
            else int(loaded.get("qat_warmup_steps", 0) or 0)
        )
        prepared = (
            bool(qat_state.get("prepared", False))
            if isinstance(qat_state, dict)
            else (qat_scheme is not None and warmup == 0)
        )
        training["qat_warmup_steps"] = warmup
        training["qat_prepared"] = prepared
    if loaded.get("fp8_training") is not None:
        training["fp8_training"] = loaded["fp8_training"]
    if loaded.get("experts_in_4bit") is not None:
        training["experts_in_4bit"] = loaded["experts_in_4bit"]
    if loaded.get("ple_cpu_offload"):
        training["ple_cpu_offload"] = True
    for key, attr in (
        ("trsd", "actuator_trsd"),
        ("skald", "actuator_skald"),
        ("uni_mopd", "actuator_uni_mopd"),
    ):
        val = loaded.get(key)
        if not isinstance(val, Mapping):
            val = getattr(trainer, attr, None)
        if isinstance(val, Mapping):
            training[key] = dict(val)
    return training


def per_device_batch(trainer: Any) -> int:
    """The per-device batch ``trainer`` trains with: its arguments', or under transformers' batch
    search (``trainer_args.auto_find_batch_size``) the batch its loop builds its data with
    (transformers 5.15.1 ``trainer.py:896``): the arguments' (``:609``), a checkpoint's on a resume
    (``:1441``), then what the search lowers it to each time it runs out of memory (``:2484``).
    Not the state's, which a resume fills from the checkpoint at every run (``:1559``, ``:1568``)."""
    args = trainer.args
    if not args.auto_find_batch_size:
        return args.per_device_train_batch_size
    return trainer._train_batch_size // max(1, args.n_gpu)


def _fast_path(trainer: Any) -> dict[str, dict[str, Any]]:
    """The actuator engine's fast path as installed (``actuator_fast_path``, which
    ``fastpath.install`` stamps on every trainer it builds), each part's report copied, with
    ``calls`` since this trainer's install under ``fast_attention``, ``fused_lora`` and
    ``fused_nf4`` where each is active: the part's counts now less those stamped at the install
    (``actuator_attention_counts``, ``actuator_lora_counts``, ``actuator_nf4_counts``). An
    inactive part gets no ``calls``: transformers', PEFT's or bitsandbytes' own code ran in its
    place, and its counts, zero or partial (a fused LoRA function on a 4-bit base still decodes
    through ``nf4.dequantize``), would not say so."""
    reports = {part: dict(report) for part, report in trainer.actuator_fast_path.items()}
    start = getattr(trainer, "actuator_attention_counts", None)
    if start is not None and reports["fast_attention"]["active"]:
        from actuator.adapters.trl.fastpath import attention

        now = attention.counts()
        reports["fast_attention"]["calls"] = {key: now[key] - start.get(key, 0) for key in now}
    start = getattr(trainer, "actuator_lora_counts", None)
    if start is not None and reports["fused_lora"]["active"]:
        from actuator.adapters.trl.fastpath import lora

        now = lora.counts()
        reports["fused_lora"]["calls"] = {key: now[key] - start.get(key, 0) for key in now}
    start = getattr(trainer, "actuator_nf4_counts", None)
    if start is not None and reports["fused_nf4"]["active"]:
        from actuator.adapters.trl.fastpath import nf4

        now = nf4.counts()
        reports["fused_nf4"]["calls"] = {key: now[key] - start.get(key, 0) for key in now}
    ckpt_active = bool(reports.get("checkpoint", {}).get("active"))
    compile_active = bool(reports.get("compile_layers", {}).get("active"))
    if ckpt_active or compile_active:
        from actuator.adapters.trl.fastpath import checkpoint

        start_ckpt = getattr(trainer, "actuator_checkpoint_counts", None) or {}
        now_ckpt = checkpoint.counts()
        summary = checkpoint.summary_for(getattr(trainer, "model", None))
        ckpt_stats = {
            "offloaded": int(now_ckpt["offloaded"]) - int(start_ckpt.get("offloaded", 0)),
            "replayed": int(now_ckpt["replayed"]) - int(start_ckpt.get("replayed", 0)),
            "torch_checkpoint": int(now_ckpt["torch_checkpoint"])
            - int(start_ckpt.get("torch_checkpoint", 0)),
            "skipped_replays": int(now_ckpt["skipped_replays"])
            - int(start_ckpt.get("skipped_replays", 0)),
            "kept_layers": summary["kept_layers"],
            "total_layers": summary["total_layers"],
            "budget_mib": summary["budget_mib"],
            "why_off": summary["why_off"],
            "mode": summary["mode"],
            "dynamic_fallbacks": summary["dynamic_fallbacks"],
        }
        if ckpt_active:
            reports["checkpoint"]["checkpoint_skip"] = dict(summary)
            reports["checkpoint"]["calls"] = dict(ckpt_stats)
        if compile_active:
            reports["compile_layers"]["checkpoint_skip"] = dict(summary)
            reports["compile_layers"]["checkpoint"] = dict(ckpt_stats)
    fused_norm = reports.get("fused_norm")
    if (
        fused_norm is not None
        and not fused_norm.get("active")
        and isinstance(fused_norm.get("why_not"), str)
        and fused_norm["why_not"].startswith("Hub kernels are active")
    ):
        from actuator.adapters.trl.fastpath import _hub_kernels_active

        if not _hub_kernels_active(getattr(trainer, "model", None)):
            fused_norm["why_not"] = (
                "Hub kernels were active at install, so fused_norm stood aside, but Hub kernels "
                "later failed to load and fell back to transformers' own norm"
            )
    return reports


def _stopped(trainer: Any, stopping: Any) -> dict[str, Any] | None:
    """How the run ended before its last step, or ``None``: a stop request (the stop file's
    callback records the step it stopped after) or early stopping (its patience used up, the
    counter transformers keeps, ``trainer_callback.py:741-770``, before ``max_steps``)."""
    from actuator.adapters.trl.progress import StopFileCallback

    for callback in trainer.callback_handler.callbacks:
        if isinstance(callback, StopFileCallback) and callback.stopped_at is not None:
            return {"by": "stop_request", "step": callback.stopped_at}
    step = int(trainer.state.global_step)
    if (
        stopping is not None
        and stopping.early_stopping_patience_counter >= stopping.early_stopping_patience
        and step < trainer.args.max_steps
    ):
        return {"by": "early_stopping", "step": step}
    return None


def _lora_args(model: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    """Each ``lora_args`` key as the adapter's PEFT config holds it, in JSON's terms: a set as a
    sorted list, a nested config (``LoftQConfig``, ``EvaConfig``) as its fields, an enum as its
    value."""
    import dataclasses
    import enum

    config = getattr(model, "active_peft_config", None)
    if config is None or not keys:
        return {}

    def plain(value: Any) -> Any:
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.asdict(value)
        if isinstance(value, (set, frozenset)):
            return sorted(value, key=str)
        return value.value if isinstance(value, enum.Enum) else value

    return {key: plain(getattr(config, key, None)) for key in keys}


def _run_mean(history: list[dict[str, Any]], key: str) -> float | None:
    """The run mean of a metric TRL logs as a mean since the previous training log row:
    each row's mean weighted by the optimizer steps it covers. Evaluation rows (``eval_``
    keys) clear only TRL's evaluation metrics, so they do not start an interval."""
    total = covered = 0.0
    previous = 0
    for row in history:
        if any(name.startswith("eval_") for name in row):
            continue
        if key in row and row["step"] > previous:
            total += row[key] * (row["step"] - previous)
            covered += row["step"] - previous
        previous = row["step"]
    return total / covered if covered else None


def _versions(engine: str) -> dict[str, str]:
    """The installed versions of the engine stack the trainer ran on."""
    from importlib.metadata import version

    stack = {name: version(name) for name in ("trl", "transformers", "torch", "peft")}
    if engine == "unsloth":
        from actuator.adapters.trl.unsloth import versions

        stack.update(versions())
    return stack


def _quantization(model: Any) -> dict[str, Any] | None:
    """The loaded model's 4-bit settings, read off its config in the one form both loaders give:
    the dict. transformers keeps a ``BitsAndBytesConfig``, whose own ``to_dict`` is the form the
    Hub saves. Unsloth's ``FastLanguageModel.from_pretrained`` stores that dict directly on the
    model config. ``None`` for a model loaded unquantized, which has no ``quantization_config``.

    On a model with expert parameters (a mixture of experts, ``appliance.experts_held``, counted
    on the loaded model), also ``expert_parameters``, how many it has, and
    ``expert_parameters_4bit``, how many of them are held in 4 bits: bitsandbytes' loader leaves
    them in 16 bits, and under ``quantization: nf4`` the actuator and trl engines hold them in 4
    bits as they load (``appliance._experts_in_4bit``). A checkpoint stored in MXFP4 loads
    unpacked and keeps no quantization config, so where its experts are held in 4 bits these two
    are the only keys set."""
    from actuator.adapters.trl.appliance import experts_held

    config = getattr(model.config, "quantization_config", None)
    held, experts = experts_held(model)
    if config is None and not held:
        return None
    fields = {} if config is None else config if isinstance(config, dict) else config.to_dict()
    method = fields.get("quant_method")
    compute = fields.get("bnb_4bit_compute_dtype")
    out = {
        "quant_method": getattr(method, "value", method),
        **{
            key: fields.get(key)
            for key in ("load_in_4bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant")
        },
        "bnb_4bit_compute_dtype": None if compute is None else str(compute).removeprefix("torch."),
    }
    if experts:
        out.update(expert_parameters=experts, expert_parameters_4bit=held)
    return out


def _lora(model: Any) -> dict[str, Any] | None:
    config = getattr(model, "active_peft_config", None)  # PEFT's PeftModel only
    if config is None or config.peft_type != "LORA":
        return None
    targets = config.target_modules
    parameters = getattr(config, "target_parameters", None)
    return {
        "r": config.r,
        "alpha": config.lora_alpha,
        "dropout": config.lora_dropout,
        "targets": sorted(targets) if isinstance(targets, (set, list)) else targets,
        **({"parameters": sorted(parameters)} if parameters else {}),
    }
