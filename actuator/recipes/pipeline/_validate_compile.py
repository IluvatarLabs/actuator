"""Pipeline step placeholder validation and per-step ``ApplianceRecipe`` compilation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.recipes.pipeline.types import FlowError
from actuator.recipes.schema import MANAGED_ENV_PREFIXES, ApplianceRecipe, parse_recipe
from actuator.recipes.stages import TRAINING_RECIPE_KINDS, PipelineRecipe, StepSpec

_COMPILE_OPT_KEYS = frozenset(
    {
        "task_ids",
        "harness_patch_dir",
        "init_adapter_path",
        "model_override",
        "dataset_override",
        "run_id_override",
        "vllm_lora_name_override",
        "synthesized_tasks_dir",
        "acl_filtered_path",
        "company_brain_dataset_path",
        "company_brain_skill_cards_dir",
    }
)
_TRAINING_CFG_FORWARD = (
    "device",
    "dtype",
    "optim",
    "padding_free",
    "expandable_segments",
    "use_liger_kernel",
    "activation_offloading",
    "cpu_offload_activations",
    "experts_in_4bit",
    "ple_cpu_offload",
    "actgra_rank",
    "actgra_remainder_bits",
    "rollout_kv_cache",
    "use_vllm",
    "vllm_mode",
    "vllm_weight_sharing",
    "stop_after_round",
    "sequential_judge_model",
    "sequential_judge_reasoning_effort",
    "vllm_sync",
    "microbatch_tokens",
    "qat_scheme",
    "qat_warmup_steps",
    "fp8_training",
    "assistant_only_loss",
    "distill_on_policy",
    "distill_weight",
    "beta",
    "learning_rate",
    "lr_scheduler_type",
    "warmup_ratio",
    "weight_decay",
    "max_length",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "gradient_checkpointing",
    "save_steps",
    "save_total_limit",
    "enable_thinking",
    "packing",
    "offload_layers",
    "gguf_packed",
)
_TRAINER_ARG_FORWARD = (
    "teacher_top_k",
    "teacher_temperature",
    "max_staleness",
    "token_budget",
    "distillation_weight",
    "distillation_mode",
    "distillation_alpha",
    "distillation_topk",
    "include_environment_feedback",
    "success_reward_threshold",
    "remove_thinking_from_demonstration",
    "use_teacher_server",
)
_DECISION_KEYS = (
    "questions",
    "max_seq_len",
    "read_twice_max_tokens",
    "hidden_dim",
    "dropout",
    "select_fraction",
    "report_fraction",
    "batch_size",
    "lrs",
    "inits",
    "thresholds",
)
_ROUTER_KEYS = (
    "candidates",
    "fallback",
    "rubric",
    "pricing",
    "max_quality_drop",
    "score_range",
    "layer",
    "max_seq_len",
    "hidden_dim",
    "dropout",
    "select_fraction",
    "report_fraction",
    "batch_size",
    "lrs",
)
_CARTRIDGE_KEYS = (
    "mode",
    "context_text",
    "context_file",
    "num_prefix_tokens",
    "insert_position",
    "prefix_robust_prob",
    "prefix_robust_max_tokens",
    "teacher_model",
    "teacher_completions_path",
    "batch_size",
    "grad_accum_steps",
    "warmup_ratio",
    "weight_decay",
    "optimizer",
    "max_completion_tokens",
    "enable_thinking",
    "system_prompt",
    "top_k",
    "temperature",
    "lr",
    "steps",
    "max_seq_len",
    "report_fraction",
    "min_eval_items",
    "strict_context",
)
_REWARD_HEAD_KEYS = (
    "rubric",
    "max_seq_len",
    "epochs",
    "weight_decay",
    "select_fraction",
    "report_fraction",
    "min_eval_items",
    "min_pairwise_accuracy",
    "min_auroc",
    "max_ece",
    "pairwise_weight",
    "pointwise_weight",
)


def _step_uses_placeholder(step: StepSpec, placeholder: str) -> bool:
    if (
        str(step.config.get("dataset") or "").strip() == placeholder
        or str(step.config.get("source") or "").strip() == placeholder
    ):
        return True
    tf = (step.recipe or {}).get("transform") if isinstance(step.recipe, Mapping) else None
    return isinstance(tf, Mapping) and any(
        str(tf.get(k) or "").strip() == placeholder for k in ("dataset", "environment")
    )


def _step_uses_task_synth_placeholder(step: StepSpec) -> bool:
    return _step_uses_placeholder(step, "$task_synth")


def _step_uses_acl_filter_placeholder(step: StepSpec) -> bool:
    return _step_uses_placeholder(step, "$acl_filter")


def _step_uses_company_brain_placeholder(step: StepSpec) -> bool:
    return _step_uses_placeholder(step, "$company_brain")


def _step_uses_company_brain_skills_placeholder(step: StepSpec) -> bool:
    tf = (step.recipe or {}).get("transform") if isinstance(step.recipe, Mapping) else None
    for val in (
        step.config.get("skald_skill_cards_dir"),
        step.config.get("skill_cards_dir"),
        tf.get("skald_skill_cards_dir") if isinstance(tf, Mapping) else None,
    ):
        if str(val or "").strip() == "$company_brain_skills":
            return True
    skald_on = bool(
        step.config.get("skald_enabled") or (isinstance(tf, Mapping) and tf.get("skald_enabled"))
    )
    exp_dir = (
        step.config.get("skald_skill_cards_dir")
        or step.config.get("skill_cards_dir")
        or (tf.get("skald_skill_cards_dir") if isinstance(tf, Mapping) else None)
    )
    return skald_on and not exp_dir and _step_uses_company_brain_placeholder(step)


def _validate_task_synth_placeholders(recipe: PipelineRecipe) -> None:
    seen_ts = seen_af = seen_cb = False
    cb_mode: str | None = None
    for step in recipe.enabled_steps():
        if step.kind == "task_synth":
            seen_ts = True
        if _step_uses_task_synth_placeholder(step) and not seen_ts:
            raise FlowError(
                (
                    f"Step {step.id!r} ({step.kind}) references dataset='$task_synth', which "
                    "requires an earlier enabled task_synth step. Nothing was run."
                )
            )
        if _step_uses_acl_filter_placeholder(step) and not seen_af:
            raise FlowError(
                (
                    f"Step {step.id!r} ({step.kind}) references dataset='$acl_filter', which "
                    "requires an earlier enabled acl_filter step. Nothing was run."
                )
            )
        if _step_uses_company_brain_placeholder(step) and not seen_cb:
            raise FlowError(
                (
                    f"Step {step.id!r} ({step.kind}) references dataset='$company_brain', "
                    "which requires an earlier enabled company_brain step. Nothing was run."
                )
            )
        if _step_uses_company_brain_skills_placeholder(step):
            if not seen_cb:
                raise FlowError(
                    (
                        f"Step {step.id!r} ({step.kind}) requires '$company_brain_skills', "
                        "which needs an earlier enabled company_brain step. Nothing was run."
                    )
                )
            if cb_mode == "vtr":
                raise FlowError(
                    (
                        f"Step {step.id!r} ({step.kind}) requires '$company_brain_skills', "
                        "but the preceding company_brain step runs mode='vtr'. Switch to "
                        "mode='brightendata' or disable SKALD. Nothing was run."
                    )
                )
        if step.kind == "acl_filter":
            seen_af = True
        if step.kind == "company_brain":
            seen_cb = True
            cb_mode = str(step.config.get("mode") or "brightendata").strip().lower()


def _apply_qat_training_config(step: StepSpec, training_block: dict[str, Any]) -> None:
    if step.config.get("qat_scheme") is not None:
        training_block["qat_scheme"] = step.config["qat_scheme"]
    if step.config.get("qat_warmup_steps") is not None:
        training_block["qat_warmup_steps"] = step.config["qat_warmup_steps"]
    if training_block.get("qat_scheme"):
        return
    raw_bits = step.config.get("bits")
    if raw_bits is not None:
        if isinstance(raw_bits, bool):
            raise ActuatorRefusal(
                f"Step {step.id!r} (qat) bits must be numeric (1.58, 2, or 4), got {raw_bits!r}.",
                code="refused",
            )
        try:
            bits_val = float(raw_bits)
        except (TypeError, ValueError) as exc:
            raise ActuatorRefusal(
                f"Step {step.id!r} (qat) bits must be numeric (1.58, 2, or 4), got {raw_bits!r}.",
                code="refused",
            ) from exc
        if not math.isfinite(bits_val):
            raise ActuatorRefusal(
                f"Step {step.id!r} (qat) bits must be finite (1.58, 2, or 4), got {raw_bits!r}.",
                code="refused",
            )
        if math.isclose(bits_val, 1.58, abs_tol=0.05):
            training_block["qat_scheme"] = "ste-1.58"
        elif math.isclose(bits_val, 2.0, abs_tol=0.05):
            training_block["qat_scheme"] = "ste-2bit"
        elif math.isclose(bits_val, 4.0, abs_tol=0.05):
            training_block["qat_scheme"] = "int4"
        else:
            raise ActuatorRefusal(
                f"Step {step.id!r} (qat) unsupported bits={raw_bits!r}; expected 1.58, 2, or 4.",
                code="refused",
            )
    if not training_block.get("qat_scheme"):
        raise ActuatorRefusal(
            f"Step {step.id!r} (qat) requires `qat_scheme` (e.g. 'int4', 'nvfp4', 'ste-1.58').",
            code="refused",
        )


def _apply_step_top_and_training(
    pipeline: PipelineRecipe, step: StepSpec, body: dict[str, Any]
) -> None:
    cfg = step.config
    for top_key in (
        "quantization",
        "lora",
        "lora_args",
        "control",
        "vocab_adapt",
        "eval_mode",
        "strict_gate",
        "canary",
        "judge",
    ):
        if cfg.get(top_key) is not None and top_key not in body:
            body[top_key] = cfg[top_key]
    if cfg.get("lora") is True:
        body["lora"] = {}
    elif cfg.get("lora") is False:
        body["lora"] = None
    if cfg.get("export_mode") is not None and (
        step.kind != "cartridge" or "export_mode" not in body
    ):
        body["export_mode"] = cfg["export_mode"]
    if (
        (step.kind == "cartridge" or cfg.get("vocab_adapt") is not None)
        and cfg.get("export") is not None
        and "export" not in body
    ):
        body["export"] = cfg["export"]
    if "budget" not in body:
        if isinstance(cfg.get("budget"), Mapping) and cfg["budget"]:
            body["budget"] = dict(cfg["budget"])
        else:
            c_steps = cfg.get("steps") if cfg.get("steps") is not None else cfg.get("max_steps")
            if c_steps is None and step.kind == "coopt":
                c_steps = cfg.get("weight_steps_per_cycle")
            if c_steps is not None:
                body["budget"] = {"steps": int(c_steps)}
            elif cfg.get("epochs") is not None:
                body["budget"] = {"epochs": float(cfg["epochs"])}
    if "lora" not in body and (
        cfg.get("lora_rank") is not None or cfg.get("lora_alpha") is not None
    ):
        r = int(cfg.get("lora_rank") or 16)
        body["lora"] = {"r": r, "alpha": int(cfg.get("lora_alpha") or r)}
    elif step.kind == "circuit_breaker" and body.get("lora") is None:
        body["lora"] = {"r": 16, "alpha": 16, "dropout": 0.0, "targets": "all-linear"}
    if cfg.get("preserve_safety"):
        ctrl = dict(body.get("control") or {})
        pres = dict(ctrl.get("preserve") or {})
        pres["safety_anchor"] = True
        if cfg.get("safety_data") is not None:
            pres["safety_data"] = cfg["safety_data"]
        ctrl["enabled"], ctrl["preserve"] = True, pres
        body["control"] = ctrl
    training_block = dict(body.get("training") or {})
    for key in _TRAINING_CFG_FORWARD:
        if cfg.get(key) is not None and key not in training_block:
            training_block[key] = cfg[key]
    if (
        cfg.get("loss_type") is not None
        and step.kind in ("dpo", "orpo", "kto")
        and "dpo_loss_type" not in training_block
    ):
        training_block["dpo_loss_type"] = cfg["loss_type"]
    if step.kind == "qat":
        _apply_qat_training_config(step, training_block)
    if (
        isinstance(cfg.get("engine"), str)
        and cfg["engine"] in ("actuator", "trl", "unsloth", "mlx")
        and "engine" not in training_block
    ):
        training_block["engine"] = cfg["engine"]
    if step.kind == "mopd":
        training_block.setdefault("use_vllm", True)
        training_block.setdefault("vllm_mode", "async")
    if (
        step.kind in ("grpo", "harness_adapter", "coopt")
        and training_block.get("vllm_mode") is not None
    ):
        training_block.setdefault("use_vllm", True)
    if training_block:
        body["training"] = training_block
    trainer_args = dict(body.get("trainer_args") or {})
    if isinstance(cfg.get("trainer_args"), Mapping):
        for k, v in cfg["trainer_args"].items():
            trainer_args.setdefault(k, v)
    if cfg.get("num_generations") is not None and "num_generations" not in trainer_args:
        trainer_args["num_generations"] = int(cfg["num_generations"])
    if (
        cfg.get("loss_type") is not None
        and step.kind not in ("dpo", "orpo", "kto")
        and "loss_type" not in trainer_args
    ):
        trainer_args["loss_type"] = str(cfg["loss_type"])
    if cfg.get("vllm_server_base_url") is not None and "vllm_server_base_url" not in trainer_args:
        trainer_args["vllm_server_base_url"] = str(cfg["vllm_server_base_url"])
    for key in _TRAINER_ARG_FORWARD:
        if cfg.get(key) is not None and key not in trainer_args:
            trainer_args[key] = cfg[key]
    if trainer_args:
        body["trainer_args"] = trainer_args
    _ = pipeline


def _apply_step_transform_sections(
    pipeline: PipelineRecipe, step: StepSpec, body: dict[str, Any], transform: dict[str, Any]
) -> None:
    cfg = step.config
    if step.kind == "sdft":
        if not transform.get("kind") or transform.get("kind") == "sdft":
            transform["kind"] = "self_distill"
        transform.setdefault("teacher_model_kind", "base")
    elif step.kind == "qat":
        if not transform.get("kind") or transform.get("kind") == "qat":
            transform["kind"] = "sft"
    elif step.kind in ("harness_adapter", "coopt"):
        transform.setdefault("kind", "grpo")
    elif step.kind == "trace_sft":
        transform.setdefault("kind", "sft")
    elif step.kind == "abliterate":
        from actuator.recipes.compat import compile_abliterate_surgery_settings

        transform["kind"] = "abliterate"
        compiled = compile_abliterate_surgery_settings(step.id, cfg, body)
        transform["surgery"] = dict(compiled["section_payload"])
        if compiled["engine"] == "heretic":
            transform["tool"] = "heretic"
    elif step.kind in TRAINING_RECIPE_KINDS:
        transform.setdefault("kind", step.kind)
    skip = (
        {"teacher_model", "temperature"}
        if step.kind == "cartridge"
        else (
            set(_DECISION_KEYS)
            if step.kind == "decision"
            else (set(_ROUTER_KEYS) if step.kind == "router" else set())
        )
    )
    for k in (
        "teacher_model",
        "teacher_models",
        "teacher_server_urls",
        "teacher_model_kind",
        "temperature",
        "environment",
        "system_prompt",
        "skald_enabled",
        "skald_max_chars",
        "skald_tilt_init",
        "skald_advantage_gate",
        "ssd_jsd_threshold",
        "antidoom_enabled",
        "graceful_abstention",
        "uni_mopd_init_adapters",
        "uni_mopd_merge_method",
        "uni_mopd_target_rank",
    ):
        if k not in skip and cfg.get(k) is not None and k not in transform:
            transform[k] = cfg[k]
    if step.kind == "circuit_breaker":
        for k in ("circuit_breaker_layers", "retain_dataset"):
            if cfg.get(k) is not None:
                transform[k] = cfg[k]
    spec_map = {
        "decision": _DECISION_KEYS,
        "router": _ROUTER_KEYS,
        "cartridge": _CARTRIDGE_KEYS,
        "reward_head": _REWARD_HEAD_KEYS,
    }
    if step.kind in spec_map:
        sub = (
            dict(transform.get(step.kind) or {})
            if isinstance(transform.get(step.kind), Mapping)
            else {}
        )
        for k in spec_map[step.kind]:
            if cfg.get(k) is not None and (step.kind in ("decision", "router") or k not in sub):
                sub[k] = cfg[k]
        if sub:
            transform[step.kind] = sub
        if step.kind == "cartridge":
            if (
                cfg.get("cartridge_context_path") is not None
                and "cartridge_context_path" not in transform
            ):
                transform["cartridge_context_path"] = str(cfg["cartridge_context_path"])
            if cfg.get("cartridge_tokens") is not None and "cartridge_tokens" not in transform:
                transform["cartridge_tokens"] = int(cfg["cartridge_tokens"])
    skills_dir = cfg.get("skald_skill_cards_dir") or cfg.get("skill_cards_dir")
    if skills_dir is not None and "skald_skill_cards_dir" not in transform:
        transform["skald_skill_cards_dir"] = str(skills_dir)
    transform.setdefault("acl_scope", pipeline.effective_acl_scope(step))


def _resolve_step_placeholders_and_grpo(
    pipeline: PipelineRecipe, step: StepSpec, transform: dict[str, Any], opts: Mapping[str, Any]
) -> None:
    cfg = step.config
    cb_skills = opts.get("company_brain_skill_cards_dir")
    used_cb = (
        str(transform.get("dataset") or "").strip() == "$company_brain"
        or str(cfg.get("dataset") or "").strip() == "$company_brain"
    )
    if cb_skills is not None:
        resolved_sk = (
            "__company_brain_skills__"
            if str(cb_skills) == "__company_brain_skills__"
            else str(cb_skills)
        )
        if str(transform.get("skald_skill_cards_dir") or "").strip() == "$company_brain_skills" or (
            transform.get("skald_enabled") is True
            and not transform.get("skald_skill_cards_dir")
            and used_cb
        ):
            transform["skald_skill_cards_dir"] = resolved_sk
    repl = {}
    if opts.get("synthesized_tasks_dir") is not None:
        sdir = opts["synthesized_tasks_dir"]
        repl["$task_synth"] = (
            f"harbor:{sdir}" if transform.get("kind") == "grpo" else f"local:{sdir}"
        )
        if (
            transform.get("kind") == "grpo"
            and str(transform.get("dataset") or "").strip() == "$task_synth"
            and "environment" not in transform
        ):
            transform.pop("dataset", None)
            transform["environment"] = repl["$task_synth"]
    if opts.get("acl_filtered_path") is not None:
        ap = opts["acl_filtered_path"]
        repl["$acl_filter"] = "local:__acl_filter__" if str(ap) == "__acl_filter__" else str(ap)
    if opts.get("company_brain_dataset_path") is not None:
        cp = opts["company_brain_dataset_path"]
        repl["$company_brain"] = (
            "local:__company_brain__" if str(cp) == "__company_brain__" else str(cp)
        )
    for k in ("dataset", "environment"):
        val = str(transform.get(k) or "").strip()
        if val in repl:
            transform[k] = repl[val]
    for raw_ds in (
        opts.get("dataset_override"),
        cfg.get("dataset")
        if ("dataset" not in transform and "environment" not in transform)
        else None,
    ):
        if raw_ds is None or not str(raw_ds).strip():
            continue
        ds = repl.get(str(raw_ds).strip(), str(raw_ds).strip())
        if transform.get("kind") in ("grpo", "sdpo") and ds.startswith(MANAGED_ENV_PREFIXES):
            transform["environment"] = ds
        else:
            transform["dataset"] = ds
    if cfg.get("reward") is not None and "reward" not in transform:
        transform["reward"] = str(cfg["reward"])
    if transform.get("kind") == "grpo":
        _apply_grpo_harness_fields(pipeline, step, transform, opts)


def _apply_grpo_harness_fields(
    pipeline: PipelineRecipe, step: StepSpec, transform: dict[str, Any], opts: Mapping[str, Any]
) -> None:
    cfg = step.config
    raw_hs = cfg.get("harnesses")
    if isinstance(raw_hs, Sequence) and not isinstance(raw_hs, (str, bytes)) and raw_hs:
        cleaned = [str(h).strip() for h in raw_hs if str(h).strip()]
        if cleaned:
            transform.setdefault("harnesses", cleaned)
            transform.setdefault("harness", cleaned[0])
    sh = cfg.get("harness") or pipeline.harness
    if sh and "harness" not in transform:
        transform["harness"] = str(sh)
    if cfg.get("guard") is True and "guard" not in transform:
        transform["guard"] = True
    ew = cfg.get("efficiency_weight")
    if (
        isinstance(ew, (int, float))
        and not isinstance(ew, bool)
        and "efficiency_weight" not in transform
        and transform.get("harness")
    ):
        transform["efficiency_weight"] = float(ew)
    if (
        cfg.get("efficiency_shaping") is True
        or (isinstance(ew, (int, float)) and not isinstance(ew, bool) and ew > 0)
    ) and "efficiency_shaping" not in transform:
        transform["efficiency_shaping"] = True
    if not (transform.get("harness") or transform.get("harnesses")):
        return
    for ck in (
        "execution_mode",
        "vllm_sleep_level",
        "vllm_lora_name",
        "token_weight_mode",
        "max_concurrent_containers",
        "sandbox",
        "agent_step_limit",
    ):
        if cfg.get(ck) is not None and ck not in transform:
            transform[ck] = cfg[ck]
    tval = cfg.get("agent_timeout_sec", cfg.get("timeout_sec"))
    if (tval) is not None and "agent_timeout_sec" not in transform:
        transform["agent_timeout_sec"] = float(tval)
    for lk in ("guard_plugins", "allow_task_env"):
        rv = cfg.get(lk)
        if rv and lk not in transform:
            transform[lk] = (
                [p.strip() for p in rv.split(",") if p.strip()]
                if isinstance(rv, str)
                else [str(p).strip() for p in rv if str(p).strip()]
            )
    patch = opts.get("harness_patch_dir") or cfg.get("harness_patch_dir")
    if patch is not None:
        transform["harness_patch_dir"] = str(patch)
    if opts.get("vllm_lora_name_override") and str(opts["vllm_lora_name_override"]).strip():
        transform["vllm_lora_name"] = str(opts["vllm_lora_name_override"]).strip()
    tids = opts.get("task_ids")
    if tids is not None:
        cleaned_ids = [str(t).strip() for t in tids if str(t).strip()]
        if cleaned_ids:
            transform["task_ids"] = cleaned_ids


def _compile_pipeline_step_recipe(
    pipeline: PipelineRecipe,
    step: StepSpec,
    *,
    parent_out: Path,
    **options: Any,
) -> ApplianceRecipe:
    """Compile one training/co-op step inside ``pipeline`` into a validated ``ApplianceRecipe``."""
    unknown = set(options) - _COMPILE_OPT_KEYS
    if unknown:
        raise TypeError(
            f"_compile_pipeline_step_recipe() got unexpected keyword argument(s): {sorted(unknown)}"
        )
    body = pipeline.compile_step_recipe(step, parent_out=parent_out)
    if options.get("run_id_override"):
        body["run"] = {**dict(body.get("run") or {}), "id": options["run_id_override"]}
    m_over = options.get("model_override")
    if m_over is not None and str(m_over).strip():
        body["model"] = str(m_over).strip()
    elif step.config.get("model") and "model" not in body:
        body["model"] = str(step.config["model"])
    _apply_step_top_and_training(pipeline, step, body)
    transform = dict(body.get("transform") or {})
    _apply_step_transform_sections(pipeline, step, body, transform)
    _resolve_step_placeholders_and_grpo(pipeline, step, transform, options)
    from actuator.recipes.schema import INIT_ADAPTER_ALLOWED_KINDS
    from actuator.recipes.stages import is_local_mlx_harness_step

    eff_kind = str(transform.get("kind") or "")
    if eff_kind in INIT_ADAPTER_ALLOWED_KINDS or step.kind in INIT_ADAPTER_ALLOWED_KINDS:
        eff_init = (
            options.get("init_adapter_path")
            or step.config.get("init_adapter_path")
            or step.config.get("init_adapter")
        )
        if eff_init is not None and (
            options.get("init_adapter_path") is not None or "init_adapter_path" not in transform
        ):
            transform["init_adapter_path"] = str(eff_init)
        if (
            step.config.get("allow_init_adapter_mismatch") is not None
            and "allow_init_adapter_mismatch" not in transform
        ):
            transform["allow_init_adapter_mismatch"] = bool(
                step.config["allow_init_adapter_mismatch"]
            )
        if (
            step.config.get("teacher_model_kind") == "init_adapter"
            or transform.get("teacher_model_kind") == "init_adapter"
        ):
            transform["teacher_model_kind"] = "init_adapter"
    if step.kind == "harness_adapter" and is_local_mlx_harness_step(
        step, top_harness=pipeline.harness
    ):
        if isinstance(transform.get("environment"), str) and transform[
            "environment"
        ].strip().startswith("env:"):
            transform["environment"] = None
            transform.setdefault("dataset", "upstream-local-env")
            transform.setdefault("reward", "gsm8k-mini")
    body["transform"] = transform
    return parse_recipe(body, source=f"{pipeline.source}:{step.id}")
