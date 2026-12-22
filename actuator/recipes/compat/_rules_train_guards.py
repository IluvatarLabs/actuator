"""Core engine, LR, pre-flight, veto, filter-metadata, self-distill, and external-agent guards."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.recipes.compat._artifacts import _is_openenv_docker, _is_sdft_only
from actuator.recipes.compat._rules_train_shared import (
    _SDFT_ONLY_KINDS as _SDFT_ONLY_KINDS,
    _SELF_DISTILL_KINDS as _SELF_DISTILL_KINDS,
)
from actuator.recipes.compat.traits import _as_float, _as_int, _decimal, _get_attr_or_key
from actuator.recipes.contracts import CompatContext, CompatFinding, CompatState
from actuator.recipes.schema import HARBOR, OPENENV, VERIFIERS, ApplianceRecipe, training_defaults

_LOWBIT_OPTIM_TOKENS = ("8bit", "4bit")
_ADAM_LOWBIT_EPS_FLOOR = 1e-10
_QLORA_GRPO_MAX_ROLLOUTS = 32
_QLORA_GRPO_EFFECTIVE_LR_CEILING = 5e-5
_SAFE_QLORA_GRPO_LR = 1e-5
_HINT_COLUMNS = frozenset(("hint", "reference", "demonstration", "solution"))
_HINT_FALLBACK_COLUMNS = frozenset(("answer", "completion"))
_JUDGE_PREFIXES = ("judge:", "rubric:")
_NON_DETERMINISTIC_REWARD_PREFIXES = (*_JUDGE_PREFIXES, "rm:")
_QUANT_EXPORT_FORMATS = frozenset(("gguf", "torchao", "vllm", "mlx", "awq", "fp8", "nvfp4"))
_OVERRIDE_HOW = (
    "set pre_flight.allow_high_lr: true in the recipe (--allow-high-lr on actuator train or "
    "actuator run) to run anyway"
)
_RUN_ANYWAY = {"set": {"allow_high_lr": True}, "label": "Run anyway (skip the safety check)"}
_ENGINE_WORDS = {"mlx": "the Mac engine", "unsloth": "the Unsloth engine"}


def _f(
    rule_id: str, block_a: str, block_b: str, state: CompatState, message: str, **kw: Any
) -> CompatFinding:
    return CompatFinding(
        rule_id=rule_id, block_a=block_a, block_b=block_b, state=state, message=message, **kw
    )


def _resolved_training_values(recipe: Any) -> dict[str, Any]:
    """Effective training values from an ``ApplianceRecipe`` or a duck-typed object."""
    transform = _get_attr_or_key(recipe, "transform")
    kind = str(_get_attr_or_key(transform, "kind", "sft") or "sft").strip().lower()
    raw_training = _get_attr_or_key(recipe, "training")
    lora = _get_attr_or_key(recipe, "lora")
    on_policy = bool(_get_attr_or_key(raw_training, "distill_on_policy", False))
    base_kind = "self_distill" if kind in _SDFT_ONLY_KINDS else kind
    values: dict[str, Any] = {
        k.removeprefix("training."): val
        for k, (val, _why) in training_defaults(
            base_kind,
            lora=lora is not None,
            on_policy=on_policy or kind in _SELF_DISTILL_KINDS or kind == "mopd",
        ).items()
        if k.startswith("training.")
    }
    resolved_obj: Any = None
    if isinstance(recipe, ApplianceRecipe) or hasattr(recipe, "trainer_settings"):
        try:
            resolved_obj = recipe.trainer_settings
        except (AttributeError, TypeError, ValueError, KeyError):
            resolved_obj = None
    for src, check_declared in ((resolved_obj, False), (raw_training, True)):
        if src is None:
            continue
        if isinstance(src, Mapping):
            values.update({k: v for k, v in src.items() if v is not None})
        else:
            declared = getattr(src, "model_fields_set", None) if check_declared else None
            names = (
                list(declared)
                if declared
                else list(getattr(type(src), "model_fields", None) or vars(src))
            )
            for k in names:
                if not k.startswith("_"):
                    v = getattr(src, k, None)
                    if v is not None:
                        values[k] = v
    return values


def _is_self_distill(recipe: Any, transform: Any) -> bool:
    kind = str(_get_attr_or_key(transform, "kind", "") or "").strip().lower()
    goal = (
        str(_get_attr_or_key(transform, "goal", "") or _get_attr_or_key(recipe, "goal", "") or "")
        .strip()
        .lower()
    )
    return kind in _SELF_DISTILL_KINDS or goal in _SELF_DISTILL_KINDS


def _has_eager_preserve_kl(recipe: Any) -> bool:
    control = _get_attr_or_key(recipe, "control")
    if control is None or _get_attr_or_key(control, "enabled", True) is False:
        return False
    preserve = _get_attr_or_key(control, "preserve") or _get_attr_or_key(control, "preserve_kl")
    if preserve is None or _get_attr_or_key(preserve, "fused") is True:
        return False
    kl_coef = _as_float(_get_attr_or_key(preserve, "kl_coef"))
    if kl_coef is None:
        kl_coef = _as_float(_get_attr_or_key(preserve, "beta"))
    return (kl_coef is not None and kl_coef > 0.0) or bool(
        _get_attr_or_key(preserve, "safety_anchor", False)
    )


def _is_remote_openenv(environment: str | None) -> bool:
    return (
        bool(environment)
        and str(environment).strip().lower().startswith(OPENENV)
        and not _is_openenv_docker(environment)
    )


def _is_verifiers_env(environment: str | None) -> bool:
    return bool(environment) and str(environment).strip().lower().startswith(VERIFIERS)


def _plays_episodes(environment: str) -> bool:
    text = environment.strip().lower()
    if text.startswith((OPENENV, VERIFIERS)):
        return True
    if text.startswith("env:"):
        from actuator.probes.envs import _REGISTRY

        return bool(getattr(_REGISTRY.get(text.removeprefix("env:").strip()), "multi_turn", False))
    return False


def _reward_entries(spec: Any) -> list[str]:
    return (
        [p.split("=", 1)[0].strip() for p in spec.split(",") if p.strip()]
        if isinstance(spec, str)
        else []
    )


def _is_judge_spec(spec: Any) -> bool:
    return isinstance(spec, Mapping) or (
        isinstance(spec, str) and spec.strip().lower().startswith(_JUDGE_PREFIXES)
    )


def _is_deterministic_reward_spec(spec: Any) -> bool:
    return any(
        not e.lower().startswith(_NON_DETERMINISTIC_REWARD_PREFIXES) for e in _reward_entries(spec)
    )


def veto_requested(transform: Any, trainer_args: Mapping[str, Any] | None = None) -> bool:
    """Whether a judge may only take points away in this recipe."""
    explicit = _get_attr_or_key(transform, "rubric_mode") or (trainer_args or {}).get("rubric_mode")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower() == "veto"
    combinator = _get_attr_or_key(transform, "reward_combinator")
    if isinstance(combinator, Mapping) and combinator:
        comb_mode = combinator.get("rubric_mode")
        if isinstance(comb_mode, str) and comb_mode.strip():
            return comb_mode.strip().lower() == "veto"
        return str(combinator.get("mode") or "gate").strip().lower() == "gate" or bool(
            combinator.get("veto_rubric")
        )
    return False


def _combinator_has_judge(transform: Any) -> bool:
    combinator = _get_attr_or_key(transform, "reward_combinator")
    if not isinstance(combinator, Mapping):
        return False
    reward_has_judge = any(
        _is_judge_spec(e) for e in _reward_entries(_get_attr_or_key(transform, "reward"))
    )
    entries = combinator.get("stages") or combinator.get("rewards") or ()
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        return reward_has_judge
    for entry in entries:
        if isinstance(entry, Mapping):
            if entry.get("rubric") is not None:
                return True
            spec = entry.get("reward")
            if (spec is None and reward_has_judge) or (spec is not None and _is_judge_spec(spec)):
                return True
    return False


def _has_deterministic_verifier(transform: Any) -> bool:
    env = _get_attr_or_key(transform, "environment")
    if (isinstance(env, str) and env.strip()) or _is_deterministic_reward_spec(
        _get_attr_or_key(transform, "reward")
    ):
        return True
    comb = _get_attr_or_key(transform, "reward_combinator")
    return comb is not None and _is_deterministic_reward_spec(_get_attr_or_key(comb, "primary"))


def _discover_filter_metadata(
    recipe: Any,
) -> tuple[Mapping[str, Any] | None, Path | None, str | None]:
    dataset = _get_attr_or_key(_get_attr_or_key(recipe, "transform"), "dataset")
    if not isinstance(dataset, str):
        return None, None, None
    raw = dataset.strip()
    if not raw:
        return None, None, None
    cands = [Path(f"{raw}.filter.json")]
    ds_path = Path(raw)
    if ds_path.suffix:
        alt = ds_path.with_suffix(".filter.json")
        if alt != cands[0]:
            cands.append(alt)
    for cand in cands:
        try:
            if cand.is_file():
                parsed = json.loads(cand.read_text(encoding="utf-8"))
                return (
                    (parsed, cand, None)
                    if isinstance(parsed, Mapping)
                    else (None, cand, "it does not hold a JSON object")
                )
        except (OSError, json.JSONDecodeError) as exc:
            return None, cand, str(exc)
    return None, None, None


def _check_core_engine_guards(
    recipe: Any, ctx: CompatContext, findings: list[CompatFinding], kw: Mapping[str, Any]
) -> None:
    transform = kw["transform"]
    kind = kw["kind"]
    raw_training = kw["raw_training"]
    training = kw["training"]
    trainer_args = kw["trainer_args"]
    engine_args = kw["engine_args"]
    lora = kw["lora"]
    engine = kw["engine"]
    env_str = kw["env_str"]
    use_vllm = kw["use_vllm"]
    vllm_mode = kw["vllm_mode"]
    off_policy_distill = (
        kind == "distill"
        and not _is_self_distill(recipe, transform)
        and not bool(training.get("distill_on_policy"))
    )
    eager_preserve = _has_eager_preserve_kl(recipe)
    if engine in (None, "actuator", "trl") and (off_policy_distill or eager_preserve):
        consumers = [
            n
            for n, on in (("distillation", off_policy_distill), ("the KL anchor", eager_preserve))
            if on
        ]
        who = " and ".join(consumers)
        findings.append(
            _f(
                "trl_fused_lm_head_logits_consumer",
                "trl_fused_lm_head",
                "+".join(
                    t
                    for t, on in (
                        ("distill_off_policy", off_policy_distill),
                        ("control_preserve_kl", eager_preserve),
                    )
                    if on
                ),
                "ordered",
                (
                    f"{who[:1].upper() + who[1:]} {'need' if len(consumers) > 1 else 'needs'} "
                    "the full token logits that TRL's fused output layer does not build; "
                    "Actuator computes them from the same forward pass."
                ),
                auto_action="keep_full_logits",
                plain="Actuator keeps the model's full output scores, which this method needs.",
            )
        )
    fused_loss_opt = engine_args.get("fused_loss")
    if (
        kind in ("sft", "dpo")
        and not bool(training.get("use_liger_kernel", False))
        and (
            (engine == "actuator" and fused_loss_opt is not False)
            or (engine is None and fused_loss_opt is True)
        )
    ):
        findings.append(
            _f(
                "trl_fused_lm_head_fastpath_ownership",
                "trl_fused_lm_head",
                "fastpath_fused_loss",
                "ordered",
                (
                    f"On the actuator engine Actuator's fused loss computes the {kind.upper()}"
                    " loss (engine_args.fused_loss: false hands it to TRL)."
                ),
                auto_action="use_fastpath_fused_loss",
                plain="Actuator's own fused loss computes this method's loss.",
            )
        )
    if _is_openenv_docker(env_str) and ctx.docker_available is False:
        findings.append(
            _f(
                "openenv_docker_unavailable",
                "openenv:docker",
                "docker_daemon",
                "incompatible",
                (
                    f"transform.environment {env_str} starts a local Docker container, and no "
                    "Docker daemon answers here (docker info failed)."
                ),
                remedy=(
                    "Start Docker, or point transform.environment at the environment's "
                    "remote server."
                ),
                plain=(
                    "This environment runs in Docker, and Docker is not running on this computer."
                ),
                blocks_run=True,
            )
        )
    lora_ma = _get_attr_or_key(raw_training, "lora_merge_aware") or training.get("lora_merge_aware")
    if (
        lora_ma == "bf16"
        and lora is not None
        and engine in (None, "actuator")
        and engine_args.get("fused_lora", True) is not False
    ):
        findings.append(
            _f(
                "lora_merge_aware_disables_fused_lora",
                "lora_merge_aware:bf16",
                "fastpath:fused_lora",
                "ordered",
                (
                    "training.lora_merge_aware: bf16 turns off fused LoRA on the adapted "
                    "layers: training runs a little slower and uses a little more memory."
                ),
                auto_action="disable_fused_lora",
                changes_run=True,
                plain=(
                    "So training matches the merged model exactly, Actuator turns off one speed-up."
                ),
            )
        )
    if lora_ma == "bf16" and (
        _get_attr_or_key(raw_training, "vllm_sync") == "adapter"
        or training.get("vllm_sync") == "adapter"
    ):
        findings.append(
            _f(
                "lora_merge_aware_http_lora_sync_incompatible",
                "lora_merge_aware:bf16",
                "vllm_sync:adapter",
                "incompatible",
                (
                    "training.lora_merge_aware: bf16 trains for merged 16-bit weights, while "
                    "training.vllm_sync: adapter runs base and LoRA unmerged."
                ),
                remedy="Remove training.vllm_sync or remove training.lora_merge_aware.",
                plain=(
                    "This recipe trains for the merged model but sends the answer server the "
                    "adapter on its own."
                ),
                blocks_run=True,
            )
        )
    cache_salt = _get_attr_or_key(raw_training, "cache_salt")
    if cache_salt is None:
        cache_salt = (
            training.get("cache_salt")
            if training.get("cache_salt") is not None
            else trainer_args.get("cache_salt")
        )
    if vllm_mode == "async" and use_vllm and cache_salt is not False:
        findings.append(
            _f(
                "cache_salt_async_auto_enabled",
                "cache_salt",
                "vllm_mode:async",
                "ordered",
                (
                    "Under training.vllm_mode: async the answer server's prefix cache is "
                    "salted by policy version."
                ),
                auto_action="enable_cache_salt",
                plain="The answer server never reuses text it cached before the model changed.",
            )
        )
    elif cache_salt is True or (isinstance(cache_salt, str) and cache_salt.strip()):
        mode_lbl = f"vllm_mode:{vllm_mode}" if use_vllm and vllm_mode else "use_vllm:false"
        findings.append(
            _f(
                "cache_salt_non_async_noop",
                "cache_salt",
                mode_lbl,
                "ordered",
                f"cache_salt does nothing under {mode_lbl}; it applies to vllm_mode: async.",
                auto_action="noop_cache_salt",
                plain=(
                    "Cache salting applies only to the separate answer server; it does "
                    "nothing here."
                ),
            )
        )
    moe_router = _get_attr_or_key(raw_training, "moe_router") or training.get("moe_router")
    if ctx.is_moe is False and (moe_router == "freeze" or (kind == "grpo" and moe_router is None)):
        findings.append(
            _f(
                "moe_router_freeze_dense_noop",
                "moe_router:freeze",
                "model:dense",
                "ordered",
                "The model has no experts, so the expert-router freeze does nothing.",
                auto_action="noop_moe_router_freeze",
                plain="This model has no experts, so keeping the expert router fixed does nothing.",
            )
        )


def _check_lr_and_preflight_guards(
    recipe: Any, ctx: CompatContext, findings: list[CompatFinding], kw: Mapping[str, Any]
) -> None:
    kind = kw["kind"]
    raw_training = kw["raw_training"]
    training = kw["training"]
    trainer_args = kw["trainer_args"]
    lora = kw["lora"]
    quantization = kw["quantization"]
    env_str = kw["env_str"]
    allow_high_lr = kw["allow_high_lr"]
    raw_eps = trainer_args.get("adam_epsilon")
    if raw_eps is None:
        raw_eps = (
            _get_attr_or_key(raw_training, "adam_epsilon")
            if _get_attr_or_key(raw_training, "adam_epsilon") is not None
            else training.get("adam_epsilon")
        )
    adam_eps = _as_float(raw_eps)
    raw_optim = (
        _get_attr_or_key(raw_training, "optim")
        or training.get("optim")
        or trainer_args.get("optim")
    )
    optim_text = raw_optim.strip() if isinstance(raw_optim, str) else ""
    if (
        any(t in optim_text.lower() for t in _LOWBIT_OPTIM_TOKENS)
        and adam_eps is not None
        and adam_eps < _ADAM_LOWBIT_EPS_FLOOR
    ):
        findings.append(
            _f(
                "adam_lowbit_tiny_epsilon",
                "adam_epsilon",
                f"optim:{optim_text}",
                "degraded" if allow_high_lr else "incompatible",
                (
                    f"{'Optimizer safety check off (pre_flight.allow_high_lr): ' if allow_high_lr else ''}"
                    f"trainer_args.adam_epsilon {adam_eps:.0e} with {optim_text} can blow up "
                    "the first updates."
                ),
                remedy=None
                if allow_high_lr
                else f"Use adam_epsilon 1e-8 or training.optim: adamw_torch, or {_OVERRIDE_HOW}.",
                plain="Running with the optimizer safety check off."
                if allow_high_lr
                else "The optimizer's epsilon is too small for an 8-bit optimizer.",
                blocks_run=not allow_high_lr,
                auto_action="override_allow_high_lr" if allow_high_lr else None,
                remedies=()
                if allow_high_lr
                else (
                    {"set": {"optim": "adamw_torch"}, "label": "Use the 32-bit optimizer"},
                    _RUN_ANYWAY,
                ),
            )
        )
    if kind == "grpo" and quantization == "nf4":
        lr = _as_float(training.get("learning_rate"))
        exp_roll = _as_int(trainer_args.get("rollouts_per_step"))
        rollouts = (
            exp_roll
            if (exp_roll is not None and exp_roll > 0)
            else (
                (_as_int(training.get("per_device_train_batch_size")) or 4)
                * (_as_int(training.get("gradient_accumulation_steps")) or 2)
                * max(1, ctx.num_processes)
            )
        )
        if lr is not None and rollouts <= _QLORA_GRPO_MAX_ROLLOUTS:
            lr_r = _as_float(_get_attr_or_key(lora, "r")) if lora is not None else None
            lr_a = _as_float(_get_attr_or_key(lora, "alpha")) if lora is not None else None
            scale = (lr_a / lr_r) if (lr_r and lr_r > 0 and lr_a is not None) else 1.0
            eff_lr = lr * scale
            if eff_lr >= _QLORA_GRPO_EFFECTIVE_LR_CEILING - 1e-12:
                safe = (
                    _SAFE_QLORA_GRPO_LR
                    if _SAFE_QLORA_GRPO_LR * scale < _QLORA_GRPO_EFFECTIVE_LR_CEILING
                    else float(f"{_QLORA_GRPO_EFFECTIVE_LR_CEILING / scale / 2:.0e}")
                )
                said = _decimal(safe)
                findings.append(
                    _f(
                        "qlora_grpo_high_effective_lr",
                        "grpo:nf4",
                        f"effective_lr:{eff_lr:.2e}",
                        "degraded" if allow_high_lr else "incompatible",
                        (
                            f"{'Learning-rate safety check off (pre_flight.allow_high_lr): ' if allow_high_lr else ''}"
                            f"4-bit (NF4) GRPO with {rollouts} answers per step and effective "
                            f"learning rate {eff_lr:.1e} tends to collapse."
                        ),
                        remedy=None
                        if allow_high_lr
                        else f"Use training.learning_rate {said}, or {_OVERRIDE_HOW}.",
                        plain="Running with the learning-rate safety check off."
                        if allow_high_lr
                        else f"This learning rate is too high for 4-bit GRPO. Use {said}.",
                        blocks_run=not allow_high_lr,
                        auto_action="override_allow_high_lr" if allow_high_lr else None,
                        remedies=()
                        if allow_high_lr
                        else (
                            {"set": {"learning_rate": safe}, "label": f"Use {said}"},
                            _RUN_ANYWAY,
                        ),
                    )
                )
    if bool(_get_attr_or_key(_get_attr_or_key(recipe, "pre_flight"), "check_env", False)):
        if _is_remote_openenv(env_str) or _is_verifiers_env(env_str):
            findings.append(
                _f(
                    "check_env_remote_scope",
                    "pre_flight:check_env",
                    "openenv:remote" if _is_remote_openenv(env_str) else "vf",
                    "degraded",
                    (
                        f"pre_flight.check_env on {env_str} checks its scoring only; local "
                        "probes are reported as not run."
                    ),
                    auto_action="mark_local_checks_not_applicable",
                    plain=(
                        "This environment's files are out of reach, so its check tests "
                        "scoring only."
                    ),
                )
            )
        findings.append(
            _f(
                "pre_flight_before_training",
                "pre_flight:check_env",
                "core_train",
                "ordered",
                (
                    "pre_flight.check_env runs before the model loads; a failed check stops "
                    "the run before anything is downloaded or trained."
                ),
                stage_order=("pre_flight", "env_rollout", "core_train")
                if env_str
                else ("pre_flight", "core_train"),
                auto_action="run_pre_flight_before_weight_load",
                plain="The environment is checked before anything is downloaded or trained.",
            )
        )


def _check_core_and_lr_guards(
    recipe: Any, ctx: CompatContext, findings: list[CompatFinding], **kw: Any
) -> None:
    _check_core_engine_guards(recipe, ctx, findings, kw)
    _check_lr_and_preflight_guards(recipe, ctx, findings, kw)


def _check_veto_and_filter(
    recipe: Any, findings: list[CompatFinding], kw: Mapping[str, Any]
) -> None:
    transform = kw["transform"]
    training = kw["training"]
    trainer_args = kw["trainer_args"]
    engine = kw["engine"]
    env_str = kw["env_str"]
    veto = veto_requested(transform, trainer_args)
    if veto and not _has_deterministic_verifier(transform):
        findings.append(
            _f(
                "veto_rubric_requires_deterministic_verifier",
                "rubric_mode:veto",
                "deterministic_verifier",
                "incompatible",
                (
                    "transform.rubric_mode: veto lets the judge only take points away, and "
                    "nothing here gives points."
                ),
                remedy=(
                    "Add a checker that scores answers (transform.environment or non-judge "
                    "transform.reward), or set transform.rubric_mode: score."
                ),
                plain="The judge here can only take points away, and nothing gives points.",
                blocks_run=True,
                remedies=(
                    {"choose": "reward"},
                    {"set": {"rubric_mode": "score"}, "label": "Let the judge give points"},
                ),
            )
        )
    comb = _get_attr_or_key(transform, "reward_combinator")
    comb_mode = (
        str(comb.get("mode") or "gate").strip().lower()
        if isinstance(comb, Mapping) and comb
        else None
    )
    if veto and comb_mode in ("sequential", "weighted_sum") and _combinator_has_judge(transform):
        findings.append(
            _f(
                "veto_rubric_combinator_adds_reward",
                "rubric_mode:veto",
                f"reward_combinator:{comb_mode}",
                "incompatible",
                (
                    f"transform.reward_combinator mode: {comb_mode} lets a judge's own score "
                    "count toward the reward under rubric_mode: veto."
                ),
                remedy=(
                    "Use reward_combinator mode: gate with veto_rubric, or set "
                    "transform.rubric_mode: score."
                ),
                plain=(
                    "This way of combining scores lets the judge add points, while veto mode "
                    "only allows deductions."
                ),
                blocks_run=True,
                remedies=({"set": {"rubric_mode": "score"}, "label": "Let the judge give points"},),
            )
        )
    f_meta, f_path, f_err = _discover_filter_metadata(recipe)
    if f_err is not None:
        findings.append(
            _f(
                "filter_metadata_unreadable",
                "pre_flight:filter_metadata",
                "core_train",
                "degraded",
                (
                    f"The record of how these examples were chosen ({f_path}) cannot be read ("
                    f"{f_err})."
                ),
                remedy="Choose them again with actuator data filter.",
                plain="The record of how these examples were chosen cannot be read.",
                stage_order=("pre_flight", "core_train"),
            )
        )
    elif f_meta is not None:
        mismatches: list[str] = []
        m_model = f_meta.get("model_id") or f_meta.get("model")
        r_model = _get_attr_or_key(recipe, "model")
        if (
            isinstance(m_model, str)
            and m_model.strip()
            and isinstance(r_model, str)
            and r_model.strip()
            and m_model.strip() != r_model.strip()
        ):
            mismatches.append(f"chosen with {m_model.strip()}, trained on {r_model.strip()}")
        m_len = _as_int(
            f_meta["max_length"] if "max_length" in f_meta else f_meta.get("max_new_tokens")
        )
        r_len = _as_int(training.get("max_length"))
        if m_len is not None and r_len is not None and m_len != r_len:
            mismatches.append(f"answers up to {m_len} tokens, training allows {r_len}")
        if (
            isinstance(f_meta.get("enable_thinking"), bool)
            and isinstance(training.get("enable_thinking"), bool)
            and f_meta["enable_thinking"] != training["enable_thinking"]
        ):
            mismatches.append(
                (
                    f"thinking {'on' if f_meta['enable_thinking'] else 'off'} when chosen, "
                    f"{'on' if training['enable_thinking'] else 'off'} in training"
                )
            )
        findings.append(
            _f(
                "filter_metadata_mismatch" if mismatches else "filter_metadata_aligned",
                "pre_flight:filter_metadata",
                "core_train",
                "degraded" if mismatches else "ordered",
                (
                    "These examples were chosen by pass rate under other settings ("
                    f"{'; '.join(mismatches)}; {f_path})."
                )
                if mismatches
                else "These examples were chosen with this model and these settings.",
                remedy="Choose them again with actuator data filter and this recipe's settings."
                if mismatches
                else None,
                plain="These examples were chosen for a different model or settings."
                if mismatches
                else "These examples were chosen with this model and these settings.",
                stage_order=("pre_flight", "core_train"),
            )
        )
    if _get_attr_or_key(_get_attr_or_key(recipe, "pre_flight"), "filter_pass_rate") is not None:
        if engine == "mlx":
            findings.append(
                _f(
                    "filter_pass_rate_engine_unsupported",
                    "pre_flight:filter_pass_rate",
                    "engine:mlx",
                    "incompatible",
                    (
                        "pre_flight.filter_pass_rate runs through PyTorch, which "
                        "training.engine: mlx does not use."
                    ),
                    remedy=(
                        "Train on training.engine: trl, or filter examples first with "
                        "actuator data filter."
                    ),
                    plain=(
                        "Choosing examples by pass rate runs on the general engine, not the "
                        "Mac engine."
                    ),
                    blocks_run=True,
                    remedies=({"set": {"engine": "trl"}, "label": "Use the general engine"},),
                )
            )
        if isinstance(env_str, str) and env_str.startswith(HARBOR):
            findings.append(
                _f(
                    "filter_pass_rate_task_set",
                    "pre_flight:filter_pass_rate",
                    "harbor",
                    "incompatible",
                    (
                        "pre_flight.filter_pass_rate answers prompt rows; container task set "
                        f"({env_str}) holds tasks played in containers."
                    ),
                    remedy="Remove pre_flight.filter_pass_rate for this environment.",
                    plain="Choosing examples by pass rate does not work on container task sets.",
                    blocks_run=True,
                )
            )
        elif isinstance(env_str, str) and _plays_episodes(env_str):
            findings.append(
                _f(
                    "filter_pass_rate_episodes",
                    "pre_flight:filter_pass_rate",
                    f"environment:{env_str}",
                    "incompatible",
                    (
                        "pre_flight.filter_pass_rate answers each prompt once, while "
                        f"{env_str} plays multi-turn episodes."
                    ),
                    remedy="Remove pre_flight.filter_pass_rate for this environment.",
                    plain=(
                        "Choosing examples by pass rate does not apply to multi-turn environments."
                    ),
                    blocks_run=True,
                )
            )


def _check_selfdistill_and_external_agent(
    recipe: Any, ctx: CompatContext, findings: list[CompatFinding], kw: Mapping[str, Any]
) -> None:
    transform = kw["transform"]
    kind = kw["kind"]
    quantization = kw["quantization"]
    engine = kw["engine"]
    use_vllm = kw["use_vllm"]
    vllm_mode = kw["vllm_mode"]
    if _is_self_distill(recipe, transform):
        sd_blk = "sdpo" if kind == "sdpo" else "self_distill"
        is_sdft = _is_sdft_only(recipe, transform)
        if (
            isinstance(_get_attr_or_key(transform, "teacher_model"), str)
            and _get_attr_or_key(transform, "teacher_model").strip()
        ):
            findings.append(
                _f(
                    "self_distill_external_teacher_conflict",
                    sd_blk,
                    "transform.teacher_model",
                    "incompatible",
                    (
                        "Self-distillation uses the model as its own teacher and cannot also "
                        "take transform.teacher_model."
                    ),
                    remedy="Remove transform.teacher_model, or use transform.kind: distill.",
                    plain="Self-distillation cannot also take a separate teacher model.",
                    blocks_run=True,
                    remedies=({"set": {"teacher": None}, "label": "Remove the teacher model"},),
                )
            )
        if (
            is_sdft
            and not bool(_get_attr_or_key(transform, "skald_enabled", False))
            and ctx.dataset_columns is not None
            and not (
                {str(c).strip().lower() for c in ctx.dataset_columns}
                & (_HINT_COLUMNS | _HINT_FALLBACK_COLUMNS | {"messages"})
            )
        ):
            findings.append(
                _f(
                    "self_distill_missing_hint_column",
                    "self_distill",
                    "dataset_columns",
                    "incompatible",
                    (
                        "Self-distillation needs a hint, reference, demonstration, solution, "
                        "answer, or completion column (or messages), and the dataset has "
                        "none."
                    ),
                    remedy="Add such a column, or map one with --columns COL=hint.",
                    plain="Learning from hints needs a hint or reference answer in each example.",
                    blocks_run=True,
                    remedies=({"choose": "data"},),
                )
            )
        if is_sdft and (ctx.fsdp_enabled or ctx.num_processes > 1):
            findings.append(
                _f(
                    "self_distill_multi_gpu_unsupported",
                    "self_distill",
                    "distributed:fsdp2"
                    if ctx.fsdp_enabled
                    else f"distributed:gpus={ctx.num_processes}",
                    "incompatible",
                    "Self-distillation trains on one GPU for now.",
                    remedy="Train with --gpus 1.",
                    plain="Learning from hints trains on one graphics card for now.",
                    blocks_run=True,
                    remedies=({"set": {"gpus": 1}, "label": "Train on one graphics card"},),
                )
            )
        if engine in ("mlx", "unsloth"):
            findings.append(
                _f(
                    "self_distill_engine_unsupported",
                    sd_blk,
                    f"engine:{engine}",
                    "incompatible",
                    f"Self-distillation does not run on training.engine: {engine}.",
                    remedy="Use training.engine: actuator or trl.",
                    plain=f"Self-distillation does not run on {_ENGINE_WORDS[engine]}.",
                    blocks_run=True,
                    remedies=({"set": {"engine": "actuator"}, "label": "Use Actuator's engine"},),
                )
            )
    if _get_attr_or_key(transform, "external_agent") is not None:
        if _get_attr_or_key(transform, "harness") is not None or bool(
            _get_attr_or_key(transform, "harnesses")
        ):
            findings.append(
                _f(
                    "external_agent_harness_conflict",
                    "external_agent",
                    "harness",
                    "incompatible",
                    (
                        "transform.external_agent cannot combine with transform.harness / "
                        "transform.harnesses."
                    ),
                    remedy=(
                        "Choose one: drop transform.harness/harnesses or drop "
                        "transform.external_agent."
                    ),
                    plain=(
                        "External-agent training and external-harness training cannot both "
                        "be enabled."
                    ),
                    blocks_run=True,
                )
            )
        rl_conf = [
            lbl
            for cond, lbl in (
                (engine == "mlx", "engine:mlx"),
                (quantization in ("nf4", "affine4"), f"quantization:{quantization}"),
                (not use_vllm, "use_vllm:false"),
                (use_vllm and vllm_mode != "async", f"vllm_mode:{vllm_mode or 'unset'}"),
            )
            if cond
        ]
        if rl_conf:
            fixes = [
                *(
                    [
                        {
                            "set": {"use_vllm": True, "vllm_mode": "async"},
                            "label": "Use a separate answer server",
                        }
                    ]
                    if (not use_vllm or vllm_mode != "async")
                    else []
                ),
                *(
                    [{"set": {"quantization": None}, "label": "Train on full-precision weights"}]
                    if quantization in ("nf4", "affine4")
                    else []
                ),
            ]
            findings.append(
                _f(
                    "external_agent_proxy_rl_incompatible",
                    "external_agent",
                    "+".join(rl_conf),
                    "incompatible",
                    (
                        "An external agent requires 16-bit weights with async vLLM, which "
                        f"conflicts with {', '.join(rl_conf)}."
                    ),
                    remedy=(
                        "Use training.engine: actuator or trl, 16-bit base weights, "
                        "training.use_vllm: true, and training.vllm_mode: async."
                    ),
                    plain=(
                        "Training on an outside agent's work needs a separate async vLLM "
                        "server on a 16-bit model."
                    ),
                    blocks_run=True,
                    remedies=tuple(fixes),
                )
            )


def _check_veto_filter_selfdistill(
    recipe: Any, ctx: CompatContext, findings: list[CompatFinding], **kw: Any
) -> None:
    _check_veto_and_filter(recipe, findings, kw)
    _check_selfdistill_and_external_agent(recipe, ctx, findings, kw)
