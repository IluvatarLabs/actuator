"""One way to build every TRL trainer.

Each kind of run fills in a :class:`Build` (arguments, rows, what its trainer is given) and names
TRL's class. The adapter, the wrappers around the class and what follows construction are shared."""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import json
import logging
import os
import urllib.parse
import warnings
import weakref
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.trl import _grpo_shared as _gs, environments
from actuator.adapters.trl._appliance_checks import _assistant_only_loss
from actuator.adapters.trl._appliance_data import (
    _samples_answers,
    rows_to_dataset,
    template_source,
    with_row_meta,
)
from actuator.adapters.trl._appliance_load import (
    _is_streamed_gguf_grpo,
    _model_options,
    bounded_vllm_length,
    hub_config,
    trust,
)
from actuator.adapters.trl._appliance_runtime import (
    _config_class,
    _config_fields,
    appliance_device,
    default_cuda_dtype_name,
    min_cuda_sm,
    resolve_vllm_weight_sharing,
)
from actuator.adapters.trl._methods_lora import (
    AdapterReference,
    load_init_adapter,
    peft_config_for,
    template_tokens,
)
from actuator.adapters.trl.self_distill import TEACHER_PROMPT, hint_rows
from actuator.adapters.trl.vllm_placement import (
    is_colocated_vllm,
    is_dedicated_vllm_server,
    is_sequential_vllm,
    trl_vllm_config_kwargs,
)
from actuator.errors import ActuatorRefusal, install_command
from actuator.recipes.hardware import vram_limit_gib
from actuator.recipes.memory import freezes_moe_router
from actuator.recipes.optimizers import is_actgra_optimizer
from actuator.recipes.pipeline import FlowError
from actuator.recipes.schema import (
    ASYNC_IMPORTANCE_SAMPLING_MODE,
    ApplianceRecipe,
    hub_source,
    rollout_kv_cache_mode,
)

logger = logging.getLogger(__name__)
_GIB = 1024**3


def vllm_arguments(
    recipe: ApplianceRecipe, model: Any, *, rows: Any = None, tokenizer: Any = None
) -> dict[str, Any]:
    """What TRL's config is told about vLLM for this run."""
    from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

    s = recipe.trainer_settings
    told = recipe.trainer_args
    args = trl_vllm_config_kwargs(s.use_vllm, s.vllm_mode)
    if is_dedicated_vllm_server(s.vllm_mode, use_vllm=s.use_vllm):
        args["vllm_server_host"] = told.get("vllm_server_host", "127.0.0.1")
        server = os.environ.get("ACTUATOR_VLLM_SERVER")
        port = urllib.parse.urlsplit(server or "").port
        if port and not told.get("vllm_server_base_url"):
            args["vllm_server_base_url"] = server
    elif s.use_vllm and is_colocated_vllm(s.use_vllm, s.vllm_mode):
        shared = model is not None and get_shared_vllm_handle(model) is not None
        sharing = "shared" if shared else resolve_vllm_weight_sharing(recipe)
        if sharing != "none":
            args["vllm_enable_sleep_mode"] = sharing == "sleep"
        if sharing == "sleep" and "vllm_gpu_memory_utilization" not in told:
            import torch

            limit_gib = vram_limit_gib(s.vram_limit_gb)
            if limit_gib is not None and torch.cuda.is_available():
                total = torch.cuda.mem_get_info()[1]
                limit = limit_gib * _GIB
                if limit < total:
                    weights = sum(p.numel() * p.element_size() for p in model.parameters())
                    used = max(torch.cuda.memory_reserved(), weights)
                    args["vllm_gpu_memory_utilization"] = round(
                        min(0.3, max(0.05, (limit - used - 2 * _GIB) / total)), 4
                    )
        if (
            "vllm_max_model_length" in _config_fields(recipe)
            and "vllm_max_model_length" not in told
        ):
            bounded = bounded_vllm_length(
                recipe, getattr(model, "config", None), rows=rows, tokenizer=tokenizer
            )
            if bounded is not None:
                args["vllm_max_model_length"] = bounded
    return args


def vllm_unavailable() -> str | None:
    """Why vLLM cannot sample on this computer, else ``None``."""
    get = install_command("vllm")
    if importlib.util.find_spec("vllm") is None:
        return f"vLLM is not installed. Install with {get} or switch use_vllm off."
    import torch
    from trl.import_utils import is_vllm_available

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        is_vllm_available()
    for warned in caught:
        if "vLLM" in str(warned.message):
            return f"{warned.message} {get} installs the version TRL supports."
    if not torch.cuda.is_available():
        return "torch sees no CUDA device; vLLM requires NVIDIA GPUs. Switch use_vllm off."
    return None


def vllm_weights_unavailable(recipe: ApplianceRecipe, *, read_hub: bool = True) -> str | None:
    """Why the trained weights cannot reach vLLM, else ``None``."""
    s = recipe.trainer_settings
    if not s.use_vllm or s.engine == "unsloth":
        return None
    if s.experts_in_4bit is True:
        why = (
            "experts_in_4bit holds 3D MoE experts in 4-bit form vLLM cannot stream",
            "set experts_in_4bit: false",
        )
    elif recipe.lora is not None and recipe.lora_args.get("trainable_token_indices"):
        why = (
            "trainable_token_indices trains token rows vLLM cannot sync",
            "remove trainable_token_indices",
        )
    elif s.chat_template is not None:
        try:
            rows = template_tokens(recipe, read_hub=read_hub)[1]
            size = hub_config(recipe, read_hub=read_hub).get_text_config().vocab_size
        except OSError:
            if not read_hub:
                return None
            raise
        if rows == size:
            return None
        why = (
            f"chat_template resizes embeddings to {rows} while vLLM keeps {size}",
            "use an instruct model without chat_template",
        )
    else:
        return None
    return f"training.use_vllm: {why[0]}. Switch use_vllm off (--no-use-vllm), or {why[1]}."


SFT_LIGER_KERNELS = {"cross_entropy": False, "fused_linear_cross_entropy": False}


@dataclasses.dataclass
class Build:
    """A trainer in the making."""

    recipe: ApplianceRecipe
    model: Any
    tokenizer: Any
    rows: Any
    dev: Any
    args: dict[str, Any]
    images: bool
    given: dict[str, Any] = dataclasses.field(default_factory=dict)  # to the class
    mixins: list[type] = dataclasses.field(default_factory=list)
    after: list[Callable[[Any], None]] = dataclasses.field(default_factory=list)
    record: dict[str, Any] = dataclasses.field(default_factory=dict)  # for the run's read-back
    env: Any = None

    def train_a_copy_too(self) -> None:
        """TRL loads the model again by name; have it load the same weights the same way."""
        own = self.args.get("model_init_kwargs") or {}
        self.args["model_init_kwargs"] = {**_model_options(self.recipe), **own}


# --- Supervised and preference training ---


def _defer_liger(job: Build) -> None:
    """Defer Liger patching on ``engine == 'actuator'`` until ``fastpath.install`` settles."""
    if job.args.pop("use_liger_kernel", False):
        cfg = {**(job.args.get("liger_kernel_config") or {}), **SFT_LIGER_KERNELS}
        job.after.append(lambda trainer: setattr(trainer, "actuator_liger_kernel_config", cfg))


def _sft(job: Build) -> type:
    from trl import SFTTrainer
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    s = job.recipe.trainer_settings
    control = job.recipe.control_config()
    keep = control.preserve if control.enabled else None
    own = s.engine == "actuator"
    unpadded = s.padding_free and not s.packing and not s.fp8_training
    declared = job.recipe.training is not None and job.recipe.training.max_length is not None
    if unpadded and not (own and declared):
        job.args["max_length"] = None
    job.args["packing"] = bool(s.packing) and not s.fp8_training
    job.args["assistant_only_loss"] = not job.images and _assistant_only_loss(
        job.recipe, job.tokenizer, job.rows[0], said="Nothing was trained."
    )
    if own:
        _defer_liger(job)
        job.args.pop("padding_free", None)

        def switch(trainer: Any) -> None:
            if unpadded and isinstance(trainer.data_collator, DataCollatorForLanguageModeling):
                for reads in (trainer.data_collator, trainer, trainer.args):
                    reads.padding_free = True

        job.after.append(switch)
    elif keep is not None and (keep.project_conflicts or not keep.fused):  # these read the logits
        job.args["use_liger_kernel"] = False
    return SFTTrainer


def _keep_the_start(job: Build) -> None:
    """A full fine-tune is compared with a copy of its start; LoRA runs switch adapters."""
    if job.recipe.lora is not None or job.recipe.transform.init_adapter_path is not None:
        return
    if template_source(job.recipe) is None:
        job.train_a_copy_too()
    else:  # by name TRL would load it without the rows its new words need
        from trl.experimental.utils import create_reference_model

        job.given["ref_model"] = create_reference_model(job.model)


def _dpo(job: Build) -> type:
    from trl import DPOTrainer

    _keep_the_start(job)
    if job.recipe.trainer_settings.engine == "actuator":
        _defer_liger(job)
    return DPOTrainer


def _kto(job: Build) -> type:
    from trl import KTOTrainer
    from trl.data_utils import unpair_preference_dataset

    if {"chosen", "rejected"} <= set(job.rows.column_names):
        job.rows = unpair_preference_dataset(job.rows).shuffle(seed=job.recipe.run.seed)
    _keep_the_start(job)
    return KTOTrainer


def _orpo(job: Build) -> type:
    from trl.experimental.orpo import ORPOTrainer

    return ORPOTrainer


def _simpo(job: Build) -> type:
    from trl.experimental.cpo import CPOTrainer

    s = job.recipe.trainer_settings
    job.args.update(loss_type="simpo", simpo_gamma=s.simpo_gamma, cpo_alpha=s.cpo_alpha)
    return CPOTrainer


def _reward(job: Build) -> type:
    from trl import RewardTrainer

    return RewardTrainer


# --- Rewards and the environments that give them ---


def _play(job: Build) -> list[Any]:
    """Have the run's environment play and score its episodes; return the rewards it brings."""
    from actuator.adapters.trl._methods_rewards import RecordedReward

    recipe = job.recipe
    tf = recipe.transform
    agent = tf.external_agent
    if environments.trains_on_tasks(recipe):
        tasks, job.dev = environments.train_tasks(recipe)
        job.rows = tasks.train_dataset
        job.given["environment_factory"] = tasks.environment_factory
        return [tasks.reward_func()]
    if agent is not None:
        asked = (agent.tasks, agent.command)
        make = functools.partial(
            environments.ExternalAgentEnvironment,
            *asked,
            timeout=agent.timeout,
            folders=agent.folders,
            pass_env=agent.pass_env,
        )
    elif environments.trains_on_scored_env(recipe):
        from actuator.probes.envs import load_environment

        make = functools.partial(load_environment, str(tf.environment))
    else:
        return []
    env = job.env = make()
    silent = recipe.trainer_settings.enable_thinking is False
    if hasattr(env, "bind_runtime"):
        text = getattr(job.tokenizer, "tokenizer", job.tokenizer)
        env.bind_runtime(tokenizer=text, disable_thinking=silent)
    if agent is not None or job.rows is None or not len(job.rows):
        rows = env.dataset_rows()
        asked = {str(task).strip() for task in getattr(tf, "task_ids", None) or ()} - {""}
        kept = [r for r in rows if not asked or str(r.get("task_id") or "").strip() in asked]
        if not kept:
            raise ActuatorRefusal(f"task_ids matched zero tasks in {tf.environment!r}.")
        job.rows = rows_to_dataset(with_row_meta(kept))
    if recipe.trainer_settings.vllm_mode == "async":  # the rollout process plays and scores
        from actuator.adapters.trl.async_grpo import RolloutSource

        job.given["rollout_source"] = RolloutSource(make, disable_thinking=silent)
        return []
    factory = env.trl_environment_factory() if hasattr(env, "trl_environment_factory") else None
    if factory is not None:
        job.given["environment_factory"] = factory
    reward = env.reward_func()
    if not isinstance(reward, RecordedReward):  # of a built-in environment
        reward = RecordedReward(reward, reward.__name__)
    return [reward]


def _rewards(job: Build) -> list[Any]:
    """The environment's rewards and those ``transform.reward`` names, weighted as it says."""
    from actuator.probes.reward import reward_functions

    own = _play(job)
    if not job.recipe.transform.reward:
        return own
    named, weights = reward_functions(str(job.recipe.transform.reward), job.rows, training=True)
    if own:
        named = [environments.leaves_out_unscored(func, own[0]) for func in named]
    if weights is not None:
        job.args["reward_weights"] = [*[1.0] * len(own), *weights]
    return [*own, *named]


def _grpo_rewards(job: Build) -> list[Any]:
    from actuator.adapters.trl._methods_rewards import (
        TeacherReward,
        _apply_reward_combinator,
        with_abstentions,
    )

    tf = job.recipe.transform
    funcs, weights = _apply_reward_combinator(job.recipe, _rewards(job), job.rows)
    funcs = with_abstentions(job.recipe, funcs)
    if weights is not None:
        job.args["reward_weights"] = weights
    if tf.reward_normalization == "per_reward":
        job.args["multi_objective_aggregation"] = "normalize_then_sum"
    elif tf.reward_normalization is not None:
        job.args.setdefault("scale_rewards", tf.reward_normalization)
    if tf.teacher_model and tf.teacher_weight:
        guided = TeacherReward(job.recipe, job.tokenizer)
        job.after.append(lambda trainer: setattr(guided, "trainer", trainer))
        funcs.append(guided)
        if job.args.get("reward_weights") is not None:
            job.args["reward_weights"] = [*job.args["reward_weights"], 1.0]
    return funcs


def _grpo(job: Build) -> type:
    recipe = job.recipe
    s = recipe.trainer_settings
    given = job.given
    harness = environments.trains_on_harness(recipe)
    if not harness:
        given.update(environments.trainer_kwargs(recipe, job.tokenizer))
        given["reward_funcs"] = _grpo_rewards(job)
    beta = recipe.effective_grpo_beta() or float(job.args.get("beta") or 0.0)
    if beta > 0.0:
        job.args["beta"] = beta
        if recipe.lora is None:
            job.train_a_copy_too()
    if harness:
        from actuator.adapters.trl.async_grpo import harness_grpo

        return harness_grpo(job)
    if s.vllm_mode == "async":
        from actuator.adapters.trl.async_grpo import AsyncAgenticGRPOTrainer, AsyncOptions

        job.args.setdefault("vllm_importance_sampling_mode", ASYNC_IMPORTANCE_SAMPLING_MODE)
        loss = _gs.resolve_off_policy_loss_type(job.args)
        given["async_options"] = AsyncOptions(
            given.pop("rollout_source", None),
            loss,
            s.vllm_sync,
            s.microbatch_tokens,
            reward_uses_gpu="rm:" in str(recipe.transform.reward),
        )
        return AsyncAgenticGRPOTrainer
    streamed = _is_streamed_gguf_grpo(recipe)
    if streamed or is_sequential_vllm(s.vllm_mode, use_vllm=s.use_vllm):
        from actuator.adapters.trl.grpo import swap_grpo

        told = (recipe, job.model, job.tokenizer, job.args, given)
        return swap_grpo(*told, streamed_gguf=streamed)
    cached = rollout_kv_cache_mode(s.rollout_kv_cache)
    if s.engine == "actuator" or cached is not None:
        from actuator.adapters.trl.grpo import SwapGRPOTrainer

        if cached is not None:
            given["rollout_kv_cache"] = cached
        return SwapGRPOTrainer
    from trl import GRPOTrainer

    return GRPOTrainer


# --- Distillation ---


def load_teacher(recipe: ApplianceRecipe, name: str) -> Any:
    from actuator.adapters.loading import loaders

    source, revision = hub_source(name)
    options = {**trust(recipe), "use_kernels": False}
    if recipe.trainer_settings.dtype is not None or appliance_device(recipe) == "cuda":
        options["dtype"] = default_cuda_dtype_name(recipe.trainer_settings.dtype)
    # Never load a teacher with the student's architecture class (e.g., dense student + MoE teacher).
    loader = loaders("distill", None)[0]
    return loader.from_pretrained(source, revision=revision, **options)


def _refuse_unknown_teachers(job: Build, teachers: Mapping[str, Any]) -> None:
    """Among several teachers, every row names the one that continues it."""
    for label, table in (("train", job.rows), ("eval", job.dev)):
        named = table is not None and "teacher_id" in table.column_names
        if table is None or (not named and len(teachers) == 1):
            continue
        if not named:
            raise FlowError(f"Multi-teacher distillation requires 'teacher_id' in {label} dataset.")
        unknown = sorted(set(map(str, table["teacher_id"])) - set(teachers))
        if unknown:
            raise FlowError(f"{label} dataset has unknown teacher_id {unknown}.")


def _distill(job: Build) -> type:
    recipe = job.recipe
    s = recipe.trainer_settings
    tf = recipe.transform
    if not s.distill_on_policy:
        from actuator.adapters.trl.distill import DistillTrainer

        job.args["use_liger_kernel"] = False
        job.given.update(
            teacher_model=load_teacher(recipe, tf.teacher_model),
            weight=s.distill_weight,
            temperature=recipe.setting("transform.temperature"),
        )
        return DistillTrainer
    from trl import DistillationTrainer

    job.args["temperature"] = recipe.setting("transform.temperature")
    if not tf.teacher_models and tf.teacher_model is None:
        raise FlowError(
            "On-policy distillation requires transform.teacher_model or teacher_models."
        )
    if tf.teacher_models:
        _refuse_unknown_teachers(job, tf.teacher_models)
        loaded = {str(key): load_teacher(recipe, str(m)) for key, m in tf.teacher_models.items()}
        alone = len(loaded) == 1 and "teacher_id" not in job.rows.column_names
        job.given["teacher_model"] = next(iter(loaded.values())) if alone else loaded
    else:
        job.given["teacher_model"] = load_teacher(recipe, tf.teacher_model)
    return DistillationTrainer


def _own_teacher(job: Build, defaults: Mapping[str, Any]) -> None:
    """What the trainers share whose teacher is the student itself: its start, average or now."""
    recipe = job.recipe
    asked = recipe.setting("transform.teacher_model_kind")
    job.args = {
        "max_prompt_length": None,
        **defaults,
        **job.args,
        "temperature": recipe.setting("transform.temperature"),
        "teacher_model_kind": asked,
    }
    if "logging_steps" not in recipe.trainer_args:
        job.args["logging_steps"] = 1
    if asked == "init_adapter":
        rate = recipe.trainer_args.get("teacher_update_rate")
        if rate is not None and float(rate) != 0.0:
            raise ActuatorRefusal(
                f"teacher_model_kind 'init_adapter' conflicts with rate={rate}.",
                code="compat_conflict",
            )
        job.args.update(teacher_model_kind="ema", teacher_update_rate=0.0)
    if recipe.lora is None and asked in ("base", "ema"):
        job.train_a_copy_too()

    def keep_apart(trainer: Any) -> None:
        from actuator.adapters.trl.distill import keep_teacher_apart

        continued = recipe.transform.init_adapter_path is not None and asked in (
            "init_adapter",
            "ema",
        )
        keep_teacher_apart(trainer, recipe, from_student=continued)

    job.after.append(keep_apart)


def _tilts(job: Build, **skald: Any) -> None:
    """Tilt the teacher as SKALD does; TRL's one-token mode has no distribution to tilt."""
    from actuator.adapters.trl.distill import SkaldTrainer

    if job.args.get("distillation_mode") == "sampled_token":
        raise FlowError("skald_tilt_init/ssd_jsd_threshold require 'topk_logits' or 'full_logits'.")
    job.mixins.append(SkaldTrainer)
    job.given.update(skald)
    job.record.setdefault("skald", {}).update(skald)


def _uses_skill_cards(recipe: ApplianceRecipe) -> bool:
    return bool(recipe.transform.skald_enabled or recipe.transform.skald_skill_cards_dir)


def _self_distill(job: Build) -> type:
    from trl.experimental.sdft import SDFTTrainer

    from actuator.adapters.trl.distill import SsdTrainer, with_skill_cards

    recipe = job.recipe
    tf = recipe.transform
    template = TEACHER_PROMPT
    if _uses_skill_cards(recipe):
        from actuator.harness.skald import SKALD_TEACHER_PROMPT as template

        columns = ("prompt", "privileged_context")
        job.rows, job.dev, job.record["skald"] = with_skill_cards(
            recipe, job.rows, job.dev, columns=columns
        )
    else:
        job.rows = hint_rows(job.rows)
        job.dev = None if job.dev is None else hint_rows(job.dev, what="development rows")
    _own_teacher(job, {"num_generations": 1, "teacher_prompt_template": template})
    if tf.skald_tilt_init:
        _tilts(job, skald_tilt_init=float(tf.skald_tilt_init), skald_advantage_gate=False)
    if tf.ssd_jsd_threshold is not None:
        if job.args.get("distillation_mode") == "sampled_token":
            raise FlowError("ssd_jsd_threshold requires 'topk_logits' or 'full_logits'.")
        if job.args.get("use_teacher_server"):
            raise FlowError("ssd_jsd_threshold is unsupported with remote teacher servers.")
        job.mixins.append(SsdTrainer)
        job.given["ssd_jsd_threshold"] = float(tf.ssd_jsd_threshold)
        job.after.append(lambda trainer: job.record.update(ssd=trainer.actuator_ssd))
    return SDFTTrainer


def _sdpo(job: Build) -> type:
    from trl.experimental.sdpo import SDPOTrainer

    from actuator.adapters.trl.distill import with_skill_cards

    recipe = job.recipe
    tf = recipe.transform
    if environments.trains_on_harness(recipe):
        raise FlowError("transform.kind: sdpo does not support external agent harnesses; use grpo.")
    answers = recipe.setting("trainer_args.num_generations")
    _own_teacher(job, {"num_generations": answers, "distillation_weight": 1.0})
    job.args.pop("beta", None)
    funcs = _rewards(job)
    if _uses_skill_cards(recipe):
        from actuator.harness.skald import SKALD_SDPO_FEEDBACK_TEMPLATE

        job.rows, job.dev, job.record["skald"] = with_skill_cards(recipe, job.rows, job.dev)
        job.args.setdefault("include_environment_feedback", True)
        job.args.setdefault("feedback_template", SKALD_SDPO_FEEDBACK_TEMPLATE)
    if not funcs:
        if not job.args.get("include_environment_feedback"):
            raise FlowError(
                "transform.kind: sdpo requires reward, environment, or "
                "include_environment_feedback=True."
            )
        weight = float(job.args["distillation_weight"])
        if weight != 1.0:
            raise FlowError(f"Feedback-only SDPO requires distillation_weight=1.0, got {weight}.")
        funcs = [lambda completions, **_: [0.0] * len(completions)]
    if tf.skald_tilt_init or tf.skald_advantage_gate:
        _tilts(
            job,
            skald_tilt_init=float(tf.skald_tilt_init or 0.0),
            skald_advantage_gate=bool(tf.skald_advantage_gate),
        )
    job.given["reward_funcs"] = funcs
    return SDPOTrainer


def _mopd(job: Build) -> type:
    from actuator.runtime.launch import TEACHER_SERVERS_ENV

    s = job.recipe.trainer_settings
    if importlib.util.find_spec("aiohttp") is None:
        raise FlowError(f"transform.kind: mopd requires aiohttp>=3.9 ({install_command('rl')}).")
    if s.use_liger_kernel or job.args.get("use_liger_kernel"):
        raise FlowError("transform.kind: mopd does not support use_liger_kernel=True.")
    from trl.experimental.async_distillation import AsyncDistillationTrainer

    told = job.recipe.transform.teacher_server_urls or job.args.get("teacher_server_urls")
    for name in (TEACHER_SERVERS_ENV, "ACTUATOR_TEACHER_SERVER_URLS"):
        told = told or os.environ.get(name)
    try:
        told = json.loads(told) if isinstance(told, str) else told
    except json.JSONDecodeError as exc:
        raise FlowError(f"teacher_server_urls is invalid JSON: {exc}") from exc
    if not isinstance(told, Mapping) or not told:
        raise FlowError("transform.kind: mopd requires teacher_server_urls.")
    servers = {str(key): str(url).rstrip("/") for key, url in told.items()}
    _refuse_unknown_teachers(job, servers)
    student = job.args.get("vllm_server_base_url") or os.environ.get("ACTUATOR_VLLM_SERVER")
    reads = _config_fields(job.recipe)
    job.args = {name: value for name, value in job.args.items() if name in reads}
    job.args.update(
        dtype=default_cuda_dtype_name(job.recipe.trainer_args.get("dtype") or s.dtype),
        use_liger_kernel=False,
        vllm_server_base_url=str(student or "http://127.0.0.1:8000").strip().rstrip("/"),
        teacher_server_urls=servers,
        temperature=job.recipe.setting("transform.temperature"),
    )
    oldest = min_cuda_sm()
    if oldest is None or oldest >= (9, 0):
        return AsyncDistillationTrainer
    from actuator.adapters.trl.fastpath import attention, attention_implementation

    sm8_attn = attention_implementation(job.recipe)
    if sm8_attn is None:
        sm8_attn = (
            "flash_attention_2"
            if importlib.util.find_spec("flash_attn") is not None
            else (attention.register() if attention.unavailable() is None else "sdpa")
        )

    class _MopdAttnTrainer(AsyncDistillationTrainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            m = kwargs.get("model")
            t = (
                None
                if m is None or isinstance(m, str)
                else (m if getattr(m, "_supports_flash_attn", True) else m.get_decoder())
            )
            orig = getattr(t, "set_attn_implementation", None)
            if orig is not None:

                def keep_sm8(_impl: Any) -> Any:
                    return orig(sm8_attn)

                t.set_attn_implementation = keep_sm8
            try:
                super().__init__(*args, **kwargs)
            finally:
                if orig is not None:
                    t.set_attn_implementation = orig

    return _MopdAttnTrainer


# --- Every kind ---

_KINDS: dict[str, Callable[[Build], type]] = {
    "sft": _sft,
    "distill": _distill,
    "dpo": _dpo,
    "kto": _kto,
    "orpo": _orpo,
    "simpo": _simpo,
    "reward": _reward,
    "grpo": _grpo,
    "self_distill": _self_distill,
    "sdpo": _sdpo,
    "mopd": _mopd,
}
_REFERENCES = {"grpo": "beta_zero_no_ref", "sft": "sft_no_ref"}
_TEACHERS = {
    "init_adapter": "frozen_init_adapter_ema",
    "ema": "ema_initialized_from_init_adapter",
    "base": "raw_base_via_disable_adapter",
}


def _wear_adapter(job: Build) -> None:
    """Give the model its LoRA: a new one TRL attaches, or the saved one this run continues."""
    recipe = job.recipe
    kind = recipe.transform.kind
    if recipe.transform.uni_mopd_init_adapters:
        from actuator.adapters.trl.distill import started_from_adapters

        folder = Path(job.args["output_dir"]) / ".uni_mopd_init_adapter"
        job.model, job.record["uni_mopd"] = started_from_adapters(recipe, job.model, folder)
        return
    if recipe.transform.init_adapter_path is None:
        job.given["peft_config"] = peft_config_for(recipe, job.model)
        return
    if kind == "grpo":
        alone = recipe.trainer_settings.vllm_mode == "async" or environments.trains_on_harness(
            recipe
        )
        held = alone and bool(job.args.get("beta"))
    else:
        control = recipe.control_config()
        keep = control.preserve
        holds = control.adaptive_kl is not None or (keep is not None and bool(keep.kl_coef))
        held = kind in ("sft", "orpo", "simpo") and control.enabled and holds
    job.model, record = load_init_adapter(job.model, recipe, reference=held)
    job.record["init_adapter"] = record

    def name_reference(trainer: Any) -> None:
        if held:
            record["reference_mode"] = "preserve_kl_proxy_ref_adapter"
            if getattr(trainer, "ref_model", None) is None:
                trainer.ref_model = AdapterReference(trainer.model)
        elif "ref" in trainer.model.peft_config:
            record.update(reference_mode="trl_auto_ref_adapter", ref_adapter_name="ref")
            record["reference_adapter_attached"] = True
        elif kind in ("self_distill", "sdpo"):
            teacher = recipe.setting("transform.teacher_model_kind")
            record["teacher_model_kind"] = teacher
            record["reference_mode"] = _TEACHERS.get(teacher, "live_student")
        else:
            record["reference_mode"] = _REFERENCES.get(kind, "reference_free")

    job.after.append(name_reference)


def wrap_trainer_cls(job: Build, base: type) -> type:
    """``base`` under the run's wrappers, innermost first: SKALD, SSD, shared vLLM, ActGRA."""
    from actuator.adapters.trl.vllm_shared import (
        get_shared_vllm_handle,
        make_shared_vllm_trainer_cls,
    )

    cls = base
    for mixin in job.mixins:
        cls = type(f"{mixin.__name__}{cls.__name__}", (mixin, cls), {})
    if get_shared_vllm_handle(job.model) is not None:
        cls = make_shared_vllm_trainer_cls(cls)
    if is_actgra_optimizer(job.recipe.trainer_settings.optim):
        from actuator.adapters.trl.fastpath.actgra import ActGRAConfig, make_actgra_trainer_class

        config = ActGRAConfig.from_recipe(job.recipe, seed=job.recipe.run.seed)
        job.given["actgra_config"] = config

        def stamp(trainer: Any) -> None:
            trainer._actuator_actgra_config = config
            trainer.actuator_custom_optim = "actgra"

        job.after.append(stamp)
        cls = make_actgra_trainer_class(cls)
    return cls


def _shared_args(job: Build) -> None:
    """The arguments every kind takes from the recipe the same way."""
    s = job.recipe.trainer_settings
    if s.beta is not None and "beta" in _config_fields(job.recipe):
        job.args["beta"] = float(s.beta)
    if _samples_answers(job.recipe):
        job.args["max_completion_length"] = s.max_length
        job.args.update(
            vllm_arguments(job.recipe, job.model, rows=job.rows, tokenizer=job.tokenizer)
        )
    else:
        job.args["max_length"] = s.max_length
    if s.fp8_training is not None:
        for name in ("padding_free", "packing"):
            job.args.pop(name, None)
        block = job.args.get("pad_to_multiple_of") or 16
        job.args["pad_to_multiple_of"] = -(-int(block) // 16) * 16
    if job.args.get("cast_lm_head_to_fp32") and hasattr(job.model, "_actuator_gguf_manifest"):
        raise ActuatorRefusal(
            "cast_lm_head_to_fp32 is incompatible with packed GGUF output heads.",
            code="compat_conflict",
        )


def _finish(job: Build, trainer: Any) -> None:
    from actuator.adapters.trl.rl_stability import hold_moe_routers, train_as_merged_bf16

    s = job.recipe.trainer_settings
    for finish in job.after:
        finish(trainer)
    if freezes_moe_router(job.recipe):
        sampled = job.recipe.transform.kind == "grpo" and s.moe_router != "train"
        hold_moe_routers(trainer.model, float32=sampled)
    if s.lora_merge_aware == "bf16":
        train_as_merged_bf16(trainer.model)


def build(job: Build) -> Any:
    """TRL's trainer for ``job``'s recipe."""
    from actuator.adapters.trl import vllm_shared
    from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

    recipe = job.recipe
    s = recipe.trainer_settings
    _shared_args(job)
    try:
        base = _KINDS[recipe.transform.kind](job)
        config = _config_class(recipe)(**job.args)
        if s.route_flagged is not None:
            from actuator.adapters.trl.graft import route

            told = (recipe, job.model, job.tokenizer, job.rows, config)
            base, job.rows, job.given["routing"] = route(*told)
        else:
            _wear_adapter(job)
        served = _samples_answers(recipe) and is_colocated_vllm(s.use_vllm, s.vllm_mode)
        if s.engine != "unsloth" and (served or job.args.get("model_init_kwargs")):
            named = str(pinned_snapshot(recipe.model, HF_WEIGHTS))  # TRL loads it by this name
            job.model.config.name_or_path = job.model.name_or_path = named
        cls = wrap_trainer_cls(job, base)
        if job.dev is not None:
            job.given["eval_dataset"] = job.dev
        handle = vllm_shared.get_shared_vllm_handle(job.model)
        with vllm_shared.intercept_shared_vllm_generation(handle):
            trainer = cls(
                model=job.model,
                args=config,
                train_dataset=job.rows,
                processing_class=job.tokenizer,
                **job.given,
            )
        _finish(job, trainer)
    except BaseException:
        if job.env is not None and hasattr(job.env, "close"):
            job.env.close()
        raise
    if job.env is not None and hasattr(job.env, "close"):
        weakref.finalize(trainer, job.env.close)
    return trainer
