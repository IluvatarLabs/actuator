"""What a training run cannot do, where it takes a number, a file or a judge to see it."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from actuator import engine
from actuator.doors.adapters import merge_problems, read_adapters
from actuator.recipes.compat import files
from actuator.recipes.compat.choices import CHOICES
from actuator.recipes.compat.step import Step, by_judge, reward_names
from actuator.recipes.contracts import CompatFinding, fix, refuse, warn
from actuator.recipes.optimizers import resolve_effective_shared_lora_config
from actuator.recipes.schema import (
    ASYNC_LOSSES,
    DPO_LOSSES,
    FAST_PATH_PARTS,
    MANAGED_ENV_PREFIXES,
    OPENENV,
    TRL_GRPO_LOSSES,
    moves_base,
    vllm_lora_rank,
)

_HINTS = {"hint", "reference", "demonstration", "solution", "answer", "completion", "messages"}
_THINKS = re.compile(r"[-_]thinking|thinking-|deepseek-r1|[/-]qwq|qwq-", re.IGNORECASE)


# A setting that does nothing without another: those of the first part, and what one of them needs.
_ALONE = {
    "training.graft_branch_width, training.graft_anchor_weight, training.graft_anchor_dataset": (
        "training.route_flagged"
    ),
    "training.device": "training.dtype",
    "training.dtype": "training.device",
    "training.early_stopping_patience": "training.select_best",
    "training.save_total_limit": "training.save_steps",
    "training.vllm_mode": "training.use_vllm",
    "training.sequential_judge_model": "training.vllm_mode: sequential",
    "training.sequential_judge_reasoning_effort": "training.sequential_judge_model",
    "training.stop_after_round": "training.vllm_mode: sequential, training.offload_layers",
    "training.microbatch_tokens, training.vllm_sync: adapter": "training.vllm_mode: async",
    "training.qat_warmup_steps": "training.qat_scheme",
    "training.actgra_rank, training.actgra_remainder_bits": "training.optim: actgra",
    "engine_args.actgra_refresh, engine_args.actgra_min_sketch_tokens": "training.optim: actgra",
    "engine_args": "training.engine: actuator, training.engine: unsloth",
    "lora_args": "lora",
    "quantization: affine4, quantization: affine8": "training.engine: mlx",
    "eval.criteria": "eval.judge",
    "eval.integrity_audit": "eval.mode: fast, eval.mode: strict",
    "control.preserve.safety_dataset": "control.preserve.safety_anchor",
    "pre_flight.check_env": "transform.environment, transform.reward",
    "pre_flight.filter_pass_rate": "transform.dataset",
    "transform.allow_init_adapter_mismatch": "transform.init_adapter_path",
    "transform.teacher_model_kind: init_adapter": "transform.init_adapter_path",
    "transform.teacher_weight": "transform.teacher_model",
    "transform.task_ids, transform.harness_patch_dir": "transform.environment, transform.harness",
    "transform.guard, transform.efficiency_weight, transform.token_weight_mode, "
    "transform.execution_mode, transform.vllm_sleep_level, transform.vllm_lora_name, "
    "transform.max_concurrent_containers, transform.sandbox, transform.guard_plugins, "
    "transform.allow_task_env, transform.agent_timeout_sec, transform.agent_step_limit": (
        "transform.harness"
    ),
}
_NOT_DPO_LOSSES = {
    "aot_pair": "TRL calls it `aot`: write that.",
    "wpo": "TRL has it as a weighting: set `trainer_args.use_weighting: true` beside `sigmoid`.",
}


def _set(run: Step, setting: str, asks: Callable[[str], Any]) -> bool:
    """Whether a setting is on, or has the value named behind it."""
    path, _, value = setting.partition(": ")
    held = asks(path)
    return str(held).lower() == value if value else held not in (None, False, 0, "none", (), {}, "")


def alone(run: Step) -> Iterator[CompatFinding]:
    """A setting that needs another one, which this recipe does not have."""
    for given, needed in _ALONE.items():
        wants = needed.split(", ")
        if any(_set(run, one, run.value) for one in wants):
            continue
        for setting in given.split(", "):
            if _set(run, setting, run.stated):
                ways = "` or `".join(wants)
                path = setting.partition(":")[0]
                yield refuse(
                    "setting_needs_another",
                    f"`{setting}` needs `{ways}`.",
                    f"Set `{ways}`, or remove `{path}`.",
                    gives_way={path: f"it needs `{ways}`"},
                )


def _plays(t: Any) -> bool:
    return bool(t.external_agent or (t.environment or "").startswith(MANAGED_ENV_PREFIXES))


def lacks_rows(t: Any) -> bool:
    """Whether a recipe that names nothing to learn from needs it."""
    answers = t.cartridge and t.cartridge.of_answers and t.cartridge.teacher_completions_path
    return not (t.dataset or _plays(t) or answers or t.kind in ("circuit_breaker", "abliterate"))


def missing(run: Step) -> Iterator[CompatFinding]:
    """What a method cannot do without."""
    t = run.t
    method = run.method
    teachers = t.teacher_model or t.teacher_models
    data = {"choose": "data"}
    reward = {"choose": "reward"}
    for lacks, setting, code, how, *buttons in (
        (
            lacks_rows(t),
            "transform.dataset",
            "dataset_needed",
            "Set it in the recipe, or give `--data`.",
            data,
        ),
        (
            method == "grpo" and not (t.reward or _plays(t)),
            "transform.reward",
            "reward_needed",
            "Name what scores the answers, as `env:math-verify` or FILE.py:FUNCTION, or an "
            "environment that does. To learn from examples instead, write answers to your prompts "
            "with `actuator data generate`.",
            reward,
        ),
        (
            (method == "distill" and not teachers)
            or (method == "mopd" and not (teachers or t.teacher_server_urls)),
            "transform.teacher_model",
            "teacher_needed",
            "Name the model to learn from; `self` is the model itself.",
        ),
        (
            method == "grpo" and t.teacher_model and not t.teacher_weight,
            "transform.teacher_weight",
            "teacher_weight_needed",
            "Say how much the teacher counts beside the reward, such as 0.1.",
        ),
    ):
        if lacks:
            yield refuse(code, f"`transform.kind: {method}` needs `{setting}`.", how, *buttons)


def losses(run: Step) -> Iterator[CompatFinding]:
    """The losses that each method and each way of running it has."""
    said = run.s.loss_type
    if run.method == "dpo" and said:
        for name in said if isinstance(said, tuple) else (said,):
            if name not in DPO_LOSSES:
                how = _NOT_DPO_LOSSES.get(name, f"Set one of {', '.join(DPO_LOSSES)}.")
                yield refuse(
                    "loss_unknown", f"`training.loss_type`: DPO has no loss {name!r}.", how
                )
    streams = run.is_gguf and run.offloads and not run.s.use_vllm
    late = run.harnesses or streams or run.s.vllm_mode in ("async", "sequential")
    plain = str(said).lower() in TRL_GRPO_LOSSES
    if run.method == "grpo" and said and not late and not plain:
        how = f"Set one of {', '.join(TRL_GRPO_LOSSES)}."
        yield refuse("loss_unknown", f"`training.loss_type`: GRPO has no loss {said!r}.", how)
    if run.method == "grpo" and said and late and str(said).lower() not in ASYNC_LOSSES:
        yield refuse(
            "loss_unknown",
            f"`training.loss_type: {said}` cannot learn from answers that are older than the "
            "weights, as an agent program, `training.vllm_mode: async` and `sequential` give them.",
            f"Set one of {', '.join(ASYNC_LOSSES)}"
            + (", or `training.vllm_mode: colocate`." if plain else "."),
        )


def values(run: Step) -> Iterator[CompatFinding]:
    """Numbers and names that are right for another method, engine or server."""
    s = run.s
    lora = run.recipe.lora
    heat = run.value("transform.temperature")
    copies = run.t.cartridge and run.t.cartridge.of_answers
    if run.method == "kto" and s.per_device_train_batch_size < 2:
        said = "KTO compares the answers of a batch, so `training.per_device_train_batch_size` 1 "
        yield refuse("batch_too_small", f"{said}gives it nothing.", "Set 2 or more.")
    if heat == 0 and not copies:
        said = "`transform.temperature: 0` leaves one answer, and nothing to learn from others."
        yield refuse("temperature_zero", said, "Set a value above 0, such as 1.0.")
    if s.vllm_sync == "adapter" and lora and vllm_lora_rank(lora.r) is None:
        said = f"vLLM serves adapters up to rank 512, and `lora.r` is {lora.r}."
        yield refuse("rank_too_large", said, "Lower `lora.r`, or remove `training.vllm_sync`.")
    sa = s.sparse_attention
    if sa and sa.method == "quest":
        fix = "Use `block_topk` or `sliding_sink` to train, or pass `quest` to `eval`/`chat`."
        yield refuse("sparse_attention_inference_only", "`quest` is inference-only.", fix)
    if sa and sa.method == "duo_heads" and not sa.profile_path:
        fix = "Run `calibrate_sparse_attention` first and set `profile_path`."
        yield refuse("duo_heads_requires_profile", "`duo_heads` needs `profile_path`.", fix)
    if sa and (
        run.method in ("grpo", "sdpo", "self_distill", "mopd", "dapo", "gkd")
        or (run.method == "distill" and s.distill_on_policy)
    ):
        msg = "Left-padded rollout batches corrupt sparse block routing."
        yield refuse("sparse_attention_with_rollout_sampling", msg, "Use `sft`, `dpo`, or `kto`.")
    later = () if run.asked is None else run.asked.steps[len(run.before) + 1 :]
    if sa and (
        bool({"gguf", "lora-gguf"} & set(run.recipe.formats))
        or any(st.kind in ("quantize", "quantize_gguf") for st in later)
    ):
        msg = "Weights export to GGUF, but stock llama.cpp/Ollama serves dense."
        yield warn("sparse_attention_with_gguf_export", msg, "Serve via Actuator for sparse.")
    if run.recipe.eval.kv_cache and (sa or run.recipe.eval.sparse_attention):
        msg = "`eval.sparse_attention` clashes with `eval.kv_cache`."
        yield refuse("sparse_attention_with_kv_cache", msg, "Keep one of the two.")
    if run.recipe.model_args.get("attn_implementation"):
        ours = run.has_part("fast_attention")
        taken = (
            "training.sparse_attention" if sa else ("engine_args.fast_attention" if ours else "")
        )
        if taken or (s.padding_free and run.engine != "actuator"):
            taken = taken or "training.padding_free"
            said = f"`model_args.attn_implementation` is set by `{taken}`."
            yield refuse("option_owned", said, f"Set `{taken}: false`, or remove it.")
    if run.engine == "actuator":
        for name, value in run.recipe.engine_args.items():
            if not _engine_takes(name, value):
                yield refuse(
                    "option_not_read",
                    f"Actuator's engine has no `engine_args.{name}: {value}`.",
                    f"It has {', '.join(FAST_PATH_PARTS)} (true or false), "
                    "`checkpoint_skip_layers` (`auto`, `max` or a number), `qsa_attn_q_chunk` "
                    "(`auto`, false or a number), `actgra_refresh` and `actgra_min_sketch_tokens`.",
                )
    scored = run.recipe.probe_scores
    unknown = set((scored and scored.items) or ()) - set(run.recipe.probes)
    if unknown:
        said = f"`probe_scores.items` names {sorted(unknown)}, which `eval.checks` does not have."
        yield refuse("probe_unknown", said, "Name it in `eval.checks` too.")


def _engine_takes(name: str, value: Any) -> bool:
    """Whether Actuator's engine has an option of this name that takes this value."""
    whole = isinstance(value, int) and not isinstance(value, bool)
    word = value.strip().lower() if isinstance(value, str) else None
    if name in FAST_PATH_PARTS:
        return isinstance(value, bool)
    if name == "checkpoint_skip_layers":
        return isinstance(value, bool) or word in ("auto", "max") or (whole and value >= 0)
    if name == "qsa_attn_q_chunk":
        return value is None or value is False or word == "auto" or (whole and value >= 0)
    return name in ("actgra_refresh", "actgra_min_sketch_tokens") and whole and value >= 1


def _daring(run: Step, code: str, said: str, remedy: str, button: Any) -> Iterator[CompatFinding]:
    """What tends to ruin a run, unless ``pre_flight.allow_high_lr`` says to try it anyway."""
    pre_flight = run.recipe.pre_flight
    if pre_flight and pre_flight.allow_high_lr:
        yield warn(code, said, f"`pre_flight.allow_high_lr` lets it run. To be safe: {remedy}")
        return
    anyway = fix("Run it anyway", allow_high_lr=True)
    way = "or set `pre_flight.allow_high_lr: true` to try it anyway."
    yield refuse(code, said, f"{remedy.rstrip('.')}, {way}", button, anyway)


def small_epsilon(run: Step) -> Iterator[CompatFinding]:
    epsilon = run.args.get("adam_epsilon")
    if epsilon is not None and float(epsilon) < 1e-10 and re.search("[48]bit", run.s.optim or ""):
        yield from _daring(
            run,
            "adam_lowbit_tiny_epsilon",
            f"With `training.optim: {run.s.optim}`, `trainer_args.adam_epsilon: {epsilon}` is so "
            "small that the first updates can blow up.",
            "Remove `trainer_args.adam_epsilon`, or set `training.optim: adamw_torch`.",
            fix("Use the 32-bit optimizer", optim="adamw_torch"),
        )


def high_rate(run: Step) -> Iterator[CompatFinding]:
    """4-bit reinforcement learning on few answers a step collapses at a high rate."""
    s = run.s
    rate = run.s.learning_rate
    answers = (
        (s.per_device_train_batch_size or 4)
        * (s.gradient_accumulation_steps or 2)
        * max(run.gpus, 1)
    )
    if run.method != "grpo" or run.recipe.quantization != "nf4" or not rate or answers > 32:
        return
    lora = run.recipe.lora
    scale = lora.alpha / lora.r if lora else 1.0
    if rate * scale < 5e-5 - 1e-12:
        return
    safe = 1e-5 if 1e-5 * scale < 5e-5 else float(f"{5e-5 / scale / 2:.0e}")
    said = f"{safe:.10f}".rstrip("0")
    yield from _daring(
        run,
        "qlora_grpo_high_effective_lr",
        f"`training.learning_rate: {rate:g}` is too high for 4-bit reinforcement learning on "
        f"{answers} answers a step: such runs tend to collapse.",
        f"Set `training.learning_rate: {said}`.",
        fix(f"Use {said}", learning_rate=safe),
    )


def unserved(run: Step) -> list[str]:
    """Why vLLM could not use the adapter on the weights being trained."""
    return resolve_effective_shared_lora_config(
        run.recipe.lora,
        lora_args=run.recipe.lora_args,
        init_adapter_path=run.t.init_adapter_path,
        uni_mopd_adapters=run.t.uni_mopd_init_adapters,
        lora_merge_aware=run.s.lora_merge_aware,
        uni_mopd_merge_method=run.t.uni_mopd_merge_method,
        uni_mopd_target_rank=run.t.uni_mopd_target_rank,
    )[1]


def shared_adapter(run: Step) -> Iterator[CompatFinding]:
    """vLLM reads the weights being trained, so it must be able to load the adapter as it is."""
    for why in unserved(run) if run.s.vllm_weight_sharing == "shared" else ():
        yield refuse(
            "vllm_weight_sharing_shared_incompatible",
            f"vLLM cannot use this adapter on the weights being trained: {why}.",
            "Set `training.vllm_weight_sharing: sleep`.",
            fix("Let vLLM keep its own copy", vllm_weight_sharing="sleep"),
        )


def earlier_adapter(run: Step) -> Iterator[CompatFinding]:
    """Training goes on with the shape an adapter has."""
    named = run.t.init_adapter_path
    maker = next((s for s in run.before if s.id == named and s.trains and s.recipe.lora), None)
    lora = run.recipe.lora
    if maker is None or lora is None or run.t.allow_init_adapter_mismatch:
        return
    had, has = ((one.r, one.alpha) for one in (maker.recipe.lora, lora))
    if had != has:
        yield refuse(
            "init_adapter_envelope_mismatch",
            f"{run.named} goes on from the adapter of step `{named}`, which has rank {had[0]} and "
            f"alpha {had[1]:g}, not {has[0]} and {has[1]:g}.",
            f"Set `lora: {{r: {had[0]}, alpha: {had[1]:g}}}` on it.",
            fix("Use the shape of that adapter", lora_r=had[0]),
        )


def environment(run: Step) -> Iterator[CompatFinding]:
    from actuator.runtime.docker import docker_status

    named = str(run.t.environment or "")
    if named.lower().startswith(f"{OPENENV}docker") and not docker_status(timeout=5.0).ok:
        yield refuse(
            "openenv_docker_unavailable",
            f"`{named}` runs in Docker, and Docker does not answer on this computer.",
            "Start Docker, or name the environment's address on a server.",
        )


def installed(run: Step) -> Iterator[CompatFinding]:
    """What a run reports to, or Actuator would choose for this computer, needs its package here.

    Four bits do not give way, since without them the model may not fit.
    """
    s = run.s
    four_bit = run.recipe.quantization == "nf4" or CHOICES["small_optimizer"].made(run)
    lacks = {}
    if run.asked.looks_up and run.engine != "mlx":
        for name in s.report_to:
            lacks[f"training.report_to: {name}"] = engine.tracker_unavailable(name, run.engine)
    chooses = run.asked.chooses and run.on == "cuda"
    if chooses and s.use_vllm:
        lacks["training.use_vllm"] = engine.vllm_unavailable(run.engine)
    if chooses and (s.use_liger_kernel or s.padding_free or four_bit):
        about = {"model": run.model_name, "engine": run.engine, "gguf_file": run.recipe.gguf_file}
        if run.recipe.model_args.get("trust_remote_code"):
            about["trust_remote_code"] = True
        for path, part, wanted in (
            ("training.use_liger_kernel", "liger", s.use_liger_kernel),
            ("training.padding_free", "padding_free", s.padding_free),
            ("quantization", "bitsandbytes", four_bit),
        ):
            lacks[path] = wanted and engine.lever_unavailable(part, **about)
    for path, why in lacks.items():
        if why:
            gives_way = {} if path == "quantization" else {path: why}
            said = f"`{path}` cannot be used on this computer: {why.rstrip('.')}."
            yield refuse(
                "package_missing", said, "Install it, or leave it out.", gives_way=gives_way
            )


# Judges


def veto_requested(transform: Any) -> bool:
    """Whether a judge may only take points away in this recipe."""
    combinator = transform.reward_combinator or {}
    stated = transform.rubric_mode or combinator.get("rubric_mode")
    if stated:
        return str(stated).lower() == "veto"
    gated = combinator.get("mode") in (None, "gate") or combinator.get("veto_rubric")
    return bool(combinator and gated)


def veto(run: Step) -> Iterator[CompatFinding]:
    if not veto_requested(run.t):
        return
    combined = run.t.reward_combinator or {}
    named = [*reward_names(run.t.reward), *reward_names(combined.get("primary"))]
    points = fix("Let the judge give points", rubric_mode="score")
    if not run.t.environment and all(map(by_judge, named)):
        yield refuse(
            "veto_rubric_requires_deterministic_verifier",
            "With `transform.rubric_mode: veto` the judge only takes points away, and nothing here "
            "gives any.",
            "Add a reward that scores by rule, or set `transform.rubric_mode: score`.",
            {"choose": "reward"},
            points,
        )
    entries = [e for key in ("stages", "rewards") for e in combined.get(key) or ()]
    entries = [entry for entry in entries if isinstance(entry, Mapping)]
    adds = (e.get("rubric") or by_judge(str(e.get("reward") or run.t.reward)) for e in entries)
    if combined.get("mode") in ("sequential", "weighted_sum") and any(adds):
        yield refuse(
            "veto_rubric_combinator_adds_reward",
            f"`transform.reward_combinator` with `mode: {combined['mode']}` adds the judge's score "
            "to the reward, and `rubric_mode: veto` lets it only take points away.",
            "Set `mode: gate` with `veto_rubric`, or `transform.rubric_mode: score`.",
            points,
        )


# Teachers and rows


def filtered_rows(run: Step) -> Iterator[CompatFinding]:
    """Rows picked by pass rate suit the model and the settings they were picked with."""
    record = files.filtered_by(run.t.dataset)
    picked = {
        "model": record.get("model_id") or record.get("model"),
        "max_length": record.get("max_length", record.get("max_new_tokens")),
        "enable_thinking": record.get("enable_thinking"),
    }
    trained = {"model": run.model_name, "max_length": run.s.max_length}
    trained["enable_thinking"] = run.s.enable_thinking
    differ = [
        f"`{key}: {was}` then and `{trained[key]}` now"
        for key, was in picked.items()
        if None not in (was, trained[key]) and was != trained[key]
    ]
    if differ:
        said = f"These examples were picked for other settings: {', '.join(differ)}."
        again = "Pick them again with `actuator data filter`."
        yield warn("filter_metadata_mismatch", said, again)


def own_teacher(run: Step) -> Iterator[CompatFinding]:
    """A model that learns from itself, with a hint or with a reward."""
    named = {str(name).lower() for name in files.first_row(run.t.dataset)}
    if run.method == "self_distill" and named and not (run.t.skald_enabled or named & _HINTS):
        yield refuse(
            "self_distill_missing_hint_column",
            f"Learning from hints needs one in each example, and `{run.t.dataset}` has only "
            f"{', '.join(sorted(named))}.",
            "Name the column that holds it, as in `--columns solution=hint`, or choose other data.",
            {"choose": "data"},
        )
    if run.method != "sdpo":
        return
    args = run.args
    mode = run.distillation_mode
    feedback = args.get("include_environment_feedback") or run.t.skald_enabled
    share = args.get("distillation_weight")
    if not (run.t.reward or run.t.environment):
        if not feedback:
            yield refuse(
                "sdpo_requires_reward_or_feedback",
                "`sdpo` needs something that tells good answers from bad ones.",
                "Set `transform.reward`, such as `env:math-verify`.",
                {"choose": "reward"},
            )
        elif share not in (None, 1):
            yield refuse(
                "sdpo_feedback_only_requires_pure_distillation",
                f"`trainer_args.distillation_weight: {share}` leaves a part of the loss to a "
                "reward, and this run has none.",
                "Set `trainer_args.distillation_weight: 1.0`, or add a `transform.reward`.",
            )
    if mode == "topk_logits" and not args.get("distillation_topk"):
        yield refuse(
            "sdpo_topk_requires_distillation_topk",
            "`trainer_args.distillation_mode: topk_logits` compares the top tokens, and nothing "
            "says how many.",
            "Set `trainer_args.distillation_topk: 100`.",
        )
    served = {
        "trainer_args.distillation_weight": (share or 1, (1,)),
        "transform.teacher_model_kind": (run.t.teacher_model_kind or "ema", ("live",)),
        "trainer_args.distillation_mode": (mode, ("sampled_token", "topk_logits")),
        "training.use_vllm": (run.s.use_vllm, (True,)),
        "training.vllm_mode": (run.s.vllm_mode, ("server",)),
    }
    wrong = {key: fits[0] for key, (value, fits) in served.items() if value not in fits}
    if args.get("use_teacher_server") and wrong:
        needs = ", ".join(f"`{key}: {str(value).lower()}`" for key, value in wrong.items())
        yield refuse(
            "sdpo_teacher_server_constraints",
            f"`trainer_args.use_teacher_server` works with {needs} only.",
            f"Set {needs}, or remove `trainer_args.use_teacher_server`.",
        )


def teachers(run: Step) -> Iterator[CompatFinding]:
    own = run.method in ("self_distill", "sdpo")
    learns = run.method == "mopd" or (run.method == "distill" and run.s.distill_on_policy)
    if (own or learns) and _THINKS.search(run.model_name):
        yield warn(
            "on_policy_distill_thinking_advisory",
            "A model that thinks before it answers can learn here to think less and less, until "
            "its answers break.",
            "Watch the length of its reasoning on examples it has not seen, and lower "
            "`training.learning_rate` if it shrinks.",
        )
    scored = run.args.get("teacher_top_k", 8)
    if run.method == "mopd" and run.s.beta == 1 and scored > 1:
        yield warn(
            "mopd_beta_support_advisory",
            f"`training.beta: 1` looks at the token that was written only, not at the {scored} "
            "that the teacher scores.",
            "Set `training.beta: 0`.",
            fix("Use all scored tokens", beta=0.0),
        )
    if learns and run.t.uni_mopd_init_adapters:
        yield from _merged_start(run)


def _merged_start(run: Step) -> Iterator[CompatFinding]:
    """The specialist adapters a student starts from must fit each other, and the student."""
    from actuator.recipes.pipeline.types import started_from

    named = run.t.uni_mopd_init_adapters
    problems = [f"`{name}` is not on this computer" for name in named if not files.on_disk(name)]
    found, unread = read_adapters(filter(files.on_disk, named))
    if not (problems or unread):
        how = {"method": run.t.uni_mopd_merge_method, "svd_rank": run.t.uni_mopd_target_rank}
        merged = merge_problems(found, kind="lora_soup", **how)
        problems = [problem.message for problem in merged if problem.is_blocking]
        bases = {one.path: started_from(one.path)["model"] or "" for one in found}
        problems += [
            f"{path} was trained on `{base}`, not on `{run.model_name}`"
            for path, base in bases.items()
            if base and not _same_model(base, run.model_name)
        ]
    for why in (*problems, *unread):
        yield refuse(
            "uni_mopd_adapter_compat",
            f"The student cannot start from these adapters: {why.rstrip('.')}.",
            "Name two or more adapters of the student's own base model in "
            "`transform.uni_mopd_init_adapters`.",
        )


def _same_model(one: str, other: str) -> bool:
    from actuator.recipes.pipeline.types import is_pinned, model_identity

    name, pin = model_identity(one)
    asked, revision = model_identity(other)
    # A branch and a commit may be the same.
    known = pin and revision and is_pinned(f"{name}@{pin}") == is_pinned(f"{name}@{revision}")
    return name == asked and not (known and pin != revision)


# What it is trained for


def exported_as(run: Step) -> Iterator[CompatFinding]:
    from actuator.adapters.mlx import _explicit_adapter_export_mode
    from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

    wanted = [*run.recipe.formats, str(run.asked.export_mode or "")]
    after = [s for s in run.asked.steps[len(run.before) + 1 :] if s.start is run.asked.start]
    wanted += [s.kind[9:] for s in after if s.kind.startswith("quantize_")]
    if run.method == "cartridge" and any(map(unsupported_cartridge_export_targets, wanted)):
        yield refuse(
            "cartridge_unsupported_target",
            "A soft prompt is numbers put before the words, which GGUF, vLLM, MLX and Ollama "
            "cannot take.",
            "Set `export.format: bundle` and load it with `actuator.load_cartridge`.",
            fix("Save it as a bundle", export_format="bundle"),
        )
    mode = _explicit_adapter_export_mode(run.recipe)
    if run.engine == "mlx" and run.model.artifact_kind == "mlx" and mode:
        yield refuse(
            "prequantized_mlx_adapter_incompatible",
            "An adapter trained on a model that MLX has quantized fits only that model.",
            "Set `export.format: merged`, or train the 16-bit model.",
            fix("Export the whole model", export="merged"),
            gives_way={"export.format": "the model is quantized for MLX, so the run merges it"},
        )


def safety_audit_base(run: Step) -> Iterator[CompatFinding]:
    """Fast-mode paired safety audit disables the adapter after training to recover the base."""
    ev = run.recipe.eval
    asks = ev.safety_audit or "safety" in run.recipe.canary_suites
    if not (asks and ev.mode == "fast"):
        return
    init = next(
        (
            one.get("init_lora_weights")
            for one in run.adapters
            if moves_base(one.get("init_lora_weights"))
        ),
        None,
    )
    if run.recipe.lora is None and not run.s.route_flagged:
        why = "full fine-tuning (`lora: null`) modifies the base weights in place"
    elif run.recipe.rewrites_base or init is not None:
        shown = init or run.recipe.lora_args.get("init_lora_weights")
        why = f"`lora_args.init_lora_weights: {shown}` modifies the base weights at initialization"
    elif any(one.get("bias") in ("all", "lora_only") for one in run.adapters):
        why = "`lora_args.bias` trains base-model bias weights in place"
    else:
        return
    buttons = (
        (fix("Turn off in-training safety audit", safety_audit=False),) if ev.safety_audit else ()
    )
    yield refuse(
        "safety_audit_requires_toggleable_adapter",
        f"Paired safety audit in `eval.mode: fast` needs an adapter that can be switched off, "
        f"and {why}.",
        "Train with plain LoRA, or remove `eval.safety_audit` / `safety` from `eval.canary` and "
        "run `actuator eval RUN --against BASE --eval safety` (or an `eval_safety` step) after "
        "training.",
        *buttons,
    )


RULES = (
    installed,
    missing,
    alone,
    losses,
    values,
    safety_audit_base,
    small_epsilon,
    high_rate,
    shared_adapter,
    earlier_adapter,
    environment,
    veto,
    filtered_rows,
    own_teacher,
    teachers,
    exported_as,
)
