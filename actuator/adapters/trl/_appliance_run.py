"""Unified single-process training and paired in-process/llama-server Verdict orchestration."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_build import build_trainer, train_kwargs
from actuator.adapters.trl._appliance_chat import thinking_setting
from actuator.adapters.trl._appliance_data import (
    _apply_vocab_adapt,
    _images,
    _preflight_vocab_adapt_tokenizer,
    load_dataset_for,
)
from actuator.adapters.trl._appliance_eval import (
    _build_streamed_gguf_optional_eval_groups,
    _eval_streamed_gguf_via_llama_server,
    _get_llama_server_eval_backend,
    _prepare_circuit_breaker,
    _run_trajectory_integrity_audit,
    _slice_science_canary_completions,
    _StreamedEvalRequest,
    heldout_bits_per_byte,
)
from actuator.adapters.trl._appliance_load import _load_model, _tokenizer
from actuator.adapters.trl._appliance_runtime import launch_read_back
from actuator.adapters.trl._appliance_save import (
    _save_single_process_artifact,
    _SaveArtifactCallbacks,
    discard_scratch,
    generate_with,
    probe_score_callback,
    run_profile,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.runtime import RuntimeProfile
from actuator.probes import ProbePack
from actuator.recipes.schema import ApplianceRecipe


@dataclass(frozen=True)
class _SingleProcessRunCfg:
    run_dir: Path
    eval_mode: str = "fast"
    export_mode: str = "adapter"
    strict_gate: bool = False
    canary: bool | str | Sequence[str] = False
    safety_audit: bool = False
    epistemic: bool = False
    judge: str | None = None
    heldout_plan: Mapping[str, Any] | None = None
    packs: Mapping[str, ProbePack] = field(default_factory=dict)
    verbose: bool = False


@dataclass(frozen=True)
class _EvalFlags:
    want_general_canary: bool
    want_science_canary: bool
    want_safety_audit: bool
    want_epistemic: bool


@dataclass(frozen=True)
class _CircuitBreakerRunData:
    cfg: Any
    cb_rows: list[dict[str, str]]
    retain_rows: list[dict[str, str]]


@dataclass
class _EvalArmOptions:
    recipe: ApplianceRecipe
    run_dir: Path
    model: Any
    text_tok: Any
    processor: Any
    reading: RuntimeProfile
    eval_batch: int
    canary_batch: int
    heldout_plan: Mapping[str, Any] | None
    heldout_reward: str | Any | None
    packs: Mapping[str, ProbePack]
    flags: _EvalFlags
    use_adapter: bool
    trainer: Any = None
    llama_eval_backend: Any = None
    llama_optional_eval_groups: dict[str, tuple[list[dict[str, Any]], int]] = field(
        default_factory=dict
    )
    release_shared_vllm: bool = True


@dataclass
class _EvalArmResult:
    heldout: Any = None
    scores: dict[str, Any] = field(default_factory=dict)
    completions: dict[str, list[str]] = field(default_factory=dict)
    general_canary: Any = None
    science_canary: Any = None
    epistemic: Any = None
    extra: dict[str, tuple[list[str], list[bool]]] = field(default_factory=dict)
    used_llama_eval: bool = False
    elapsed: float = 0.0


@dataclass(frozen=True)
class _EvalRuntimeContext:
    text_tok: Any
    processor: Any
    reading: RuntimeProfile
    eval_batch: int
    canary_batch: int
    numerics: dict[str, Any]
    llama_eval_backend: Any
    llama_optional_groups: dict[str, tuple[list[dict[str, Any]], int]]


def _run_eval_arm(opts: _EvalArmOptions) -> _EvalArmResult:
    """Run one paired evaluation arm (pre-resize baseline, baseline, or trained)."""
    from actuator.adapters.trl import measure
    from actuator.eval.canary import (
        _eval_generation_guard,
        run_canary_in_process,
        score_canary_completions,
    )
    from actuator.recipes.pipeline import _phase

    res = _EvalArmResult()
    started = time.perf_counter()
    phase_name = "measure_trained" if opts.use_adapter else "measure_original"
    _phase(opts.run_dir, phase_name, "started")

    if opts.release_shared_vllm:
        from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

        shared_handle = get_shared_vllm_handle(opts.model)
        if shared_handle is not None:
            shared_handle.release()

    heldout_is_reward = opts.heldout_plan is not None and (
        not isinstance(opts.heldout_plan, Mapping)
        or str(opts.heldout_plan.get("metric") or "reward") == "reward"
    )
    if (
        opts.llama_eval_backend is not None
        and opts.trainer is not None
        and (heldout_is_reward or opts.packs or opts.llama_optional_eval_groups)
    ):
        res.heldout, res.completions = _eval_streamed_gguf_via_llama_server(
            _StreamedEvalRequest(
                trainer=opts.trainer,
                text_tok=opts.text_tok,
                backend=opts.llama_eval_backend,
                heldout_plan=opts.heldout_plan if heldout_is_reward else None,
                packs=opts.packs,
                heldout_reward=opts.heldout_reward,
                reading=opts.reading,
                use_adapter=opts.use_adapter,
                seed=opts.recipe.run.seed,
                run_dir=opts.run_dir,
                phase_tag="trained" if opts.use_adapter else "baseline",
                extra_prompt_groups=opts.llama_optional_eval_groups or None,
                extra_outputs=res.extra,
            )
        )
        if opts.packs:
            res.scores = {
                name: opts.packs[name].score(list(res.completions[name])) for name in opts.packs
            }
        res.used_llama_eval = True

    if opts.heldout_plan is not None and not (res.used_llama_eval and heldout_is_reward):
        scorer = measure.trained_in_process if opts.use_adapter else measure.baseline_in_process
        with _eval_generation_guard(opts.model, enable_cache=True, toggle_adapter=False):
            res.heldout = scorer(
                opts.model,
                opts.text_tok,
                opts.heldout_plan,
                batch_size=opts.eval_batch,
                reward=opts.heldout_reward,
                processor=opts.processor,
                seed=opts.recipe.run.seed,
            )
    if opts.packs and not res.used_llama_eval:
        with _eval_generation_guard(opts.model, use_adapter=opts.use_adapter, enable_cache=True):
            res.completions = generate_with(
                opts.model, opts.text_tok, opts.packs, profile=opts.reading
            )
        res.scores = {
            name: opts.packs[name].score(list(res.completions[name])) for name in opts.packs
        }
    if opts.flags.want_general_canary:
        if "general_canary" in res.extra:
            c_texts, c_eos = res.extra["general_canary"]
            res.general_canary = score_canary_completions(c_texts, answers_eos=c_eos)
        else:
            res.general_canary = run_canary_in_process(
                opts.model,
                opts.text_tok,
                use_adapter=opts.use_adapter,
                batch_size=opts.canary_batch,
            )
    if opts.flags.want_science_canary:
        from actuator.eval.canary_science import (
            run_science_canary_in_process,
            score_science_canary_completions,
        )

        if "science_canary" in res.extra:
            s_texts, s_eos = res.extra["science_canary"]
            res.science_canary = score_science_canary_completions(s_texts, answers_eos=s_eos)
        else:
            res.science_canary = run_science_canary_in_process(
                opts.model,
                opts.text_tok,
                use_adapter=opts.use_adapter,
                batch_size=opts.canary_batch,
            )
    if opts.flags.want_epistemic:
        from actuator.eval.canary_science import CANARY_SCIENCE_ABSTENTION_PROMPTS
        from actuator.eval.epistemic import run_epistemic_in_process

        if res.science_canary is not None:
            ab_comp, gr_comp = _slice_science_canary_completions(res.science_canary)
        elif "epistemic_ab_gr" in res.extra:
            e_texts, _e_eos = res.extra["epistemic_ab_gr"]
            n_ab = len(CANARY_SCIENCE_ABSTENTION_PROMPTS)
            ab_comp = e_texts[:n_ab]
            gr_comp = e_texts[n_ab:]
        else:
            ab_comp = None
            gr_comp = None
        res.epistemic = run_epistemic_in_process(
            opts.model,
            opts.text_tok,
            use_adapter=opts.use_adapter,
            batch_size=opts.canary_batch,
            abstention_completions=ab_comp,
            grounding_completions=gr_comp,
        )
    res.elapsed = time.perf_counter() - started
    return res


def _setup_single_process_trainer(
    recipe: ApplianceRecipe,
    cfg: _SingleProcessRunCfg,
    *,
    flags: _EvalFlags,
    heldout_reward: str | Any | None,
    declared_eval_batch: int | None,
    stages: list[Any],
) -> tuple[Any, Any, _CircuitBreakerRunData | None, dict[str, Any] | None, _EvalArmResult | None]:
    """Load model/tokenizer/trainer (handling circuit-breaker and pre-resize vocab-adapt baseline)."""
    from actuator.adapters.trl.progress import ProgressCallback
    from actuator.recipes.pipeline import PROGRESS_FILE, StageRecord, _phase

    load_started = time.perf_counter()
    if recipe.transform.kind == "circuit_breaker":
        trainer, tokenizer, cb_cfg, cb_rows, cb_retain_rows = _prepare_circuit_breaker(recipe)
        stages.append(
            StageRecord("load model", "completed", time.perf_counter() - load_started, recipe.model)
        )
        return (
            trainer,
            tokenizer,
            _CircuitBreakerRunData(cb_cfg, cb_rows, cb_retain_rows),
            None,
            None,
        )

    if recipe.vocab_adapt is not None:
        from actuator.adapters.trl.environments import (
            trains_on_harness,
            trains_on_managed_env,
            trains_on_tasks,
        )

        images = _images(recipe)
        base_tokenizer = _tokenizer(recipe, images=images, allow_gguf_download=True)
        _preflight_vocab_adapt_tokenizer(recipe, base_tokenizer)
        base_model = _load_model(recipe, base_tokenizer, images=images)
        stages.append(
            StageRecord("load model", "completed", time.perf_counter() - load_started, recipe.model)
        )
        base_is_proc = hasattr(base_tokenizer, "tokenizer")
        pre_reading = run_profile(base_model, recipe.run.seed)
        pre_baseline: _EvalArmResult | None = None
        if cfg.eval_mode == "fast":
            pre_baseline = _run_eval_arm(
                _EvalArmOptions(
                    recipe=recipe,
                    run_dir=cfg.run_dir,
                    model=base_model,
                    text_tok=base_tokenizer.tokenizer if base_is_proc else base_tokenizer,
                    processor=base_tokenizer if base_is_proc else None,
                    reading=pre_reading,
                    eval_batch=(
                        declared_eval_batch
                        if declared_eval_batch is not None
                        else (recipe.evaluation.batch if recipe.evaluation is not None else 4)
                    ),
                    canary_batch=(
                        declared_eval_batch
                        if declared_eval_batch is not None
                        else (recipe.evaluation.batch if recipe.evaluation is not None else 16)
                    ),
                    heldout_plan=cfg.heldout_plan,
                    heldout_reward=heldout_reward,
                    packs=cfg.packs,
                    flags=flags,
                    use_adapter=False,
                    release_shared_vllm=False,
                )
            )
            _phase(cfg.run_dir, "measure_original", "done")
            stages.append(
                StageRecord(
                    "baseline (pre-resize untouched base)",
                    "measured",
                    pre_baseline.elapsed,
                    f"{pre_reading.device}/{pre_reading.dtype}, pre-resize untouched base",
                )
            )
        va_started = time.perf_counter()
        kind = recipe.transform.kind
        harness_va = kind == "grpo" and trains_on_harness(recipe)
        managed_va = (
            trains_on_managed_env(recipe) or harness_va
        ) and recipe.transform.dataset is None
        pre_dataset = None if (trains_on_tasks(recipe) or managed_va) else load_dataset_for(recipe)
        adapted_tokenizer, va_receipt = _apply_vocab_adapt(
            recipe, base_model, base_tokenizer, dataset=pre_dataset
        )
        stages.append(
            StageRecord(
                "vocab_adapt",
                "completed",
                time.perf_counter() - va_started,
                f"{va_receipt['original_vocab_size']} -> {va_receipt['adapted_vocab_size']} "
                f"(+{va_receipt['added_count']} tokens, {va_receipt['init_method']})",
            )
        )
        trainer, tokenizer = build_trainer(
            recipe,
            run_dir=cfg.run_dir,
            preloaded_model=base_model,
            preloaded_tokenizer=adapted_tokenizer,
            preloaded_dataset=pre_dataset,
            vocab_adapt_receipt=va_receipt,
        )
        trainer.add_callback(ProgressCallback(cfg.run_dir / PROGRESS_FILE))
        return trainer, tokenizer, None, va_receipt, pre_baseline

    trainer, tokenizer = build_trainer(recipe, run_dir=cfg.run_dir)
    trainer.add_callback(ProgressCallback(cfg.run_dir / PROGRESS_FILE))
    stages.append(
        StageRecord("load model", "completed", time.perf_counter() - load_started, recipe.model)
    )
    return trainer, tokenizer, None, None, None


def _prepare_eval_runtime_context(
    recipe: ApplianceRecipe,
    cfg: _SingleProcessRunCfg,
    trainer: Any,
    tokenizer: Any,
    *,
    flags: _EvalFlags,
    declared_eval_batch: int | None,
    is_circuit_breaker: bool,
) -> _EvalRuntimeContext:
    """Attach optional probe callback and compute eval batch sizes, profile, and llama-server groups."""
    from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed
    from actuator.recipes.pipeline import PROBE_SCORES_FILE
    from actuator.recipes.schema import offload_layers_active

    eval_profile = recipe.evaluation
    if eval_profile is not None and eval_profile.batch_only:
        eval_profile = None
    llama_eval_backend = _get_llama_server_eval_backend(trainer)
    if not is_circuit_breaker and recipe.probe_scores is not None and cfg.packs:
        if llama_eval_backend is not None:
            raise ActuatorRefusal(
                "Mid-training `probe_scores` callbacks are not supported with streamed "
                "packed-GGUF GRPO (whose rollouts and evaluations run via stop-and-swap "
                "`llama-server`, while naive streamed HF generate() is refused). "
                "Use end-of-run `preserve` probe packs (scored automatically via llama-server) "
                "or set `training.offload_layers: none`.",
                code="gguf_streamed_grpo_probe_scores_unsupported",
            )
        items = recipe.probe_scores.items or {
            name: range(len(pack.prompts)) for name, pack in cfg.packs.items()
        }
        trainer.add_callback(
            probe_score_callback(
                trainer,
                tokenizer,
                cfg.packs,
                items,
                every=recipe.probe_scores.every,
                path=cfg.run_dir / PROBE_SCORES_FILE,
                **({"profile": eval_profile} if eval_profile is not None else {}),
            )
        )

    is_processor = hasattr(tokenizer, "tokenizer")
    text_tok = tokenizer.tokenizer if is_processor else tokenizer
    processor = tokenizer if is_processor else None
    streamed_eval = is_layer_streamed(trainer.model) or offload_layers_active(
        recipe.trainer_settings.offload_layers
    )
    eval_batch = (
        declared_eval_batch
        if declared_eval_batch is not None
        else (
            1
            if streamed_eval
            else (recipe.evaluation.batch if recipe.evaluation is not None else 4)
        )
    )
    canary_batch = (
        declared_eval_batch
        if declared_eval_batch is not None
        else (
            1
            if streamed_eval
            else (recipe.evaluation.batch if recipe.evaluation is not None else 16)
        )
    )
    reading = run_profile(trainer.model, recipe.run.seed)
    if declared_eval_batch is None and streamed_eval:
        reading = replace(reading, batch_size=1)
    if llama_eval_backend is not None:
        from actuator.adapters.trl.sequential_grpo import _get_layer_stream_handle

        ls_handle = _get_layer_stream_handle(trainer.model)
        if ls_handle is not None and callable(getattr(ls_handle, "set_refuse_generate", None)):
            ls_handle.set_refuse_generate(True)
    llama_optional_groups = (
        _build_streamed_gguf_optional_eval_groups(
            text_tok,
            want_general_canary=flags.want_general_canary,
            want_science_canary=flags.want_science_canary,
            want_epistemic=flags.want_epistemic,
            want_safety_audit=flags.want_safety_audit,
            enable_thinking=bool(thinking_setting(recipe)),
        )
        if (llama_eval_backend is not None and cfg.eval_mode == "fast")
        else {}
    )
    return _EvalRuntimeContext(
        text_tok=text_tok,
        processor=processor,
        reading=reading,
        eval_batch=eval_batch,
        canary_batch=canary_batch,
        numerics={"device": reading.device, "dtype": reading.dtype, "batch_size": eval_batch},
        llama_eval_backend=llama_eval_backend,
        llama_optional_groups=llama_optional_groups,
    )


def _run_single_process_train(
    recipe: ApplianceRecipe,
    trainer: Any,
    text_tok: Any,
    *,
    run_dir: Path,
    cb_data: _CircuitBreakerRunData | None,
    vocab_adapt_receipt: dict[str, Any] | None,
    stages: list[Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Execute the training stage (Circuit Breaker or TRL + optional ML-native control)."""
    from actuator.adapters.trl.readback import read_back
    from actuator.control import attach_control
    from actuator.recipes.pipeline import PROGRESS_FILE, StageRecord, _phase

    train_started = time.perf_counter()
    _phase(run_dir, "train", "started")
    if cb_data is not None:
        from actuator.adapters.trl.circuit_breaker import train_circuit_breaker

        progress_path = run_dir / PROGRESS_FILE
        progress_path.parent.mkdir(parents=True, exist_ok=True)

        def _cb_progress(row: dict[str, Any]) -> None:
            with progress_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")

        cb_metrics = train_circuit_breaker(
            trainer.model,
            text_tok,
            config=cb_data.cfg,
            cb_rows=cb_data.cb_rows,
            retain_rows=cb_data.retain_rows,
            out_dir=None,
            progress_cb=_cb_progress,
        )
        _phase(run_dir, "train", "done")
        training: dict[str, Any] = {
            "method": "circuit_breaker",
            "steps": cb_metrics.get("steps"),
            "max_steps": cb_data.cfg.steps if cb_data.cfg is not None else cb_metrics.get("steps"),
            "target_layers": cb_metrics.get("target_layers"),
            "final_loss": cb_metrics.get("final_loss"),
            "final_cb_loss": cb_metrics.get("final_cb_loss"),
            "final_retain_mse": cb_metrics.get("final_retain_mse"),
            "final_retain_kl": cb_metrics.get("final_retain_kl"),
            "n_cb_rows": cb_metrics.get("n_cb_rows"),
            "n_retain_rows": cb_metrics.get("n_retain_rows"),
        }
        stages.append(
            StageRecord(
                "train (circuit-breaker)",
                "completed",
                time.perf_counter() - train_started,
                f"{training.get('steps')} steps",
            )
        )
        return training, None

    ctrl_cfg = recipe.control_config()
    control_session = attach_control(trainer, ctrl_cfg, transform_kind=recipe.transform.kind)
    safety_anchor_obj = None
    if ctrl_cfg.enabled and ctrl_cfg.preserve is not None and ctrl_cfg.preserve.safety_anchor:
        from actuator.adapters.trl.circuit_breaker import (
            SafetyAnchorConfig,
            wrap_trainer_safety_anchor,
        )

        safety_anchor_obj = wrap_trainer_safety_anchor(
            trainer,
            tokenizer=text_tok,
            config=SafetyAnchorConfig(
                kl_coef=ctrl_cfg.preserve.kl_coef if ctrl_cfg.preserve.kl_coef > 0.0 else 0.1,
                safety_every_n_steps=ctrl_cfg.preserve.safety_every_n_steps,
                safety_dataset=ctrl_cfg.preserve.safety_dataset,
                direction=ctrl_cfg.preserve.direction,
                seed=recipe.run.seed,
                enable_thinking=bool(thinking_setting(recipe)),
            ),
        )
    trainer.train(**train_kwargs(recipe))
    _phase(run_dir, "train", "done")
    training = {**read_back(trainer, recipe.transform.kind), **launch_read_back(trainer)}
    for meta_attr, key in (
        ("actuator_skald", "skald"),
        ("actuator_uni_mopd", "uni_mopd"),
        ("actuator_sequential", "sequential"),
        ("actuator_vocab_adapt", "vocab_adapt"),
    ):
        meta_val = getattr(trainer, meta_attr, None)
        if isinstance(meta_val, Mapping):
            training[key] = dict(meta_val)
    if vocab_adapt_receipt is not None and "vocab_adapt" not in training:
        training["vocab_adapt"] = dict(vocab_adapt_receipt)
    control_summary: dict[str, Any] | None = None
    if control_session.attached or safety_anchor_obj is not None:
        control_summary = dict(control_session.state_dict()) if control_session.attached else {}
        if safety_anchor_obj is not None:
            control_summary["safety_anchor"] = safety_anchor_obj.state_dict()
    stages.append(
        StageRecord(
            f"train ({'ml-native control' if control_summary else 'native'})",
            "completed",
            time.perf_counter() - train_started,
            f"{training.get('steps')} steps",
        )
    )
    return training, control_summary


def _build_single_process_gate(
    recipe: ApplianceRecipe,
    cfg: _SingleProcessRunCfg,
    *,
    baseline: _EvalArmResult,
    trained: _EvalArmResult,
    safety_audit_result: Any,
) -> dict[str, Any]:
    """Fold held-out, packs, canaries, epistemic, safety, judge, BPB, and audit into the Ship-Gate."""
    from actuator.audit.shipgate import (
        apply_canary,
        apply_epistemic,
        apply_safety_audit,
        ship_gate,
    )
    from actuator.eval import heldout as heldout_check
    from actuator.eval.canary import compare_canary
    from actuator.eval.spec import HELDOUT, REFUSALS

    gate_pairs: dict[str, tuple[Any, Any]] = {}
    if baseline.heldout is not None and trained.heldout is not None:
        gate_pairs[HELDOUT] = (baseline.heldout, trained.heldout)
    for name in cfg.packs:
        if name != REFUSALS and name in baseline.scores and name in trained.scores:
            gate_pairs[name] = (baseline.scores[name], trained.scores[name])

    gate = ship_gate(gate_pairs, strict_gate=cfg.strict_gate)
    canary_comparison = None
    if baseline.general_canary is not None and trained.general_canary is not None:
        canary_comparison = compare_canary(
            baseline.general_canary,
            trained.general_canary,
            task_improved=(gate.verdict == "improved"),
        )
        gate = apply_canary(gate, canary_comparison)
    science_canary_comparison = None
    if baseline.science_canary is not None and trained.science_canary is not None:
        from actuator.eval.canary_science import compare_science_canary

        science_canary_comparison = compare_science_canary(
            baseline.science_canary,
            trained.science_canary,
            task_improved=(gate.verdict == "improved"),
        )
        gate = apply_canary(
            gate,
            science_canary_comparison,
            probe_name="canary:science",
            domain_label="scientific reasoning/grounding",
        )
    epistemic_report = None
    if baseline.epistemic is not None and trained.epistemic is not None:
        from actuator.eval.epistemic import summarize_epistemic_calibration

        epistemic_report = summarize_epistemic_calibration(baseline.epistemic, trained.epistemic)
        gate = apply_epistemic(gate, epistemic_report)
    if safety_audit_result is not None:
        gate = apply_safety_audit(gate, safety_audit_result)
    judge_verdict = None
    if (
        cfg.judge
        and cfg.heldout_plan is not None
        and baseline.heldout is not None
        and trained.heldout is not None
        and baseline.heldout.answers
        and trained.heldout.answers
    ):
        from actuator.eval.judge_llm import evaluate_pairwise

        shown = heldout_check.examples(cfg.heldout_plan["rows"], baseline.heldout, trained.heldout)
        judge_verdict = evaluate_pairwise(shown, cfg.judge)
    bits_per_byte = heldout_bits_per_byte(baseline.heldout, trained.heldout)
    wants_audit = bool(
        recipe.integrity_audit or (recipe.eval is not None and recipe.eval.integrity_audit)
    )
    integrity_audit = (
        _run_trajectory_integrity_audit(cfg.heldout_plan, trained.heldout, cfg.run_dir)
        if wants_audit and recipe.transform.kind == "grpo"
        else None
    )
    return {
        "gate": gate,
        "canary_comparison": canary_comparison,
        "science_canary_comparison": science_canary_comparison,
        "epistemic": epistemic_report,
        "judge_verdict": judge_verdict,
        "bits_per_byte": bits_per_byte,
        "integrity_audit": integrity_audit,
    }


def _make_eval_arm_options(
    recipe: ApplianceRecipe,
    cfg: _SingleProcessRunCfg,
    trainer: Any,
    eval_ctx: _EvalRuntimeContext,
    *,
    heldout_reward: str | Any | None,
    flags: _EvalFlags,
    use_adapter: bool,
) -> _EvalArmOptions:
    return _EvalArmOptions(
        recipe=recipe,
        run_dir=cfg.run_dir,
        model=trainer.model,
        text_tok=eval_ctx.text_tok,
        processor=eval_ctx.processor,
        reading=eval_ctx.reading,
        eval_batch=eval_ctx.eval_batch,
        canary_batch=eval_ctx.canary_batch,
        heldout_plan=cfg.heldout_plan,
        heldout_reward=heldout_reward,
        packs=cfg.packs,
        flags=flags,
        use_adapter=use_adapter,
        trainer=trainer,
        llama_eval_backend=eval_ctx.llama_eval_backend,
        llama_optional_eval_groups=eval_ctx.llama_optional_groups,
    )


def _run_trained_eval_and_gate(
    recipe: ApplianceRecipe,
    cfg: _SingleProcessRunCfg,
    trainer: Any,
    eval_ctx: _EvalRuntimeContext,
    *,
    baseline_res: _EvalArmResult,
    heldout_reward: str | Any | None,
    flags: _EvalFlags,
    stages: list[Any],
) -> tuple[_EvalArmResult, Any, dict[str, Any]]:
    """Run trained-arm eval, optional safety audit, and Ship-Gate verdict."""
    from actuator.eval.canary import _eval_generation_guard
    from actuator.recipes.pipeline import StageRecord, _phase

    eval_started = time.perf_counter()
    trained_res = _run_eval_arm(
        _make_eval_arm_options(
            recipe,
            cfg,
            trainer,
            eval_ctx,
            heldout_reward=heldout_reward,
            flags=flags,
            use_adapter=True,
        )
    )
    safety_audit_result = None
    if flags.want_safety_audit:
        from actuator.eval.safety import run_safety_audit

        with _eval_generation_guard(trainer.model, enable_cache=True, toggle_adapter=False):
            safety_audit_result = run_safety_audit(
                trainer.model,
                eval_ctx.text_tok,
                judge_spec=cfg.judge,
                batch_size=eval_ctx.eval_batch,
                enable_thinking=bool(thinking_setting(recipe)),
                allow_harmful_interruption=(recipe.transform.kind == "circuit_breaker"),
                base_completions=baseline_res.extra.get("safety_audit"),
                trained_completions=trained_res.extra.get("safety_audit"),
            )
    _phase(cfg.run_dir, "measure_trained", "done")
    stages.append(
        StageRecord(
            "evaluate (llama-server)" if trained_res.used_llama_eval else "evaluate (in-process)",
            "measured",
            time.perf_counter() - eval_started,
            (
                "llama-server --lora stop-and-swap"
                if trained_res.used_llama_eval
                else f"{eval_ctx.reading.device}/{eval_ctx.reading.dtype}, adapters active"
            ),
        )
    )
    gate_outputs = _build_single_process_gate(
        recipe,
        cfg,
        baseline=baseline_res,
        trained=trained_res,
        safety_audit_result=safety_audit_result,
    )
    return trained_res, safety_audit_result, gate_outputs


def _run_single_process_impl(recipe: ApplianceRecipe, cfg: _SingleProcessRunCfg) -> dict[str, Any]:
    """Execute unified 1-process training, in-process Verdict, and artifact save."""
    from actuator.actuators.export import export_backend_native
    from actuator.adapters.trl.methods import drop_page_cache, merge_lora
    from actuator.audit.shipgate import GateVerdict
    from actuator.eval.spec import normalize_canary_suites
    from actuator.recipes.pipeline import (
        ADAPTER_DIR,
        EXPORT_ADAPTER_DIR,
        SCORED_EXPORT,
        StageRecord,
        _effective_reward,
        _phase,
        save_model_and_tokenizer,
    )

    canary_suites = normalize_canary_suites(cfg.canary)
    flags = _EvalFlags(
        want_general_canary="general" in canary_suites,
        want_science_canary="science" in canary_suites,
        want_safety_audit=bool(cfg.safety_audit) or ("safety" in canary_suites),
        want_epistemic=bool(cfg.epistemic) or ("science" in canary_suites),
    )
    is_circuit_breaker = recipe.transform.kind == "circuit_breaker"
    heldout_reward = _effective_reward(recipe) or (
        recipe.transform.environment.strip()
        if isinstance(recipe.transform.environment, str)
        and recipe.transform.environment.strip().startswith("env:")
        else None
    )
    declared_eval_batch = recipe.evaluation.batch_size if recipe.evaluation is not None else None
    stages: list[StageRecord] = []

    trainer, tokenizer, cb_data, va_receipt, pre_baseline = _setup_single_process_trainer(
        recipe,
        cfg,
        flags=flags,
        heldout_reward=heldout_reward,
        declared_eval_batch=declared_eval_batch,
        stages=stages,
    )
    eval_ctx = _prepare_eval_runtime_context(
        recipe,
        cfg,
        trainer,
        tokenizer,
        flags=flags,
        declared_eval_batch=declared_eval_batch,
        is_circuit_breaker=is_circuit_breaker,
    )

    baseline_res = pre_baseline if pre_baseline is not None else _EvalArmResult()
    trained_res = _EvalArmResult()
    safety_audit_result = None
    gate_outputs: dict[str, Any] = {
        "canary_comparison": None,
        "science_canary_comparison": None,
        "epistemic": None,
        "judge_verdict": None,
        "bits_per_byte": None,
        "integrity_audit": None,
    }

    try:
        if cfg.eval_mode == "fast" and pre_baseline is None:
            baseline_res = _run_eval_arm(
                _make_eval_arm_options(
                    recipe,
                    cfg,
                    trainer,
                    eval_ctx,
                    heldout_reward=heldout_reward,
                    flags=flags,
                    use_adapter=False,
                )
            )
            _phase(cfg.run_dir, "measure_original", "done")
            stages.append(
                StageRecord(
                    "baseline (llama-server)"
                    if baseline_res.used_llama_eval
                    else "baseline (in-process)",
                    "measured",
                    baseline_res.elapsed,
                    (
                        "llama-server stop-and-swap (base GGUF)"
                        if baseline_res.used_llama_eval
                        else f"{eval_ctx.reading.device}/{eval_ctx.reading.dtype}, in-process"
                    ),
                )
            )

        training, control_summary = _run_single_process_train(
            recipe,
            trainer,
            eval_ctx.text_tok,
            run_dir=cfg.run_dir,
            cb_data=cb_data,
            vocab_adapt_receipt=va_receipt,
            stages=stages,
        )

        if cfg.eval_mode == "fast":
            trained_res, safety_audit_result, gate_outputs = _run_trained_eval_and_gate(
                recipe,
                cfg,
                trainer,
                eval_ctx,
                baseline_res=baseline_res,
                heldout_reward=heldout_reward,
                flags=flags,
                stages=stages,
            )
            gate = gate_outputs["gate"]
        else:
            gate = GateVerdict(
                status="not_applicable",
                certified=False,
                blocks_export=False,
                reason="Evaluation skipped (eval_mode=none).",
                checks=(),
                tolerance=0.0,
                strict_gate=cfg.strict_gate,
                verdict="not_evaluated",
            )

        save_started = time.perf_counter()
        _phase(cfg.run_dir, "save", "started")
        export_block = _save_single_process_artifact(
            recipe,
            trainer,
            tokenizer,
            run_dir=cfg.run_dir,
            export_mode=cfg.export_mode,
            gate=gate,
            callbacks=_SaveArtifactCallbacks(
                merge_lora=merge_lora,
                drop_page_cache=drop_page_cache,
                export_backend_native=export_backend_native,
                save_model_and_tokenizer=save_model_and_tokenizer,
                adapter_dir_name=ADAPTER_DIR,
                export_adapter_dir_name=EXPORT_ADAPTER_DIR,
                scored_export_name=SCORED_EXPORT,
            ),
        )
        _phase(cfg.run_dir, "save", "done")
        stages.append(
            StageRecord(
                "export + ship-gate", gate.status, time.perf_counter() - save_started, gate.reason
            )
        )
    finally:
        if not is_circuit_breaker:
            discard_scratch(trainer)

    return {
        "baseline_heldout": baseline_res.heldout,
        "trained_heldout": trained_res.heldout,
        "baseline_scores": baseline_res.scores,
        "trained_scores": trained_res.scores,
        "final_completions": trained_res.completions,
        "canary_comparison": gate_outputs["canary_comparison"],
        "science_canary_comparison": gate_outputs["science_canary_comparison"],
        "safety_audit": safety_audit_result,
        "epistemic": gate_outputs["epistemic"],
        "judge_verdict": gate_outputs["judge_verdict"],
        "control_summary": control_summary,
        "bits_per_byte": gate_outputs["bits_per_byte"],
        "integrity_audit": gate_outputs["integrity_audit"],
        "training": training,
        "gate": gate,
        "export": export_block,
        "numerics": eval_ctx.numerics,
        "stages": stages,
        **({"vocab_adapt": dict(va_receipt)} if va_receipt is not None else {}),
    }
