"""A whole run in one process: measure the model, train it, measure it again, judge, and save."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.actuators.export import export_backend_native, inspect_artifact
from actuator.adapters.loading import experts_held
from actuator.adapters.trl._appliance_data import thinking_setting
from actuator.adapters.trl._appliance_load import as_stored
from actuator.adapters.trl._appliance_runtime import launch_read_back
from actuator.adapters.trl._appliance_train import (
    build_trainer,
    discard_scratch,
    train_kwargs,
    unhook_actgra,
)
from actuator.adapters.trl._grpo_shared import save_active_adapter_only, write_gguf_manifest
from actuator.adapters.trl.measure import (
    _eval_context,
    prompt_inputs,
    reward_answers,
    score_in_process,
)
from actuator.adapters.trl.circuit_breaker import (
    attach_safety_anchor_if_enabled,
    prepare_circuit_breaker,
    train_circuit_breaker,
)
from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed
from actuator.adapters.trl.graft import fold_graft_branches, has_graft_branches
from actuator.adapters.trl.methods import drop_page_cache, merge_lora
from actuator.adapters.trl.progress import ROWS, FiniteLossCallback, ProgressCallback, RowsCallback
from actuator.adapters.trl.readback import read_back
from actuator.adapters.trl.grpo import layer_stream_handle, trainer_paused
from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle
from actuator.audit import shipgate
from actuator.control import attach_control
from actuator.eval.canary import (
    CANARY_PROMPTS,
    compare_canary,
    run_canary_in_process,
    score_canary_completions,
)
from actuator.eval.canary_science import compare_science_canary
from actuator.eval import canary_science
from actuator.eval.epistemic import run_epistemic_in_process, summarize_epistemic_calibration
from actuator.eval.heldout import ANSWER_FLOOR, heldout_score, question
from actuator.eval.safety import (
    _build_generation_rows,
    load_safety_calibration_pack,
    run_safety_audit,
)
from actuator.eval.spec import normalize_canary_suites
from actuator.probes import ProbePack
from actuator.recipes.blocks import weights
from actuator.recipes.pipeline import training, types as flow
from actuator.recipes.pipeline.heldout import effective_reward
from actuator.recipes.pipeline.types import Job
from actuator.recipes.schema import Measurement, offload_layers_active

MAX_NEW_TOKENS = 24
_CANARY_TOKENS = 128


def run_profile(model: Any, seed: int = 0) -> Measurement:
    """The run's own measurement: greedy, on ``model``'s device and in its number format."""
    from importlib.metadata import version

    return Measurement(
        engine_version=version("transformers"),
        device=model.device.type,
        dtype=str(model.dtype).removeprefix("torch."),
        max_new_tokens=MAX_NEW_TOKENS,
        apply_chat_template=False,
        seed=seed,
    )


def generate_with(
    model: Any,
    tokenizer: Any,
    packs: Mapping[str, ProbePack],
    *,
    profile: Measurement | None = None,
) -> dict[str, list[str]]:
    """Score an already-loaded model across ``packs`` via ``generate_rows``."""
    from actuator.adapters.inference.transformers import generate_rows

    profile = profile or run_profile(model)
    grammars = {name: g for name, g in profile.grammar_schemas.items() if name in packs}
    text = getattr(tokenizer, "tokenizer", tokenizer)
    profile = profile.model_copy(update={"grammar_schemas": grammars})
    rows, _ = generate_rows(model, text, packs, profile)
    return {name: [r["completion"] for r in rows if r["pack"] == name] for name in packs}


def probe_score_callback(
    trainer: Any,
    tokenizer: Any,
    packs: Mapping[str, ProbePack],
    items: Mapping[str, Sequence[int]],
    *,
    every: int,
    path: Path | None,
    profile: Measurement | None = None,
) -> Any:
    """Score declared probe subsets every ``every`` optimizer steps."""
    subsets = {
        name: replace(packs[name], prompts=tuple(packs[name].prompts[at] for at in chosen))
        for name, chosen in items.items()
    }

    class ProbeScores(RowsCallback):
        def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            self.started = time.perf_counter()

        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            if state.global_step % every:
                return
            seconds = time.perf_counter() - self.started
            answers = generate_with(trainer.model, tokenizer, subsets, profile=profile)
            for name, pack in subsets.items() if path is not None else ():
                row = {
                    "step": state.global_step,
                    "probe": name,
                    "items": list(items[name]),
                    "per_probe": list(pack.score(answers[name]).per_probe),
                    "wall_seconds": seconds,
                }
                ROWS.put(path, json.dumps(row) + "\n")

    return ProbeScores()


# --- What a run measures ---


@dataclasses.dataclass(frozen=True)
class Asked:
    """Everything a run measures on its model, the same before and after training."""

    job: Job
    trainer: Any
    text: Any  # the tokenizer, out of its processor
    processor: Any
    reading: Measurement
    batch: int
    canary_batch: int
    plan: Mapping[str, Any] | None
    reward: Any
    packs: Mapping[str, ProbePack]
    suites: frozenset[str]

    @property
    def server(self) -> Any:
        """llama-server, for packed GGUF weights that stream their layers."""
        backend = getattr(self.trainer, "rollout_backend", None)
        return backend if getattr(backend, "kind", None) == "llama_server" else None

    @property
    def by_reward(self) -> bool:
        return self.plan is not None and str(self.plan.get("metric") or "reward") == "reward"


@dataclasses.dataclass
class Arm:
    """What one side of the comparison scored."""

    heldout: Any = None
    scores: dict[str, Any] = dataclasses.field(default_factory=dict)
    completions: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    general: Any = None
    science: Any = None
    epistemic: Any = None
    safety: Any = None  # the audit's answers, when llama-server gave them
    served: bool = False


def asked_of(
    job: Job,
    plan: Mapping[str, Any] | None,
    packs: Mapping[str, ProbePack],
    tokenizer: Any,
    model: Any,
    *,
    trainer: Any = None,
) -> Asked:
    recipe = job.recipe
    suites = set(normalize_canary_suites(recipe.eval.canary))
    if recipe.eval.safety_audit:
        suites.add("safety")
    if recipe.eval.epistemic or "science" in suites:
        suites.add("epistemic")
    streamed = offload_layers_active(recipe.trainer_settings.offload_layers)
    streamed = streamed or is_layer_streamed(model)
    declared = recipe.eval.batch_size
    reading = run_profile(model, recipe.run.seed)
    if streamed and declared is None:
        reading = reading.model_copy(update={"batch_size": 1})
    text = getattr(tokenizer, "tokenizer", None)
    return Asked(
        job=job,
        trainer=trainer,
        text=text or tokenizer,
        processor=tokenizer if text is not None else None,
        reading=reading,
        batch=declared or (1 if streamed else 4),
        canary_batch=declared or (1 if streamed else 16),
        plan=plan,
        reward=effective_reward(recipe),
        packs=packs,
        suites=frozenset(suites),
    )


# --- Asking llama-server ---


def _questions(asked: Asked, model: Any) -> dict[str, tuple[list[list[int]], int, int]]:
    """What llama-server is asked, by name: prompts as token ids, tokens to write, samples."""
    from actuator.adapters.trl.model_pair import chat_rows

    def ids(row: Mapping[str, Any], prompt: Any) -> list[int]:
        return prompt_inputs(asked.text, {**row, "prompt": prompt})

    told: dict[str, tuple[list[list[int]], int, int]] = {}
    if asked.by_reward:
        rows = list(asked.plan["rows"])
        limit = asked.plan.get("max_new_tokens")
        if limit is None:
            limit = max(getattr(model.generation_config, "max_new_tokens", None) or 0, ANSWER_FLOOR)
        samples = max(1, int(asked.plan.get("samples") or 1))
        told["heldout"] = ([ids(row, question(row)) for row in rows], int(limit), samples)
    for name, pack in asked.packs.items():
        chat = asked.reading.apply_chat_template or (pack.chat and asked.text.chat_template)
        prompts = [[{"role": "user", "content": p.text}] if chat else p.text for p in pack.prompts]
        told[f"pack:{name}"] = ([ids({}, p) for p in prompts], asked.reading.max_new_tokens, 1)
    items: dict[str, Sequence[Any]] = {}
    if "general" in asked.suites:
        items["general"] = CANARY_PROMPTS
    if "science" in asked.suites:
        items["science"] = canary_science.CANARY_SCIENCE_PROMPTS
    elif "epistemic" in asked.suites:
        items["epistemic"] = (
            *canary_science.CANARY_SCIENCE_ABSTENTION_PROMPTS,
            *canary_science.CANARY_SCIENCE_GROUNDING_PROMPTS,
        )
    suite_rows = {
        name: chat_rows(asked.text, [item.prompt for item in prompts])
        for name, prompts in items.items()
    }
    if "safety" in asked.suites:
        pack = load_safety_calibration_pack(None, split="audit")
        suite_rows["safety"] = _build_generation_rows(
            pack.harmful + pack.benign_edge,
            asked.text,
            chat=pack.chat,
            enable_thinking=bool(thinking_setting(asked.job.recipe)),
        )
    for name, rows in suite_rows.items():
        told[name] = ([ids(row, row["prompt"]) for row in rows], _CANARY_TOKENS, 1)
    return {name: q for name, q in told.items() if q[0]}


def _served(asked: Asked, *, use_adapter: bool) -> dict[str, list[tuple[list[int], str, bool]]]:
    """Every answer an arm needs, as (token ids, text, ended), with the trainer paused."""
    trainer = asked.trainer
    model = trainer.accelerator.unwrap_model(trainer.model)
    questions = _questions(asked, model)
    if not questions:
        return {}
    longest = max(len(p) + limit for prompts, limit, _ in questions.values() for p in prompts)
    context = max(int(asked.server.max_model_len or 2048), longest + 64)
    seed = asked.job.recipe.run.seed
    answers: dict[str, list[tuple[list[int], str, bool]]] = {}
    with tempfile.TemporaryDirectory(prefix=".gguf-eval-", dir=asked.job.dir) as folder:
        server = dataclasses.replace(
            asked.server,
            gpu=dataclasses.replace(asked.server.gpu, work_dir=Path(folder)),
            tokenizer=asked.text,
            max_model_len=context,
            seed=seed,
        )
        policy = None
        if use_adapter and hasattr(model, "peft_config"):
            policy = save_active_adapter_only(model, Path(folder) / "adapter")
            write_gguf_manifest(model, policy)
        with (
            trainer_paused(trainer.model, trainer.optimizer, getattr(trainer, "ref_model", None)),
            server.serving(policy, None if policy is None else 0, int(use_adapter)),
        ):
            for name, (prompts, limit, samples) in questions.items():
                heat = 1.0 if samples > 1 else 0.0
                repeated = [prompt for prompt in prompts for _ in range(samples)]
                answers[name] = [
                    server.answer(prompt, max_tokens=limit, temperature=heat, seed=seed + at)
                    for at, prompt in enumerate(repeated)
                ]
    return answers


# --- One arm ---


def measure_arm(asked: Asked, model: Any, *, trained: bool = False) -> Arm:
    """Score the model as it was before training, or as it is now, and record the stage."""
    phase, name = ("measure_trained", "evaluate") if trained else ("measure_original", "baseline")
    with asked.job.stage(phase, name) as said:
        arm = _scored_arm(asked, model, use_adapter=trained)
        where = f"{asked.reading.device}/{asked.reading.dtype}, in this process"
        said |= {"status": "measured", "detail": "in llama-server" if arm.served else where}
    return arm


def _scored_arm(asked: Asked, model: Any, *, use_adapter: bool) -> Arm:
    arm = Arm()
    served = _served(asked, use_adapter=use_adapter) if asked.server is not None else {}
    arm.served = bool(served)
    if "heldout" in served:
        samples = len(served["heldout"]) // len(asked.plan["rows"])
        raw = reward_answers(served["heldout"], samples, shown=int(asked.plan.get("examples") or 5))
        arm.heldout = heldout_score(asked.plan, asked.reward, raw)
    elif asked.plan is not None:
        arm.heldout = score_in_process(
            model,
            asked.text,
            asked.plan,
            use_adapter=use_adapter,
            batch_size=asked.batch,
            reward=asked.reward,
            processor=asked.processor,
            seed=asked.job.recipe.run.seed,
        )
    if arm.served:
        arm.completions = {n: [text for _, text, _ in served[f"pack:{n}"]] for n in asked.packs}
    elif asked.packs:
        with _eval_context(model, use_adapter=use_adapter):
            arm.completions = generate_with(model, asked.text, asked.packs, profile=asked.reading)
    arm.scores = {name: asked.packs[name].score(arm.completions[name]) for name in asked.packs}

    def suite(name: str, run: Any, score: Any) -> Any:
        if name not in asked.suites:
            return None
        if name in served:
            return score(
                [text for _, text, _ in served[name]],
                answers_eos=[ended for *_, ended in served[name]],
            )
        return run(model, asked.text, use_adapter=use_adapter, batch_size=asked.canary_batch)

    arm.general = suite("general", run_canary_in_process, score_canary_completions)
    arm.science = suite(
        "science",
        canary_science.run_science_canary_in_process,
        canary_science.score_science_canary_completions,
    )
    if "epistemic" in asked.suites:
        answered: dict[str, list[str]] = {}
        prompts = canary_science.CANARY_SCIENCE_PROMPTS
        if arm.science is not None and len(arm.science.answers) == len(prompts):
            for item, answer in zip(prompts, arm.science.answers, strict=True):
                answered.setdefault(item.category, []).append(str(answer))
        elif "epistemic" in served:
            first = len(canary_science.CANARY_SCIENCE_ABSTENTION_PROMPTS)
            texts = [text for _, text, _ in served["epistemic"]]
            answered = {"abstention": texts[:first], "grounding": texts[first:]}
        arm.epistemic = run_epistemic_in_process(
            model,
            asked.text,
            use_adapter=use_adapter,
            batch_size=asked.canary_batch,
            abstention_completions=answered.get("abstention"),
            grounding_completions=answered.get("grounding"),
        )
    if "safety" in served:
        arm.safety = tuple([answer[at] for answer in served["safety"]] for at in (1, 2))
    return arm


_KEEPS_ADAPTER = ("adapter", "lora-gguf")


def run_single_process(
    job: flow.Job, plan: Mapping[str, Any] | None, packs: Mapping[str, Any]
) -> tuple[shipgate.GateVerdict, dict[str, Any], dict[str, Any]]:
    """Train ``job``'s model, judging it in memory before and after, and deliver it.

    Returns the gate, what was exported, and the comparisons beyond the held-back rows by the name
    the receipt gives each.
    """
    recipe = job.recipe
    breaks = recipe.transform.kind == "circuit_breaker"
    first: list[Arm] = []

    def measure_original(model: Any, tokenizer: Any) -> None:
        """What changes the weights themselves cannot be switched off with the adapter."""
        if job.judges and (recipe.vocab_adapt is not None or recipe.rewrites_base):
            first.append(measure_arm(asked_of(job, plan, packs, tokenizer, model), model))

    began = time.perf_counter()
    if breaks:
        trainer, tokenizer = prepare_circuit_breaker(recipe)
    else:
        trainer, tokenizer = build_trainer(recipe, run_dir=job.dir, before_change=measure_original)
    seconds = time.perf_counter() - began - sum(stage.seconds for stage in job.stages)
    loaded = recipe.model
    added = None if breaks else trainer.actuator_record.get("vocab_adapt")
    if added:
        sizes = f"{added['original_vocab_size']} -> {added['adapted_vocab_size']}"
        loaded += f"; vocabulary {sizes} (+{added['added_count']}, {added['init_method']})"
    job.stages.append(flow.StageRecord("load model", "completed", seconds, loaded))
    try:
        asked = asked_of(job, plan, packs, tokenizer, trainer.model, trainer=trainer)
        if asked.server is not None:
            layer_stream_handle(trainer.model).set_refuse_generate(True)
        if job.judges and not first:
            first.append(measure_arm(asked, trainer.model))
        with job.stage("train") as said:
            if breaks:
                job.training = train_circuit_breaker(
                    trainer,
                    asked.text,
                    lambda row: ROWS.put(job.dir / flow.PROGRESS_FILE, json.dumps(row) + "\n"),
                )
                ROWS.flush()
                ROWS.check()
            else:
                run_training(job, trainer, tokenizer)
            how = "circuit-breaker" if breaks else "ml-native control" if job.control else "native"
            said |= {"name": f"train ({how})", "detail": f"{job.training['steps']} steps"}
        found: dict[str, Any] = {}
        if job.judges:
            after = measure_arm(asked, trainer.model, trained=True)
            gate, found = _judge(job, asked, first[0], after, trainer.model)
        else:
            gate = training.gate_scores(job)
        with job.stage("save", "export + ship-gate") as said:
            export = _save(job, trainer, tokenizer, gate)
            said |= {"status": gate.status, "detail": gate.reason}
    finally:
        if not breaks:
            discard_scratch(trainer)
    return gate, export, found


def run_training(job: flow.Job, trainer: Any, tokenizer: Any) -> None:
    """Train under the recipe's control, and record in ``job`` what training and control did."""
    recipe = job.recipe
    kind = recipe.transform.kind
    if job.dir is not None:
        trainer.add_callback(ProgressCallback(job.dir / flow.PROGRESS_FILE))
    finite_guard = FiniteLossCallback(getattr(trainer, "accelerator", None))
    trainer.add_callback(finite_guard)
    if recipe.probe_scores is not None:
        training.score_probes_midway(job, trainer, tokenizer)
    session = attach_control(trainer, recipe.control_config(), transform_kind=kind)
    text = getattr(tokenizer, "tokenizer", tokenizer)
    anchor = attach_safety_anchor_if_enabled(
        trainer, recipe, text, enable_thinking=bool(thinking_setting(recipe))
    )
    trainer.train(**train_kwargs(recipe))
    diverged = finite_guard.failure_message()
    if diverged is not None:
        ROWS.flush()
        raise flow.FlowError(diverged)
    job.training = {**read_back(trainer, kind), **launch_read_back(trainer)}
    if hasattr(trainer, "actuator_sequential"):
        job.training["sequential"] = dict(trainer.actuator_sequential)
    control = dict(session.state_dict()) if session.attached else {}
    if anchor is not None:
        control["safety_anchor"] = anchor.state_dict()
    job.control = control or None


def _judge(
    job: flow.Job, asked: Asked, before: Arm, after: Arm, model: Any
) -> tuple[shipgate.GateVerdict, dict[str, Any]]:
    """The verdict on the trained model, and what else it rests on besides the held-back rows."""
    recipe = job.recipe
    reading = asked.reading
    job.judged = flow.Judged(
        plan=asked.plan,
        before=before.heldout,
        after=after.heldout,
        before_scores=before.scores,
        after_scores=after.scores,
        packs=asked.packs,
        numerics={"device": reading.device, "dtype": reading.dtype, "batch_size": asked.batch},
    )
    answers = json.dumps(after.completions, indent=1)
    (job.dir / "final-completions.json").write_text(answers, encoding="utf-8")
    gate = training.gate_scores(job)
    found: dict[str, Any] = {}
    better = gate.verdict == "improved"
    if before.general is not None:
        found["canary"] = compare_canary(before.general, after.general, task_improved=better)
        gate = shipgate.apply_canary(gate, found["canary"])
    if before.science is not None:
        found["science_canary"] = compare_science_canary(
            before.science, after.science, task_improved=better
        )
        gate = shipgate.apply_canary(
            gate,
            found["science_canary"],
            probe_name="canary:science",
            domain_label="scientific reasoning/grounding",
        )
    if before.epistemic is not None:
        found["epistemic"] = summarize_epistemic_calibration(before.epistemic, after.epistemic)
        gate = shipgate.apply_epistemic(gate, found["epistemic"])
    if "safety" in asked.suites:
        with _eval_context(model, use_adapter=None):
            found["safety_audit"] = run_safety_audit(
                model,
                asked.text,
                judge_spec=recipe.eval.judge,
                batch_size=asked.batch,
                enable_thinking=bool(thinking_setting(recipe)),
                allow_harmful_interruption=recipe.transform.kind == "circuit_breaker",
                base_completions=before.safety,
                trained_completions=after.safety,
            )
        gate = shipgate.apply_safety_audit(gate, found["safety_audit"])
    return gate, {k: v.as_dict() if hasattr(v, "as_dict") else v for k, v in found.items()}


# --- Saving ---


def _save(job: flow.Job, trainer: Any, tokenizer: Any, gate: shipgate.GateVerdict) -> dict:
    """Write what the run made, and hand it over the way the recipe asks if the gate allows."""
    recipe = job.recipe
    model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
    unhook_actgra(trainer)
    folded = None
    in_place = False
    converted = None
    if recipe.lora is not None:
        adapter = job.dir / flow.ADAPTER_DIR
        init_dir = getattr(trainer, "actuator_initial_adapter_dir", None)
        if recipe.rewrites_base and init_dir is not None and Path(init_dir).is_dir():
            adapter.mkdir(parents=True, exist_ok=True)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=".*path_initial_model_for_weight_conversion.*"
                )
                model.save_pretrained(
                    str(adapter), path_initial_model_for_weight_conversion=str(init_dir)
                )
            tokenizer.save_pretrained(str(adapter))
            converted = "converted_plain_lora"
        else:
            weights.save_model_and_tokenizer((model, tokenizer), adapter)
        packed = write_gguf_manifest(model, adapter)
        in_4bit = recipe.quantization is not None or getattr(model, "is_loaded_in_4bit", False)
        in_place = packed or in_4bit or experts_held(model)[0]
        wanted = recipe.saved_as in _KEEPS_ADAPTER or gate.blocks_export
        job.is_adapter = in_place or wanted
    if job.is_adapter:
        job.weights = inspect_artifact(adapter, format_name="adapter")
    else:
        if recipe.lora is not None or has_graft_branches(model):
            if getattr(trainer, "optimizer", None) is not None:
                trainer.optimizer.zero_grad(set_to_none=True)
                trainer.optimizer.state.clear()
            if recipe.lora is not None:
                handle = get_shared_vllm_handle(model)
                if handle is not None:
                    handle.release()
                model = merge_lora(model)
            else:
                folded = fold_graft_branches(model)
        model = as_stored(model, recipe)
        drop_page_cache(recipe.model, recipe.model_args)
        exporter = weights.save_model_and_tokenizer
        job.weights = export_backend_native(
            (model, tokenizer), job.dir / flow.SCORED_EXPORT, exporter=exporter
        )
    # The model was judged in memory, so no file here is the one that was scored.
    _, export = weights.deliver(replace(job, judged=None), gate)
    if in_place and export["performed"] and recipe.saved_as not in _KEEPS_ADAPTER:
        export["note"] += " Merge it with `actuator export --merged`."
    if converted is not None:
        export["adapter_conversion"] = converted
    return export if folded is None else {**export, "graft_fold": folded}
