"""Training step block: compile step recipe, resume checkpoints, run training, emit artifacts."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import importlib.util
import itertools
import math
import shutil
import sys
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from actuator.actuators import quantize
from actuator.adapters.mlx import MLX_WEIGHTS, _resolved_model_spec, is_prequantized_mlx_base
from actuator.adapters.mlx._peft import mlx_to_peft_adapter
from actuator.adapters.mlx.harness_rl import MLXHarnessGRPOTrainer, MLXHarnessRLConfig
from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server
from actuator.data.rows import iter_rows, split_parts
from actuator.harness.contracts import harness_training_reasoning_effort, reasoning_setting
from actuator.harness.traces import SUPPORTED_TRACE_FORMATS
from actuator.io.checkpoints import checkpoint_problem
from actuator.modeling.probes import render_chat
from actuator.probes.envs import load_environment, play_task
from actuator.recipes.blocks import _common as common
from actuator.recipes.blocks.harness import Serves, applied, step_split
from actuator.recipes.pipeline import types as flow
from actuator.recipes.pipeline.state import (
    TRY_FILE,
    Artifact,
    Outcome,
    Run,
    gate_from_receipt,
    kind_on_disk,
)
from actuator.recipes.pipeline.training import run_pipeline
from actuator.recipes.schema import ApplianceRecipe, TrainingSettings, value_at
from actuator.recipes.schema.fields import Count, Number, Share, setting
from actuator.recipes.schema.options import File, Trains, one_of, only
from actuator.recipes.stages import StepSpec, is_local_mlx_harness_step
from actuator.recipes.train import complete, steps
from actuator.runtime.launch import run_training_step_with_launch

TraceFormat = one_of(*SUPPORTED_TRACE_FORMATS)
_LEFT_BY_A_TRY = (*flow.RUN_ARTIFACTS, "checkpoints", TRY_FILE)
_FILLS = {option: made for made, option in steps.PREPARED_DATA.values()}
_FROM_RECIPE = {
    "lora_rank": "lora.r",
    "lora_alpha": "lora.alpha",
    "learning_rate": "training.learning_rate",
    "group_size": "trainer_args.num_generations",
    "kl_beta": "training.beta",
    "max_seq_len": "training.max_length",
    "efficiency_weight": "transform.efficiency_weight",
    "token_weight_mode": "transform.token_weight_mode",
    "quantization": "quantization",
}


class LearnsFromPlay(Trains, Serves):
    """Options for training on live or recorded agent rollouts."""

    split: File = setting(None, "Tasks to train on, as a split that `qualify` made.")
    episodes: File = setting(None, "Recorded episodes, as token ids.")
    traces: File = setting(None, "Recorded runs.")
    trace_format: TraceFormat = setting("auto", "Format of those runs.")
    require_weight_eligible: bool = setting(True, "Use only runs that may be trained on.")
    allow_public_without_flag: bool = setting(True, "Use public runs that do not say so.")
    max_completion_tokens: Count | None = setting(None, "Longest answer of the Mac trainer.")
    top_p: Annotated[Number, Field(gt=0, le=1)] = setting(0.95, "Mac trainer: top_p.")
    trust_remote_code: bool = setting(False, "Mac trainer: run code that comes with the model.")
    local_files_only: bool = setting(False, "Mac trainer: fetch nothing.")
    base_pass_rate: Share | None = setting(None, "Share of these tasks the model solves today.")
    warm_start: bool = setting(False, "The model has seen solved tasks already.")
    capture_tokens: only(
        True,
        "harness_rl_missing_token_capture",
        "training needs the exact tokens the agent program's model wrote",
    ) = True
    harness_routing: only(
        "deterministic",
        "nondeterministic_harness_routing",
        "answers to one task are compared only when the same agent program gave them",
    ) = "deterministic"
    require_correctness_gate: only(
        True,
        "unconditioned_efficiency_shaper",
        "a reward for short answers alone teaches the model to answer wrongly and briefly",
    ) = True


def run_training(run: Run, step: StepSpec, out: Path) -> Outcome:
    if is_local_mlx_harness_step(step):
        return train_mlx_harness(run, step, out)
    chosen: dict[str, Any] = {}
    split = step_split(run, step, "train_ids", newest=False, optional=True)
    if split is not None:
        chosen["task_ids"] = split.train_ids
    elif step.kind == "harness_adapter" and any(s.kind == "qualify" for s in run.steps):
        raise flow.refusal(step, "must declare a qualified_split input when qualify exists.")
    patch = run.take(step, ("harness_patch",), ("patch",))
    if patch is not None:
        chosen["harness_patch_dir"] = applied(patch)
    adapter = run.take(step, ("adapter",))
    if adapter is not None:
        chosen["init_adapter_path"] = adapter.path
    base = base_model(run, step)
    return trained_step(run, step, out, compile_step(run, step, base, **chosen), base)


def base_model(run: Run, step: StepSpec) -> Artifact | None:
    return run.source(
        step, ("merged",), ("model",), named=step.asked("model"), newest=run.latest("merged")
    )


def compile_step(run: Run, step: StepSpec, base: Artifact | None, **chosen: Any) -> ApplianceRecipe:
    for name in steps.pending_outputs(step, {s.kind for s in run.earlier}):
        made = run.latest(_FILLS[name])
        if made is not None:
            chosen[name] = run.use(made).path
    chosen.setdefault("rows", run.data_input(step))
    own = steps.step_recipe(
        run.pipeline, step, parent_out=run.dir, model=base.ref if base else None, **chosen
    )
    return complete(own, gpus=_gpus(run, step) or 1)


def _gpus(run: Run, step: StepSpec) -> int | None:
    return run.opts.gpus if step.options.gpus is None else step.options.gpus


def trained_step(
    run: Run,
    step: StepSpec,
    out: Path,
    compiled: ApplianceRecipe,
    base: Artifact | None,
    metrics: Mapping[str, Any] = {},
) -> Outcome:
    specialist = compiled.transform.kind in flow.HEADS
    model = flow.with_revision(compiled.model, compiled.model_args.get("revision"))
    if not specialist:
        run.set_baseline(model)
    compiled, out = _resumed(run, step, out, compiled)
    done = train(run, step, compiled, out)
    training = (done.receipt or {}).get("training") or {}
    told = {"verdict": done.verdict, "exit_code": done.exit_code, **metrics}
    if training.get("steps_completed") is not None:
        told["steps_completed"] = training["steps_completed"]
    made = trained_weights(step, compiled, done, out, base)
    parts = split_parts(compiled.transform.dataset) if compiled.transform.dataset else None
    cands = (out / "data" / "unseen.jsonl", parts.get("unseen") if parts else None)
    unseen = next((p for p in cands if p and p.is_file() and p.stat().st_size > 0), None)
    if unseen is not None:
        made = [Artifact("heldout_data", unseen, run_dir=out), *made]
    if not specialist:
        adapter = next((a.path for a in made if a.kind == "adapter"), None)
        run.set_baseline(flow.pinned_base_ref(adapter, model, done.receipt))
    tgate = gate_from_receipt(done.receipt)
    outcome = Outcome(made, told, train_gate=tgate, receipt=done.receipt_path, stage=done.verdict)
    if done.exit_code != flow.EXIT_OK:
        outcome.status = "failed"
        outcome.error = f"Training step {step.id!r} exited {done.exit_code}."
    elif specialist and made:
        common.stamp_bundle_acl(made[-1].path, run.scope(step), done.receipt_path)
    return outcome


def train(run: Run, step: StepSpec, compiled: ApplianceRecipe, out: Path) -> flow.PipelineResult:
    s = compiled.trainer_settings
    t = compiled.transform
    needs_launch = (
        bool(s.use_vllm and t.harnesses)
        or t.execution_mode in ("shared_vllm_async", "sleep_wake_1gpu")
        or is_dedicated_vllm_server(s.vllm_mode)
    )
    if not needs_launch:
        return run_pipeline(compiled, out_dir=out, verbose=run.opts.verbose)
    asleep = run.vllm if t.execution_mode == "sleep_wake_1gpu" else None
    with _server_asleep(asleep, int(t.vllm_sleep_level or 1)):
        code = run_training_step_with_launch(
            compiled, out, gpus=_gpus(run, step), shared_vllm_url=run.vllm
        )
    receipt = flow.read_json(out / "receipt.json")
    if receipt is None:
        return flow.PipelineResult(out, "failed", None, None, code, None)
    exported = receipt["export"].get("path") if receipt["export"].get("performed") else None
    return flow.PipelineResult(
        out,
        receipt["ship_gate"]["verdict"],
        out / "receipt.json",
        exported and Path(exported),
        code,
        receipt,
    )


@contextlib.contextmanager
def _server_asleep(url: str | None, level: int) -> Iterator[None]:
    control = flow.vllm_control(url)
    if control is None:
        yield
        return
    slept = control.sleep(level)
    try:
        yield
    finally:
        gc.collect()
        cuda = getattr(sys.modules.get("torch"), "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.synchronize()
            cuda.empty_cache()
        awake = control.wake(reload_weights=level >= 2)
    if slept and not awake:
        raise flow.FlowError(
            f"The vLLM server at {url} did not get its weights back after the training, "
            "so later steps cannot use it. Restart it and resume the run."
        )


def trained_weights(
    step: StepSpec,
    compiled: ApplianceRecipe,
    done: flow.PipelineResult,
    out: Path,
    base: Artifact | None = None,
) -> list[Artifact]:
    path = done.artifact_path
    kind = compiled.transform.kind
    if path is None:
        return []
    if kind in flow.HEADS:
        return [Artifact(f"{kind}_bundle", path, run_dir=out)]
    facts: dict[str, Any] = {"run_dir": out, "pre_prune": base and base.pre_prune}
    if kind == "grpo" and compiled.transform.harnesses:
        facts["reasoning"] = reasoning_setting(harness_training_reasoning_effort(compiled))
    default = (
        "adapter" if compiled.lora is not None and compiled.saved_as == "adapter" else "merged"
    )
    shape = kind_on_disk(path, default)
    if shape == "gguf":
        export = (done.receipt or {}).get("export") or {}
        folders = (export.get("adapter_path"), out / flow.EXPORT_ADAPTER_DIR)
        peft = next(
            (Path(p) for p in folders if p and (Path(p) / "adapter_config.json").is_file()), None
        )
        return [
            *([] if peft is None else [Artifact("adapter", peft, **facts)]),
            Artifact("lora_gguf", path, peft=peft, **facts),
        ]
    if shape != "adapter" or compiled.saved_as != "merged" or done.exit_code != flow.EXIT_OK:
        return [Artifact(shape, path, **facts)]
    if (path / "actuator_gguf_base.json").is_file():
        why = f"cannot merge {path}, a LoRA adapter trained on packed GGUF weights."
        raise flow.refusal(step, why, "compat_conflict")
    return [Artifact("merged", Path(quantize.merged(out, path, out / "export-native")), **facts)]


def _resumed(
    run: Run, step: StepSpec, out: Path, compiled: ApplianceRecipe
) -> tuple[ApplianceRecipe, Path]:
    mark = {"step_config_sha256": run.digests[step.id]["config"], "acl_scope": run.scope(step)}
    if run.resume_from and compiled.trainer_settings.resume_from_checkpoint is None:
        roots = (out, run.resume_from / "steps" / step.id)
        tries = {t.resolve() for root in roots for t in (root, *root.glob("resume-*"))}
        found = []
        for folder in tries:
            prov = flow.read_digested(folder / TRY_FILE)
            if not isinstance(prov, Mapping) or prov.get("acl_scope") != mark["acl_scope"]:
                continue
            if prov != mark and not run.prior_step_matches(step, prov.get("step_config_sha256")):
                continue
            for kept in (folder / "checkpoints").glob("checkpoint-*"):
                suffix = kept.name.removeprefix("checkpoint-")
                if suffix.isdigit() and checkpoint_problem(kept) is None:
                    found.append((int(suffix), kept.stat().st_mtime, str(kept)))
        if found:
            settings = (compiled.training or TrainingSettings()).model_copy(
                update={"resume_from_checkpoint": max(found)[2]}
            )
            compiled = compiled.model_copy(update={"training": settings})
    out = fresh_folder(out)
    flow.write_digested(out / TRY_FILE, mark)
    return compiled, out


def fresh_folder(out: Path) -> Path:
    if any((out / name).exists() for name in _LEFT_BY_A_TRY) or any(out.glob("resume-*")):
        out = next(
            out / f"resume-{n}" for n in itertools.count(1) if not (out / f"resume-{n}").exists()
        )
        out.mkdir()
    return out


def train_mlx_harness(run: Run, step: StepSpec, out: Path) -> Outcome:
    from actuator.adapters.trl.methods import pinned_snapshot

    if importlib.util.find_spec("mlx") is None or importlib.util.find_spec("mlx_lm") is None:
        why = 'needs mlx and mlx-lm. Install them with: pip install "actuator-train[mlx]"'
        raise flow.refusal(step, why)
    o = step.options
    base = base_model(run, step)
    src = base.ref if base else run.pipeline.model
    model = flow.with_revision(src, step.asked("model_args.revision")) or ""
    if is_prequantized_mlx_base(model, read_hub=not o.local_files_only):
        raise flow.refusal(step, f"cannot train a portable adapter on pre-quantized {model!r}.")
    run.set_baseline(model)
    tasks = step_split(run, step, "train_ids", newest=False, optional=True)
    if tasks is None and any(s.kind == "qualify" for s in run.steps):
        raise flow.refusal(step, "must declare qualified_split.")
    rec = steps.step_recipe(run.pipeline, step, parent_out=run.dir, model=model)
    config = mlx_settings(step, rec)
    batches, scope = _recorded(run, step, config.group_size)
    environment = str(step.asked("environment") or "").strip()
    if not batches and not environment.startswith("env:"):
        raise flow.refusal(step, "found no tokenized rollout episodes and no env:* environment.")
    for episode in (e for batch in batches for e in batch) if tasks else ():
        facts = episode if isinstance(episode, Mapping) else vars(episode)
        about = facts.get("metadata") or {}
        raw = (facts.get("task_id"), about.get("task_id"), facts.get("group_id"))
        ids = {str(n).strip() for n in raw if n}
        leaked = sorted(ids & {*tasks.dev_ids, *tasks.test_ids})
        if leaked:
            why = f"got episode {leaked[0]!r} of the held-out dev/test split."
            raise flow.refusal(step, why, leaked_id=leaked[0])
        if not ids & set(tasks.train_ids):
            raise flow.refusal(step, "got an episode outside the qualified train_ids.")
    folder = pinned_snapshot(model, MLX_WEIGHTS, offline=o.local_files_only)
    pinned = _resolved_model_spec(model, folder)[0]
    cfg = replace(config, model=str(folder))
    trainer = MLXHarnessGRPOTrainer.from_pretrained(cfg, trust_remote_code=o.trust_remote_code)
    out = fresh_folder(out)
    if batches:
        last: dict[str, Any] = {}
        for batch in batches[: max(1, int(step.asked("steps", len(batches))))]:
            last = trainer.train_step(batch, out_dir=out).to_dict()
            if (run.dir / flow.STOP_FILE).exists():
                break
    else:
        last = _train_live(run, step, environment, tasks, trainer, out)
    native = trainer.save_adapter(
        out / "mlx-adapter", extra_metadata={"acl_scope": scope, "engine": "mlx"}
    )
    adapter = out / flow.EXPORT_ADAPTER_DIR
    made = mlx_to_peft_adapter(
        native,
        folder,
        adapter,
        base_model_id=pinned,
        lora_r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        num_layers=trainer.num_lora_layers,
        spec=pinned,
    )
    shutil.copyfile(native / "metrics.jsonl", adapter / "metrics.jsonl")
    reasoning = reasoning_setting(config.reasoning_effort)
    told = {"trained_reasoning": reasoning, "acl_scope": scope}
    if config.quantization:
        told["quantization"] = config.quantization
    flow.write_json(adapter / "adapter_config.json", {**made["adapter_config"], **told})
    run.set_baseline(flow.pinned_base_ref(adapter, pinned))
    made_art = [Artifact("adapter", adapter, acl=scope, run_dir=out, reasoning=reasoning)]
    metrics = {"engine": "mlx", "steps_completed": trainer.step_count, "last_step": last}
    return Outcome(
        made_art,
        {**metrics, "config": config.to_dict()},
        detail=f"mlx harness RL ({trainer.step_count} step(s))",
    )


def mlx_settings(step: StepSpec, recipe: ApplianceRecipe) -> Any:
    stated = recipe.model_dump(exclude_unset=True)
    known = {name: value_at(stated, place) for name, place in _FROM_RECIPE.items()}
    known["reasoning_effort"] = {True: "on", False: "off"}.get(
        recipe.trainer_settings.enable_thinking
    )
    names = {f.name for f in dataclasses.fields(MLXHarnessRLConfig)}
    own = step.options.model_dump(exclude_unset=True, exclude={"model"})
    merged = {k: v for k, v in (known | own).items() if k in names and v is not None}
    try:
        return MLXHarnessRLConfig(model=recipe.model, seed=recipe.run.seed, **merged)
    except ValueError as exc:
        raise flow.refusal(step, f"cannot train with this: {exc}.") from None


def _recorded(run: Run, step: StepSpec, size: int) -> tuple[list[Any], str]:
    target = run.scope(step)
    traces = run.take(step, ("traces",))
    named = [
        traces and traces.path,
        run.data_input(step),
        *(step.asked(n) for n in ("episodes", "traces", "dataset")),
    ]
    source = next((str(n) for n in named if n), None)
    if source is None:
        return [], target
    path = Path(source).expanduser()
    if not path.exists():
        raise flow.refusal(step, f"cannot find its episodes: {path} does not exist.")
    rows = (
        [
            r
            for r in iter_rows(path)
            if isinstance(r, Mapping) and {"prompt_ids", "completion_ids"} <= set(r)
        ]
        if path.is_file() and path.suffix.lower() == ".jsonl"
        else []
    )
    if rows:
        episodes = [
            {
                **r,
                "correctness": float(r.get("correctness", r.get("reward", 0.0))),
                "group_id": str(r.get("group_id") or r.get("task_id") or "default"),
                "episode_id": str(r.get("episode_id") or f"ep_{i}"),
            }
            for i, r in enumerate(rows)
        ]
        labels = [(r.get("acl_scope"), r.get("weight_eligible")) for r in rows]
    else:
        trs = common.recorded_runs(step, path, target)
        episodes = [
            {
                "prompt_ids": turn.prompt_token_ids,
                "completion_ids": turn.token_ids,
                "old_logprobs": turn.logprobs,
                "correctness": float(tr.passed is True if tr.reward is None else tr.reward),
                "n_tool_calls": sum(len(t.tool_calls) for t in tr.turns),
                "episode_id": tr.trace_id,
                "segment_idx": seg,
                "group_id": tr.task_id or tr.trace_id,
            }
            for tr in trs
            for seg, turn in enumerate(
                t for t in tr.turns if t.role == "assistant" and t.prompt_token_ids and t.token_ids
            )
        ]
        labels = [(tr.acl_scope, tr.weight_eligible) for tr in trs]
    default = common.unlabelled_scope(step, target)
    scope = common.scope_of_rows(step, labels, default, target, path, unlabelled=default)
    return [episodes[i : i + size] for i in range(0, len(episodes), size)], scope


def _train_live(
    run: Run, step: StepSpec, environment: str, split: Any | None, trainer: Any, out: Path
) -> dict[str, Any]:
    from mlx_lm.sample_utils import make_sampler

    env = load_environment(environment)
    tasks = [t for t in env.tasks() if split is None or t.task_id in split.train_ids]
    if not tasks:
        raise flow.refusal(step, f"found no eligible training tasks in {environment!r}.")
    o = step.options
    cap = min(256, max(16, trainer.config.max_seq_len // 4))
    longest = o.max_completion_tokens or o.max_output_tokens or cap
    sampler = make_sampler(temp=float(step.asked("temperature", 1.0)), top_p=o.top_p)
    last: dict[str, Any] = {}
    for i in range(max(1, int(step.asked("steps", len(tasks))))):
        task = tasks[i % len(tasks)]
        name = str(task.task_id or f"task_{i}")
        trainer.model.eval()
        batch = [
            ep
            for n in range(trainer.config.group_size)
            for ep in _played(trainer, env, task, f"step{i}_{name}_g{n}", name, longest, sampler)
        ]
        last = trainer.train_step(batch, out_dir=out).to_dict()
        if (run.dir / flow.STOP_FILE).exists():
            break
    return last


def _played(
    trainer: Any, env: Any, task: Any, episode_id: str, group: str, longest: int, sampler: Any
) -> list[dict[str, Any]]:
    from mlx_lm import stream_generate

    effort = trainer.config.reasoning_effort
    thinking = None if effort is None else effort != "off"
    encoder = getattr(trainer.tokenizer, "_tokenizer", trainer.tokenizer)
    replies: list[dict[str, Any]] = []

    def reply(messages: list[dict[str, Any]]) -> str | None:
        prompt = render_chat(encoder, messages, tokenize=True, thinking=thinking)
        room = trainer.config.max_seq_len - len(prompt)
        if room < 1:
            return None
        kw = {"prompt": prompt, "max_tokens": min(longest, room), "sampler": sampler}
        said = list(stream_generate(trainer.model, trainer.tokenizer, **kw))
        if said:
            replies.append({"prompt_ids": prompt, "completion_ids": [int(p.token) for p in said]})
        return "".join(p.text for p in said)

    reward, calls = play_task(env, task, reply)
    finite = math.isfinite(reward)
    shared = {"n_tool_calls": calls, "ok": finite, "episode_id": episode_id, "group_id": group}
    n = len(replies) - 1
    return [
        {**r, **shared, "segment_idx": i, "correctness": reward if finite and i == n else 0.0}
        for i, r in enumerate(replies)
    ]
