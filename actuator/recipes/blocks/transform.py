"""Blocks that change a model's weights, combine several models or adapters, or tune GPU kernels."""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import Field

from actuator.actuators import quantize
from actuator.compress.eora import recover_eora
from actuator.compress.soft_prompt import DEFAULT_MIN_REMAINING_CONTEXT, compose_soft_prompts
from actuator.doors import mergekit
from actuator.doors.adapters import compose
from actuator.harness.contracts import reasoning_effort_for
from actuator.harness.refine import RolloutInfraFailure, check_infra_failures
from actuator.kernels.run import KernelOptOptions, run as run_kernels
from actuator.recipes.blocks import _common as common
from actuator.recipes.blocks.coopt import task_means
from actuator.recipes.blocks.harness import Arena, Plays, step_split, trained_reasoning
from actuator.recipes.blocks.train_step import compile_step
from actuator.recipes.pipeline import state, types as flow
from actuator.recipes.pipeline.state import Artifact, Outcome, Run, key_of, same_ref
from actuator.recipes.schema.fields import (
    Count,
    Names,
    Number,
    Share,
    Text,
    Whole,
    checked,
    setting,
)
from actuator.recipes.schema.options import File, Options, Paths, Unread, one_of, only
from actuator.recipes.stages import StepSpec
from actuator.surgery.run import run_abliterate as edit


class Merges(Options):
    method: one_of("adapter") = setting(
        "adapter", "Folds an adapter into its model.", was=("mode",)
    )


class Converts(Options):
    web_data: File = setting(None, "Plain text to learn from.")
    skip_chat_check: bool = setting(False, "Leave out the check of its conversations.")
    skip_judge: bool = setting(False, "Leave out the comparison with the original.")
    skip_niah: bool = setting(False, "Leave out the check of its long memory.")


class Rotates(Options):
    rotations: Annotated[tuple[one_of("r1", "r2"), ...], Field(min_length=1), Names] = setting(
        ("r1", "r2"), "Between layers (`r1`), and of each attention head (`r2`)."
    )
    transform_type: one_of("hadamard", "random-hadamard") = setting("hadamard", "Kind of rotation.")
    block_size: one_of("auto") | Count = setting("auto", "Size of its blocks.")
    strip_quantization_config: only(
        True,
        "rotate_strip_quantization_config_required",
        "rotated checkpoints are always written as unquantized 16-bit weights",
    ) = setting(True, "Always strips quantization config when saving rotated 16-bit weights.")


class Prunes(Options):
    method: one_of("reap") = setting("reap", "How experts are chosen.")
    keep_ratio: Annotated[Number, Field(gt=0, lt=1)] = setting(
        0.75, "Share of the experts that stays."
    )
    calibration_samples: Count = setting(512, "Rows that are read.")
    calibration_mode: one_of("full", "assistant-dense") = setting(
        "full", "Which words of the rows count."
    )
    calibration_mix: Share = setting(0.3, "Share of your rows beside general text.")


class CalibratesSparseAttention(Options):
    method: one_of("duo_heads") = setting("duo_heads", "Head calibration method.")
    sparsity: Annotated[Number, Field(gt=0.0, lt=1.0)] = setting(0.5, "Streaming head share.")
    sink_tokens: Whole = setting(16, "Leading sink tokens per streaming head.")
    window_size: Count = setting(256, "Local sliding window tokens per streaming head.")
    steps: Count = setting(100, "Gate optimization steps.")
    max_seq_len: Count = setting(1024, "Sequence length per step.")
    lr: Annotated[Number, Field(gt=0.0)] = setting(0.05, "Gate optimizer learning rate.")
    reg_weight: Annotated[Number, Field(ge=0.0)] = setting(0.05, "Sparsity penalty weight.")


class Repairs(Options):
    against: Text | None = setting(None, "The 16-bit model it was quantized from.")
    calibration_samples: Count = setting(128, "Rows that are read.")


class ComposesPrompts(Options):
    bundles: Paths = setting((), "Soft prompts to join.")
    max_model_len: Count | None = setting(None, "Longest text the model reads.")
    min_remaining_context: Whole = setting(
        DEFAULT_MIN_REMAINING_CONTEXT, "Tokens that must stay free."
    )
    expected_base_model: Text | None = setting(None, "Model they must have been made for.")
    expected_base_model_fingerprint: Text | None = setting(None, "Its fingerprint.")
    config_file: File = setting(None, "Its config.json.", was=("model_config",))


class ComposesAdapters(Plays):
    adapters: Paths = setting((), "Adapters to join.")
    method: Text | None = setting(None, "How they are joined.", was=("combination_type",))
    svd_rank: Count | None = setting(None, "Rank of the joined adapter.")
    max_lora_rank: Count | None = setting(None, "Largest rank it may have.")
    pairwise_max_cosine: Share | None = setting(None, "How alike two of them may be.")
    weight: float = setting(0.5, "Share of the first.")
    weights: tuple[float, ...] | None = setting(None, "Share of each; else the same of all.")
    tune_weights_on_dev: bool = setting(False, "Try several shares on dev tasks.")
    dev_k_attempts: Count = setting(1, "Tries of each dev task.")
    allow_rslora_rescale: Unread = setting(
        None, "rsLoRA scaling is folded automatically when composing adapters."
    )


def _shares(value: Any) -> None:
    numbers = value if isinstance(value, (list, tuple)) else [value]
    finite = all(type(n) in (int, float) and math.isfinite(n) for n in numbers)
    pair = len(numbers) == 2 and min(numbers) >= 0 and sum(numbers) > 0
    if not finite or not (len(numbers) == 1 or pair):
        raise ValueError("it takes one finite number, or two that are not negative and not both 0")


class MergesModels(Options):
    config: File = setting(None, "A mergekit plan of your own.")
    base_model: File = setting(None, "Model to merge with.")
    method: Text = setting("linear", "How they are merged, such as `linear` or `slerp`.")
    weight: Annotated[Any, checked(_shares)] = setting(
        0.5, "Share of the trained model, or one of each.", was=("weights",)
    )


def _merged(source: Artifact, path: str | Path, metrics: Mapping[str, Any]) -> Outcome:
    return Outcome([source.makes("merged", Path(path))], metrics, detail=str(path))


def run_merge_base(run: Run, step: StepSpec, out: Path) -> Outcome:
    keys = ("model", "source", "input")
    named = step.options.model or (None if run.adapter else run.pipeline.model)
    source = run.source(step, ("adapter",), keys, named=named, newest=run.adapter)
    if source is None or source.path is None:
        raise flow.refusal(step, "has no LoRA adapter to merge.", "missing_step_input")
    if (source.path / "receipt.json").is_file() and not quantize.is_adapter(source.path):
        found = quantize.select_run_adapter(source.path)
        if found is None:
            raise flow.refusal(
                step, f"found no LoRA adapter inside {source.path}.", "missing_step_input"
            )
        source = replace(source, path=found, run_dir=source.path)
    if run.baseline is None:
        run.set_baseline(flow.pinned_base_ref(source.path, run.pipeline.model))
    quantize.run_adapter(source.path, export_anyway=run.opts.export_anyway)
    home = source.path.parent
    if source.run_dir is None and (home / "receipt.json").is_file():
        source = replace(source, run_dir=home)
    merged = quantize.merged(source.run_dir, source.path, out / "model")
    metrics = {"source_adapter": str(source.path), "reference_16bit": run.reference_16bit}
    return _merged(source, merged, metrics)


def run_convert(run: Run, step: StepSpec, out: Path) -> Outcome:
    """RADLADS: turn a dense model into a hybrid one with Gated DeltaNet layers, and check it."""
    from actuator.cli.sdk import convert  # names a conversion's options as a recipe does

    source = run.weights_16bit(step)
    on_hub = quantize.is_hub_repo_id(source.ref)
    model = source.ref if on_hub else str(common.weights_folder(run, source))
    folder = out / "conversion"
    opts = {k: v for k, v in step.config.items() if k != "model"}
    done = convert(model, out=folder, eval_data=run.eval_data, **opts)
    if done["exit_code"] >= 128:
        raise flow.refusal(step, f"was interrupted; its checkpoint is in {folder / 'checkpoint'}.")
    manifest = done["manifest"]
    weights = folder / "model"
    if not (weights / "config.json").is_file():
        weights = Path(manifest.get("output_model_dir") or weights)
    held = quantize._conversion_blocked(folder)
    metrics = {
        "preset": step.options.preset,
        "kv_cache_reduction_factor": manifest.get("kv_cache_reduction_factor"),
        "held": held,
        "gates_file": str(folder / "gates.json"),
    }
    made = _merged(source, weights, metrics)
    if held:
        quantize.refuse_held(folder, weights, export_anyway=run.opts.export_anyway)
        failed = (flow.read_json(folder / "gates.json") or {}).get("blocked") or ["own checks"]
        why = f"The converted model did not pass its {' and '.join(failed)}."
        checks = [state.gate_check(n, "regressed", why) for n in failed]
        made.gate = state.gate_verdict("regressed", "regressed", why, checks=checks)
    return made


def run_rotate(run: Run, step: StepSpec, out: Path) -> Outcome:
    source = run.weights_16bit(step)
    chosen = common.chosen(step, "rotations", "transform_type", "block_size")
    common.check_options(run, step, "rotate", chosen, source)
    given = {**chosen, "block_size": None} if chosen["block_size"] == "auto" else chosen
    made = quantize.rotate(common.weights_folder(run, source), out / "model", **given)
    return _merged(source, made.path, chosen)


def run_prune_moe(run: Run, step: StepSpec, out: Path) -> Outcome:
    source = run.weights_16bit(step)
    read = ("method", "keep_ratio", "calibration_samples", "calibration_mode", "calibration_mix")
    chosen = common.chosen(step, *read)
    rows = common.calibration_file(run, step, source, named=run.data_input(step, calibration=True))
    data = {"calibration_data": rows} if rows else {}
    common.check_options(run, step, "prune_moe", {**chosen, **data}, source)
    made = quantize.prune(common.weights_folder(run, source), out / "model", **chosen, **data)
    before = source.pre_prune or source.ref
    pruned = Artifact("merged", Path(made.path), run_dir=source.run_dir, pre_prune=before)
    return Outcome([pruned], {**chosen, "pre_prune_reference": before}, detail=str(made.path))


def run_calibrate_sparse_attention(run: Run, step: StepSpec, out: Path) -> Outcome:
    """Calibrate per-head DuoAttention sparsity on frozen 16-bit weights."""
    from actuator.adapters.loading import LoadSpec, load
    from actuator.adapters.sparse_attn import calibrate_duo_heads
    from actuator.surgery.prompts import read_prompts

    src = run.weights_16bit(step)
    rows = common.calibration_file(run, step, src, named=run.data_input(step, calibration=True))
    m = load(LoadSpec(str(common.weights_folder(run, src)), dtype="auto", device="auto"))
    path = out / "sparse_head_profile.json"
    texts = read_prompts(Path(rows)) if rows else None
    p = calibrate_duo_heads(m.model, m.tokenizer, path, texts, step.options.model_dump())
    met = {k: p[k] for k in ("method", "weights_digest", "actual_sparsity")} | p["metrics"]
    return Outcome([Artifact("sparse_profile", path, run_dir=src.run_dir)], met, detail=str(path))


def run_recover_eora(run: Run, step: StepSpec, out: Path) -> Outcome:
    """Fit an EoRA adapter that wins back what quantizing cost, against the 16-bit weights."""
    keys = ("model", "quantized", "source", "input")
    o = step.options
    source = run.source(step, ("vllm",), keys, named=o.model, newest=run.latest("vllm"))
    if source is None:
        raise flow.refusal(step, "requires an upstream quantized artifact.", "compat_conflict")
    against = o.against or ""
    if against.startswith("$"):
        against = run.resolve(step, "against", against, ("merged",)).ref
    against = against or source.source_16bit or ""
    if not against:
        why = f"needs `config.against`, the 16-bit model {source.ref} was quantized from."
        raise flow.refusal(step, why, "compat_conflict", quantized_target=source.ref)
    chosen = common.chosen(step, "method", "rank", "tikhonov")
    rows = common.calibration_file(run, step, source, named=run.data_input(step, calibration=True))
    found = recover_eora(
        source.ref,
        against=against,
        out=out / "adapter",
        calibration_data=rows,
        max_samples=o.calibration_samples,
        max_seq_len=o.max_seq_len,
        export_anyway=run.opts.export_anyway,
        **chosen,
    )
    path = Path(str(found.get("adapter_path") or out / "adapter"))
    told = ("quantized_digest", "layers_recovered", "mean_error_reduction", "receipt_path")
    metrics = {**chosen, "reference_16bit": against, **{k: found.get(k) for k in told}}
    made = Artifact("adapter", path, run_dir=source.run_dir, source_16bit=against)
    return Outcome([made], metrics, detail=str(path))


def run_kernel_opt(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    families = o.target_families
    action = o.action
    if not action and "candidate" in step.config and (o.op_family or families):
        action = "optimize"
    elif not action:
        action = "bench" if o.candidates_dir or o.list_tasks else "profile"
    kit = run.take(step, ("serving_kit",), ("source",))
    given = {
        **step.config,
        "action": action,
        "model": str(o.model or run.pipeline.model or ""),
        "model_sha": step.config.get("model_sha") or run.pipeline.model or "default",
        "families": o.families or families or None,
        "target_families": families,
        "op_family": o.op_family or (families[0] if len(families) == 1 else ""),
        "source": str((kit and kit.path) or Path(o.source or out).expanduser()),
    }
    known = {f.name for f in dataclasses.fields(KernelOptOptions)}
    done = run_kernels(KernelOptOptions(**{k: given[k] for k in given if k in known}), out)
    code = done.facts["exit_code"]
    sealed = done.artifacts.get("serving_kit")
    metrics = {k: done.facts.get(k) for k in ("exit_code", "action", "backend")}
    if code != 0 or (action == "export-kit" and sealed is None):
        error = f"Kernel optimization step {step.id!r} failed (rc={code})."
        return Outcome(metrics=metrics, path=out, status="failed", error=error)
    made = Artifact("kernel_opt", done.files.get("result", out))
    if sealed:
        made = Artifact("serving_kit", sealed)
    return Outcome([made], metrics, detail="kernel_opt")


# --- abliterate: refusal or topic directions edited out of the weights ---


def run_abliterate(run: Run, step: StepSpec, out: Path) -> Outcome:
    newest = run.adapter or run.active
    source = run.source(
        step, ("merged", "adapter"), ("model",), named=step.asked("model"), newest=newest
    )
    if source is not None and source.kind not in ("adapter", "merged"):
        raise flow.refusal(
            step,
            f"cannot run on {source.ref} ({source.kind}).",
            "artifact_kind_mismatch",
            active_kind=source.kind,
        )
    base = source if source and source.kind == "merged" else None
    start = {"init_adapter_path": source.path} if source and not base else {}
    compiled = compile_step(run, step, base, **start)
    asked = compiled.transform.surgery
    metrics = {k: getattr(asked, k) for k in ("method", "mode", "output")}
    run.set_baseline(flow.with_revision(compiled.model, compiled.model_args.get("revision")))
    source = source or run.use(run.at(compiled.model))
    folder = common.weights_folder(run, source)
    if source.kind == "adapter":
        home = folder.parent if (folder.parent / "receipt.json").is_file() else None
        folder = quantize.merged(home, folder, out / "pre-surgery-merged")
    heretic = asked.method == "heretic"
    chosen = asked.model_dump(exclude_unset=True, exclude={*metrics, "gate_behavior", "params"})
    env = (
        {
            f"HERETIC_{str(k).upper()}": v if isinstance(v, str) else json.dumps(v)
            for k, v in asked.params.items()
        }
        if heretic
        else {}
    )
    with flow.scoped_env(**env):
        done = edit(
            folder,
            out,
            engine="heretic" if heretic else "actuator",
            method="spellbreaker" if asked.method == "spellbreaker" else "orthogonal",
            mode=asked.mode,
            output=asked.output,
            data=None if heretic else compiled.transform.dataset,
            **chosen,
        )
    for k in ("topic_objective", "heal"):
        if done.get(k) is not None and (k != "topic_objective" or done[k]):
            metrics[k] = done[k]
    made = source.makes(asked.output, Path(str(done.get("artifact") or out)))
    return Outcome([made], metrics)


# --- Combining what several steps trained: soft prompts, LoRA adapters and whole models ---


_NOT_ADAPTERS = ("split", "qualified_split", "dataset", "data")


def run_soft_prompt_compose(run: Run, step: StepSpec, out: Path) -> Outcome:
    o = step.options
    kinds = ("cartridge_bundle", "bundle")
    given = [run.resolve(step, key, ref, kinds) for key, ref in step.inputs.items()]
    given += [run.at(path) for path in o.bundles]
    for bundle in given:
        run.use(replace(bundle, acl=bundle.acl or "restricted:unknown"))
    target = out / "cartridge_bundle"
    names = ("expected_base_model", "expected_base_model_fingerprint")
    limits = common.chosen(step, "max_model_len", "min_remaining_context", *names)
    summary = compose_soft_prompts(
        [bundle.path for bundle in given], out_dir=target, model_config=o.config_file, **limits
    )
    common.stamp_bundle_acl(target, run.scope(step))
    detail = f"composed {len(given)} soft prompts ({summary['num_prefix_tokens']} tokens)"
    return Outcome([Artifact("cartridge_bundle", target, run_dir=out)], summary, detail=detail)


def run_adapter_compose(run: Run, step: StepSpec, out: Path) -> Outcome:
    """``lora_soup`` and ``super_adapter``: several adapters as one, with weights given or tuned."""
    o = step.options
    adapters = [
        run.resolve(step, key, ref, ("adapter",))
        for key, ref in step.inputs.items()
        if key_of(key) not in _NOT_ADAPTERS and not str(ref).endswith(".qualified_split")
    ] or [run.use(run.at(path)) for path in o.adapters]
    count = len(adapters)
    if step.kind == "super_adapter":
        weights: Any = o.weight
        mixes = {f"w={w:.2f}": w for w in (weights, 0.25, 0.5, 0.75)}
        key = "weight"
    else:
        even = [1.0 / count] * count
        weights = even if o.weights is None else [*o.weights]
        most = 0.5 if count > 2 else 0.75
        rest = (1.0 - most) / max(1, count - 1)
        tilted = [[most if i == j else rest for j in range(count)] for i in range(count)]
        tilted = tilted[::-1] if count == 2 else tilted  # of two, a tie goes to the later one
        mixes = {",".join(f"{w:.2f}" for w in mix): mix for mix in (even, *tilted)}
        key = "weights"
    how = common.chosen(step, "method", "svd_rank", "max_lora_rank")
    how["target_acl_scope"] = run.scope(step)
    combine = functools.partial(compose, [a.path for a in adapters], mode=step.kind, **how)
    reasoning = trained_reasoning(adapters)
    tuned: dict[str, Any] = {}
    if o.tune_weights_on_dev:
        cands = [functools.partial(combine, weights=m) for m in mixes.values()]
        scores, shared = _dev_scores(run, step, out, reasoning, cands)
        weights = list(mixes.values())[scores.index(max(scores))]
        tuned = {
            "tuned_dev_scores": dict(zip(mixes, (round(s, 4) for s in scores), strict=True)),
            "tuned_dev_tasks_compared": shared,
            f"tuned_{key}": weights,
        }
    done = combine(weights=weights, out_dir=out / "adapter")
    trained_in = {adapter.run_dir for adapter in adapters}
    run_dir = trained_in.pop() if len(trained_in) == 1 else None
    made = Artifact("adapter", out / "adapter", run_dir=run_dir, reasoning=reasoning)
    summary = {name: done[name] for name in ("effective_rank", "max_abs_cosine", "warnings")}
    return Outcome([made], summary | tuned, detail=f"rank={done['effective_rank']}")


def _dev_scores(
    run: Run,
    step: StepSpec,
    out: Path,
    reasoning: Mapping[str, Any] | None,
    candidates: Sequence[Callable[..., Any]],
) -> tuple[list[float], int]:
    """How each candidate mix of the adapters scores on the split's dev tasks, averaged over the
    tasks scored for all of them, and how many those are."""
    split = step_split(run, step, "dev_ids")
    effort = reasoning_effort_for(reasoning)
    arena = Arena.open(run, step, out, split.dataset, split.dev_ids, effort=effort)
    attempts = step.options.dev_k_attempts
    scores: list[dict[str, float]] = []
    returned: list[Any] = []
    for i, combine in enumerate(candidates):
        folder = out / f"_tune_cand_{i}"
        combine(out_dir=folder)
        found: dict[str, float] = {}
        try:
            with arena.serving(folder, f"tune-{i}") as model:
                for j, target in enumerate(arena.targets):
                    seed = run.pipeline.run.seed + 30011 + i * 1009 + j * 101
                    how = {"seed": seed, "attempts": attempts, "stride": 0}
                    group = f"tune_dev:{i}:{target.name}"
                    played = arena.play(target, split.dev_ids, model, group=group, **how)
                    found |= {f"{target.name}:{t}": s for t, s in task_means(played).items()}
                    returned += played
            # Judged over every mix so far: one mix alone is too few rollouts to tell.
            check_infra_failures(returned, what="tuning adapter mix on dev tasks")
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        scores.append(found)
    shared = set(scores[0]).intersection(*scores[1:])
    if not shared:
        raise RolloutInfraFailure(
            "No tuning task was scored for every candidate mix of the adapters.",
            code="refused",
            facts={"candidates": len(scores)},
        )
    averages = [math.fsum(found[task] for task in shared) / len(shared) for found in scores]
    return averages, len(shared)


def run_mergekit(run: Run, step: StepSpec, out: Path) -> Outcome:
    """Merge whole models with mergekit: its own config, or the trained model onto its base."""
    o = step.options
    own = o.config
    source = run.weights_16bit(step)
    base = o.base_model or run.baseline
    target = out / "model"
    if own is None:
        if same_ref(base) == same_ref(source.ref):
            raise flow.refusal(step, "has one model: name the one to merge with in base_model.")
        mergekit.merge_onto(
            common.weights_folder(run, run.at(base)),
            common.weights_folder(run, source),
            target,
            method=o.method,
            weight=_share(o.weight),
        )
    else:
        file = Path(str(own)).expanduser()
        if isinstance(own, Mapping):
            file = out / "merge.yaml"
            file.write_text(yaml.safe_dump(dict(own), sort_keys=False), encoding="utf-8")
        mergekit.merge(file, target)
    made = Artifact("merged", target, run_dir=source.run_dir)
    return Outcome([made], {"method": "config" if own else o.method}, detail=str(target))


def _share(given: Any) -> float:
    """How much of the trained model a merge keeps: its share, or one of each model."""
    numbers = given if isinstance(given, (list, tuple)) else (given,)
    return float(numbers[0] if len(numbers) == 1 else numbers[1] / sum(numbers))
