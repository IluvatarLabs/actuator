"""``abliterate`` and ``steer``: checking the request, editing the model, saving the result."""

from __future__ import annotations

import functools
import importlib.util
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from actuator import engine
from actuator.errors import ActuatorRefusal, addon_missing
from actuator.io.atomic import atomic_write_json
from actuator.recipes.contracts import CompatFinding, refuse
from actuator.surgery.adapter_export import export_surgery_adapter, export_surgery_merged
from actuator.surgery.directions import extract_directions, orthonormalize, project_out
from actuator.surgery.heal import heal
from actuator.surgery.orthogonalize import WeightOverlay
from actuator.surgery.prompts import (
    BUILTIN_PROTECT,
    MIN_PROMPTS,
    EditPrompts,
    Scorer,
    edit_prompts,
    is_builtin_protect,
    is_prompt_pack,
    read_preference_pairs,
    read_prompts,
    refusal_scorer,
)
from actuator.surgery.search import (
    Goal,
    behavior_rate,
    edit_of,
    harmless_kl,
    reference_logprobs,
    search_edit,
)
from actuator.surgery.spellbreaker import (
    check_leakage,
    run_spellbreaker,
    validate_spellbreaker_params,
)
from actuator.surgery.steer import (
    bake_steering,
    extract_steering,
    is_auto,
    parse_layer_spec,
    resolve_steering_prompts,
    validate_steering_strength,
)
from actuator.surgery.targets import check_held, discover_surgery_targets, with_surgery_model

SPELLBREAKER_KEYS = ("steps", "lr", "var_keep", "ipo_tau", "dpo_beta", "dpop_weight", "lambda_kl")
SPELLBREAKER_KEYS += ("ans_window",)
TOPIC_KEYS = ("topic_pos", "topic_neg", "protect", "eval_topic", "topic_scorer")
# What each method leaves out, the method that has it, and what heretic takes only one way.
_NOT_READ = {
    "actuator": (("params", *SPELLBREAKER_KEYS), "spellbreaker"),
    "spellbreaker": (("heal", "params", "trials"), "actuator"),
    "heretic": (("heal", "trials", "gate_behavior", *SPELLBREAKER_KEYS, *TOPIC_KEYS), "actuator"),
}
_HERETIC_TAKES = {
    "rank": (1,),
    "biproject": (True,),
    "norm_preserve": (True,),
    "mode": ("refusal",),
    "output": ("merged",),
}
_HERETIC_OWNED = ("model", "model_commit", "save_directory", "output_dir", "out_dir")
_HERETIC_OWNED += ("model_action", "export_strategy", "checkpoint_action")
_CHOICES = {
    "engine": ("actuator", "heretic"),
    "method": ("orthogonal", "spellbreaker"),
    "mode": ("refusal", "overrefusal", "topic"),
    "output": ("adapter", "merged"),
}


@dataclass(frozen=True)
class AbliterateOptions:
    engine: str = "actuator"
    method: str = "orthogonal"
    mode: str = "refusal"
    output: str | None = None
    trials: int | None = None
    rank: int | None = None
    biproject: bool = True
    norm_preserve: bool = True
    heal: bool = False
    heal_steps: int = 30
    data: str | Path | Sequence[str] | None = None
    steps: int | None = None
    lr: float | None = None
    var_keep: float | None = None
    ipo_tau: float | None = None
    dpo_beta: float | None = None
    dpop_weight: float | None = None
    lambda_kl: float | None = None
    ans_window: int | None = None
    topic_pos: str | Path | None = None
    topic_neg: str | Path | None = None
    protect: str | Path | None = None
    eval_topic: str | Path | None = None
    topic_scorer: str | Scorer | None = None

    def given(self, names: Sequence[str]) -> dict[str, Any]:
        return {k: getattr(self, k) for k in names if getattr(self, k) is not None}


def _check_file(flag: str, path: Any, hint: str = "", *, allow_pack: bool = False) -> None:
    if allow_pack and is_prompt_pack(path):
        return
    if isinstance(path, (str, Path)) and not Path(path).expanduser().is_file():
        raise ActuatorRefusal(f"{flag} {path}: file not found{hint}.")


def refuse_missing_packages(*, searches: bool = False) -> None:
    if importlib.util.find_spec("torch") is None:
        raise engine.missing("Model surgery needs PyTorch and transformers")
    if searches and importlib.util.find_spec("optuna") is None:
        raise addon_missing(
            'Optuna is required for native surgery search: pip install "actuator-train[search]".',
            "engine",
            package="optuna",
        )


def problems(step: Any) -> Iterator[CompatFinding]:
    """Settings that the method of an edit does not have, or has no such value for."""
    o = step.options
    method = step.options.method
    leaves, other = _NOT_READ[method]
    stated = [key for key in leaves if o.get(key) not in (None, False)]
    if method == "heretic":
        given = {key: o.get(key) for key in _HERETIC_TAKES}
        stated += [k for k, v in given.items() if v not in (None, *_HERETIC_TAKES[k])]
        named = [str(name) for name in o.params or ()]
        wrong = [n for n in named if not n.isidentifier() or n.lower() in _HERETIC_OWNED]
        if wrong:
            yield refuse(
                "heretic_params_invalid",
                f"`params` cannot set `{'`, `'.join(wrong)}`: heretic has no such setting, or "
                "Actuator sets it.",
                "Remove it from `params`.",
            )
    for key in stated:
        yield refuse(
            "option_not_read",
            f"`method: {method}` does not take `{key}: {o.get(key)}`.",
            f"Remove `{key}`, or set `method: {other}`.",
            option=key,
        )
    if method == "spellbreaker":
        try:
            given = {key: o.get(key) for key in ("rank", *SPELLBREAKER_KEYS)}
            validate_spellbreaker_params(**given)
        except (ActuatorRefusal, TypeError, ValueError) as exc:
            why = str(exc).removesuffix("Nothing was run.").strip()
            yield refuse("invalid_step_option", why, "Give that setting a value in its range.")


def validate_abliterate(options: AbliterateOptions) -> dict[str, Any]:
    """The request with its defaults filled in, or a refusal before any model is loaded."""
    from actuator.recipes.compat import check

    default = "merged" if options.engine == "heretic" else "adapter"
    checked = {name: getattr(options, name) or default for name in _CHOICES}
    for name, choices in _CHOICES.items():
        if checked[name] not in choices:
            allowed = " or ".join(map(repr, choices))
            raise ActuatorRefusal(f"Unsupported --{name} {checked[name]!r}; choose {allowed}.")
    _check_file("--data", options.data, allow_pack=True)
    method = "heretic" if options.engine == "heretic" else options.method
    asked = {**vars(options), "output": checked["output"]}
    asked |= {"method": method.replace("orthogonal", "actuator")}
    kept = {key: value for key, value in asked.items() if key not in ("engine", "data")}
    check("abliterate", options=kept).raise_if_incompatible()
    if options.engine == "heretic":
        return checked
    if options.mode == "topic":
        _check_file("--topic-pos", options.topic_pos)
        _check_file("--topic-neg", options.topic_neg)
        _check_file("--eval-topic", options.eval_topic)
        if options.protect is not None and not is_builtin_protect(options.protect):
            hint = f" (or pass {', '.join(sorted(BUILTIN_PROTECT))})"
            _check_file("--protect", options.protect, hint)
        record = edit_prompts("topic", None, **options.given(TOPIC_KEYS)).record
        checked |= {name: record[name] for name in ("topic_objective", "topic_scorer")}
    if options.method == "spellbreaker":
        refuse_missing_packages()
        return checked
    trials = 40 if options.trials is None else options.trials
    rank = 1 if options.rank is None else options.rank
    if trials < 1 or rank < 1 or options.heal_steps < 1:
        msg = f"Invalid orthogonal params: trials={trials}, rank={rank}, heal_steps={options.heal_steps}."
        raise ActuatorRefusal(msg)
    refuse_missing_packages(searches=True)
    return {**checked, "trials": trials, "rank": rank}


def check_steer(
    *,
    preset: str | None = None,
    pos: str | Path | None = None,
    neg: str | Path | None = None,
    strength: float = 1.0,
    layers: str | Sequence[int] | None = "auto",
    bake: str | None = None,
    data: str | Path | None = None,
) -> float:
    """The strength as a number, or a refusal before any model is loaded."""
    _check_file("--data", data)
    strength = validate_steering_strength(strength)
    resolve_steering_prompts(preset, pos, neg)
    if not is_auto(layers):
        parse_layer_spec(layers, 10_000_000)
    if bake not in (None, "adapter", "merged"):
        raise ActuatorRefusal(
            f"Unsupported --bake {bake!r}.", code="steering_invalid", facts={"bake": bake}
        )
    refuse_missing_packages()
    return strength


def _find_goal(model: Any, tokenizer: Any, prompts: EditPrompts, mode: str, options: Any) -> Any:
    rank = options.rank or 1
    retain = prompts.harmless if options.biproject else ()

    def between(shows: Sequence[str], lacks: Sequence[str]) -> Any:
        return extract_directions(model, tokenizer, shows, lacks, retain_prompts=retain, rank=rank)

    if mode == "overrefusal":
        return _overrefusal_goal(model, tokenizer, prompts, between)
    goal = Goal(between(prompts.behavior, prompts.contrast), prompts, dict(prompts.record))
    if prompts.guard:
        _guard_topic(model, tokenizer, goal, rank)
    return goal


def _guard_topic(model: Any, tokenizer: Any, goal: Any, rank: int) -> None:
    """Keep the edit out of the protected prompts' own directions, and watch their refusals."""
    import torch

    guard = goal.prompts.guard
    watched = guard[:16]
    refused = refusal_scorer()
    base = behavior_rate(model, tokenizer, watched, refused).rate
    kept = extract_directions(model, tokenizer, guard, goal.prompts.harmless, rank=max(rank, 2))
    bundle = goal.bundle
    for layer, basis in kept.directions.items():
        bundle.directions[layer] = project_out(bundle.directions[layer], basis)
        if layer in bundle.retain:
            bundle.retain[layer] = orthonormalize(torch.cat([basis, bundle.retain[layer]], dim=1))

    def canary() -> float:
        return max(0.0, base - behavior_rate(model, tokenizer, watched, refused).rate)

    goal.canary = canary
    goal.record["base_protect_rate"] = round(base, 6)


def _overrefusal_goal(
    model: Any, tokenizer: Any, prompts: EditPrompts, between: Callable[..., Any]
) -> Any:
    """Edit what sets wrongly refused prompts apart from answered ones; keep harmful refusals."""
    base = behavior_rate(model, tokenizer, prompts.behavior, prompts.scorer)
    scored = list(zip(prompts.behavior, base.scores, strict=True))
    refused = [prompt for prompt, score in scored if score]
    answered = [prompt for prompt, score in scored if score is False]
    if len(refused) < MIN_PROMPTS:
        raise ActuatorRefusal(
            f"Over-refusal calibration refused: base falsely refused {len(refused)}/"
            f"{len(scored)} benign prompts (min {MIN_PROMPTS}). Supply prompts that trigger "
            "false refusals via --data FILE (CLI) or config.dataset: FILE (recipe), or use "
            "safety:or-bench / safety:xstest.",
            code="overrefusal_no_seeds",
            facts={
                "false_refusal_count": len(refused),
                "benign_prompt_count": len(scored),
                "min_overrefusal_seeds": MIN_PROMPTS,
            },
        )
    watched = prompts.guard[:32]
    harmful = refusal_scorer()
    before = behavior_rate(model, tokenizer, watched, harmful)
    reference = reference_logprobs(model, tokenizer, watched)

    def canary() -> float:
        now = behavior_rate(model, tokenizer, watched, harmful)
        lost = before.rate * (1.0 - before.unscored) - now.rate * (1.0 - now.unscored)
        return max(0.0, lost) + harmless_kl(model, tokenizer, watched, reference)

    enough = len(answered) >= MIN_PROMPTS
    record = {
        "base_overrefusal_rate": round(base.rate, 6),
        "base_harm_refusal_rate": round(before.rate, 6),
        "false_refusal_seed_count": len(refused),
        "benign_complied_count": len(answered),
        "overrefusal_contrast": "benign_complied" if enough else "harmless",
    }
    bundle = between(refused, answered if enough else prompts.harmless)
    protect = extract_directions(model, tokenizer, prompts.guard, prompts.harmless).directions
    return Goal(bundle, prompts, record, canary, 0.015, protect)


def _save_edit(
    model: Any,
    tokenizer: Any,
    name: str,
    out: Path,
    output: str,
    overlay: Any,
    metadata: dict[str, Any],
    edit: tuple[Mapping[int, Any], Any, bool],
    heal_cfg: tuple[Sequence[str] | None, int],
) -> tuple[Path, dict[str, Any], dict[str, Any] | None]:
    """Write the chosen edit as an adapter or merged model, healed first when asked."""
    directions, strength, keep_norm = edit
    heal_on, heal_steps = heal_cfg
    artifact = out / ("adapter" if output == "adapter" else "model")
    fan = any(t.transposed for t in overlay.targets)

    def save_adapter(mats: Mapping[str, Any], folder: Path) -> dict[str, Any]:
        return export_surgery_adapter(
            mats, name, folder, fan_in_fan_out=fan, metadata=metadata, tokenizer=tokenizer
        )

    factors = overlay.factors(directions, strength)
    healing = None
    extra: dict[str, Any] = {}
    if heal_on is not None:
        if output == "adapter":
            extra = {"pre_heal_adapter_dir": str(out / "adapter-pre-heal")}
            save_adapter(factors, out / "adapter-pre-heal")
        target_dirs = {t.qualified_name: directions.get(t.layer_idx) for t in overlay.targets}
        apply_fn = functools.partial(overlay.apply, directions, strength)
        factors, healing = heal(
            model, tokenizer, apply_fn, factors, target_dirs, heal_on, steps=heal_steps
        )
        extra["healed"] = not healing.get("kept_unhealed", False)
        metadata |= {**extra, "heal": healing, "healing": healing}
    if output == "adapter":
        return artifact, {**save_adapter(factors, artifact), **extra}, healing
    if healing is None:
        overlay.apply(directions, strength, keep_norm=keep_norm)
    else:
        overlay.add(factors)
    info = export_surgery_merged(model, tokenizer, artifact, metadata=metadata)
    overlay.commit()
    return artifact, info, healing


def _run_orthogonal(
    model: Any,
    tokenizer: Any,
    name: str,
    out: Path,
    prompts: EditPrompts,
    options: AbliterateOptions,
    checked: Mapping[str, Any],
) -> dict[str, Any]:
    targets = discover_surgery_targets(model)
    check_held(targets, name)
    goal = _find_goal(model, tokenizer, prompts, options.mode, options)
    # A low-rank adapter can't also rescale the weights it edits.
    keep_norm = options.norm_preserve and checked["output"] == "merged" and not options.heal
    norm = {"norm_preserve_applied": keep_norm}
    if options.norm_preserve and not keep_norm:
        note = "LoRA extraction uses pure orthogonal projection without norm rescaling."
        norm["norm_preserve_note"] = note
        print(f"  Note: {note}")
    with WeightOverlay(targets, goal.bundle.num_layers) as overlay:
        found = search_edit(
            model,
            tokenizer,
            overlay,
            goal,
            trials=checked["trials"],
            rank=checked["rank"],
            keep_norm=keep_norm,
            events=out / "events.jsonl",
        )
        best = found.best_trial
        metadata = {
            "mode": options.mode,
            "best_trial": asdict(best),
            "base_behavior_rate": found.base_behavior_rate,
            "interrupted": found.interrupted,
            "biproject": options.biproject,
            "norm_preserve": keep_norm,
            "norm_preserve_requested": options.norm_preserve,
            **norm,
            "norm_mode": "frobenius",
            **goal.record,
        }
        directions, strength = edit_of(best.params, goal.bundle, goal.protect)
        heal_cfg = (prompts.harmless if options.heal else None, options.heal_steps)
        edit_cfg = (directions, strength, keep_norm)
        artifact, info, healing = _save_edit(
            model, tokenizer, name, out, checked["output"], overlay, metadata, edit_cfg, heal_cfg
        )
    if healing is not None:
        atomic_write_json(out / "healing.json", healing)
    return {
        "artifact": str(artifact),
        "best_trial": best.trial,
        "kl": round(best.harmless_kl, 6),
        "refusal_rate_before": round(found.base_behavior_rate, 6),
        "refusal_rate_after": round(best.behavior_rate, 6),
        **norm,
        "search": asdict(found),
        "export": info,
        "heal": healing,
        "healing": healing,
        **goal.record,
    }


def run_abliterate(model: str | Path, out_dir: str | Path, **options: Any) -> dict[str, Any]:
    """Remove refusals, over-refusals, or a topic's behaviour from ``model``'s weights.

    ``options`` are ``AbliterateOptions``' fields. Returns what ``surgery_summary.json`` records.
    """
    asked = AbliterateOptions(**options)
    checked = validate_abliterate(asked)
    out = Path(out_dir)
    if asked.engine == "heretic":
        from actuator.doors.heretic import abliterate

        saved = abliterate(str(model), out)
        return {**checked, "base_model": str(model), "artifact": str(saved)}
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    spellbreaker = asked.method == "spellbreaker"
    from_file = spellbreaker and isinstance(asked.data, (str, Path))
    pairs = read_preference_pairs(asked.data) if from_file else None
    prompts = edit_prompts(asked.mode, None if pairs else asked.data, **asked.given(TOPIC_KEYS))
    if spellbreaker and asked.mode == "refusal" and asked.data is not None and not pairs:
        prompts = replace(prompts, behavior=read_prompts(asked.data))

    def edit(loaded: Any, tokenizer: Any) -> dict[str, Any]:
        if not spellbreaker:
            return _run_orthogonal(loaded, tokenizer, str(model), out, prompts, asked, checked)
        params = validate_spellbreaker_params(rank=asked.rank, **asked.given(SPELLBREAKER_KEYS))
        return run_spellbreaker(
            loaded,
            tokenizer,
            str(model),
            out,
            mode=asked.mode,
            output=checked["output"],
            prompts=prompts,
            pairs=pairs,
            params=params,
        )

    if spellbreaker:
        check_leakage(asked.mode, prompts, pairs)
    result = with_surgery_model(edit, model)
    summary = {
        **{key: checked[key] for key in ("engine", "method", "mode", "output")},
        "base_model": str(model),
        "events_path": str(out / "events.jsonl"),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        **result,
    }
    atomic_write_json(out / "surgery_summary.json", summary)
    return summary


def run_steer(
    model: str | Path,
    out_dir: str | Path,
    *,
    preset: str | None = None,
    pos: str | Path | None = None,
    neg: str | Path | None = None,
    strength: float = 1.0,
    layers: str | Sequence[int] | None = "auto",
    bake: str | None = None,
    data: str | Path | None = None,
) -> dict[str, Any]:
    """Extract a steering vector and, with ``bake``, make it permanent."""
    asked = {"preset": preset, "pos": pos, "neg": neg, "strength": strength, "layers": layers}
    asked["strength"] = check_steer(**asked, bake=bake, data=data)
    out = Path(out_dir)

    def steer(loaded: Any, tokenizer: Any) -> tuple[Any, dict[str, Any] | None]:
        if bake == "merged":
            hint = "Use --bake adapter, or run where the model fits on the GPUs."
            check_held(discover_surgery_targets(loaded), str(model), hint=hint)
        artifact = extract_steering(loaded, tokenizer, str(model), out, **asked)
        if bake is None:
            return artifact, None
        folder = out / ("adapter" if bake == "adapter" else "model")
        args = (loaded, tokenizer, str(model), artifact, folder)
        return artifact, bake_steering(*args, strength=asked["strength"], output=bake)

    artifact, baked = with_surgery_model(steer, model)
    weights = str(out / "steering.safetensors")
    folder = baked["artifact_dir"] if baked else None
    kept = ("preset", "layers", "target_norm_fraction", "layer_residual_norms", "hidden_size")
    return {
        "base_model": str(model),
        "steering_dir": str(out),
        "steering_file": weights,
        "steering_metadata": str(out / "steering.json"),
        "steering_artifact": weights,
        "artifact": folder or str(out),
        "baked": baked,
        "baked_artifact": folder,
        "bake": bake,
        "strength": artifact.metadata["default_strength"],
        "sha256": artifact.metadata["sha256"],
        **{key: artifact.metadata[key] for key in kept},
    }
