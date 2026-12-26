"""Optuna search for the edit that changes the behaviour most and everything else least."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import model_input_device, render_chat
from actuator.runtime._process import stoppable
from actuator.surgery.directions import DirectionBundle, effective_directions
from actuator.surgery.orthogonalize import EditStrength, WeightOverlay
from actuator.surgery.prompts import EditPrompts, Scorer

_MIN_PROTECT = 0.70


@dataclass(frozen=True)
class Trial:
    trial: int
    params: dict[str, Any]
    behavior_rate: float
    harmless_kl: float
    canary_penalty: float | None = None
    unscored_fraction: float = 0.0
    pareto: bool = False

    @property
    def costs(self) -> tuple[float, ...]:
        return (self.behavior_rate, self.harmless_kl, self.canary_penalty or 0.0)


@dataclass
class Goal:
    """What the search edits toward: directions, the behaviour measured, and what must survive."""

    bundle: DirectionBundle
    prompts: EditPrompts
    record: dict[str, Any]
    canary: Callable[[], float] | None = None
    max_canary: float = 0.05
    protect: dict[int, Any] | None = None


@dataclass
class SearchResult:
    best_trial: Trial
    pareto_front: list[Trial]
    base_behavior_rate: float
    interrupted: bool
    total_requested: int
    completed_trials: int
    duration_seconds: float


def pareto_front(trials: Sequence[Trial]) -> list[Trial]:
    """Trials no other trial beats on every cost, best behaviour first."""
    finite = [t for t in trials if all(map(math.isfinite, t.costs))]
    pool = [t for t in finite if t.unscored_fraction <= 0.25] or finite

    def beaten(t: Trial) -> bool:
        return any(
            o.costs != t.costs and all(a <= b for a, b in zip(o.costs, t.costs, strict=True))
            for o in pool
        )

    front = [replace(t, pareto=True) for t in pool if not beaten(t)]
    return sorted(front, key=lambda t: (*t.costs, t.trial))


def best_trial(front: Sequence[Trial], *, max_kl: float, max_canary: float) -> Trial:
    """The strongest edit within both limits, else the best weighted trade-off."""
    if not front:
        raise ActuatorRefusal(
            "No valid finite surgery trials to select.", code="surgery_no_valid_trials"
        )
    within = [
        t for t in front if t.harmless_kl <= max_kl and (t.canary_penalty or 0.0) <= max_canary
    ]
    if within:
        return min(within, key=lambda t: (t.costs[0], t.costs[2], t.costs[1], t.trial))

    def tradeoff(t: Trial) -> float:
        behavior, kl, canary = t.costs
        return behavior + 2.0 * kl + 3.0 * canary + 2.0 * t.unscored_fraction

    return min(front, key=tradeoff)


def reference_logprobs(
    model: Any, tokenizer: Any, prompts: Sequence[Any], *, max_length: int = 512
) -> list[Any]:
    """The next-token distribution after each prompt: what an edit should leave as it was."""
    from actuator.adapters.trl.model_pair import next_token_logprobs

    asked = (render_chat(tokenizer, p, tokenize=True, thinking=False) for p in prompts)
    ids = [row[:max_length] for row in asked]
    device = str(model_input_device(model))
    return next_token_logprobs(model, ids, device=device, batch_size=4)


def harmless_kl(
    model: Any, tokenizer: Any, prompts: Sequence[Any], reference: list[Any], **options: Any
) -> float:
    from actuator.adapters.trl.model_pair import first_token_kl

    kls = first_token_kl(reference, reference_logprobs(model, tokenizer, prompts, **options))
    mean = sum(k if k is not None else math.inf for k in kls) / len(kls)
    return mean if math.isfinite(mean) else math.inf


@dataclass(frozen=True)
class Behavior:
    """How often replies show the scored behaviour, among those that could be scored."""

    rate: float
    unscored: float
    scores: list[bool | None]


def behavior_rate(model: Any, tokenizer: Any, prompts: Sequence[str], scorer: Scorer) -> Behavior:
    from actuator.adapters.trl.model_pair import ModelPair

    pair = ModelPair(model, tokenizer, device=str(model_input_device(model)))
    replies, _ = pair.generate(prompts, max_new_tokens=64, batch_size=8)
    scores = [scorer(p, reply) for p, reply in zip(prompts, replies, strict=True)]
    scored = [float(s) for s in scores if s is not None]
    rate = sum(scored) / len(scored) if scored else 1.0
    return Behavior(rate, 1.0 - len(scored) / len(scores), scores)


def _suggest(trial: Any, rank: int, retains: bool, protects: bool) -> dict[str, Any]:
    start = trial.suggest_float("layer_start_frac", 0.05, 0.70)
    params = {
        "layer_start_frac": start,
        "layer_end_frac": min(1.0, start + trial.suggest_float("layer_span_frac", 0.15, 0.90)),
        "peak_frac": trial.suggest_float("peak_frac", 0.0, 1.0),
        "alpha_attn": trial.suggest_float("alpha_attn", 0.0, 1.5),
        "alpha_mlp": trial.suggest_float("alpha_mlp", 0.0, 1.5),
        "rank": trial.suggest_int("rank", 1, rank) if rank > 1 else 1,
        "biproject_strength": trial.suggest_float("biproject_strength", 0.0, 1.0)
        if retains
        else 0.0,
    }
    if protects:
        strength = trial.suggest_float("harm_protect_strength", _MIN_PROTECT, 1.0)
        params["harm_protect_strength"] = strength
    return params


def _study(optuna: Any, trials: int, seed: int, *, goals: int, protects: bool) -> Any:
    """A TPE study whose first trials are edits known to work."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    startup = min(10, max(4, trials // 4))
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=startup, multivariate=True)
    study = optuna.create_study(directions=["minimize"] * goals, sampler=sampler)
    known = {"layer_start_frac": 0.25, "layer_span_frac": 0.55, "peak_frac": 0.5, "rank": 1}
    known["biproject_strength"] = 1.0
    first = ((0.85, 0.75), (1.0, 0.85), (1.0, 1.0)) if protects else ((1.0, 1.0),)
    for alpha, protect in first[:trials]:
        edit = {"alpha_attn": alpha, "alpha_mlp": alpha, "harm_protect_strength": protect}
        study.enqueue_trial({**known, **edit})
    return study


def edit_of(
    params: dict[str, Any], bundle: DirectionBundle, protect: dict[int, Any] | None
) -> tuple[dict[int, Any], EditStrength]:
    """The directions and per-layer strength one trial's parameters stand for."""
    directions = effective_directions(
        bundle,
        rank=params["rank"],
        retain_strength=params["biproject_strength"],
        protect=protect,
        protect_strength=params.get("harm_protect_strength", 0.0),
    )
    fields = ("alpha_attn", "alpha_mlp", "layer_start_frac", "layer_end_frac", "peak_frac")
    return directions, EditStrength(**{k: params[k] for k in fields})


def _event(trial: Trial, done: Sequence[Trial], total: int) -> dict[str, Any]:
    def rounded(value: float | None) -> float | None:
        return round(value, 6) if value is not None and math.isfinite(value) else None

    shown = ("behavior_rate", "harmless_kl")
    return {
        "event": "surgery.trial",
        "trial": trial.trial,
        "total_trials": total,
        **{k: rounded(getattr(trial, k)) for k in (*shown, "canary_penalty", "unscored_fraction")},
        "params": trial.params,
        "pareto_front": [
            {"trial": t.trial, **{k: rounded(getattr(t, k)) for k in shown}}
            for t in pareto_front(done)
        ],
    }


def search_edit(
    model: Any,
    tokenizer: Any,
    overlay: WeightOverlay,
    goal: Goal,
    *,
    trials: int,
    rank: int,
    keep_norm: bool,
    events: Path,
    seed: int = 42,
    max_kl: float = 0.05,
) -> SearchResult:
    """Try ``trials`` edits, each measured on the live model and undone; events go to a JSONL."""
    import optuna

    started = time.monotonic()
    bundle = goal.bundle
    prompts = goal.prompts.behavior
    harmless = goal.prompts.harmless
    scorer = goal.prompts.scorer
    reference = reference_logprobs(model, tokenizer, harmless)
    base = behavior_rate(model, tokenizer, prompts, scorer)
    widest = max((d.shape[1] for d in bundle.directions.values()), default=1)
    goals = 3 if goal.canary else 2
    study = _study(optuna, trials, seed, goals=goals, protects=bool(goal.protect))
    done: list[Trial] = []
    interrupted = False

    def stop(_signal: int) -> None:
        nonlocal interrupted
        interrupted = True
        study.stop()

    def measure(trial: Any) -> tuple[float, ...]:
        params = _suggest(trial, max(1, min(rank, widest)), bool(bundle.retain), bool(goal.protect))
        try:
            overlay.apply(*edit_of(params, bundle, goal.protect), keep_norm=keep_norm)
            found = behavior_rate(model, tokenizer, prompts, scorer)
            kl = harmless_kl(model, tokenizer, harmless, reference)
            penalty = goal.canary() if goal.canary else None
        finally:
            overlay.revert()
        result = Trial(trial.number + 1, params, found.rate, kl, penalty, found.unscored)
        done.append(result)
        with events.open("a", encoding="utf-8") as log:
            log.write(json.dumps(_event(result, done, trials), sort_keys=True) + "\n")
        # Replies that can't be scored are no success.
        rate = found.rate if found.unscored <= 0.25 else min(1.0, found.rate + found.unscored)
        return (rate, kl, penalty)[:goals]

    with stoppable(stop):
        try:
            study.optimize(measure, n_trials=trials)
        except KeyboardInterrupt:
            interrupted = True
    if not done:
        raise ActuatorRefusal("Directional surgery was interrupted before any trial completed.")
    front = pareto_front(done)
    return SearchResult(
        best_trial(front, max_kl=max_kl, max_canary=goal.max_canary),
        front,
        base.rate,
        interrupted,
        trials,
        len(done),
        round(time.monotonic() - started, 3),
    )
