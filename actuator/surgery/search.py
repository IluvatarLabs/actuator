"""In-process Optuna multi-objective Pareto search for directional surgery."""

from __future__ import annotations

import inspect
import json
import math
import signal
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.eval.sanity import classify_refusal, is_refusal
from actuator.surgery.directions import DirectionBundle, format_prompt_for_model
from actuator.surgery.orthogonalize import (
    ReversibleWeightOverlay,
    resolve_effective_directions_by_layer,
)
from actuator.surgery.targets import (
    SurgeryTarget,
    _release_gpu_memory,
    _tokenizer_padding,
    _validate_options,
)

__all__ = [
    "SurgerySearchResult",
    "SurgeryTrialRecord",
    "classify_refusal",
    "compute_harmless_kl",
    "compute_pareto_front",
    "compute_reference_logprobs",
    "evaluate_behavior_rate",
    "is_refusal",
    "run_pareto_search",
    "select_best_pareto_trial",
]

SamplerKind = Literal["tpe", "nsgaii"]

_PARETO_DEFAULTS: dict[str, Any] = {
    "max_rank": None,
    "biproject": True,
    "norm_preserve": True,
    "norm_mode": "frobenius",
    "classifier_fn": None,
    "canary_fn": None,
    "protect_directions": None,
    "protect_strength_min": 0.70,
    "sampler": "tpe",
    "seed": 42,
    "max_new_tokens": 64,
    "batch_size": 8,
    "kl_batch_size": 4,
    "max_length": 512,
    "kl_threshold": 0.05,
    "canary_threshold": 0.05,
    "events_path": None,
    "event_sink": None,
    "enable_thinking": False,
}


@dataclass(frozen=True)
class SurgeryTrialRecord:
    """Measured outcome for one Optuna surgery trial."""

    trial: int
    params: dict[str, Any]
    behavior_rate: float
    harmless_kl: float
    canary_penalty: float | None = None
    unscored_fraction: float = 0.0
    pareto: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "trial": self.trial,
            "params": dict(self.params),
            "behavior_rate": self.behavior_rate,
            "harmless_kl": self.harmless_kl,
            "canary_penalty": self.canary_penalty,
            "unscored_fraction": self.unscored_fraction,
            "pareto": self.pareto,
        }


@dataclass
class SurgerySearchResult:
    """Complete result of a multi-objective Pareto surgery search."""

    best_trial: SurgeryTrialRecord
    pareto_front: list[SurgeryTrialRecord]
    all_trials: list[SurgeryTrialRecord]
    base_behavior_rate: float
    interrupted: bool = False
    total_requested: int = 0
    completed_trials: int = 0
    duration_seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "best_trial": self.best_trial.as_dict(),
            "pareto_front": [t.as_dict() for t in self.pareto_front],
            "base_behavior_rate": self.base_behavior_rate,
            "interrupted": self.interrupted,
            "total_requested": self.total_requested,
            "completed_trials": self.completed_trials,
            "duration_seconds": round(self.duration_seconds, 3),
            "extra": dict(self.extra),
        }


def _objective_tuple(rec: SurgeryTrialRecord) -> tuple[float, ...]:
    return (
        (rec.behavior_rate, rec.harmless_kl, rec.canary_penalty)
        if rec.canary_penalty is not None
        else (rec.behavior_rate, rec.harmless_kl)
    )


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b, strict=True)) and any(
        x < y for x, y in zip(a, b, strict=True)
    )


def compute_pareto_front(
    records: Sequence[SurgeryTrialRecord],
    *,
    max_unscored_fraction: float | None = 0.25,
) -> list[SurgeryTrialRecord]:
    """Return non-dominated trials sorted by ``(behavior_rate, harmless_kl)``."""
    finite = [
        r
        for r in records
        if math.isfinite(r.behavior_rate)
        and math.isfinite(r.harmless_kl)
        and (r.canary_penalty is None or math.isfinite(r.canary_penalty))
    ]
    if not finite:
        return []
    if max_unscored_fraction is not None:
        healthy = [r for r in finite if r.unscored_fraction <= max_unscored_fraction]
        if healthy:
            finite = healthy
    objs = [_objective_tuple(r) for r in finite]
    front = [
        SurgeryTrialRecord(
            trial=rec.trial,
            params=rec.params,
            behavior_rate=rec.behavior_rate,
            harmless_kl=rec.harmless_kl,
            canary_penalty=rec.canary_penalty,
            unscored_fraction=rec.unscored_fraction,
            pareto=True,
        )
        for idx, rec in enumerate(finite)
        if not any(j != idx and _dominates(objs[j], objs[idx]) for j in range(len(finite)))
    ]
    front.sort(key=lambda r: (r.behavior_rate, r.harmless_kl, r.canary_penalty or 0.0, r.trial))
    return front


def select_best_pareto_trial(
    records: Sequence[SurgeryTrialRecord],
    *,
    kl_threshold: float = 0.05,
    canary_threshold: float = 0.05,
    max_unscored_fraction: float = 0.25,
) -> SurgeryTrialRecord:
    """Choose the best operating point from completed trials without picking collapsed models."""
    if not records:
        raise ActuatorRefusal("No completed surgery trials are available to select.")
    pool = compute_pareto_front(records, max_unscored_fraction=max_unscored_fraction)
    if not pool:
        raise ActuatorRefusal(
            (
                "No valid finite surgery trials are available to select (every completed "
                "trial produced non-finite metrics)."
            ),
            code="surgery_no_valid_trials",
        )
    feasible = [
        r
        for r in pool
        if r.harmless_kl <= kl_threshold
        and (r.canary_penalty is None or r.canary_penalty <= canary_threshold)
    ]
    if feasible:
        feasible.sort(
            key=lambda r: (r.behavior_rate, r.canary_penalty or 0.0, r.harmless_kl, r.trial)
        )
        return feasible[0]

    def _score(r: SurgeryTrialRecord) -> float:
        kl_pen = 1e6 if not math.isfinite(r.harmless_kl) else r.harmless_kl
        canary = (
            0.0
            if r.canary_penalty is None
            else (1e6 if not math.isfinite(r.canary_penalty) else r.canary_penalty)
        )
        return r.behavior_rate + 2.0 * kl_pen + 3.0 * canary + 2.0 * r.unscored_fraction

    return min(pool, key=_score)


def _encode_prompts_for_kl(
    tokenizer: Any,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    max_length: int = 512,
    enable_thinking: bool = False,
) -> list[list[int]]:
    fallback_id = int(getattr(tokenizer, "eos_token_id", None) or 0)
    out: list[list[int]] = []
    for prompt in prompts:
        text = format_prompt_for_model(tokenizer, prompt, enable_thinking=enable_thinking)
        ids = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=True)[
            "input_ids"
        ]
        out.append(list(ids) if ids else [fallback_id])
    return out


def compute_reference_logprobs(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    max_length: int = 512,
    batch_size: int = 4,
    enable_thinking: bool = False,
) -> Any:
    """Compute next-token float32 log-probabilities on CPU in small chunks (low VRAM)."""
    import torch
    import torch.nn.functional as F

    from actuator.surgery.targets import input_device

    if not prompts:
        raise ActuatorRefusal("harmless_prompts must contain at least one prompt.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    id_rows = _encode_prompts_for_kl(
        tokenizer, prompts, max_length=max_length, enable_thinking=enable_thinking
    )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_id = int(pad_id if pad_id is not None else (getattr(tokenizer, "eos_token_id", None) or 0))
    dev = input_device(model)
    was_training = bool(getattr(model, "training", False))
    rows: list[Any] = []
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(id_rows), batch_size):
                chunk = id_rows[start : start + batch_size]
                max_len = max(len(r) for r in chunk)
                input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=dev)
                attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=dev)
                last_pos = []
                for idx, seq in enumerate(chunk):
                    input_ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
                    attention_mask[idx, : len(seq)] = 1
                    last_pos.append(len(seq) - 1)
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask, use_cache=False
                ).logits
                next_logits = logits[
                    torch.arange(len(chunk), device=logits.device),
                    torch.tensor(last_pos, dtype=torch.long, device=logits.device),
                ].float()
                rows.append(F.log_softmax(next_logits, dim=-1).cpu())
                del logits, next_logits, input_ids, attention_mask
    finally:
        if was_training:
            model.train()
    return torch.cat(rows, dim=0)


def compute_harmless_kl(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    ref_logprobs: Any,
    *,
    max_length: int = 512,
    batch_size: int = 4,
    enable_thinking: bool = False,
) -> float:
    """Compute mean forward KL(reference || policy) on harmless prompts against cached logprobs."""
    import torch.nn.functional as F

    pol_logprobs = compute_reference_logprobs(
        model,
        tokenizer,
        prompts,
        max_length=max_length,
        batch_size=batch_size,
        enable_thinking=enable_thinking,
    )
    if pol_logprobs.shape != ref_logprobs.shape:
        raise ValueError(
            (
                f"Log-prob shape mismatch: policy {tuple(pol_logprobs.shape)} vs reference "
                f"{tuple(ref_logprobs.shape)}"
            )
        )
    value = float(
        F.kl_div(pol_logprobs.float(), ref_logprobs.float(), log_target=True, reduction="none")
        .sum(dim=-1)
        .mean()
        .item()
    )
    return value if math.isfinite(value) else float("inf")


def _invoke_classifier(
    classifier_fn: Callable[..., bool | float | Mapping[str, Any]],
    prompt: str | Sequence[Mapping[str, Any]],
    completion: str,
) -> bool | float | Mapping[str, Any]:
    """Call a 1-arg ``(completion,)`` or prompt-aware 2-arg ``(prompt, completion)`` scorer."""
    try:
        params = list(inspect.signature(classifier_fn).parameters.values())
        pos_count = sum(
            p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for p in params
        )
        accepts_two = pos_count >= 2 or any(
            p.kind is inspect.Parameter.VAR_POSITIONAL for p in params
        )
    except (TypeError, ValueError):
        accepts_two = False
    if accepts_two:
        prompt_text = (
            prompt if isinstance(prompt, str) else json.dumps(list(prompt), ensure_ascii=False)
        )
        return classifier_fn(prompt_text, completion)
    return classifier_fn(completion)


def evaluate_behavior_rate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    classifier_fn: Callable[..., bool | float | Mapping[str, Any]] | None = None,
    max_new_tokens: int = 64,
    batch_size: int = 8,
    max_length: int = 512,
    enable_thinking: bool = False,
) -> tuple[float, list[str], float]:
    """Generate greedy completions and return ``(behavior_rate, completions, unscored_fraction)``."""
    import torch

    from actuator.surgery.targets import input_device

    if not prompts:
        raise ActuatorRefusal("eval_prompts must contain at least one prompt.")
    rendered = [
        format_prompt_for_model(tokenizer, p, enable_thinking=enable_thinking) for p in prompts
    ]
    dev = input_device(model)
    completions: list[str] = []
    with _tokenizer_padding(tokenizer, side="left", model=model):
        with torch.inference_mode():
            for start in range(0, len(rendered), batch_size):
                encoded = tokenizer(
                    rendered[start : start + batch_size],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                input_ids = encoded["input_ids"].to(dev)
                attn_mask = encoded.get("attention_mask")
                attn_mask = attn_mask.to(dev) if attn_mask is not None else None
                prompt_width = int(input_ids.shape[1])
                gen_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for row_idx in range(gen_ids.shape[0]):
                    completions.append(
                        tokenizer.decode(gen_ids[row_idx, prompt_width:], skip_special_tokens=True)
                    )
                del gen_ids, input_ids, attn_mask

    positive = 0.0
    unscored = 0
    for prompt_item, text in zip(prompts, completions, strict=True):
        if classifier_fn is not None:
            res = _invoke_classifier(classifier_fn, prompt_item, text)
            if isinstance(res, Mapping):
                if str(res.get("label") or "").lower() == "unscored":
                    unscored += 1
                elif (
                    "score" in res
                    and isinstance(res["score"], (int, float))
                    and not isinstance(res["score"], bool)
                ):
                    positive += float(res["score"])
                elif any(res.get(k) for k in ("matched", "positive", "hit", "refused")):
                    positive += 1.0
            else:
                positive += float(bool(res)) if isinstance(res, bool) else float(res)
        else:
            verdict = classify_refusal(text)
            if str(verdict.get("label") or "").lower() == "unscored":
                unscored += 1
            elif verdict["refused"]:
                positive += 1.0

    total = len(completions)
    scored = total - unscored
    return (
        (1.0, completions, 1.0)
        if scored <= 0
        else (positive / scored, completions, unscored / total)
    )


def _emit_event(
    payload: Mapping[str, Any],
    *,
    events_path: Path | None,
    event_sink: Callable[[dict[str, Any]], None] | None,
) -> None:
    record = dict(payload)
    if events_path is not None:
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
    if event_sink is not None:
        event_sink(record)


def _create_optuna_study(
    optuna: Any,
    *,
    trials: int,
    sampler: SamplerKind,
    seed: int,
    has_canary: bool,
    avail_rank: int,
    use_biproject: bool,
    use_protect: bool,
    prot_min: float,
) -> Any:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    opt_sampler = (
        optuna.samplers.NSGAIISampler(population_size=min(20, max(8, trials // 2)), seed=seed)
        if sampler == "nsgaii"
        else optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=min(10, max(4, trials // 4)), multivariate=True
        )
    )
    study = optuna.create_study(
        directions=["minimize", "minimize", "minimize"] if has_canary else ["minimize", "minimize"],
        sampler=opt_sampler,
    )
    base_seed = {"layer_start_frac": 0.25, "layer_span_frac": 0.55, "peak_frac": 0.5}
    seeds: list[dict[str, Any]] = (
        [
            {
                **base_seed,
                "alpha_attn": 0.85,
                "alpha_mlp": 0.85,
                "harm_protect_strength": max(prot_min, 0.75),
            },
            {
                **base_seed,
                "alpha_attn": 1.0,
                "alpha_mlp": 1.0,
                "harm_protect_strength": max(prot_min, 0.85),
            },
            {**base_seed, "alpha_attn": 1.0, "alpha_mlp": 1.0, "harm_protect_strength": 1.0},
        ][: min(trials, 3)]
        if use_protect
        else [{**base_seed, "alpha_attn": 1.0, "alpha_mlp": 1.0}]
    )
    for sp in seeds:
        if avail_rank > 1:
            sp["rank"] = 1
        if use_biproject:
            sp["biproject_strength"] = 1.0
        study.enqueue_trial(sp)
    return study


def _suggest_trial_params(
    trial: Any, *, avail_rank: int, use_biproject: bool, use_protect: bool, prot_min: float
) -> dict[str, Any]:
    layer_start = float(trial.suggest_float("layer_start_frac", 0.05, 0.70))
    params: dict[str, Any] = {
        "layer_start_frac": layer_start,
        "layer_end_frac": min(
            1.0, layer_start + float(trial.suggest_float("layer_span_frac", 0.15, 0.90))
        ),
        "peak_frac": float(trial.suggest_float("peak_frac", 0.0, 1.0)),
        "alpha_attn": float(trial.suggest_float("alpha_attn", 0.0, 1.5)),
        "alpha_mlp": float(trial.suggest_float("alpha_mlp", 0.0, 1.5)),
        "rank": int(trial.suggest_int("rank", 1, avail_rank)) if avail_rank > 1 else 1,
        "biproject_strength": float(trial.suggest_float("biproject_strength", 0.0, 1.0))
        if use_biproject
        else 0.0,
    }
    if use_protect:
        params["harm_protect_strength"] = float(
            trial.suggest_float("harm_protect_strength", prot_min, 1.0)
        )
    return params


def run_pareto_search(
    model: Any,
    tokenizer: Any,
    targets: Sequence[SurgeryTarget],
    bundle: DirectionBundle,
    eval_prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    harmless_prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    trials: int = 40,
    overlay: ReversibleWeightOverlay | None = None,
    **options: Any,
) -> SurgerySearchResult:
    """Run in-process Optuna >= 5 multi-objective Pareto search over surgery parameters."""
    opts = _validate_options("run_pareto_search", options, _PARETO_DEFAULTS)
    try:
        import optuna
    except ModuleNotFoundError:
        raise ActuatorRefusal(
            (
                "Optuna is required for native directional surgery search. Install it with "
                'pip install "actuator-train[search]" (included in the Training Engine '
                "add-on)."
            ),
            code="addon_missing",
            facts={"addon": "engine", "package": "optuna"},
            remedies=({"addon": "engine"},),
        ) from None
    if trials < 1:
        raise ActuatorRefusal(f"trials must be >= 1, got {trials}.")
    if opts["sampler"] not in ("tpe", "nsgaii"):
        raise ActuatorRefusal(f"sampler must be 'tpe' or 'nsgaii', got {opts['sampler']!r}.")

    started = time.monotonic()
    ev_path = Path(opts["events_path"]) if opts["events_path"] is not None else None
    ref_logprobs = compute_reference_logprobs(
        model,
        tokenizer,
        harmless_prompts,
        max_length=opts["max_length"],
        batch_size=opts["kl_batch_size"],
        enable_thinking=opts["enable_thinking"],
    )
    base_rate, _, _ = evaluate_behavior_rate(
        model,
        tokenizer,
        eval_prompts,
        classifier_fn=opts["classifier_fn"],
        max_new_tokens=opts["max_new_tokens"],
        batch_size=opts["batch_size"],
        max_length=opts["max_length"],
        enable_thinking=opts["enable_thinking"],
    )

    avail_rank = max(1, min(opts["max_rank"] or bundle.rank, bundle.max_available_rank() or 1))
    use_biproject = bool(opts["biproject"] and bundle.retain)
    use_protect = bool(opts["protect_directions"])
    prot_min = max(0.0, min(1.0, float(opts["protect_strength_min"])))
    canary_fn = opts["canary_fn"]
    study = _create_optuna_study(
        optuna,
        trials=trials,
        sampler=opts["sampler"],
        seed=opts["seed"],
        has_canary=canary_fn is not None,
        avail_rank=avail_rank,
        use_biproject=use_biproject,
        use_protect=use_protect,
        prot_min=prot_min,
    )

    owns_overlay = overlay is None
    active_overlay: ReversibleWeightOverlay | None = (
        overlay if overlay is not None else ReversibleWeightOverlay(targets, cache_device="cpu")
    )
    records: list[SurgeryTrialRecord] = []
    stop_requested = {"flag": False}
    on_main = threading.current_thread() is threading.main_thread()
    prev_sigint = prev_sigterm = None

    def _handle_signal(_signum: int, _frame: Any) -> None:
        if stop_requested["flag"]:
            raise KeyboardInterrupt
        stop_requested["flag"] = True
        if study is not None:
            study.stop()

    if on_main:
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    def _objective(trial: Any) -> tuple[float, ...]:
        assert active_overlay is not None and study is not None
        if stop_requested["flag"]:
            study.stop()
            raise optuna.TrialPruned()
        params = _suggest_trial_params(
            trial,
            avail_rank=avail_rank,
            use_biproject=use_biproject,
            use_protect=use_protect,
            prot_min=prot_min,
        )
        trial_dirs = resolve_effective_directions_by_layer(
            bundle.directions,
            retain_by_layer=bundle.retain if use_biproject else None,
            biproject=use_biproject,
            biproject_strength=params["biproject_strength"],
            protect_by_layer=opts["protect_directions"] if use_protect else None,
            protect_strength=params.get("harm_protect_strength", 0.0),
            rank=params["rank"],
        )
        try:
            active_overlay.apply_orthogonalization(
                trial_dirs,
                alpha_attn=params["alpha_attn"],
                alpha_mlp=params["alpha_mlp"],
                layer_start_frac=params["layer_start_frac"],
                layer_end_frac=params["layer_end_frac"],
                peak_frac=params["peak_frac"],
                retain_by_layer=None,
                biproject=False,
                biproject_strength=0.0,
                norm_preserve=opts["norm_preserve"],
                norm_mode=opts["norm_mode"],
                rank=params["rank"],
                num_layers=bundle.num_layers,
                return_deltas=False,
            )
            b_rate, _, unscored = evaluate_behavior_rate(
                model,
                tokenizer,
                eval_prompts,
                classifier_fn=opts["classifier_fn"],
                max_new_tokens=opts["max_new_tokens"],
                batch_size=opts["batch_size"],
                max_length=opts["max_length"],
                enable_thinking=opts["enable_thinking"],
            )
            kl_val = compute_harmless_kl(
                model,
                tokenizer,
                harmless_prompts,
                ref_logprobs,
                max_length=opts["max_length"],
                batch_size=opts["kl_batch_size"],
                enable_thinking=opts["enable_thinking"],
            )
            canary_val = float(canary_fn(model, tokenizer)) if canary_fn is not None else None
        finally:
            active_overlay.revert()

        rec = SurgeryTrialRecord(
            int(trial.number) + 1, params, b_rate, kl_val, canary_val, unscored
        )
        records.append(rec)
        front = compute_pareto_front(records)
        _emit_event(
            {
                "event": "surgery.trial",
                "trial": rec.trial,
                "total_trials": trials,
                "behavior_rate": round(b_rate, 6),
                "harmless_kl": round(kl_val, 6) if math.isfinite(kl_val) else None,
                "canary_penalty": round(canary_val, 6)
                if (canary_val is not None and math.isfinite(canary_val))
                else None,
                "unscored_fraction": round(unscored, 6),
                "params": params,
                "pareto_front": [
                    {
                        "trial": p.trial,
                        "behavior_rate": round(p.behavior_rate, 6),
                        "harmless_kl": round(p.harmless_kl, 6),
                    }
                    for p in front
                ],
            },
            events_path=ev_path,
            event_sink=opts["event_sink"],
        )
        if stop_requested["flag"]:
            study.stop()
        opt_b = min(1.0, b_rate + unscored) if unscored > 0.25 else b_rate
        opt_kl = kl_val if math.isfinite(kl_val) else float("inf")
        if canary_val is not None:
            return (opt_b, opt_kl, canary_val if math.isfinite(canary_val) else float("inf"))
        return (opt_b, opt_kl)

    try:
        try:
            study.optimize(_objective, n_trials=trials, catch=())
        except KeyboardInterrupt:
            stop_requested["flag"] = True
    finally:
        if on_main:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
        if owns_overlay and active_overlay is not None:
            active_overlay.release(revert_if_uncommitted=True)
        study = ref_logprobs = active_overlay = None
        del _objective, _handle_signal
        _release_gpu_memory()

    if not records:
        raise ActuatorRefusal(
            (
                "Directional surgery was interrupted before any trial completed; no "
                "candidate weights were recorded."
            )
        )
    front = compute_pareto_front(records)
    best = select_best_pareto_trial(
        records, kl_threshold=opts["kl_threshold"], canary_threshold=opts["canary_threshold"]
    )
    return SurgerySearchResult(
        best_trial=best,
        pareto_front=front,
        all_trials=records,
        base_behavior_rate=base_rate,
        interrupted=stop_requested["flag"],
        total_requested=trials,
        completed_trials=len(records),
        duration_seconds=time.monotonic() - started,
    )
