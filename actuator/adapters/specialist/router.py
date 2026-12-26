"""The ``router`` specialist: predict how well each candidate model would answer a prompt, and send
the prompt to the cheapest one that should still answer it well enough."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.adapters.specialist import policy as pol
from actuator.adapters.specialist.policy import ContractMismatch, IntegrityError
from actuator.data.rows.splitting import Name, names_of
from actuator.errors import ActuatorRefusal
from actuator.eval import stats
from actuator.modeling.probes import primary_layer_stack, render_chat

log = logging.getLogger(__name__)

MIN_ROUTER_COMPLETE_GROUPS = 10
MIN_CANDIDATE_TEMPERATURE_ROWS = 20
MAX_SWEEP = 4096


# Prompts and prices


def normalize_router_request(request: Any) -> list[dict[str, str]]:
    """Chat turns from an OpenAI Chat, OpenAI Responses, Anthropic, or Gemini request, a list of
    turns, or text."""
    from actuator.proxy.dialects import parse_request

    if isinstance(request, (str, list, tuple)):
        turns = [{"role": "user", "content": request}] if isinstance(request, str) else request
        request = {"messages": [t if isinstance(t, Mapping) else {"content": t} for t in turns]}
    if not isinstance(request, Mapping):
        raise TypeError(f"Unsupported router request type {type(request).__name__}.")
    if "contents" in request:
        path = "/v1beta/models/any:generateContent"
    elif "messages" in request:
        path = "/v1/messages" if "system" in request else "/v1/chat/completions"
    elif "input" in request:
        path = "/v1/responses"
    else:
        raise ValueError("Unrecognized router request payload.")
    roles = {"developer": "system", "model": "assistant"}
    found = [
        {"role": roles.get(m["role"], m["role"]), "content": m["content"].strip()}
        for m in parse_request(path, request).messages
    ]
    if not any(m["content"] for m in found):
        raise ValueError("Router request must be non-empty.")
    # A router sees what the models will: the conversation up to its last user turn.
    asks = [i for i, m in enumerate(found) if m["role"] == "user"]
    return found[: asks[-1] + 1] if asks else found


@dataclass
class PromptGroup:
    """One prompt with every score and cost observed for it."""

    messages: list[dict[str, str]]
    names: list[Name]
    scores: dict[str, list[float]] = field(default_factory=dict)
    costs: dict[str, list[float]] = field(default_factory=dict)


def _group_prompts(
    rows: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]
) -> tuple[list[PromptGroup], dict[str, Any], dict[str, Any]]:
    """Rows merged by prompt, the routing policy they imply, and each candidate's coverage."""
    merged: dict[str, PromptGroup] = {}
    observed: dict[str, None] = {}
    score_range = cfg["score_range"]
    low, high = score_range or (0.0, 1.0)
    if high <= low:
        raise ActuatorRefusal(f"Invalid router score_range {score_range!r}.")
    for row in rows:
        try:
            messages = normalize_router_request(row.get("messages") or row.get("prompt") or "")
        except ValueError:
            raise ActuatorRefusal(
                "Router row must contain non-empty 'messages' or 'prompt'."
            ) from None
        names = names_of(row, pol.prompt_key(messages))
        key = next(name for kind, name in names if kind in ("group_id", "prompt"))
        raw = row.get("scores") or {}
        single = pol.clean_str((row.get("metadata") or {}).get("model") or row.get("model"))
        if single is not None and cfg["rubric"] is not None:
            raw = {k: v for k, v in raw.items() if k == cfg["rubric"]}
        scores: dict[str, float] = {}
        for k, v in raw.items():
            sk = str(k).strip()
            if not sk:
                continue
            if isinstance(v, bool):
                scores[sk] = float(v)
            elif pol.is_number(v):
                if score_range is None and not 0.0 <= v <= 1.0:
                    raise ActuatorRefusal(f"Router score {v!r} outside [0, 1] without score_range.")
                scores[sk] = min(1.0, max(0.0, (v - low) / (high - low)))
        obs = (
            {k: (v, (row.get("costs") or {}).get(k)) for k, v in scores.items()}
            if single is None
            else (
                {single: (pol.mean(scores.values()), (row.get("metrics") or {}).get("cost_usd"))}
                if scores
                else {}
            )
        )
        for model, (score, cost) in obs.items():
            observed[model] = None
            group = merged.setdefault(key, PromptGroup(messages, []))
            group.names += names
            group.scores.setdefault(model, []).append(score)
            if pol.is_number(cost) and cost >= 0:
                group.costs.setdefault(model, []).append(float(cost))
    names = list(cfg["candidates"] or observed)
    if len(names) < 2:
        raise ActuatorRefusal(f"Router requires >= 2 candidates, found {names!r}.")
    groups = [g for g in merged.values() if g.scores.keys() & set(names)]
    if not groups:
        raise ActuatorRefusal(f"Router dataset has 0 valid groups for candidates {names!r}.")
    scored = {m: [pol.mean(g.scores[m]) for g in groups if m in g.scores] for m in names}
    paid = {m: [pol.mean(g.costs[m]) for g in groups if m in g.costs] for m in names}
    pricing = {m: pol.mean(v) for m, v in paid.items() if v}
    pricing |= {m: v for m, v in (cfg["pricing"] or {}).items() if m in names}
    price = pricing if len(pricing) == len(names) else dict.fromkeys(names, 0.0)
    fallback = cfg["fallback"]
    if fallback is None:
        fallback = max(names, key=lambda m: (round(pol.mean(scored[m] or [-1.0]), 9), price[m]))
    elif fallback not in names:
        raise ActuatorRefusal(f"Configured fallback {fallback!r} not in candidates {names!r}.")
    policy = {
        "candidates": names,
        "fallback_model": fallback,
        "policy": "utility" if price[fallback] > 0 else "threshold",
        "pricing": pricing if len(pricing) == len(names) else None,
        "route_order": sorted((m for m in names if m != fallback), key=lambda m: price[m]),
    }
    coverage = {
        m: {
            "observed": len(v),
            "total": len(groups),
            "fraction": round(len(v) / len(groups), 6),
            "mean_score": round(pol.mean(v), 6) if v else None,
        }
        for m, v in scored.items()
    }
    return groups, policy, coverage


# The routing rule


def route(probs: Any, policy: Mapping[str, Any], knob: float | None) -> Any:
    """The candidate index each row of probabilities goes to. ``knob`` is what a unit of cost must
    buy (``utility``) or the probability a cheaper model needs (``threshold``). A row that has a
    NaN goes to the fallback."""
    import numpy as np

    names = policy["candidates"]
    fallback = names.index(policy["fallback_model"])
    order = [names.index(m) for m in policy["route_order"]]
    if knob is None:
        return np.full(len(probs), fallback)
    if policy["policy"] == "utility":
        price = np.array([policy["pricing"][m] for m in names])
        ranked = sorted([fallback, *order], key=lambda i: price[i])
        chosen = np.take(ranked, (probs[:, ranked] - knob * price[ranked]).argmax(axis=1))
    else:
        passed = np.column_stack([probs[:, order] >= knob, np.ones(len(probs), dtype=bool)])
        chosen = np.take([*order, fallback], passed.argmax(axis=1))
    return np.where(np.isfinite(probs).all(axis=1), chosen, fallback)


def _outcome(
    probs: Any, scores: Any, policy: Mapping[str, Any], knob: float | None
) -> dict[str, Any]:
    """What the policy does to quality, traffic and cost against always using the fallback."""
    import numpy as np

    names = policy["candidates"]
    fallback = names.index(policy["fallback_model"])
    price = np.array([(policy["pricing"] or {}).get(m, 0.0) for m in names])
    chosen = route(probs, policy, knob)
    routed = scores[np.arange(len(scores)), chosen]
    full = float(price[fallback])
    utility = policy["policy"] == "utility"
    return {
        "policy": policy["policy"],
        "lambda": knob if utility else None,
        "threshold": None if utility else knob,
        "routed_quality": float(routed.mean()),
        "quality_drop": float((scores[:, fallback] - routed).mean()),
        "offload_rate": float((chosen != fallback).mean()),
        "cost_savings_pct": 1.0 - float(price[chosen].mean()) / full if full else None,
    }


def _operating_points(probs: Any, scores: Any, policy: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The outcome at every knob where one of the policy's choices can change."""
    import numpy as np

    names = policy["candidates"]
    if policy["policy"] == "utility":
        price = np.array([policy["pricing"][m] for m in names])
        i, j = np.nonzero(price[:, None] > price[None])
        breaks = np.unique((probs[:, i] - probs[:, j]) / (price[i] - price[j]))
        breaks = np.append(0.0, breaks[breaks > 0])
        after = np.append(breaks[1:], breaks[-1] * 1.02 + 2e-9)
        knobs = np.append(0.0, (breaks + after) / 2)
    else:
        knobs = np.unique(np.delete(probs, names.index(policy["fallback_model"]), axis=1))
    knobs = knobs[:: 1 + len(knobs) // MAX_SWEEP].tolist()
    return [_outcome(probs, scores, policy, knob) for knob in (None, *knobs)]


def _gain(point: Mapping[str, Any]) -> float:
    saved = point["cost_savings_pct"]
    return round(point["offload_rate"] if saved is None else saved, 12)


# Training


class _RouterReader:
    """The backbone cut after ``layer``, reading each prompt's last-token hidden state."""

    def __init__(self, model: Any, tok: Any, limit: int) -> None:
        self.model = model
        self.tok = tok
        self.limit = limit
        stack = primary_layer_stack(model)[1]
        self.layer = len(stack)
        self.stop = stack[-1]

    def read(self, prompts: Iterable[Sequence[Mapping[str, Any]]]) -> Any:
        import torch

        ids = (
            render_chat(self.tok, turns, tokenize=True, thinking=False)[-self.limit :]
            for turns in prompts
        )
        return torch.stack([h for h, _ in pol.read_states(self.model, ids, layer=self.stop)])


def _masked_bce(logits: Any, y: Any, seen: Any) -> Any:
    import torch.nn.functional as F

    loss = F.binary_cross_entropy_with_logits(logits, y.to(logits), reduction="none") * seen
    return loss.sum() / seen.sum().clamp_min(1.0)


def _router_report(probs: Any, scores: Any, policy: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """The report fold: routed against always using the fallback, and against an oracle."""
    import numpy as np

    n = len(probs)
    if not n:
        return {"complete_groups_count": 0}
    names = policy["candidates"]
    knob = policy["lambda"] if policy["policy"] == "utility" else policy["threshold"]
    outcome = _outcome(probs, scores, policy, knob)
    chosen = route(probs, policy, knob)
    held = scores[:, names.index(policy["fallback_model"])]
    routed = scores[np.arange(n), chosen]
    low, high = stats.paired_bootstrap_ci(
        routed.tolist(), held.tolist(), higher_is_better=True, n_resamples=1000, seed=seed
    )
    front: list[dict[str, Any]] = []
    for point in sorted(
        _operating_points(probs, scores, policy),
        key=lambda p: (round(p["quality_drop"], 12), -_gain(p)),
    ):
        if not front or _gain(point) > _gain(front[-1]) + 1e-12:
            front.append(point)
    return {
        "complete_groups_count": n,
        "fallback": {"model": policy["fallback_model"], "quality": float(held.mean())},
        "router": {"quality": outcome["routed_quality"]},
        "oracle": {"quality": float(scores.max(axis=1).mean())},
        **{k: outcome[k] for k in ("quality_drop", "cost_savings_pct", "offload_rate")},
        "quality_drop_ci": {"ci_low": low, "ci_high": high, "resamples": 1000, "n": n},
        "ece": stats.expected_calibration_error(probs.ravel().tolist(), scores.ravel().tolist()),
        "pareto_curve": front,
        "per_candidate": {
            m: {
                "mean_predicted_prob": round(float(probs[:, i].mean()), 6),
                "mean_true_score": round(float(scores[:, i].mean()), 6),
                "routed_share": round(float((chosen == i).mean()), 6),
                "temperature": policy["temperatures"][m],
                "price": (policy["pricing"] or {}).get(m),
            }
            for i, m in enumerate(names)
        },
    }


def evaluate_router_ship_gate(
    report: Mapping[str, Any], *, policy: str, max_quality_drop: float, strict_gate: bool = False
) -> dict[str, Any]:
    n = report["complete_groups_count"]
    if n < MIN_ROUTER_COMPLETE_GROUPS:
        why = f"Router has {n} complete groups (< {MIN_ROUTER_COMPLETE_GROUPS})."
        return pol.gate_verdict("indeterminate", why, strict=strict_gate, ci_breached=False)
    drop = report["quality_drop"]
    high = report["quality_drop_ci"]["ci_high"]
    breached = high is not None and high > max_quality_drop + 0.01 + 1e-12
    saves = (report["cost_savings_pct"] or 0.0) > 1e-12
    saves = saves or (policy != "utility" and report["offload_rate"] > 1e-12)
    outcome = "certified" if saves else "indeterminate"
    why = f"Router kept quality (drop={drop:.4f}) with no positive savings/offload."
    if drop > max_quality_drop + 1e-12:
        outcome = "regressed"
        why = f"Router regressed: quality_drop={drop:.4f} > {max_quality_drop:.4f}."
    elif saves:
        why = f"Router certified on {n} groups: quality_drop={drop:.4f} <= {max_quality_drop:.4f}."
    return pol.gate_verdict(outcome, why, strict=strict_gate, ci_breached=breached)


def _router_fingerprint(policy: Mapping[str, Any]) -> str:
    names = sorted(map(str, policy["candidates"]))
    return pol.sha256_json({"candidates": names, "fallback": policy["fallback_model"]})


def run_router_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    eval_mode: str = "fast",
    **_: Any,
) -> Any:
    """Train, calibrate, evaluate, and package a ``router_bundle``."""
    import torch

    if not rows:
        raise ActuatorRefusal("Router recipe received 0 training rows.")
    run = pol.Run(recipe, output_dir, eval_mode)
    cfg = run.cfg
    groups, policy, coverage = _group_prompts(rows, cfg)
    names = policy["candidates"]
    complete = [set(names) <= g.scores.keys() for g in groups]
    run.split((g.names for g in groups), eligible=complete)
    if not run.folds["train"]:
        raise ActuatorRefusal("Router training split has 0 prompt groups.")
    with run.backbone() as (model, tok):
        reader = _RouterReader(model, tok, cfg["max_length"])
        x = reader.read(g.messages for g in groups).to(next(model.parameters()).device)
        layer = reader.layer

    table = [[pol.mean(g.scores.get(m) or [0.0]) for m in names] for g in groups]
    y = torch.tensor(table, dtype=torch.float64, device=x.device)
    seen = torch.tensor([[float(m in g.scores) for m in names] for g in groups], device=x.device)
    fit = run.train_head(
        x, lambda z, i: _masked_bce(z, y[i], seen[i]), outputs=len(names), lrs=cfg["lrs"]
    )
    select = run.folds["select"]
    logits = fit["logits"]
    temps = dict.fromkeys(names, fit["temperature"] if select else 1.0)
    if select:
        for name, z, want, mask in zip(
            names, logits[select].T, y[select].T, seen[select].T, strict=True
        ):
            kept = want[mask > 0]
            if len(kept) >= MIN_CANDIDATE_TEMPERATURE_ROWS and kept.min() != kept.max():
                temps[name] = pol.fit_temperature(
                    lambda t, z=z, want=want, mask=mask: _masked_bce(z / t, want, mask)
                )
    policy |= {
        "layer": layer,
        "temperature": round(fit["temperature"], 6),
        "temperatures": {m: round(t, 6) for m, t in temps.items()},
        "max_quality_drop": cfg["max_quality_drop"],
        "calibrated": fit["calibrated"],
        "lambda": None,
        "threshold": None,
    }
    scale = logits.new_tensor([policy["temperatures"][m] for m in names])
    judged = {k: [i for i in v if complete[i]] for k, v in run.folds.items()}
    probs = (logits / scale).sigmoid().cpu().numpy()
    scores = y.cpu().numpy()
    if judged["select"]:
        pts = _operating_points(probs[judged["select"]], scores[judged["select"]], policy)
        ok = [
            p for p in pts if p["quality_drop"] <= cfg["max_quality_drop"] + 1e-12 and _gain(p) > 0
        ]
        if ok:
            best = max(ok, key=lambda p: (_gain(p), -round(p["quality_drop"], 12)))
            key = "lambda" if policy["policy"] == "utility" else "threshold"
            policy[key] = best[key]
    report = _router_report(probs[judged["report"]], scores[judged["report"]], policy, run.seed)
    gate = pol.gate_verdict("not_applicable", "Evaluation skipped (eval_mode=none).")
    if run.judged:
        gate = evaluate_router_ship_gate(
            report,
            policy=policy["policy"],
            max_quality_drop=cfg["max_quality_drop"],
            strict_gate=run.strict,
        )
    told = ("candidates", "fallback_model", "policy", "lambda", "threshold", "layer")
    training = ("lr", "best_epoch", "select_loss", "train_loss", "sweep")
    return run.finish(
        fit["tensors"],
        facts={**{k: policy[k] for k in told}, "fingerprint": _router_fingerprint(policy)},
        config={
            **policy,
            "head": {"kind": "mlp", "hidden": cfg["hidden_dim"]},
            "max_seq_len": cfg["max_length"],
        },
        report={
            "max_quality_drop": cfg["max_quality_drop"],
            "complete_groups_count": sum(complete),
            "split_complete": {k: len(v) for k, v in judged.items()},
            "candidate_coverage": coverage,
            "training": {k: fit[k] for k in training},
            "report_fold": report,
        },
        steps=fit["steps"],
        train_loss=fit["train_loss"],
        gate=gate,
    )


# Using a bundle


@dataclass(frozen=True)
class RouterSelection:
    model: str
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    policy: str = "utility"
    fallback: bool = False
    fallback_reason: str | None = None
    bundle_manifest_sha256: str = ""


class RouterHandle(pol.Bundle):
    """A trained ``router`` bundle: pick the cheapest candidate that should answer well enough."""

    kind = "router"

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        candidates: Sequence[str] | None = None,
        fallback: str | None = None,
        device: str = "auto",
        feature_extractor: Any = None,
    ) -> None:
        super().__init__(bundle_dir, device=device)
        cfg = self.config
        self.candidates = tuple(cfg.get("candidates") or ())
        self.fallback_model = cfg.get("fallback_model")
        errs = []
        if _router_fingerprint(cfg) != cfg.get("fingerprint"):
            errs.append("fingerprint mismatch")
        if len(self.tensors.get("fc2.weight", ())) != len(self.candidates):
            errs.append(f"head does not have {len(self.candidates)} output(s)")
        if candidates is not None and set(candidates) != set(self.candidates):
            errs.append(f"candidates mismatch: {sorted(candidates)} != {sorted(self.candidates)}")
        if fallback not in (None, self.fallback_model):
            errs.append(f"fallback mismatch: {fallback!r} != {self.fallback_model!r}")
        self.require_contract(errs, "Router")
        self._feature_extractor = feature_extractor
        self._reader: Any = None
        self._head: Any = None

    def _probabilities(self, request: Any) -> Any:
        import torch

        messages = normalize_router_request(request)
        if self._feature_extractor is not None:
            self._head = self._head or pol.open_head(self.tensors)
            hidden = torch.as_tensor(self._feature_extractor(messages), dtype=torch.float32)
            hidden = hidden.unsqueeze(0) if hidden.ndim == 1 else hidden
            with torch.no_grad():
                logits = self._head(hidden)
        else:
            if self._reader is None:
                self._reader = _RouterReader(*self.backbone(), int(self.config["max_seq_len"]))
                self._head = pol.open_head(self.tensors)
            with torch.no_grad():
                logits = self._head(self._reader.read([messages]))
        logits = pol.finite(logits, "The router's head").double()
        shared = self.config["temperature"]
        temps = self.config.get("temperatures") or {}
        scale = logits.new_tensor([temps.get(m, shared) for m in self.candidates])
        return (logits / scale).sigmoid().numpy()

    def select(
        self,
        request: Any,
        *,
        strict: bool = False,
        allowed: Sequence[str] | None = None,
        fallback: str | None = None,
    ) -> RouterSelection:
        """Route one request. If the router itself fails, answer with the fallback model unless
        ``strict``; ``allowed`` narrows the candidates for this request."""
        cfg = self.config
        names = list(self.candidates if allowed is None else allowed)
        unknown = [m for m in names if m not in self.candidates]
        if unknown or not names or len(set(names)) != len(names):
            errs = [f"unknown candidate {m!r}" for m in unknown] or ["invalid allowed list"]
            raise ContractMismatch(f"Invalid allowed= {names!r}.", errors=errs)
        sha = self.manifest_sha256
        try:
            probs = self._probabilities(request)[:, [self.candidates.index(m) for m in names]]
            shown = dict(zip(names, probs[0].tolist(), strict=True))
            price = cfg["pricing"] or {}
            usual = self.fallback_model
            if usual not in names:
                usual = max(names, key=lambda m: (shown[m], -price.get(m, 0.0)))
            order = [m for m in cfg["route_order"] if m in names and m != usual]
            policy = {**cfg, "candidates": names, "fallback_model": usual, "route_order": order}
            knob = cfg["lambda"] if cfg["policy"] == "utility" else cfg["threshold"]
            choice = names[route(probs, policy, knob)[0]]
            return RouterSelection(
                choice, shown[choice], shown, cfg["policy"], bundle_manifest_sha256=sha
            )
        except (IntegrityError, ContractMismatch):
            raise
        except Exception as exc:
            if strict:
                raise
            safe = fallback or self.fallback_model
            safe = safe if safe in names or allowed is None else names[0]
            log.warning("router bundle %s failed (%s); using %s", self.bundle_dir, exc, safe)
            return RouterSelection(safe, None, {}, cfg["policy"], True, str(exc), sha)


open_router = RouterHandle
