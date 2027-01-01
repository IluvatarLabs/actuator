"""The ``reward_head`` specialist: one linear score over a frozen backbone's hidden state, trained
on preference pairs (Bradley-Terry) and/or scored answers (cross-entropy)."""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist import policy as pol
from actuator.data.rows.splitting import names_of
from actuator.errors import ActuatorRefusal
from actuator.eval import stats

_REPLIES = ("completion", "response", "answer", "messages", "text")
_LOSSES = {"pairwise": "pairwise_bradley_terry", "pointwise": "pointwise_bce"}


def _pair_text(prompt: Any, response: Any) -> str:
    asked = pol.flatten_text(prompt)
    said = pol.flatten_text(response)
    return f"PROMPT:\n{asked}\n\nRESPONSE:\n{said}" if asked and said else said or asked


def normalize_reward_rows(
    rows: Sequence[Mapping[str, Any]], *, rubric: str | None = None
) -> list[dict[str, Any]]:
    """Usable rows as ``{kind, prompt, names, texts, target}``."""
    items = []
    for i, row in enumerate(rows):
        prompt = pol.flatten_text(row.get("prompt") or row.get("question"))
        chosen = pol.flatten_text(row.get("chosen"))
        rejected = pol.flatten_text(row.get("rejected"))
        reply = pol.flatten_text(next((row[k] for k in _REPLIES if row.get(k) is not None), None))
        names = names_of(row, pol.prompt_key(prompt or chosen or reply or str(i)))
        item = {"prompt": prompt or names[0][1], "names": names}
        scores = row.get("scores")
        if isinstance(scores, Mapping):
            picked = scores.values() if rubric is None else [scores.get(rubric)]
        else:
            picked = [row.get("score") if row.get("score") is not None else row.get("label")]
        vals = [float(v) for v in picked if isinstance(v, bool) or pol.is_number(v)]
        mean = sum(vals) / len(vals) if vals else -1.0
        target = mean if 0 <= mean <= 1 else None
        if chosen and rejected:
            texts = [_pair_text(prompt, chosen), _pair_text(prompt, rejected)]
            items.append({**item, "kind": "pairwise", "texts": texts, "target": 1.0})
        elif target is not None and reply:
            texts = [_pair_text(prompt, reply)]
            items.append({**item, "kind": "pointwise", "texts": texts, "target": target})
    if not items:
        raise ActuatorRefusal(
            "Reward specialist dataset contains 0 usable pairwise or pointwise rows."
        )
    return items


def _win(margin: float) -> float:
    return 0.5 if margin == 0 else float(margin > 0)


def evaluate_reward_ship_gate(
    items: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any], *, strict_gate: bool = False
) -> dict[str, Any]:
    """Judge held-out items by their calibrated ``score`` (a pair's is its margin)."""
    pairs = [it for it in items if it["kind"] == "pairwise"]
    points = [it for it in items if it["kind"] == "pointwise"]
    metrics: dict[str, Any] = {"n_pairs": len(pairs), "n_pointwise": len(points)}

    def verdict(outcome: str, why: str) -> dict[str, Any]:
        return pol.gate_verdict(outcome, why, strict=strict_gate, **metrics)

    if not items:
        return verdict("indeterminate", "No held-out reward items evaluated; inconclusive.")
    if not all(math.isfinite(it["score"]) for it in items):
        return verdict("regressed", "Non-finite reward scores on held-out items.")
    wins = [_win(it["score"]) for it in pairs]
    good = [it["target"] >= 0.5 for it in points]
    scores = [it["score"] for it in points]
    ranked = [s for it in pairs for s in it["pair"]] or scores
    labels = [True, False] * len(pairs) or good
    said = [(pol.sigmoid(it["score"]), it["target"]) for it in items]
    said += [(pol.sigmoid(-it["score"]), 0.0) for it in pairs]
    known: list[float] = []
    pos = sum(good)
    if 0 < pos < len(good):
        order = sorted(scores)
        first = {s: i for i, s in reversed(list(enumerate(order)))}
        last = {s: i for i, s in enumerate(order)}
        ranks = [first[s] + last[s] for s in scores]
        seen = sum(itertools.compress(ranks, good))
        if math.comb(len(good), pos) <= 20_000:
            sums = [sum(c) for c in itertools.combinations(ranks, pos)]
            known.append(sum(s >= seen for s in sums) / len(sums))
        else:
            rng = random.Random(20261216)
            hits = sum(sum(rng.sample(ranks, pos)) >= seen for _ in range(10_000))
            known.append((hits + 1) / 10_001)
    if pairs:
        known.append(stats.mcnemar_exact(gains=wins.count(0.0), losses=wins.count(1.0))[0])
    known = [min(1.0, max(1e-300, p)) for p in known]
    joint = -sum(map(math.log, known))
    # Fisher's method for the two independent tests; one test keeps its own p-value.
    p_value = math.exp(-joint) * (1.0 + joint) if len(known) == 2 else min(known, default=1.0)
    wp: dict[str, list[float]] = {}
    if pairs:
        for it in pairs:
            wp.setdefault(it["prompt"], []).append(_win(it["score"]))
    else:
        for a, b in itertools.combinations(points, 2):
            if a["prompt"] == b["prompt"] and a["target"] != b["target"]:
                wp.setdefault(a["prompt"], []).append(
                    _win((a["score"] - b["score"]) * (a["target"] - b["target"]))
                )
    metrics |= {
        "pairwise_accuracy": pol.mean(wins, default=None),
        "within_prompt_accuracy": pol.mean((pol.mean(g) for g in wp.values()), default=None),
        "auroc": stats.auroc(ranked, labels),
        "ece": stats.expected_calibration_error(*zip(*said, strict=True)),
        "p_value": p_value,
    }
    floors = {"pairwise_accuracy": cfg["min_pairwise_accuracy"], "auroc": cfg["min_auroc"]}
    fails = [
        f"{key}={metrics[key]:.4f}<{floor:.4f}"
        for key, floor in floors.items()
        if metrics[key] is not None and metrics[key] < floor
    ]
    if metrics["ece"] > cfg["max_ece"]:
        fails.append(f"ece={metrics['ece']:.4f}>{cfg['max_ece']:.4f}")
    n = len(items)
    if n < cfg["min_eval_items"]:
        return verdict("indeterminate", f"Only {n} held-out item(s) (< {cfg['min_eval_items']}).")
    if fails:
        return verdict("regressed", f"Reward specialist failed Ship-Gate: {'; '.join(fails)}.")
    if p_value >= stats.ALPHA:
        why = f"not significant (p={p_value:.4g} >= {stats.ALPHA})"
        return verdict("indeterminate", f"Held-out reward performance {why}.")
    why = f"Reward specialist certified on {n} items (ece={metrics['ece']:.4f}, p={p_value:.4g})."
    return verdict("certified", why)


def _tail_ids(tok: Any, text: str, limit: int) -> list[int]:
    """Keep the trailing ``limit`` tokens so the response at the end is never truncated away."""
    ids = list(tok.encode(text, add_special_tokens=True))
    return ids[-limit:] if limit > 0 else ids


def _read_texts(model: Any, tok: Any, texts: Iterable[str], limit: int) -> Any:
    import torch

    prompts = (_tail_ids(tok, text, limit) for text in texts)
    return torch.stack([h for h, _ in pol.read_states(model, prompts)])


def run_reward_head_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    eval_mode: str = "fast",
    **_: Any,
) -> Any:
    """Train a ``Linear(hidden, 1)`` reward head and package it."""
    import torch.nn.functional as F

    run = pol.Run(recipe, output_dir, eval_mode)
    cfg = run.cfg
    items = normalize_reward_rows(rows, rubric=cfg["rubric"])
    run.split(it["names"] for it in items)
    texts = {t: None for it in items for t in it["texts"]}
    with run.backbone() as (model, tok):
        states = _read_texts(model, tok, texts, cfg["max_length"])
        states = states.to(next(model.parameters()).device)

    # A linear head scores a pair by the difference of its two states, where the bias cancels.
    # So a pair is one row, chosen minus rejected, and a last column of 1 is a scored row's bias.
    states = F.pad(states, (0, 1), value=1.0)
    at = {text: i for i, text in enumerate(texts)}
    chosen = states[[at[it["texts"][0]] for it in items]]
    is_pair = states.new_tensor([it["kind"] == "pairwise" for it in items])
    rejected = states[[at[it["texts"][-1]] for it in items]] * is_pair[:, None]
    y = states.new_tensor([it["target"] for it in items])

    def loss(logits: Any, i: Any) -> Any:
        """Each kind's mean loss, weighted by ``pairwise_weight`` and ``pointwise_weight``."""
        each = F.binary_cross_entropy_with_logits(logits[:, 0], y[i].to(logits), reduction="none")
        total = logits.new_zeros(())
        weights = 0.0
        for mask, weight in (
            (is_pair[i] > 0, cfg["pairwise_weight"]),
            (is_pair[i] == 0, cfg["pointwise_weight"]),
        ):
            if mask.any():
                total = total + weight * each[mask].mean()
                weights += weight
        return total / max(weights, 1e-12)

    fit = run.train_head(
        chosen - rejected, loss, outputs=1, lrs=(3e-4, 1e-3, 3e-3), epochs=cfg["epochs"]
    )
    weight = fit["tensors"]["weight"]
    scale = fit["temperature"]
    held = []
    for i in run.folds["report"]:
        pair = [float(weight[0] @ state) / scale for state in (chosen[i], rejected[i])]
        held.append({**items[i], "pair": pair, "score": pair[0] - pair[1]})
    gate = evaluate_reward_ship_gate(held, cfg, strict_gate=run.strict)
    wins = [_win(it["score"]) for it in held if it["kind"] == "pairwise"]
    counts = {kind: sum(it["kind"] == kind for it in items) for kind in _LOSSES}
    return run.finish(
        {"weight": weight[:, :-1], "bias": weight[:, -1]},
        facts={
            "reward_mode": "frozen_head",
            "loss_modes": [_LOSSES[kind] for kind, count in counts.items() if count],
        },
        config={
            "max_seq_len": cfg["max_length"],
            "rubric": cfg["rubric"],
            "temperature": round(scale, 6),
            "calibrated": fit["calibrated"],
        },
        report={
            "data_counts": counts,
            "training": {k: fit[k] for k in ("lr", "best_epoch", "select_loss", "temperature")},
        },
        steps=fit["steps"],
        train_loss=fit["train_loss"],
        gate=gate,
        heldout=("pairwise_accuracy", [0.5] * len(wins), wins),
    )


@dataclass(frozen=True)
class RewardScore:
    score: float
    probability: float
    raw_logit: float
    bundle_manifest_sha256: str = ""


class RewardHandle(pol.Bundle):
    """A trained ``reward_head`` bundle: score answers, or compare two."""

    kind = "reward_head"

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        feature_extractor: Any = None,
        expected_base_model: str | None = None,
        device: str = "auto",
        verify: bool = True,
    ) -> None:
        super().__init__(bundle_dir, device=device, verify=verify)
        trained_on = self.config["base_model"]
        if expected_base_model not in (None, trained_on):
            self.require_contract(("base_model mismatch",), "RewardHead")
        if not {"weight", "bias"} <= self.tensors.keys():
            raise pol.IntegrityError("Reward head weights must contain 'weight' and 'bias'.")
        weight_h = int(self.tensors["weight"].reshape(-1).shape[0])
        cfg_h = self.config.get("hidden_size")
        if cfg_h is not None and int(cfg_h) != weight_h:
            raise pol.IntegrityError(
                f"RewardHead weight dim {weight_h} does not match config hidden_size={cfg_h}."
            )
        temp = self.config.get("temperature", 1.0)
        if not pol.is_number(temp) or float(temp) <= 0.0:
            raise pol.IntegrityError(f"RewardHead temperature must be positive, got {temp!r}.")
        self._feature_extractor = feature_extractor

    @property
    def hidden_size(self) -> int:
        raw = self.config.get("hidden_size")
        return int(raw) if raw is not None else int(self.tensors["weight"].reshape(-1).shape[0])

    def _score_vectors(self, vectors: Any) -> list[RewardScore]:
        import numpy as np

        weight = np.asarray(self.tensors["weight"], dtype=np.float64).reshape(-1)
        bias = float(np.asarray(self.tensors["bias"], dtype=np.float64).reshape(-1)[0])
        scale = float(self.config.get("temperature") or 1.0)
        sha = self.manifest_sha256
        out: list[RewardScore] = []
        for feat in vectors:
            h = np.asarray(feat, dtype=np.float64).reshape(-1)
            if h.shape[0] != self.hidden_size:
                msg = (
                    f"RewardHead hidden_size mismatch: expected {self.hidden_size}, "
                    f"got {h.shape[0]}."
                )
                raise pol.ContractMismatch(msg, errors=(msg,))
            raw = float(np.dot(weight, h) + bias)
            scaled = raw / scale
            out.append(RewardScore(scaled, pol.sigmoid(scaled), raw, sha))
        return out

    def score_batch(
        self, items: Sequence[tuple[Any, Any] | str], *, features: Sequence[Any] | None = None
    ) -> list[RewardScore]:
        """Score ``(prompt, completion)`` pairs, whole texts, or pre-extracted feature vectors."""
        if features is not None:
            return self._score_vectors(features)
        if not items:
            return []
        pairs = [it if isinstance(it, tuple) and len(it) == 2 else ("", it) for it in items]
        texts = [_pair_text(prompt, said) for prompt, said in pairs]
        if self._feature_extractor is not None:
            return self._score_vectors(self._feature_extractor(texts))
        states = _read_texts(*self.backbone(), texts, self.config["max_seq_len"])
        return self._score_vectors(states.numpy())

    def score(self, prompt: Any, completion: Any = None, *, features: Any = None) -> RewardScore:
        if features is not None:
            return self._score_vectors([features])[0]
        return self.score_batch([(prompt, completion)])[0]

    def compare(
        self,
        prompt: Any,
        chosen: Any,
        rejected: Any,
        *,
        chosen_features: Any = None,
        rejected_features: Any = None,
    ) -> dict[str, Any]:
        if chosen_features is None and rejected_features is None:
            first, second = (
                s.score for s in self.score_batch([(prompt, chosen), (prompt, rejected)])
            )
        else:
            first = self.score(prompt, chosen, features=chosen_features).score
            second = self.score(prompt, rejected, features=rejected_features).score
        return {
            "chosen_score": first,
            "rejected_score": second,
            "margin": first - second,
            "preference_probability": pol.sigmoid(first - second),
            "preferred": "chosen" if first >= second else "rejected",
            "bundle_manifest_sha256": self.manifest_sha256,
        }


open_reward_head = RewardHandle
