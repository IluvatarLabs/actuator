"""Opt-in BOOST bilevel validation-guided synthetic trajectory weighting (pure stdlib, zero torch).

Reweights a pool of synthetic training trajectories so their feature distribution aligns closely
with a small held-out real validation set while enforcing a hard minimum Effective Sample Size
(ESS) floor so weights never collapse onto a handful of rows:

- Accepts numeric feature vectors, raw text strings (converted via lightweight word n-gram
  TF-IDF vectors), or trajectory mappings (using ``"features"`` if provided, else text fields
  plus optional aligned scalar ``"loss"`` / ``"reward"`` features).
- Fits non-negative normalized weights ``w_i >= 0`` with ``sum(w_i) == N`` via regularized
  mirror-descent / exponentiated-gradient minimization of squared linear-kernel MMD
  ``0.5 * ||mu(p) - mu_val||_2^2 + regularization * KL(p || uniform)``.
- Enforces the hard ESS invariant ``ESS = (sum w)^2 / sum(w^2) >= min_ess_ratio * N`` via
  exact KL-optimal power-damping projection (bisection on ``p_i(gamma) propto p_i^gamma``).
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BoostWeightingResult",
    "apply_boost_weights",
    "compute_ess",
    "fit_boost_weights",
    "resample_boost_weighted_rows",
]

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_TEXT_KEYS: tuple[str, ...] = ("text", "completion", "response", "prompt", "output", "content")
_NUMERIC_AUX_KEYS: tuple[str, ...] = ("loss", "reward")


@dataclass(frozen=True)
class BoostWeightingResult:
    """Output of :func:`fit_boost_weights` with ESS and validation-alignment telemetry."""

    weights: tuple[float, ...]
    ess: float
    ess_ratio: float
    entropy: float
    normalized_entropy: float
    val_alignment_before: float
    val_alignment_after: float
    mmd_before: float
    mmd_after: float
    projected_for_ess: bool
    num_synthetic: int
    num_validation: int
    feature_dim: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "ess": self.ess,
            "ess_ratio": self.ess_ratio,
            "entropy": self.entropy,
            "normalized_entropy": self.normalized_entropy,
            "val_alignment_before": self.val_alignment_before,
            "val_alignment_after": self.val_alignment_after,
            "mmd_before": self.mmd_before,
            "mmd_after": self.mmd_after,
            "projected_for_ess": self.projected_for_ess,
            "num_synthetic": self.num_synthetic,
            "num_validation": self.num_validation,
            "feature_dim": self.feature_dim,
        }


def compute_ess(weights: Sequence[float]) -> float:
    """Compute Kish's Effective Sample Size ``(sum w)^2 / sum(w^2)``."""
    if not weights:
        return 0.0
    total = 0.0
    sq_total = 0.0
    for w in weights:
        wf = float(w)
        if wf < 0.0 or not math.isfinite(wf):
            raise ValueError(f"Weights must be non-negative finite floats, got {w!r}.")
        total += wf
        sq_total += wf * wf
    if total <= 0.0 or sq_total <= 0.0:
        return 0.0
    return (total * total) / sq_total


def _is_numeric_vector(item: Any) -> bool:
    return (
        isinstance(item, Sequence)
        and not isinstance(item, (str, bytes, bytearray))
        and len(item) > 0
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in item)
    )


def _extract_row_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping):
        parts: list[str] = []
        messages = item.get("messages")
        if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes, bytearray)):
            for msg in messages:
                if isinstance(msg, Mapping):
                    c = msg.get("content")
                    if isinstance(c, str) and c.strip():
                        parts.append(c)
        for key in _TEXT_KEYS:
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val)
        return " ".join(parts)
    return str(item)


def _tokenize_ngrams(text: str, ngram_range: tuple[int, int]) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return []
    lo, hi = ngram_range
    grams: list[str] = []
    for n in range(lo, hi + 1):
        if n <= 0 or len(words) < n:
            continue
        if n == 1:
            grams.extend(words)
        else:
            for idx in range(len(words) - n + 1):
                grams.append(" ".join(words[idx : idx + n]))
    return grams


def _l2_normalize(vec: list[float]) -> list[float]:
    norm_sq = sum(x * x for x in vec)
    if norm_sq <= 1e-18:
        return [0.0] * len(vec)
    inv = 1.0 / math.sqrt(norm_sq)
    return [x * inv for x in vec]


def _extract_feature_matrices(
    synthetic_pool: Sequence[Any],
    validation_set: Sequence[Any],
    *,
    feature_fn: Callable[[Any], Sequence[float]] | None,
    max_features: int,
    ngram_range: tuple[int, int],
) -> tuple[list[list[float]], list[list[float]]]:
    if feature_fn is not None:
        syn_raw = [[float(x) for x in feature_fn(row)] for row in synthetic_pool]
        val_raw = [[float(x) for x in feature_fn(row)] for row in validation_set]
        dim = len(syn_raw[0])
        if dim == 0 or any(len(v) != dim for v in syn_raw) or any(len(v) != dim for v in val_raw):
            raise ValueError("All feature vectors returned by feature_fn must share the same positive length.")
        return [_l2_normalize(v) for v in syn_raw], [_l2_normalize(v) for v in val_raw]

    # Direct numeric feature vectors.
    if _is_numeric_vector(synthetic_pool[0]) and _is_numeric_vector(validation_set[0]):
        syn_raw = [[float(x) for x in row] for row in synthetic_pool]
        val_raw = [[float(x) for x in row] for row in validation_set]
        dim = len(syn_raw[0])
        if any(len(v) != dim for v in syn_raw) or any(len(v) != dim for v in val_raw):
            raise ValueError("All numeric feature vectors must have identical dimensionality.")
        return [_l2_normalize(v) for v in syn_raw], [_l2_normalize(v) for v in val_raw]

    # Mapping rows carrying explicit "features" vectors.
    if (
        isinstance(synthetic_pool[0], Mapping)
        and "features" in synthetic_pool[0]
        and isinstance(validation_set[0], Mapping)
        and "features" in validation_set[0]
    ):
        syn_raw = [[float(x) for x in row["features"]] for row in synthetic_pool]
        val_raw = [[float(x) for x in row["features"]] for row in validation_set]
        dim = len(syn_raw[0])
        if dim == 0 or any(len(v) != dim for v in syn_raw) or any(len(v) != dim for v in val_raw):
            raise ValueError("All row['features'] vectors must share the same positive length.")
        return [_l2_normalize(v) for v in syn_raw], [_l2_normalize(v) for v in val_raw]

    # Lightweight pure-stdlib TF-IDF n-gram embedding + optional aligned scalar loss/reward features.
    all_items = list(synthetic_pool) + list(validation_set)
    tokenized = [_tokenize_ngrams(_extract_row_text(item), ngram_range) for item in all_items]
    doc_freq: Counter[str] = Counter()
    term_freq: Counter[str] = Counter()
    for grams in tokenized:
        term_freq.update(grams)
        doc_freq.update(set(grams))

    # Build deterministic vocabulary ordered by descending frequency then lexicographically.
    vocab_terms = [
        term
        for term, _count in sorted(term_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:max_features]
    ]
    vocab_index = {term: idx for idx, term in enumerate(vocab_terms)}
    n_docs = len(all_items)
    idf = [
        math.log((1.0 + n_docs) / (1.0 + doc_freq[term])) + 1.0
        for term in vocab_terms
    ]

    # Include optional aligned scalar features (loss/reward) when present on every row of both pools.
    aux_keys: list[str] = []
    for key in _NUMERIC_AUX_KEYS:
        if all(
            isinstance(item, Mapping)
            and key in item
            and isinstance(item[key], (int, float))
            and not isinstance(item[key], bool)
            and math.isfinite(float(item[key]))
            for item in all_items
        ):
            aux_keys.append(key)

    aux_stats: dict[str, tuple[float, float]] = {}
    for key in aux_keys:
        vals = [float(item[key]) for item in all_items]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals))
        std = math.sqrt(var) if var > 1e-12 else 1.0
        aux_stats[key] = (mean, std)

    dim = len(vocab_terms) + len(aux_keys)
    if dim == 0:
        raise ValueError(
            "Unable to extract any features from synthetic_pool and validation_set; "
            "provide non-empty text, numeric vectors, or feature_fn."
        )

    def _encode(grams: list[str], item: Any) -> list[float]:
        vec = [0.0] * dim
        if grams and vocab_terms:
            counts = Counter(grams)
            inv_len = 1.0 / float(len(grams))
            for term, cnt in counts.items():
                idx = vocab_index.get(term)
                if idx is not None:
                    vec[idx] = (cnt * inv_len) * idf[idx]
        offset = len(vocab_terms)
        for a_idx, key in enumerate(aux_keys):
            mean, std = aux_stats[key]
            vec[offset + a_idx] = (float(item[key]) - mean) / std
        return _l2_normalize(vec)

    encoded = [_encode(grams, item) for grams, item in zip(tokenized, all_items)]
    n_syn = len(synthetic_pool)
    return encoded[:n_syn], encoded[n_syn:]


def _weighted_mean(vecs: Sequence[Sequence[float]], probs: Sequence[float]) -> list[float]:
    dim = len(vecs[0])
    out = [0.0] * dim
    for vec, p in zip(vecs, probs):
        if p == 0.0:
            continue
        for j in range(dim):
            out[j] += p * vec[j]
    return out


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    return max(-1.0, min(1.0, _dot(a, b) / (na * nb)))


def _l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _softmax_log(log_vals: Sequence[float]) -> list[float]:
    m = max(log_vals)
    exps = [math.exp(v - m) for v in log_vals]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        n = len(log_vals)
        return [1.0 / n] * n
    return [e / total for e in exps]


def _project_ess_floor(
    probs: Sequence[float],
    *,
    min_ess: float,
) -> tuple[list[float], bool]:
    """KL-optimal power-damping projection onto ``ESS(p) >= min_ess``."""
    n = len(probs)
    if n <= 1:
        return [1.0], False
    cur_ess = compute_ess(probs)
    if cur_ess >= min_ess - 1e-9:
        return list(probs), False

    if min_ess >= float(n) - 1e-9:
        return [1.0 / n] * n, True

    eps = 1e-300
    log_p = [math.log(max(eps, float(p))) for p in probs]
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        cand = _softmax_log([mid * lp for lp in log_p])
        if compute_ess(cand) >= min_ess:
            lo = mid
        else:
            hi = mid
    projected = _softmax_log([lo * lp for lp in log_p])
    return projected, True


def fit_boost_weights(
    synthetic_pool: Sequence[Any],
    validation_set: Sequence[Any],
    *,
    feature_fn: Callable[[Any], Sequence[float]] | None = None,
    min_ess_ratio: float = 0.3,
    regularization: float = 0.05,
    steps: int = 120,
    lr: float = 1.0,
    max_features: int = 256,
    ngram_range: tuple[int, int] = (1, 2),
) -> BoostWeightingResult:
    """Fit BOOST bilevel validation-aligned synthetic trajectory weights with an ESS floor.

    Returns normalized weights ``w_i >= 0`` summing to ``N = len(synthetic_pool)`` that reduce
    the feature-distribution MMD / raise cosine alignment to ``validation_set`` while strictly
    guaranteeing ``ESS >= min_ess_ratio * N``.
    """
    n_syn = len(synthetic_pool)
    n_val = len(validation_set)
    if n_syn == 0:
        raise ValueError("synthetic_pool must be non-empty.")
    if n_val == 0:
        raise ValueError("validation_set must be non-empty.")
    if not math.isfinite(min_ess_ratio) or not (0.0 < min_ess_ratio <= 1.0):
        raise ValueError(f"min_ess_ratio must be in (0.0, 1.0], got {min_ess_ratio!r}.")
    if not math.isfinite(regularization) or regularization < 0.0:
        raise ValueError(f"regularization must be non-negative and finite, got {regularization!r}.")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"lr must be positive and finite, got {lr!r}.")
    if isinstance(steps, bool) or steps < 0:
        raise ValueError(f"steps must be a non-negative integer, got {steps!r}.")

    syn_vecs, val_vecs = _extract_feature_matrices(
        synthetic_pool,
        validation_set,
        feature_fn=feature_fn,
        max_features=max_features,
        ngram_range=ngram_range,
    )
    dim = len(syn_vecs[0])

    unif_val = [1.0 / n_val] * n_val
    mu_val = _weighted_mean(val_vecs, unif_val)

    unif_syn = [1.0 / n_syn] * n_syn
    mu_before = _weighted_mean(syn_vecs, unif_syn)
    mmd_before = _l2_distance(mu_before, mu_val)
    align_before = _cosine_similarity(mu_before, mu_val)

    min_ess = float(min_ess_ratio) * float(n_syn)
    log_p = [-math.log(float(n_syn))] * n_syn
    probs = list(unif_syn)

    # Regularized mirror-descent / exponentiated-gradient alignment in log-space.
    log_n = math.log(float(n_syn)) if n_syn > 1 else 0.0
    for step_idx in range(steps):
        mu_cur = _weighted_mean(syn_vecs, probs)
        diff = [mu_cur[j] - mu_val[j] for j in range(dim)]
        step_lr = float(lr) / math.sqrt(1.0 + 0.05 * step_idx)
        next_log_p: list[float] = []
        for i in range(n_syn):
            grad_mmd = _dot(diff, syn_vecs[i])
            grad_reg = float(regularization) * (log_p[i] + log_n)
            next_log_p.append(log_p[i] - step_lr * (grad_mmd + grad_reg))
        probs = _softmax_log(next_log_p)
        log_p = [math.log(max(1e-300, p)) for p in probs]

    probs, projected = _project_ess_floor(probs, min_ess=min_ess)

    # Guard against rare overshooting: if objective worsened, fall back to uniform.
    mu_after = _weighted_mean(syn_vecs, probs)
    mmd_after = _l2_distance(mu_after, mu_val)
    if mmd_after > mmd_before + 1e-12:
        probs = list(unif_syn)
        mu_after = mu_before
        mmd_after = mmd_before
        projected = False

    align_after = _cosine_similarity(mu_after, mu_val)
    weights = tuple(p * float(n_syn) for p in probs)
    ess = compute_ess(weights)
    ess_ratio = ess / float(n_syn)
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    norm_entropy = (entropy / math.log(float(n_syn))) if n_syn > 1 else 1.0

    return BoostWeightingResult(
        weights=weights,
        ess=ess,
        ess_ratio=ess_ratio,
        entropy=entropy,
        normalized_entropy=norm_entropy,
        val_alignment_before=align_before,
        val_alignment_after=align_after,
        mmd_before=mmd_before,
        mmd_after=mmd_after,
        projected_for_ess=projected,
        num_synthetic=n_syn,
        num_validation=n_val,
        feature_dim=dim,
    )


def apply_boost_weights(
    rows: Sequence[Mapping[str, Any]],
    result: BoostWeightingResult,
    *,
    weight_key: str = "sample_weight",
) -> list[dict[str, Any]]:
    """Return shallow copies of ``rows`` annotated with fitted BOOST weights."""
    if len(rows) != len(result.weights):
        raise ValueError(
            f"rows ({len(rows)}) and result.weights ({len(result.weights)}) must have equal length."
        )
    out: list[dict[str, Any]] = []
    for row, w in zip(rows, result.weights):
        copy = dict(row)
        copy[weight_key] = float(w)
        out.append(copy)
    return out


def resample_boost_weighted_rows(
    rows: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    *,
    seed: int = 42,
    weight_key: str = "sample_weight",
    n_samples: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically importance-resample ``rows`` proportionally to ``weights``.

    Uses low-variance systematic (stratified) resampling seeded from ``seed`` so that:
    - Training dataset length is preserved by default (``n_samples == len(rows)``), keeping step
      budgets unchanged across every TRL trainer (SFT, DPO, KTO, ORPO, SimPO, GRPO, Distill)
      without colliding with Accelerate / DDP / FSDP2 distributed samplers.
    - Rows with ``weight == 0.0`` are strictly excluded (0 copies).
    - Every positive-weight row ``i`` with probability ``p_i = w_i / sum(w)`` appears either
      ``floor(n_samples * p_i)`` or ``ceil(n_samples * p_i)`` times.
    - Output order is deterministically shuffled so duplicated high-weight rows are spread across
      batches.
    """
    if len(rows) != len(weights):
        raise ValueError(
            f"rows ({len(rows)}) and weights ({len(weights)}) must have equal length."
        )
    if not rows:
        raise ValueError("rows must be non-empty for BOOST importance resampling.")
    target_n = len(rows) if n_samples is None else int(n_samples)
    if target_n <= 0:
        raise ValueError(f"n_samples must be positive, got {target_n!r}.")

    active: list[tuple[int, Mapping[str, Any], float]] = []
    dropped_zero = 0
    for idx, (row, w) in enumerate(zip(rows, weights)):
        wf = float(w)
        if not math.isfinite(wf) or wf < 0.0:
            raise ValueError(f"Weights must be finite and non-negative, got {w!r} at index {idx}.")
        if wf == 0.0:
            dropped_zero += 1
        else:
            active.append((idx, row, wf))

    if not active:
        raise ValueError("At least one row must have strictly positive weight for resampling.")

    rng = random.Random(int(seed))
    # Shuffle active items before systematic CDF walk so fractional remainder allocation is unbiased.
    rng.shuffle(active)

    total_w = math.fsum(item[2] for item in active)
    cdf: list[float] = []
    running = 0.0
    for _, _, wf in active:
        running += wf / total_w
        cdf.append(running)
    cdf[-1] = 1.0  # eliminate floating-point drift at the upper boundary

    u0 = rng.random() / float(target_n)
    selected_orig_indices: set[int] = set()
    resampled: list[dict[str, Any]] = []
    pos = 0
    last_active = len(active) - 1
    for k in range(target_n):
        threshold = u0 + float(k) / float(target_n)
        while pos < last_active and cdf[pos] < threshold:
            pos += 1
        orig_idx, row, wf = active[pos]
        selected_orig_indices.add(orig_idx)
        copy = dict(row)
        copy[weight_key] = wf
        resampled.append(copy)

    # Deterministically mix duplicated rows across mini-batches.
    rng.shuffle(resampled)
    stats = {
        "resampled": True,
        "resampling_strategy": "systematic_importance",
        "seed": int(seed),
        "num_rows_in": len(rows),
        "num_rows_out": len(resampled),
        "unique_rows_selected": len(selected_orig_indices),
        "dropped_zero_weight_rows": dropped_zero,
    }
    return resampled, stats
