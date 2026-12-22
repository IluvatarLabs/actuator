"""Model-agnostic fast frozen-backbone scalar reward head specialist (``reward_head``).

Complements full/LoRA ``transform.kind: reward`` with a fast frozen-backbone ``Linear(H, 1)``
scalar reward head (``reward_mode="frozen_head"``) that trains jointly on pairwise preference
rows (Bradley-Terry logistic loss) and pointwise rubric rows (``BCEWithLogitsLoss``), emits an
honest held-out Ship-Gate verdict, binds all artifacts in SHA-256 ``bundle_manifest.json``,
and provides a zero-top-level-torch :class:`RewardHandle` loader (:func:`open_reward_head`).
"""

from __future__ import annotations

import itertools
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist._common import (
    flatten_text,
    gate_verdict,
    load_frozen_causal_backbone,
    load_safetensors_numpy,
    load_verified_bundle_files,
    release_torch_model,
    tokenizer_basic_fingerprint,
    validate_positive_finite,
    write_json_file,
)
from actuator.adapters.specialist.policy import (
    ContractMismatch,
    IntegrityError,
    _sigmoid,
    auroc,
    expected_calibration_error,
    fit_temperature,
    group_split_indices,
    normalize_prompt_key,
    sha256_json,
    verify_bundle_manifest,
    write_bundle_manifest,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.stats import ALPHA, mcnemar_exact

__all__ = [
    "DEFAULT_REWARD_HEAD_MODEL",
    "REWARD_HEAD_ARTIFACT_KIND",
    "REWARD_HEAD_CONFIG_FILENAME",
    "REWARD_HEAD_EVAL_FILENAME",
    "REWARD_HEAD_WEIGHTS_FILENAME",
    "RewardHandle",
    "RewardScore",
    "evaluate_reward_ship_gate",
    "normalize_reward_rows",
    "open_reward_head",
    "run_reward_head_recipe",
    "verify_reward_head_bundle",
    "write_reward_head_bundle_manifest",
]

DEFAULT_REWARD_HEAD_MODEL = "Qwen/Qwen3-0.6B"
REWARD_HEAD_ARTIFACT_KIND = "reward_head_bundle"
REWARD_HEAD_WEIGHTS_FILENAME = "reward_head.safetensors"
REWARD_HEAD_CONFIG_FILENAME = "reward_head_config.json"
REWARD_HEAD_EVAL_FILENAME = "eval_report.json"

DEFAULT_LRS: tuple[float, ...] = (3e-4, 1e-3, 3e-3)
DEFAULT_WEIGHT_DECAY = 1e-2
DEFAULT_EPOCHS = 60
DEFAULT_PATIENCE = 10
DEFAULT_MAX_SEQ_LEN = 2048
DEFAULT_SELECT_FRACTION = 0.15
DEFAULT_REPORT_FRACTION = 0.15
DEFAULT_MIN_EVAL_ITEMS = 8


def _format_pair_text(prompt: str, response: str) -> str:
    return (
        f"PROMPT:\n{prompt}\n\nRESPONSE:\n{response}"
        if (prompt and response)
        else (response or prompt)
    )


def _extract_pointwise_target(row: Mapping[str, Any], *, rubric: str | None = None) -> float | None:
    raw_scores = row.get("scores")
    if isinstance(raw_scores, Mapping):
        if rubric is not None:
            if rubric not in raw_scores:
                return None
            val = raw_scores[rubric]
        elif len(raw_scores) == 1:
            val = next(iter(raw_scores.values()))
        else:
            nums = [
                float(v)
                for v in raw_scores.values()
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            ]
            if not nums:
                return None
            val = sum(nums) / len(nums)
    elif row.get("score") is not None:
        val = row.get("score")
    elif row.get("label") is not None:
        val = row.get("label")
    else:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)) and math.isfinite(float(val)) and 0.0 <= float(val) <= 1.0:
        return float(val)
    return None


def normalize_reward_rows(
    rows: Sequence[Mapping[str, Any]], *, rubric: str | None = None
) -> dict[str, Any]:
    """Normalize mixed pairwise preference and pointwise rubric rows for reward-head training."""
    pairwise: list[dict[str, Any]] = []
    pointwise: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        prompt = flatten_text(row.get("prompt") or row.get("question") or "")
        split_key = str(
            row.get("group_id")
            or row.get("split_key")
            or normalize_prompt_key(prompt or row.get("chosen") or row.get("completion") or idx)
        )
        if row.get("chosen") is not None and row.get("rejected") is not None:
            chosen_txt = flatten_text(row.get("chosen"))
            rejected_txt = flatten_text(row.get("rejected"))
            if chosen_txt and rejected_txt:
                pairwise.append(
                    {
                        "index": idx,
                        "kind": "pairwise",
                        "prompt": prompt,
                        "chosen_text": _format_pair_text(prompt, chosen_txt),
                        "rejected_text": _format_pair_text(prompt, rejected_txt),
                        "split_key": split_key,
                    }
                )
                continue
        target = _extract_pointwise_target(row, rubric=rubric)
        if target is not None:
            comp_raw = (
                row.get("completion")
                if row.get("completion") is not None
                else row.get("response", row.get("answer", row.get("messages", row.get("text"))))
            )
            comp_txt = flatten_text(comp_raw)
            if comp_txt:
                pointwise.append(
                    {
                        "index": idx,
                        "kind": "pointwise",
                        "prompt": prompt,
                        "text": _format_pair_text(prompt, comp_txt),
                        "target": float(target),
                        "split_key": split_key,
                    }
                )
    if not pairwise and not pointwise:
        raise ActuatorRefusal(
            "Reward specialist dataset contains 0 usable rows (expected pairwise chosen/rejected "
            "rows and/or pointwise rows with score or scores[rubric] in [0, 1])."
        )
    modes = [
        *(() if not pairwise else ("pairwise_bradley_terry",)),
        *(() if not pointwise else ("pointwise_bce",)),
    ]
    return {
        "pairwise": pairwise,
        "pointwise": pointwise,
        "loss_modes": modes,
        "counts": {
            "pairwise": len(pairwise),
            "pointwise": len(pointwise),
            "total": len(pairwise) + len(pointwise),
        },
    }


def _auroc_permutation_pvalue(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    exact_max_combinations: int = 20_000,
    n_permutations: int = 10_000,
    seed: int = 20261216,
) -> float | None:
    """One-sided Mann-Whitney U / permutation test for ``AUROC > 0.5`` (tie-exact)."""
    n = len(scores)
    if n == 0 or n != len(labels):
        return None
    bin_labels = [1 if int(y) != 0 else 0 for y in labels]
    n_pos = sum(bin_labels)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(n), key=lambda idx: float(scores[idx]))
    doubled_ranks = [0] * n
    pos_idx = 0
    while pos_idx < n:
        end_idx = pos_idx + 1
        val = float(scores[order[pos_idx]])
        while end_idx < n and float(scores[order[end_idx]]) == val:
            end_idx += 1
        rank_x2 = (pos_idx + 1) + end_idx
        for k in range(pos_idx, end_idx):
            doubled_ranks[order[k]] = rank_x2
        pos_idx = end_idx

    obs_pos = sum(r for r, y in zip(doubled_ranks, bin_labels, strict=True) if y == 1)
    obs_neg = sum(doubled_ranks) - obs_pos
    use_neg = n_neg < n_pos
    subset_k = n_neg if use_neg else n_pos
    total_combs = math.comb(n, subset_k)
    if total_combs <= exact_max_combinations:
        ge = sum(
            1
            for combo in itertools.combinations(doubled_ranks, subset_k)
            if (sum(combo) <= obs_neg if use_neg else sum(combo) >= obs_pos)
        )
        return float(ge) / float(total_combs)
    rng = random.Random(seed)
    ge = sum(
        1
        for _ in range(n_permutations)
        if (
            sum(rng.sample(doubled_ranks, subset_k)) <= obs_neg
            if use_neg
            else sum(rng.sample(doubled_ranks, subset_k)) >= obs_pos
        )
    )
    return float(ge + 1) / float(n_permutations + 1)


def _combine_fisher_pvalues(p1: float, p2: float) -> float:
    half_stat = -(
        math.log(min(1.0, max(1e-300, float(p1)))) + math.log(min(1.0, max(1e-300, float(p2))))
    )
    return float(min(1.0, math.exp(-half_stat) * (1.0 + half_stat)))


def _score_pairwise_gate(
    chosen: Sequence[float], rejected: Sequence[float], prompts: Sequence[str], temperature: float
) -> dict[str, Any] | None:
    wins = 0.0
    strict_w = strict_l = 0
    prompt_groups: dict[str, list[float]] = {}
    cal_p = []
    cal_t = []
    roc_s = []
    roc_l = []
    for idx, (rc, rr) in enumerate(zip(chosen, rejected, strict=True)):
        fc = float(rc)
        fr = float(rr)
        if not (math.isfinite(fc) and math.isfinite(fr)):
            return None
        if fc > fr:
            w = 1.0
            strict_w = strict_w + 1
        elif fc == fr:
            w = 0.5
        else:
            w = 0.0
            strict_l = strict_l + 1
        wins += w
        if prompts:
            prompt_groups.setdefault(str(prompts[idx]), []).append(w)
        p_win = _sigmoid((fc - fr) / temperature)
        cal_p.extend((p_win, 1.0 - p_win))
        cal_t.extend((1.0, 0.0))
        roc_s.extend((fc, fr))
        roc_l.extend((1, 0))
    pair_acc = wins / len(chosen)
    within = (
        sum(sum(v) / len(v) for v in prompt_groups.values()) / len(prompt_groups)
        if prompt_groups
        else pair_acc
    )
    return {
        "pair_acc": pair_acc,
        "within_acc": within,
        "strict_w": strict_w,
        "strict_l": strict_l,
        "cal_p": cal_p,
        "cal_t": cal_t,
        "roc_s": roc_s,
        "roc_l": roc_l,
    }


def _score_pointwise_gate(
    logits: Sequence[float], labels: Sequence[float], prompts: Sequence[str], temperature: float
) -> dict[str, Any] | None:
    pt_groups: dict[str, list[tuple[float, float]]] = {}
    cal_p = []
    cal_t = []
    pt_s = []
    pt_l = []
    for idx, (lg, tgt) in enumerate(zip(logits, labels, strict=True)):
        fl = float(lg)
        ft = float(tgt)
        if not (math.isfinite(fl) and math.isfinite(ft)):
            return None
        cal_p.append(_sigmoid(fl / temperature))
        cal_t.append(ft)
        pt_s.append(fl)
        pt_l.append(1 if ft >= 0.5 else 0)
        if prompts:
            pt_groups.setdefault(str(prompts[idx]), []).append((fl, ft))
    group_accs: list[float] = []
    for entries in pt_groups.values():
        conc = 0.0
        pairs_cnt = 0
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                s_i, y_i = entries[i]
                s_j, y_j = entries[j]
                if abs(y_i - y_j) <= 1e-12:
                    continue
                pairs_cnt += 1
                hi_s, lo_s = (s_i, s_j) if y_i > y_j else (s_j, s_i)
                conc += 1.0 if hi_s > lo_s else (0.5 if hi_s == lo_s else 0.0)
        if pairs_cnt > 0:
            group_accs.append(conc / pairs_cnt)
    return {
        "cal_p": cal_p,
        "cal_t": cal_t,
        "pt_s": pt_s,
        "pt_l": pt_l,
        "within_acc": (sum(group_accs) / len(group_accs)) if group_accs else None,
    }


def evaluate_reward_ship_gate(
    *,
    pairwise_chosen_scores: Sequence[float] = (),
    pairwise_rejected_scores: Sequence[float] = (),
    pairwise_prompts: Sequence[str] = (),
    pointwise_logits: Sequence[float] = (),
    pointwise_labels: Sequence[float] = (),
    pointwise_prompts: Sequence[str] = (),
    temperature: float = 1.0,
    min_eval_items: int = DEFAULT_MIN_EVAL_ITEMS,
    min_pairwise_accuracy: float = 0.55,
    min_auroc: float = 0.55,
    max_ece: float = 0.25,
    alpha: float = ALPHA,
    strict_gate: bool = False,
) -> dict[str, Any]:
    """Evaluate untouched held-out pairwise/within-prompt accuracy, AUROC, ECE, and significance."""
    if len(pairwise_chosen_scores) != len(pairwise_rejected_scores):
        raise ValueError(
            "pairwise_chosen_scores and pairwise_rejected_scores must have equal length."
        )
    if len(pointwise_logits) != len(pointwise_labels):
        raise ValueError("pointwise_logits and pointwise_labels must have equal length.")
    if pairwise_prompts and len(pairwise_prompts) != len(pairwise_chosen_scores):
        raise ValueError("pairwise_prompts must match pairwise_chosen_scores length when provided.")
    if pointwise_prompts and len(pointwise_prompts) != len(pointwise_logits):
        raise ValueError("pointwise_prompts must match pointwise_logits length when provided.")
    temp = validate_positive_finite(temperature, "temperature")

    n_pairs = len(pairwise_chosen_scores)
    n_point = len(pointwise_logits)
    n_total = n_pairs + n_point
    empty_metrics = {
        "n_pairs": n_pairs,
        "n_pointwise": n_point,
        "pairwise_accuracy": None,
        "within_prompt_accuracy": None,
        "auroc": None,
        "ece": None,
        "p_value": None,
        "temperature": round(temp, 6),
    }
    if n_total == 0:
        return {
            **empty_metrics,
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                "No untouched held-out reward items were evaluated; Ship-Gate is inconclusive."
            ),
        }

    cal_p: list[float] = []
    cal_t: list[float] = []
    roc_s: list[float] = []
    roc_l: list[int] = []
    pt_s: list[float] = []
    pt_l: list[int] = []
    pair_acc = within_acc = None
    strict_w = strict_l = 0

    if n_pairs > 0:
        pw = _score_pairwise_gate(
            pairwise_chosen_scores, pairwise_rejected_scores, pairwise_prompts, temp
        )
        if pw is None:
            return gate_verdict(
                "regressed",
                reason="Non-finite reward scores detected on held-out pairs.",
                strict_gate=strict_gate,
                metrics=empty_metrics,
            )
        pair_acc = pw["pair_acc"]
        within_acc = pw["within_acc"]
        strict_w = pw["strict_w"]
        strict_l = pw["strict_l"]
        cal_p.extend(pw["cal_p"])
        cal_t.extend(pw["cal_t"])
        roc_s.extend(pw["roc_s"])
        roc_l.extend(pw["roc_l"])

    if n_point > 0:
        pt = _score_pointwise_gate(pointwise_logits, pointwise_labels, pointwise_prompts, temp)
        if pt is None:
            return gate_verdict(
                "regressed",
                reason="Non-finite reward scores detected on held-out pointwise items.",
                strict_gate=strict_gate,
                metrics={
                    **empty_metrics,
                    "pairwise_accuracy": pair_acc,
                    "within_prompt_accuracy": within_acc,
                },
            )
        cal_p.extend(pt["cal_p"])
        cal_t.extend(pt["cal_t"])
        pt_s = pt["pt_s"]
        pt_l = pt["pt_l"]
        if within_acc is None:
            within_acc = pt["within_acc"]
        if n_pairs == 0:
            roc_s = pt_s
            roc_l = pt_l

    roc_val = auroc(roc_s, roc_l)
    ece_val = expected_calibration_error(cal_p, cal_t)
    if n_pairs > 0 and n_point > 0:
        p_pair = float(mcnemar_exact(gains=strict_l, losses=strict_w)[0])
        p_pt = _auroc_permutation_pvalue(pt_s, pt_l)
        p_value = p_pair if p_pt is None else _combine_fisher_pvalues(p_pair, p_pt)
    elif n_pairs > 0:
        p_value = float(mcnemar_exact(gains=strict_l, losses=strict_w)[0])
    else:
        p_pt = _auroc_permutation_pvalue(pt_s, pt_l)
        p_value = 1.0 if p_pt is None else float(p_pt)

    metrics = {
        "n_pairs": n_pairs,
        "n_pointwise": n_point,
        "pairwise_accuracy": None if pair_acc is None else round(pair_acc, 6),
        "within_prompt_accuracy": None if within_acc is None else round(within_acc, 6),
        "auroc": None if roc_val is None else round(float(roc_val), 6),
        "ece": round(float(ece_val), 6),
        "p_value": round(p_value, 6),
        "temperature": round(temp, 6),
    }
    if n_total < min_eval_items:
        return {
            **metrics,
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Only {n_total} held-out item(s) evaluated (< {min_eval_items} minimum); "
                "reward head Ship-Gate marked inconclusive."
            ),
        }

    failures = []
    if pair_acc is not None and pair_acc < min_pairwise_accuracy:
        failures.append(f"pairwise_accuracy={pair_acc:.4f} < {min_pairwise_accuracy:.4f}")
    if roc_val is not None and roc_val < min_auroc:
        failures.append(f"auroc={roc_val:.4f} < {min_auroc:.4f}")
    if ece_val > max_ece:
        failures.append(f"ece={ece_val:.4f} > {max_ece:.4f}")
    if failures:
        return gate_verdict(
            "regressed",
            reason="Reward specialist failed held-out Ship-Gate: " + "; ".join(failures) + ".",
            strict_gate=strict_gate,
            metrics=metrics,
        )
    if not (p_value < alpha):
        return {
            **metrics,
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Reward specialist held-out performance on {n_total} item(s) is not "
                "statistically significant above 0.5 chance (one-sided binomial p="
                f"{p_value:.4g} >= alpha={alpha}). Marked inconclusive."
            ),
        }

    parts = [f"Reward specialist certified on {n_total} held-out item(s): "]
    if pair_acc is not None:
        parts.append(f"pairwise_accuracy={pair_acc:.4f}, ")
    if within_acc is not None:
        parts.append(f"within_prompt_accuracy={within_acc:.4f}, ")
    if roc_val is not None:
        parts.append(f"auroc={roc_val:.4f}, ")
    parts.append(f"ece={ece_val:.4f}, p={p_value:.4g}.")
    return gate_verdict("certified", reason="".join(parts), metrics=metrics)


def write_reward_head_bundle_manifest(
    bundle_dir: Path,
    *,
    config_filename: str = REWARD_HEAD_CONFIG_FILENAME,
    head_filename: str = REWARD_HEAD_WEIGHTS_FILENAME,
    eval_report_filename: str | None = REWARD_HEAD_EVAL_FILENAME,
    split_manifest_sha256: str,
    base_model: str,
    base_model_revision: str | None = None,
    tokenizer_fingerprint: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[Path, str]:
    """Write SHA-256 ``bundle_manifest.json`` binding every reward_head bundle artifact."""
    return write_bundle_manifest(
        bundle_dir,
        kind="reward_head",
        config_filename=config_filename,
        head_filename=head_filename,
        eval_report_filename=eval_report_filename,
        split_manifest_sha256=split_manifest_sha256,
        base_model=base_model,
        base_model_revision=base_model_revision,
        tokenizer_fingerprint=tokenizer_fingerprint,
        extra={"reward_mode": "frozen_head", **(dict(extra) if extra else {})},
    )


def verify_reward_head_bundle(
    bundle_dir: str | Path, *, include_bytes: bool = False
) -> dict[str, Any]:
    """Verify ``bundle_manifest.json`` and every declared file's SHA-256 before inference."""
    return verify_bundle_manifest(
        bundle_dir, expected_kind="reward_head", include_bytes=include_bytes
    )


def _extract_last_hidden_texts(
    model: Any, tokenizer: Any, texts: Sequence[str], max_seq_len: int
) -> Any:
    import numpy as np
    import torch

    dev = next(model.parameters()).device
    vecs: list[Any] = []
    with torch.no_grad():
        for txt in texts:
            enc = {
                k: v.to(dev)
                for k, v in tokenizer(
                    txt, return_tensors="pt", truncation=True, max_length=max_seq_len
                ).items()
            }
            out = model(**enc, output_hidden_states=True)
            vecs.append(out.hidden_states[-1][0, -1, :].detach().float().cpu().numpy())
    return np.stack(vecs, axis=0)


@dataclass(frozen=True)
class RewardScore:
    """Scalar reward prediction returned by :meth:`RewardHandle.score`."""

    score: float
    probability: float
    raw_logit: float
    bundle_manifest_sha256: str = ""


class RewardHandle:
    """Verified local runtime handle for a frozen-backbone scalar reward head bundle."""

    def __init__(
        self,
        *,
        weight: Any,
        bias: float,
        temperature: float,
        config: dict[str, Any],
        bundle_dir: Path,
        bundle_manifest_sha256: str,
        feature_extractor: Callable[[Sequence[str]], Any] | None = None,
    ) -> None:
        self._weight = weight
        self._bias = float(bias)
        self._temperature = float(temperature)
        self.config = config
        self.bundle_dir = bundle_dir
        self.bundle_manifest_sha256 = bundle_manifest_sha256
        self._feature_extractor = feature_extractor
        self._lazy_backbone: tuple[Any, Any] | None = None

    @property
    def hidden_size(self) -> int:
        return int(self.config["hidden_size"])

    @property
    def base_model(self) -> str:
        return str(self.config["base_model"])

    def _extract_features(self, texts: Sequence[str]) -> Any:
        if self._feature_extractor is not None:
            return self._feature_extractor(texts)
        if self._lazy_backbone is None:
            mod, tok, _ = load_frozen_causal_backbone(
                self.base_model, device="auto", ensure_pad_token=True
            )
            self._lazy_backbone = (mod, tok)
        mod, tok = self._lazy_backbone
        return _extract_last_hidden_texts(
            mod, tok, texts, int(self.config.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
        )

    def _score_feature_vector(self, feat: Any) -> RewardScore:
        import numpy as np

        h = np.asarray(feat, dtype=np.float64).reshape(-1)
        if h.shape[0] != self.hidden_size:
            raise ContractMismatch(
                f"RewardHead hidden_size mismatch: expected {self.hidden_size}, got {h.shape[0]}.",
                errors=(f"hidden_size mismatch: expected {self.hidden_size}, got {h.shape[0]}",),
            )
        raw_logit = float(np.dot(self._weight, h) + self._bias)
        scaled = raw_logit / self._temperature
        return RewardScore(
            score=scaled,
            probability=_sigmoid(scaled),
            raw_logit=raw_logit,
            bundle_manifest_sha256=self.bundle_manifest_sha256,
        )

    def score(self, prompt: Any, completion: Any = None, *, features: Any = None) -> RewardScore:
        """Score a single ``(prompt, completion)`` or pre-extracted feature vector."""
        if features is not None:
            return self._score_feature_vector(features)
        return self._score_feature_vector(
            self._extract_features(
                [_format_pair_text(flatten_text(prompt), flatten_text(completion))]
            )[0]
        )

    def score_batch(
        self, items: Sequence[tuple[Any, Any] | str], *, features: Sequence[Any] | None = None
    ) -> list[RewardScore]:
        """Score a batch of ``(prompt, completion)`` pairs or strings."""
        if features is not None:
            return [self._score_feature_vector(f) for f in features]
        texts = [
            _format_pair_text(flatten_text(it[0]), flatten_text(it[1]))
            if isinstance(it, tuple) and len(it) == 2
            else flatten_text(it)
            for it in items
        ]
        if not texts:
            return []
        feats = self._extract_features(texts)
        return [self._score_feature_vector(feats[i]) for i in range(len(texts))]

    def compare(
        self,
        prompt: Any,
        chosen: Any,
        rejected: Any,
        *,
        chosen_features: Any = None,
        rejected_features: Any = None,
    ) -> dict[str, Any]:
        """Score and compare ``chosen`` vs ``rejected`` responses for ``prompt``."""
        c_res = self.score(prompt, chosen, features=chosen_features)
        r_res = self.score(prompt, rejected, features=rejected_features)
        margin = c_res.score - r_res.score
        return {
            "chosen_score": c_res.score,
            "rejected_score": r_res.score,
            "margin": margin,
            "preference_probability": _sigmoid(margin),
            "preferred": "chosen" if c_res.score >= r_res.score else "rejected",
            "bundle_manifest_sha256": self.bundle_manifest_sha256,
        }


def open_reward_head(
    bundle_dir: str | Path,
    *,
    feature_extractor: Callable[[Sequence[str]], Any] | None = None,
    expected_base_model: str | None = None,
    verify: bool = True,
) -> RewardHandle:
    """Verify and open a saved ``reward_head`` specialist bundle without importing PyTorch."""
    import numpy as np

    root = Path(bundle_dir)
    config, weights_bytes, manifest_sha, _ = load_verified_bundle_files(
        root,
        expected_kind="reward_head",
        config_filename=REWARD_HEAD_CONFIG_FILENAME,
        weights_filename=REWARD_HEAD_WEIGHTS_FILENAME,
        verify=verify,
    )
    if expected_base_model is not None and str(config.get("base_model")) != str(
        expected_base_model
    ):
        raise ContractMismatch(
            (
                f"RewardHead base_model {config.get('base_model')!r} does not match expected "
                f"{expected_base_model!r}."
            ),
            errors=(
                (
                    f"base_model mismatch: expected {expected_base_model!r}, got "
                    f"{config.get('base_model')!r}"
                ),
            ),
        )
    tensors = load_safetensors_numpy(weights_bytes, name=REWARD_HEAD_WEIGHTS_FILENAME)
    if "weight" not in tensors or "bias" not in tensors:
        raise IntegrityError(
            f"{REWARD_HEAD_WEIGHTS_FILENAME} must contain 'weight' and 'bias' tensors."
        )
    weight = np.asarray(tensors["weight"], dtype=np.float64).reshape(-1)
    bias = float(np.asarray(tensors["bias"], dtype=np.float64).reshape(-1)[0])
    expected_h = int(config["hidden_size"])
    if weight.shape[0] != expected_h:
        raise IntegrityError(
            (
                f"RewardHead weight dim {weight.shape[0]} does not match config hidden_size="
                f"{expected_h}."
            )
        )
    temp = validate_positive_finite(
        config.get("temperature", 1.0), "reward_head temperature", err_cls=IntegrityError
    )
    return RewardHandle(
        weight=weight,
        bias=bias,
        temperature=temp,
        config=config,
        bundle_dir=root,
        bundle_manifest_sha256=manifest_sha,
        feature_extractor=feature_extractor,
    )


def _resolve_reward_head_config(recipe: Any) -> dict[str, Any]:
    raw = getattr(getattr(recipe, "transform", None), "reward_head", None)
    cfg: dict[str, Any] = (
        dict(raw)
        if isinstance(raw, Mapping)
        else (
            raw.model_dump(exclude_none=True)
            if raw is not None and hasattr(raw, "model_dump")
            else {}
        )
    )
    ta = getattr(recipe, "trainer_args", None)
    if isinstance(ta, Mapping):
        for key in (
            "rubric",
            "max_seq_len",
            "epochs",
            "weight_decay",
            "select_fraction",
            "report_fraction",
            "min_eval_items",
            "min_pairwise_accuracy",
            "min_auroc",
            "max_ece",
            "pointwise_weight",
            "pairwise_weight",
        ):
            if key not in cfg and key in ta:
                cfg[key] = ta[key]
    return cfg


def _fit_linear_reward_head_numpy(
    *,
    pair_train: tuple[Any, Any] | None,
    point_train: tuple[Any, Any] | None,
    pair_select: tuple[Any, Any] | None,
    point_select: tuple[Any, Any] | None,
    hidden_size: int,
    lrs: Sequence[float] = DEFAULT_LRS,
    epochs: int = DEFAULT_EPOCHS,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    pairwise_weight: float = 1.0,
    pointwise_weight: float = 1.0,
) -> dict[str, Any]:
    """Deterministic float64 L2-regularized AdamW gradient solver (zero torch needed)."""
    import numpy as np

    def _sig(x: Any) -> Any:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def _eval_loss(w: Any, b: float, p_pair: Any, p_point: Any) -> float:
        total = parts = 0.0
        if p_pair is not None and len(p_pair[0]) > 0:
            total += pairwise_weight * float(
                np.mean(np.logaddexp(0.0, -((p_pair[0] - p_pair[1]) @ w)))
            )
            parts += pairwise_weight
        if p_point is not None and len(p_point[0]) > 0:
            logits = p_point[0] @ w + b
            total += pointwise_weight * float(
                np.mean(np.logaddexp(0.0, logits) - p_point[1] * logits)
            )
            parts += pointwise_weight
        return total / max(parts, 1e-12)

    best_w = np.zeros(hidden_size, dtype=np.float64)
    best_b = 0.0
    best_lr = 0.0
    best_epoch = 0
    total_steps = 0
    best_sel = last_tr = _eval_loss(
        best_w, best_b, pair_select or pair_train, point_select or point_train
    )
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    for lr in lrs:
        w = np.zeros(hidden_size, dtype=np.float64)
        b = 0.0
        m_w = np.zeros_like(w)
        v_w = np.zeros_like(w)
        m_b = 0.0
        v_b = 0.0
        stale = 0
        local_best = math.inf
        for ep in range(1, epochs + 1):
            total_steps += 1
            gw = np.zeros_like(w)
            gb = 0.0
            wsum = 0.0
            if pair_train is not None and len(pair_train[0]) > 0:
                dh = pair_train[0] - pair_train[1]
                gw += pairwise_weight * (dh.T @ (-_sig(-(dh @ w)))) / float(len(dh))
                wsum += pairwise_weight
            if point_train is not None and len(point_train[0]) > 0:
                h_pt, y_pt = point_train
                err = _sig(h_pt @ w + b) - y_pt
                gw += pointwise_weight * (h_pt.T @ err) / float(len(h_pt))
                gb += pointwise_weight * float(np.mean(err))
                wsum += pointwise_weight
            if wsum > 0.0:
                gw = gw / wsum
                gb = gb / wsum
            m_w = beta1 * m_w + (1.0 - beta1) * gw
            v_w = beta2 * v_w + (1.0 - beta2) * (gw * gw)
            m_b = beta1 * m_b + (1.0 - beta1) * gb
            v_b = beta2 * v_b + (1.0 - beta2) * (gb * gb)
            w = w * (1.0 - lr * weight_decay) - lr * (m_w / (1.0 - beta1**ep)) / (
                np.sqrt(v_w / (1.0 - beta2**ep)) + eps
            )
            b = b - lr * (m_b / (1.0 - beta1**ep)) / (math.sqrt(v_b / (1.0 - beta2**ep)) + eps)
            last_tr = _eval_loss(w, b, pair_train, point_train)
            sel_loss = _eval_loss(w, b, pair_select or pair_train, point_select or point_train)
            if sel_loss < local_best - 1e-6:
                local_best = sel_loss
                stale = 0
            else:
                stale += 1
            if sel_loss < best_sel - 1e-6:
                best_sel = sel_loss
                best_w = w.copy()
                best_b = float(b)
                best_lr = float(lr)
                best_epoch = ep
            if stale >= DEFAULT_PATIENCE:
                break
    return {
        "weight": best_w,
        "bias": best_b,
        "best_lr": best_lr,
        "best_epoch": best_epoch,
        "select_loss": float(best_sel),
        "train_loss": float(last_tr),
        "steps_completed": total_steps,
    }


def _extract_backbone_features(
    model_id: str, texts: Sequence[str], *, max_seq_len: int
) -> tuple[Any, str | None, str]:
    model, tokenizer, _ = load_frozen_causal_backbone(
        model_id, device="auto", ensure_pad_token=True
    )
    revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    tok_fp = tokenizer_basic_fingerprint(
        tokenizer, include_class=False, include_chat_template=False
    )
    feats = _extract_last_hidden_texts(model, tokenizer, texts, max_seq_len)
    release_torch_model(model)
    return feats, revision, tok_fp


def _calibrate_reward_temperature(
    weight: Any,
    bias: float,
    pair_select: tuple[Any, Any] | None,
    point_select: tuple[Any, Any] | None,
) -> float:
    if pair_select is None and point_select is None:
        return 1.0

    def _cal_nll(temp: float) -> float:
        losses: list[float] = []
        if pair_select is not None:
            for m in ((pair_select[0] - pair_select[1]) @ weight) / temp:
                fm = float(m)
                losses.append(
                    math.log1p(math.exp(-fm)) if fm >= 0 else -fm + math.log1p(math.exp(fm))
                )
        if point_select is not None:
            for lg, y in zip(
                (point_select[0] @ weight + bias) / temp, point_select[1], strict=True
            ):
                flg = float(lg)
                fy = float(y)
                sp = flg + math.log1p(math.exp(-flg)) if flg >= 0 else math.log1p(math.exp(flg))
                losses.append(sp - fy * flg)
        return (sum(losses) / len(losses)) if losses else 0.0

    return fit_temperature(_cal_nll)


def run_reward_head_recipe(
    recipe: Any,
    *,
    rows: Sequence[Mapping[str, Any]],
    run_dir: Path,
    output_dir: Path,
    eval_mode: str = "fast",
    verbose: bool = False,
    feature_extractor: Callable[[Sequence[str]], Any] | None = None,
) -> Any:
    """Train a fast frozen-backbone scalar ``Linear(H, 1)`` reward head specialist."""
    import numpy as np
    import safetensors.numpy as st_np

    from actuator.adapters.specialist import SpecialistRunResult
    from actuator.eval.heldout import HeldoutScore

    _ = run_dir, verbose
    started = time.perf_counter()
    cfg = _resolve_reward_head_config(recipe)
    rubric = cfg.get("rubric")
    norm = normalize_reward_rows(rows, rubric=rubric)
    all_items: list[dict[str, Any]] = [*norm["pairwise"], *norm["pointwise"]]

    model_id = str(getattr(recipe, "model", None) or DEFAULT_REWARD_HEAD_MODEL)
    seed = int(getattr(getattr(recipe, "run", None), "seed", 42) or 42)
    max_seq_len = int(cfg.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    split = group_split_indices(
        [item["split_key"] for item in all_items],
        seed=seed,
        select_fraction=float(cfg.get("select_fraction", DEFAULT_SELECT_FRACTION))
        if len(all_items) >= 3
        else 0.0,
        report_fraction=float(cfg.get("report_fraction", DEFAULT_REPORT_FRACTION))
        if len(all_items) >= 2
        else 0.0,
    )
    split_manifest = {
        "seed": seed,
        "counts": {
            "train": len(split["train"]),
            "select": len(split["select"]),
            "report": len(split["report"]),
            "total": len(all_items),
        },
        "train_indices": split["train"],
        "select_indices": split["select"],
        "report_indices": split["report"],
    }
    split_manifest_sha = sha256_json(split_manifest)

    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    for item in all_items:
        keys = ("chosen_text", "rejected_text") if item["kind"] == "pairwise" else ("text",)
        out_keys = (
            ("chosen_feat_idx", "rejected_feat_idx")
            if item["kind"] == "pairwise"
            else ("feat_idx",)
        )
        for k, ok in zip(keys, out_keys, strict=True):
            txt = item[k]
            if txt not in text_to_idx:
                text_to_idx[txt] = len(unique_texts)
                unique_texts.append(txt)
            item[ok] = text_to_idx[txt]

    if feature_extractor is not None:
        feats = np.asarray(feature_extractor(unique_texts), dtype=np.float64)
        base_rev = None
        tok_fp = sha256_json({"extractor": "custom"})
    else:
        feats_raw, base_rev, tok_fp = _extract_backbone_features(
            model_id, unique_texts, max_seq_len=max_seq_len
        )
        feats = np.asarray(feats_raw, dtype=np.float64)
    if feats.ndim != 2 or feats.shape[0] != len(unique_texts):
        raise ActuatorRefusal(
            (
                f"Feature extractor returned shape {tuple(feats.shape)}; expected ("
                f"{len(unique_texts)}, H)."
            )
        )
    hidden_size = int(feats.shape[1])

    def _pack_fold(indices: Sequence[int]) -> tuple[tuple[Any, Any] | None, tuple[Any, Any] | None]:
        c_l = []
        r_l = []
        pt_h = []
        pt_y = []
        for idx in indices:
            it = all_items[idx]
            if it["kind"] == "pairwise":
                c_l.append(feats[it["chosen_feat_idx"]])
                r_l.append(feats[it["rejected_feat_idx"]])
            else:
                pt_h.append(feats[it["feat_idx"]])
                pt_y.append(float(it["target"]))
        return ((np.stack(c_l, axis=0), np.stack(r_l, axis=0)) if c_l else None), (
            (np.stack(pt_h, axis=0), np.asarray(pt_y, dtype=np.float64)) if pt_h else None
        )

    pair_train, point_train = _pack_fold(split["train"])
    pair_select, point_select = _pack_fold(split["select"])
    pair_report, point_report = _pack_fold(split["report"])
    fit = _fit_linear_reward_head_numpy(
        pair_train=pair_train,
        point_train=point_train,
        pair_select=pair_select,
        point_select=point_select,
        hidden_size=hidden_size,
        epochs=int(cfg.get("epochs", DEFAULT_EPOCHS)),
        weight_decay=float(cfg.get("weight_decay", DEFAULT_WEIGHT_DECAY)),
        pairwise_weight=float(cfg.get("pairwise_weight", 1.0)),
        pointwise_weight=float(cfg.get("pointwise_weight", 1.0)),
    )
    weight = np.asarray(fit["weight"], dtype=np.float64)
    bias = float(fit["bias"])
    has_select = pair_select is not None or point_select is not None
    temperature = _calibrate_reward_temperature(weight, bias, pair_select, point_select)

    rep_c = (
        [float(v) for v in (pair_report[0] @ weight + bias)]
        if (eval_mode != "none" and pair_report is not None)
        else []
    )
    rep_r = (
        [float(v) for v in (pair_report[1] @ weight + bias)]
        if (eval_mode != "none" and pair_report is not None)
        else []
    )
    rep_pp = (
        [
            str(all_items[i].get("prompt") or all_items[i].get("split_key") or i)
            for i in split["report"]
            if all_items[i]["kind"] == "pairwise"
        ]
        if (eval_mode != "none" and pair_report is not None)
        else []
    )
    rep_pl = (
        [float(v) for v in (point_report[0] @ weight + bias)]
        if (eval_mode != "none" and point_report is not None)
        else []
    )
    rep_py = (
        [float(v) for v in point_report[1]]
        if (eval_mode != "none" and point_report is not None)
        else []
    )
    rep_ptp = (
        [
            str(all_items[i].get("prompt") or all_items[i].get("split_key") or i)
            for i in split["report"]
            if all_items[i]["kind"] == "pointwise"
        ]
        if (eval_mode != "none" and point_report is not None)
        else []
    )

    gate = evaluate_reward_ship_gate(
        pairwise_chosen_scores=rep_c,
        pairwise_rejected_scores=rep_r,
        pairwise_prompts=rep_pp,
        pointwise_logits=rep_pl,
        pointwise_labels=rep_py,
        pointwise_prompts=rep_ptp,
        temperature=temperature,
        min_eval_items=int(cfg.get("min_eval_items", DEFAULT_MIN_EVAL_ITEMS)),
        min_pairwise_accuracy=float(cfg.get("min_pairwise_accuracy", 0.55)),
        min_auroc=float(cfg.get("min_auroc", 0.55)),
        max_ece=float(cfg.get("max_ece", 0.25)),
        strict_gate=bool(getattr(getattr(recipe, "eval", None), "strict_gate", False)),
    )

    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    st_np.save_file(
        {
            "weight": np.asarray(weight.reshape(1, hidden_size), dtype=np.float32),
            "bias": np.asarray([bias], dtype=np.float32),
        },
        str(bundle_dir / REWARD_HEAD_WEIGHTS_FILENAME),
    )
    write_json_file(
        bundle_dir / REWARD_HEAD_CONFIG_FILENAME,
        {
            "format": REWARD_HEAD_ARTIFACT_KIND,
            "format_version": 1,
            "reward_mode": "frozen_head",
            "base_model": model_id,
            "base_model_revision": base_rev,
            "tokenizer_fingerprint": tok_fp,
            "hidden_size": hidden_size,
            "max_seq_len": max_seq_len,
            "rubric": rubric,
            "loss_modes": norm["loss_modes"],
            "temperature": round(float(temperature), 6),
            "calibrated": bool(has_select),
            "head_file": REWARD_HEAD_WEIGHTS_FILENAME,
        },
    )
    eval_report = {
        "kind": "reward_head",
        "reward_mode": "frozen_head",
        "base_model": model_id,
        "loss_modes": norm["loss_modes"],
        "data_counts": norm["counts"],
        "split": split_manifest["counts"],
        "split_manifest_sha256": split_manifest_sha,
        "training": {
            "best_lr": fit["best_lr"],
            "best_epoch": fit["best_epoch"],
            "select_loss": round(float(fit["select_loss"]), 6),
            "temperature": round(float(temperature), 6),
        },
        "ship_gate": gate,
    }
    write_json_file(bundle_dir / REWARD_HEAD_EVAL_FILENAME, eval_report)
    _, manifest_sha = write_reward_head_bundle_manifest(
        bundle_dir,
        split_manifest_sha256=split_manifest_sha,
        base_model=model_id,
        base_model_revision=base_rev,
        tokenizer_fingerprint=tok_fp,
        extra={"loss_modes": norm["loss_modes"]},
    )

    pair_outcomes = (
        tuple(1.0 if c > r else (0.5 if c == r else 0.0) for c, r in zip(rep_c, rep_r, strict=True))
        if rep_c
        else ()
    )
    elapsed = time.perf_counter() - started
    return SpecialistRunResult(
        kind="reward_head",
        output_dir=bundle_dir,
        bundle_dir=bundle_dir,
        bundle_manifest_sha256=manifest_sha,
        artifact_kind=REWARD_HEAD_ARTIFACT_KIND,
        steps_completed=int(fit["steps_completed"]),
        train_loss=float(fit["train_loss"]),
        elapsed_seconds=elapsed,
        baseline_heldout=HeldoutScore(
            metric="pairwise_accuracy", values=tuple(0.5 for _ in pair_outcomes)
        )
        if pair_outcomes
        else None,
        trained_heldout=HeldoutScore(metric="pairwise_accuracy", values=pair_outcomes)
        if pair_outcomes
        else None,
        eval_report=eval_report,
        training_summary={
            "method": "reward_head",
            "reward_mode": "frozen_head",
            "base_model": model_id,
            "loss_modes": norm["loss_modes"],
            "steps_completed": int(fit["steps_completed"]),
            "train_loss": float(fit["train_loss"]),
            "elapsed_seconds": round(elapsed, 3),
            "split": split_manifest["counts"],
            "bundle_manifest_sha256": manifest_sha,
        },
        ship_gate_summary=gate,
    )
