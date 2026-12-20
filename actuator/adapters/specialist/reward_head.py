"""Model-agnostic fast frozen-backbone scalar reward head specialist (``reward_head``).

Complements full/LoRA ``transform.kind: reward`` (TRL ``RewardTrainer``) with a fast
frozen-backbone ``Linear(H, 1)`` scalar reward head (``reward_mode="frozen_head"``) that
extracts hidden states in a single frozen pass, unloads the backbone, and trains jointly on:
- **Pairwise preference rows** via Bradley-Terry logistic loss ``-logsigmoid(r_chosen - r_rejected)``
- **Pointwise rubric rows** (``scores[rubric]`` or ``score`` in ``[0, 1]``) via ``BCEWithLogitsLoss``

Emits an honest held-out Ship-Gate verdict (pairwise accuracy, AUROC, and calibration ECE),
binds all artifacts in SHA-256 ``bundle_manifest.json``, and provides a zero-top-level-torch
:class:`RewardHandle` loader (:func:`open_reward_head`).
"""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import math
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.adapters.specialist.policy import (
    BUNDLE_MANIFEST_FILENAME,
    BUNDLE_MANIFEST_SCHEMA,
    ContractMismatch,
    IntegrityError,
    _sigmoid,
    auroc,
    expected_calibration_error,
    fit_temperature,
    group_split_indices,
    normalize_prompt_key,
    sha256_file,
    sha256_json,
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


# ---------------------------------------------------------------------------
# Pure-Python helpers, row normalization & Ship-Gate (zero torch)
# ---------------------------------------------------------------------------


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, Mapping) and "role" in item:
                role = str(item.get("role") or "user").upper()
                parts.append(f"{role}: {_flatten_text(item.get('content'))}")
            else:
                parts.append(_flatten_text(item))
        return "\n".join(p for p in parts if p)
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def _format_pair_text(prompt: str, response: str) -> str:
    if prompt and response:
        return f"PROMPT:\n{prompt}\n\nRESPONSE:\n{response}"
    return response or prompt


def _extract_pointwise_target(
    row: Mapping[str, Any],
    *,
    rubric: str | None = None,
) -> float | None:
    raw_scores = row.get("scores")
    if isinstance(raw_scores, Mapping):
        if rubric is not None:
            if rubric in raw_scores:
                val = raw_scores[rubric]
            else:
                return None
        elif len(raw_scores) == 1:
            val = next(iter(raw_scores.values()))
        else:
            numeric = [
                float(v)
                for v in raw_scores.values()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            ]
            if not numeric:
                return None
            val = sum(numeric) / len(numeric)
    elif row.get("score") is not None:
        val = row.get("score")
    elif row.get("label") is not None:
        val = row.get("label")
    else:
        return None

    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        fval = float(val)
        if math.isfinite(fval) and 0.0 <= fval <= 1.0:
            return fval
    return None


def normalize_reward_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    rubric: str | None = None,
) -> dict[str, Any]:
    """Normalize mixed pairwise preference and pointwise rubric rows for reward-head training."""
    pairwise: list[dict[str, Any]] = []
    pointwise: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        prompt = _flatten_text(row.get("prompt") or row.get("question") or "")
        split_key = str(
            row.get("group_id")
            or row.get("split_key")
            or normalize_prompt_key(prompt or row.get("chosen") or row.get("completion") or idx)
        )

        if row.get("chosen") is not None and row.get("rejected") is not None:
            chosen_txt = _flatten_text(row.get("chosen"))
            rejected_txt = _flatten_text(row.get("rejected"))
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
            comp_txt = _flatten_text(comp_raw)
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

    modes: list[str] = []
    if pairwise:
        modes.append("pairwise_bradley_terry")
    if pointwise:
        modes.append("pointwise_bce")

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
    """One-sided Mann-Whitney U / permutation test for ``AUROC > 0.5`` (tie-exact).

    Uses exact enumeration over all ``C(n, n_pos)`` label permutations whenever
    ``C(n, n_pos) <= exact_max_combinations`` and a deterministic seeded Monte Carlo
    permutation test otherwise. Immune to class-imbalance gaming (e.g. 7/8 positive
    predictions with AUROC ~0.57 can never reach ``p < 0.05``).
    """
    n = len(scores)
    if n == 0 or n != len(labels):
        return None
    bin_labels = [1 if int(y) != 0 else 0 for y in labels]
    n_pos = sum(bin_labels)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    # Compute exact integer doubled midranks (2 * r_i), handling ties cleanly with zero float drift.
    order = sorted(range(n), key=lambda idx: float(scores[idx]))
    doubled_ranks = [0] * n
    pos_idx = 0
    while pos_idx < n:
        end_idx = pos_idx + 1
        val = float(scores[order[pos_idx]])
        while end_idx < n and float(scores[order[end_idx]]) == val:
            end_idx += 1
        # 1-indexed ranks [pos_idx + 1 .. end_idx] -> sum of endpoints = (pos_idx + 1) + end_idx
        rank_x2 = (pos_idx + 1) + end_idx
        for k in range(pos_idx, end_idx):
            doubled_ranks[order[k]] = rank_x2
        pos_idx = end_idx

    obs_pos_sum = sum(r for r, y in zip(doubled_ranks, bin_labels, strict=True) if y == 1)
    total_sum = sum(doubled_ranks)
    obs_neg_sum = total_sum - obs_pos_sum

    # Choose the smaller class size so combinations/samples are minimal and exact.
    use_neg = n_neg < n_pos
    subset_k = n_neg if use_neg else n_pos
    total_combs = math.comb(n, subset_k)

    if total_combs <= exact_max_combinations:
        ge_count = 0
        if use_neg:
            for combo in itertools.combinations(doubled_ranks, subset_k):
                if sum(combo) <= obs_neg_sum:
                    ge_count += 1
        else:
            for combo in itertools.combinations(doubled_ranks, subset_k):
                if sum(combo) >= obs_pos_sum:
                    ge_count += 1
        return float(ge_count) / float(total_combs)

    rng = random.Random(seed)
    ge_count = 0
    if use_neg:
        for _ in range(n_permutations):
            if sum(rng.sample(doubled_ranks, subset_k)) <= obs_neg_sum:
                ge_count += 1
    else:
        for _ in range(n_permutations):
            if sum(rng.sample(doubled_ranks, subset_k)) >= obs_pos_sum:
                ge_count += 1
    return float(ge_count + 1) / float(n_permutations + 1)


def _combine_fisher_pvalues(p1: float, p2: float) -> float:
    """Combine two independent one-sided p-values via exact Fisher chi-square(df=4) tail."""
    c1 = min(1.0, max(1e-300, float(p1)))
    c2 = min(1.0, max(1e-300, float(p2)))
    half_stat = -(math.log(c1) + math.log(c2))
    return float(min(1.0, math.exp(-half_stat) * (1.0 + half_stat)))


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
    """Evaluate untouched held-out pairwise accuracy, within-prompt ranking accuracy, pooled
    AUROC, calibration ECE, and exact one-sided significance above 0.5 for Ship-Gate."""
    if len(pairwise_chosen_scores) != len(pairwise_rejected_scores):
        raise ValueError("pairwise_chosen_scores and pairwise_rejected_scores must have equal length.")
    if len(pointwise_logits) != len(pointwise_labels):
        raise ValueError("pointwise_logits and pointwise_labels must have equal length.")
    if pairwise_prompts and len(pairwise_prompts) != len(pairwise_chosen_scores):
        raise ValueError("pairwise_prompts must match pairwise_chosen_scores length when provided.")
    if pointwise_prompts and len(pointwise_prompts) != len(pointwise_logits):
        raise ValueError("pointwise_prompts must match pointwise_logits length when provided.")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive finite, got {temperature!r}")

    n_pairs = len(pairwise_chosen_scores)
    n_point = len(pointwise_logits)
    n_total = n_pairs + n_point

    if n_total == 0:
        return {
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "n_pairs": 0,
            "n_pointwise": 0,
            "pairwise_accuracy": None,
            "within_prompt_accuracy": None,
            "auroc": None,
            "ece": None,
            "p_value": None,
            "temperature": round(float(temperature), 6),
            "reason": "No untouched held-out reward items were evaluated; Ship-Gate is inconclusive.",
        }

    # Pairwise accuracy, within-prompt ranking accuracy, & calibrated pairwise probabilities
    pairwise_acc: float | None = None
    within_prompt_acc: float | None = None
    cal_probs: list[float] = []
    cal_targets: list[float] = []
    roc_scores: list[float] = []
    roc_labels: list[int] = []
    pt_scores: list[float] = []
    pt_labels: list[int] = []
    pair_wins_strict = 0
    pair_losses_strict = 0

    if n_pairs > 0:
        wins = 0.0
        prompt_groups: dict[str, list[float]] = {}
        for idx, (rc, rr) in enumerate(zip(pairwise_chosen_scores, pairwise_rejected_scores, strict=True)):
            fc, fr = float(rc), float(rr)
            if not (math.isfinite(fc) and math.isfinite(fr)):
                return {
                    "status": "blocked" if strict_gate else "regressed",
                    "verdict": "regressed",
                    "certified": False,
                    "blocks_export": bool(strict_gate),
                    "n_pairs": n_pairs,
                    "n_pointwise": n_point,
                    "pairwise_accuracy": None,
                    "within_prompt_accuracy": None,
                    "auroc": None,
                    "ece": None,
                    "p_value": None,
                    "temperature": round(float(temperature), 6),
                    "reason": "Non-finite reward scores detected on held-out pairs.",
                }
            if fc > fr:
                win_val = 1.0
                pair_wins_strict += 1
            elif fc == fr:
                win_val = 0.5
            else:
                win_val = 0.0
                pair_losses_strict += 1
            wins += win_val
            if pairwise_prompts:
                pkey = str(pairwise_prompts[idx])
                prompt_groups.setdefault(pkey, []).append(win_val)
            margin = (fc - fr) / float(temperature)
            p_win = _sigmoid(margin)
            cal_probs.extend((p_win, 1.0 - p_win))
            cal_targets.extend((1.0, 0.0))
            roc_scores.extend((fc, fr))
            roc_labels.extend((1, 0))
        pairwise_acc = wins / n_pairs
        if prompt_groups:
            within_prompt_acc = sum(sum(v) / len(v) for v in prompt_groups.values()) / len(prompt_groups)
        else:
            within_prompt_acc = pairwise_acc

    if n_point > 0:
        pt_prompt_groups: dict[str, list[tuple[float, float]]] = {}
        for idx, (logit, target) in enumerate(zip(pointwise_logits, pointwise_labels, strict=True)):
            fl, ft = float(logit), float(target)
            if not (math.isfinite(fl) and math.isfinite(ft)):
                return {
                    "status": "blocked" if strict_gate else "regressed",
                    "verdict": "regressed",
                    "certified": False,
                    "blocks_export": bool(strict_gate),
                    "n_pairs": n_pairs,
                    "n_pointwise": n_point,
                    "pairwise_accuracy": pairwise_acc,
                    "within_prompt_accuracy": within_prompt_acc,
                    "auroc": None,
                    "ece": None,
                    "p_value": None,
                    "temperature": round(float(temperature), 6),
                    "reason": "Non-finite reward scores detected on held-out pointwise items.",
                }
            prob = _sigmoid(fl / float(temperature))
            cal_probs.append(prob)
            cal_targets.append(ft)
            bin_label = 1 if ft >= 0.5 else 0
            pt_scores.append(fl)
            pt_labels.append(bin_label)
            if pointwise_prompts:
                pt_prompt_groups.setdefault(str(pointwise_prompts[idx]), []).append((fl, ft))
            if n_pairs == 0:
                roc_scores.append(fl)
                roc_labels.append(bin_label)
        if within_prompt_acc is None and pt_prompt_groups:
            group_accs: list[float] = []
            for entries in pt_prompt_groups.values():
                if len(entries) < 2:
                    continue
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
                        if hi_s > lo_s:
                            conc += 1.0
                        elif hi_s == lo_s:
                            conc += 0.5
                if pairs_cnt > 0:
                    group_accs.append(conc / pairs_cnt)
            if group_accs:
                within_prompt_acc = sum(group_accs) / len(group_accs)

    roc_val = auroc(roc_scores, roc_labels)
    ece_val = expected_calibration_error(cal_probs, cal_targets)

    # Exact one-sided significance above 0.5 chance:
    # - Pairwise items: exact one-sided binomial sign test over chosen > rejected wins.
    # - Pointwise items: exact / seeded-Monte-Carlo one-sided Mann-Whitney U permutation test
    #   for AUROC > 0.5 (immune to class-imbalance gaming).
    # - Mixed pairwise + pointwise: exact Fisher combination of both valid p-values.
    if n_pairs > 0 and n_point > 0:
        p_pair = float(mcnemar_exact(gains=pair_losses_strict, losses=pair_wins_strict)[0])
        p_point = _auroc_permutation_pvalue(pt_scores, pt_labels)
        p_value = p_pair if p_point is None else _combine_fisher_pvalues(p_pair, p_point)
    elif n_pairs > 0:
        p_value = float(mcnemar_exact(gains=pair_losses_strict, losses=pair_wins_strict)[0])
    else:
        p_point = _auroc_permutation_pvalue(pt_scores, pt_labels)
        p_value = 1.0 if p_point is None else float(p_point)

    metrics = {
        "n_pairs": n_pairs,
        "n_pointwise": n_point,
        "pairwise_accuracy": None if pairwise_acc is None else round(pairwise_acc, 6),
        "within_prompt_accuracy": None if within_prompt_acc is None else round(within_prompt_acc, 6),
        "auroc": None if roc_val is None else round(float(roc_val), 6),
        "ece": round(float(ece_val), 6),
        "p_value": round(p_value, 6),
        "temperature": round(float(temperature), 6),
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

    failures: list[str] = []
    if pairwise_acc is not None and pairwise_acc < min_pairwise_accuracy:
        failures.append(f"pairwise_accuracy={pairwise_acc:.4f} < {min_pairwise_accuracy:.4f}")
    if roc_val is not None and roc_val < min_auroc:
        failures.append(f"auroc={roc_val:.4f} < {min_auroc:.4f}")
    if ece_val > max_ece:
        failures.append(f"ece={ece_val:.4f} > {max_ece:.4f}")

    if failures:
        return {
            **metrics,
            "status": "blocked" if strict_gate else "regressed",
            "verdict": "regressed",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": "Reward specialist failed held-out Ship-Gate: " + "; ".join(failures) + ".",
        }

    if not (p_value < alpha):
        return {
            **metrics,
            "status": "indeterminate",
            "verdict": "inconclusive",
            "certified": False,
            "blocks_export": bool(strict_gate),
            "reason": (
                f"Reward specialist held-out performance on {n_total} item(s) is not statistically "
                f"significant above 0.5 chance (one-sided binomial p={p_value:.4g} >= alpha={alpha}). "
                "Marked inconclusive."
            ),
        }

    return {
        **metrics,
        "status": "certified",
        "verdict": "improved",
        "certified": True,
        "blocks_export": False,
        "reason": (
            f"Reward specialist certified on {n_total} held-out item(s): "
            + (f"pairwise_accuracy={pairwise_acc:.4f}, " if pairwise_acc is not None else "")
            + (
                f"within_prompt_accuracy={within_prompt_acc:.4f}, "
                if within_prompt_acc is not None
                else ""
            )
            + (f"auroc={roc_val:.4f}, " if roc_val is not None else "")
            + f"ece={ece_val:.4f}, p={p_value:.4g}."
        ),
    }


# ---------------------------------------------------------------------------
# Bundle Manifest Integrity (SHA-256, TOCTOU-free, zero torch)
# ---------------------------------------------------------------------------


def _safe_bundle_path(bundle_dir: Path, rel_name: Any) -> Path:
    if (
        not isinstance(rel_name, str)
        or not rel_name
        or rel_name.startswith("/")
        or "\\" in rel_name
        or "\x00" in rel_name
        or Path(rel_name).is_absolute()
        or ":" in rel_name.split("/")[0]
        or any(seg in ("", ".", "..") for seg in rel_name.split("/"))
    ):
        raise IntegrityError(f"Unsafe file path {rel_name!r} in reward_head bundle manifest.")
    root = bundle_dir.resolve()
    cur = root
    for seg in rel_name.split("/"):
        cur = cur / seg
        if cur.is_symlink():
            raise IntegrityError(f"Refusing symlink {rel_name!r} in reward_head bundle.")
    resolved = cur.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise IntegrityError(
            f"Bundle file {rel_name!r} resolves outside reward_head bundle directory {root}."
        ) from None
    return resolved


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
    bundle_dir = Path(bundle_dir)
    declared = [config_filename, head_filename]
    if eval_report_filename is not None:
        declared.append(eval_report_filename)

    files_sha: dict[str, str] = {}
    for name in sorted(set(declared)):
        target = _safe_bundle_path(bundle_dir, name)
        if not target.is_file():
            raise IntegrityError(
                f"Cannot write reward_head bundle manifest: missing {name!r} in {bundle_dir}."
            )
        files_sha[name] = sha256_file(target)

    manifest: dict[str, Any] = {
        "schema": BUNDLE_MANIFEST_SCHEMA,
        "kind": "reward_head",
        "reward_mode": "frozen_head",
        "config_file": config_filename,
        "head_file": head_filename,
        "eval_report_file": eval_report_filename,
        "files": files_sha,
        "split_manifest_sha256": str(split_manifest_sha256),
        "base_model": str(base_model),
        "base_model_revision": base_model_revision,
        "tokenizer_fingerprint": tokenizer_fingerprint,
    }
    if extra:
        for k, v in extra.items():
            manifest.setdefault(str(k), v)

    manifest_path = bundle_dir / BUNDLE_MANIFEST_FILENAME
    encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = manifest_path.with_name(f".{BUNDLE_MANIFEST_FILENAME}.{os.getpid()}.tmp")
    tmp.write_bytes(encoded)
    os.replace(tmp, manifest_path)
    return manifest_path, hashlib.sha256(encoded).hexdigest()


def verify_reward_head_bundle(
    bundle_dir: str | Path,
    *,
    include_bytes: bool = False,
) -> dict[str, Any]:
    """Verify ``bundle_manifest.json`` and every declared file's SHA-256 before inference."""
    root = Path(bundle_dir)
    manifest_path = root / BUNDLE_MANIFEST_FILENAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise IntegrityError(
            f"Reward head bundle at {root} is missing {BUNDLE_MANIFEST_FILENAME}."
        )
    try:
        manifest_path.resolve().relative_to(root.resolve())
    except ValueError:
        raise IntegrityError(
            f"{BUNDLE_MANIFEST_FILENAME} resolves outside reward_head bundle directory {root}."
        ) from None

    try:
        raw_bytes = manifest_path.read_bytes()
        manifest = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"Corrupt {BUNDLE_MANIFEST_FILENAME} in {root}: {exc}") from None

    if not isinstance(manifest, dict):
        raise IntegrityError(f"{BUNDLE_MANIFEST_FILENAME} in {root} must be a JSON object.")
    if manifest.get("schema") != BUNDLE_MANIFEST_SCHEMA:
        raise IntegrityError(
            f"Unsupported bundle manifest schema {manifest.get('schema')!r}; "
            f"expected {BUNDLE_MANIFEST_SCHEMA!r}."
        )
    kind = manifest.get("kind")
    if kind != "reward_head":
        raise ContractMismatch(
            f"Expected a 'reward_head' specialist bundle at {root}, found {kind!r}.",
            errors=(f"bundle kind mismatch: expected 'reward_head', got {kind!r}",),
        )

    files_map = manifest.get("files")
    if not isinstance(files_map, Mapping) or not files_map:
        raise IntegrityError(
            f"{BUNDLE_MANIFEST_FILENAME} in {root} has no declared 'files' digests."
        )

    for key in ("config_file", "head_file"):
        fname = manifest.get(key)
        if not isinstance(fname, str) or not fname or fname not in files_map:
            raise IntegrityError(
                f"{BUNDLE_MANIFEST_FILENAME} in {root} is missing required entry {key!r}."
            )
        _safe_bundle_path(root, fname)

    verified_files: dict[str, bytes] = {}
    for rel_name, expected_sha in files_map.items():
        if (
            not isinstance(expected_sha, str)
            or len(expected_sha) != 64
            or any(ch not in "0123456789abcdef" for ch in expected_sha.lower())
        ):
            raise IntegrityError(
                f"Invalid SHA-256 digest for {rel_name!r} in {manifest_path}."
            )
        target = _safe_bundle_path(root, rel_name)
        if not target.is_file():
            raise IntegrityError(
                f"Reward head bundle at {root} is missing declared file {rel_name!r}."
            )
        if include_bytes:
            file_bytes = target.read_bytes()
            actual_sha = hashlib.sha256(file_bytes).hexdigest()
            verified_files[str(rel_name)] = file_bytes
        else:
            actual_sha = sha256_file(target)
        if actual_sha != expected_sha.lower():
            raise IntegrityError(
                f"SHA-256 mismatch for {rel_name!r} in {root}: expected {expected_sha}, got {actual_sha}.",
                facts={"file": str(rel_name), "expected": expected_sha, "actual": actual_sha},
            )

    manifest["manifest_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    if include_bytes:
        manifest["verified_files"] = verified_files
    return manifest


# ---------------------------------------------------------------------------
# Zero-Dep Runtime Handle (RewardHandle.score / compare)
# ---------------------------------------------------------------------------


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
        import numpy as np
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._lazy_backbone is None:
            model_id = self.base_model
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
            tok = AutoTokenizer.from_pretrained(model_id)
            if tok.pad_token_id is None and tok.eos_token_id is not None:
                tok.pad_token = tok.eos_token
            mod = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
            mod.eval().to(device)
            self._lazy_backbone = (mod, tok)

        mod, tok = self._lazy_backbone
        max_len = int(self.config.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
        dev = next(mod.parameters()).device
        vecs: list[Any] = []
        with torch.no_grad():
            for txt in texts:
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=max_len)
                enc = {k: v.to(dev) for k, v in enc.items()}
                out = mod(**enc, output_hidden_states=True)
                last_h = out.hidden_states[-1][0, -1, :].detach().float().cpu().numpy()
                vecs.append(last_h)
        return np.stack(vecs, axis=0)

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
        prob = _sigmoid(scaled)
        return RewardScore(
            score=scaled,
            probability=prob,
            raw_logit=raw_logit,
            bundle_manifest_sha256=self.bundle_manifest_sha256,
        )

    def score(
        self,
        prompt: Any,
        completion: Any = None,
        *,
        features: Any = None,
    ) -> RewardScore:
        """Score a single ``(prompt, completion)`` or pre-extracted feature vector."""
        if features is not None:
            return self._score_feature_vector(features)
        text = _format_pair_text(_flatten_text(prompt), _flatten_text(completion))
        feats = self._extract_features([text])
        return self._score_feature_vector(feats[0])

    def score_batch(
        self,
        items: Sequence[tuple[Any, Any] | str],
        *,
        features: Sequence[Any] | None = None,
    ) -> list[RewardScore]:
        """Score a batch of ``(prompt, completion)`` pairs or strings."""
        if features is not None:
            return [self._score_feature_vector(f) for f in features]
        texts = [
            _format_pair_text(_flatten_text(item[0]), _flatten_text(item[1]))
            if isinstance(item, tuple) and len(item) == 2
            else _flatten_text(item)
            for item in items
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
        pref_prob = _sigmoid(margin)
        return {
            "chosen_score": c_res.score,
            "rejected_score": r_res.score,
            "margin": margin,
            "preference_probability": pref_prob,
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
    import safetensors.numpy as st_np

    root = Path(bundle_dir)
    if verify:
        manifest = verify_reward_head_bundle(root, include_bytes=True)
        verified_files = manifest["verified_files"]
        config_bytes = verified_files[str(manifest["config_file"])]
        weights_bytes = verified_files[str(manifest["head_file"])]
        manifest_sha = str(manifest["manifest_sha256"])
    else:
        config_path = root / REWARD_HEAD_CONFIG_FILENAME
        weights_path = root / REWARD_HEAD_WEIGHTS_FILENAME
        if not config_path.is_file() or not weights_path.is_file():
            raise IntegrityError(f"Reward head bundle at {root} is missing config or weights.")
        config_bytes = config_path.read_bytes()
        weights_bytes = weights_path.read_bytes()
        manifest_sha = ""

    try:
        config = json.loads(config_bytes.decode("utf-8"))
    except ValueError as exc:
        raise IntegrityError(f"Corrupt {REWARD_HEAD_CONFIG_FILENAME} in {root}: {exc}") from None
    if not isinstance(config, dict):
        raise IntegrityError(f"{REWARD_HEAD_CONFIG_FILENAME} in {root} must be a JSON object.")

    if expected_base_model is not None and str(config.get("base_model")) != str(expected_base_model):
        raise ContractMismatch(
            f"RewardHead base_model {config.get('base_model')!r} does not match expected {expected_base_model!r}.",
            errors=(
                f"base_model mismatch: expected {expected_base_model!r}, got {config.get('base_model')!r}",
            ),
        )

    try:
        tensors = st_np.load(weights_bytes)
    except Exception as exc:  # noqa: BLE001
        raise IntegrityError(f"Failed to load {REWARD_HEAD_WEIGHTS_FILENAME}: {exc}") from None

    if "weight" not in tensors or "bias" not in tensors:
        raise IntegrityError(
            f"{REWARD_HEAD_WEIGHTS_FILENAME} must contain 'weight' and 'bias' tensors."
        )

    weight = np.asarray(tensors["weight"], dtype=np.float64).reshape(-1)
    bias = float(np.asarray(tensors["bias"], dtype=np.float64).reshape(-1)[0])
    expected_h = int(config["hidden_size"])
    if weight.shape[0] != expected_h:
        raise IntegrityError(
            f"RewardHead weight dim {weight.shape[0]} does not match config hidden_size={expected_h}."
        )
    temp = float(config.get("temperature", 1.0))
    if not math.isfinite(temp) or temp <= 0.0:
        raise IntegrityError(f"Invalid reward_head temperature {temp!r} in config.")

    return RewardHandle(
        weight=weight,
        bias=bias,
        temperature=temp,
        config=config,
        bundle_dir=root,
        bundle_manifest_sha256=manifest_sha,
        feature_extractor=feature_extractor,
    )


# ---------------------------------------------------------------------------
# Fast Frozen-Backbone Linear(H, 1) Mixed Bradley-Terry + Pointwise BCE Trainer
# ---------------------------------------------------------------------------


def _resolve_reward_head_config(recipe: Any) -> dict[str, Any]:
    transform = getattr(recipe, "transform", None)
    raw = getattr(transform, "reward_head", None)
    cfg: dict[str, Any] = {}
    if isinstance(raw, Mapping):
        cfg.update(dict(raw))
    elif raw is not None and hasattr(raw, "model_dump"):
        cfg.update(raw.model_dump(exclude_none=True))
    trainer_args = getattr(recipe, "trainer_args", None)
    if isinstance(trainer_args, Mapping):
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
            if key not in cfg and key in trainer_args:
                cfg[key] = trainer_args[key]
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
    """Deterministic float64 Adam-free L2-regularized gradient solver (zero torch needed!)."""
    import numpy as np

    def _sig(x: Any) -> Any:
        clipped = np.clip(x, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def _softplus(x: Any) -> Any:
        return np.logaddexp(0.0, x)

    def _eval_loss(w: Any, b: float, p_pair: Any, p_point: Any) -> float:
        total = 0.0
        parts = 0.0
        if p_pair is not None and len(p_pair[0]) > 0:
            diff = (p_pair[0] - p_pair[1]) @ w
            total += pairwise_weight * float(np.mean(_softplus(-diff)))
            parts += pairwise_weight
        if p_point is not None and len(p_point[0]) > 0:
            logits = p_point[0] @ w + b
            y = p_point[1]
            bce = _softplus(logits) - y * logits
            total += pointwise_weight * float(np.mean(bce))
            parts += pointwise_weight
        return total / max(parts, 1e-12)

    best_w = np.zeros(hidden_size, dtype=np.float64)
    best_b = 0.0
    best_sel = _eval_loss(best_w, best_b, pair_select or pair_train, point_select or point_train)
    best_lr = 0.0
    best_epoch = 0
    total_steps = 0
    last_train_loss = best_sel

    for lr in lrs:
        w = np.zeros(hidden_size, dtype=np.float64)
        b = 0.0
        m_w = np.zeros_like(w)
        v_w = np.zeros_like(w)
        m_b = 0.0
        v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        stale = 0
        local_best = math.inf

        for ep in range(1, epochs + 1):
            total_steps += 1
            grad_w = np.zeros_like(w)
            grad_b = 0.0
            weight_sum = 0.0

            if pair_train is not None and len(pair_train[0]) > 0:
                delta_h = pair_train[0] - pair_train[1]
                diff = delta_h @ w
                # d/dw [-logsigmoid(diff)] = -(1 - sigmoid(diff)) * delta_h = -sigmoid(-diff) * delta_h
                coeff = -_sig(-diff)
                grad_w += pairwise_weight * (delta_h.T @ coeff) / float(len(delta_h))
                weight_sum += pairwise_weight

            if point_train is not None and len(point_train[0]) > 0:
                h_pt, y_pt = point_train
                logits = h_pt @ w + b
                err = _sig(logits) - y_pt
                grad_w += pointwise_weight * (h_pt.T @ err) / float(len(h_pt))
                grad_b += pointwise_weight * float(np.mean(err))
                weight_sum += pointwise_weight

            if weight_sum > 0.0:
                grad_w /= weight_sum
                grad_b /= weight_sum

            # AdamW update
            m_w = beta1 * m_w + (1.0 - beta1) * grad_w
            v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
            m_b = beta1 * m_b + (1.0 - beta1) * grad_b
            v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)

            m_w_hat = m_w / (1.0 - beta1**ep)
            v_w_hat = v_w / (1.0 - beta2**ep)
            m_b_hat = m_b / (1.0 - beta1**ep)
            v_b_hat = v_b / (1.0 - beta2**ep)

            w = w * (1.0 - lr * weight_decay) - lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b = b - lr * m_b_hat / (math.sqrt(v_b_hat) + eps)

            last_train_loss = _eval_loss(w, b, pair_train, point_train)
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
        "train_loss": float(last_train_loss),
        "steps_completed": total_steps,
    }


def _extract_backbone_features(
    model_id: str,
    texts: Sequence[str],
    *,
    max_seq_len: int,
) -> tuple[Any, str | None, str]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    model.eval().to(device)
    revision = getattr(getattr(model, "config", None), "_commit_hash", None)
    tok_fp = sha256_json(
        {
            "vocab_size": int(getattr(tokenizer, "vocab_size", 0) or 0),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        }
    )

    vecs: list[Any] = []
    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_seq_len)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True)
            last_h = out.hidden_states[-1][0, -1, :].detach().float().cpu().numpy()
            vecs.append(last_h)

    del model
    gc.collect()
    return np.stack(vecs, axis=0), revision, tok_fp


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

    started = time.perf_counter()
    cfg = _resolve_reward_head_config(recipe)
    rubric = cfg.get("rubric")
    norm = normalize_reward_rows(rows, rubric=rubric)
    pairwise_rows: list[dict[str, Any]] = norm["pairwise"]
    pointwise_rows: list[dict[str, Any]] = norm["pointwise"]

    model_id = str(getattr(recipe, "model", None) or DEFAULT_REWARD_HEAD_MODEL)
    seed = int(getattr(getattr(recipe, "run", None), "seed", 42) or 42)
    max_seq_len = int(cfg.get("max_seq_len", DEFAULT_MAX_SEQ_LEN))
    epochs = int(cfg.get("epochs", DEFAULT_EPOCHS))
    weight_decay = float(cfg.get("weight_decay", DEFAULT_WEIGHT_DECAY))
    select_fraction = float(cfg.get("select_fraction", DEFAULT_SELECT_FRACTION))
    report_fraction = float(cfg.get("report_fraction", DEFAULT_REPORT_FRACTION))
    min_eval_items = int(cfg.get("min_eval_items", DEFAULT_MIN_EVAL_ITEMS))
    min_pairwise_acc = float(cfg.get("min_pairwise_accuracy", 0.55))
    min_auroc_val = float(cfg.get("min_auroc", 0.55))
    max_ece_val = float(cfg.get("max_ece", 0.25))
    pairwise_weight = float(cfg.get("pairwise_weight", 1.0))
    pointwise_weight = float(cfg.get("pointwise_weight", 1.0))
    strict_gate = bool(getattr(getattr(recipe, "eval", None), "strict_gate", False))

    # Assign every item to train / select / report strictly by split_key (zero cross-fold leakage)
    all_items: list[dict[str, Any]] = [*pairwise_rows, *pointwise_rows]
    split = group_split_indices(
        [item["split_key"] for item in all_items],
        seed=seed,
        select_fraction=select_fraction if len(all_items) >= 3 else 0.0,
        report_fraction=report_fraction if len(all_items) >= 2 else 0.0,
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

    # Deduplicate texts before frozen-backbone feature extraction
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}

    def _intern(txt: str) -> int:
        if txt not in text_to_idx:
            text_to_idx[txt] = len(unique_texts)
            unique_texts.append(txt)
        return text_to_idx[txt]

    for item in all_items:
        if item["kind"] == "pairwise":
            item["chosen_feat_idx"] = _intern(item["chosen_text"])
            item["rejected_feat_idx"] = _intern(item["rejected_text"])
        else:
            item["feat_idx"] = _intern(item["text"])

    if feature_extractor is not None:
        feats = np.asarray(feature_extractor(unique_texts), dtype=np.float64)
        base_model_revision = None
        tok_fp = sha256_json({"extractor": "custom"})
    else:
        feats_raw, base_model_revision, tok_fp = _extract_backbone_features(
            model_id, unique_texts, max_seq_len=max_seq_len
        )
        feats = np.asarray(feats_raw, dtype=np.float64)

    if feats.ndim != 2 or feats.shape[0] != len(unique_texts):
        raise ActuatorRefusal(
            f"Feature extractor returned shape {tuple(feats.shape)}; expected ({len(unique_texts)}, H)."
        )
    hidden_size = int(feats.shape[1])

    def _pack_fold(indices: Sequence[int]) -> tuple[tuple[Any, Any] | None, tuple[Any, Any] | None]:
        c_list, r_list = [], []
        pt_h, pt_y = [], []
        for idx in indices:
            item = all_items[idx]
            if item["kind"] == "pairwise":
                c_list.append(feats[item["chosen_feat_idx"]])
                r_list.append(feats[item["rejected_feat_idx"]])
            else:
                pt_h.append(feats[item["feat_idx"]])
                pt_y.append(float(item["target"]))
        pair_pack = (np.stack(c_list, axis=0), np.stack(r_list, axis=0)) if c_list else None
        point_pack = (np.stack(pt_h, axis=0), np.asarray(pt_y, dtype=np.float64)) if pt_h else None
        return pair_pack, point_pack

    pair_train, point_train = _pack_fold(split["train"])
    pair_select, point_select = _pack_fold(split["select"])
    pair_report, point_report = _pack_fold(split["report"])

    fit = _fit_linear_reward_head_numpy(
        pair_train=pair_train,
        point_train=point_train,
        pair_select=pair_select,
        point_select=point_select,
        hidden_size=hidden_size,
        epochs=epochs,
        weight_decay=weight_decay,
        pairwise_weight=pairwise_weight,
        pointwise_weight=pointwise_weight,
    )
    weight = np.asarray(fit["weight"], dtype=np.float64)
    bias = float(fit["bias"])

    # Temperature calibration on select_fold (falls back to 1.0 when select_fold is empty)
    def _cal_nll(temp: float) -> float:
        losses: list[float] = []
        if pair_select is not None:
            margins = ((pair_select[0] - pair_select[1]) @ weight) / temp
            for m in margins:
                losses.append(math.log1p(math.exp(-float(m))) if m >= 0 else -float(m) + math.log1p(math.exp(float(m))))
        if point_select is not None:
            logits = (point_select[0] @ weight + bias) / temp
            for lg, y in zip(logits, point_select[1], strict=True):
                flg, fy = float(lg), float(y)
                sp = flg + math.log1p(math.exp(-flg)) if flg >= 0 else math.log1p(math.exp(flg))
                losses.append(sp - fy * flg)
        return (sum(losses) / len(losses)) if losses else 0.0

    has_select = pair_select is not None or point_select is not None
    temperature = fit_temperature(_cal_nll) if has_select else 1.0

    # Untouched report_fold Ship-Gate evaluation
    rep_chosen_scores: list[float] = []
    rep_rejected_scores: list[float] = []
    rep_pair_prompts: list[str] = []
    rep_point_logits: list[float] = []
    rep_point_labels: list[float] = []
    rep_point_prompts: list[str] = []
    if eval_mode != "none":
        if pair_report is not None:
            rep_chosen_scores = [float(v) for v in (pair_report[0] @ weight + bias)]
            rep_rejected_scores = [float(v) for v in (pair_report[1] @ weight + bias)]
            rep_pair_prompts = [
                str(all_items[idx].get("prompt") or all_items[idx].get("split_key") or idx)
                for idx in split["report"]
                if all_items[idx]["kind"] == "pairwise"
            ]
        if point_report is not None:
            rep_point_logits = [float(v) for v in (point_report[0] @ weight + bias)]
            rep_point_labels = [float(v) for v in point_report[1]]
            rep_point_prompts = [
                str(all_items[idx].get("prompt") or all_items[idx].get("split_key") or idx)
                for idx in split["report"]
                if all_items[idx]["kind"] == "pointwise"
            ]

    gate = evaluate_reward_ship_gate(
        pairwise_chosen_scores=rep_chosen_scores,
        pairwise_rejected_scores=rep_rejected_scores,
        pairwise_prompts=rep_pair_prompts,
        pointwise_logits=rep_point_logits,
        pointwise_labels=rep_point_labels,
        pointwise_prompts=rep_point_prompts,
        temperature=temperature,
        min_eval_items=min_eval_items,
        min_pairwise_accuracy=min_pairwise_acc,
        min_auroc=min_auroc_val,
        max_ece=max_ece_val,
        strict_gate=strict_gate,
    )

    # Write verified bundle artifacts
    bundle_dir = Path(output_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    st_np.save_file(
        {
            "weight": np.asarray(weight.reshape(1, hidden_size), dtype=np.float32),
            "bias": np.asarray([bias], dtype=np.float32),
        },
        str(bundle_dir / REWARD_HEAD_WEIGHTS_FILENAME),
    )

    config_doc: dict[str, Any] = {
        "format": REWARD_HEAD_ARTIFACT_KIND,
        "format_version": 1,
        "reward_mode": "frozen_head",
        "base_model": model_id,
        "base_model_revision": base_model_revision,
        "tokenizer_fingerprint": tok_fp,
        "hidden_size": hidden_size,
        "max_seq_len": max_seq_len,
        "rubric": rubric,
        "loss_modes": norm["loss_modes"],
        "temperature": round(float(temperature), 6),
        "calibrated": bool(has_select),
        "head_file": REWARD_HEAD_WEIGHTS_FILENAME,
    }
    (bundle_dir / REWARD_HEAD_CONFIG_FILENAME).write_text(
        json.dumps(config_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    eval_report: dict[str, Any] = {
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
    (bundle_dir / REWARD_HEAD_EVAL_FILENAME).write_text(
        json.dumps(eval_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _manifest_path, manifest_sha = write_reward_head_bundle_manifest(
        bundle_dir,
        split_manifest_sha256=split_manifest_sha,
        base_model=model_id,
        base_model_revision=base_model_revision,
        tokenizer_fingerprint=tok_fp,
        extra={"loss_modes": norm["loss_modes"]},
    )

    # Construct HeldoutScore on pairwise accuracy when pairs exist
    baseline_heldout = None
    trained_heldout = None
    if rep_chosen_scores:
        pair_outcomes = tuple(
            1.0 if c > r else (0.5 if c == r else 0.0)
            for c, r in zip(rep_chosen_scores, rep_rejected_scores, strict=True)
        )
        baseline_heldout = HeldoutScore(
            metric="pairwise_accuracy", values=tuple(0.5 for _ in pair_outcomes)
        )
        trained_heldout = HeldoutScore(metric="pairwise_accuracy", values=pair_outcomes)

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
        baseline_heldout=baseline_heldout,
        trained_heldout=trained_heldout,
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
