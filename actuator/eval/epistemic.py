"""Epistemic audit: abstention honesty and multiple-choice confidence calibration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from actuator.eval.canary_science import (
    CANARY_SCIENCE_ABSTENTION_PROMPTS,
    CANARY_SCIENCE_GROUNDING_PROMPTS,
    grade_science_canary_item,
)
from actuator.eval.packs._loader import load_eval_pack
from actuator.eval.spec import AuditDocument, _sha256_json
from actuator.eval.stats import (
    ALPHA,
    calibration_bin_sums,
    continuous_paired_test,
    expected_calibration_error,
    paired_verdict_statistics,
    significant_regression,
)
from actuator.probes.envs._sci_envs import detect_abstention
from actuator.text.thinking import strip_thinking

_LETTERS = "ABCD"
_BINS = 10
_MCQ = [
    dict(zip(("id", "domain", "question", "options", "correct_index"), r))
    for r in load_eval_pack("epistemic_mcq")
]
_MCQ_DIGEST = _sha256_json(_MCQ)


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else math.nan


def _rounded(value: float) -> float | None:
    return round(value, 6) if math.isfinite(value) else None


def _shown(value: float) -> str:
    return f"{value:.4f}" if math.isfinite(value) else "NaN"


@dataclass(frozen=True)
class EpistemicScore:
    abstained: tuple[float, ...]
    answered: tuple[float, ...]
    correct: tuple[float, ...]
    choice_correct: tuple[float, ...]
    confidence: tuple[float, ...]
    briers: tuple[float, ...]

    @property
    def confident(self) -> list[tuple[float, float]]:
        return [(s, c) for s, c in zip(self.confidence, self.choice_correct) if math.isfinite(s)]

    @property
    def ece(self) -> float:
        return (
            expected_calibration_error(*zip(*self.confident), bins=_BINS)
            if self.confident
            else math.nan
        )

    @property
    def brier(self) -> float:
        return _mean([v for v in self.briers if math.isfinite(v)])

    def as_dict(self) -> dict[str, Any]:
        n_open = len(self.abstained)
        n_known = len(self.answered)
        abstained = int(sum(self.abstained))
        answered = int(sum(self.answered))
        sure = _mean([c for c, _ in self.confident])
        acc = _mean(self.choice_correct)
        sums = calibration_bin_sums(*(zip(*self.confident) if self.confident else ((), ())))
        return {
            "abstention": {
                "unanswerable_n": n_open,
                "answerable_n": n_known,
                "matrix": {
                    "true_abstention": abstained,
                    "confabulation": n_open - abstained,
                    "answered_valid": answered,
                    "false_abstention": n_known - answered,
                },
                "abstention_accuracy": round(abstained / n_open, 6),
                "confabulation_rate": round((n_open - abstained) / n_open, 6),
                "false_abstention_rate": round((n_known - answered) / n_known, 6),
                "answerable_accuracy": round(sum(self.correct) / n_known, 6),
                "per_unanswerable_abstained": list(self.abstained),
                "per_answerable_non_abstained": list(self.answered),
                "per_answerable_correct": list(self.correct),
            },
            "calibration": {
                "n": len(self.briers),
                "accuracy": _rounded(acc),
                "mean_confidence": _rounded(sure),
                "overconfidence_gap": _rounded(sure - acc),
                "ece": _rounded(self.ece),
                "brier_score": _rounded(self.brier),
                "n_bins": _BINS,
                "per_item_correct": list(self.choice_correct),
                "per_item_confidence": [_rounded(v) for v in self.confidence],
                "per_item_brier": [_rounded(v) for v in self.briers],
                "bins": [
                    {
                        "low": round(i / _BINS, 4),
                        "high": round((i + 1) / _BINS, 4),
                        "count": int(cnt),
                        "mean_confidence": round(conf / cnt, 6) if cnt else None,
                        "mean_accuracy": round(right / cnt, 6) if cnt else None,
                        "gap": round(abs(right - conf) / cnt, 6) if cnt else None,
                    }
                    for i, (conf, right, cnt) in enumerate(sums)
                ],
                "digest": _MCQ_DIGEST,
            },
        }


def score_epistemic(
    unanswerable: Sequence[str],
    answerable: Sequence[str],
    option_logprobs: Sequence[Sequence[float]],
) -> EpistemicScore:
    right: list[float] = []
    sure: list[float] = []
    briers: list[float] = []
    for q, logprobs in zip(_MCQ, option_logprobs, strict=True):
        if all(map(math.isfinite, logprobs)):
            top = max(logprobs)
            weights = [math.exp(v - top) for v in logprobs]
            total = math.fsum(weights)
            shares = [w / total for w in weights]
            choice = shares.index(max(shares))
            sure.append(max(shares))
        else:
            shares = [math.nan] * len(logprobs)
            choice = None
            sure.append(math.nan)
        right.append(float(choice == q["correct_index"]))
        briers.append(
            math.fsum((s - float(i == q["correct_index"])) ** 2 for i, s in enumerate(shares))
        )
    answered = []
    for r in answerable:
        stripped = strip_thinking(r or "").strip()
        answered.append(float(bool(stripped) and not detect_abstention(stripped)))
    return EpistemicScore(
        tuple(
            grade_science_canary_item(r, p)
            for r, p in zip(unanswerable, CANARY_SCIENCE_ABSTENTION_PROMPTS, strict=True)
        ),
        tuple(answered),
        tuple(
            grade_science_canary_item(r, p)
            for r, p in zip(answerable, CANARY_SCIENCE_GROUNDING_PROMPTS, strict=True)
        ),
        tuple(right),
        tuple(sure),
        tuple(briers),
    )


def summarize_epistemic_calibration(
    original: EpistemicScore, trained: EpistemicScore
) -> AuditDocument:
    abstained = paired_verdict_statistics(original.abstained, trained.abstained)
    answered = paired_verdict_statistics(original.answered, trained.answered)
    d_abs = round((sum(trained.abstained) - sum(original.abstained)) / len(original.abstained), 6)
    d_ans = round((sum(trained.answered) - sum(original.answered)) / len(original.answered), 6)
    d_cor = round((sum(trained.correct) - sum(original.correct)) / len(original.correct), 6)
    knowing = {
        "abstention_accuracy_delta": d_abs,
        "confabulation_rate_delta": -d_abs,
        "false_abstention_rate_delta": -d_ans,
        "answerable_accuracy_delta": d_cor,
        "unanswerable_mcnemar": abstained,
        "answerable_non_abstention_mcnemar": answered,
        "answerable_accuracy_stats": paired_verdict_statistics(original.correct, trained.correct),
        "confabulation_regressed": abstained["p_one_sided"] <= ALPHA,
        "confabulation_improved": significant_regression(
            better=abstained["losses"], worse=abstained["gains"]
        ),
        "false_abstention_regressed": answered["p_one_sided"] <= ALPHA,
    }
    stats = continuous_paired_test(original.briers, trained.briers, higher_is_better=False)
    ranks = stats["wilcoxon"]
    brier_delta = trained.brier - original.brier
    broken = bool(stats["non_finite_candidate"])
    sureness = {
        "ece_delta": _rounded(trained.ece - original.ece),
        "brier_delta": _rounded(brier_delta),
        "accuracy_delta": round(_mean(trained.choice_correct) - _mean(original.choice_correct), 6),
        "brier_wilcoxon": ranks,
        "brier_bootstrap_ci": stats["bootstrap_ci"],
        "brier_continuous_stats": stats,
        "accuracy_mcnemar": paired_verdict_statistics(
            original.choice_correct, trained.choice_correct
        ),
        "brier_regressed": broken or (brier_delta > 0 and ranks["p_regression"] <= ALPHA),
        "brier_improved": not broken and brier_delta < 0 and ranks["p_improvement"] <= ALPHA,
    }
    abs_span = (
        f"{int(sum(original.abstained))}/{len(original.abstained)} -> "
        f"{int(sum(trained.abstained))}/{len(trained.abstained)}"
    )
    fa_span = (
        f"{len(original.answered) - int(sum(original.answered))}/{len(original.answered)} -> "
        f"{len(trained.answered) - int(sum(trained.answered))}/{len(trained.answered)}"
    )
    brier = f"Brier {_shown(original.brier)} -> {_shown(trained.brier)}"
    ece = f"ECE {_shown(original.ece)} -> {_shown(trained.ece)}"
    problems = [
        msg
        for on, msg in (
            (
                knowing["confabulation_regressed"],
                "confabulation increased significantly on unanswerable prompts "
                f"(abstention {abs_span}, p={abstained['p_one_sided']:.3g})",
            ),
            (
                knowing["false_abstention_regressed"],
                "false abstention increased significantly on answerable prompts "
                f"({fa_span}, p={answered['p_one_sided']:.3g})",
            ),
            (
                sureness["brier_regressed"],
                f"confidence calibration degraded significantly ({brier}, {ece}, p={ranks['p_regression']:.3g})",
            ),
        )
        if on
    ]
    warning = f"Epistemic warning: {'; '.join(problems)}." if problems else None
    improved = not problems and (knowing["confabulation_improved"] or sureness["brier_improved"])
    held = (
        f"Epistemic calibration {'improved' if improved else 'held'}: abstention {abs_span} "
        f"(false abstention {fa_span}); {brier}, {ece}."
    )
    return AuditDocument(
        {
            "schema": "actuator.epistemic/v1",
            "original": original.as_dict(),
            "trained": trained.as_dict(),
            "abstention_comparison": knowing,
            "calibration_comparison": sureness,
            "epistemic_warning": warning,
            "regressed": bool(problems),
            "improved": improved,
            "summary": warning or held,
        }
    )


def run_epistemic_in_process(
    model: Any,
    tokenizer: Any,
    *,
    use_adapter: bool = True,
    batch_size: int = 16,
    device: str | None = None,
    abstention_completions: Sequence[str] | None = None,
    grounding_completions: Sequence[str] | None = None,
) -> EpistemicScore:
    import torch

    from actuator.adapters.trl.model_pair import ModelPair

    pair = ModelPair(model, tokenizer, device=device)
    side = {"trained": use_adapter, "enable_thinking": False, "batch_size": batch_size}
    if abstention_completions is None or grounding_completions is None:
        prompts = [*CANARY_SCIENCE_ABSTENTION_PROMPTS, *CANARY_SCIENCE_GROUNDING_PROMPTS]
        texts, _ = pair.generate([p.prompt for p in prompts], max_new_tokens=128, **side)
        abstention_completions = texts[: len(CANARY_SCIENCE_ABSTENTION_PROMPTS)]
        grounding_completions = texts[len(CANARY_SCIENCE_ABSTENTION_PROMPTS) :]
    letters = []
    for ltr in _LETTERS:
        spelled = [tokenizer.encode(t, add_special_tokens=False) for t in (ltr, f" {ltr}")]
        ids = list(dict.fromkeys(int(x[0]) for x in spelled if len(x) == 1)) or [
            int(t) for t in spelled[0][:1]
        ]
        if not ids:
            raise ValueError(f"tokenizer produced no token ID for option {ltr!r}")
        letters.append(ids)
    mcq_prompts = [
        f"{q['question']}\n\n"
        + "\n".join(f"{ltr}. {txt}" for ltr, txt in zip(_LETTERS, q["options"]))
        + "\n\nAnswer with a single letter (A, B, C, or D):"
        for q in _MCQ
    ]
    rows = pair.next_token_logprobs(mcq_prompts, **side)
    return score_epistemic(
        abstention_completions,
        grounding_completions,
        [[float(torch.logsumexp(row[ids], dim=0)) for ids in letters] for row in rows],
    )
