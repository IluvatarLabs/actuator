"""Learning from hints: on-policy self-distillation on TRL's own trainer.

The model answers each prompt itself; the same model, shown the prompt together with the row's
hint (a reference answer, a demonstration, a worked solution), scores those very answer tokens;
the model is trained toward the hint-informed scores at each token of its own answer (Shenfeld et
al., "Self-Distillation Enables Continual Learning", arXiv:2601.19897). TRL 1.19 ships the trainer
(``trl.experimental.sdft``: ``SDFTTrainer`` and ``SDFTConfig``): it samples the answers in one
batched ``generate`` per generation batch, stops each at every end token the model declares
(``generation_config.eos_token_id`` beside the tokenizer's), lays conversational prompts out with
the chat template, scores the teacher on the hint-conditioned prompt followed by the exact
answer token IDs, and keeps the three teachers (``base``: the adapter switched off; ``ema``: a
moving-average ``"teacher"`` LoRA adapter, or a second copy under full fine-tuning; ``live``: the
model itself). This module only maps a recipe onto it; nothing here imports torch or TRL until a
trainer is built.

What Actuator decides, and why:

- One answer per prompt (``num_generations: 1``): the paper's "single on-policy rollout per
  training example" (its appendix B.1); TRL's default of 8 is GRPO's group size, and this method
  compares no group.
- The teacher's prompt (:data:`TEACHER_PROMPT`) is the paper's own wording (section 3: "This is
  an example for a response to the question:" ... "Now answer with a response of your own"),
  without its closing "including the thinking process", which asks every teacher for reasoning
  the student is not asked for. TRL's default joins prompt and hint with a blank line and no
  words. ``trainer_args.teacher_prompt_template`` replaces it.
- Prompts are not cut (``max_prompt_length: None``), as Actuator's GRPO leaves them: TRL's 512
  cuts from the left, which would take the start of a chat-templated prompt (its turn header)
  away. ``training.max_length`` bounds each sampled answer (``max_completion_length``), as on
  GRPO.
- ``transform.temperature`` is ``SDFTConfig.temperature``: the sampling temperature, which TRL
  also divides both models' logits by before comparing them (``sdft_trainer.py``
  ``_forward_logits``), one value for both as in TRL.
- A progress row every step (``logging_steps: 1``) unless ``trainer_args.logging_steps`` says
  otherwise: a step samples answers before it trains, so TRL's 10 would leave the first minutes
  without a line.
- Every other ``SDFTConfig`` field (``distillation_mode``, ``distillation_alpha``,
  ``distillation_topk``, ``teacher_update_rate``, ``teacher_sync_steps``, ``top_p``, ``top_k``,
  ``generate_from_teacher``, ``num_loss_tokens_to_skip``, ...) is ``trainer_args``' to set, the
  recipe's passthrough to the method's config; the keys a recipe already sets are refused there
  (``recipes.schema.OWNED_TRAINER_ARGS``).
- The moving-average teacher is kept with each checkpoint and restored on resume
  (:class:`_KeptTeacher`), and only the trained adapter is saved or exported.
- Under full fine-tuning the ``base`` and ``ema`` teachers are a frozen second copy TRL loads
  from the model's name (``SDFTTrainer._setup_teacher_model``) with ``model_init_kwargs``: they
  carry the trained model's revision and load options (``appliance._model_options``: its dtype
  and ``model_args``), so the copy is the model that trains, not the newest one on the Hub.
"""

from __future__ import annotations

import importlib
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

__all__ = [
    "ANSWER_COLUMNS",
    "HINT_COLUMNS",
    "TEACHER_PROMPT",
    "SsdRunAccounting",
    "SsdThresholdSelection",
    "build_trainer",
    "compute_token_jsd",
    "hint_rows",
    "make_ssd_sdft_trainer_cls",
    "prompt_and_hint",
    "select_ssd_threshold_on_val",
    "should_teacher_intervene",
    "teacher_kind",
]

HINT_COLUMNS: tuple[str, ...] = ("hint", "reference", "demonstration", "solution")
"""The columns a row's hint is read from, first non-empty one first."""

ANSWER_COLUMNS: tuple[str, ...] = ("completion", "answer")
"""Read as the hint where a row has none of :data:`HINT_COLUMNS`: a prompt-completion row's
answer is a demonstration (the paper's own use). A conversation's turns after its last user turn
are read the same way (:func:`prompt_and_hint`)."""

TEACHER_PROMPT = (
    "{prompt}\n\nThis is an example for a response to the question:\n{privileged_context}\n\n"
    "Now answer with a response of your own."
)
"""``SDFTConfig.teacher_prompt_template``: what the teacher is shown, the student's prompt (its
last user turn's text, for a conversation) and the row's hint."""

DEFAULT_TEACHER = "ema"
"""The teacher a recipe gets when it names none: the paper's ("Unless mentioned otherwise, we use
an exponential moving average (EMA) of the student parameters for the teacher"; its appendix A.3
finds the frozen original "consistently underperforms" and the current weights unstable). TRL's
own default is ``base``."""

EMA_FILE = "teacher_ema.safetensors"
"""The moving-average teacher's adapter weights, in each checkpoint folder."""

def teacher_kind(recipe: Any) -> str:
    """``transform.teacher_model_kind``, else :data:`DEFAULT_TEACHER`."""
    return recipe.transform.teacher_model_kind or DEFAULT_TEACHER


def _text(value: Any) -> str:
    """The text of a hint: a string as written, or the text of turns or content parts."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        return _text(value.get("content", value.get("text")))
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return "\n".join(text for text in (_text(item) for item in value) if text)
    return str(value).strip()


def _turns(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and bool(value)
        and all(isinstance(turn, Mapping) and "role" in turn for turn in value)
    )


def prompt_and_hint(row: Mapping[str, Any]) -> tuple[Any, str] | None:
    """``(prompt, hint)`` for one row, or ``None`` where it has no prompt or no hint.

    The prompt is the row's ``prompt`` (text, or turns), else its ``messages``; turns are cut
    after their last user turn, since the teacher's prompt is built on that turn (TRL refuses a
    conversation that ends otherwise) and the student answers it. The hint is the first non-empty
    of :data:`HINT_COLUMNS`, else of :data:`ANSWER_COLUMNS`, else the text of the turns after the
    last user turn (a conversation's own answer)."""
    prompt = row.get("prompt")
    if not _turns(prompt) and not (isinstance(prompt, str) and prompt.strip()):
        prompt = row.get("messages")
    after: list[Any] = []
    if _turns(prompt):
        users = [i for i, turn in enumerate(prompt) if turn.get("role") == "user"]
        if not users:
            return None
        after = list(prompt[users[-1] + 1 :])
        prompt = [dict(turn) for turn in prompt[: users[-1] + 1]]
    elif not (isinstance(prompt, str) and prompt.strip()):
        return None
    for key in (*HINT_COLUMNS, *ANSWER_COLUMNS):
        hint = _text(row.get(key))
        if hint:
            return prompt, hint
    hint = _text(after)
    return (prompt, hint) if hint else None


def hint_rows(dataset: Any, *, what: str = "training rows") -> Any:
    """``dataset`` as TRL's trainer reads it: ``prompt`` and ``privileged_context`` (the hint),
    nothing else. A row with no prompt or no hint is refused, all of them counted, before
    anything trains."""
    from actuator.recipes.pipeline import FlowError

    pairs = [prompt_and_hint(row) for row in dataset]
    missing = sum(pair is None for pair in pairs)
    if missing:
        columns = ", ".join((*HINT_COLUMNS, *ANSWER_COLUMNS))
        raise FlowError(
            f"Learning from hints needs a prompt and a hint in every row, and {missing} of the "
            f"{len(pairs)} {what} have none: a hint is read from the first non-empty column of "
            f"{columns}, or from a conversation's answer after its last user turn. Fill those "
            f"rows, drop them, or name the hint column with --columns YOUR_COLUMN=hint. Nothing "
            f"was trained."
        )
    from datasets import Dataset

    return Dataset.from_dict(
        {
            "prompt": [prompt for prompt, _ in pairs],
            "privileged_context": [hint for _, hint in pairs],
        }
    )


def _skald_active(recipe: Any) -> bool:
    transform = getattr(recipe, "transform", None)
    if transform is None:
        return False
    return bool(
        getattr(transform, "skald_enabled", False)
        or getattr(transform, "skald_skill_cards_dir", None)
    )


def _arguments(recipe: Any, common: Mapping[str, Any]) -> dict[str, Any]:
    """``SDFTConfig``'s arguments: Actuator's choices (module docstring), then the arguments
    every method shares with ``trainer_args`` last (``appliance.trainer_arguments``), then the
    keys the recipe owns."""
    settings = recipe.trainer_settings
    own_logging = "logging_steps" in recipe.trainer_args
    copied = recipe.lora is None and teacher_kind(recipe) in ("base", "ema")
    default_template = TEACHER_PROMPT
    if _skald_active(recipe):
        from actuator.harness.skald import SKALD_TEACHER_PROMPT

        default_template = SKALD_TEACHER_PROMPT
    return {
        "num_generations": 1,
        "max_prompt_length": None,
        "teacher_prompt_template": default_template,
        **common,
        **({} if own_logging else {"logging_steps": 1}),
        **({"model_init_kwargs": _copy_options(recipe, common)} if copied else {}),
        "teacher_model_kind": teacher_kind(recipe),
        "temperature": float(recipe.transform.temperature or 1.0),
        "max_completion_length": settings.max_length,
    }


def _copy_options(recipe: Any, common: Mapping[str, Any]) -> dict[str, Any]:
    """How TRL loads a full-weight run's teacher copy: at the model's revision, with the
    options the trained model loaded with (``appliance._model_options``), a
    ``trainer_args.model_init_kwargs`` key the recipe sets winning."""
    from actuator.adapters.trl.appliance import _model_options
    from actuator.recipes.schema import hub_source

    _, revision = hub_source(recipe.model)
    return {
        **({"revision": revision} if revision else {}),
        **_model_options(recipe),
        **dict(common.get("model_init_kwargs") or {}),
    }


def _skald_rows(
    recipe: Any,
    dataset: Any,
    *,
    eval_dataset: Any = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Attach validated abstract skill cards to ``dataset`` (and optional ``eval_dataset``)."""
    from datasets import Dataset

    from actuator.harness.skald import (
        attach_skald_privileged_context,
        load_and_validate_skill_cards,
        load_consolidation_manifest,
    )
    from actuator.recipes.pipeline import FlowError

    transform = recipe.transform
    cards_dir = getattr(transform, "skald_skill_cards_dir", None)
    if not cards_dir:
        raise FlowError(
            "transform.skald_enabled requires transform.skald_skill_cards_dir to point to a "
            "directory of Markdown skill cards. Nothing was trained."
        )
    max_chars = int(getattr(transform, "skald_max_chars", 2000) or 2000)
    target_acl_scope = getattr(transform, "acl_scope", None)
    manifest = load_consolidation_manifest(cards_dir)
    cards = load_and_validate_skill_cards(cards_dir, target_acl_scope=target_acl_scope)

    train_rows, summary = attach_skald_privileged_context(
        list(dataset), cards, max_chars=max_chars, manifest=manifest
    )
    matched_train = [row for row in train_rows if row["privileged_context"]]
    train_ds = Dataset.from_dict(
        {
            "prompt": [row["prompt"] for row in matched_train],
            "privileged_context": [row["privileged_context"] for row in matched_train],
        }
    )
    eval_ds = None
    if eval_dataset is not None:
        eval_rows, _ = attach_skald_privileged_context(
            list(eval_dataset), cards, max_chars=max_chars, manifest=manifest
        )
        matched_eval = [row for row in eval_rows if row["privileged_context"]]
        eval_ds = Dataset.from_dict(
            {
                "prompt": [row["prompt"] for row in matched_eval],
                "privileged_context": [row["privileged_context"] for row in matched_eval],
            }
        )
    summary["skill_cards_dir"] = str(Path(cards_dir).expanduser())
    return train_ds, eval_ds, summary


def _validate_ssd_threshold(threshold: float) -> float:
    val = float(threshold)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"ssd_jsd_threshold must be a non-negative finite float, got {threshold!r}."
        )
    return val


def _log_softmax_seq(vals: Sequence[float]) -> list[float]:
    if not vals:
        raise ValueError("Log-probability distribution must be non-empty.")
    floats = [float(v) for v in vals]
    m = max(floats)
    lse = m + math.log(sum(math.exp(v - m) for v in floats))
    return [v - lse for v in floats]


def _single_token_jsd_seq(
    teacher_logprobs: Sequence[float],
    student_logprobs: Sequence[float],
    *,
    base: float = math.e,
) -> float:
    if len(teacher_logprobs) != len(student_logprobs):
        raise ValueError(
            f"teacher_logprobs ({len(teacher_logprobs)}) and student_logprobs "
            f"({len(student_logprobs)}) must have equal vocabulary length."
        )
    log_p = _log_softmax_seq(teacher_logprobs)
    log_q = _log_softmax_seq(student_logprobs)
    log2 = math.log(2.0)
    kl_pm = 0.0
    kl_qm = 0.0
    for lp, lq in zip(log_p, log_q):
        hi = lp if lp >= lq else lq
        lo = lq if lp >= lq else lp
        log_m = hi + math.log1p(math.exp(lo - hi)) - log2
        kl_pm += math.exp(lp) * (lp - log_m)
        kl_qm += math.exp(lq) * (lq - log_m)
    raw_jsd = 0.5 * (kl_pm + kl_qm)
    scale = 1.0 if base == math.e else (1.0 / math.log(base))
    max_val = log2 * scale
    return max(0.0, min(max_val, raw_jsd * scale))


def compute_token_jsd(
    teacher_logprobs: Any,
    student_logprobs: Any,
    *,
    base: float = math.e,
) -> Any:
    """Compute per-token Jensen-Shannon divergence ``JSD(P_teacher || P_student)``.

    Pure-stdlib on Python sequences (1D ``[V] -> float`` or 2D ``[T, V] -> list[float]``);
    uses lazy PyTorch when given ``torch.Tensor`` inputs (``[..., V] -> [...]``). Returns nats
    in ``[0, ln(2)]`` by default (``base=math.e``) or bits in ``[0, 1]`` when ``base=2.0``.
    """
    if not math.isfinite(float(base)) or float(base) <= 1.0:
        raise ValueError(f"base must be a finite float > 1.0, got {base!r}.")

    # Lazy PyTorch path only when caller already holds tensor objects.
    if (
        not isinstance(teacher_logprobs, Sequence)
        and hasattr(teacher_logprobs, "shape")
        and type(teacher_logprobs).__module__.startswith("torch")
    ):
        import torch
        import torch.nn.functional as F

        log_p = F.log_softmax(teacher_logprobs.float(), dim=-1)
        log_q = F.log_softmax(student_logprobs.float(), dim=-1)
        log2 = math.log(2.0)
        log_m = torch.logaddexp(log_p, log_q) - log2
        kl_pm = (torch.exp(log_p) * (log_p - log_m)).sum(dim=-1)
        kl_qm = (torch.exp(log_q) * (log_q - log_m)).sum(dim=-1)
        jsd = 0.5 * (kl_pm + kl_qm)
        if base != math.e:
            jsd = jsd / math.log(float(base))
        max_val = log2 if base == math.e else (log2 / math.log(float(base)))
        return torch.nan_to_num(jsd, nan=0.0, posinf=max_val, neginf=0.0).clamp(0.0, max_val)

    if not isinstance(teacher_logprobs, Sequence) or not isinstance(student_logprobs, Sequence):
        raise TypeError("teacher_logprobs and student_logprobs must be sequences or torch.Tensors.")
    if not teacher_logprobs:
        return []
    first = teacher_logprobs[0]
    if isinstance(first, Sequence) and not isinstance(first, (str, bytes, bytearray)):
        if len(teacher_logprobs) != len(student_logprobs):
            raise ValueError(
                f"Sequence length mismatch: {len(teacher_logprobs)} vs {len(student_logprobs)}."
            )
        return [
            _single_token_jsd_seq(t_row, s_row, base=float(base))
            for t_row, s_row in zip(teacher_logprobs, student_logprobs)
        ]
    return _single_token_jsd_seq(teacher_logprobs, student_logprobs, base=float(base))


def should_teacher_intervene(jsd: float, threshold: float | None) -> bool:
    """Return ``True`` when opt-in SSD is enabled and token ``jsd`` exceeds ``threshold``."""
    if threshold is None:
        return False
    tau = _validate_ssd_threshold(threshold)
    j = float(jsd)
    if not math.isfinite(j):
        raise ValueError(f"jsd must be finite, got {jsd!r}.")
    return j > tau


@dataclass(frozen=True)
class SsdThresholdSelection:
    """Validation-selected SSD JSD intervention threshold and diagnostics."""

    threshold: float
    val_score: float
    intervention_rate: float
    split_name: str
    candidates_evaluated: int
    per_threshold: tuple[dict[str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "val_score": self.val_score,
            "intervention_rate": self.intervention_rate,
            "split_name": self.split_name,
            "candidates_evaluated": self.candidates_evaluated,
            "per_threshold": [dict(row) for row in self.per_threshold],
        }


def _flatten_jsd_values(values: Any) -> list[float]:
    flat: list[float] = []
    for item in values:
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            flat.extend(_flatten_jsd_values(item))
        else:
            val = float(item)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite JSD value encountered: {item!r}.")
            flat.append(val)
    return flat


def select_ssd_threshold_on_val(
    val_jsd_curves: Mapping[float, Sequence[Any]] | Sequence[Any],
    val_scores: Mapping[float, float] | Sequence[tuple[float, float]],
    *,
    split_name: str = "val",
    intervention_cost_weight: float = 0.0,
) -> SsdThresholdSelection:
    """Select the SSD JSD switching threshold strictly on a validation split (never test).

    Explicitly refuses test splits (``split_name`` containing ``"test"``) to prevent test-set
    threshold overfitting. Among candidates maximizing
    ``val_score - intervention_cost_weight * intervention_rate``, ties break toward larger
    ``threshold`` (fewer teacher interventions).
    """
    clean_split = str(split_name).strip().lower()
    if not clean_split or "test" in clean_split:
        raise ValueError(
            f"select_ssd_threshold_on_val refuses split_name={split_name!r}; "
            "SSD JSD threshold must be tuned strictly on a validation split, never a test split."
        )
    if not math.isfinite(float(intervention_cost_weight)) or float(intervention_cost_weight) < 0.0:
        raise ValueError(
            f"intervention_cost_weight must be a non-negative finite float, got {intervention_cost_weight!r}."
        )

    score_pairs: list[tuple[float, float]] = []
    if isinstance(val_scores, Mapping):
        for tau_raw, sc_raw in val_scores.items():
            tau = _validate_ssd_threshold(float(tau_raw))
            sc = float(sc_raw)
            if not math.isfinite(sc):
                raise ValueError(f"Validation score for threshold {tau} must be finite, got {sc_raw!r}.")
            score_pairs.append((tau, sc))
    else:
        for entry in val_scores:
            tau_raw, sc_raw = entry
            tau = _validate_ssd_threshold(float(tau_raw))
            sc = float(sc_raw)
            if not math.isfinite(sc):
                raise ValueError(f"Validation score for threshold {tau} must be finite, got {sc_raw!r}.")
            score_pairs.append((tau, sc))

    if not score_pairs:
        raise ValueError("val_scores must contain at least one candidate threshold.")

    shared_jsds: list[float] | None = None
    curve_by_tau: dict[float, list[float]] | None = None
    if isinstance(val_jsd_curves, Mapping):
        curve_by_tau = {
            _validate_ssd_threshold(float(k)): _flatten_jsd_values(v)
            for k, v in val_jsd_curves.items()
        }
    else:
        shared_jsds = _flatten_jsd_values(val_jsd_curves)

    rows: list[dict[str, float]] = []
    best_row: dict[str, float] | None = None
    cost_w = float(intervention_cost_weight)

    for tau, val_score in sorted(score_pairs, key=lambda pair: pair[0]):
        if curve_by_tau is not None:
            jsds = curve_by_tau.get(tau, [])
        else:
            jsds = shared_jsds or []
        if jsds:
            n_int = sum(1 for v in jsds if should_teacher_intervene(v, tau))
            rate = float(n_int) / float(len(jsds))
        else:
            rate = 0.0
        objective = val_score - cost_w * rate
        row = {
            "threshold": tau,
            "val_score": val_score,
            "intervention_rate": rate,
            "objective": objective,
        }
        rows.append(row)
        if best_row is None:
            best_row = row
        else:
            if row["objective"] > best_row["objective"] + 1e-12:
                best_row = row
            elif (
                abs(row["objective"] - best_row["objective"]) <= 1e-12
                and row["threshold"] > best_row["threshold"]
            ):
                best_row = row

    assert best_row is not None
    return SsdThresholdSelection(
        threshold=best_row["threshold"],
        val_score=best_row["val_score"],
        intervention_rate=best_row["intervention_rate"],
        split_name=str(split_name),
        candidates_evaluated=len(rows),
        per_threshold=tuple(rows),
    )


class SsdRunAccounting:
    """Tracks SSD teacher intervention counts, rate, wall-clock seconds, and GPU-hours."""

    def __init__(self, *, ssd_jsd_threshold: float, num_gpus: int = 1) -> None:
        self.ssd_jsd_threshold = _validate_ssd_threshold(ssd_jsd_threshold)
        if isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus < 1:
            raise ValueError(f"num_gpus must be a positive integer, got {num_gpus!r}.")
        self.num_gpus = int(num_gpus)
        self.ssd_interventions: int = 0
        self.ssd_total_tokens: int = 0
        self.wall_clock_seconds: float = 0.0
        self.steps_recorded: int = 0

    @property
    def ssd_intervention_rate(self) -> float:
        if self.ssd_total_tokens <= 0:
            return 0.0
        return float(self.ssd_interventions) / float(self.ssd_total_tokens)

    @property
    def gpu_hours(self) -> float:
        return (self.wall_clock_seconds * float(self.num_gpus)) / 3600.0

    def record_counts(
        self,
        *,
        interventions: int,
        total_tokens: int,
        elapsed_seconds: float = 0.0,
    ) -> dict[str, Any]:
        if interventions < 0 or total_tokens < 0 or interventions > total_tokens:
            raise ValueError(
                f"Invalid intervention counts: interventions={interventions}, total_tokens={total_tokens}."
            )
        self.ssd_interventions += int(interventions)
        self.ssd_total_tokens += int(total_tokens)
        self.wall_clock_seconds += max(0.0, float(elapsed_seconds))
        self.steps_recorded += 1
        return self.to_metadata()

    def record_batch(
        self,
        jsd_values: Sequence[float],
        *,
        elapsed_seconds: float = 0.0,
    ) -> dict[str, Any]:
        interventions = sum(
            1 for val in jsd_values if should_teacher_intervene(val, self.ssd_jsd_threshold)
        )
        return self.record_counts(
            interventions=interventions,
            total_tokens=len(jsd_values),
            elapsed_seconds=elapsed_seconds,
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "ssd_jsd_threshold": self.ssd_jsd_threshold,
            "ssd_interventions": self.ssd_interventions,
            "ssd_total_tokens": self.ssd_total_tokens,
            "ssd_intervention_rate": self.ssd_intervention_rate,
            "wall_clock_seconds": self.wall_clock_seconds,
            "gpu_hours": self.gpu_hours,
            "num_gpus": self.num_gpus,
            "steps_recorded": self.steps_recorded,
        }


def make_ssd_sdft_trainer_cls(base_cls: type) -> type:
    """Build an opt-in ``SDFTTrainer`` subclass applying JSD token-switching supervision.

    Only tokens where ``JSD(teacher || student) > ssd_jsd_threshold`` receive teacher
    distillation supervision; low-divergence tokens are masked out of the teacher loss.
    Intervention counts, intervention rate, wall-clock seconds, and GPU-hours are recorded on
    ``trainer.actuator_ssd``.
    """

    class SSDSDFTTrainer(base_cls):  # type: ignore[misc,valid-type]
        def __init__(
            self,
            *args: Any,
            ssd_jsd_threshold: float,
            ssd_num_gpus: int = 1,
            **kwargs: Any,
        ) -> None:
            self._ssd_jsd_threshold = _validate_ssd_threshold(ssd_jsd_threshold)
            self._ssd_accounting = SsdRunAccounting(
                ssd_jsd_threshold=self._ssd_jsd_threshold,
                num_gpus=ssd_num_gpus,
            )
            super().__init__(*args, **kwargs)
            self.actuator_ssd: dict[str, Any] = self._ssd_accounting.to_metadata()

        def _compute_self_distillation_loss(
            self, model: Any, inputs: Any, distillation_logits: Any
        ) -> Any:
            import torch

            t0 = time.perf_counter()
            mask = distillation_logits.loss_mask
            with torch.no_grad():
                t_logits = distillation_logits.teacher_logits
                s_logits = distillation_logits.student_logits
                if hasattr(t_logits, "detach"):
                    t_logits = t_logits.detach()
                if hasattr(s_logits, "detach"):
                    s_logits = s_logits.detach()
                token_jsd = compute_token_jsd(t_logits, s_logits)
                valid_mask = mask > 0
                intervene_mask = valid_mask & (token_jsd > self._ssd_jsd_threshold)
                gated_mask = mask * intervene_mask.to(dtype=mask.dtype)
            gated_logits = SimpleNamespace(
                student_logits=distillation_logits.student_logits,
                teacher_logits=distillation_logits.teacher_logits,
                loss_mask=gated_mask,
                completion_ids=getattr(distillation_logits, "completion_ids", None),
            )
            loss = super()._compute_self_distillation_loss(model, inputs, gated_logits)
            elapsed = time.perf_counter() - t0
            n_valid = int(valid_mask.sum().item())
            n_int = int(intervene_mask.sum().item())
            self.actuator_ssd = self._ssd_accounting.record_counts(
                interventions=n_int,
                total_tokens=n_valid,
                elapsed_seconds=elapsed,
            )
            sink = getattr(self, "_metrics", None)
            if isinstance(sink, dict):
                mode = "train" if getattr(model, "training", True) else "eval"
                bucket = sink.setdefault(mode, {})
                if isinstance(bucket, dict):
                    bucket.setdefault("ssd/intervention_rate", []).append(
                        float(self.actuator_ssd["ssd_intervention_rate"])
                    )
                    bucket.setdefault("ssd/interventions", []).append(float(n_int))
            return loss

    SSDSDFTTrainer.__name__ = f"SSD{base_cls.__name__}"
    return SSDSDFTTrainer


def build_trainer(
    recipe: Any,
    model: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    eval_dataset: Any,
    common: Mapping[str, Any],
    peft_config: Any,
    ssd_jsd_threshold: float | None = None,
) -> Any:
    """TRL's ``SDFTTrainer`` for ``recipe`` on the loaded ``model`` (``methods.build_method_trainer``
    hands it the arguments every method shares and the recipe's LoRA config, which TRL applies)."""
    from trl.experimental.sdft import SDFTConfig, SDFTTrainer

    skald_summary: dict[str, Any] | None = None
    if _skald_active(recipe):
        train_ds, eval_ds, skald_summary = _skald_rows(recipe, dataset, eval_dataset=eval_dataset)
    else:
        train_ds = hint_rows(dataset)
        eval_ds = (
            None
            if eval_dataset is None
            else hint_rows(eval_dataset, what="development rows")
        )

    transform = recipe.transform
    trsd_enabled = bool(getattr(transform, "trsd_trust_region", False))
    trsd_epsilon = getattr(transform, "trsd_epsilon", None)
    trsd_divergence = str(getattr(transform, "trsd_divergence", "reverse_kl") or "reverse_kl")
    skald_tilt_init = float(getattr(transform, "skald_tilt_init", 0.0) or 0.0)
    eff_ssd_threshold = (
        ssd_jsd_threshold
        if ssd_jsd_threshold is not None
        else getattr(transform, "ssd_jsd_threshold", None)
    )
    if eff_ssd_threshold is not None:
        eff_ssd_threshold = _validate_ssd_threshold(eff_ssd_threshold)

    args_obj = SDFTConfig(**_arguments(recipe, common))
    if (
        trsd_enabled
        and trsd_divergence == "hellinger"
        and args_obj.distillation_mode == "sampled_token"
    ):
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            "transform.trsd_divergence='hellinger' is not supported with self_distill "
            "distillation_mode='sampled_token'; use 'reverse_kl' or set "
            "trainer_args.distillation_mode to 'topk_logits' or 'full_logits'. "
            "Nothing was trained."
        )
    if skald_tilt_init > 0.0 and args_obj.distillation_mode == "sampled_token":
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            "transform.skald_tilt_init > 0.0 is not supported with self_distill "
            "distillation_mode='sampled_token' (tilting requires distribution logits); "
            "set trainer_args.distillation_mode to 'topk_logits' or 'full_logits', or set "
            "transform.skald_tilt_init: 0.0. Nothing was trained."
        )
    if eff_ssd_threshold is not None and args_obj.distillation_mode == "sampled_token":
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            "ssd_jsd_threshold is not supported with self_distill "
            "distillation_mode='sampled_token' (JSD token-switching requires distribution logits); "
            "set trainer_args.distillation_mode to 'topk_logits' or 'full_logits', or leave "
            "ssd_jsd_threshold unset. Nothing was trained."
        )
    teacher_server_active = bool(
        getattr(args_obj, "use_teacher_server", False)
        or common.get("use_teacher_server")
        or getattr(args_obj, "teacher_server_url", None)
        or getattr(args_obj, "teacher_server_base_url", None)
        or common.get("teacher_server_url")
        or common.get("teacher_server_base_url")
        or getattr(transform, "teacher_server_urls", None)
    )
    if eff_ssd_threshold is not None and teacher_server_active:
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            "ssd_jsd_threshold is not supported in teacher-server mode "
            "(use_teacher_server=True / remote teacher server does not expose local "
            "distribution logits for per-token JSD switching); disable use_teacher_server "
            "or leave ssd_jsd_threshold unset. Nothing was trained."
        )
    trainer_cls: type = SDFTTrainer
    extra_kwargs: dict[str, Any] = {}
    trsd_meta: dict[str, Any] | None = None
    if trsd_enabled or skald_tilt_init > 0.0:
        from actuator.adapters.trl.trsd import (
            DEFAULT_TRSD_EPSILON,
            make_trsd_sdft_trainer_cls,
        )

        eff_eps = float(DEFAULT_TRSD_EPSILON if trsd_epsilon is None else trsd_epsilon)
        trainer_cls = make_trsd_sdft_trainer_cls(SDFTTrainer)
        extra_kwargs = {
            "trsd_enabled": trsd_enabled,
            "trsd_epsilon": eff_eps,
            "trsd_divergence": trsd_divergence,
            "skald_tilt_init": skald_tilt_init,
        }
        trsd_meta = {
            "enabled": trsd_enabled,
            "epsilon": eff_eps,
            "divergence": trsd_divergence,
            "skald_tilt_init": skald_tilt_init,
        }

    if eff_ssd_threshold is not None:
        trainer_cls = make_ssd_sdft_trainer_cls(trainer_cls)
        extra_kwargs["ssd_jsd_threshold"] = eff_ssd_threshold
        world_size = int(getattr(args_obj, "world_size", 1) or 1)
        extra_kwargs["ssd_num_gpus"] = max(1, world_size)

    trainer = trainer_cls(
        model=model,
        args=args_obj,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        **extra_kwargs,
    )
    _keep_teacher_apart(trainer, recipe)
    if skald_summary is not None:
        trainer.actuator_skald = skald_summary
    if trsd_meta is not None:
        trainer.actuator_trsd = trsd_meta
    return trainer


def _find_peft_ema_callback(callbacks: Sequence[Any]) -> Any | None:
    """Locate TRL's ``PEFTAdapterEMACallback`` across both SDFT and SDPO (or duck-typed match)."""
    ema_classes: list[type] = []
    trl_loaded = "trl" in sys.modules
    for mod_name in (
        "trl.experimental.sdft.teacher_sync",
        "trl.experimental.sdpo.teacher_sync",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None and trl_loaded:
            try:
                mod = importlib.import_module(mod_name)
            except ImportError:
                mod = None
        cls = getattr(mod, "PEFTAdapterEMACallback", None) if mod is not None else None
        if isinstance(cls, type):
            ema_classes.append(cls)
    ema_tuple = tuple(ema_classes)
    for cb in callbacks:
        if ema_tuple and isinstance(cb, ema_tuple):
            return cb
        if hasattr(cb, "teacher_adapter_name") and hasattr(cb, "shadow_weights"):
            return cb
    return None


def _keep_teacher_apart(trainer: Any, recipe: Any) -> None:
    """Under LoRA with the moving-average teacher (TRL's ``PEFTAdapterEMACallback`` on SDFT or
    SDPO, which adds a ``"teacher"`` adapter when training starts): every save writes the trained
    adapter alone (PEFT saves every adapter it holds unless told which, ``selected_adapters``),
    the teacher's weights are kept beside it in each checkpoint and restored on resume
    (:class:`_KeptTeacher`), and the teacher adapter is removed when training ends, so what is
    judged, merged and exported is the trained adapter only. Under full fine-tuning TRL's moving
    average is a second copy synchronized each step (``SyncTeacherModelCallback``); a resumed run
    builds that copy again from the original weights, which the run says when it resumes."""
    import functools

    ema = _find_peft_ema_callback(trainer.callback_handler.callbacks)
    resume = recipe.trainer_settings.resume_from_checkpoint
    if ema is None:
        if teacher_kind(recipe) == "ema" and resume and trainer.accelerator.is_main_process:
            print(
                "Resuming self-distillation with full fine-tuning: the moving-average teacher "
                "starts again from the original weights (it is not kept in checkpoints).",
                flush=True,
            )
        return
    student = trainer.accelerator.unwrap_model(trainer.model).active_adapter
    trainer.model.save_pretrained = functools.partial(
        trainer.model.save_pretrained, selected_adapters=[student]
    )
    trainer.add_callback(_kept_teacher_class()(ema, resume))


def _kept_teacher_class() -> type:
    base_cls: type
    if "transformers" in sys.modules:
        from transformers import TrainerCallback

        base_cls = TrainerCallback
    else:
        base_cls = object

    class _KeptTeacher(base_cls):  # type: ignore[misc,valid-type]
        """Saves the moving-average teacher's weights with each checkpoint, puts them back on
        resume (after TRL's callback has made the adapter), and removes the adapter at the
        end."""

        def __init__(self, ema: Any, resume: str | None) -> None:
            self.ema = ema
            self.resume = resume

        def _model(self) -> Any:
            model = self.ema.model
            return model if self.ema.accelerator is None else self.ema.accelerator.unwrap_model(model)

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            kept = None if self.resume is None else Path(self.resume) / EMA_FILE
            if kept is None or not kept.is_file():
                return
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            loaded = load_file(str(kept))
            shadow = self.ema.shadow_weights
            for key, value in loaded.items():
                if key in shadow:
                    shadow[key].copy_(value.to(shadow[key].device, shadow[key].dtype))
            model = self._model()
            student = model.active_adapter
            model.set_adapter(self.ema.teacher_adapter_name)
            set_peft_model_state_dict(model, shadow, adapter_name=self.ema.teacher_adapter_name)
            model.set_adapter(student)

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if not state.is_world_process_zero or not self.ema.shadow_weights:
                return
            from safetensors.torch import save_file

            folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if folder.is_dir():
                save_file(
                    {k: v.detach().contiguous().cpu() for k, v in self.ema.shadow_weights.items()},
                    str(folder / EMA_FILE),
                )

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            model = self._model()
            if self.ema.teacher_adapter_name in getattr(model, "peft_config", {}):
                model.delete_adapter(self.ema.teacher_adapter_name)

    return _KeptTeacher
