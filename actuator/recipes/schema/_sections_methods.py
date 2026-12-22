"""Method-specific recipe subsections (surgery, embed, specialists, vocab_adapt, external agent)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _reject_bool(value: Any, msg: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(msg)
    return value


def _validate_positive_lrs(value: tuple[float, ...], prefix: str) -> tuple[float, ...]:
    if not value or any(isinstance(v, bool) or v <= 0 or not math.isfinite(v) for v in value):
        raise ValueError(f"{prefix} must contain positive finite numbers")
    return value


def _validate_float_pair(
    value: Any, prefix: str, *, strict_lt: bool = False, unit_band: bool = False
) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(
            f"{prefix} must be a 2-item {'[low, high] band' if unit_band else '[min, max] pair'}"
        )
    lo = value[0]
    hi = value[1]
    if isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError(f"{prefix} bounds must be numbers, not booleans")
    try:
        flo = float(lo)
        fhi = float(hi)
    except (TypeError, ValueError):
        raise ValueError(f"{prefix} bounds must be finite numbers, got {value!r}") from None
    if not (math.isfinite(flo) and math.isfinite(fhi)):
        raise ValueError(f"{prefix} bounds must be finite")
    if unit_band and not (0.0 <= flo <= fhi <= 1.0):
        raise ValueError(f"{prefix} must satisfy 0.0 <= low <= high <= 1.0, got ({flo}, {fhi})")
    if strict_lt and not (flo < fhi):
        raise ValueError(f"{prefix} requires finite min < max")
    return (flo, fhi)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, use_attribute_docstrings=True)


class MergeBack(_Strict):
    """Blend the trained weights back toward the original model via mergekit."""

    method: Literal["linear", "slerp", "ties", "dare_ties"]
    weight: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class SurgerySection(_Strict):
    """Optional ``transform.surgery`` parameters for ``transform.kind: abliterate``."""

    engine: Literal["actuator", "heretic"] = "actuator"
    mode: Literal["refusal", "overrefusal", "topic"] = "refusal"
    output: Literal["adapter", "merged"] = "adapter"
    trials: int = Field(default=40, ge=1)
    rank: int = Field(default=1, ge=1)
    biproject: bool = True
    norm_preserve: bool = True
    heal: bool = False
    heal_steps: int = Field(default=30, ge=1)
    topic_pos: str | None = Field(default=None, min_length=1)
    topic_neg: str | None = Field(default=None, min_length=1)
    protect: str | None = Field(default=None, min_length=1)
    eval_topic: str | None = Field(default=None, min_length=1)
    topic_scorer: str | None = Field(default=None, min_length=1)
    gate_behavior: bool = False

    @model_validator(mode="after")
    def _validate_surgery(self) -> SurgerySection:
        if self.engine == "heretic":
            checks = (
                (f"mode: {self.mode}", self.mode in ("overrefusal", "topic")),
                ("output: adapter", "output" in self.model_fields_set and self.output == "adapter"),
                ("heal: true", self.heal),
                ("trials", "trials" in self.model_fields_set),
                ("rank", "rank" in self.model_fields_set and self.rank != 1),
                ("biproject: false", not self.biproject),
                ("norm_preserve: false", not self.norm_preserve),
                *(
                    (f, getattr(self, f) is not None)
                    for f in ("topic_pos", "topic_neg", "protect", "eval_topic", "topic_scorer")
                ),
                ("gate_behavior: true", self.gate_behavior),
            )
            conflicts = [label for label, hit in checks if hit]
            if conflicts:
                raise ValueError(
                    (
                        "transform.surgery.engine: heretic does not support "
                        f"{', '.join(conflicts)}; use engine: actuator"
                    )
                )
        return self


class EmbedSection(_Strict):
    """Optional ``transform.embed`` parameters for ``transform.kind: embed | rerank``."""

    loss: Literal[
        "auto",
        "mnrl",
        "cached_mnrl",
        "cosent",
        "angle",
        "cosine",
        "triplet",
        "gist",
        "bce",
        "cmnrl",
        "mse",
        "margin_mse",
        "lambda",
        "listnet",
    ] = "auto"
    matryoshka_dims: tuple[int, ...] | None = None
    mini_batch_size: int = Field(default=16, ge=1, le=2048)
    max_seq_length: int | None = Field(default=None, ge=16, le=32768)
    query_prefix: str = ""
    document_prefix: str = ""

    @field_validator("matryoshka_dims", mode="before")
    @classmethod
    def _parse_matryoshka_dims(cls, value: Any) -> tuple[int, ...] | None:
        if value in (None, "", []):
            return None
        if isinstance(value, str):
            raw: list[Any] = [tok.strip() for tok in value.split(",") if tok.strip()]
        elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
            raw = list(value)
        else:
            raise ValueError("transform.embed.matryoshka_dims must be a list of positive integers")
        dims: list[int] = []
        for item in raw:
            _reject_bool(item, "transform.embed.matryoshka_dims values must be positive integers")
            try:
                dim = int(item)
            except (TypeError, ValueError):
                raise ValueError(
                    f"transform.embed.matryoshka_dims contains non-integer {item!r}"
                ) from None
            if dim <= 0:
                raise ValueError(f"transform.embed.matryoshka_dims values must be > 0, got {dim}")
            if dim not in dims:
                dims.append(dim)
        return tuple(sorted(dims)) if dims else None


class DecisionSection(_Strict):
    """Optional ``transform.decision`` parameters for ``transform.kind: decision``."""

    questions: dict[str, dict[str, Any]] | None = None
    max_seq_len: int = Field(default=4096, ge=16, le=32768)
    read_twice_max_tokens: int = Field(default=3000, ge=0, le=32768)
    hidden_dim: int = Field(default=256, ge=16, le=4096)
    dropout: float = Field(default=0.15, ge=0.0, lt=1.0, allow_inf_nan=False)
    select_fraction: float = Field(default=0.15, gt=0.0, lt=0.5, allow_inf_nan=False)
    report_fraction: float = Field(default=0.15, gt=0.0, lt=0.5, allow_inf_nan=False)
    batch_size: int = Field(default=64, ge=1, le=2048)
    lrs: tuple[float, ...] = (3e-4, 1e-3)
    inits: tuple[Literal["residual", "cold"], ...] = ("residual", "cold")
    thresholds: dict[str, float] | None = None

    @field_validator("questions")
    @classmethod
    def _validate_questions(
        cls, value: dict[str, dict[str, Any]] | None
    ) -> dict[str, dict[str, Any]] | None:
        if value is None:
            return None
        if not value or len(value) > 64:
            raise ValueError(
                "transform.decision.questions must define at least 1 question when set"
                if not value
                else f"transform.decision.questions supports at most 64 questions, got {len(value)}"
            )
        for q_name, spec in value.items():
            if not q_name or "." in q_name or len(q_name) > 200:
                raise ValueError(
                    f"transform.decision.questions key {q_name!r} must be 1..200 chars without '.'"
                )
            if not isinstance(spec, Mapping):
                raise ValueError(f"transform.decision.questions[{q_name!r}] must be a mapping")
            if str(spec.get("type") or "").strip().lower() not in (
                "noul",
                "choice",
                "score",
                "bool",
                "boolean",
                "yes_no",
            ):
                raise ValueError(
                    (
                        f"transform.decision.questions[{q_name!r}].type must be 'noul', "
                        "'choice', or 'score'"
                    )
                )
        return value

    @field_validator("lrs")
    @classmethod
    def _validate_lrs(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        return _validate_positive_lrs(value, "transform.decision.lrs")

    @field_validator("thresholds")
    @classmethod
    def _validate_thresholds(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is not None:
            for k, v in value.items():
                if isinstance(v, bool) or not (0.0 <= float(v) <= 1.0):
                    raise ValueError(
                        f"transform.decision.thresholds[{k!r}] must be in [0, 1], got {v!r}"
                    )
        return value


class RouterSection(_Strict):
    """Optional ``transform.router`` parameters for ``transform.kind: router``."""

    candidates: tuple[str, ...] | None = None
    fallback: str | None = Field(default=None, min_length=1)
    rubric: str | None = Field(default=None, min_length=1)
    pricing: dict[str, float] | None = None
    max_quality_drop: float = Field(default=0.02, ge=0.0, le=0.5, allow_inf_nan=False)
    score_range: tuple[float, float] | None = None
    layer: int | Literal["auto"] = "auto"
    max_seq_len: int = Field(default=4096, ge=16, le=32768)
    hidden_dim: int = Field(default=256, ge=16, le=4096)
    dropout: float = Field(default=0.15, ge=0.0, lt=1.0, allow_inf_nan=False)
    select_fraction: float = Field(default=0.15, gt=0.0, lt=0.5, allow_inf_nan=False)
    report_fraction: float = Field(default=0.15, gt=0.0, lt=0.5, allow_inf_nan=False)
    batch_size: int = Field(default=64, ge=1, le=2048)
    lrs: tuple[float, ...] = (3e-4, 1e-3)

    @field_validator("candidates")
    @classmethod
    def _validate_candidates(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        cleaned = tuple(str(c).strip() for c in value if str(c).strip())
        if len(cleaned) < 2 or len(set(cleaned)) != len(cleaned):
            raise ValueError(
                "transform.router.candidates must list at least 2 distinct non-empty model IDs"
            )
        return cleaned

    @field_validator("pricing")
    @classmethod
    def _validate_pricing(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is None:
            return None
        out: dict[str, float] = {}
        for k, v in value.items():
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                or float(v) < 0.0
            ):
                raise ValueError(
                    (
                        f"transform.router.pricing[{k!r}] must be a non-negative finite "
                        f"number, got {v!r}"
                    )
                )
            out[str(k)] = float(v)
        return out

    @field_validator("score_range", mode="before")
    @classmethod
    def _validate_score_range(cls, value: Any) -> tuple[float, float] | None:
        return _validate_float_pair(value, "transform.router.score_range", strict_lt=True)

    @field_validator("layer", mode="before")
    @classmethod
    def _validate_layer(cls, value: Any) -> int | Literal["auto"]:
        if isinstance(value, str) and value.strip().lower() == "auto":
            return "auto"
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"transform.router.layer must be 'auto' or an integer >= 1, got {value!r}"
            )
        return value

    @field_validator("lrs")
    @classmethod
    def _validate_router_lrs(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        return _validate_positive_lrs(value, "transform.router.lrs")

    @model_validator(mode="after")
    def _validate_router_consistency(self) -> RouterSection:
        if (
            self.candidates is not None
            and self.fallback is not None
            and self.fallback not in self.candidates
        ):
            raise ValueError(
                (
                    f"transform.router.fallback {self.fallback!r} must be listed in "
                    "transform.router.candidates"
                )
            )
        return self


class CartridgeSection(_Strict):
    """Optional ``transform.cartridge`` parameters for ``transform.kind: cartridge``."""

    mode: Literal["context", "rl_expert"] = "context"
    context_text: str | None = Field(default=None, min_length=1)
    context_file: str | None = Field(default=None, min_length=1)
    num_prefix_tokens: int | None = Field(default=None, ge=1, le=4096)
    insert_position: Literal["prepend", "system_start"] | None = None
    prefix_robust_prob: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    prefix_robust_max_tokens: int = Field(default=256, ge=1, le=4096)
    teacher_model: str | None = Field(default=None, min_length=1)
    teacher_completions_path: str | None = Field(default=None, min_length=1)
    batch_size: int = Field(default=4, ge=1, le=256)
    grad_accum_steps: int = Field(default=1, ge=1, le=256)
    warmup_ratio: float = Field(default=0.05, ge=0.0, lt=1.0, allow_inf_nan=False)
    weight_decay: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    optimizer: Literal["adamw", "muon"] = "adamw"
    max_completion_tokens: int = Field(default=1024, ge=16, le=16384)
    enable_thinking: bool = False
    system_prompt: str | None = Field(default=None, min_length=1)
    top_k: int = Field(default=20, ge=1, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    lr: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    steps: int | None = Field(default=None, gt=0)
    max_seq_len: int = Field(default=2048, ge=16, le=32768)
    report_fraction: float = Field(default=0.15, gt=0.0, lt=0.5, allow_inf_nan=False)
    min_eval_items: int = Field(default=6, ge=1)
    strict_context: bool = False

    @field_validator(
        "num_prefix_tokens",
        "prefix_robust_prob",
        "prefix_robust_max_tokens",
        "batch_size",
        "grad_accum_steps",
        "warmup_ratio",
        "weight_decay",
        "max_completion_tokens",
        "top_k",
        "temperature",
        "lr",
        "steps",
        "max_seq_len",
        "report_fraction",
        "min_eval_items",
        mode="before",
    )
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool(
            value, "transform.cartridge numeric fields must be numbers, not booleans"
        )

    @model_validator(mode="after")
    def _apply_mode_defaults(self) -> CartridgeSection:
        if self.num_prefix_tokens is None:
            object.__setattr__(self, "num_prefix_tokens", 256 if self.mode == "rl_expert" else 64)
        if self.insert_position is None:
            object.__setattr__(
                self, "insert_position", "system_start" if self.mode == "rl_expert" else "prepend"
            )
        if self.mode == "context" and self.insert_position != "prepend":
            raise ValueError(
                f"transform.cartridge.insert_position: {self.insert_position!r} is not supported "
                "for mode: context (context distillation always prepends soft-prompt embeddings); "
                "use insert_position: prepend or switch to mode: rl_expert"
            )
        if self.temperature is None:
            object.__setattr__(self, "temperature", 0.0 if self.mode == "rl_expert" else 1.0)
        if self.mode == "context" and self.temperature <= 0.0:
            raise ValueError("transform.cartridge.temperature must be > 0 for mode: context")
        return self


class RewardHeadSection(_Strict):
    """Optional ``transform.reward_head`` parameters for ``transform.kind: reward_head``."""

    rubric: str | None = Field(default=None, min_length=1)
    max_seq_len: int = Field(default=2048, ge=16, le=32768)
    epochs: int = Field(default=60, ge=1, le=2000)
    weight_decay: float = Field(default=0.01, ge=0.0, allow_inf_nan=False)
    select_fraction: float = Field(default=0.15, gt=0.0, lt=0.5, allow_inf_nan=False)
    report_fraction: float = Field(default=0.15, gt=0.0, lt=0.5, allow_inf_nan=False)
    min_eval_items: int = Field(default=8, ge=1)
    min_pairwise_accuracy: float = Field(default=0.55, ge=0.0, le=1.0, allow_inf_nan=False)
    min_auroc: float = Field(default=0.55, ge=0.0, le=1.0, allow_inf_nan=False)
    max_ece: float = Field(default=0.25, ge=0.0, le=1.0, allow_inf_nan=False)
    pairwise_weight: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)
    pointwise_weight: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)

    @field_validator(
        "max_seq_len",
        "epochs",
        "weight_decay",
        "select_fraction",
        "report_fraction",
        "min_eval_items",
        "min_pairwise_accuracy",
        "min_auroc",
        "max_ece",
        "pairwise_weight",
        "pointwise_weight",
        mode="before",
    )
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool(
            value, "transform.reward_head numeric fields must be numbers, not booleans"
        )


class VocabAdaptSection(_Strict):
    """Opt-in 1-GPU 16-bit domain vocabulary adaptation."""

    add_tokens: tuple[str, ...] = ()
    add_special_tokens: tuple[str, ...] = ()
    expand_from_data: str | None = Field(default=None, min_length=1)
    expand_k: int = Field(default=0, ge=0)
    min_frequency: int = Field(default=5, ge=1)
    init_method: Literal["exp_subtoken", "subword_mean", "mean_resizing"] = "exp_subtoken"
    resize_to_multiple_of: int | None = Field(default=None, gt=0)
    embedding_training: Literal["modules_to_save", "full"] = "modules_to_save"

    @field_validator("expand_k", "min_frequency", "resize_to_multiple_of", mode="before")
    @classmethod
    def _reject_bools(cls, value: Any) -> Any:
        return _reject_bool(value, "vocab_adapt numeric fields must be integers, not booleans")

    @field_validator("add_tokens", "add_special_tokens")
    @classmethod
    def _validate_token_strings(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not isinstance(tok, str) or tok == "" for tok in value):
            raise ValueError("vocab_adapt token entries must be non-empty strings")
        return value

    @model_validator(mode="after")
    def _validate_vocab_adapt(self) -> VocabAdaptSection:
        if not self.add_tokens and not self.add_special_tokens and self.expand_k <= 0:
            raise ValueError(
                (
                    "vocab_adapt requires at least one of add_tokens, add_special_tokens, or "
                    "expand_k > 0"
                )
            )
        if self.expand_k > 0 and self.expand_from_data is None:
            object.__setattr__(self, "expand_from_data", "training_data")
        return self


class ExternalAgentSection(_Strict):
    """External agent program trained on a folder of ``task.md`` tasks (GRPO, async vLLM)."""

    tasks: str = Field(min_length=1)
    command: str = Field(min_length=1)
    timeout: float | None = Field(default=None, gt=0, allow_inf_nan=False)
