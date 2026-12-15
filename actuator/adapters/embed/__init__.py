"""Modular bi-encoder embedding and cross-encoder reranker fine-tuning adapter.

Wraps upstream ``sentence-transformers`` (``>=6.0``) as strictly optional Lego blocks
(``transform.kind: embed`` and ``transform.kind: rerank``) with zero ``torch`` or
``sentence_transformers`` imports at module import time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EMBED_LOSSES: tuple[str, ...] = (
    "auto",
    "mnrl",
    "cached_mnrl",
    "cosent",
    "angle",
    "cosine",
    "triplet",
    "gist",
)
"""Supported bi-encoder embedding losses (``transform.embed.loss``)."""

RERANK_LOSSES: tuple[str, ...] = (
    "auto",
    "bce",
    "cmnrl",
    "mnrl",
    "mse",
    "margin_mse",
    "lambda",
    "listnet",
)
"""Supported cross-encoder reranker losses (``transform.embed.loss`` for ``rerank``)."""


@dataclass(frozen=True)
class EmbedRunResult:
    """Structured result emitted by :func:`run_embed_recipe`."""

    kind: str
    output_dir: Path
    artifact_kind: str  # "hf_model" | "peft_adapter"
    loss_name: str
    steps_completed: int
    epochs_completed: float
    train_loss: float | None
    peak_vram_gib: float | None
    elapsed_seconds: float
    stopped_early: bool = False
    matryoshka_dims: tuple[int, ...] = ()
    baseline_heldout: Any = None
    trained_heldout: Any = None
    baseline_metrics: dict[str, Any] = field(default_factory=dict)
    trained_metrics: dict[str, Any] = field(default_factory=dict)
    matryoshka_summary: list[dict[str, Any]] = field(default_factory=list)
    training_summary: dict[str, Any] = field(default_factory=dict)


def refuse_unavailable_embed(recipe: Any) -> None:
    """Refuse pre-spend when ``sentence-transformers`` or ``torch`` is missing."""
    from actuator.adapters.embed.trainer import refuse_unavailable_embed as _refuse

    _refuse(recipe)


def run_embed_recipe(
    recipe: Any,
    *,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]] | None,
    run_dir: Path,
    output_dir: Path,
    eval_mode: str = "fast",
    verbose: bool = False,
) -> EmbedRunResult:
    """Train and optionally evaluate an embedding or reranker model."""
    from actuator.adapters.embed.trainer import run_embed_recipe as _run

    return _run(
        recipe,
        train_rows=train_rows,
        eval_rows=eval_rows,
        run_dir=run_dir,
        output_dir=output_dir,
        eval_mode=eval_mode,
        verbose=verbose,
    )


__all__ = [
    "EMBED_LOSSES",
    "RERANK_LOSSES",
    "EmbedRunResult",
    "refuse_unavailable_embed",
    "run_embed_recipe",
]
