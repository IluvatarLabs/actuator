"""HarnessMinusMinus EDG minimal-harness greedy ablator.

Implements the pure-stdlib opt-in Essential-Domain-Guidance (EDG) ablation block
for stripping non-earning scaffolding from an allowlisted harness surface:

- Validates :func:`assert_surface_disjoint` and :func:`is_path_allowlisted` on
  every supplied file before any evaluation runs.
- Parses markdown/text files into ordered scaffolding sections (leaving
  structured JSON/YAML/TOML configs atomic so ablation never emits invalid
  syntax).
- Greedily ablates optional sections from largest token cost downward,
  evaluating strictly on ``split.dev_ids`` under :class:`BudgetLedger`.
- Keeps a section whenever removing it degrades ``dev`` score beyond
  ``max(max_regression, 0.0)`` after conservatively adding ``noise_floor`` so
  noisy single-seed rollouts never strip essential instructions.

This block is opt-in and OFF by default (:attr:`EdgConfig.enabled`).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.harness.blocks.rrsi_pruner import (
    _score_from_dev_eval,
    _validate_dev_split,
)
from actuator.harness.contracts import HarnessSurface, QualifiedTaskSplit
from actuator.harness.refine import (
    BudgetExhaustedError,
    BudgetLedger,
    estimate_token_count,
)
from actuator.harness.semantic_floor import (
    SemanticFloorViolation,
    assert_surface_disjoint,
    is_path_allowlisted,
)

__all__ = [
    "AblationStepRecord",
    "CompleteTaskTokenAccount",
    "EdgAblationReport",
    "EdgConfig",
    "ScaffoldingSection",
    "ablate_minimal_harness",
    "parse_scaffolding_sections",
]

_HEADING_RE = re.compile(r"(?m)^#{1,6}\s+.+$")
_STRUCTURED_SUFFIXES = frozenset({".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"})
_EPS = 1e-12


@dataclass
class CompleteTaskTokenAccount:
    """Complete-Task Token Accounting across authorship, selection, retries, cached input, and failures.

    Ensures harness and co-optimization comparisons report all token spend honestly
    rather than counting only winning-path completion tokens.
    """

    authorship_tokens: int = 0
    selection_tokens: int = 0
    retry_tokens: int = 0
    cached_input_tokens: int = 0
    failure_tokens: int = 0
    weight_train_tokens: int = 0
    completed_tasks: int = 0

    def record(
        self,
        *,
        authorship: int = 0,
        selection: int = 0,
        retries: int = 0,
        cached_input: int = 0,
        failures: int = 0,
        weight_train: int = 0,
        completed_tasks: int = 0,
    ) -> None:
        for name, val in (
            ("authorship", authorship),
            ("selection", selection),
            ("retries", retries),
            ("cached_input", cached_input),
            ("failures", failures),
            ("weight_train", weight_train),
            ("completed_tasks", completed_tasks),
        ):
            if int(val) < 0:
                raise ValueError(f"{name} increment must be non-negative, got {val!r}")
        self.authorship_tokens += int(authorship)
        self.selection_tokens += int(selection)
        self.retry_tokens += int(retries)
        self.cached_input_tokens += int(cached_input)
        self.failure_tokens += int(failures)
        self.weight_train_tokens += int(weight_train)
        self.completed_tasks += int(completed_tasks)

    def merge(self, other: CompleteTaskTokenAccount | Mapping[str, Any]) -> None:
        if isinstance(other, Mapping):
            self.record(
                authorship=int(other.get("authorship_tokens", 0) or 0),
                selection=int(other.get("selection_tokens", 0) or 0),
                retries=int(other.get("retry_tokens", 0) or 0),
                cached_input=int(other.get("cached_input_tokens", 0) or 0),
                failures=int(other.get("failure_tokens", 0) or 0),
                weight_train=int(other.get("weight_train_tokens", 0) or 0),
                completed_tasks=int(other.get("completed_tasks", 0) or 0),
            )
        else:
            self.record(
                authorship=other.authorship_tokens,
                selection=other.selection_tokens,
                retries=other.retry_tokens,
                cached_input=other.cached_input_tokens,
                failures=other.failure_tokens,
                weight_train=other.weight_train_tokens,
                completed_tasks=other.completed_tasks,
            )

    @property
    def total_tokens(self) -> int:
        return (
            self.authorship_tokens
            + self.selection_tokens
            + self.retry_tokens
            + self.cached_input_tokens
            + self.failure_tokens
            + self.weight_train_tokens
        )

    @property
    def tokens_per_completed_task(self) -> float | None:
        if self.completed_tasks <= 0:
            return None
        return self.total_tokens / self.completed_tasks

    def to_dict(self) -> dict[str, Any]:
        tpt = self.tokens_per_completed_task
        return {
            "authorship_tokens": self.authorship_tokens,
            "selection_tokens": self.selection_tokens,
            "retry_tokens": self.retry_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "failure_tokens": self.failure_tokens,
            "weight_train_tokens": self.weight_train_tokens,
            "total_tokens": self.total_tokens,
            "completed_tasks": self.completed_tasks,
            "tokens_per_completed_task": None if tpt is None else round(tpt, 3),
        }


@dataclass(frozen=True)
class EdgConfig:
    """Opt-in configuration for HarnessMinusMinus EDG minimal ablation (OFF by default)."""

    enabled: bool = False
    max_regression: float = 0.0
    noise_floor: float = 0.0
    min_section_tokens: int = 1
    preserve_headings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_regression) or self.max_regression < 0.0:
            raise ValueError("max_regression must be finite and non-negative")
        if not math.isfinite(self.noise_floor) or self.noise_floor < 0.0:
            raise ValueError("noise_floor must be finite and non-negative")
        if self.min_section_tokens < 1:
            raise ValueError("min_section_tokens must be >= 1")


@dataclass(frozen=True)
class ScaffoldingSection:
    """One removable or protected scaffolding section inside an allowlisted file."""

    section_id: str
    file_path: str
    heading: str
    content: str
    token_count: int
    optional: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "file_path": self.file_path,
            "heading": self.heading,
            "token_count": self.token_count,
            "optional": self.optional,
        }


@dataclass(frozen=True)
class AblationStepRecord:
    """Audit entry for a single EDG section ablation trial."""

    section_id: str
    file_path: str
    token_count: int
    score_before: float
    score_after: float
    regression: float
    removed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "file_path": self.file_path,
            "token_count": self.token_count,
            "score_before": round(self.score_before, 6),
            "score_after": round(self.score_after, 6),
            "regression": round(self.regression, 6),
            "removed": self.removed,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class EdgAblationReport:
    """Full audit result returned by :func:`ablate_minimal_harness`."""

    minimal_files: dict[str, str]
    kept_section_ids: tuple[str, ...]
    removed_section_ids: tuple[str, ...]
    baseline_score: float
    final_score: float
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    noise_floor: float
    max_regression: float
    dev_evals_run: int
    stopped_by_budget: bool
    audit: tuple[AblationStepRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "minimal_files": dict(self.minimal_files),
            "kept_section_ids": list(self.kept_section_ids),
            "removed_section_ids": list(self.removed_section_ids),
            "baseline_score": round(self.baseline_score, 6),
            "final_score": round(self.final_score, 6),
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_saved": self.tokens_saved,
            "noise_floor": round(self.noise_floor, 6),
            "max_regression": round(self.max_regression, 6),
            "dev_evals_run": self.dev_evals_run,
            "stopped_by_budget": self.stopped_by_budget,
            "audit": [step.to_dict() for step in self.audit],
        }


def _normalize_surface_file_key(raw_path: str) -> str:
    cleaned = str(raw_path).strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip("/")
    if not cleaned or cleaned.startswith("/"):
        raise SemanticFloorViolation(
            f"Harness file path {raw_path!r} must be a non-empty relative path inside editable_root."
        )
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise SemanticFloorViolation(
            f"Harness file path {raw_path!r} contains disallowed traversal segments."
        )
    return cleaned


def _validate_surface_files(
    surface_files: Mapping[str, str],
    surface: HarnessSurface,
) -> dict[str, str]:
    assert_surface_disjoint(surface)
    validated: dict[str, str] = {}
    for raw_path, content in surface_files.items():
        rel = _normalize_surface_file_key(raw_path)
        if not is_path_allowlisted(rel, surface.allowlisted_paths):
            raise SemanticFloorViolation(
                f"File {rel!r} is outside HarnessSurface.allowlisted_paths "
                f"{list(surface.allowlisted_paths)} and cannot be ablated."
            )
        validated[rel] = str(content)
    return validated


def _split_file_sections(
    rel_path: str,
    content: str,
    *,
    protected_tokens: set[str],
) -> list[ScaffoldingSection]:
    if not content.strip():
        return []

    suffix = Path(rel_path).suffix.lower()
    if suffix in _STRUCTURED_SUFFIXES:
        sec_id = f"{rel_path}::file"
        optional = (rel_path not in protected_tokens) and (sec_id not in protected_tokens)
        return [
            ScaffoldingSection(
                section_id=sec_id,
                file_path=rel_path,
                heading=rel_path,
                content=content,
                token_count=estimate_token_count(content),
                optional=optional,
            )
        ]

    matches = list(_HEADING_RE.finditer(content))
    sections: list[ScaffoldingSection] = []
    if matches:
        first_start = matches[0].start()
        if first_start > 0 and content[:first_start].strip():
            preamble = content[:first_start]
            sec_id = f"{rel_path}::preamble"
            optional = (
                rel_path not in protected_tokens
                and sec_id not in protected_tokens
                and "preamble" not in protected_tokens
            )
            sections.append(
                ScaffoldingSection(
                    section_id=sec_id,
                    file_path=rel_path,
                    heading="preamble",
                    content=preamble,
                    token_count=estimate_token_count(preamble),
                    optional=optional,
                )
            )
        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
            block = content[start:end]
            heading_line = match.group(0).strip()
            heading_clean = heading_line.lstrip("#").strip()
            sec_id = f"{rel_path}::section_{idx}"
            optional = (
                rel_path not in protected_tokens
                and sec_id not in protected_tokens
                and heading_clean.lower() not in protected_tokens
                and heading_line.lower() not in protected_tokens
            )
            sections.append(
                ScaffoldingSection(
                    section_id=sec_id,
                    file_path=rel_path,
                    heading=heading_clean,
                    content=block,
                    token_count=estimate_token_count(block),
                    optional=optional,
                )
            )
        return sections

    # No markdown headings: split by blank-line paragraphs when multiple blocks exist.
    paragraphs = [part for part in re.split(r"(\n\s*\n)", content) if part]
    merged_blocks: list[str] = []
    buf = ""
    for piece in paragraphs:
        if piece.strip():
            if buf:
                merged_blocks.append(buf)
                buf = piece
            else:
                buf = piece
        else:
            buf += piece
    if buf:
        merged_blocks.append(buf)

    if len(merged_blocks) <= 1:
        sec_id = f"{rel_path}::file"
        optional = (rel_path not in protected_tokens) and (sec_id not in protected_tokens)
        return [
            ScaffoldingSection(
                section_id=sec_id,
                file_path=rel_path,
                heading=rel_path,
                content=content,
                token_count=estimate_token_count(content),
                optional=optional,
            )
        ]

    for idx, block in enumerate(merged_blocks):
        if not block.strip():
            continue
        sec_id = f"{rel_path}::block_{idx}"
        optional = (rel_path not in protected_tokens) and (sec_id not in protected_tokens)
        sections.append(
            ScaffoldingSection(
                section_id=sec_id,
                file_path=rel_path,
                heading=f"block_{idx}",
                content=block,
                token_count=estimate_token_count(block),
                optional=optional,
            )
        )
    return sections


def parse_scaffolding_sections(
    surface_files: Mapping[str, str],
    *,
    surface: HarnessSurface,
    protected_sections: Collection[str] = (),
) -> list[ScaffoldingSection]:
    """Validate ``surface_files`` against ``surface`` and parse into scaffolding sections."""
    validated = _validate_surface_files(surface_files, surface)
    protected = {str(p).strip().lower() for p in protected_sections if str(p).strip()}
    protected_exact = {str(p).strip() for p in protected_sections if str(p).strip()}
    all_protected = protected | protected_exact

    sections: list[ScaffoldingSection] = []
    for rel_path in sorted(validated):
        sections.extend(
            _split_file_sections(
                rel_path,
                validated[rel_path],
                protected_tokens=all_protected,
            )
        )
    return sections


def _render_files_from_sections(
    file_order: Sequence[str],
    all_sections: Sequence[ScaffoldingSection],
    removed_ids: set[str],
) -> dict[str, str]:
    per_file: dict[str, list[str]] = {rel: [] for rel in file_order}
    for sec in all_sections:
        if sec.section_id not in removed_ids:
            per_file[sec.file_path].append(sec.content)
    rendered: dict[str, str] = {}
    for rel in file_order:
        joined = "".join(per_file[rel])
        rendered[rel] = joined.strip() + ("\n" if joined.strip() else "")
    return rendered


def ablate_minimal_harness(
    surface_files: Mapping[str, str],
    dev_eval_fn: Callable[[Mapping[str, str], tuple[str, ...]], float | Mapping[str, float]],
    *,
    split: QualifiedTaskSplit,
    surface: HarnessSurface,
    baseline_score: float,
    noise_floor: float = 0.0,
    max_regression: float = 0.0,
    budget: BudgetLedger | None = None,
    protected_sections: Collection[str] = (),
    min_section_tokens: int = 1,
) -> EdgAblationReport:
    """Greedily ablate optional harness scaffolding from largest token cost downward.

    Enforces :func:`assert_surface_disjoint` and :func:`is_path_allowlisted` on
    every file before running any evaluation. Queries ``dev_eval_fn`` strictly on
    ``split.dev_ids`` under ``budget``, removing a section only when
    ``regression + noise_floor <= max(max_regression, 0.0)`` so noisy rollouts
    never strip essential instructions.
    """
    validated_files = _validate_surface_files(surface_files, surface)
    dev_ids = _validate_dev_split(split, context="ablate_minimal_harness")

    if isinstance(baseline_score, bool) or not math.isfinite(float(baseline_score)):
        raise ValueError("baseline_score must be a finite float")
    if not math.isfinite(float(noise_floor)) or float(noise_floor) < 0.0:
        raise ValueError("noise_floor must be finite and non-negative")
    if not math.isfinite(float(max_regression)):
        raise ValueError("max_regression must be finite")
    if min_section_tokens < 1:
        raise ValueError("min_section_tokens must be >= 1")

    base_score = float(baseline_score)
    eff_noise = max(0.0, float(noise_floor))
    allowed_reg = max(0.0, float(max_regression))

    file_order = tuple(sorted(validated_files))
    sections = parse_scaffolding_sections(
        validated_files,
        surface=surface,
        protected_sections=protected_sections,
    )
    tokens_before = sum(estimate_token_count(text) for text in validated_files.values())

    # Greedy ablation order: largest token cost downward, deterministic tie-break.
    candidates = sorted(
        (sec for sec in sections if sec.optional and sec.token_count >= min_section_tokens),
        key=lambda sec: (-sec.token_count, sec.section_id),
    )

    removed_ids: set[str] = set()
    removed_order: list[str] = []
    audit: list[AblationStepRecord] = []
    current_score = base_score
    dev_evals_run = 0
    stopped_by_budget = False

    for sec in candidates:
        if budget is not None:
            try:
                budget.consume_rollouts(len(dev_ids))
            except BudgetExhaustedError as exc:
                stopped_by_budget = True
                audit.append(
                    AblationStepRecord(
                        section_id=sec.section_id,
                        file_path=sec.file_path,
                        token_count=sec.token_count,
                        score_before=current_score,
                        score_after=current_score,
                        regression=0.0,
                        removed=False,
                        reason=f"stopped by budget: {exc}",
                    )
                )
                break

        trial_removed = removed_ids | {sec.section_id}
        candidate_files = _render_files_from_sections(file_order, sections, trial_removed)
        raw_score = dev_eval_fn(candidate_files, dev_ids)
        dev_evals_run += 1
        cand_score = _score_from_dev_eval(
            raw_score, split=split, context="ablate_minimal_harness"
        )

        prev_score = current_score
        reg_vs_current = prev_score - cand_score
        reg_vs_baseline = base_score - cand_score
        regression = max(reg_vs_current, reg_vs_baseline)
        conservative_regression = regression + eff_noise

        if conservative_regression > allowed_reg + _EPS:
            if regression > allowed_reg + _EPS:
                reason = (
                    f"kept: removal degraded dev score by {regression:.4f} "
                    f"(> max_regression={allowed_reg:.4f})"
                )
            else:
                reason = (
                    f"kept: observed regression {regression:.4f} + noise_floor {eff_noise:.4f} "
                    f"= {conservative_regression:.4f} > max_regression={allowed_reg:.4f}"
                )
            audit.append(
                AblationStepRecord(
                    section_id=sec.section_id,
                    file_path=sec.file_path,
                    token_count=sec.token_count,
                    score_before=prev_score,
                    score_after=cand_score,
                    regression=regression,
                    removed=False,
                    reason=reason,
                )
            )
            continue

        removed_ids.add(sec.section_id)
        removed_order.append(sec.section_id)
        current_score = cand_score
        audit.append(
            AblationStepRecord(
                section_id=sec.section_id,
                file_path=sec.file_path,
                token_count=sec.token_count,
                score_before=prev_score,
                score_after=cand_score,
                regression=regression,
                removed=True,
                reason=(
                    f"removed: saved {sec.token_count} tokens "
                    f"(regression={regression:.4f}, noise_floor={eff_noise:.4f}, "
                    f"max_regression={allowed_reg:.4f})"
                ),
            )
        )

    minimal_files = (
        _render_files_from_sections(file_order, sections, removed_ids)
        if removed_ids
        else dict(validated_files)
    )
    tokens_after = sum(estimate_token_count(text) for text in minimal_files.values())
    kept_section_ids = tuple(
        sec.section_id for sec in sections if sec.section_id not in removed_ids
    )
    return EdgAblationReport(
        minimal_files=minimal_files,
        kept_section_ids=kept_section_ids,
        removed_section_ids=tuple(removed_order),
        baseline_score=base_score,
        final_score=current_score,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_saved=max(0, tokens_before - tokens_after),
        noise_floor=eff_noise,
        max_regression=allowed_reg,
        dev_evals_run=dev_evals_run,
        stopped_by_budget=stopped_by_budget,
        audit=tuple(audit),
    )
