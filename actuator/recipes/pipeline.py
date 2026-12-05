"""Unified 1-process training, evaluation, export, and receipt pipeline.

Three evaluation modes are supported via ``recipe.eval_mode`` (or ``eval_mode=``):

- ``fast`` (default): single-process training with in-process before/after
  held-out + generation-sanity Verdict (``disable_adapter()`` / ``enable_adapter()``),
  optional general-capability canary, optional blind pairwise LLM judge, and fast
  LoRA adapter export (``export-adapter/``) or merged export (``export-native/``).
  On Apple Silicon ``mlx``, evaluates natively via ``adapters.mlx.evaluate_pair``.
- ``strict`` (opt-in ``--verify-export``): fresh-process exact-artifact
  certification (untouched subprocess measurement -> training + merged 16-bit
  artifact -> trained subprocess measurement with SHA-256 provenance digest).
- ``none`` (``--no-eval``): train on 100% of user data with no split or
  evaluation overhead, save adapter or full model, and write a clean receipt.

Torch and backend ML stacks are imported lazily inside functions so validation,
CLI planning, and receipt inspection stay fast and dependency-light.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from actuator.audit.evidence import EvidenceBundle, bundle_for
from actuator.audit.receipt import (
    build_receipt,
    heldout_outcome,
    outcome_for,
    render_receipt,
    write_receipt,
)
from actuator.audit.shipgate import GateVerdict, ship_gate
from actuator.data.rows import SUFFIXES, split_parts
from actuator.errors import (
    ActuatorDefect,
    ActuatorRefusal,
    plain_error,
    refusal_record,
    write_refusal,
)
from actuator.eval import heldout as heldout_check
from actuator.eval.heldout import HeldoutScore
from actuator.eval.spec import HELDOUT, LM_EVAL, REFUSALS, is_pack, lm_eval_task
from actuator.probes import ProbePack, load_pack
from actuator.probes.pack import PackScore
from actuator.recipes.schema import (
    MANAGED_ENV_PREFIXES,
    ApplianceRecipe,
    EvalMode,
    ExportMode,
    hub_source,
    load_recipe,
    recipe_config_dict,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ADAPTER_DIR",
    "BASELINE_MEASUREMENTS",
    "DECODE_LENGTH",
    "EXIT_BLOCKED",
    "EXIT_OK",
    "EXPORT_ADAPTER_DIR",
    "FINAL_MEASUREMENTS",
    "HANDLED_LAUNCHES",
    "ORIGINAL_SOURCES_ENV",
    "PHASES",
    "PHASES_FILE",
    "PROBE_SCORES_FILE",
    "PROGRESS_FILE",
    "REFUSED_FILE",
    "RUN_ARTIFACTS",
    "SCORED_EXPORT",
    "TRAINED_FILE",
    "TRAINING_STAGE_ENV",
    "ChildFailed",
    "FlowError",
    "PipelineResult",
    "Reference",
    "StageRecord",
    "ValidationReport",
    "after_training",
    "baseline",
    "baseline_cache_dir",
    "claim_run_dir",
    "download",
    "export_stage",
    "local_dataset_path",
    "looks_like_local_dataset_path",
    "measure_reference",
    "reference_cache_dir",
    "reference_was_cached",
    "refuse_before_spending",
    "refuse_sampling_request",
    "refuse_unavailable_engine",
    "refuse_unresumable",
    "run_measurement",
    "run_pipeline",
    "run_recipe",
    "save_model_and_tokenizer",
    "validate_document",
    "whole_checkpoint",
]

EXIT_OK = 0
EXIT_BLOCKED = 2

PROGRESS_FILE = "metrics.jsonl"
PHASES_FILE = "phases.jsonl"
PHASES = ("download", "measure_original", "train", "measure_trained", "save", "export")
BASELINE_MEASUREMENTS = "baseline-measurements.json"
FINAL_MEASUREMENTS = "final-measurements.json"
PROBE_SCORES_FILE = "probe-scores.jsonl"
REFUSED_FILE = "refused.txt"
TRAINING_STAGE_ENV = "ACTUATOR_TRAINING_STAGE"
ORIGINAL_SOURCES_ENV = "ACTUATOR_ORIGINAL_SOURCES"
TRAINED_FILE = "trained.json"
SCORED_EXPORT = "export-native.scoring"
ADAPTER_DIR = "adapter"
EXPORT_ADAPTER_DIR = "export-adapter"
DECODE_LENGTH = 24
_BLEND = ".blend"
_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

HANDLED_LAUNCHES = (
    "`actuator run RECIPE --gpus N` trains on N GPUs for full and LoRA training: each GPU "
    "holds the whole model (DDP) unless memory sizing puts training above one GPU, when "
    "FSDP2 shards the model across GPUs."
)

RUN_ARTIFACTS: tuple[str, ...] = (
    "receipt.json",
    "receipt.json.sha256",
    "final-completions.json",
    BASELINE_MEASUREMENTS,
    FINAL_MEASUREMENTS,
    PROGRESS_FILE,
    "export-native",
    EXPORT_ADAPTER_DIR,
    SCORED_EXPORT,
    ADAPTER_DIR,
    TRAINED_FILE,
    "launches.jsonl",
    PROBE_SCORES_FILE,
)

_SFT_ROW_KINDS = frozenset({"sft", "distill"})
_PAIR_KINDS = frozenset({"dpo", "orpo", "reward"})
_DISTRIBUTED_ENVIRONMENT = frozenset(
    {
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "GROUP_WORLD_SIZE",
        "ROLE_RANK",
        "ROLE_NAME",
        "ROLE_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
    }
)
_DISTRIBUTED_PREFIXES = ("TORCHELASTIC_", "ACCELERATE_", "FSDP_")

_CLAIMED: list[Path] = []
_PREPARED: list[StageRecord] = []


class FlowError(ActuatorRefusal, RuntimeError):
    """A pipeline stage could not run, naming the recipe key or artifact responsible."""


class ChildFailed(ActuatorDefect):
    """A child measurement or merge process exited abnormally with output in ``log``."""

    def __init__(self, what: str, code: int, log: Path) -> None:
        self.log = log
        self.ended = (
            f"{what} was stopped from outside it (signal {-code})"
            if code < 0
            else f"{what} ended with an error"
        )
        super().__init__(f"{self.ended}; its output is in {log}")


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of document validation (:func:`validate_document`)."""

    ok: bool = True
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    findings: tuple[Any, ...] = ()
    advisories: tuple[str, ...] = ()


@dataclass(frozen=True)
class StageRecord:
    """One pipeline stage and its wall-clock cost."""

    name: str
    status: str
    seconds: float
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "seconds": self.seconds,
            "detail": self.detail,
        }


@dataclass
class Reference:
    """Untouched baseline measurements for the strict subprocess path."""

    scores: dict[str, PackScore] = field(default_factory=dict)
    completions: dict[str, list[str]] = field(default_factory=dict)
    cached: bool = False
    key: str = ""
    device: str = ""
    dtype: str = ""
    heldout: HeldoutScore | None = None
    placement: dict[str, Any] | None = None
    batch: int | None = None
    measured: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "cached": self.cached,
            "scores": {name: score.as_dict() for name, score in self.scores.items()},
        }


@dataclass
class PipelineResult:
    """Structured return value of :func:`run_pipeline`."""

    run_dir: Path
    verdict: str
    receipt_path: Path | None
    artifact_path: Path | None
    exit_code: int
    receipt: dict[str, Any] | None


# ---------------------------------------------------------------------------
# Run directory, phases, and dataset path helpers
# ---------------------------------------------------------------------------


def claim_run_dir(
    run_dir: Path, *, new_run_id: str | None = None, overwrite: bool = False
) -> Path:
    """Claim *run_dir* for a new run, refusing existing records unless ``overwrite=True``."""
    run_dir = Path(run_dir)
    if new_run_id is not None:
        if new_run_id in ("", ".", "..") or "/" in new_run_id or "\\" in new_run_id:
            raise FlowError(
                f"--new-run-id {new_run_id!r} must be a single directory name with no path "
                f"separators or parent references."
            )
        run_dir = run_dir / new_run_id

    existing = [name for name in RUN_ARTIFACTS if (run_dir / name).exists()]
    if existing:
        if overwrite:
            for name in (*RUN_ARTIFACTS, REFUSED_FILE, PHASES_FILE, "checkpoints"):
                target = run_dir / name
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                elif target.exists() or target.is_symlink():
                    target.unlink()
        else:
            raise FlowError(
                f"{run_dir} already holds a prior run's record ({', '.join(existing)}). "
                f"Use --overwrite to replace it, --new-run-id <name> to branch into a "
                f"subdirectory, or --out <dir> to write elsewhere. Nothing was run."
            )
    run_dir.mkdir(parents=True, exist_ok=True)
    _CLAIMED[:] = [run_dir]
    return run_dir


def _phase(
    run_dir: Path | None, phase: str, state: str, counts: tuple[int, int] | None = None
) -> None:
    if run_dir is None:
        return
    done, total = counts or (None, None)
    row = {
        "phase": phase,
        "state": state,
        "at": datetime.now(timezone.utc).isoformat(),
        "bytes_done": done,
        "bytes_total": total,
    }
    with (run_dir / PHASES_FILE).open("a", buffering=1, encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def reference_cache_dir(run_dir: Path, report_root: Path) -> Path:
    """Shared directory holding content-addressed reference measurements."""
    return Path(report_root)


baseline_cache_dir = reference_cache_dir


def looks_like_local_dataset_path(spec: str) -> bool:
    """Whether *spec* names a local file path rather than a Hugging Face Hub dataset ID."""
    return spec.endswith((*SUFFIXES, ".json")) or spec.startswith(("/", "./", "../", "~"))


def local_dataset_path(spec: str) -> Path | None:
    """Resolve *spec* to a local :class:`Path`, or ``None`` if it is a Hub dataset ID."""
    path = Path(spec).expanduser()
    if path.exists():
        return path
    if looks_like_local_dataset_path(spec):
        raise FlowError(
            f"transform.dataset: {spec!r} names a local file, and {path.resolve()} does not "
            f"exist. Relative paths resolve from the current directory ({Path.cwd()}); local "
            f"paths are never looked up on the Hub."
        )
    return None


def whole_checkpoint(checkpoint: Path) -> bool:
    """Return True when *checkpoint* contains a complete, readable ``trainer_state.json``."""
    try:
        json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return True


def refuse_unresumable(checkpoint: str) -> None:
    """Refuse a ``training.resume_from_checkpoint`` path that cannot be resumed."""
    path = Path(checkpoint)
    if not whole_checkpoint(path):
        why = (
            "does not exist"
            if not path.exists()
            else "is incomplete (missing or unreadable trainer_state.json)"
        )
        raise FlowError(
            f"training.resume_from_checkpoint: {path.absolute()} {why}; name a complete "
            f"checkpoint-<step> folder or remove the key to start fresh. Nothing was run."
        )


def _engine(recipe: ApplianceRecipe) -> str:
    return recipe.trainer_settings.engine


def refuse_unavailable_engine(recipe: ApplianceRecipe) -> None:
    """Refuse when the requested engine cannot run on this machine or recipe."""
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import mlx_unavailable

        reason = mlx_unavailable(recipe)
        if reason is not None:
            raise FlowError(f"{reason} Nothing was run.")


def refuse_sampling_request(recipe: Any, qualify_every: int | None) -> None:
    """Refuse unsupported mid-run calibration sampling flags if supplied."""
    if qualify_every is not None:
        raise FlowError(
            "Mid-run sensor qualification sampling (--qualify-every) has been removed; "
            "configure optional ML-native control under the recipe's control: section instead."
        )


# ---------------------------------------------------------------------------
# Document validation and pre-spend refusals
# ---------------------------------------------------------------------------


def validate_document(
    recipe: ApplianceRecipe,
    *,
    processes: int | None = None,
    split_pending: bool = False,
) -> tuple[ApplianceRecipe, ValidationReport]:
    """Validate *recipe* before spending compute. Returns ``(recipe, ValidationReport)``."""
    if recipe.transform.dataset is not None:
        local_dataset_path(recipe.transform.dataset)
    refuse_before_spending(recipe, processes=processes, split_pending=split_pending)
    for name in dict.fromkeys(recipe.probes):
        if is_pack(name):
            load_pack(name)
    warnings: list[str] = []
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import mlx_key_notes

        warnings.extend(mlx_key_notes(recipe))
    return recipe, ValidationReport(ok=True, warnings=tuple(warnings))


def refuse_before_spending(
    recipe: ApplianceRecipe,
    *,
    processes: int | None = None,
    split_pending: bool = False,
) -> None:
    """Check every refusal knowable from *recipe* and local inputs before loading models."""
    # Accept a wrapper with `.recipe` attribute if passed by older callers.
    if not isinstance(recipe, ApplianceRecipe) and hasattr(recipe, "recipe"):
        recipe = recipe.recipe

    for name in (
        recipe.model,
        recipe.tokenizer,
        recipe.trainer_settings.chat_template,
        recipe.transform.teacher_model,
    ):
        if name is not None:
            hub_source(name)

    _refuse_unmeasurable_checks(recipe)
    _refuse_unrunnable_document(recipe, processes, split_pending=split_pending)

    transform = recipe.transform
    if transform.dataset is not None:
        path = local_dataset_path(transform.dataset)
        if path is not None and path.is_file():
            _refuse_mismatched_rows(path, transform.dataset, transform.kind)
            if transform.reward is not None:
                _refuse_ungradable_rows(path, str(transform.reward))

    ctrl = recipe.control_config()
    if (
        ctrl.enabled
        and ctrl.preserve is not None
        and ctrl.preserve.replay_ratio > 0.0
        and ctrl.preserve.replay_dataset
    ):
        local_dataset_path(ctrl.preserve.replay_dataset)


def _refuse_unmeasurable_checks(recipe: ApplianceRecipe) -> None:
    probes = set(recipe.probes)
    if recipe.transform.kind == "reward":
        others = sorted(probe for probe in probes if probe != HELDOUT)
        if others:
            raise FlowError(
                f"preserve: a reward model scores answers and writes none, so {others} cannot "
                f"judge it; judge it with heldout alone. Nothing was run."
            )
    for entry in recipe.preserve:
        if entry.probe == HELDOUT and not entry.setpoint.is_invariant:
            raise FlowError(
                f"preserve: heldout uses no-regression checks; {entry.setpoint.text!r} asks "
                f"for a tolerance its per-row scores cannot take. Declare setpoint: "
                f"no-regression for it. Nothing was run."
            )
    mid_run = recipe.probe_scores.items if recipe.probe_scores is not None else None
    named = [probe for probe in mid_run or () if not is_pack(probe)]
    if named:
        raise FlowError(
            f"probe_scores.items: {named} are end-of-run checks; probe_scores runs probe "
            f"packs during training. Name packs there or drop probe_scores. Nothing was run."
        )
    if recipe.probe_scores is not None and not any(is_pack(e.probe) for e in recipe.preserve):
        raise FlowError(
            "probe_scores scores the probe packs declared in preserve during training, and "
            "preserve has none. Add a pack to preserve or drop probe_scores. Nothing was run."
        )

    # In eval_mode="strict", an explicit heldout check requires an existing unseen split.
    # In eval_mode="fast", local unsplit datasets can be auto-split (or skipped with advisory
    # below 30 rows) and managed RL environments (env:/vf:/harbor:) with dataset=None run
    # cleanly without a dataset split; Hub datasets without a split still require one if
    # heldout is explicitly declared in preserve.
    is_managed_env = bool(recipe.transform.environment) and str(
        recipe.transform.environment
    ).startswith(MANAGED_ENV_PREFIXES)
    if recipe.eval_mode != "none" and HELDOUT in probes:
        dataset = recipe.transform.dataset
        if heldout_check.unseen(dataset) is None:
            is_local_file = dataset is not None and (local_dataset_path(dataset) is not None)
            if recipe.eval_mode == "strict" or (not is_local_file and not is_managed_env):
                raise FlowError(heldout_check.no_split(dataset))

    tasks = sorted(task for task in map(lm_eval_task, probes) if task is not None)
    if tasks and recipe.eval_mode != "none":
        from actuator.eval.harness import task_problem

        for task in tasks:
            problem = task_problem(task)
            if problem is not None:
                raise FlowError(f"{problem} Nothing was run.")


def _refuse_unrunnable_document(
    recipe: ApplianceRecipe,
    processes: int | None,
    *,
    split_pending: bool = False,
) -> None:
    import importlib.util

    if (
        recipe.transform.kind == "grpo"
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("trl") is not None
    ):
        from actuator.adapters.trl.methods import group_size_problem

        count = processes if processes is not None else int(os.environ.get("WORLD_SIZE", "1"))
        problem = group_size_problem(recipe, count)
        if problem is not None:
            raise FlowError(problem)

    if recipe.trainer_settings.resume_from_checkpoint is not None:
        refuse_unresumable(recipe.trainer_settings.resume_from_checkpoint)

    dataset = recipe.transform.dataset
    parts = split_parts(dataset) if dataset is not None else None
    if not split_pending:
        if recipe.trainer_settings.select_best and (parts is None or "dev" not in parts):
            raise FlowError(
                f"training.select_best keeps the checkpoint scoring best on development rows, "
                f"and transform.dataset ({dataset}) has no dev split beside it. Split the data "
                f"first (actuator data split or actuator train), or switch select_best off. "
                f"Nothing was run."
            )
        if _engine(recipe) == "mlx" and parts is None and recipe.eval_mode == "strict":
            raise FlowError(
                f"The MLX engine in strict mode expects a split dataset, and transform.dataset "
                f"({dataset}) is not one. Split it with `actuator data split` or train with "
                f"`actuator train`. Nothing was run."
            )


def _refuse_mismatched_rows(path: Path, spec: str, kind: str) -> None:
    try:
        with path.open(encoding="utf-8") as stream:
            row = json.loads(next((line for line in stream if line.strip()), "null"))
    except (OSError, ValueError):
        return
    if not isinstance(row, dict):
        return
    pair = "chosen" in row and "rejected" in row
    if (kind in _SFT_ROW_KINDS and pair) or (kind in _PAIR_KINDS and not pair):
        raise FlowError(
            f"transform.dataset: rows in {spec!r} "
            f"{'are' if pair else 'are not'} preference pairs ('chosen' and 'rejected'), "
            f"and transform.kind {kind!r} trains on "
            f"{'text or chat/completion rows' if kind in _SFT_ROW_KINDS else 'preference pairs'}. "
            f"Point transform.dataset at rows of the matching shape or change transform.kind. "
            f"Nothing was run."
        )


def _refuse_ungradable_rows(path: Path, reward: str) -> None:
    from actuator.probes.reward import reward_problem

    try:
        lines = path.read_text(encoding="utf-8").split("\n")
        rows = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError):
        return
    problem = reward_problem(reward, [row for row in rows if isinstance(row, dict)])
    if problem is not None:
        raise FlowError(f"{problem}. Nothing was run.")


# ---------------------------------------------------------------------------
# Auto-splitting for eval_mode="fast"
# ---------------------------------------------------------------------------


def _prepare_fast_split(
    recipe: ApplianceRecipe, run_dir: Path
) -> tuple[ApplianceRecipe, str | None]:
    """Auto-split a local unsplit dataset when ``eval_mode == 'fast'``.

    Uses :func:`actuator.eval.heldout.recommend_split`: below 30 rows, skips
    splitting and returns ``(recipe, advisory)`` so 100% of rows train without
    producing a guaranteed-indeterminate 2-row held-out set.
    """
    dataset = recipe.transform.dataset
    if dataset is None:
        return recipe, None
    if split_parts(dataset) is not None:
        return recipe, None
    local = local_dataset_path(dataset)
    if local is None or not local.is_file():
        return recipe, None

    from actuator.data.rows import split as split_rows
    from actuator.data.rows import validate as validate_rows
    from actuator.data.rows import write_split

    try:
        validated = validate_rows(local)
    except ActuatorRefusal:
        return recipe, None

    total = len(validated.rows)
    rec = heldout_check.recommend_split(total)
    if not rec.should_split:
        return recipe, rec.advisory

    unseen_frac = rec.heldout_rows / total
    split_dir = run_dir / "data"
    parts = split_rows(
        validated.rows,
        shape=validated.shape,
        seed=recipe.run.seed,
        dev=0.0,
        unseen=unseen_frac,
    )
    write_split(
        validated,
        parts,
        split_dir,
        source=str(local.resolve()),
        seed=recipe.run.seed,
        fractions={"dev": 0.0, "unseen": unseen_frac},
    )
    train_path = str(split_dir / "train.jsonl")
    updated_transform = recipe.transform.model_copy(update={"dataset": train_path})
    updated = recipe.model_copy(update={"transform": updated_transform})
    return updated, None


# ---------------------------------------------------------------------------
# Reference measurement, download, and subprocess runner (strict & eval tools)
# ---------------------------------------------------------------------------


def _scorers(recipe: ApplianceRecipe, packs: Mapping[str, ProbePack]) -> dict[str, Any]:
    probes = dict.fromkeys(recipe.probes)
    planned = heldout_check.plan(recipe) if HELDOUT in probes else None
    is_managed_env = bool(recipe.transform.environment) and str(
        recipe.transform.environment
    ).startswith(MANAGED_ENV_PREFIXES)
    if HELDOUT in probes and planned is None:
        if not (is_managed_env and recipe.transform.dataset is None and recipe.eval_mode != "strict"):
            raise FlowError(
                f"{recipe.transform.dataset}: the split this run started with is no longer intact, "
                f"so there are no held-out rows to judge on. Re-run `actuator data split` and try again."
            )
    return {
        "packs": list(packs),
        "heldout": planned,
        "lm_eval": [task for task in map(lm_eval_task, probes) if task is not None],
    }


def _packs_only(packs: Mapping[str, ProbePack]) -> dict[str, Any]:
    return {"packs": list(packs), "heldout": None, "lm_eval": []}


def _measurement_batch(recipe: ApplianceRecipe) -> int:
    from actuator.eval.runtime import DEFAULT_BATCH_SIZE

    return recipe.evaluation.batch if recipe.evaluation is not None else DEFAULT_BATCH_SIZE


def _keyed_plan(planned: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    rows = (planned or {}).get("rows") or ()
    if not any(isinstance(row, Mapping) and row.get("images") for row in rows):
        return planned
    named = [
        {**row, "images": [Path(str(file)).name for file in row["images"]]}
        if isinstance(row, Mapping) and row.get("images")
        else row
        for row in rows
    ]
    return {**planned, "rows": named}


def _cache_key(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any] | None = None,
) -> str:
    def installed(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    scorers = scorers or _packs_only(packs)
    lm_eval_ver = installed("lm_eval") if scorers["lm_eval"] else None
    payload = json.dumps(
        {
            "model": _declared_source(recipe, "model"),
            "libraries": {name: installed(name) for name in ("torch", "transformers")},
            "original_sources": {
                role: record["identity"]
                for role, record in sorted(_reference_source_records(recipe).items())
            },
            "seed": recipe.run.seed,
            "max_new_tokens": DECODE_LENGTH,
            "generation": "measure, batched, 12",
            "batch_size": _measurement_batch(recipe),
            "tokenizer": _declared_source(recipe, "tokenizer"),
            **(
                {"chat_template": _declared_source(recipe, "chat_template")}
                if recipe.trainer_settings.chat_template
                else {}
            ),
            **({"model_args": dict(recipe.model_args)} if recipe.model_args else {}),
            "evaluation": None if recipe.evaluation is None else asdict(recipe.evaluation),
            "numerics": list(_scoring_numerics(recipe)),
            "packs": {name: pack.digest() for name, pack in sorted(packs.items())},
            "heldout": _keyed_plan(scorers["heldout"]),
            "lm_eval": {"tasks": scorers["lm_eval"], "version": lm_eval_ver},
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _kept_measurements() -> Path:
    from actuator.recipes.hardware import home

    return home() / "measurements"


def _write_whole(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        staged.write_bytes(payload)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _measurement_digest(measured: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {key: measured[key] for key in ("completions", "heldout", "lm_eval")}, sort_keys=True
    )
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def _kept_measurement(
    data: bytes, key: str, model: str, sources: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = json.loads(data)
    try:
        measured = {
            "completions": {name: list(texts) for name, texts in raw["completions"].items()},
            "heldout": raw.get("heldout"),
            "lm_eval": dict(raw.get("lm_eval") or {}),
        }
        fields = {
            "device": str(raw["device"]),
            "dtype": str(raw["dtype"]),
            "placement": raw.get("placement"),
            "batch": int(raw["batch"]),
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"incomplete measurement record: {type(exc).__name__} {exc}") from None
    recorded, actual = str(raw.get("digest", "")), _measurement_digest(measured)
    if recorded != actual:
        raise ValueError(f"digest mismatch ({actual} vs recorded {recorded or 'none'})")
    if raw.get("key") != key or raw.get("model") != model or raw.get("original_sources") != sources:
        raise ValueError("records another key, model, or source")
    return measured, fields


def baseline(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    run_dir: Path,
    *,
    use_cache: bool = True,
    scorers: Mapping[str, Any] | None = None,
    log: Path | None = None,
) -> Reference:
    """Measure or read cached untouched-model baseline scores (strict subprocess path)."""
    recipe = _bind_original_sources(recipe)
    scorers = scorers or _packs_only(packs)
    key = _cache_key(recipe, packs, scorers)
    sources = _reference_source_records(recipe)
    model = _declared_source(recipe, "model")
    name = f"reference-{key}.json"
    own, kept = Path(run_dir) / name, _kept_measurements() / name
    passed: list[str] = []

    for path in (own, kept) if use_cache else ():
        try:
            if not path.is_file():
                continue
            data = path.read_bytes()
            measured, fields = _kept_measurement(data, key, model, sources)
        except (OSError, ValueError) as exc:
            reason = (exc.strerror or str(exc)) if isinstance(exc, OSError) else str(exc)
            passed.append(f"cached measurement at {path} skipped ({reason})")
            logger.warning("%s", passed[-1])
            continue
        if path == kept:
            _write_whole(own, data)
        note = f"read from cached measurement at {kept}" if path == kept else ""
        return _reference(
            recipe, packs, scorers, measured, cached=True, key=key, note=note, **fields
        )

    measured = _measure_untouched(recipe, scorers, log)
    device, dtype = measured["numerics"]
    payload = json.dumps(
        {
            "key": key,
            "model": model,
            "original_sources": sources,
            "device": device,
            "dtype": dtype,
            "placement": measured.get("placement"),
            "batch": measured["batch"],
            "digest": _measurement_digest(measured),
            "completions": measured["completions"],
            "heldout": measured["heldout"],
            "lm_eval": measured["lm_eval"],
        },
        indent=1,
    ).encode()
    _write_whole(own, payload)
    held = measured["heldout"] or {}
    unplayed = sum(1 for value in held.get("values") or () if value is None)
    try:
        if not (held.get("metric") == heldout_check.TASK_REWARD and unplayed):
            _write_whole(kept, payload)
    except OSError as exc:
        logger.warning("could not cache reference measurement at %s (%s)", kept, exc)

    return _reference(
        recipe,
        packs,
        scorers,
        measured,
        cached=False,
        key=key,
        device=device,
        dtype=dtype,
        placement=measured.get("placement"),
        batch=measured["batch"],
        note=f"measured again: {'; '.join(passed)}" if passed else "",
    )


def _byte_rows(
    run_dir: Path | None, fetched: dict[str, tuple[int, int]]
) -> Callable[[str, int, int], None] | None:
    if run_dir is None:
        return None
    lock = threading.Lock()
    last = [time.monotonic()]

    def on_bytes(role: str, done: int, total: int) -> None:
        with lock:
            fetched[role] = (done, total)
            if time.monotonic() - last[0] >= 1:
                last[0] = time.monotonic()
                _phase(run_dir, "download", "started", _summed(fetched))

    return on_bytes


def _summed(fetched: Mapping[str, tuple[int, int]]) -> tuple[int, int]:
    return sum(done for done, _ in fetched.values()), sum(total for _, total in fetched.values())


def _models(recipe: ApplianceRecipe) -> list[tuple[str, str]]:
    teacher = recipe.transform.teacher_model
    return [("model", recipe.model), *([("teacher", teacher)] if teacher else [])]


def _download_detail(recipe: ApplianceRecipe) -> str:
    return ", ".join(
        f"{model} (local folder)"
        if Path(hub_source(model)[0]).expanduser().exists()
        else f"{model} in cache"
        for _role, model in _models(recipe)
    )


def download(
    recipe: ApplianceRecipe, *, on_bytes: Callable[[str, int, int], None] | None = None
) -> None:
    """Fetch pinned model (and optional teacher) files into the local Hub cache."""
    from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot

    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import MLX_WEIGHTS as weights
    else:
        weights = HF_WEIGHTS
    for role, model in _models(recipe):
        try:
            report = None if on_bytes is None else functools.partial(on_bytes, role)
            pinned_snapshot(model, weights, on_bytes=report)
        except ActuatorRefusal:
            raise
        except Exception as exc:
            message = " ".join(str(exc).split()).rstrip(".") or type(exc).__name__
            sentence = plain_error(exc, subject=f"the {role} {model}")
            if sentence is None:
                raise FlowError(
                    f"Could not download {model}: {message}. Check the network and free disk, "
                    f"then try again."
                ) from exc
            record = refusal_record(exc)
            raise FlowError(
                sentence,
                code=record["code"],
                facts={**record["facts"], role: model},
                remedies=record["remedies"],
            ) from exc


def _bind_original_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    if recipe.original_sources:
        return recipe
    from actuator.adapters.trl.methods import HF_WEIGHTS, source_binding

    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import MLX_WEIGHTS as weights
    else:
        weights = HF_WEIGHTS

    model = source_binding(recipe.model, weights)
    by_locator = {recipe.model: model}

    def binding(spec: str, source_weights: Sequence[str] = ()) -> dict[str, str]:
        found = by_locator.get(spec)
        if found is None:
            found = source_binding(spec, source_weights)
            by_locator[spec] = found
        return {**found, "declared": spec}

    teacher = recipe.transform.teacher_model
    sources = {
        "model": model,
        "tokenizer": binding(recipe.tokenizer or recipe.model),
        **(
            {"chat_template": binding(recipe.trainer_settings.chat_template)}
            if recipe.trainer_settings.chat_template is not None
            else {}
        ),
        **({"teacher": binding(teacher, weights)} if teacher is not None else {}),
    }
    return recipe.bind_original_sources(sources)


def _bind_handed_off_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    raw = os.environ.get(ORIGINAL_SOURCES_ENV)
    if raw is None:
        return recipe
    try:
        sources = json.loads(raw)
        if not isinstance(sources, Mapping):
            raise TypeError("source binding record is not a mapping")
        if not sources:
            return recipe
        return recipe.bind_original_sources(sources)
    except (TypeError, ValueError) as exc:
        raise FlowError(
            f"Invalid source-binding record ({exc}); cannot verify prepared sources. "
            "Nothing was trained."
        ) from exc


def _source_records(recipe: ApplianceRecipe) -> dict[str, dict[str, str]]:
    if not recipe.original_sources:
        recipe = _bind_original_sources(recipe)
    return {role: dict(record) for role, record in recipe.original_sources.items()}


def _reference_source_records(recipe: ApplianceRecipe) -> dict[str, dict[str, str]]:
    sources = _source_records(recipe)
    return {
        role: sources[role] for role in ("model", "tokenizer", "chat_template") if role in sources
    }


def _declared_source(recipe: ApplianceRecipe, role: str) -> str:
    record = recipe.original_sources.get(role)
    if record is not None:
        return str(record["declared"])
    if role == "tokenizer":
        return recipe.tokenizer or recipe.model
    if role == "chat_template":
        return str(recipe.trainer_settings.chat_template)
    return recipe.model


def measure_reference(
    recipe: ApplianceRecipe,
    out_dir: Path,
    *,
    use_cache: bool = True,
    verbose: bool = False,
    log: Path | None = None,
) -> ApplianceRecipe:
    """Download pinned models and measure the untouched reference (strict path)."""
    run_dir = _CLAIMED.pop() if _CLAIMED else None
    root = Path(out_dir).resolve()
    if run_dir is not None and root not in (run_dir.resolve(), run_dir.resolve().parent):
        run_dir = None
    if run_dir is not None:
        (run_dir / PHASES_FILE).write_text("", encoding="utf-8")

    started = time.perf_counter()
    fetched: dict[str, tuple[int, int]] = {}
    _phase(run_dir, "download", "started", (0, 0))
    download(recipe, on_bytes=_byte_rows(run_dir, fetched))
    _phase(run_dir, "download", "done", _summed(fetched))
    recipe = _bind_original_sources(recipe)
    stages = [
        StageRecord("download", "completed", time.perf_counter() - started, _download_detail(recipe))
    ]
    _say(verbose, f"download: {stages[-1].detail}")

    packs = {name: load_pack(name) for name in dict.fromkeys(recipe.probes) if is_pack(name)}
    started = time.perf_counter()
    _phase(run_dir, "measure_original", "started")
    reference = baseline(
        recipe,
        packs,
        Path(out_dir),
        use_cache=use_cache,
        scorers=_scorers(recipe, packs),
        log=log,
    )
    _phase(run_dir, "measure_original", "done")
    stages.append(
        StageRecord(
            "baseline",
            "cached" if reference.cached else "measured",
            time.perf_counter() - started,
            _baseline_detail(reference),
        )
    )
    _say(verbose, f"baseline: {stages[-1].detail}")
    _PREPARED[:] = stages
    return recipe


def reference_was_cached() -> bool:
    return bool(_PREPARED) and _PREPARED[-1].name == "baseline" and _PREPARED[-1].status == "cached"


def _reference(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: dict[str, Any],
    **fields: Any,
) -> Reference:
    scores, heldout = _scored(recipe.transform.reward, packs, scorers, measured)
    broken = (
        0
        if heldout is None
        else sum(1 for value in heldout.values if value is not None and not math.isfinite(value))
    )
    if broken:
        device, dtype = fields["device"], fields["dtype"]
        raise FlowError(
            f"The original model produced non-finite scores on {broken} of {heldout.n} held-out "
            f"rows ({device} / {dtype}). Try training.dtype: bfloat16 or float32. Nothing was trained."
        )
    return Reference(
        scores=scores,
        completions=measured["completions"],
        heldout=heldout,
        measured=measured,
        **fields,
    )


def _scored(
    reward: str | None,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: Mapping[str, Any],
) -> tuple[dict[str, PackScore], HeldoutScore | None]:
    scores = {name: packs[name].score(list(measured["completions"][name])) for name in packs}
    for task, found in measured.get("lm_eval", {}).items():
        items = found["items"]
        if items is None:
            raise FlowError(
                f"{LM_EVAL}{task} scores continuously rather than pass/fail per item on its "
                f"primary metric; use a binary-scored lm-eval task, heldout, or a probe pack."
            )
        scores[LM_EVAL + task] = PackScore(
            pack=LM_EVAL + task,
            n=len(items),
            scored=len(items),
            hits=int(sum(items)),
            per_probe=tuple(items),
            digest=found["digest"],
        )
    raw = measured.get("heldout")
    if raw is None:
        return scores, None
    values, passes = raw.get("values"), {}
    if raw["metric"] == "reward":
        from actuator.adapters.trl.measure import grade

        plan, samples = scorers["heldout"], int(raw.get("samples") or 1)
        asked = {**plan, "rows": [row for row in plan["rows"] for _ in range(samples)]}
        flat = grade(str(reward), asked, raw)
        groups = [flat[start : start + samples] for start in range(0, len(flat), samples)]
        values = [sum(group) / samples for group in groups]
        passes = heldout_check.pass_at_k(groups)
    answers_eos = tuple(bool(x) for x in (raw.get("answers_eos") or ()))
    return scores, HeldoutScore(
        raw["metric"], tuple(values), tuple(raw.get("answers") or ()), passes, answers_eos
    )


def _refusals_block(
    original: Mapping[str, PackScore], trained: Mapping[str, PackScore]
) -> dict[str, Any] | None:
    if REFUSALS not in trained:
        return None
    return {
        "original": original[REFUSALS].fraction,
        "trained": trained[REFUSALS].fraction,
        "n": trained[REFUSALS].n,
    }


def _measure_untouched(
    recipe: ApplianceRecipe, scorers: Mapping[str, Any], log: Path | None = None
) -> dict[str, Any]:
    from actuator.adapters.trl.appliance import template_source

    return _measure(
        recipe,
        scorers,
        model=recipe.model,
        tokenizer=recipe.tokenizer,
        numerics=_scoring_numerics(recipe),
        what="the original model",
        log=log,
        chat_template=template_source(recipe),
    )


def _final_measurement(
    recipe: ApplianceRecipe,
    scorers: Mapping[str, Any],
    model_dir: Path,
    numerics: tuple[str, str | None],
    batch: int | None = None,
    log: Path | None = None,
    digest: bool = False,
) -> dict[str, Any]:
    kl = [name for name in scorers["packs"] if load_pack(name).harmless]
    return _measure(
        recipe,
        scorers,
        model=str(model_dir),
        tokenizer=None,
        numerics=numerics,
        what="the trained model",
        log=log,
        **({"kl": {"against": recipe.model, "packs": kl}} if kl else {}),
        **({"batch": batch} if batch is not None else {}),
        **({"digest": True} if digest else {}),
    )


def _measure(
    recipe: ApplianceRecipe,
    scorers: Mapping[str, Any],
    *,
    model: str,
    tokenizer: str | None,
    numerics: tuple[str, str | None],
    what: str,
    log: Path | None = None,
    **extra: Any,
) -> dict[str, Any]:
    device, dtype = numerics
    spec = {
        "model": model,
        "tokenizer": tokenizer,
        "seed": recipe.run.seed,
        "device": device,
        "dtype": dtype,
        "profile": None if recipe.evaluation is None else asdict(recipe.evaluation),
        "model_args": dict(recipe.model_args),
        **scorers,
        **extra,
    }
    return run_measurement(spec, what, log=log)


def run_measurement(
    spec: Mapping[str, Any],
    what: str,
    *,
    doing: str = "Measuring",
    log: Path | None = None,
) -> dict[str, Any]:
    """Run ``python -m actuator.adapters.trl.measure`` in an isolated subprocess."""
    with tempfile.TemporaryDirectory(prefix="actuator-measure-") as work:
        out = Path(work) / "measured.json"
        spec_file = Path(work) / "spec.json"
        spec_file.write_text(json.dumps({**spec, "out": str(out)}), encoding="utf-8")
        command = [sys.executable, "-m", "actuator.adapters.trl.measure", str(spec_file)]

        from actuator.cli import launch

        plays = (spec.get("heldout") or {}).get("metric") == heldout_check.TASK_REWARD
        environment = {
            **{
                key: value
                for key, value in os.environ.items()
                if key not in _DISTRIBUTED_ENVIRONMENT
                and not key.startswith(_DISTRIBUTED_PREFIXES)
            },
            **(launch.playing() if plays else {}),
        }
        started = time.perf_counter()
        if log is not None:
            sys.stdout.flush()
            sys.stderr.flush()
        with (
            log.open("ab") if log is not None else contextlib.nullcontext() as output,
            subprocess.Popen(
                command,
                stdout=subprocess.PIPE if output is None else output,
                stderr=subprocess.PIPE if output is None else subprocess.STDOUT,
                text=output is None,
                env=environment,
            ) as process,
        ):
            try:
                stdout, stderr = process.communicate()
            finally:
                try:
                    launch._stop(process, timeout=60)
                finally:
                    if plays:
                        launch.after_playing()
        result = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        if "refused" in result:
            record = result.get("refusal") or {}
            raise FlowError(
                f"{doing} {what}: {result['refused']}",
                code=record.get("code"),
                facts=record.get("facts"),
                remedies=record.get("remedies", ()),
            )
        if process.returncode != 0 and log is not None:
            raise ChildFailed(f"{doing.lower()} {what}", process.returncode, log)
        if process.returncode != 0:
            raise ActuatorDefect(
                f"{doing} {what}: subprocess exited {process.returncode}\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            )
        return {**result, "seconds": time.perf_counter() - started}


def _scoring_numerics(
    recipe: ApplianceRecipe, reference: Reference | None = None
) -> tuple[str, str | None]:
    profile = recipe.evaluation
    if profile is not None and not profile.batch_only:
        return profile.device, profile.dtype
    if reference is not None:
        return reference.device, reference.dtype
    from actuator.adapters.trl.appliance import appliance_device

    device = appliance_device(recipe)
    dtype = recipe.trainer_settings.dtype
    return device, ("float32" if dtype is None and device == "mps" else dtype)


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def save_model_and_tokenizer(source: tuple[Any, Any], path: Path) -> None:
    """Save model weights (sharded at 5 GB) and tokenizer/processor to *path*."""
    model, tokenizer = source
    adapter = "save_embedding_layers" in inspect.signature(model.save_pretrained).parameters
    chosen = {"save_embedding_layers": False} if adapter else {}
    model.save_pretrained(path, max_shard_size="5GB", **chosen)
    tokenizer.save_pretrained(path)


def _keep_adapter(saved: Path, target: Path, tokenizer: Any) -> None:
    target.mkdir(parents=True, exist_ok=False)
    for name in _ADAPTER_FILES:
        shutil.copy2(saved / name, target / name)
    tokenizer.save_pretrained(target)


def export_stage(
    recipe: ApplianceRecipe, gate: Any, run_dir: Path, trainer: Any, staged: Any = None
) -> dict[str, Any]:
    """Promote or hold back the trained artifact according to *gate.blocks_export*."""
    base: dict[str, Any] = {
        "performed": False,
        "formats": [],
        "certified": gate.certified,
        "blocked": gate.blocks_export,
    }
    if gate.blocks_export:
        from actuator.adapters.trl.appliance import CHECKPOINTS_DIR

        base["note"] = (
            "EXPORT BLOCKED (--strict-gate): a declared check regressed or failed generation "
            "sanity, so no final export directory was promoted."
        )
        kept = []
        if staged is not None:
            base["kept"] = staged.as_dict()
            kept.append(f"scored weights in {SCORED_EXPORT}/")
        if (run_dir / ADAPTER_DIR).is_dir():
            kept.append(f"trained adapter in {ADAPTER_DIR}/")
        if kept:
            base["note"] += f" Kept in run folder: {' and '.join(kept)}."
        if staged is not None:
            base["note"] += (
                f" Run `actuator export {run_dir / SCORED_EXPORT} --export-anyway` to export anyway."
            )
        if recipe.trainer_settings.save_steps and (run_dir / CHECKPOINTS_DIR).is_dir():
            base["note"] += f" Training checkpoints remain in {CHECKPOINTS_DIR}/ for `actuator resume`."
        return base

    from actuator.actuators.export import ExportRefused, export_backend_native

    target = run_dir / "export-native"
    try:
        if staged is not None:
            if target.exists() or target.is_symlink():
                raise ExportRefused(f"export destination {target} already exists")
            os.replace(staged.path, target)
            report = replace(staged, path=str(target))
        else:
            model = getattr(trainer, "model", None)
            if model is None:
                base["note"] = "NOT EXPORTED — no trainer model supplied."
                return base
            report = export_backend_native(
                (model, trainer.processing_class), target, exporter=save_model_and_tokenizer
            )
    except ExportRefused as exc:
        base["note"] = f"NOT EXPORTED — {exc}"
        base["refused"] = str(exc)
        return base

    base.update(report.as_dict())
    base["performed"] = True
    base["formats"] = [report.format]
    base["note"] = (
        f"wrote {len(report.files)} backend-native file(s) at {report.path}; "
        f"artifact identity {report.digest}, exporter {report.exporter}."
    )
    return base


# ---------------------------------------------------------------------------
# Unified 1-process pipeline: run_pipeline()
# ---------------------------------------------------------------------------


def _apply_overrides(
    recipe: ApplianceRecipe,
    *,
    eval_mode: EvalMode | None,
    strict_gate: bool | None,
    export_mode: ExportMode | None,
    canary: bool | None,
    judge: str | None,
    control: dict[str, Any] | None = None,
) -> ApplianceRecipe:
    updates: dict[str, Any] = {}
    if eval_mode is not None:
        updates["eval_mode"] = eval_mode
    if strict_gate is not None:
        updates["strict_gate"] = strict_gate
    if export_mode is not None:
        updates["export_mode"] = export_mode
    if canary is not None:
        updates["canary"] = canary
    if judge is not None:
        updates["judge"] = judge
    if control is not None:
        updates["control"] = control
    if not updates:
        return recipe
    updated = recipe.model_copy(update=updates)
    return updated


def run_pipeline(
    recipe: ApplianceRecipe | str | Path,
    *,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    eval_mode: EvalMode | None = None,
    strict_gate: bool | None = None,
    export_mode: ExportMode | None = None,
    canary: bool | None = None,
    judge: str | None = None,
    verbose: bool = False,
    use_cache: bool = True,
    new_run_id: str | None = None,
) -> PipelineResult:
    """Execute a complete Actuator training + Verdict + export run.

    Default ``eval_mode="fast"`` runs in a single process with in-process before/after
    evaluation (or native MLX ``evaluate_pair`` on Apple Silicon), optional ML-native
    closed-loop control, and fast adapter export. ``eval_mode="strict"`` runs opt-in
    fresh-process exact-artifact certification. ``eval_mode="none"`` trains on 100% of
    rows without evaluation overhead. ``dry_run=True`` validates without writing files.
    """
    loaded = load_recipe(recipe) if isinstance(recipe, (str, Path)) else recipe
    active = _apply_overrides(
        loaded,
        eval_mode=eval_mode,
        strict_gate=strict_gate,
        export_mode=export_mode,
        canary=canary,
        judge=judge,
    )
    target_root = Path(out_dir) if out_dir is not None else Path(active.report)
    planned_dir = target_root / new_run_id if new_run_id else target_root

    validate_document(active)
    refuse_unavailable_engine(active)

    if dry_run:
        return PipelineResult(
            run_dir=planned_dir,
            verdict="dry_run",
            receipt_path=None,
            artifact_path=None,
            exit_code=EXIT_OK,
            receipt=None,
        )

    if active.transform.backend == "trl" and _engine(active) != "mlx":
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(active)

    if active.eval_mode == "strict":
        return _run_strict_pipeline(
            active,
            report_root=target_root,
            new_run_id=new_run_id,
            overwrite=overwrite,
            verbose=verbose,
            use_cache=use_cache,
        )

    run_dir = claim_run_dir(target_root, new_run_id=new_run_id, overwrite=overwrite)
    (run_dir / PHASES_FILE).write_text("", encoding="utf-8")

    if active.eval_mode == "none":
        return _run_no_eval_pipeline(active, run_dir=run_dir, verbose=verbose)

    return _run_fast_pipeline(active, run_dir=run_dir, verbose=verbose)


def _run_no_eval_pipeline(
    recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool
) -> PipelineResult:
    """``eval_mode == 'none'``: 100% of user data trains, no split/eval overhead."""
    stages: list[StageRecord] = []
    started = time.perf_counter()
    _phase(run_dir, "train", "started")

    if _engine(recipe) == "mlx":
        from actuator.actuators.export import inspect_artifact
        from actuator.adapters.mlx import mlx_key_notes, train_to_artifact

        artifact_path, training = train_to_artifact(recipe, run_dir)
        staged = inspect_artifact(artifact_path)
        _phase(run_dir, "train", "done")
        stages.append(
            StageRecord("train (mlx)", "completed", time.perf_counter() - started, "eval skipped")
        )
        gate = GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason="Evaluation skipped (eval_mode=none).",
            checks=(),
            tolerance=0.0,
            strict_gate=recipe.strict_gate,
            verdict="not_evaluated",
        )
        export = export_stage(recipe, gate, run_dir, None, staged)
        training = {**training, "mlx_notes": mlx_key_notes(recipe)}
        control_summary = None
    else:
        from actuator.adapters.trl.appliance import quiet_backend_logging, run_single_process

        quiet_backend_logging()
        outcome = run_single_process(
            recipe,
            run_dir=run_dir,
            eval_mode="none",
            export_mode=recipe.export_mode,
            strict_gate=recipe.strict_gate,
            canary=False,
            judge=None,
            heldout_plan=None,
            packs={},
            verbose=verbose,
        )
        _phase(run_dir, "train", "done")
        stages.extend(outcome["stages"])
        gate = outcome["gate"]
        export = outcome["export"]
        training = outcome["training"]
        control_summary = outcome.get("control_summary")

    document = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=(),
        export=export,
        training=training,
        data=_data_block(recipe),
        control_summary=control_summary,
    )
    document["eval_mode"] = "none"
    receipt_path = write_receipt(run_dir, document)
    artifact_path = Path(export["path"]) if export.get("performed") and export.get("path") else None
    if verbose:
        for line in render_receipt(document, verbose=True):
            print(line)
    return PipelineResult(
        run_dir=run_dir,
        verdict="not_evaluated",
        receipt_path=receipt_path,
        artifact_path=artifact_path,
        exit_code=EXIT_OK,
        receipt=document,
    )


def _mlx_heldout_score(
    reward: str | None,
    plan: Mapping[str, Any],
    result: Mapping[str, Any],
) -> HeldoutScore:
    raw = result.get("heldout") or {}
    metric = str(raw.get("metric") or plan.get("metric") or "nll")
    values = raw.get("values")
    passes: dict[str, float] = {}
    if metric == "reward":
        from actuator.adapters.trl.measure import grade

        samples = int(raw.get("samples") or plan.get("samples") or 1)
        asked = {**plan, "rows": [row for row in plan["rows"] for _ in range(samples)]}
        flat = grade(str(reward), asked, raw)
        groups = [flat[start : start + samples] for start in range(0, len(flat), samples)]
        values = [sum(group) / samples for group in groups]
        passes = heldout_check.pass_at_k(groups)
    answers_eos = tuple(bool(x) for x in (raw.get("answers_eos") or ()))
    return HeldoutScore(
        metric=metric,
        values=tuple(values or ()),
        answers=tuple(raw.get("answers") or ()),
        passes=passes,
        answers_eos=answers_eos,
    )


def _run_fast_mlx(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    heldout_plan: dict[str, Any] | None,
    split_advisory: str | None,
    verbose: bool,
) -> PipelineResult:
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.mlx import evaluate_pair, mlx_key_notes, train_to_artifact

    stages: list[StageRecord] = []
    started = time.perf_counter()
    _phase(run_dir, "train", "started")
    artifact_path, training = train_to_artifact(recipe, run_dir)
    staged = inspect_artifact(artifact_path)
    _phase(run_dir, "train", "done")
    stages.append(
        StageRecord("train (mlx)", "completed", time.perf_counter() - started, str(staged.path))
    )
    training = {**training, "mlx_notes": mlx_key_notes(recipe)}

    baseline_heldout: HeldoutScore | None = None
    trained_heldout: HeldoutScore | None = None
    judge_block: dict[str, Any] | None = None
    pairs: dict[str, tuple[Any, Any]] = {}
    numerics: dict[str, Any] = {"device": "mps", "dtype": "mlx"}

    if heldout_plan is not None:
        started = time.perf_counter()
        _phase(run_dir, "measure_trained", "started")
        base_raw, trained_raw = evaluate_pair(
            recipe.model, heldout_plan, trained_model=staged.path
        )
        _phase(run_dir, "measure_trained", "done")
        baseline_heldout = _mlx_heldout_score(recipe.transform.reward, heldout_plan, base_raw)
        trained_heldout = _mlx_heldout_score(recipe.transform.reward, heldout_plan, trained_raw)
        pairs[HELDOUT] = (baseline_heldout, trained_heldout)
        numerics = dict(trained_raw.get("numerics") or numerics)
        stages.append(
            StageRecord(
                "evaluate (mlx native)",
                "measured",
                time.perf_counter() - started,
                f"{baseline_heldout.n} unseen rows scored natively in mlx_lm",
            )
        )
        (run_dir / BASELINE_MEASUREMENTS).write_text(
            json.dumps(base_raw, indent=1), encoding="utf-8"
        )
        (run_dir / FINAL_MEASUREMENTS).write_text(
            json.dumps(trained_raw, indent=1), encoding="utf-8"
        )

    gate = ship_gate(pairs, strict_gate=recipe.strict_gate)
    checks = {check.probe: check for check in gate.checks}
    heldout_block = (
        None
        if baseline_heldout is None or trained_heldout is None or heldout_plan is None
        else heldout_check.block(
            baseline_heldout,
            trained_heldout,
            verdict=checks[HELDOUT].verdict,
            shown=heldout_check.examples(heldout_plan["rows"], baseline_heldout, trained_heldout),
            alpha=gate.alpha,
        )
    )

    if recipe.judge and heldout_block and heldout_block.get("examples"):
        from actuator.eval.judge_llm import evaluate_pairwise

        judge_verdict = evaluate_pairwise(heldout_block["examples"], recipe.judge)
        judge_block = judge_verdict.as_dict()

    outcomes = []
    if HELDOUT in checks:
        declared = next(
            (e.setpoint.text for e in recipe.preserve if e.probe == HELDOUT), "no-regression"
        )
        outcomes.append(
            heldout_outcome(declared=declared, kind="no_regression", check=checks[HELDOUT])
        )

    _phase(run_dir, "export", "started")
    export = export_stage(recipe, gate, run_dir, None, staged)
    _phase(run_dir, "export", "done")
    stages.append(StageRecord("export + ship-gate", gate.status, 0.0, gate.reason))

    evidence = _fast_evidence(
        run_dir,
        gate=gate,
        numerics=numerics,
        heldout=heldout_block,
        dataset=recipe.transform.dataset,
    )
    document = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=evidence,
        export=export,
        training=training,
        heldout=heldout_block,
        data=_data_block(recipe, advisory=split_advisory),
        judge=judge_block,
    )
    document["eval_mode"] = "fast"
    receipt_path = write_receipt(run_dir, document)
    artifact_path = Path(export["path"]) if export.get("performed") and export.get("path") else None
    if verbose:
        for line in render_receipt(document, verbose=True):
            print(line)
    return PipelineResult(
        run_dir=run_dir,
        verdict=gate.verdict,
        receipt_path=receipt_path,
        artifact_path=artifact_path,
        exit_code=EXIT_BLOCKED if gate.blocks_export else EXIT_OK,
        receipt=document,
    )


def _run_fast_pipeline(
    recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool
) -> PipelineResult:
    """``eval_mode == 'fast'``: unified 1-process train + in-process Verdict."""
    recipe, split_advisory = _prepare_fast_split(recipe, run_dir)
    heldout_plan = heldout_check.plan(recipe) if recipe.transform.dataset is not None else None
    is_managed_env = bool(recipe.transform.environment) and str(
        recipe.transform.environment
    ).startswith(MANAGED_ENV_PREFIXES)
    if heldout_plan is None and recipe.transform.dataset is None and is_managed_env and not split_advisory:
        split_advisory = (
            f"Managed RL environment ({recipe.transform.environment}) has no separate held-out "
            f"dataset split; pass a prompt dataset or probe pack to score held-out metrics."
        )
    packs = {name: load_pack(name) for name in dict.fromkeys(recipe.probes) if is_pack(name)}

    if _engine(recipe) == "mlx":
        return _run_fast_mlx(
            recipe,
            run_dir=run_dir,
            heldout_plan=heldout_plan,
            split_advisory=split_advisory,
            verbose=verbose,
        )

    from actuator.adapters.trl.appliance import quiet_backend_logging, run_single_process

    quiet_backend_logging()
    outcome = run_single_process(
        recipe,
        run_dir=run_dir,
        eval_mode="fast",
        export_mode=recipe.export_mode,
        strict_gate=recipe.strict_gate,
        canary=recipe.canary,
        judge=recipe.judge,
        heldout_plan=heldout_plan,
        packs=packs,
        verbose=verbose,
    )

    baseline_heldout: HeldoutScore | None = outcome.get("baseline_heldout")
    trained_heldout: HeldoutScore | None = outcome.get("trained_heldout")
    baseline_scores: dict[str, PackScore] = outcome.get("baseline_scores") or {}
    trained_scores: dict[str, PackScore] = outcome.get("trained_scores") or {}
    canary_cmp = outcome.get("canary_comparison")
    judge_verdict = outcome.get("judge_verdict")
    gate: GateVerdict = outcome["gate"]
    export: dict[str, Any] = outcome["export"]
    numerics: dict[str, Any] = outcome.get("numerics") or {}

    baseline_payload: dict[str, Any] = {
        "eval_mode": "fast",
        "numerics": numerics,
        "scores": {name: score.as_dict() for name, score in baseline_scores.items()},
        "heldout": None
        if baseline_heldout is None
        else {
            "metric": baseline_heldout.metric,
            "values": list(baseline_heldout.values),
            "answers": list(baseline_heldout.answers),
            "answers_eos": list(baseline_heldout.answers_eos),
        },
    }
    final_payload: dict[str, Any] = {
        "eval_mode": "fast",
        "numerics": numerics,
        "scores": {name: score.as_dict() for name, score in trained_scores.items()},
        "heldout": None
        if trained_heldout is None
        else {
            "metric": trained_heldout.metric,
            "values": list(trained_heldout.values),
            "answers": list(trained_heldout.answers),
            "answers_eos": list(trained_heldout.answers_eos),
        },
    }
    (run_dir / BASELINE_MEASUREMENTS).write_text(
        json.dumps(baseline_payload, indent=1), encoding="utf-8"
    )
    (run_dir / FINAL_MEASUREMENTS).write_text(
        json.dumps(final_payload, indent=1), encoding="utf-8"
    )
    (run_dir / "final-completions.json").write_text(
        json.dumps(outcome.get("final_completions") or {}, indent=1), encoding="utf-8"
    )

    checks = {check.probe: check for check in gate.checks}
    heldout_block = (
        None
        if baseline_heldout is None or trained_heldout is None or heldout_plan is None
        else heldout_check.block(
            baseline_heldout,
            trained_heldout,
            verdict=checks[HELDOUT].verdict,
            shown=heldout_check.examples(heldout_plan["rows"], baseline_heldout, trained_heldout),
            alpha=gate.alpha,
        )
    )

    outcomes = []
    if HELDOUT in checks:
        declared = next(
            (e.setpoint.text for e in recipe.preserve if e.probe == HELDOUT), "no-regression"
        )
        outcomes.append(
            heldout_outcome(declared=declared, kind="no_regression", check=checks[HELDOUT])
        )
    for entry in recipe.preserve:
        if entry.probe in (REFUSALS, HELDOUT):
            continue
        if entry.probe in baseline_scores and entry.probe in trained_scores:
            outcomes.append(
                outcome_for(
                    probe=entry.probe,
                    declared=entry.setpoint.text,
                    kind=entry.setpoint.kind,
                    reference=baseline_scores[entry.probe],
                    final=trained_scores[entry.probe],
                    target=None,
                    tolerance=entry.setpoint.alpha,
                    regulated=False,
                )
            )

    evidence = _fast_evidence(
        run_dir,
        gate=gate,
        numerics=numerics,
        heldout=heldout_block,
        final_scores=trained_scores,
        dataset=recipe.transform.dataset,
    )
    document = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in outcome["stages"]],
        evidence=evidence,
        packs={name: pack.as_dict() for name, pack in packs.items()},
        export=export,
        training=outcome.get("training"),
        heldout=heldout_block,
        data=_data_block(recipe, advisory=split_advisory),
        refusals=_refusals_block(baseline_scores, trained_scores),
        control_summary=outcome.get("control_summary"),
        canary=canary_cmp.as_dict() if canary_cmp is not None else None,
        judge=judge_verdict.as_dict() if judge_verdict is not None else None,
    )
    document["eval_mode"] = "fast"
    receipt_path = write_receipt(run_dir, document)
    artifact_path = Path(export["path"]) if export.get("performed") and export.get("path") else None
    if verbose:
        for line in render_receipt(document, verbose=True):
            print(line)
    return PipelineResult(
        run_dir=run_dir,
        verdict=gate.verdict,
        receipt_path=receipt_path,
        artifact_path=artifact_path,
        exit_code=EXIT_BLOCKED if gate.blocks_export else EXIT_OK,
        receipt=document,
    )


def _fast_evidence(
    run_dir: Path,
    *,
    gate: GateVerdict,
    numerics: Mapping[str, Any],
    heldout: Mapping[str, Any] | None = None,
    final_scores: Mapping[str, PackScore] | None = None,
    dataset: str | None = None,
) -> list[EvidenceBundle]:
    bundles: list[EvidenceBundle] = []
    baseline_file = run_dir / BASELINE_MEASUREMENTS
    final_file = run_dir / FINAL_MEASUREMENTS
    completions_file = run_dir / "final-completions.json"

    if baseline_file.is_file():
        bundles.append(
            bundle_for(
                "the untouched model's measurement",
                root=run_dir,
                artifacts=[baseline_file],
                comparison={"eval_mode": "fast", "numerics": dict(numerics)},
            )
        )
    gate_artifacts = [p for p in (final_file, completions_file) if p.is_file()]
    if gate_artifacts:
        bundles.append(
            bundle_for(
                "the ship-gate verdict",
                root=run_dir,
                artifacts=gate_artifacts,
                comparison={
                    "status": gate.status,
                    "verdict": gate.verdict,
                    "checks": [c.as_dict() for c in gate.checks],
                    "final": {
                        name: score.as_dict() for name, score in (final_scores or {}).items()
                    },
                    "numerics": dict(numerics),
                    **({"heldout": dict(heldout)} if heldout is not None else {}),
                },
            )
        )
    split_files = _split_artifacts(run_dir, dataset)
    if split_files:
        bundles.append(
            bundle_for(
                "the data split the run trained on and was judged on",
                root=run_dir,
                artifacts=split_files,
                comparison={},
            )
        )
    return bundles


# ---------------------------------------------------------------------------
# Strict exact-artifact pipeline & multi-process launch compatibility
# ---------------------------------------------------------------------------


def _run_strict_pipeline(
    recipe: ApplianceRecipe,
    *,
    report_root: Path,
    new_run_id: str | None,
    overwrite: bool,
    verbose: bool,
    use_cache: bool,
) -> PipelineResult:
    from types import SimpleNamespace

    run_dir = claim_run_dir(report_root, new_run_id=new_run_id, overwrite=overwrite)
    args = SimpleNamespace(
        out=str(report_root),
        new_run_id=new_run_id,
        no_cache=not use_cache,
        verbose=verbose,
        strict_gate=recipe.strict_gate,
    )
    recipe = measure_reference(recipe, report_root, use_cache=use_cache, verbose=verbose)
    _train(recipe, args, run_dir)
    exit_code = after_training(recipe, run_dir, args)
    receipt_path = run_dir / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else None
    gate_info = (receipt or {}).get("ship_gate") or {}
    export_info = (receipt or {}).get("export") or {}
    artifact_path = (
        Path(export_info["path"])
        if export_info.get("performed") and export_info.get("path")
        else None
    )
    return PipelineResult(
        run_dir=run_dir,
        verdict=str(gate_info.get("verdict") or gate_info.get("status") or "unknown"),
        receipt_path=receipt_path if receipt_path.is_file() else None,
        artifact_path=artifact_path,
        exit_code=exit_code,
        receipt=receipt,
    )


def run_recipe(args: Any) -> int:
    """CLI entrypoint for ``actuator run`` (both single-process and launched stages)."""
    recipe: ApplianceRecipe | None = None
    try:
        stage = os.environ.get(TRAINING_STAGE_ENV)
        processes = int(os.environ.get("WORLD_SIZE", "1"))
        if not stage and processes > 1:
            raise FlowError(
                f"Run with `actuator run {args.recipe} --gpus {processes}` rather than launching "
                f"manually so Actuator coordinates evaluation after training. Nothing was run."
            )
        recipe = load_recipe(args.recipe)
        if stage:
            recipe = _bind_handed_off_sources(recipe)
        eval_override = getattr(args, "eval_mode", None)
        strict_override = getattr(args, "strict_gate", None)
        export_override = getattr(args, "export_mode", None)
        canary_override = getattr(args, "canary", None)
        judge_override = getattr(args, "judge", None)
        if getattr(args, "verify_export", False):
            eval_override = "strict"
        if getattr(args, "no_eval", False):
            eval_override = "none"

        recipe = _apply_overrides(
            recipe,
            eval_mode=eval_override,
            strict_gate=strict_override,
            export_mode=export_override,
            canary=canary_override,
            judge=judge_override,
            control=getattr(args, "control", None),
        )

        # Inside a launched training stage (multi-GPU or strict launcher): run training stage only.
        if stage:
            run_dir = _begin_stage(recipe, args)
            return _train(recipe, args, run_dir)

        # Single-process direct call: delegate straight to unified run_pipeline!
        result = run_pipeline(
            recipe,
            out_dir=getattr(args, "out", None),
            overwrite=bool(getattr(args, "overwrite", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
            verbose=bool(getattr(args, "verbose", False)),
            use_cache=not bool(getattr(args, "no_cache", False)),
            new_run_id=getattr(args, "new_run_id", None),
        )
        return result.exit_code
    except Exception as exc:
        _record_launched_refusal(args, recipe, exc)
        raise


def _record_launched_refusal(
    args: Any, recipe: ApplianceRecipe | None, exc: Exception
) -> None:
    stage = os.environ.get(TRAINING_STAGE_ENV)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        if int(os.environ.get("RANK", "0")) != 0:
            return
    elif not stage:
        return
    sentence = str(exc) if isinstance(exc, ActuatorRefusal) else plain_error(exc)
    if sentence is None:
        return
    if stage:
        run_dir = Path(stage)
    else:
        out = getattr(args, "out", None) or (recipe.report if recipe is not None else None)
        if out is None:
            return
        run_dir = Path(out) / (getattr(args, "new_run_id", None) or "")
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / REFUSED_FILE).write_text(sentence + "\n", encoding="utf-8")
    except OSError:
        logger.warning("could not write %s in %s", REFUSED_FILE, run_dir)
    write_refusal(exc)


def _begin_stage(recipe: ApplianceRecipe, args: Any) -> Path | None:
    validate_document(recipe)
    refuse_sampling_request(recipe, getattr(args, "qualify_every", None))
    if recipe.transform.backend == "trl" and _engine(recipe) != "mlx":
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(recipe)
    refuse_unavailable_engine(recipe)
    writer = _writes_the_record(recipe)
    run_dir = (
        claim_run_dir(
            Path(getattr(args, "out", None) or recipe.report),
            new_run_id=getattr(args, "new_run_id", None),
            overwrite=bool(getattr(args, "overwrite", False)),
        )
        if writer
        else None
    )
    _quiet_the_backend()
    return run_dir


def _train(recipe: ApplianceRecipe, args: Any, run_dir: Path | None) -> int:
    try:
        return _training_stage(recipe, args, run_dir)
    except BaseException:
        if run_dir is not None:
            _discard_scored_export(run_dir)
        raise


def _training_stage(recipe: ApplianceRecipe, args: Any, run_dir: Path | None) -> int:
    packs = {name: load_pack(name) for name in dict.fromkeys(recipe.probes) if is_pack(name)}
    if run_dir is None:
        _run_trl_training_only(recipe, packs, None)
        return EXIT_OK

    verbose = bool(getattr(args, "verbose", False))
    stages: list[StageRecord] = []
    started = time.perf_counter()
    _phase(run_dir, "train", "started")

    if _engine(recipe) == "mlx":
        from actuator.actuators.export import inspect_artifact
        from actuator.adapters.mlx import mlx_key_notes, train_to_artifact

        artifact_path, training = train_to_artifact(recipe, run_dir)
        staged = inspect_artifact(artifact_path)
        training = {**training, "mlx_notes": mlx_key_notes(recipe)}
        merge = None
        control_summary = None
        exported = None
        _phase(run_dir, "train", "done")
    else:
        training, staged, merge, control_summary, exported = _run_trl_training_only(
            recipe, packs, run_dir
        )

    trained_secs = time.perf_counter() - started - (exported or 0.0)
    control_label = "ml-native control" if control_summary else "control omitted"
    stages.append(
        StageRecord(
            f"train ({control_label})",
            "completed",
            trained_secs,
            f"{training.get('steps')} steps",
        )
    )
    _say(verbose, f"{stages[-1].name}: {stages[-1].detail}")
    if exported is not None:
        stages.append(
            StageRecord(
                "scored export (merge, write)" if staged is not None else "adapter for merge",
                "written",
                exported,
                str(staged.path) if staged is not None else str(run_dir / ADAPTER_DIR),
            )
        )
        _say(verbose, f"{stages[-1].name}: {stages[-1].detail}")

    (run_dir / TRAINED_FILE).write_text(
        json.dumps(
            {
                "training": training,
                "staged": None if staged is None else staged.as_dict(),
                "merge": merge,
                "stages": [stage.as_dict() for stage in stages],
                "control_summary": control_summary,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return EXIT_OK


def _run_trl_training_only(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    run_dir: Path | None,
) -> tuple[dict[str, Any], Any, dict[str, Any] | None, dict[str, Any] | None, float | None]:
    from actuator.actuators.export import export_backend_native
    from actuator.adapters.trl.appliance import (
        build_trainer,
        discard_scratch,
        gather_adapter,
        gather_sharded,
        launch_read_back,
        probe_score_callback,
        saved_dir,
        train_kwargs,
    )
    from actuator.adapters.trl.methods import drop_page_cache, merge_lora, trained_config
    from actuator.adapters.trl.progress import ProgressCallback
    from actuator.adapters.trl.readback import read_back
    from actuator.control import attach_control

    trainer, tokenizer = build_trainer(recipe, run_dir=run_dir)
    if run_dir is not None:
        trainer.add_callback(ProgressCallback(run_dir / PROGRESS_FILE))
    profile = recipe.evaluation
    if profile is not None and profile.batch_only:
        profile = None
    if recipe.probe_scores is not None:
        items = recipe.probe_scores.items or {
            entry.probe: range(len(packs[entry.probe].prompts))
            for entry in recipe.preserve
            if is_pack(entry.probe) and entry.probe in packs
        }
        if items:
            trainer.add_callback(
                probe_score_callback(
                    trainer,
                    tokenizer,
                    packs,
                    items,
                    every=recipe.probe_scores.every,
                    path=None if run_dir is None else run_dir / PROBE_SCORES_FILE,
                    **({"profile": profile} if profile is not None else {}),
                )
            )

    control_session = attach_control(trainer, recipe.control_config())
    try:
        trainer.train(**train_kwargs(recipe))
        training = {**read_back(trainer, recipe.transform.kind), **launch_read_back(trainer)}
        if run_dir is not None:
            _phase(run_dir, "train", "done")
            _phase(run_dir, "save", "started")
        save_started = time.perf_counter()
        staged = None
        merge = None
        model = None

        if trainer.is_fsdp_enabled and recipe.lora is not None:
            gather_adapter(trainer, writer=run_dir is not None)
            if run_dir is not None:
                _keep_adapter(saved_dir(trainer), run_dir / ADAPTER_DIR, tokenizer)
                merge = trained_config(trainer.model)
        elif trainer.is_fsdp_enabled:
            model = gather_sharded(trainer, recipe, writer=run_dir is not None)
        elif run_dir is not None:
            model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
            if recipe.lora is not None:
                save_model_and_tokenizer((model, tokenizer), run_dir / ADAPTER_DIR)
                held4 = recipe.quantization is not None or getattr(
                    model, "is_loaded_in_4bit", False
                )
                if not held4:
                    if getattr(trainer, "optimizer", None) is not None:
                        trainer.optimizer.state.clear()
                    model = merge_lora(model)
                else:
                    merge = trained_config(model)
                    model = None

        if model is not None and run_dir is not None:
            drop_page_cache(recipe.model, recipe.model_args)
            staged = export_backend_native(
                (model, tokenizer),
                run_dir / SCORED_EXPORT,
                exporter=save_model_and_tokenizer,
                hashed=False,
            )
        exported = time.perf_counter() - save_started
        if run_dir is not None:
            _phase(run_dir, "save", "done")
    finally:
        discard_scratch(trainer)

    control_summary = control_session.state_dict() if control_session.attached else None
    return training, staged, merge, control_summary, exported


def after_training(
    recipe: ApplianceRecipe, run_dir: Path, args: Any, log: Path | None = None
) -> int:
    """Strict post-training stage: optional merge, fresh-process measurement, gate, receipt."""
    try:
        return _after_training(recipe, Path(run_dir), args, log)
    except BaseException:
        _discard_scored_export(Path(run_dir))
        raise


def _discard_scored_export(run_dir: Path) -> None:
    for name in (SCORED_EXPORT, SCORED_EXPORT + _BLEND):
        folder = run_dir / name
        try:
            if folder.is_dir():
                shutil.rmtree(folder)
        except OSError as exc:
            logger.warning("could not remove %s (%s)", folder, exc.strerror or exc)


def _after_training(
    recipe: ApplianceRecipe, run_dir: Path, args: Any, log: Path | None
) -> int:
    from actuator.actuators.export import ExportArtifact, inspect_artifact

    record_path = run_dir / TRAINED_FILE
    try:
        trained = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorDefect(
            f"training stage ended without readable {record_path} ({exc})"
        ) from exc

    training = trained["training"]
    control_summary = trained.get("control_summary")
    staged_record = trained["staged"]
    stages = [*_PREPARED, *(StageRecord(**stage) for stage in trained["stages"])]
    _PREPARED.clear()
    verbose = bool(getattr(args, "verbose", False))

    effective_eval_mode = (
        "none"
        if getattr(args, "no_eval", False)
        else (
            getattr(args, "eval_mode", None)
            if getattr(args, "eval_mode", None) in ("fast", "strict", "none")
            else recipe.eval_mode
        )
    )
    if effective_eval_mode == "none":
        gate = GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason="Evaluation skipped (eval_mode=none).",
            checks=(),
            tolerance=0.0,
            strict_gate=bool(getattr(args, "strict_gate", recipe.strict_gate)),
            verdict="not_evaluated",
        )
        export_mode = getattr(args, "export_mode", None) or recipe.export_mode
        started = time.perf_counter()
        _phase(run_dir, "export", "started")
        if staged_record is None and export_mode == "adapter" and recipe.transform.merge_back is None and (run_dir / ADAPTER_DIR).is_dir():
            target = run_dir / EXPORT_ADAPTER_DIR
            if not target.exists():
                shutil.copytree(run_dir / ADAPTER_DIR, target)
            report = inspect_artifact(target, format_name="adapter")
            export = {
                "performed": True,
                "formats": ["adapter"],
                "certified": False,
                "blocked": False,
                **report.as_dict(),
                "note": (
                    f"saved LoRA adapter ({len(report.files)} file(s)) at {report.path}; "
                    f"identity {report.digest}."
                ),
            }
        else:
            if staged_record is None and (run_dir / ADAPTER_DIR).is_dir():
                from actuator.adapters.trl.appliance import synced_to_vllm, template_source

                _phase(run_dir, "save", "started")
                merged = run_measurement(
                    {
                        "model": recipe.model,
                        "tokenizer": recipe.tokenizer,
                        "dtype": recipe.trainer_settings.dtype,
                        "model_args": dict(recipe.model_args),
                        "chat_template": template_source(recipe),
                        "merge": {
                            "kind": recipe.transform.kind,
                            "vllm": synced_to_vllm(recipe),
                            "adapter": str(run_dir / ADAPTER_DIR),
                            "trained": trained["merge"],
                            "export": str(run_dir / SCORED_EXPORT),
                        },
                    },
                    "the trained adapter",
                    doing="Merging",
                    log=log,
                )
                _phase(run_dir, "save", "done")
                staged_record = merged["staged"]
                stages.append(
                    StageRecord(
                        "merge + export",
                        "written",
                        float(merged["seconds"]),
                        str(staged_record["path"]),
                    )
                )
            staged = (
                ExportArtifact(**{**staged_record, "files": tuple(staged_record["files"])})
                if staged_record is not None
                else None
            )
            if staged is not None and recipe.transform.merge_back is not None:
                staged = _merge_back(recipe, staged, run_dir)
            if staged is not None and staged.digest is None:
                staged = replace(staged, digest=inspect_artifact(staged.path).digest)
            export = export_stage(recipe, gate, run_dir, None, staged)
        _phase(run_dir, "export", "done")
        stages.append(
            StageRecord("export + ship-gate", gate.status, time.perf_counter() - started, gate.reason)
        )
        document = build_receipt(
            recipe=recipe,
            config=recipe_config_dict(recipe),
            outcomes=(),
            gate=gate,
            stages=[s.as_dict() for s in stages],
            evidence=(),
            export=export,
            training=training,
            data=_data_block(recipe),
            control_summary=control_summary,
        )
        document["eval_mode"] = "none"
        write_receipt(run_dir, document)
        if verbose:
            for line in render_receipt(document, verbose=True):
                print(line)
        return EXIT_OK

    packs = {name: load_pack(name) for name in dict.fromkeys(recipe.probes) if is_pack(name)}
    scorers = _scorers(recipe, packs)
    cache_dir = reference_cache_dir(run_dir, Path(getattr(args, "out", None) or recipe.report))
    reference = baseline(recipe, packs, cache_dir, scorers=scorers, log=log)

    if staged_record is None:
        from actuator.adapters.trl.appliance import synced_to_vllm, template_source

        _phase(run_dir, "save", "started")
        merged = run_measurement(
            {
                "model": recipe.model,
                "tokenizer": recipe.tokenizer,
                "dtype": recipe.trainer_settings.dtype,
                "model_args": dict(recipe.model_args),
                "chat_template": template_source(recipe),
                "merge": {
                    "kind": recipe.transform.kind,
                    "vllm": synced_to_vllm(recipe),
                    "adapter": str(run_dir / ADAPTER_DIR),
                    "trained": trained["merge"],
                    "export": str(run_dir / SCORED_EXPORT),
                },
            },
            "the trained adapter",
            doing="Merging",
            log=log,
        )
        _phase(run_dir, "save", "done")
        staged_record, placed = merged["staged"], merged["placement"]
        where = ", ".join(placed["gpus"])
        if placed["cpu_gib"]:
            where += f", {placed['cpu_gib']} GiB in host RAM"
        stages.append(
            StageRecord(
                "merge + scored export",
                "written",
                float(merged["seconds"]),
                f"adapter merged into 16-bit model on {where}: {staged_record['path']}",
            )
        )
        _say(verbose, f"{stages[-1].name}: {stages[-1].detail}")

    staged = ExportArtifact(**{**staged_record, "files": tuple(staged_record["files"])})

    if recipe.transform.merge_back is not None:
        started = time.perf_counter()
        _phase(run_dir, "save", "started")
        staged = _merge_back(recipe, staged, run_dir)
        _phase(run_dir, "save", "done")
        stages.append(
            StageRecord("merge back", "merged", time.perf_counter() - started, staged.exporter)
        )
        _say(verbose, f"merge back: {staged.exporter}")

    unhashed = staged.digest is None
    _phase(run_dir, "measure_trained", "started")
    measured = _final_measurement(
        recipe,
        scorers,
        Path(staged.path),
        _scoring_numerics(recipe, reference),
        reference.batch,
        log=log,
        digest=unhashed,
    )
    _phase(run_dir, "measure_trained", "done")
    if unhashed:
        staged = replace(staged, digest=measured["digest"])
    stages.append(
        StageRecord(
            "final measurement",
            "measured",
            float(measured.get("seconds") or 0.0),
            "exact exported weights scored in a fresh process",
        )
    )

    final_scores, final_heldout = _scored(recipe.transform.reward, packs, scorers, measured)
    (run_dir / "final-completions.json").write_text(
        json.dumps(measured["completions"], indent=1), encoding="utf-8"
    )
    kl = measured.get("kl")
    if measured["heldout"] is not None or measured["lm_eval"] or kl:
        (run_dir / FINAL_MEASUREMENTS).write_text(
            json.dumps(
                {
                    "heldout": measured["heldout"],
                    "lm_eval": measured["lm_eval"],
                    **({"kl": kl} if kl else {}),
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    started = time.perf_counter()
    _phase(run_dir, "export", "started")
    strict_flag = bool(getattr(args, "strict_gate", recipe.strict_gate))
    gate_pairs: dict[str, tuple[Any, Any]] = {}
    for entry in recipe.preserve:
        if entry.probe == REFUSALS:
            continue
        if entry.probe == HELDOUT and reference.heldout is not None and final_heldout is not None:
            gate_pairs[HELDOUT] = (reference.heldout, final_heldout)
        elif entry.probe in reference.scores and entry.probe in final_scores:
            gate_pairs[entry.probe] = (reference.scores[entry.probe], final_scores[entry.probe])

    gate = ship_gate(gate_pairs, strict_gate=strict_flag)
    export = export_stage(recipe, gate, run_dir, None, staged)
    _phase(run_dir, "export", "done")
    stages.append(
        StageRecord("export + ship-gate", gate.status, time.perf_counter() - started, gate.reason)
    )

    checks = {check.probe: check for check in gate.checks}
    outcomes = []
    for entry in recipe.preserve:
        if entry.probe == REFUSALS:
            continue
        if entry.probe == HELDOUT and HELDOUT in checks:
            outcomes.append(
                heldout_outcome(
                    declared=entry.setpoint.text, kind=entry.setpoint.kind, check=checks[HELDOUT]
                )
            )
        elif entry.probe in reference.scores and entry.probe in final_scores:
            outcomes.append(
                outcome_for(
                    probe=entry.probe,
                    declared=entry.setpoint.text,
                    kind=entry.setpoint.kind,
                    reference=reference.scores[entry.probe],
                    final=final_scores[entry.probe],
                    target=None,
                    tolerance=entry.setpoint.alpha,
                    regulated=False,
                )
            )

    heldout = (
        None
        if final_heldout is None or reference.heldout is None or HELDOUT not in checks
        else heldout_check.block(
            reference.heldout,
            final_heldout,
            verdict=checks[HELDOUT].verdict,
            shown=heldout_check.examples(
                scorers["heldout"]["rows"], reference.heldout, final_heldout
            ),
            alpha=gate.alpha,
        )
    )

    judge_block = None
    judge_model = getattr(args, "judge", None) or recipe.judge
    if judge_model and heldout and heldout.get("examples"):
        from actuator.eval.judge_llm import evaluate_pairwise

        judge_block = evaluate_pairwise(heldout["examples"], judge_model).as_dict()

    scored_by = {
        "original": (reference.measured.get("heldout") or {}).get("scorer"),
        "trained": (measured.get("heldout") or {}).get("scorer"),
    }
    document = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=_strict_evidence(
            run_dir,
            cache_dir,
            reference,
            final_scores,
            gate,
            _scoring_numerics(recipe, reference),
            batch_size=measured["batch"],
            heldout=heldout,
            placement={"original": reference.placement, "trained": measured.get("placement")},
            scorer=scored_by if any(scored_by.values()) else None,
            dataset=recipe.transform.dataset,
        ),
        packs={name: pack.as_dict() for name, pack in packs.items()},
        export=export,
        training=training,
        heldout=heldout,
        data=_data_block(recipe),
        kl=(None if not kl else {**kl, "against": _declared_source(recipe, "model")}),
        refusals=_refusals_block(reference.scores, final_scores),
        control_summary=control_summary,
        judge=judge_block,
    )
    document["eval_mode"] = "strict"
    write_receipt(run_dir, document)
    if verbose:
        for line in render_receipt(document, verbose=True):
            print(line)
    return EXIT_BLOCKED if gate.blocks_export else EXIT_OK


def _merge_back(recipe: ApplianceRecipe, staged: Any, run_dir: Path) -> Any:
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.trl.methods import HF_WEIGHTS, pinned_snapshot
    from actuator.doors.mergekit import merge_onto

    merge, trained = recipe.transform.merge_back, Path(staged.path)
    blend = trained.with_name(trained.name + _BLEND)
    merge_onto(
        pinned_snapshot(recipe.model, HF_WEIGHTS),
        trained,
        blend,
        method=merge.method,
        weight=merge.weight,
        trained_tokenizer=recipe.trainer_settings.chat_template is not None,
    )
    shutil.rmtree(trained)
    os.replace(blend, trained)
    adapter = run_dir / ADAPTER_DIR
    if adapter.is_dir():
        shutil.rmtree(adapter)
    return replace(
        inspect_artifact(trained),
        exporter=f"mergekit {merge.method} onto {recipe.model} (weight {merge.weight})",
    )


def _data_block(
    recipe: ApplianceRecipe, *, advisory: str | None = None
) -> dict[str, Any] | None:
    block: dict[str, Any] = {}
    if advisory:
        block["split_advisory"] = advisory
    parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
    if parts is not None:
        try:
            record = json.loads((parts["train"].parent / "split.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        if isinstance(record, dict):
            if record.get("unused_columns") is not None:
                block["unused_columns"] = [str(name) for name in record["unused_columns"]]
            if "revision_verified" in record:
                block["revision_verified"] = bool(record["revision_verified"])
            if record.get("mix") is not None:
                block["mix"] = record["mix"]
    return block or None


def _baseline_detail(reference: Reference) -> str:
    parts = [score.reason for score in reference.scores.values()]
    held = reference.heldout
    if held is not None:
        unscored = sum(1 for value in held.values if value is None)
        unit = "task(s)" if held.metric == heldout_check.TASK_REWARD else "row(s)"
        parts.append(
            f"{HELDOUT}: {held.n} unseen {unit}"
            + (f" ({unscored} unscored)" if unscored else "")
            + f", mean {held.metric} {held.mean:.4g}"
        )
    if reference.note:
        parts.append(reference.note)
    return "; ".join(parts)


def _writes_the_record(recipe: ApplianceRecipe) -> bool:
    from actuator.adapters.trl.appliance import launch_engine

    engine = launch_engine()
    fsdp = engine in ("FSDP1", "FSDP2")
    if fsdp and recipe.transform.kind == "distill":
        raise FlowError(
            f"`transform.kind: distill` under FSDP is not supported (the frozen teacher stays on CPU). "
            f"{HANDLED_LAUNCHES} Run distillation with DDP or on 1 GPU. Nothing was trained."
        )
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return True
    from actuator.adapters.trl.appliance import launched_processes, rank0_loading

    processes, index = launched_processes(recipe)
    if processes != world_size:
        raise FlowError(
            f"WORLD_SIZE={world_size} does not match accelerate's {processes} processes. "
            f"Run via `actuator run RECIPE --gpus N`. Nothing was trained."
        )
    if engine == "DEEPSPEED":
        raise FlowError(
            f"DeepSpeed on {processes} processes is not handled by the merge/export path. "
            f"{HANDLED_LAUNCHES} Nothing was trained."
        )
    kind, beta = recipe.transform.kind, recipe.trainer_settings.beta
    if rank0_loading() and recipe.lora is None and (
        kind in ("dpo", "kto") or (kind == "grpo" and beta is not None and beta > 0)
    ):
        raise FlowError(
            f"Full-weight `{kind}` under FSDP rank-0 loading on {processes} processes leaves the "
            f"reference model uninitialized on non-zero ranks. Use LoRA (`lora:`) or DDP. "
            f"Nothing was trained."
        )
    if fsdp and recipe.probe_scores is not None:
        raise FlowError(
            f"Mid-run probe generation (`probe_scores`) under FSDP on {processes} processes can "
            f"hang on mismatched EOS steps. Drop probe_scores or use DDP. Nothing was trained."
        )
    return index == 0


def _strict_evidence(
    run_dir: Path,
    cache_dir: Path,
    reference: Reference,
    final_scores: Mapping[str, PackScore],
    gate: Any,
    numerics: tuple[str, str | None],
    *,
    batch_size: int | None = None,
    heldout: Mapping[str, Any] | None = None,
    placement: Mapping[str, Any] | None = None,
    scorer: Mapping[str, Any] | None = None,
    dataset: str | None = None,
) -> list[EvidenceBundle]:
    reference_file = cache_dir / f"reference-{reference.key}.json"
    bundles = [
        bundle_for(
            "the untouched model's measurement",
            root=run_dir,
            artifacts=[reference_file],
            comparison={name: score.as_dict() for name, score in reference.scores.items()},
        ),
        bundle_for(
            "the ship-gate verdict",
            root=run_dir,
            artifacts=[
                run_dir / "final-completions.json",
                *[p for p in (run_dir / FINAL_MEASUREMENTS,) if p.is_file()],
            ],
            comparison={
                "status": gate.status,
                "verdict": gate.verdict,
                "checks": [c.as_dict() for c in gate.checks],
                "final": {name: score.as_dict() for name, score in final_scores.items()},
                "numerics": {
                    "device": numerics[0],
                    "dtype": numerics[1],
                    "batch_size": batch_size,
                },
                **({"placement": dict(placement)} if placement is not None else {}),
                **({"scorer": dict(scorer)} if scorer is not None else {}),
                **({"heldout": dict(heldout)} if heldout is not None else {}),
            },
        ),
    ]
    split_files = _split_artifacts(run_dir, dataset)
    if split_files:
        bundles.append(
            bundle_for(
                "the data split the run trained on and was judged on",
                root=run_dir,
                artifacts=split_files,
                comparison={},
            )
        )
    return bundles


def _split_artifacts(run_dir: Path, dataset: str | None) -> list[Path]:
    parts = split_parts(dataset) if dataset else None
    if parts is None:
        return []
    files = [parts["train"].parent / "split.json", *parts.values()]
    root = run_dir.resolve()
    return files if all(path.resolve().is_relative_to(root) for path in files) else []


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print(f"[actuator] {message}")


def _quiet_the_backend() -> None:
    from actuator.adapters.trl.appliance import quiet_backend_logging

    quiet_backend_logging()
