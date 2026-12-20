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
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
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
from actuator.audit.shipgate import (
    GateCheck,
    GateVerdict,
    evaluate_harness_ship_gate,
    ship_gate,
)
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
from actuator.eval.spec import (
    CANARY,
    HELDOUT,
    LM_EVAL,
    REFUSALS,
    canary_as_check,
    canary_unscored,
    eval_unscored,
    is_pack,
    lm_eval_task,
)
from actuator.probes import ProbePack, load_pack
from actuator.probes.pack import PackScore
from actuator.recipes.compat import compat_context_for
from actuator.recipes.schema import (
    MANAGED_ENV_PREFIXES,
    ApplianceRecipe,
    EvalMode,
    ExportMode,
    hub_source,
    load_recipe_or_pipeline,
    parse_recipe,
    recipe_config_dict,
    resolve_distill_teacher,
)
from actuator.recipes.stages import (
    TRAINING_RECIPE_KINDS,
    CompatReport,
    PipelineRecipe,
    StageArtifactRef,
    StepExecutionResult,
    StepSpec,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ADAPTER_DIR",
    "BASELINE_MEASUREMENTS",
    "DECODE_LENGTH",
    "ES_NUM_WORKERS_ENV",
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
    "checkpoint_problem",
    "claim_run_dir",
    "compat_context_for",
    "download",
    "download_phase",
    "early_stopped",
    "export_stage",
    "is_fsdp_checkpoint",
    "local_dataset_path",
    "looks_like_local_dataset_path",
    "mac_cannot",
    "materialize_shared_state_dict",
    "measure_reference",
    "random_state_ranks",
    "reference_cache_dir",
    "reference_was_cached",
    "refuse_before_spending",
    "refuse_incompatible",
    "refuse_unavailable_engine",
    "refuse_unresumable",
    "refuse_unscorable_rows",
    "run_measurement",
    "run_pipeline",
    "run_pipeline_recipe",
    "run_recipe",
    "safetensors_tensors",
    "save_model_and_tokenizer",
    "unmade_check",
    "validate_document",
    "whole_checkpoint",
    "write_run_refused",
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
ES_NUM_WORKERS_ENV = "ACTUATOR_ES_NUM_WORKERS"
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
    "rollouts.jsonl",  # an external agent's episodes (async_grpo.ROLLOUTS_FILE)
    "agent-address.txt",  # its proxy's address while it runs (cli.live.AGENT_ADDRESS_FILE)
    "bundle",
    "harness_patch",
)

_SFT_ROW_KINDS = frozenset({"sft", "distill", "self_distill"})
_PAIR_KINDS = frozenset({"dpo", "orpo", "simpo", "reward"})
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
_ADVISED: list[str | None] = []
"""Why the run makes no check where nothing asked for one (:func:`write_held_out`), kept for the
receipt this process writes."""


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
    compatibility: dict[str, Any] | None = None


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


def refuse_claimed(run_dir: Path, *, overwrite: bool = False) -> None:
    """Refuse *run_dir* where it holds a prior run's record and ``overwrite`` is off, as
    :func:`claim_run_dir` refuses it: asked before a run writes its split there."""
    existing = [name for name in RUN_ARTIFACTS if (Path(run_dir) / name).exists()]
    if existing and not overwrite:
        raise FlowError(
            f"{run_dir} already holds a prior run's record ({', '.join(existing)}). "
            f"Use --overwrite to replace it, --new-run-id <name> to branch into a "
            f"subdirectory, or --out <dir> to write elsewhere. Nothing was run."
        )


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
    (run_dir / REFUSED_FILE).unlink(missing_ok=True)
    _CLAIMED[:] = [run_dir]
    return run_dir


def write_run_refused(folder: Path | None, message: str) -> Path | None:
    """Record a plain-English refusal sentence in ``folder / REFUSED_FILE`` when *folder*
    already exists on disk and has no ``receipt.json``.

    Never creates *folder* (so a pre-training directory removed by ``_discard_untrained``
    stays deleted) and never overwrites a completed run that already wrote ``receipt.json``.
    """
    text = str(message or "").strip()
    if (
        not text
        or not isinstance(folder, Path)
        or not folder.is_dir()
        or (folder / "receipt.json").is_file()
    ):
        return None
    target = folder / REFUSED_FILE
    try:
        target.write_text(text + "\n", encoding="utf-8")
    except OSError:
        logger.warning("could not write %s in %s", REFUSED_FILE, folder)
        return None
    return target


def _phase(
    run_dir: Path | None, phase: str, state: str, counts: tuple[int, int] | None = None
) -> None:
    if run_dir is None:
        return
    done, total = counts or (None, None)
    row = {
        "phase": phase,
        "state": state,
        "at": datetime.now(UTC).isoformat(),
        "bytes_done": done,
        "bytes_total": total,
    }
    with (run_dir / PHASES_FILE).open("a", buffering=1, encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def reference_cache_dir(report_root: Path) -> Path:
    """Shared directory holding content-addressed reference measurements."""
    return Path(report_root)


baseline_cache_dir = reference_cache_dir


def looks_like_local_dataset_path(spec: str) -> bool:
    """Whether *spec* names a local file path rather than a Hugging Face Hub dataset ID."""
    return spec.endswith((*SUFFIXES, ".json")) or spec.startswith(("/", "./", "../", "~"))


EXAMPLE = "example:"
"""``example:<name>``: a dataset shipped with Actuator (``actuator/examples``), the sample
``actuator train example:tiny-sft`` and the app's Try the Sample train on."""
SELECT_BEST_ROWS = 10
"""The fewest rows a run splits development rows from for ``training.select_best``, as
``actuator train --early-stop`` requires (``recipes/train``)."""


def local_dataset_path(spec: str) -> Path | None:
    """Resolve *spec* to a local :class:`Path`, or ``None`` if it is a Hub dataset ID. An
    ``example:<name>`` (:data:`EXAMPLE`) is the file of that dataset shipped with Actuator, so a
    recipe that names one trains on the rows ``actuator train`` reads for it."""
    if spec.startswith(EXAMPLE):
        from importlib import resources

        shipped = resources.files("actuator.examples")
        name = spec.removeprefix(EXAMPLE)
        found = shipped / f"{name}.jsonl"
        if not found.is_file():
            names = sorted(
                part.name.removesuffix(".jsonl")
                for part in shipped.iterdir()
                if part.name.endswith(".jsonl")
            )
            raise FlowError(
                f"transform.dataset: {spec!r} names no dataset shipped with Actuator; shipped: "
                f"{', '.join(EXAMPLE + each for each in names)}. Nothing was run."
            )
        return Path(str(found))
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


def is_fsdp_checkpoint(checkpoint: Path) -> bool:
    """Whether *checkpoint* holds FSDP model weights: accelerate's ``pytorch_model_fsdp.bin``,
    per-rank ``pytorch_model_fsdp*_rank*.bin``, or a ``pytorch_model_fsdp*`` distributed
    checkpoint directory."""
    path = Path(checkpoint)
    try:
        if not path.is_dir():
            return False
        if (path / "pytorch_model_fsdp.bin").is_file():
            return True
        for child in path.iterdir():
            name = child.name
            if not name.startswith("pytorch_model_fsdp"):
                continue
            if child.is_dir():
                return True
            if (
                child.is_file()
                and "_rank" in name[len("pytorch_model_fsdp") :]
                and name.endswith(".bin")
            ):
                return True
    except OSError:
        return False
    return False


def whole_checkpoint(checkpoint: Path) -> bool:
    """Whether *checkpoint* can be resumed from: :func:`checkpoint_problem` finds nothing."""
    return checkpoint_problem(checkpoint) is None


_TORN = "is cut short or empty"
_ZIP_START, _ZIP_END, _ZIP_CENTRAL = b"PK\x03\x04", b"PK\x05\x06", b"PK\x01\x02"
_ZIP_LARGE_LOCATOR, _ZIP_LARGE_END = b"PK\x06\x07", b"PK\x06\x06"


def checkpoint_problem(checkpoint: Path) -> str | None:
    """What makes the ``checkpoint-<step>`` folder *checkpoint* unfit to resume from, naming the
    file (``"its optimizer.pt is cut short or empty"``), or ``None`` when it is whole.

    Only a file the resume reads is judged, and only a file that is there, by its own format's
    end, read from its first and last bytes (a checkpoint of many GiB is judged in milliseconds):
    a file a save left torn makes the resume fail, so the checkpoint before it is the one to
    resume from. A file the resume does without when it is absent is never asked for, so no
    checkpoint that resumes is turned away.

    ``trainer_state.json``, JSON holding a whole-number ``global_step``, is read by every resume
    (transformers 5.17.0 ``trainer.py:1509``, ``:1639``; the Mac engine's,
    ``adapters/mlx._resolve_resume``). A Mac engine checkpoint (``engine: mlx``) is then its
    adapter file, a safetensors file holding at least one tensor, and ``adapter_config.json``, as
    that resume refuses them otherwise; its optimizer state it reads only when whole, so a torn
    one is no reason to skip it. Every other checkpoint is transformers' (TRL's trainers, with
    PEFT 0.22.0 and accelerate 1.16.0 under FSDP2), read as its ``Trainer`` reads one:
    ``config.json`` where there is one; the model's weights (:func:`_weights_problem`); the
    optimizer and ``scheduler.pt`` only where both are there (``_load_optimizer_and_scheduler``);
    ``scaler.pt`` where it is there; and the random state (:func:`_random_states`).
    ``training_args.bin`` and the tokenizer's files are never read back, so not judged."""
    es_state_file = checkpoint / "es_state.json"
    if es_state_file.is_file():
        try:
            es_state = json.loads(es_state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "its es_state.json is unreadable"
        if not isinstance(es_state, dict):
            return "its es_state.json is unreadable"
        es_step = es_state.get("step", es_state.get("global_step"))
        if type(es_step) is not int or es_step < 0:
            return f"its es_state.json records no valid step ({es_step!r})"
        master_files = es_state.get("master_weights_files")
        if master_files is not None:
            if not isinstance(master_files, list) or any(
                not isinstance(name, str) or not name for name in master_files
            ):
                return "its es_state.json records invalid master_weights_files"
            for rel_name in master_files:
                rel_path = Path(rel_name)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    return f"its es_state.json records invalid master weight path ({rel_name!r})"
                master_path = checkpoint / rel_path
                if not master_path.is_file():
                    return f"its {rel_name} is missing"
                try:
                    if master_path.stat().st_size <= 0:
                        return f"its {rel_name} {_TORN}"
                except OSError:
                    return f"its {rel_name} is unreadable"
                problem = _saved_problem(master_path)
                if problem is not None:
                    return problem
        es_cfg = es_state.get("config")
        if (
            isinstance(es_cfg, dict)
            and es_cfg.get("master_weights") == "fp32_cpu"
            and not master_files
        ):
            found_masters = sorted(
                p
                for p in checkpoint.iterdir()
                if p.is_file() and p.name.startswith("es_master_weights")
            )
            if not found_masters:
                return "its es_master_weights file is missing"
            for master_path in found_masters:
                try:
                    if master_path.stat().st_size <= 0:
                        return f"its {master_path.name} {_TORN}"
                except OSError:
                    return f"its {master_path.name} is unreadable"
                problem = _saved_problem(master_path)
                if problem is not None:
                    return problem
        return _json_problem(checkpoint / "config.json") or _weights_problem(
            checkpoint, fsdp=False
        )
    state_file = checkpoint / "trainer_state.json"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "its trainer_state.json is missing"
    except (OSError, ValueError):
        return "its trainer_state.json is unreadable"
    if not isinstance(state, dict):
        return "its trainer_state.json is unreadable"
    step = state.get("global_step")
    if type(step) is not int or step < 0:
        return f"its trainer_state.json records no valid global_step ({step!r})"
    if state.get("engine") == "mlx":
        adapter = str(state.get("adapter_file") or "adapters.safetensors")
        if not (checkpoint / adapter).is_file():
            return f"its {adapter} is missing"
        if not safetensors_tensors(checkpoint / adapter, longest_header=None):
            return f"its {adapter} {_TORN}"
        return _json_problem(checkpoint / "adapter_config.json", required=True)
    fsdp = is_fsdp_checkpoint(checkpoint)
    problem = _json_problem(checkpoint / "config.json") or _weights_problem(checkpoint, fsdp=fsdp)
    if problem is not None:
        return problem
    scheduler = checkpoint / "scheduler.pt"
    optimizers = [checkpoint / "optimizer.pt"] if not fsdp else [
        checkpoint / "optimizer.bin",
        *sorted(checkpoint.glob("optimizer_0_rank*.bin")),
        checkpoint / "optimizer_0",
    ]
    if scheduler.is_file() and (
        (checkpoint / "optimizer.pt").is_file()
        or (checkpoint / "optimizer.bin").is_file()
        or any("optimizer" in child.name for child in checkpoint.iterdir() if child.is_dir())
    ):
        for read in (*optimizers, scheduler):
            problem = _saved_problem(read)
            if problem is not None:
                return problem
    problem = _saved_problem(checkpoint / "scaler.pt")
    if problem is not None:
        return problem
    return _random_states(checkpoint)


def _weights_problem(checkpoint: Path, *, fsdp: bool) -> str | None:
    """The model's weights in *checkpoint*, judged where transformers 5.17.0 reads them on resume
    (``Trainer._load_from_checkpoint``, ``trainer.py:3462-3589``), first match wins: an FSDP
    checkpoint's own files (accelerate's ``load_fsdp_model``: ``pytorch_model_fsdp.bin``, per-rank
    ``pytorch_model_fsdp_rank<k>.bin``, or the ``pytorch_model_fsdp_0`` folder); then
    ``model.safetensors``, then ``pytorch_model.bin``; then a LoRA adapter, as PEFT's
    ``load_adapter`` reads it (``adapter_config.json`` and ``adapter_model.safetensors``, else
    ``adapter_model.bin``, in each adapter's own sub-folder where there are any, else in the
    folder itself); then a sharded
    model, its index (``model.safetensors.index.json``, else ``pytorch_model.bin.index.json``)
    and every shard it names (``load_sharded_checkpoint``)."""
    if fsdp:
        fsdp_dirs = sorted(
            child
            for child in checkpoint.iterdir()
            if child.is_dir() and child.name.startswith("pytorch_model_fsdp")
        )
        for read in (
            checkpoint / "pytorch_model_fsdp.bin",
            *sorted(checkpoint.glob("pytorch_model_fsdp*_rank*.bin")),
            *fsdp_dirs,
        ):
            problem = _saved_problem(read)
            if problem is not None:
                return problem
        return None
    for single in ("model.safetensors", "pytorch_model.bin"):
        if (checkpoint / single).is_file():
            return _saved_problem(checkpoint / single)

    def adapter(folder: Path) -> bool:
        return any(
            (folder / name).is_file()
            for name in ("adapter_model.safetensors", "adapter_model.bin")
        )

    adapters = [child for child in sorted(checkpoint.iterdir()) if child.is_dir() and adapter(child)]
    adapters = adapters or ([checkpoint] if adapter(checkpoint) else [])
    for folder in adapters:
        weights = folder / "adapter_model.safetensors"
        if not weights.is_file():
            weights = folder / "adapter_model.bin"
        problem = _json_problem(folder / "adapter_config.json") or _saved_problem(weights)
        if problem is not None and folder != checkpoint:
            return problem.replace("its ", f"its {folder.name}/", 1)
        if problem is not None:
            return problem
    if adapters:
        return None
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = checkpoint / index_name
        if not index.is_file():
            continue
        try:
            shards = json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return f"its {index_name} is unreadable"
        for shard in sorted({str(name) for name in shards}):
            if not (checkpoint / shard).is_file():
                return f"its {index_name} names {shard}, which is missing"
            problem = _saved_problem(checkpoint / shard)
            if problem is not None:
                return problem
        return None
    return None


def _random_states(checkpoint: Path) -> str | None:
    """The random state the resume reads, each file judged where it is there: ``rng_state.pth``
    from a one-process save; from a save by several processes, each its own ``rng_state_<k>.pth``
    (transformers 5.17.0 ``_save_rng_state``, ``trainer.py:3367-3370``, run by every process). One
    that is missing is no reason to pass a checkpoint over: that process resumes without it, as
    ``_load_rng_state`` does (``:3703-3711``, "Didn't find an RNG file", and it goes on)."""
    numbered = random_state_ranks(checkpoint)
    for read in [checkpoint / f"rng_state_{k}.pth" for k in numbered] or [
        checkpoint / "rng_state.pth"
    ]:
        problem = _saved_problem(read)
        if problem is not None:
            return problem
    return None


def random_state_ranks(checkpoint: Path) -> list[int]:
    """The process numbers ``k`` of the ``rng_state_<k>.pth`` files in *checkpoint*, in order: a
    save by several processes writes one per process (none of them on one process)."""
    return sorted(
        int(name[len("rng_state_") : -len(".pth")])
        for name in (child.name for child in checkpoint.glob("rng_state_*.pth"))
        if name[len("rng_state_") : -len(".pth")].isdigit()
    )


def _json_problem(path: Path, *, required: bool = False) -> str | None:
    """A JSON file the resume reads: unreadable when it is there and is not a JSON object."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return f"its {path.name} is missing" if required else None
    except (OSError, ValueError):
        return f"its {path.name} is unreadable"
    return None if isinstance(parsed, dict) else f"its {path.name} is unreadable"


def _saved_problem(path: Path) -> str | None:
    """A file the resume reads, judged by its format when it is there (``None`` when absent): a
    safetensors file (:func:`safetensors_tensors`), a folder of PyTorch's distributed checkpoint
    (:func:`_distributed_whole`), else a file of ``torch.save`` (:func:`_torch_saved_whole`)."""
    if path.is_dir():
        if _distributed_whole(path):
            return None
        return (
            f"its {path.name} folder was not saved whole (its .metadata, written last, is "
            f"missing or cut short)"
        )
    if not path.is_file():
        return None
    if path.suffix == ".safetensors":
        whole = safetensors_tensors(path) is not None
    else:
        whole = _torch_saved_whole(path)
    return None if whole else f"its {path.name} {_TORN}"


def safetensors_tensors(path: Path, *, longest_header: int | None = 100_000_000) -> int | None:
    """How many tensors the safetensors file *path* holds when it is whole, else ``None``. Whole is
    the check the safetensors library makes as it opens one (0.8.0 ``safetensors/src/tensor.rs``,
    ``read_metadata``): an 8-byte little-endian header length of at most ``longest_header`` (the
    library's 100,000,000; ``None``, no limit, as the Mac engine's own checks of its files have
    always read them, ``adapters/mlx._valid_safetensors``), a JSON object for header, and a file
    of exactly 8 bytes, the header, and the data up to the end of the tensor that ends last.
    Reads the header alone."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            head = stream.read(8)
            if len(head) < 8:
                return None
            length = int.from_bytes(head, "little")
            if not 0 < length <= size - 8 or (
                longest_header is not None and length > longest_header
            ):
                return None
            header = json.loads(stream.read(length))
    except (OSError, ValueError):
        return None
    if not isinstance(header, dict):
        return None
    end = count = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(type(offset) is int for offset in offsets)
            and 0 <= offsets[0] <= offsets[1]
        ):
            return None
        end, count = max(end, offsets[1]), count + 1
    return count if size == 8 + length + end else None


def _torch_saved_whole(path: Path) -> bool:
    """Whether the ``torch.save`` file *path* is whole. Its format since PyTorch 1.6 is a zip
    archive, whose last record (end of central directory, with the zip64 locator before it in an
    archive past 4 GiB) points back to its central directory: a file cut short has lost it, and
    ``torch.load`` fails without it as zip readers do. The older format, a pickle (first byte
    ``0x80``), keeps no record at its end, so it is taken as whole. Reads the first 4 bytes and
    the last KiB (64 KiB more only where the archive carries a comment, which PyTorch's writer
    does not), and the 4 bytes the record points to."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            first = stream.read(4)
            if first[:1] == b"\x80":
                return True
            if first != _ZIP_START:
                return False
            for back in (1024, 22 + 0xFFFF):
                back = min(size, back)
                stream.seek(size - back)
                tail = stream.read(back)
                at = tail.rfind(_ZIP_END)
                while at >= 0 and at + 22 + int.from_bytes(tail[at + 20 : at + 22], "little") != back:
                    at = tail.rfind(_ZIP_END, 0, at)
                if at >= 0 or back == size:
                    break
            if at < 0:
                return False
            central = int.from_bytes(tail[at + 16 : at + 20], "little")
            if central == 0xFFFFFFFF:
                locator = tail[at - 20 : at] if at >= 20 else b""
                if locator[:4] != _ZIP_LARGE_LOCATOR:
                    return False
                stream.seek(int.from_bytes(locator[8:16], "little"))
                record = stream.read(56)
                if record[:4] != _ZIP_LARGE_END:
                    return False
                central = int.from_bytes(record[48:56], "little")
            stream.seek(central)
            return stream.read(4) == _ZIP_CENTRAL
    except OSError:
        return False


def _distributed_whole(folder: Path) -> bool:
    """Whether a folder of PyTorch's distributed checkpoint (FSDP's sharded state, accelerate's
    ``pytorch_model_fsdp_0`` and ``optimizer_0``) is whole: its ``.metadata`` (``__0.metadata``
    where the ranks saved apart) is written last, by renaming it into place once every rank has
    written its share, and is a pickle, which ends with its stop byte ``.`` (torch 2.14.1
    ``distributed/checkpoint/filesystem.py``, ``FileSystemWriter.finish``); the resume reads it
    first (``read_metadata``)."""
    for name in (".metadata", "__0.metadata"):
        metadata = folder / name
        try:
            size = metadata.stat().st_size
            if size == 0:
                return False
            with metadata.open("rb") as stream:
                stream.seek(size - 1)
                return stream.read(1) == b"."
        except FileNotFoundError:
            continue
        except OSError:
            return False
    return False


def refuse_unresumable(checkpoint: str) -> None:
    """Refuse a ``training.resume_from_checkpoint`` path that cannot be resumed, naming the file
    that makes it so (:func:`checkpoint_problem`)."""
    path = Path(checkpoint)
    if not path.exists():
        why = "does not exist"
    elif not path.is_dir():
        why = "is not a checkpoint folder"
    else:
        problem = checkpoint_problem(path)
        if problem is None:
            return
        why = f"is incomplete: {problem}"
    raise FlowError(
        f"training.resume_from_checkpoint: {path.absolute()} {why}; name a complete "
        f"checkpoint-<step> folder or remove the key to start fresh. Nothing was run."
    )


def _engine(recipe: ApplianceRecipe) -> str:
    return recipe.trainer_settings.engine


def refuse_unavailable_engine(recipe: ApplianceRecipe) -> None:
    """Refuse when the requested engine cannot run on this machine or recipe."""
    if recipe.transform.kind == "es":
        es_cfg = recipe.transform.es
        req_backend = es_cfg.rollout_backend if es_cfg is not None else "auto"
        if _engine(recipe) == "mlx" or req_backend == "mlx":
            from actuator.adapters.mlx import mlx_missing, mlx_unavailable

            reason = mlx_unavailable()
            if reason is not None:
                raise mlx_missing(recipe) or FlowError(f"{reason} Nothing was run.")
        return
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import mlx_missing, mlx_unavailable

        reason = mlx_unavailable(recipe)
        if reason is not None:
            raise mlx_missing(recipe) or FlowError(f"{reason} Nothing was run.")


def _refuse_unavailable_es(recipe: ApplianceRecipe) -> None:
    """Check runtime backend dependencies for ``transform.kind: es`` without invoking TRL checks."""
    import importlib.util

    from actuator.errors import install_command

    es_cfg = recipe.transform.es
    req_backend = es_cfg.rollout_backend if es_cfg is not None else "auto"
    engine = _engine(recipe)
    if engine == "mlx" or req_backend == "mlx":
        from actuator.adapters.mlx import mlx_missing, mlx_unavailable

        reason = mlx_unavailable()
        if reason is not None:
            raise mlx_missing(recipe) or FlowError(f"{reason} Nothing was run.")
        return
    if req_backend == "vllm" and importlib.util.find_spec("vllm") is None:
        raise FlowError(
            f"transform.es.rollout_backend: vllm requires vllm ({install_command('rl')}), "
            "or set rollout_backend: auto or torch. Nothing was run."
        )
    if importlib.util.find_spec("torch") is None:
        if (
            req_backend == "auto"
            and (es_cfg is None or es_cfg.param_space == "full")
            and importlib.util.find_spec("mlx_lm") is not None
        ):
            return
        from actuator.engine import refusal

        raise refusal(engine)


# ---------------------------------------------------------------------------
# Document validation and pre-spend refusals
# ---------------------------------------------------------------------------


def refuse_incompatible(
    recipe: ApplianceRecipe,
    *,
    processes: int | None = None,
    context: Any = None,
) -> Any:
    """Run the compatibility checks (:mod:`actuator.recipes.compat`) with the one context every
    caller shares, and raise the ``incompatible`` refusal (its ``plain`` sentence and one-click
    remedies) when a finding blocks the run. Returns the report."""
    from actuator.recipes.compat import check_recipe_compatibility

    ctx = context if context is not None else compat_context_for(recipe, processes=processes)
    report = check_recipe_compatibility(recipe, context=ctx)
    parts = report.refusal_parts()
    if parts is not None:
        message, facts, remedies = parts
        raise FlowError(message, code="incompatible", facts=facts, remedies=remedies)
    return report


def _compat_refusal_from_report(report: CompatReport) -> ActuatorRefusal:
    """Format incompatible findings from :mod:`actuator.recipes.compat` as an actionable refusal."""
    incompatible = report.incompatible
    lines = ["Recipe compatibility check failed before spending compute:"]
    remedies: list[dict[str, Any]] = []
    for finding in incompatible:
        remedy_text = f" Remedy: {finding.remedy}" if finding.remedy else ""
        lines.append(f"- [{finding.code}] {finding.message}{remedy_text}")
        if finding.remedy:
            remedies.append({"code": finding.code, "action": finding.remedy})
    lines.append("Nothing was run.")
    return ActuatorRefusal(
        "\n".join(lines),
        code=incompatible[0].code if incompatible else "incompatible_recipe",
        facts={"findings": [f.to_dict() for f in incompatible]},
        remedies=tuple(remedies),
    )


def _compat_advisory_lines(report: CompatReport) -> list[str]:
    """Render non-fatal ``degraded`` and ``ordered`` compatibility advisories."""
    advisories: list[str] = []
    for finding in (*report.degraded, *report.ordered):
        remedy = f" Remedy: {finding.remedy}" if finding.remedy else ""
        advisories.append(f"[{finding.level.upper()}] ({finding.code}) {finding.message}{remedy}")
    return advisories


def _step_uses_placeholder(step: StepSpec, placeholder: str) -> bool:
    """Whether ``step`` declares a dynamic Stage-0 dataset placeholder."""
    if str(step.config.get("dataset") or "").strip() == placeholder:
        return True
    if str(step.config.get("source") or "").strip() == placeholder:
        return True
    transform = (step.recipe or {}).get("transform") if isinstance(step.recipe, Mapping) else None
    if isinstance(transform, Mapping):
        for key in ("dataset", "environment"):
            if str(transform.get(key) or "").strip() == placeholder:
                return True
    return False


def _step_uses_task_synth_placeholder(step: StepSpec) -> bool:
    """Whether ``step`` declares the dynamic ``$task_synth`` dataset placeholder."""
    return _step_uses_placeholder(step, "$task_synth")


def _step_uses_acl_filter_placeholder(step: StepSpec) -> bool:
    """Whether ``step`` declares the dynamic ``$acl_filter`` dataset placeholder."""
    return _step_uses_placeholder(step, "$acl_filter")


def _step_uses_company_brain_placeholder(step: StepSpec) -> bool:
    """Whether ``step`` declares the dynamic ``$company_brain`` dataset placeholder."""
    return _step_uses_placeholder(step, "$company_brain")


def _step_uses_swarm_filter_placeholder(step: StepSpec) -> bool:
    """Whether ``step`` declares the dynamic ``$swarm_filter`` dataset placeholder."""
    return _step_uses_placeholder(step, "$swarm_filter")


def _step_uses_company_brain_skills_placeholder(step: StepSpec) -> bool:
    """Whether ``step`` requires ``skill_cards/`` from an earlier ``company_brain`` step."""
    for key in ("skald_skill_cards_dir", "skill_cards_dir"):
        if str(step.config.get(key) or "").strip() == "$company_brain_skills":
            return True
    transform = (step.recipe or {}).get("transform") if isinstance(step.recipe, Mapping) else None
    if isinstance(transform, Mapping):
        if str(transform.get("skald_skill_cards_dir") or "").strip() == "$company_brain_skills":
            return True
    skald_enabled = bool(
        step.config.get("skald_enabled")
        or (isinstance(transform, Mapping) and transform.get("skald_enabled"))
    )
    explicit_dir = (
        step.config.get("skald_skill_cards_dir")
        or step.config.get("skill_cards_dir")
        or (transform.get("skald_skill_cards_dir") if isinstance(transform, Mapping) else None)
    )
    return skald_enabled and not explicit_dir and _step_uses_company_brain_placeholder(step)


def _validate_task_synth_placeholders(recipe: PipelineRecipe) -> None:
    """Refuse dynamic Stage-0 dataset/skill-card placeholders when no earlier producer exists."""
    seen_task_synth = False
    seen_acl_filter = False
    seen_company_brain = False
    seen_swarm_rollout = False
    seen_swarm_filter = False
    latest_company_brain_mode: str | None = None
    for step in recipe.enabled_steps():
        if step.kind == "task_synth":
            seen_task_synth = True
        if _step_uses_task_synth_placeholder(step) and not seen_task_synth:
            raise FlowError(
                f"Step {step.id!r} ({step.kind}) references dataset='$task_synth', which requires "
                "an earlier enabled task_synth step in the pipeline. Nothing was run."
            )
        if _step_uses_acl_filter_placeholder(step) and not seen_acl_filter:
            raise FlowError(
                f"Step {step.id!r} ({step.kind}) references dataset='$acl_filter', which requires "
                "an earlier enabled acl_filter step in the pipeline. Nothing was run."
            )
        if _step_uses_company_brain_placeholder(step) and not seen_company_brain:
            raise FlowError(
                f"Step {step.id!r} ({step.kind}) references dataset='$company_brain', which requires "
                "an earlier enabled company_brain step in the pipeline. Nothing was run."
            )
        if _step_uses_company_brain_skills_placeholder(step):
            if not seen_company_brain:
                raise FlowError(
                    f"Step {step.id!r} ({step.kind}) requires '$company_brain_skills', which "
                    "needs an earlier enabled company_brain step in the pipeline. Nothing was run."
                )
            if latest_company_brain_mode == "vtr":
                raise FlowError(
                    f"Step {step.id!r} ({step.kind}) requires '$company_brain_skills', but the "
                    "preceding company_brain step runs mode='vtr' which removes skill_cards/. "
                    "Switch company_brain to mode='brightendata' or disable SKALD. Nothing was run."
                )
        if _step_uses_swarm_filter_placeholder(step) and not seen_swarm_filter:
            raise FlowError(
                f"Step {step.id!r} ({step.kind}) references dataset='$swarm_filter', which requires "
                "an earlier enabled swarm_filter step in the pipeline. Nothing was run."
            )
        if step.kind == "swarm_filter":
            raw_in = str(step.config.get("input") or step.config.get("rollouts") or "").strip()
            if raw_in == "$swarm_rollout" and not seen_swarm_rollout:
                raise FlowError(
                    f"Step {step.id!r} (swarm_filter) references '$swarm_rollout', which requires "
                    "an earlier enabled swarm_rollout step in the pipeline. Nothing was run."
                )
        if step.kind == "acl_filter":
            seen_acl_filter = True
        if step.kind == "company_brain":
            seen_company_brain = True
            latest_company_brain_mode = str(step.config.get("mode") or "brightendata").strip().lower()
        if step.kind == "swarm_rollout":
            seen_swarm_rollout = True
        if step.kind == "swarm_filter":
            seen_swarm_filter = True


def _check_compat_and_refuse(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    has_reflection_lm: bool = False,
    export_mode: str | None = None,
) -> CompatReport:
    """Run ``check_compatibility`` against detected hardware and refuse on incompatible findings.

    Also reads the ``task.toml`` files of Harbor task sets that harness rollouts will use
    (``check_task_sets``), so ``validate``, ``--dry-run``, and ``run`` refuse a task set that
    needs internet access or cannot be split before anything is downloaded or run.
    """
    from actuator.recipes.compat import check_compatibility
    from actuator.recipes.hardware import detect

    report = check_compatibility(
        recipe,
        hardware=detect(),
        strict_unshipped=True,
        has_reflection_lm=has_reflection_lm,
        check_task_sets=True,
        export_mode=export_mode,
    )
    if not report.ok:
        raise _compat_refusal_from_report(report)
    return report


def _compile_pipeline_step_recipe(
    pipeline: PipelineRecipe,
    step: StepSpec,
    *,
    parent_out: Path,
    task_ids: Sequence[str] | None = None,
    harness_patch_dir: Path | str | None = None,
    init_adapter_path: Path | str | None = None,
    run_id_override: str | None = None,
    vllm_lora_name_override: str | None = None,
    synthesized_tasks_dir: Path | None = None,
    acl_filtered_path: Path | None = None,
    company_brain_dataset_path: Path | None = None,
    company_brain_skill_cards_dir: Path | None = None,
    swarm_filtered_path: Path | None = None,
) -> ApplianceRecipe:
    """Compile one training/co-op step inside ``pipeline`` into a validated ``ApplianceRecipe``."""
    body = pipeline.compile_step_recipe(step, parent_out=parent_out)
    if run_id_override:
        run_block = dict(body.get("run") or {})
        run_block["id"] = run_id_override
        body["run"] = run_block
    if step.config.get("model") and "model" not in body:
        body["model"] = str(step.config["model"])
    for top_key in ("quantization", "lora", "lora_args", "control", "vocab_adapt"):
        if step.config.get(top_key) is not None and top_key not in body:
            body[top_key] = step.config[top_key]
    if step.kind == "cartridge" or step.config.get("vocab_adapt") is not None:
        if step.config.get("export") is not None and "export" not in body:
            body["export"] = step.config["export"]
        if step.config.get("export_mode") is not None and "export_mode" not in body:
            body["export_mode"] = step.config["export_mode"]
    if "budget" not in body:
        cfg_steps = step.config.get("steps")
        if cfg_steps is None:
            cfg_steps = step.config.get("max_steps")
        if cfg_steps is None and step.kind == "coopt":
            cfg_steps = step.config.get("weight_steps_per_cycle")
        if cfg_steps is not None:
            body["budget"] = {"steps": int(cfg_steps)}
    if "lora" not in body and (
        step.config.get("lora_rank") is not None or step.config.get("lora_alpha") is not None
    ):
        rank_val = int(step.config.get("lora_rank") or 16)
        alpha_val = int(step.config.get("lora_alpha") or rank_val)
        body["lora"] = {"r": rank_val, "alpha": alpha_val}
    training_block = dict(body.get("training") or {})
    for tr_cfg_key in (
        "device",
        "dtype",
        "optim",
        "padding_free",
        "expandable_segments",
        "use_liger_kernel",
        "activation_offloading",
        "experts_in_4bit",
        "ple_cpu_offload",
        "use_vllm",
        "vllm_mode",
        "vllm_sync",
        "fast_tokenizer",
        "microbatch_tokens",
        "qat_scheme",
        "assistant_only_loss",
        "distill_on_policy",
        "distill_weight",
        "beta",
        "learning_rate",
        "max_length",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "enable_thinking",
    ):
        if step.config.get(tr_cfg_key) is not None and tr_cfg_key not in training_block:
            training_block[tr_cfg_key] = step.config[tr_cfg_key]
    cfg_engine = step.config.get("engine")
    if (
        isinstance(cfg_engine, str)
        and cfg_engine in ("actuator", "trl", "unsloth", "mlx")
        and "engine" not in training_block
    ):
        training_block["engine"] = cfg_engine
    if step.kind == "mopd":
        training_block.setdefault("use_vllm", True)
        training_block.setdefault("vllm_mode", "async")
    if training_block:
        body["training"] = training_block

    trainer_args = dict(body.get("trainer_args") or {})
    if isinstance(step.config.get("trainer_args"), Mapping):
        for k_ta, v_ta in step.config["trainer_args"].items():
            trainer_args.setdefault(k_ta, v_ta)
    if step.config.get("num_generations") is not None and "num_generations" not in trainer_args:
        trainer_args["num_generations"] = int(step.config["num_generations"])
    if step.config.get("loss_type") is not None and "loss_type" not in trainer_args:
        trainer_args["loss_type"] = str(step.config["loss_type"])
    if (
        step.config.get("vllm_server_base_url") is not None
        and "vllm_server_base_url" not in trainer_args
    ):
        trainer_args["vllm_server_base_url"] = str(step.config["vllm_server_base_url"])
    for ta_key in (
        "teacher_top_k",
        "teacher_temperature",
        "max_staleness",
        "token_budget",
        "distillation_weight",
        "distillation_mode",
        "distillation_alpha",
        "distillation_topk",
        "include_environment_feedback",
        "success_reward_threshold",
        "remove_thinking_from_demonstration",
        "use_teacher_server",
    ):
        if step.config.get(ta_key) is not None and ta_key not in trainer_args:
            trainer_args[ta_key] = step.config[ta_key]
    if trainer_args:
        body["trainer_args"] = trainer_args

    transform = dict(body.get("transform") or {})
    if step.kind == "sdft":
        if not transform.get("kind") or transform.get("kind") == "sdft":
            transform["kind"] = "self_distill"
    elif step.kind in ("harness_adapter", "coopt"):
        transform.setdefault("kind", "grpo")
    elif step.kind == "trace_sft":
        transform.setdefault("kind", "sft")
    elif step.kind in TRAINING_RECIPE_KINDS:
        transform.setdefault("kind", step.kind)
    _cartridge_owned_tf_keys = frozenset({"teacher_model", "temperature"})
    for tf_key in (
        "teacher_model",
        "teacher_models",
        "teacher_server_urls",
        "teacher_model_kind",
        "temperature",
        "environment",
        "trsd_trust_region",
        "trsd_epsilon",
        "trsd_divergence",
        "skald_enabled",
        "skald_max_chars",
        "skald_tilt_init",
        "skald_advantage_gate",
        "ssd_jsd_threshold",
        "antidoom_enabled",
        "graceful_abstention",
        "boost_weighting_enabled",
        "uni_mopd_init_adapters",
        "uni_mopd_merge_method",
        "uni_mopd_target_rank",
    ):
        if step.kind == "cartridge" and tf_key in _cartridge_owned_tf_keys:
            continue
        if step.config.get(tf_key) is not None and tf_key not in transform:
            transform[tf_key] = step.config[tf_key]
    # Stage-1 `sdft` pipeline steps default to the frozen base anchor (`teacher_model_kind="base"`),
    # while standalone `transform.kind: self_distill` keeps TRL's `"ema"` default.
    if step.kind == "sdft":
        transform.setdefault("teacher_model_kind", "base")
    if step.kind == "cartridge":
        cart_cfg = dict(transform.get("cartridge") or {}) if isinstance(transform.get("cartridge"), Mapping) else {}
        for c_key in (
            "mode",
            "context_text",
            "context_file",
            "num_prefix_tokens",
            "insert_position",
            "prefix_robust_prob",
            "prefix_robust_max_tokens",
            "teacher_model",
            "teacher_completions_path",
            "batch_size",
            "grad_accum_steps",
            "warmup_ratio",
            "weight_decay",
            "optimizer",
            "max_completion_tokens",
            "enable_thinking",
            "system_prompt",
            "top_k",
            "temperature",
            "lr",
            "steps",
            "max_seq_len",
            "report_fraction",
            "min_eval_items",
            "strict_context",
        ):
            if step.config.get(c_key) is not None and c_key not in cart_cfg:
                cart_cfg[c_key] = step.config[c_key]
        if step.config.get("cartridge_context_path") is not None and "cartridge_context_path" not in transform:
            transform["cartridge_context_path"] = str(step.config["cartridge_context_path"])
        if step.config.get("cartridge_tokens") is not None and "cartridge_tokens" not in transform:
            transform["cartridge_tokens"] = int(step.config["cartridge_tokens"])
        if cart_cfg:
            transform["cartridge"] = cart_cfg
    elif step.kind == "reward_head":
        rh_cfg = dict(transform.get("reward_head") or {}) if isinstance(transform.get("reward_head"), Mapping) else {}
        for r_key in (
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
            "pairwise_weight",
            "pointwise_weight",
        ):
            if step.config.get(r_key) is not None and r_key not in rh_cfg:
                rh_cfg[r_key] = step.config[r_key]
        if rh_cfg:
            transform["reward_head"] = rh_cfg
    cfg_skills_dir = step.config.get("skald_skill_cards_dir") or step.config.get("skill_cards_dir")
    if cfg_skills_dir is not None and "skald_skill_cards_dir" not in transform:
        transform["skald_skill_cards_dir"] = str(cfg_skills_dir)

    used_company_brain_dataset = (
        str(transform.get("dataset") or "").strip() == "$company_brain"
        or str(step.config.get("dataset") or "").strip() == "$company_brain"
    )
    if company_brain_skill_cards_dir is not None:
        resolved_cb_skills = (
            "__company_brain_skills__"
            if str(company_brain_skill_cards_dir) == "__company_brain_skills__"
            else str(company_brain_skill_cards_dir)
        )
        if str(transform.get("skald_skill_cards_dir") or "").strip() == "$company_brain_skills":
            transform["skald_skill_cards_dir"] = resolved_cb_skills
        elif (
            transform.get("skald_enabled") is True
            and not transform.get("skald_skill_cards_dir")
            and used_company_brain_dataset
        ):
            transform["skald_skill_cards_dir"] = resolved_cb_skills

    transform.setdefault("acl_scope", pipeline.effective_acl_scope(step))
    if synthesized_tasks_dir is not None:
        resolved_synth = (
            f"harbor:{synthesized_tasks_dir}"
            if transform.get("kind") == "grpo"
            else f"local:{synthesized_tasks_dir}"
        )
        if (
            transform.get("kind") == "grpo"
            and str(transform.get("dataset") or "").strip() == "$task_synth"
            and "environment" not in transform
        ):
            transform.pop("dataset", None)
            transform["environment"] = resolved_synth
        for tr_key in ("dataset", "environment"):
            if str(transform.get(tr_key) or "").strip() == "$task_synth":
                transform[tr_key] = resolved_synth
    if acl_filtered_path is not None:
        resolved_acl = (
            "local:__acl_filter__"
            if str(acl_filtered_path) == "__acl_filter__"
            else str(acl_filtered_path)
        )
        for tr_key in ("dataset", "environment"):
            if str(transform.get(tr_key) or "").strip() == "$acl_filter":
                transform[tr_key] = resolved_acl
    if company_brain_dataset_path is not None:
        resolved_cb = (
            "local:__company_brain__"
            if str(company_brain_dataset_path) == "__company_brain__"
            else str(company_brain_dataset_path)
        )
        for tr_key in ("dataset", "environment"):
            if str(transform.get(tr_key) or "").strip() == "$company_brain":
                transform[tr_key] = resolved_cb
    if swarm_filtered_path is not None:
        resolved_swarm = (
            "local:__swarm_filter__"
            if str(swarm_filtered_path) == "__swarm_filter__"
            else str(swarm_filtered_path)
        )
        for tr_key in ("dataset", "environment"):
            if str(transform.get(tr_key) or "").strip() == "$swarm_filter":
                transform[tr_key] = resolved_swarm
    cfg_dataset = step.config.get("dataset")
    if cfg_dataset and "dataset" not in transform and "environment" not in transform:
        ds_str = str(cfg_dataset).strip()
        if ds_str == "$task_synth" and synthesized_tasks_dir is not None:
            ds_str = (
                f"harbor:{synthesized_tasks_dir}"
                if transform.get("kind") == "grpo"
                else f"local:{synthesized_tasks_dir}"
            )
        elif ds_str == "$acl_filter" and acl_filtered_path is not None:
            ds_str = (
                "local:__acl_filter__"
                if str(acl_filtered_path) == "__acl_filter__"
                else str(acl_filtered_path)
            )
        elif ds_str == "$company_brain" and company_brain_dataset_path is not None:
            ds_str = (
                "local:__company_brain__"
                if str(company_brain_dataset_path) == "__company_brain__"
                else str(company_brain_dataset_path)
            )
        elif ds_str == "$swarm_filter" and swarm_filtered_path is not None:
            ds_str = (
                "local:__swarm_filter__"
                if str(swarm_filtered_path) == "__swarm_filter__"
                else str(swarm_filtered_path)
            )
        if transform.get("kind") in ("grpo", "sdpo") and ds_str.startswith(MANAGED_ENV_PREFIXES):
            transform["environment"] = ds_str
        else:
            transform["dataset"] = ds_str
    if step.config.get("reward") is not None and "reward" not in transform:
        transform["reward"] = str(step.config["reward"])
    if transform.get("kind") == "grpo":
        raw_harnesses = step.config.get("harnesses")
        if (
            isinstance(raw_harnesses, Sequence)
            and not isinstance(raw_harnesses, (str, bytes))
            and raw_harnesses
        ):
            cleaned_harnesses = [str(h).strip() for h in raw_harnesses if str(h).strip()]
            if cleaned_harnesses:
                if "harnesses" not in transform:
                    transform["harnesses"] = cleaned_harnesses
                if "harness" not in transform:
                    transform["harness"] = cleaned_harnesses[0]
        step_harness = step.config.get("harness") or pipeline.harness
        if step_harness and "harness" not in transform:
            transform["harness"] = str(step_harness)
        if step.config.get("guard") is True and "guard" not in transform:
            transform["guard"] = True
        eff_weight = step.config.get("efficiency_weight")
        if (
            isinstance(eff_weight, (int, float))
            and not isinstance(eff_weight, bool)
            and "efficiency_weight" not in transform
            and transform.get("harness")
        ):
            transform["efficiency_weight"] = float(eff_weight)
        if (
            step.config.get("efficiency_shaping") is True
            or (
                isinstance(eff_weight, (int, float))
                and not isinstance(eff_weight, bool)
                and eff_weight > 0
            )
        ) and "efficiency_shaping" not in transform:
            transform["efficiency_shaping"] = True
        if transform.get("harness") or transform.get("harnesses"):
            for cfg_key, tr_key in (
                ("execution_mode", "execution_mode"),
                ("vllm_sleep_level", "vllm_sleep_level"),
                ("vllm_lora_name", "vllm_lora_name"),
                ("token_weight_mode", "token_weight_mode"),
                ("max_concurrent_containers", "max_concurrent_containers"),
                ("sandbox", "sandbox"),
                ("agent_step_limit", "agent_step_limit"),
            ):
                val = step.config.get(cfg_key)
                if val is not None and tr_key not in transform:
                    transform[tr_key] = val
            timeout_val = step.config.get("agent_timeout_sec", step.config.get("timeout_sec"))
            if timeout_val is not None and "agent_timeout_sec" not in transform:
                transform["agent_timeout_sec"] = float(timeout_val)
            raw_plugins = step.config.get("guard_plugins")
            if raw_plugins and "guard_plugins" not in transform:
                if isinstance(raw_plugins, str):
                    transform["guard_plugins"] = [
                        p.strip() for p in raw_plugins.split(",") if p.strip()
                    ]
                elif isinstance(raw_plugins, Sequence):
                    transform["guard_plugins"] = [
                        str(p).strip() for p in raw_plugins if str(p).strip()
                    ]
            raw_allow_env = step.config.get("allow_task_env")
            if raw_allow_env and "allow_task_env" not in transform:
                if isinstance(raw_allow_env, str):
                    transform["allow_task_env"] = [
                        k.strip() for k in raw_allow_env.split(",") if k.strip()
                    ]
                elif isinstance(raw_allow_env, Sequence):
                    transform["allow_task_env"] = [
                        str(k).strip() for k in raw_allow_env if str(k).strip()
                    ]
            eff_patch = harness_patch_dir or step.config.get("harness_patch_dir")
            if eff_patch is not None:
                transform["harness_patch_dir"] = str(eff_patch)
            if vllm_lora_name_override is not None and str(vllm_lora_name_override).strip():
                transform["vllm_lora_name"] = str(vllm_lora_name_override).strip()
            if task_ids is not None:
                cleaned_ids = [str(tid).strip() for tid in task_ids if str(tid).strip()]
                if cleaned_ids:
                    transform["task_ids"] = cleaned_ids
    # Forward zero-merge adapter chaining fields for ALL INIT_ADAPTER_ALLOWED_KINDS
    # (not only harness GRPO).
    from actuator.recipes.schema import INIT_ADAPTER_ALLOWED_KINDS

    eff_kind = str(transform.get("kind") or "")
    if eff_kind in INIT_ADAPTER_ALLOWED_KINDS or step.kind in INIT_ADAPTER_ALLOWED_KINDS:
        eff_init = (
            init_adapter_path
            or step.config.get("init_adapter_path")
            or step.config.get("init_adapter")
        )
        if eff_init is not None and (init_adapter_path is not None or "init_adapter_path" not in transform):
            transform["init_adapter_path"] = str(eff_init)
        if (
            step.config.get("allow_init_adapter_mismatch") is not None
            and "allow_init_adapter_mismatch" not in transform
        ):
            transform["allow_init_adapter_mismatch"] = bool(
                step.config["allow_init_adapter_mismatch"]
            )
        if (
            step.config.get("teacher_model_kind") == "init_adapter"
            or transform.get("teacher_model_kind") == "init_adapter"
        ):
            transform["teacher_model_kind"] = "init_adapter"
    if step.kind == "harness_adapter":
        from actuator.recipes.stages import is_local_mlx_harness_step

        if (
            is_local_mlx_harness_step(step, top_harness=pipeline.harness)
            and isinstance(transform.get("environment"), str)
            and str(transform.get("environment")).strip().startswith("env:")
        ):
            # Single-stage mlx_lm GRPO refuses transform.environment in ApplianceRecipe,
            # whereas harness_adapter with engine=mlx runs local env:* rollouts natively
            # through MLXHarnessGRPOTrainer (validated pre-spend in _validate_local_mlx_harness_step_config).
            transform["environment"] = None
            transform.setdefault("dataset", "upstream-local-env")
            transform.setdefault("reward", "gsm8k-mini")
    body["transform"] = transform
    return parse_recipe(body, source=f"{pipeline.source}:{step.id}")
def validate_document(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    processes: int | None = None,
    has_reflection_lm: bool = False,
    export_mode: str | None = None,
) -> tuple[ApplianceRecipe | PipelineRecipe, ValidationReport]:
    """Validate *recipe* before spending compute. Returns ``(recipe, ValidationReport)``."""
    if isinstance(recipe, PipelineRecipe):
        group_warnings, compat_report, _ = _refuse_before_spending_with_compat(
            recipe,
            processes=processes,
            has_reflection_lm=has_reflection_lm,
            export_mode=export_mode,
        )
        warnings = list(dict.fromkeys([*group_warnings, *_compat_advisory_lines(compat_report)]))
        return recipe, ValidationReport(ok=True, warnings=tuple(warnings))

    if recipe.transform.dataset is not None:
        local_dataset_path(recipe.transform.dataset)
    recipe_compat_warnings, compat_report, rl_compat_report = _refuse_before_spending_with_compat(
        recipe,
        processes=processes,
        has_reflection_lm=has_reflection_lm,
        export_mode=export_mode,
    )
    plan_held_out(recipe, read_hub=False)
    for name in dict.fromkeys(recipe.probes):
        if is_pack(name):
            load_pack(name)
    rl_notes = rl_compat_report.notes() if rl_compat_report is not None else ()
    warnings: list[str] = list(dict.fromkeys([*rl_notes, *recipe_compat_warnings]))
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import mlx_key_notes

        warnings.extend(mlx_key_notes(recipe))
    warnings.extend(w for w in _compat_advisory_lines(compat_report) if w not in warnings)
    return recipe, ValidationReport(
        ok=True,
        warnings=tuple(warnings),
        compatibility=rl_compat_report.to_dict() if rl_compat_report is not None else None,
    )


def refuse_before_spending(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    processes: int | None = None,
    has_reflection_lm: bool = False,
    harness_versions: Mapping[str, str] | None = None,
    export_mode: str | None = None,
) -> None:
    """Check every refusal knowable from *recipe* and local inputs before loading models.

    ``harness_versions`` are the pins of the pipeline a single-stage *recipe* was compiled from
    (a pipeline's own are its ``harness_versions``)."""
    _refuse_before_spending_with_compat(
        recipe,
        processes=processes,
        has_reflection_lm=has_reflection_lm,
        harness_versions=harness_versions,
        export_mode=export_mode,
    )


def _extract_reward_entries(spec: str | None) -> list[tuple[str, float | None]]:
    """Parse comma-separated reward entries without crashing on malformed specs."""
    if not isinstance(spec, str) or not spec.strip():
        return []
    from actuator.probes.reward import _entries

    try:
        return _entries(spec)
    except ValueError:
        return []


def _check_group_judge_refusals(recipe: ApplianceRecipe | PipelineRecipe) -> list[str]:
    """Validate ``judge:group:`` compatibility pre-spend and refuse on incompatible findings."""
    from actuator.probes.group_judge import check_group_judge_compatibility

    advisories: list[str] = []

    def _run_check(
        reward_entry: str,
        *,
        efficiency_weight: float,
        verdict_judge_model: str | None,
        policy_model: str | None,
        has_deterministic_verifier: bool,
    ) -> None:
        report = check_group_judge_compatibility(
            reward_entry,
            efficiency_weight=efficiency_weight,
            verdict_judge_model=verdict_judge_model,
            policy_model=policy_model,
            has_deterministic_verifier=has_deterministic_verifier,
        )
        if report.incompatible:
            lines = ["Group judge compatibility check failed before spending compute:"]
            remedies: list[dict[str, Any]] = []
            for finding in report.incompatible:
                remedy_text = f" Remedy: {finding.remedy}" if finding.remedy else ""
                lines.append(f"- [{finding.code}] {finding.message}{remedy_text}")
                if finding.remedy:
                    remedies.append({"code": finding.code, "action": finding.remedy})
            lines.append("Nothing was run.")
            raise ActuatorRefusal(
                "\n".join(lines),
                code="incompatible_block",
                facts={"findings": [f.to_dict() for f in report.incompatible]},
                remedies=tuple(remedies),
            )
        advisories.extend(_compat_advisory_lines(report))

    if isinstance(recipe, PipelineRecipe):
        verdict_judges: list[str] = []
        for st in recipe.enabled_steps():
            if st.kind in ("eval_harness", "eval_heldout", "eval_safety", "eval_epistemic"):
                for key in ("judge", "verdict_judge", "judge_model"):
                    val = st.config.get(key)
                    if isinstance(val, str) and val.strip():
                        verdict_judges.append(val.strip())
            if isinstance(st.recipe, Mapping):
                ev = st.recipe.get("eval")
                if isinstance(ev, Mapping):
                    ev_j = ev.get("judge")
                    if isinstance(ev_j, str) and ev_j.strip():
                        verdict_judges.append(ev_j.strip())
                    ev_m = ev.get("mode")
                    if isinstance(ev_m, str) and ev_m.strip().startswith("judge:"):
                        verdict_judges.append(ev_m.strip())
                top_j = st.recipe.get("judge")
                if isinstance(top_j, str) and top_j.strip():
                    verdict_judges.append(top_j.strip())

        for step in recipe.enabled_steps():
            body = step.recipe if isinstance(step.recipe, Mapping) else {}
            tr = body.get("transform") if isinstance(body.get("transform"), Mapping) else {}
            raw_reward = step.config.get("reward") or tr.get("reward")
            if not isinstance(raw_reward, str) or "judge:group:" not in raw_reward:
                continue
            entries = _extract_reward_entries(raw_reward)
            group_entries = [entry for entry, _w in entries if entry.startswith("judge:group:")]
            if not group_entries:
                continue
            raw_eff = step.config.get("efficiency_weight")
            if raw_eff is None:
                raw_eff = tr.get("efficiency_weight")
            if raw_eff is None and (
                step.config.get("efficiency_shaping") is True
                or tr.get("efficiency_shaping") is True
            ):
                eff_w = 0.1
            else:
                eff_w = float(raw_eff or 0.0)
            policy_model = (
                str(step.config.get("model") or body.get("model") or recipe.model or "").strip()
                or None
            )
            raw_env = str(
                step.config.get("environment")
                or step.config.get("dataset")
                or tr.get("environment")
                or ""
            ).strip()
            has_det = raw_env.startswith(("harbor:", "vf:", "env:")) or any(
                e.startswith(("env:", "verifier:", "trl:")) for e, _ in entries
            )
            targets = list(dict.fromkeys(verdict_judges)) or [None]
            for entry in group_entries:
                for vj in targets:
                    _run_check(
                        entry,
                        efficiency_weight=eff_w,
                        verdict_judge_model=vj,
                        policy_model=policy_model,
                        has_deterministic_verifier=has_det,
                    )
        return list(dict.fromkeys(advisories))

    raw_reward = recipe.transform.reward
    if not isinstance(raw_reward, str) or "judge:group:" not in raw_reward:
        return []
    entries = _extract_reward_entries(raw_reward)
    group_entries = [entry for entry, _w in entries if entry.startswith("judge:group:")]
    if not group_entries:
        return []
    eff_w = float(recipe.transform.efficiency_weight or 0.0)
    if eff_w == 0.0 and getattr(recipe.transform, "efficiency_shaping", False):
        eff_w = 0.1
    verdict_judges = []
    if recipe.judge:
        verdict_judges.append(str(recipe.judge).strip())
    if isinstance(recipe.eval_mode, str) and recipe.eval_mode.strip().startswith("judge:"):
        verdict_judges.append(recipe.eval_mode.strip())
    for probe_name in recipe.probes:
        if isinstance(probe_name, str) and probe_name.strip().startswith("judge:"):
            verdict_judges.append(probe_name.strip())
    env_str = str(recipe.transform.environment or "").strip()
    has_det = env_str.startswith(("harbor:", "vf:", "env:")) or any(
        e.startswith(("env:", "verifier:", "trl:")) for e, _ in entries
    )
    targets = list(dict.fromkeys(verdict_judges)) or [None]
    for entry in group_entries:
        for vj in targets:
            _run_check(
                entry,
                efficiency_weight=eff_w,
                verdict_judge_model=vj,
                policy_model=recipe.model,
                has_deterministic_verifier=has_det,
            )
    return list(dict.fromkeys(advisories))


def _validate_local_mlx_harness_step_config(pipeline: PipelineRecipe, step: StepSpec) -> None:
    """Validate :class:`MLXHarnessRLConfig` parameters (including quantization) pre-spend."""
    from actuator.adapters.mlx.harness_rl import MLXHarnessRLConfig

    rec_body = dict(step.recipe or {})
    rec_lora = dict(rec_body.get("lora") or {})
    rec_tr = dict(rec_body.get("training") or {})
    rec_ta = dict(rec_body.get("trainer_args") or {})
    rec_tf = dict(rec_body.get("transform") or {})
    eff_model = str(step.config.get("model") or rec_body.get("model") or pipeline.model or "").strip()
    if not eff_model:
        raise ActuatorRefusal(
            f"Step {step.id!r} (harness_adapter, engine=mlx) requires a model.",
            code="refused",
        )
    raw_quant = step.config.get("quantization")
    if raw_quant is None:
        raw_quant = rec_body.get("quantization")
    raw_effort = step.config.get("reasoning_effort")
    if raw_effort is None and rec_tr.get("enable_thinking") is False:
        raw_effort = "off"
    elif raw_effort is None and rec_tr.get("enable_thinking") is True:
        raw_effort = "on"
    tok_mode_raw = str(
        step.config.get("token_weight_mode") or rec_tf.get("token_weight_mode") or "uniform"
    ).strip()
    tok_mode: Any = "dr_grpo" if tok_mode_raw == "dr_grpo" else "uniform"
    try:
        MLXHarnessRLConfig(
            model=eff_model,
            lora_rank=int(step.config.get("lora_rank", rec_lora.get("r", 16))),
            lora_alpha=float(step.config.get("lora_alpha", rec_lora.get("alpha", 32.0))),
            lora_layers=int(step.config.get("lora_layers", 16)),
            learning_rate=float(
                step.config.get("learning_rate", rec_tr.get("learning_rate", 1e-5))
            ),
            group_size=int(
                step.config.get(
                    "group_size",
                    step.config.get("num_generations", rec_ta.get("num_generations", 4)),
                )
            ),
            kl_beta=float(step.config.get("kl_beta", rec_tr.get("beta", 0.04))),
            clip_eps=float(step.config.get("clip_eps", 0.2)),
            logprob_chunk_size=int(step.config.get("logprob_chunk_size", 128)),
            token_weight_mode=tok_mode,
            efficiency_weight=float(
                step.config.get("efficiency_weight", rec_tf.get("efficiency_weight", 0.0))
            ),
            efficiency_budget_calls=int(step.config.get("efficiency_budget_calls", 30)),
            max_seq_len=int(step.config.get("max_seq_len", rec_tr.get("max_length", 4096))),
            max_grad_norm=float(step.config.get("max_grad_norm", 1.0)),
            seed=int(step.config.get("seed", pipeline.run.seed)),
            reasoning_effort=raw_effort,
            quantization=str(raw_quant) if raw_quant is not None else None,
        )
    except ValueError as exc:
        raise ActuatorRefusal(
            f"Step {step.id!r} (harness_adapter, engine=mlx): {exc} Nothing was run.",
            code="refused",
        ) from None
    env_spec = str(step.config.get("environment") or rec_tf.get("environment") or "").strip()
    if env_spec.startswith("env:"):
        from actuator.probes.envs import load_environment

        try:
            load_environment(env_spec)
        except Exception as exc:  # noqa: BLE001
            raise ActuatorRefusal(
                f"Step {step.id!r} (harness_adapter, engine=mlx): unknown local environment "
                f"{env_spec!r} ({exc}). Nothing was run.",
                code="refused",
            ) from None


def _refuse_before_spending_with_compat(
    recipe: ApplianceRecipe | PipelineRecipe,
    *,
    processes: int | None = None,
    has_reflection_lm: bool = False,
    harness_versions: Mapping[str, str] | None = None,
    export_mode: str | None = None,
) -> tuple[list[str], CompatReport, Any]:
    """Run all pre-spend refusal checks once and return ``(recipe_compat_warnings, compat_report, rl_compat_report)``."""
    # Accept a wrapper with `.recipe` attribute if passed by older callers.
    if not isinstance(recipe, (ApplianceRecipe, PipelineRecipe)) and hasattr(recipe, "recipe"):
        recipe = recipe.recipe

    # Agent tasks where Actuator does not run their containers: said first, as nothing else
    # about the recipe can make them run here.
    from actuator.recipes.stages import agent_tasks_refusal, is_local_mlx_harness_step

    platform_refusal = agent_tasks_refusal(recipe)
    if platform_refusal is not None:
        raise platform_refusal

    if isinstance(recipe, PipelineRecipe):
        if recipe.model is not None:
            hub_source(recipe.model)
        from actuator.recipes.hardware import hardware_recipe_refusal

        hw_refusal = hardware_recipe_refusal(recipe)
        if hw_refusal is not None:
            raise hw_refusal
        # Known from the recipe alone, so before the compatibility check reads any task set.
        _refuse_unpinned_harnesses(recipe, list(recipe.enabled_steps()))
        group_judge_warnings = _check_group_judge_refusals(recipe)
        _validate_task_synth_placeholders(recipe)
        compat_report = _check_compat_and_refuse(
            recipe,
            has_reflection_lm=has_reflection_lm,
            export_mode=export_mode,
        )
        parent_out = Path(recipe.report)
        seen_task_synth = False
        seen_acl_filter = False
        seen_company_brain = False
        seen_swarm_filter = False
        for step in recipe.enabled_steps():
            if step.kind == "task_synth":
                seen_task_synth = True
                continue
            if step.kind == "acl_filter":
                seen_acl_filter = True
                continue
            if step.kind == "company_brain":
                seen_company_brain = True
                continue
            if step.kind == "swarm_filter":
                seen_swarm_filter = True
                continue
            if step.recipe and (step.kind in TRAINING_RECIPE_KINDS or step.kind == "coopt"):
                placeholder_synth_dir = (
                    Path("__task_synth__")
                    if (seen_task_synth and _step_uses_task_synth_placeholder(step))
                    else None
                )
                placeholder_acl_path = (
                    Path("__acl_filter__")
                    if (seen_acl_filter and _step_uses_acl_filter_placeholder(step))
                    else None
                )
                placeholder_cb_path = (
                    Path("__company_brain__")
                    if (seen_company_brain and _step_uses_company_brain_placeholder(step))
                    else None
                )
                placeholder_cb_skills_dir = (
                    Path("__company_brain_skills__")
                    if (seen_company_brain and _step_uses_company_brain_skills_placeholder(step))
                    else None
                )
                placeholder_swarm_path = (
                    Path("__swarm_filter__")
                    if (seen_swarm_filter and _step_uses_swarm_filter_placeholder(step))
                    else None
                )
                is_local_mlx = step.kind == "harness_adapter" and is_local_mlx_harness_step(
                    step, top_harness=recipe.harness
                )
                if is_local_mlx:
                    _validate_local_mlx_harness_step_config(recipe, step)
                step_recipe = _compile_pipeline_step_recipe(
                    recipe,
                    step,
                    parent_out=parent_out,
                    synthesized_tasks_dir=placeholder_synth_dir,
                    acl_filtered_path=placeholder_acl_path,
                    company_brain_dataset_path=placeholder_cb_path,
                    company_brain_skill_cards_dir=placeholder_cb_skills_dir,
                    swarm_filtered_path=placeholder_swarm_path,
                )
                if is_local_mlx:
                    step_recipe = step_recipe.model_copy(
                        update={
                            "transform": step_recipe.transform.model_copy(
                                update={"harness": None, "harnesses": ()}
                            )
                        }
                    )
                refuse_before_spending(
                    step_recipe,
                    processes=processes,
                    has_reflection_lm=has_reflection_lm,
                    harness_versions=recipe.harness_versions,
                )
            elif not step.recipe and step.kind == "cartridge":
                placeholder_synth_dir = (
                    Path("__task_synth__")
                    if (seen_task_synth and _step_uses_task_synth_placeholder(step))
                    else None
                )
                placeholder_acl_path = (
                    Path("__acl_filter__")
                    if (seen_acl_filter and _step_uses_acl_filter_placeholder(step))
                    else None
                )
                placeholder_cb_path = (
                    Path("__company_brain__")
                    if (seen_company_brain and _step_uses_company_brain_placeholder(step))
                    else None
                )
                placeholder_cb_skills_dir = (
                    Path("__company_brain_skills__")
                    if (seen_company_brain and _step_uses_company_brain_skills_placeholder(step))
                    else None
                )
                placeholder_swarm_path = (
                    Path("__swarm_filter__")
                    if (seen_swarm_filter and _step_uses_swarm_filter_placeholder(step))
                    else None
                )
                step_recipe = _compile_pipeline_step_recipe(
                    recipe,
                    step,
                    parent_out=parent_out,
                    synthesized_tasks_dir=placeholder_synth_dir,
                    acl_filtered_path=placeholder_acl_path,
                    company_brain_dataset_path=placeholder_cb_path,
                    company_brain_skill_cards_dir=placeholder_cb_skills_dir,
                    swarm_filtered_path=placeholder_swarm_path,
                )
                refuse_before_spending(
                    step_recipe,
                    processes=processes,
                    has_reflection_lm=has_reflection_lm,
                    harness_versions=recipe.harness_versions,
                )
            elif (
                not step.recipe
                and step.config.get("vocab_adapt") is not None
                and (step.kind in TRAINING_RECIPE_KINDS or step.kind in ("coopt", "trace_sft"))
            ):
                placeholder_synth_dir = (
                    Path("__task_synth__")
                    if (seen_task_synth and _step_uses_task_synth_placeholder(step))
                    else None
                )
                placeholder_acl_path = (
                    Path("__acl_filter__")
                    if (seen_acl_filter and _step_uses_acl_filter_placeholder(step))
                    else None
                )
                placeholder_cb_path = (
                    Path("__company_brain__")
                    if (seen_company_brain and _step_uses_company_brain_placeholder(step))
                    else None
                )
                placeholder_cb_skills_dir = (
                    Path("__company_brain_skills__")
                    if (seen_company_brain and _step_uses_company_brain_skills_placeholder(step))
                    else None
                )
                step_recipe = _compile_pipeline_step_recipe(
                    recipe,
                    step,
                    parent_out=parent_out,
                    synthesized_tasks_dir=placeholder_synth_dir,
                    acl_filtered_path=placeholder_acl_path,
                    company_brain_dataset_path=placeholder_cb_path,
                    company_brain_skill_cards_dir=placeholder_cb_skills_dir,
                )
                refuse_before_spending(
                    step_recipe,
                    processes=processes,
                    has_reflection_lm=has_reflection_lm,
                    harness_versions=recipe.harness_versions,
                    export_mode=step_recipe.export_mode,
                )
            elif step.kind == "trace_sft" and step.recipe:
                has_upstream_traces = any(
                    isinstance(ref, StageArtifactRef) and ref.artifact == "traces"
                    for ref in step.inputs.values()
                )
                has_cfg_traces = bool(step.config.get("traces") or step.config.get("source"))
                body_copy = dict(step.recipe)
                tr_copy = dict(body_copy.get("transform") or {})
                tr_copy.setdefault("kind", "sft")
                if (has_upstream_traces or has_cfg_traces) and not tr_copy.get("dataset"):
                    tr_copy["dataset"] = "upstream-traces"
                body_copy["transform"] = tr_copy
                step_for_val = step.model_copy(update={"recipe": body_copy})
                step_recipe = _compile_pipeline_step_recipe(
                    recipe, step_for_val, parent_out=parent_out
                )
                refuse_before_spending(
                    step_recipe,
                    processes=processes,
                    has_reflection_lm=has_reflection_lm,
                    harness_versions=recipe.harness_versions,
                )
            elif step.kind in ("forge", "triaxis") and step.recipe:
                body_copy = dict(step.recipe)
                tr_copy = dict(body_copy.get("transform") or {})
                if not tr_copy.get("dataset") and not tr_copy.get("environment"):
                    tr_copy["dataset"] = "upstream-forge"
                body_copy["transform"] = tr_copy
                step_for_val = step.model_copy(update={"recipe": body_copy})
                step_recipe = _compile_pipeline_step_recipe(
                    recipe, step_for_val, parent_out=parent_out
                )
                refuse_before_spending(
                    step_recipe,
                    processes=processes,
                    has_reflection_lm=has_reflection_lm,
                    harness_versions=recipe.harness_versions,
                )
        return group_judge_warnings, compat_report, None

    for name in (
        recipe.model,
        recipe.tokenizer,
        recipe.trainer_settings.chat_template,
        resolve_distill_teacher(recipe.transform.teacher_model, recipe.model),
        *((recipe.transform.teacher_models or {}).values()),
    ):
        if name is not None:
            hub_source(name)

    _refuse_unmeasurable_checks(recipe)
    _refuse_unrunnable_document(recipe, processes)
    rl_compat_report = refuse_incompatible(recipe, processes=processes)
    for harness_name in dict.fromkeys(
        (*((recipe.transform.harness,) if recipe.transform.harness else ()), *recipe.transform.harnesses)
    ):
        reason = harness_runnable_refusal(
            str(harness_name), (harness_versions or {}).get(str(harness_name))
        )
        if reason is not None:
            raise ActuatorRefusal(
                f"{reason} Nothing was run.", code="refused", facts={"harness": str(harness_name)}
            )
    from actuator.recipes.hardware import hardware_recipe_refusal

    hw_refusal = hardware_recipe_refusal(recipe)
    if hw_refusal is not None:
        raise hw_refusal
    _refuse_unrun_on_mac(recipe)
    recipe_compat_warnings = _check_recipe_compat(recipe)
    recipe_compat_warnings.extend(_check_group_judge_refusals(recipe))
    compat_report = _check_compat_and_refuse(recipe, has_reflection_lm=has_reflection_lm)

    transform = recipe.transform
    path = None
    if transform.dataset is not None and transform.dataset not in (
        "local:__task_synth__",
        "local:__acl_filter__",
        "local:__company_brain__",
        "local:__swarm_filter__",
    ):
        path = local_dataset_path(transform.dataset)
        if path is not None and path.is_file():
            _refuse_mismatched_rows(path, transform.dataset, transform.kind)
    refuse_unscorable_rows(recipe, path)

    ctrl = recipe.control_config()
    if (
        ctrl.enabled
        and ctrl.preserve is not None
        and ctrl.preserve.replay_ratio > 0.0
        and ctrl.preserve.replay_dataset
    ):
        local_dataset_path(ctrl.preserve.replay_dataset)
    return recipe_compat_warnings, compat_report, rl_compat_report


def _check_recipe_compat(recipe: ApplianceRecipe) -> list[str]:
    """Run declarative recipe compatibility validation (including ``BLOCKS["train"]``) and return warnings."""
    from actuator.recipes import compat, hardware

    traits = compat.inspect_model_traits(recipe.model, gguf_file=recipe.gguf_file)
    warnings: list[str] = []

    validate_blk = getattr(compat, "validate_block", None)
    if validate_blk is not None:
        settings = recipe.trainer_settings
        blk_opts: dict[str, Any] = {
            "quantization": recipe.quantization,
            "qat_scheme": settings.qat_scheme,
            "qat_warmup_steps": settings.qat_warmup_steps,
            "fp8_training": settings.fp8_training,
            "offload_layers": settings.offload_layers,
            "gradient_checkpointing": (
                recipe.training.gradient_checkpointing if recipe.training is not None else None
            ),
            "engine": settings.engine,
            "method": recipe.transform.kind,
            "kind": recipe.transform.kind,
            "lora": recipe.lora is not None,
            "lora_args": dict(recipe.lora_args),
            "trainer_args": dict(recipe.trainer_args),
            "engine_args": dict(recipe.engine_args),
            "export_mode": recipe.export_mode,
            "packing": settings.packing,
            "distill_on_policy": settings.distill_on_policy,
            "route_flagged": settings.route_flagged,
            "use_vllm": settings.use_vllm,
            "vllm": bool(settings.use_vllm),
            "vllm_mode": settings.vllm_mode,
            "training": recipe.training.model_dump(exclude_none=True) if recipe.training is not None else {},
            "transform": recipe.transform.model_dump(exclude_none=True),
            "control": dict(recipe.control or {}),
            "export": recipe.export.model_dump(exclude_none=True) if recipe.export is not None else {},
        }
        blk_report = validate_blk("train", traits, options=blk_opts)
        if blk_report.state == "incompatible":
            blk_report.raise_if_incompatible()
        warnings.extend(issue.message for issue in blk_report.issues if issue.state == "degraded")

    fn = getattr(compat, "validate_recipe_compatibility", None)
    if fn is not None:
        allow_custom = bool(getattr(recipe.export, "allow_custom_runtime", False))
        compat_report = fn(
            recipe,
            host_kind=hardware.detect().kind,
            model_traits=traits,
            allow_custom_runtime=allow_custom,
        )
        compat_report.raise_if_blocked()
        warnings.extend(finding.message for finding in compat_report.warnings)
        return list(dict.fromkeys(warnings))

    # Standalone fallback when compat.validate_recipe_compatibility is not present:
    ctrl = recipe.control_config()
    if ctrl.enabled and ctrl.preserve is not None and ctrl.preserve.project_conflicts:
        kl_active = ctrl.preserve.kl_coef > 0.0 or ctrl.adaptive_kl is not None
        if not kl_active:
            raise ActuatorRefusal(
                "A-GEM gradient conflict projection (control.preserve.project_conflicts: true) "
                "requires an active retain or KL anchor (kl_coef > 0 or adaptive_kl). "
                "Enable --preserve-kl or --adaptive-kl, or set project_conflicts: false.",
                code="incompatible_block",
            )
    return warnings


def mac_cannot(recipe: ApplianceRecipe) -> list[tuple[str, str, str, str]]:
    """What ``recipe`` asks that the general engine makes and the Mac engine cannot
    (``adapters.mlx.MLX_CANNOT``), as ``adapters.mlx.mlx_refusal`` takes it, each named by its
    recipe key: the canary in the one-process check (the only check that reads it, on any
    engine); a training control; scoring probe packs while it trains; keeping the best checkpoint
    or stopping early; and, in the one-process check, a probe pack named beside the held-back
    examples (a run judged on the saved file scores packs on any engine)."""
    from actuator.adapters.mlx import MLX_CANNOT, mlx_cannot_check

    asked: list[tuple[str, str, str, str]] = []
    if recipe.canary_suites and recipe.eval_mode == "fast":
        label = (
            "canary: true"
            if recipe.canary_suites == ("general",)
            else f"canary: {','.join(recipe.canary_suites)}"
        )
        asked.append((MLX_CANNOT["canary"], label, "remove", "canary"))
    if recipe.safety_audit and recipe.eval_mode == "fast":
        asked.append(("run the safety calibration check", "safety_audit: true", "remove", "safety_audit"))
    if recipe.epistemic and recipe.eval_mode == "fast":
        asked.append(("run the epistemic calibration check", "epistemic: true", "remove", "epistemic"))
    control = recipe.control_config()
    for part in ("safety", "preserve", "adaptive_kl"):
        if control.enabled and getattr(control, part) is not None:
            key = f"control.{part}"
            asked.append((MLX_CANNOT[part], key, "remove", key))
    if recipe.eval_mode == "fast":
        asked += [
            (mlx_cannot_check(probe), probe, "remove", probe)
            for probe in dict.fromkeys(recipe.probes)
            if is_pack(probe)
        ]
    if recipe.probe_scores is not None:
        asked.append((MLX_CANNOT["probe_scores"], "probe_scores", "remove", "probe_scores"))
    settings = recipe.trainer_settings
    if settings.select_best:
        key = "training.select_best"
        asked.append((MLX_CANNOT["select_best"], f"{key}: true", "remove", key))
    if settings.early_stopping_patience is not None:
        key = "training.early_stopping_patience"
        shown = f"{key}: {settings.early_stopping_patience}"
        asked.append((MLX_CANNOT["early_stopping_patience"], shown, "remove", key))
    # mlx-lm-lora's GRPO adds transform.reward's functions together, scales them within each
    # group and takes no teacher (adapters.mlx.mlx_rewards): how scores are combined, limited
    # or scaled otherwise, or a teacher's guidance, is made by the general engine alone.
    transform = recipe.transform
    if transform.kind == "grpo":
        if transform.reward_combinator:
            key = "transform.reward_combinator"
            asked.append(("combine the scores the way you chose", key, "remove", key))
        if transform.rubric_mode == "veto":
            key = "transform.rubric_mode"
            asked.append(("let a judge only take points away", f"{key}: veto", "remove", key))
        if transform.reward_normalization not in (None, "group"):
            key = "transform.reward_normalization"
            shown = f"{key}: {transform.reward_normalization}"
            asked.append(("scale the rewards other than within each group", shown, "remove", key))
        if transform.teacher_model and (transform.teacher_weight or 0.0) > 0.0:
            key = "transform.teacher_model"
            asked.append(("take guidance from a teacher model", key, "remove", key))
    return asked


def _refuse_unrun_on_mac(recipe: ApplianceRecipe) -> None:
    """A requested check or control is made or refused, never dropped: a recipe naming the Mac
    engine is refused before anything is downloaded where it asks for what the general engine
    makes and that engine cannot (:func:`mac_cannot`). ``actuator run``'s own flags are refused
    as typed before this (``cli/_main._refuse_typed_on_mac``); ``actuator train`` chooses the
    general engine for them where it chooses the engine (``recipes/train._engine``)."""
    if _engine(recipe) != "mlx":
        return
    from actuator.adapters.mlx import mlx_refusal

    asked = mac_cannot(recipe)
    if asked:
        raise FlowError(
            mlx_refusal(asked, engine="Remove training.engine: mlx", ends="Nothing was run.")
        )


def unmade_check(
    recipe: ApplianceRecipe,
    *,
    canary_as: str | None = None,
    mode_as: str | None = None,
    safety_as: str | None = None,
    epistemic_as: str | None = None,
) -> str | None:
    """What ``recipe`` asks of its check that the check it makes does not do, as the sentence
    that refuses it, else ``None``: a requested check is made or refused, never dropped. The
    general-skills canary named as a check, which no check scores (it is asked for by itself,
    ``canary: true``); the canary, safety calibration audit, or epistemic calibration check beside
    a mode that does not score it (:func:`actuator.eval.spec.eval_unscored`); and an lm-eval task
    beside the default check, which scores held-back examples and probe packs
    (:func:`_run_fast_pipeline`), where the check on the saved model alone makes it
    (``adapters/trl/measure._lm_eval``). Each is named as the recipe writes it, or as typed on
    ``actuator run`` (``canary_as``: ``--canary``; ``mode_as``: ``--eval strict``, ``--no-eval``,
    ...: ``cli/_main._refuse_typed``), with how to leave it out there."""
    probes = list(dict.fromkeys(recipe.probes))
    checks = recipe.eval.checks if recipe.eval is not None else ()
    if CANARY in probes:
        where = "eval.checks" if CANARY in checks else "preserve"
        return canary_as_check(
            where, "remove it, and set canary: true to have the default check make it"
        )
    mode = recipe.eval_mode
    if recipe.canary_suites:
        c_written = canary_as or (
            "canary: true"
            if recipe.canary_suites == ("general",)
            else f"canary: {','.join(recipe.canary_suites)}"
        )
        refusal = canary_unscored(
            c_written,
            mode,
            mode_as or f"eval_mode: {mode}",
            leave_mode=(
                f"Pass --eval fast in place of {mode_as}"
                if mode_as
                else "Pass --eval fast"
                if canary_as
                else "Set eval_mode: fast"
            ),
            leave_canary="leave out --canary" if canary_as else f"remove {c_written}",
        )
        if refusal is not None:
            return refusal
    if recipe.safety_audit:
        s_written = safety_as or "safety_audit: true"
        refusal = eval_unscored(
            "safety calibration check",
            s_written,
            mode,
            mode_as or f"eval_mode: {mode}",
            leave_mode=(
                f"Pass --eval fast in place of {mode_as}"
                if mode_as
                else "Pass --eval fast"
                if safety_as
                else "Set eval_mode: fast"
            ),
            leave_check=f"leave out {safety_as}" if safety_as else "remove safety_audit: true",
        )
        if refusal is not None:
            return refusal
    if recipe.epistemic:
        e_written = epistemic_as or "epistemic: true"
        refusal = eval_unscored(
            "epistemic calibration check",
            e_written,
            mode,
            mode_as or f"eval_mode: {mode}",
            leave_mode=(
                f"Pass --eval fast in place of {mode_as}"
                if mode_as
                else "Pass --eval fast"
                if epistemic_as
                else "Set eval_mode: fast"
            ),
            leave_check=f"leave out {epistemic_as}" if epistemic_as else "remove epistemic: true",
        )
        if refusal is not None:
            return refusal
    tasks = [probe for probe in probes if lm_eval_task(probe) is not None]
    if tasks and mode == "fast":
        from actuator.adapters.mlx import joined

        where = "eval.checks" if set(tasks) <= set(checks) else "preserve"
        one = len(tasks) == 1
        them = "it" if one else "them"
        return (
            f"The check on the saved model (eval_mode: strict) alone makes "
            f"{'an lm-eval task' if one else 'lm-eval tasks'} ({joined(tasks, 'and')}, in "
            f"{where}), and {f'{mode_as} asks for' if mode_as else 'this recipe makes'} the "
            f"default check (eval_mode: fast), which scores held-back examples and probe packs. "
            f"{f'Pass --eval strict in place of {mode_as}' if mode_as else 'Set eval_mode: strict'}"
            f" to have {them} made, or remove {them} from {where}."
        )
    return None


def _refuse_unmeasurable_checks(recipe: ApplianceRecipe) -> None:
    unmade = unmade_check(recipe)
    if unmade is not None:
        is_unscored = recipe.eval_mode != "fast" and (
            bool(recipe.canary_suites) or recipe.safety_audit or recipe.epistemic
        )
        raise FlowError(
            f"{unmade} Nothing was run.",
            code="canary_unscored" if is_unscored else None,
        )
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

    # A check on held-back examples is made wherever the run has examples to hold back: the
    # process that launches the run writes the split before anything is spent
    # (plan_held_out, write_held_out), whatever kind of run it launches. Built-in single-turn
    # env:* environments hold their own task pool that can be split; other environments alone do not.
    asked = asked_check(recipe)
    if (
        asked is not None
        and recipe.transform.dataset is None
        and recipe.transform.kind != "circuit_breaker"
        and not _builtin_env_is_splittable(recipe)
    ):
        raise FlowError(
            f"{asked} judges the trained model on examples held back from its data, and this "
            f"run trains in {recipe.transform.environment} with no examples of its own to hold "
            f"back. Name a dataset of prompts beside it (transform.dataset), or remove that "
            f"check. Nothing was run."
        )

    tasks = sorted(task for task in map(lm_eval_task, probes) if task is not None)
    if tasks and recipe.eval_mode != "none":
        from actuator.eval.harness import task_problem

        for task in tasks:
            problem = task_problem(task)
            if problem is not None:
                raise FlowError(f"{problem} Nothing was run.")


def _refuse_unrunnable_document(recipe: ApplianceRecipe, processes: int | None) -> None:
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

    if recipe.transform.kind == "abliterate":
        raise FlowError(
            f"transform.kind: abliterate removes refusals or calibrates over-refusals via "
            f"`actuator abliterate {recipe.model} --out DIR` (native --engine actuator by default, "
            f"or --engine heretic); a recipe run trains, and has no step that runs refusal surgery. "
            f"Run that command instead. Nothing was run."
        )
    if recipe.transform.kind == "circuit_breaker":
        if recipe.eval_mode == "strict":
            raise FlowError(
                "transform.kind: circuit_breaker cannot run with eval_mode: strict: Circuit "
                "Breaker runs single-process 1x-VRAM representation rerouting and uses in-process "
                "eval_mode: fast (with safety_audit: true / --safety-canary) or eval_mode: none. "
                "Set eval_mode: fast (or eval_mode: none). Nothing was run."
            )
        count = processes if processes is not None else int(os.environ.get("WORLD_SIZE", "1"))
        if count > 1:
            raise FlowError(
                f"transform.kind: circuit_breaker runs in a single process (1x VRAM via "
                f"disable_adapter()) and cannot run across {count} GPUs. Run with --gpus 1 "
                f"(or omit --gpus). Nothing was run."
            )
    if recipe.trainer_settings.resume_from_checkpoint is not None:
        refuse_unresumable(recipe.trainer_settings.resume_from_checkpoint)

    # Development rows for training.select_best, and the split the Mac engine trains from, are
    # written by the run itself when its dataset is not a split (plan_held_out); a split the
    # recipe names already must hold them.
    dataset = recipe.transform.dataset
    parts = split_parts(dataset) if dataset is not None else None
    if recipe.trainer_settings.select_best and parts is not None and "dev" not in parts:
        raise FlowError(
            f"training.select_best keeps the checkpoint scoring best on development rows, "
            f"and transform.dataset ({dataset}) is a split with no development part. Split the "
            f"data again with development rows (actuator data split, or actuator train), name "
            f"the unsplit data, or switch select_best off. Nothing was run."
        )


def _refuse_mismatched_rows(path: Path, spec: str, kind: str) -> None:
    row = _first_row(path, kind)
    if row is None:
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


def refuse_unscorable_rows(recipe: ApplianceRecipe, path: Path | None) -> None:
    """Refuse rows the recipe's reward or built-in environment cannot score, before anything is
    spent; ``path`` is :func:`local_dataset_path` of its dataset. Asked by
    :func:`refuse_before_spending` and by ``actuator run --dry-run``."""
    transform = recipe.transform
    environment = str(transform.environment or "")
    builtin_env = environment if environment.startswith("env:") else None
    if transform.dataset is None:
        if builtin_env is not None:
            _refuse_unscorable_tasks(builtin_env)
        return
    if path is not None and path.is_file():
        for spec in (transform.reward, builtin_env):
            if spec is not None:
                _refuse_ungradable_rows(path, str(spec), transform.kind)
    _refuse_unscorable_rows(transform.dataset, path, (transform.reward, builtin_env))


def _refuse_unscorable_tasks(environment: str) -> None:
    """A built-in environment's own tasks, checked as its rows are (``env:python-exec`` also
    proves here that this computer lets it limit the model's code)."""
    from actuator.probes.envs import load_environment
    from actuator.probes.reward import reward_problem

    problem = reward_problem(environment, load_environment(environment).dataset_rows())
    if problem is not None:
        raise FlowError(f"{problem}. Nothing was run.")


def _refuse_unscorable_rows(
    dataset: str, path: Path | None, specs: tuple[str | None, ...]
) -> None:
    """The rows a built-in environment that checks every row (``env:python-exec``) scores and
    the check of the training file above does not read, checked before any model loads: a
    split's development and held-out files, and a Hub dataset's rows, which the trainer first
    reads after it has loaded the model (``build_trainer``)."""
    import importlib.util

    from actuator.probes.reward import reward_problem, row_checking_environments

    entries = list(
        dict.fromkeys(e for spec in specs if spec for e in row_checking_environments(str(spec)))
    )
    if not entries:
        return
    named: dict[str, Any] = {}
    if path is None:
        if dataset.startswith(("harbor:", "local:")) or importlib.util.find_spec("datasets") is None:
            return  # a task set's tests are its own; without datasets nothing here can train
        from actuator.data.rows import load_hub

        named[dataset] = load_hub(dataset)
    else:
        for name, file in (split_parts(dataset) or {}).items():
            if name != "train":
                lines = file.read_text(encoding="utf-8").split("\n")
                named[str(file)] = [json.loads(line) for line in lines if line.strip()]
    for entry in entries:
        for where, rows in named.items():
            problem = reward_problem(entry, [row for row in rows if isinstance(row, dict)])
            if problem is not None:
                raise FlowError(f"In {where}: {problem}. Nothing was run.")


def _refuse_ungradable_rows(path: Path, reward: str, kind: str) -> None:
    from actuator.probes.reward import reward_problem

    rows = _file_rows(path, kind)
    if rows is None:
        return
    problem = reward_problem(reward, [row for row in rows if isinstance(row, dict)])
    if problem is not None:
        raise FlowError(f"{problem}. Nothing was run.")


def _file_rows(path: Path, kind: str) -> list[Any] | None:
    """The rows of ``transform.dataset``'s local file as the trainer is given them, read by the
    data step's reader for the file's format (``actuator.data.rows.rows_as_trained``, as the
    training engine reads them); ``None`` where it refuses the file, which the training engine
    does in its words before anything is spent."""
    from actuator.data.rows import DataRefusal, rows_as_trained

    try:
        return rows_as_trained(path, kind)[0]
    except DataRefusal:
        return None


def _first_row(path: Path, kind: str) -> dict[str, Any] | None:
    rows = _file_rows(path, kind)
    return rows[0] if rows else None


# ---------------------------------------------------------------------------
# The examples a run holds back, and the split it trains from
# ---------------------------------------------------------------------------


UNPLANNED = object()
"""``run_pipeline``'s ``held`` when its caller made no plan: it makes its own."""

SPLIT_ENV = "ACTUATOR_SPLIT"
"""The training split (its ``train.jsonl``) the launching process wrote for this run
(:func:`write_held_out`), handed to the training it launches, which reads the recipe from its
file again (:func:`run_recipe`)."""

_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


def asked_check(recipe: ApplianceRecipe) -> str | None:
    """What in ``recipe`` asks for a check on examples held back from its own data, as the
    subject of a sentence, or ``None`` when nothing does: ``preserve`` naming ``heldout``, the
    ``eval`` block's ``heldout_fraction``, or a judge (it compares the two models' answers to
    held-back examples). ``eval_mode: none`` asks for none. Where nothing asks, a run still holds
    examples back and judges on them when its data allows (the default verdict), and says why
    where it does not; where something asks and the data cannot give the check, the run is
    refused before anything is spent (:func:`plan_held_out`)."""
    if recipe.eval_mode == "none":
        return None
    if HELDOUT in recipe.probes:
        return "The held-out check the recipe declares (preserve: heldout)"
    if recipe.eval is not None and recipe.eval.heldout_fraction is not None:
        return (
            f"The recipe's check on held-back examples "
            f"(eval.heldout_fraction: {recipe.eval.heldout_fraction:g})"
        )
    if recipe.judge:
        return f"The judge the recipe names ({recipe.judge})"
    return None


@dataclass(frozen=True)
class HeldOut:
    """What a run holds back from its own examples, decided before anything is spent
    (:func:`plan_held_out`) and written into its folder as it starts (:func:`write_held_out`).

    ``rows`` are the examples as the split writes them (the recipe's system prompt in each,
    on-policy distillation's prompts), ``parts`` their indices (``unseen`` empty where nothing is
    held back but the rows still need writing: the Mac engine trains from a split, and a system
    prompt is written into the rows), ``fractions`` the shares asked of :func:`rows.split`;
    ``advisory`` says why nothing is held back where nothing asked for a check. ``rows`` is
    ``None`` where the run trains on its data as given (``advisory`` then says why it makes no
    check). ``deferred``: a Hub dataset a dry run did not read; the run reads it as it starts."""

    source: str
    rows: Any = None
    parts: Mapping[str, list[int]] | None = None
    fractions: Mapping[str, float] | None = None
    advisory: str | None = None
    deferred: bool = False
    write: bool = True

    def counts(self) -> dict[str, int] | None:
        """Examples in each part, and ``copies_set_aside`` (copies of a held-back example,
        neither trained on nor judged); ``None`` where nothing is written."""
        if self.rows is None or self.parts is None:
            return None
        counts = {name: len(indices) for name, indices in self.parts.items()}
        kept = len({i for indices in self.parts.values() for i in indices})
        return {**counts, "rows": len(self.rows.rows), "copies_set_aside": len(self.rows.rows) - kept}


def _effective_reward(recipe: ApplianceRecipe) -> str | None:
    """Reward spec used for held-out GRPO evaluation.

    For built-in ``env:<name>`` runs, combines the environment's own reward with any extra
    ``transform.reward`` declared alongside it so held-out evaluation grades tasks with the
    exact same verifier used during training.
    """
    env_spec = recipe.transform.environment
    reward_spec = recipe.transform.reward
    if env_spec and str(env_spec).strip().lower().startswith("env:"):
        env_part = str(env_spec).strip()
        if not reward_spec:
            return env_part
        entries = [entry.strip() for entry in str(reward_spec).split(",") if entry.strip()]
        if any(
            entry == env_part
            or entry.startswith(f"{env_part}:")
            or entry.startswith(f"{env_part}=")
            for entry in entries
        ):
            return str(reward_spec)
        return f"{env_part},{reward_spec}"
    return reward_spec


def _builtin_env_is_splittable(recipe: ApplianceRecipe) -> bool:
    """Whether ``recipe`` names a single-turn built-in ``env:*`` with enough tasks to split."""
    env_spec = str(recipe.transform.environment or "").strip()
    if not env_spec.lower().startswith("env:"):
        return False
    try:
        from actuator.probes.envs import load_environment

        env = load_environment(env_spec)
    except (ActuatorRefusal, ImportError, KeyError, ValueError):
        return False
    if getattr(env, "multi_turn", False):
        return False
    rows = env.dataset_rows()
    return len(rows) >= heldout_check.MIN_HELDOUT_ROWS * 2


def _plan_builtin_env_heldout(recipe: ApplianceRecipe) -> HeldOut | None:
    """Deterministic train/held-out split over a single-turn built-in ``env:*`` task pool."""
    from actuator.data.cli import SPLIT_DEFAULTS
    from actuator.data.rows import DataRefusal, Validated, distinct_examples, with_system_prompt
    from actuator.data.rows import split as split_rows

    env_spec = str(recipe.transform.environment or "").strip()
    if not env_spec.lower().startswith("env:") or recipe.eval_mode == "none":
        return None
    try:
        from actuator.probes.envs import load_environment

        env = load_environment(env_spec)
    except (ActuatorRefusal, ImportError, KeyError, ValueError):
        return None
    if getattr(env, "multi_turn", False):
        return None
    raw_rows = [dict(row) for row in env.dataset_rows()]
    if not raw_rows:
        return None
    digest = hashlib.sha256(
        json.dumps(raw_rows, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    read = Validated(path=Path(env_spec), sha256=digest, shape="prompt-only", rows=raw_rows)
    if recipe.transform.system_prompt:
        read = with_system_prompt(read, recipe.transform.system_prompt)
    distinct = distinct_examples(read.rows, read.shape)
    declared = recipe.eval.heldout_fraction if recipe.eval is not None else None
    held_n = heldout_check.held_back(distinct, declared)
    floor_note: str | None = None
    if declared is not None and held_n and held_n > round(distinct * declared):
        raw_count = round(distinct * declared)
        floor_note = (
            f"eval.heldout_fraction ({declared:g}) is {raw_count} of {distinct:,} "
            f"distinct tasks, below the {heldout_check.MIN_HELDOUT_ROWS} a verdict needs, "
            f"so {held_n} are held back."
        )
    if held_n == 0 and declared is None and distinct >= heldout_check.MIN_HELDOUT_ROWS * 2:
        held_n = heldout_check.MIN_HELDOUT_ROWS
    if held_n <= 0 or held_n >= distinct:
        return None
    select_best = bool(recipe.trainer_settings.select_best)
    if select_best and distinct >= SELECT_BEST_ROWS:
        dev = SPLIT_DEFAULTS["dev"]
        unseen = held_n / distinct
        n_dev = round(distinct * dev)
        most = (distinct - n_dev - 1) / distinct
        if dev + unseen >= 1.0 or unseen > most:
            unseen = most if most > 0 else SPLIT_DEFAULTS["unseen"]
        fractions = {"dev": dev, "unseen": unseen}
    else:
        fractions = {"dev": 0.0, "unseen": held_n / distinct}
    try:
        cut = split_rows(
            read.rows,
            shape=read.shape,
            seed=recipe.run.seed,
            dev=fractions["dev"],
            unseen=fractions["unseen"],
        )
    except DataRefusal:
        return None
    return HeldOut(
        source=env_spec,
        rows=read,
        parts=cut,
        fractions=fractions,
        advisory=floor_note,
    )


def plan_held_out(recipe: ApplianceRecipe, *, read_hub: bool = True) -> HeldOut | None:
    """What this run holds back from its data, read and cut, with nothing written (``None``:
    the run trains on its dataset as it is named: a split already, no dataset, or a run that
    makes no check and needs no rows written). Every kind of run gets the same split, made by
    the process that launches it: one process or several, any engine, with or without vLLM's
    server, ``eval_mode`` fast or strict.

    Where something asks for a check (:func:`asked_check`) or ``training.select_best`` asks for
    development rows, and the data cannot give them (too few examples, or distinct examples;
    rows the data step cannot read; prompts without answers and no reward to score answers
    with), the run is refused here, before anything is spent, saying why and what to do. Where
    nothing asks, the default check is made when the data allows it and is otherwise skipped,
    the reason kept as ``advisory`` for the plan and the receipt. A check scored by a judge
    outside this computer (a ``judge:`` reward) is made only where something asks for one.

    The rows are read as the method trains them (``validate``'s ``prefer``: the recipe's kind);
    on-policy distillation reads each example's prompt (``rows.prompted``), and its check scores
    the example's own answer where it has one, as ``actuator train`` judges it.
    ``read_hub=False`` (a dry run) leaves a Hub dataset unread (``deferred``)."""
    from actuator.data.rows import (
        DataRefusal,
        clean_chat_template_kwargs,
        distinct_examples,
        prompted,
        supports_per_row_chat_template_kwargs,
        with_system_prompt,
    )
    from actuator.data.rows import split as split_rows

    def _refuse_unsupported_row_ctk(rows_seq: Sequence[Mapping[str, Any]]) -> None:
        settings_local = recipe.trainer_settings
        if supports_per_row_chat_template_kwargs(
            recipe.transform.kind,
            engine=_engine(recipe),
            distill_on_policy=bool(settings_local.distill_on_policy),
        ):
            return
        if any(
            clean_chat_template_kwargs(r.get("chat_template_kwargs"))
            for r in rows_seq
            if isinstance(r, Mapping) and "chat_template_kwargs" in r
        ):
            raise DataRefusal(
                f"Per-row chat_template_kwargs are not consumed during training by "
                f"{recipe.transform.kind!r} on engine {_engine(recipe)!r}, so training and "
                f"held-out evaluation would disagree. Remove the chat_template_kwargs column "
                f"(or set a uniform training.enable_thinking instead).",
                code="unsupported_chat_template_kwargs",
            )

    if recipe.transform.kind in ("mopd", "decision", "router", "cartridge", "reward_head"):
        return None
    dataset = recipe.transform.dataset
    if dataset is None:
        return _plan_builtin_env_heldout(recipe)
    asked = asked_check(recipe)
    settings = recipe.trainer_settings
    select_best = bool(settings.select_best)
    parts = split_parts(dataset)
    if parts is not None:
        from actuator.data.rows import validate as validate_rows

        try:
            train_part = validate_rows(Path(parts["train"]), prefer=recipe.transform.kind)
            _refuse_unsupported_row_ctk(train_part.rows)
        except DataRefusal as exc:
            if exc.code in ("invalid_chat_template_kwargs", "unsupported_chat_template_kwargs"):
                raise
        _refuse_unframed_split(recipe, Path(parts["train"]))
        if asked is not None and not parts["unseen"].read_text(encoding="utf-8").strip():
            raise FlowError(
                f"{asked} judges the trained model on examples held back from its data, and "
                f"the split it names ({dataset}) holds none back. Split the data again with a "
                f"share held back, name the unsplit data, or remove that check. Nothing was run."
            )
        return None
    if select_best and recipe.eval_mode == "none":
        raise FlowError(
            "training.select_best keeps the checkpoint scoring best on development rows held "
            "back from the examples, and a run that makes no check (eval_mode: none) holds none "
            "back. Switch one of them off. Nothing was run."
        )
    checks = recipe.eval_mode != "none"
    pre = recipe.pre_flight
    writes = (
        _engine(recipe) == "mlx"
        or bool(recipe.transform.system_prompt)
        # the run's first step reads its training rows from the split (pre_flight)
        or (pre is not None and (pre.check_env or pre.filter_pass_rate is not None))
    )
    local = local_dataset_path(dataset)
    if not checks and not writes:
        if local is not None and local.is_file():
            from actuator.data.rows import validate as validate_rows

            try:
                read = validate_rows(local, prefer=recipe.transform.kind)
                _refuse_unsupported_row_ctk(read.rows)
            except DataRefusal as exc:
                if exc.code in (
                    "invalid_chat_template_kwargs",
                    "unsupported_chat_template_kwargs",
                ):
                    raise
                return None
            total = len(read.rows)
            return HeldOut(
                source=str(local.resolve()),
                rows=read,
                parts={"train": list(range(total)), "unseen": []},
                fractions={"dev": 0.0, "unseen": 0.0},
                write=False,
            )
        return None
    if local is not None and not local.is_file():
        raise FlowError(
            f"transform.dataset: {local} is a folder, not a file of examples. Name the file. "
            f"Nothing was run."
        )
    source = str(local.resolve()) if local is not None else str(dataset)
    if local is None and not read_hub:
        return HeldOut(source=source, deferred=True)
    from actuator.data.rows import hub_validated
    from actuator.data.rows import validate as validate_rows

    kind = recipe.transform.kind
    on_policy = kind == "distill" and bool(settings.distill_on_policy)
    try:
        read = (
            validate_rows(local, prefer=kind)
            if local is not None
            else hub_validated(dataset, prefer=kind)
        )
        _refuse_unsupported_row_ctk(read.rows)
        if on_policy:
            read = prompted(read)
        if recipe.transform.system_prompt:
            read = with_system_prompt(read, recipe.transform.system_prompt)
    except DataRefusal as exc:
        if exc.code in ("invalid_chat_template_kwargs", "unsupported_chat_template_kwargs"):
            raise
        reason = str(exc).rstrip(".")
        if asked is not None:
            raise FlowError(
                f"{asked} judges the trained model on examples held back from its data, and the "
                f"examples in {dataset} could not be read to hold some back: {reason}. Fix the "
                f"data, or remove that check. Nothing was run."
            ) from None
        if writes or select_best:
            raise FlowError(f"transform.dataset: {reason}. Nothing was run.") from None
        return HeldOut(
            source=source,
            advisory=(
                f"The examples could not be read to hold some back ({reason}), so this run "
                f"trains on them as they are and makes no check."
            ),
        )

    total = len(read.rows)
    why = _unjudged(recipe, read.shape, asked) if checks else None
    fractions = {"dev": 0.0, "unseen": 0.0}
    cut: dict[str, list[int]] | None = None
    floor_note: str | None = None
    if checks and why is None:
        from actuator.data.cli import SPLIT_DEFAULTS

        declared = recipe.eval.heldout_fraction if recipe.eval is not None else None
        # The split cuts distinct examples (copies of one land on one side), so they are what
        # is counted: heldout.held_back, the rule every route sizes its split by.
        distinct = distinct_examples(read.rows, read.shape)
        held = heldout_check.held_back(distinct, declared)
        if declared is not None and held and held > round(distinct * declared):
            raw_count = round(distinct * declared)
            floor_note = (
                f"eval.heldout_fraction ({declared:g}) is {raw_count} of your {distinct:,} "
                f"distinct examples, below the {heldout_check.MIN_HELDOUT_ROWS} a verdict needs, "
                f"so {held} are held back."
            )
        if select_best:
            if distinct < SELECT_BEST_ROWS:
                raise FlowError(
                    f"training.select_best keeps the checkpoint scoring best on development rows "
                    f"held back from the examples, and transform.dataset ({dataset}) has "
                    f"{distinct} distinct, too few to hold any back: give at least "
                    f"{SELECT_BEST_ROWS}, or switch select_best off. Nothing was run."
                )
            dev = SPLIT_DEFAULTS["dev"]
            # Below MIN_SPLIT_ROWS distinct the rule holds none back for the check; development
            # rows still need a split, which holds back a tenth beside them (judged indeterminate).
            unseen = held / distinct if held else (declared or SPLIT_DEFAULTS["unseen"])
            n_dev = round(distinct * dev)
            most = (distinct - n_dev - 1) / distinct
            if dev + unseen >= 1.0 or unseen > most:
                unseen = most if most > 0 else SPLIT_DEFAULTS["unseen"]
            if round(distinct * unseen) < 1:
                unseen = max(unseen, 1.0 / distinct)
            fractions = {"dev": dev, "unseen": unseen}
        elif held:
            fractions = {"dev": 0.0, "unseen": held / distinct}
        elif declared is not None:  # too few to hold the share back: the split says why
            fractions = {"dev": 0.0, "unseen": declared}
        else:
            copies = f" ({distinct} distinct)" if distinct < total else ""
            why = (
                f"{dataset} has {total} examples{copies}, and holding some back for a verdict "
                f"takes at least {heldout_check.MIN_SPLIT_ROWS} distinct ones"
            )
        if why is None:
            try:
                embed_group_by = (
                    "query"
                    if kind in ("embed", "rerank")
                    and read.rows
                    and all(
                        isinstance(r, Mapping) and str(r.get("query") or "").strip()
                        for r in read.rows
                    )
                    else None
                )
                unseen_frac = fractions["unseen"]
                if embed_group_by is not None:
                    n_groups = len({str(r["query"]).strip() for r in read.rows})
                    if n_groups >= 10 and round(n_groups * unseen_frac) < heldout_check.MIN_HELDOUT_ROWS:
                        unseen_frac = min(0.3, heldout_check.MIN_HELDOUT_ROWS / n_groups)
                cut = split_rows(
                    read.rows,
                    shape=read.shape,
                    seed=recipe.run.seed,
                    dev=fractions["dev"],
                    unseen=unseen_frac,
                    group_by=embed_group_by,
                )
            except DataRefusal:
                distinct = distinct_examples(read.rows, read.shape)
                why = (
                    f"its {total} examples hold {distinct} distinct ones, too few to hold "
                    f"some back and train on the rest"
                    if distinct < total
                    else f"its {total} examples are too few to hold some back and train on the rest"
                )
    if why is not None:
        if asked is not None or select_best:
            what = asked or "training.select_best (development rows to choose the best checkpoint)"
            remedy = (
                "Name a reward (transform.reward), give examples with answers, or remove that "
                "check."
                if why == _NO_REWARD
                else "Add examples, or remove that check to train on all of them without one."
            )
            raise FlowError(
                f"{what} needs examples held back from the data, and {why}. {remedy} "
                f"Nothing was run."
            )
        advisory = (
            f"No check: {why}, so this run trains on all of its examples and cannot say whether "
            f"the model improved."
        )
        if not writes:
            return HeldOut(source=source, advisory=advisory)
        return HeldOut(
            source=source,
            rows=read,
            parts={"train": list(range(total)), "unseen": []},
            fractions={"dev": 0.0, "unseen": 0.0},
            advisory=advisory,
        )
    if cut is None:  # no check (eval_mode none), the rows written for the engine or the prompt
        cut = {"train": list(range(total)), "unseen": []}
    return HeldOut(source=source, rows=read, parts=cut, fractions=fractions, advisory=floor_note)


_NO_REWARD = (
    "the check scores the model's answers to its prompts with the recipe's reward, and the "
    "examples are prompts without answers and the recipe names no reward"
)


def _unjudged(recipe: ApplianceRecipe, shape: str, asked: str | None) -> str | None:
    """Why the held-out check has nothing it may score on rows of ``shape``, or ``None``: prompts
    without answers judged by a reward the recipe does not name, and a reward that calls a judge
    outside this computer where nothing asked for a judged check (it is paid for by the call)."""
    if shape in ("decision", "router-traces") or recipe.transform.kind in (
        "decision",
        "router",
        "cartridge",
        "reward_head",
    ):
        return None
    metric = heldout_check.PAIRWISE if recipe.transform.kind == "reward" else heldout_check.METRICS[shape]
    if metric != "reward" or recipe.transform.environment:
        return None
    if recipe.transform.reward is None:
        return _NO_REWARD
    outside = _outside_judges(recipe.transform.reward)
    if outside and asked is None:
        return (
            f"the check would score the model's answers with {', '.join(outside)}, a service "
            f"outside this computer that is paid by the call, and nothing in the recipe asks for "
            f"a judged check"
        )
    return None


def _outside_judges(spec: str | None, *, pairwise: bool = False) -> list[str]:
    """The judges ``spec`` calls outside this computer, each as ``model at host``: a ``judge:``
    reward's entries (``probes.judge``), or with ``pairwise`` the pairwise judge
    (``eval.judge_llm``), whose endpoint is not this computer's own."""
    import urllib.parse

    if not spec:
        return []
    found: list[tuple[str, str]] = []
    if pairwise:
        from actuator.eval.judge_llm import parse_judge_spec as pairwise_spec

        config = pairwise_spec(spec)
        found.append((config.model or spec, config.base_url))
    else:
        from actuator.probes.judge import parse_judge_spec

        for entry in spec.split(","):
            entry = entry.strip()
            if entry.startswith("judge:group:"):
                from actuator.probes.group_judge import parse_group_judge_spec

                config = parse_group_judge_spec(entry)
                found.append((config.model, config.base_url))
            elif entry.startswith("judge:"):
                config = parse_judge_spec(entry)
                found.append((config.model, config.base_url))
    out = []
    for model, url in found:
        if str(url).startswith("cli://"):
            cli_name = str(url).removeprefix("cli://")
            label = model if model and model != f"cli:{cli_name}" else f"cli:{cli_name}"
            out.append(f"{label} via local CLI subscription")
            continue
        host = urllib.parse.urlparse(url).hostname or url
        if host not in _LOOPBACK:
            out.append(f"{model} at {host}")
    return out


def check_summary(recipe: ApplianceRecipe, held: HeldOut | None) -> list[str]:
    """What the run will judge, in plain sentences, for a dry run: on how many held-back
    examples (``held``, :func:`plan_held_out`; else the split the recipe names), or why it makes
    no check."""
    dataset = recipe.transform.dataset
    if recipe.eval_mode == "none":
        return ["No check: the recipe turns checks off (eval_mode: none)."]
    if dataset is None and held is None:
        return [
            (
                f"No check: this run trains in {recipe.transform.environment}, which holds no "
                f"examples of its own to hold back."
            )
        ]
    if held is not None and held.deferred:
        declared = recipe.eval.heldout_fraction if recipe.eval is not None else None
        share = (
            f"{declared:.0%} of its distinct examples (at least {heldout_check.MIN_HELDOUT_ROWS})"
            if declared is not None
            else f"a tenth of its distinct examples (from {heldout_check.MIN_HELDOUT_ROWS} to "
            f"{heldout_check.MAX_ROWS})"
        )
        return [
            (
                f"Judged: as it starts, the run reads {dataset} and holds back {share}, then "
                f"judges the trained model against the original on up to "
                f"{heldout_check.MAX_ROWS} of them; data that cannot give that check is refused "
                f"then, before training."
            )
        ]
    counts = held.counts() if held is not None else None
    if counts is None:
        parts = split_parts(dataset)
        if parts is None:
            return [held.advisory] if held is not None and held.advisory else []
        from actuator.data.jsonl import iter_jsonl_lines

        unseen = sum(1 for _ in iter_jsonl_lines(parts["unseen"].read_text(encoding="utf-8")))
        total = None
    else:
        unseen, total = counts.get("unseen", 0), counts["rows"]
    if not unseen:
        return [held.advisory] if held is not None and held.advisory else ["No check."]
    judged = min(unseen, heldout_check.MAX_ROWS)
    of = f" of its {total:,} examples" if total is not None else ""
    copies = counts.get("copies_set_aside") if counts is not None else 0
    aside = (
        f" ({copies:,} repeated example{'s' if copies != 1 else ''} set aside, so each is judged "
        f"once)"
        if copies
        else ""
    )
    on = "all of them" if judged == unseen else f"{judged} of them"
    summary_lines = [
        (
            f"Judged: the run holds back {unseen:,}{of}{aside} and judges the trained model "
            f"against the original on {on}."
        )
    ]
    if held is not None and held.advisory:
        summary_lines.append(held.advisory)
    return summary_lines


def outside_calls(
    recipe: ApplianceRecipe, held: HeldOut | None, *, judged: int | None = None
) -> list[str]:
    """One plain sentence for each service outside this computer the run calls (a judge, paid
    by the call): what is called and about how many times, training and judging apart. The plan
    says them before the run (``cli._main._plan``, the dry run, the app's preview). ``judged``:
    the held-back examples judged, where the caller knows them (the preview's split counts)."""
    said: list[str] = []
    settings = recipe.trainer_settings
    rewards = _outside_judges(recipe.transform.reward)
    if rewards and recipe.transform.kind in ("grpo", "es", "sdpo"):
        if recipe.transform.kind == "es":
            from actuator.recipes.schema import ESSection

            es_cfg = recipe.transform.es or ESSection()
            per_step = es_cfg.population_size * es_cfg.batch_size * es_cfg.n_samples
        else:
            per_step = int(settings.per_device_train_batch_size or 1) * int(
                settings.gradient_accumulation_steps or 1
            )
        steps = recipe.budget.steps if recipe.budget is not None else None
        if steps is None and held is not None and held.parts is not None and recipe.budget:
            from actuator.recipes.schema import steps_for_epochs

            steps, _ = steps_for_epochs(
                len(held.parts["train"]),
                int(recipe.budget.epochs or 1),
                kind=recipe.transform.kind,
                batch=int(settings.per_device_train_batch_size or 1),
                accumulation=int(settings.gradient_accumulation_steps or 1),
                trainer_args=recipe.trainer_args,
            )
        how_many = (
            f"about {steps * per_step:,} times (one call for each answer the model writes, "
            f"{per_step} a step for {steps:,} steps)"
            if steps
            else "once for each answer the model writes"
        )
        said.append(f"Training calls {', '.join(rewards)} to score answers, {how_many}.")
    if getattr(recipe, "eval_mode", None) == "none":
        return said
    counts = held.counts() if held is not None else None
    up_to = held is not None and held.deferred  # a Hub dataset not read yet: at most MAX_ROWS
    if counts is not None:
        unseen = counts.get("unseen", 0)
    elif up_to:
        unseen = heldout_check.MAX_ROWS
    else:  # the split the recipe names, or none
        parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
        from actuator.data.jsonl import iter_jsonl_lines

        unseen = (
            0
            if parts is None
            else sum(1 for _ in iter_jsonl_lines(parts["unseen"].read_text(encoding="utf-8")))
        )
    judged = min(unseen, heldout_check.MAX_ROWS) if judged is None else judged
    if rewards and judged and recipe.eval_mode != "none":
        samples = recipe.evaluation.samples if recipe.evaluation is not None else 1
        about = "up to" if up_to else "about"
        said.append(
            f"Judging the result calls {', '.join(rewards)} {about} {2 * judged * samples:,} "
            f"times (each of {about} {judged} held-back prompts, {samples} answer(s) each, for "
            f"the original model and for yours)."
        )
    pairwise = _outside_judges(recipe.judge, pairwise=True) if recipe.judge else []
    if pairwise and recipe.eval_mode != "none":
        explicit_cap = (
            recipe.eval.generation_samples
            if recipe.eval is not None and recipe.eval.generation_samples is not None
            else None
        )
        if explicit_cap is not None:
            said.append(
                f"The judge calls {', '.join(pairwise)} about {2 * explicit_cap} times "
                f"(each of {explicit_cap} held-back examples, both answers shown in both orders)."
            )
        else:
            said.append(
                f"The judge calls {', '.join(pairwise)} twice per held-back example "
                f"(both answers shown in both orders across the full held-out set)."
            )
    return said


def _refuse_unframed_split(recipe: ApplianceRecipe, train: Path) -> None:
    """Refuse a recipe's ``transform.system_prompt`` that the split it names does not carry: the
    rows are trained and judged as the split wrote them, and the data step writes the system
    prompt into them (``rows.with_system_prompt``), recording it in ``split.json``."""
    wanted = recipe.transform.system_prompt
    if not wanted:
        return
    try:
        record = json.loads((train.parent / "split.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    written = record.get("system_prompt") if isinstance(record, dict) else None
    if written != wanted:
        how = "with another system prompt" if written else "without a system prompt"
        raise FlowError(
            f"transform.system_prompt is set, and the split this recipe names ({train}) was "
            f"written {how}, so its examples do not carry it. Name the unsplit data (the run "
            f"writes the system prompt into each example), or remove transform.system_prompt. "
            f"Nothing was run."
        )


def write_held_out(
    recipe: ApplianceRecipe,
    held: HeldOut | None,
    run_dir: Path,
    *,
    processes: int | None = None,
) -> tuple[ApplianceRecipe, str | None]:
    """Write ``held`` (:func:`plan_held_out`) as the data step's split in ``run_dir/data`` and
    return the recipe that trains on its training part, with the advisory; the recipe as it is
    where nothing is written. A deferred plan is read and cut first. Then the run's first step
    (:func:`pre_flight`), where the recipe asks for it: here, so every route (one process or
    several) checks the environment and chooses its examples before anything loads to train."""
    if held is not None and held.deferred:
        held = plan_held_out(recipe)
    if held is None:
        return pre_flight(recipe, run_dir, processes=processes), None
    if not held.write or held.rows is None:
        return pre_flight(recipe, run_dir, processes=processes), held.advisory
    from actuator.data.rows import write_split

    folder = Path(run_dir) / "data"
    embed_group_by = (
        "query"
        if recipe.transform.kind in ("embed", "rerank")
        and held.rows.rows
        and all(
            isinstance(r, Mapping) and str(r.get("query") or "").strip()
            for r in held.rows.rows
        )
        else None
    )
    write_split(
        held.rows,
        held.parts,
        folder,
        source=held.source,
        seed=recipe.run.seed,
        fractions=dict(held.fractions or {}),
        system_prompt=recipe.transform.system_prompt,
        group_by=embed_group_by,
    )
    recipe = with_split(recipe, folder / "train.jsonl", processes=processes)
    return pre_flight(recipe, run_dir, processes=processes, fresh=True), held.advisory


PRE_FLIGHT_FILE = "pre_flight.json"
"""What the run's first step found (:func:`pre_flight`), in the run's folder: the environment
check's report and the record of the examples kept; the receipt carries it."""

PRE_FLIGHT_SCHEMA = "actuator.pre-flight/v1"
UNFILTERED_TRAIN = "train.unfiltered.jsonl"
"""The training part as written, beside the kept rows (``train.jsonl``) a run's example choice
(``pre_flight.filter_pass_rate``) trains on."""

_FILTER_SETTINGS = ("model", "reward", "env", "samples", "min_pass", "max_pass", "max_new_tokens",
                    "enable_thinking", "seed")


def pre_flight_env_spec(recipe: ApplianceRecipe) -> str | None:
    """The environment ``pre_flight.check_env`` checks: ``transform.environment``, else the first
    environment entry (``env:``, ``vf:``, ``harbor:``, ``openenv:``) of ``transform.reward``."""
    if recipe.transform.environment:
        return str(recipe.transform.environment)
    for entry in str(recipe.transform.reward or "").split(","):
        head = entry.split("=", 1)[0].strip()
        if head.startswith(MANAGED_ENV_PREFIXES):
            return head
    return None


def pre_flight_notes(recipe: ApplianceRecipe, held: HeldOut | None = None) -> list[str]:
    """The run's first step in plain sentences, for the plan and the dry run: what it checks,
    and how many answers choosing examples costs (``held``'s training part, else the split's)."""
    section = recipe.pre_flight
    if section is None:
        return []
    said: list[str] = []
    if section.check_env:
        said.append(
            f"Before training, the environment {pre_flight_env_spec(recipe)} is checked on the "
            f"training rows; if it can be gamed or is broken, the run stops there."
        )
    if section.filter_pass_rate is not None:
        low, high = section.filter_pass_rate
        counts = held.counts() if held is not None else None
        prompts = counts.get("train") if counts else None
        parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
        if prompts is None and parts is not None:
            from actuator.data.jsonl import iter_jsonl_lines

            prompts = sum(1 for _ in iter_jsonl_lines(parts["train"].read_text(encoding="utf-8")))
        which = f"each of the {prompts:,} training prompts" if prompts else "each training prompt"
        cost = f" (about {prompts * section.filter_samples:,} answers)" if prompts else ""
        said.append(
            f"Before training, {which} is answered {section.filter_samples} times by "
            f"{recipe.model}{cost}, and only those it solves {low:g} to {high:g} of the time "
            f"are trained on."
        )
    return said


def _local_reward(spec: str | None) -> str | None:
    """``spec`` without its entries that call a judge outside this computer (``judge:``,
    ``rubric:``), which choosing examples never pays for; ``None`` where nothing is left."""
    kept = [
        entry.strip()
        for entry in str(spec or "").split(",")
        if entry.strip() and not entry.strip().lower().startswith(("judge:", "rubric:"))
    ]
    return ",".join(kept) or None


def _jsonl_rows(path: Path) -> list[Any]:
    from actuator.data.jsonl import iter_jsonl_lines

    return [json.loads(line) for line in iter_jsonl_lines(path.read_text(encoding="utf-8"))]


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pre_flight(
    recipe: ApplianceRecipe,
    run_dir: Path,
    *,
    processes: int | None = None,
    fresh: bool = False,
) -> ApplianceRecipe:
    """The run's first step, before anything loads to train (``pre_flight`` in the recipe):
    the environment check (``check_env``: the environment's scoring tried on the person's own
    training rows, refused where it can be gamed or is broken), then the choice of examples
    (``filter_pass_rate``: each training prompt answered ``filter_samples`` times by the run's
    own model and scored by its own environment and reward; the prompts whose pass rate is in
    the band are kept, written as ``run_dir/data/train.jsonl`` beside the rows as written,
    :data:`UNFILTERED_TRAIN`, and the record, ``train.jsonl.filter.json``). The model is freed
    before training loads it. What each found is written to ``run_dir/pre_flight.json``.
    ``fresh``: the split was written by this run just now, so its training part is the source.
    Returns the recipe that trains on the kept rows (``budget.epochs`` counted over them)."""
    section = recipe.pre_flight
    if section is None or (not section.check_env and section.filter_pass_rate is None):
        return recipe
    run_dir = Path(run_dir)
    record: dict[str, Any] = {"schema": PRE_FLIGHT_SCHEMA}
    parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
    if parts is not None and fresh is False and section.filter_pass_rate is not None:
        unfiltered = parts["train"].parent / UNFILTERED_TRAIN
        source = unfiltered if _kept_rows_file(parts["train"]) else parts["train"]
    else:
        source = parts["train"] if parts is not None else None
    if section.check_env:
        record["env_check"] = _check_environment(
            recipe,
            train_rows=_jsonl_rows(source) if source is not None else None,
            eval_rows=(
                _jsonl_rows(parts["unseen"])
                if (parts is not None and getattr(recipe, "eval_mode", None) != "none")
                else None
            ),
            run_dir=run_dir,
            record=record,
        )
        _write_pre_flight(run_dir, record)
    if section.filter_pass_rate is not None:
        if parts is None or source is None:
            raise FlowError(
                "pre_flight.filter_pass_rate chooses training prompts from the run's own data, and "
                "this run has no rows written to choose from. Name a file of prompts in "
                "transform.dataset. Nothing was run."
            )
        recipe, record["filter"] = _filter_examples(
            recipe, parts, source, run_dir, processes=processes
        )
        _write_pre_flight(run_dir, record)
    return recipe


def _write_pre_flight(run_dir: Path, record: Mapping[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / PRE_FLIGHT_FILE).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def _kept_rows_file(train: Path) -> bool:
    """Whether ``train`` is the kept rows of an earlier example choice (its record's digest),
    with the rows as written beside it."""
    from actuator.data.generate import filter_record

    try:
        kept = json.loads(filter_record(train).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(kept, dict)
        and (train.parent / UNFILTERED_TRAIN).is_file()
        and kept.get("kept_sha256") == _file_sha256(train)
    )


def check_environment(
    spec: str,
    *,
    tasks: Sequence[Any] | None = None,
    train_rows: Sequence[Any] | None = None,
    eval_rows: Sequence[Any] | None = None,
    max_tasks: int = 8,
    run_cheat_probes: bool = True,
) -> Any:
    """The environment check of ``spec`` (``probes.integrity.run_env_integrity_check``), the
    environment loaded, checked and closed; an OpenEnv server out of reach is refused in plain
    words, not reported as a crash. ``actuator env check`` and ``pre_flight.check_env`` both
    call it."""
    from actuator.adapters.trl.openenv import OpenEnvError
    from actuator.probes.envs import load_environment
    from actuator.probes.integrity import run_env_integrity_check

    env = None
    try:
        env = load_environment(spec)
        return run_env_integrity_check(
            env,
            tasks=tasks,
            train_rows=train_rows,
            eval_rows=eval_rows,
            max_tasks=max_tasks,
            run_cheat_probes=run_cheat_probes,
        )
    except OpenEnvError as exc:
        raise FlowError(
            f"Could not reach the environment {spec}: {exc}. Check its address and that its "
            f"server is running. Nothing was checked."
        ) from None
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                close()


def _check_environment(
    recipe: ApplianceRecipe,
    *,
    train_rows: Sequence[Any] | None,
    eval_rows: Sequence[Any] | None,
    run_dir: Path,
    record: dict[str, Any],
) -> dict[str, Any]:
    """``pre_flight.check_env``: the environment's scoring tried before anything loads to train,
    on the person's training rows as its tasks (its own tasks where the run has no rows), with
    the training rows checked against the held-back ones by the data step's own contamination
    rule. A check that finds it can be gamed or broken refuses the run, its report written first."""
    spec = pre_flight_env_spec(recipe)
    if spec is None:
        raise FlowError(
            "pre_flight.check_env checks the environment that scores the answers, and this "
            "recipe names none (transform.environment, or an env: entry in transform.reward). "
            "Name one, or remove pre_flight.check_env. Nothing was run."
        )
    report = check_environment(
        spec,
        tasks=list(train_rows) if train_rows else None,
        train_rows=train_rows,
        eval_rows=eval_rows,
    )
    said = {"environment": spec, **report.to_dict()}
    if not report.passed:
        record["env_check"] = said
        _write_pre_flight(run_dir, record)
        lines = "\n".join(f"  {line}" for line in report.summary)
        raise FlowError(
            f"pre_flight.check_env: the check of {spec} says {report.verdict}.\n{lines}\n"
            f"Fix the environment's scoring, or remove pre_flight.check_env to train anyway. "
            f"Nothing was trained; the full report is in {run_dir / PRE_FLIGHT_FILE}.",
            facts={"environment": spec, "verdict": report.verdict},
        )
    return said


def _filter_examples(
    recipe: ApplianceRecipe,
    parts: Mapping[str, Path],
    source: Path,
    run_dir: Path,
    *,
    processes: int | None,
) -> tuple[ApplianceRecipe, dict[str, Any]]:
    """``pre_flight.filter_pass_rate``: the training prompts the run's own model solves at a
    rate inside the band, kept as ``run_dir/data/train.jsonl``. A split the recipe names outside
    the run's folder is copied in first (the person's files are never written); the rows as
    written stay beside the kept ones (:data:`UNFILTERED_TRAIN`). Kept rows of an earlier choice
    with the same settings are used again (``actuator resume``)."""
    from actuator.data.generate import FILTER_TOKENS, filter_record

    section = recipe.pre_flight
    assert section is not None and section.filter_pass_rate is not None
    low, high = section.filter_pass_rate
    settings = recipe.trainer_settings
    folder = run_dir / "data"
    folder.mkdir(parents=True, exist_ok=True)
    train = folder / "train.jsonl"
    unfiltered = folder / UNFILTERED_TRAIN
    if Path(parts["train"]).parent.resolve() != folder.resolve():
        for name, path in parts.items():
            if name != "train":
                shutil.copy2(path, folder / f"{name}.jsonl")
        shutil.copy2(Path(parts["train"]).parent / "split.json", folder / "split.json")
        shutil.copy2(source, unfiltered)
        train.unlink(missing_ok=True)
    elif source.resolve() == train.resolve():
        train.replace(unfiltered)
    wanted = {
        "model": recipe.model,
        "reward": _local_reward(recipe.transform.reward),
        "env": recipe.transform.environment,
        "samples": section.filter_samples,
        "min_pass": low,
        "max_pass": high,
        "max_new_tokens": settings.max_length or FILTER_TOKENS,
        "enable_thinking": settings.enable_thinking,
        "seed": recipe.run.seed,
    }
    kept_file = filter_record(train)
    try:
        earlier = json.loads(kept_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        earlier = None
    if (
        isinstance(earlier, dict)
        and train.is_file()
        and earlier.get("kept_sha256") == _file_sha256(train)
        and earlier.get("source_sha256") == _file_sha256(unfiltered)
        and all(earlier.get(key) == wanted[key] for key in _FILTER_SETTINGS)
    ):
        print(
            f"Examples: using the {earlier.get('kept')} of {earlier.get('of')} chosen before "
            f"with these settings.",
            flush=True,
        )
        return with_split(recipe, train, processes=processes), {**earlier, "reused": True}
    train.unlink(missing_ok=True)
    kept_file.unlink(missing_ok=True)
    if wanted["reward"] is None and wanted["env"] is None:
        raise FlowError(
            "pre_flight.filter_pass_rate scores each answer on this computer, and the recipe's "
            "only scoring calls a judge outside it, which choosing examples does not pay for. "
            "Add an environment or a reward that runs here, or remove "
            "pre_flight.filter_pass_rate. Nothing was run."
        )
    print(
        f"Examples: answering each training prompt {section.filter_samples} times with "
        f"{recipe.model} to keep those it solves {low:g} to {high:g} of the time ...",
        flush=True,
    )
    # In a process of its own, which hands every byte of GPU memory back as it exits, before
    # the training or the measuring process loads the model again.
    spec_file, outcome_file = folder / ".filter-spec.json", folder / ".filter-outcome.json"
    outcome_file.unlink(missing_ok=True)
    spec_file.write_text(
        json.dumps(
            {
                "data": str(unfiltered),
                "outcome": str(outcome_file),
                "model": recipe.model,
                "reward": wanted["reward"],
                "env": wanted["env"],
                "samples": section.filter_samples,
                "out": str(train),
                "min_pass": low,
                "max_pass": high,
                "enable_thinking": settings.enable_thinking,
                "max_new_tokens": wanted["max_new_tokens"],
                "max_length": settings.max_length,
                "seed": recipe.run.seed,
                "quantization": recipe.quantization,
                "batch_size": recipe.evaluation.batch if recipe.evaluation is not None else None,
            }
        ),
        encoding="utf-8",
    )
    child = subprocess.run(
        [sys.executable, "-m", "actuator.data.generate", str(spec_file)],
        stdin=subprocess.DEVNULL,
        env={
            key: value
            for key, value in os.environ.items()
            if key not in _DISTRIBUTED_ENVIRONMENT and not key.startswith(_DISTRIBUTED_PREFIXES)
        },
        check=False,
    )
    try:
        outcome = json.loads(outcome_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        outcome = None
    finally:
        spec_file.unlink(missing_ok=True)
        outcome_file.unlink(missing_ok=True)
    if not isinstance(outcome, dict):
        ended = (
            f"was stopped from outside it (signal {-child.returncode}; most often the computer "
            f"ran out of memory)"
            if child.returncode < 0
            else f"ended with an error (exit {child.returncode}); its output is above"
        )
        raise ActuatorDefect(f"Choosing the examples (pre_flight.filter_pass_rate) {ended}.")
    if "refused" in outcome:
        record = outcome.get("refusal") or {}
        advice = (
            " Widen the band, or remove pre_flight.filter_pass_rate to train on every prompt."
            if outcome.get("data")
            else ""
        )
        raise FlowError(
            f"pre_flight.filter_pass_rate: {str(outcome['refused']).rstrip('.')}.{advice} "
            f"Nothing was trained.",
            code=record.get("code"),
            facts=record.get("facts"),
            remedies=record.get("remedies", ()),
        )
    kept = outcome["record"]
    kept = {
        **kept,
        "source_sha256": _file_sha256(unfiltered),
        "kept_sha256": _file_sha256(train),
    }
    kept_file.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
    print(
        f"Examples: kept {kept['kept']:,} of {kept['of']:,} prompts (left out: never solved "
        f"{kept['dropped_all_fail']:,}, always solved {kept['dropped_all_pass']:,}, solved at "
        f"another rate {kept['dropped_out_of_band']:,}, not scored {kept['dropped_unscored']:,}).",
        flush=True,
    )
    return with_split(recipe, train, processes=processes), kept


def with_split(
    recipe: ApplianceRecipe, train: Path, *, processes: int | None = None
) -> ApplianceRecipe:
    """``recipe`` training on ``train``, a split's training part, its ``budget.epochs``, where it
    declares them, counted again over that part's rows (on ``processes``, else ``WORLD_SIZE``):
    what the run trains on is the training part, not the whole dataset."""
    updates: dict[str, Any] = {
        "transform": recipe.transform.model_copy(update={"dataset": str(train)})
    }
    budget = recipe.budget
    if budget is not None and budget.epochs is not None:
        from actuator.recipes.schema import steps_for_epochs

        from actuator.data.jsonl import iter_jsonl_lines

        settings = recipe.trainer_settings
        lines = list(iter_jsonl_lines(train.read_text(encoding="utf-8")))
        try:
            shape = json.loads((train.parent / "split.json").read_text(encoding="utf-8"))["shape"]
        except (OSError, ValueError, KeyError, TypeError):
            shape = None
        steps, _ = steps_for_epochs(
            len(lines),
            int(budget.epochs),
            kind=recipe.transform.kind,
            batch=int(settings.per_device_train_batch_size or 1),
            accumulation=int(settings.gradient_accumulation_steps or 1),
            processes=processes or int(os.environ.get("WORLD_SIZE", "1")),
            shape=shape,
            trainer_args=recipe.trainer_args,
        )
        updates["budget"] = budget.model_copy(update={"steps": steps})
    return recipe.model_copy(update=updates)


def _with_handed_split(recipe: ApplianceRecipe) -> ApplianceRecipe:
    """Inside a launched training stage: the split the launching process wrote
    (:data:`SPLIT_ENV`), which the recipe's file does not name."""
    train = os.environ.get(SPLIT_ENV)
    return recipe if not train else with_split(recipe, Path(train))


# ---------------------------------------------------------------------------
# Reference measurement, download, and subprocess runner (strict & eval tools)
# ---------------------------------------------------------------------------


def _framed_heldout_plan(recipe: ApplianceRecipe) -> dict[str, Any] | None:
    """Delegate to :func:`heldout_check.plan` and uncap generated examples when a judge is set."""
    planned = heldout_check.plan(recipe)
    if (
        planned is not None
        and getattr(recipe, "judge", None)
        and planned.get("shape") != "text"
        and planned.get("metric") != heldout_check.PAIRWISE
    ):
        eval_section = getattr(recipe, "eval", None)
        explicit_cap = (
            getattr(eval_section, "generation_samples", None)
            if eval_section is not None
            else None
        )
        if explicit_cap is None:
            planned = {**planned, "examples": len(planned.get("rows") or ())}
    return planned


def _scorers(recipe: ApplianceRecipe, packs: Mapping[str, ProbePack]) -> dict[str, Any]:
    """What the measurement process scores on the original and the trained model: the packs,
    the held-back examples wherever the run's split holds some (declared in preserve or not, as
    the one-process path judges them), and the lm-eval tasks."""
    probes = dict.fromkeys(recipe.probes)
    planned = (
        _framed_heldout_plan(recipe)
        if recipe.transform.dataset is not None and recipe.eval_mode != "none"
        else None
    )
    if planned is None and recipe.transform.dataset is not None and asked_check(recipe):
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
            "generation": "measure, batched, 13",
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
    run_dir: Path | None, fetched: dict[str, tuple[int, int]], total: int | None
) -> Callable[[str, int, int], None] | None:
    if run_dir is None:
        return None
    lock = threading.Lock()
    last = [time.monotonic()]

    def on_bytes(role: str, done: int, bars_total: int) -> None:
        with lock:
            fetched[role] = (done, bars_total)
            if time.monotonic() - last[0] >= 1:
                last[0] = time.monotonic()
                _phase(run_dir, "download", "started", _summed(fetched, total))

    return on_bytes


def _summed(fetched: Mapping[str, tuple[int, int]], total: int | None) -> tuple[int, int]:
    done = sum(done for done, _ in fetched.values())
    if total is None:  # not told up front: the bars' own, which grow as each file starts
        return done, sum(bars_total for _, bars_total in fetched.values())
    return min(done, total), total


def _models(recipe: ApplianceRecipe) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = [("model", recipe.model)]
    teacher = resolve_distill_teacher(recipe.transform.teacher_model, recipe.model)
    if teacher and teacher != recipe.model:
        out.append(("teacher", teacher))
    for tid, spec in sorted((recipe.transform.teacher_models or {}).items()):
        if spec and spec != recipe.model:
            out.append((f"teacher:{tid}", spec))
    return out


def _download_detail(recipe: ApplianceRecipe) -> str:
    return ", ".join(
        f"{model} (local folder)"
        if Path(hub_source(model)[0]).expanduser().exists()
        else f"{model} in cache"
        for _role, model in _models(recipe)
    )


def _weights(recipe: ApplianceRecipe, *, role: str = "model") -> tuple[str, ...]:
    from actuator.adapters.trl.methods import HF_WEIGHTS

    if role == "model" and getattr(recipe, "gguf_file", None):
        from actuator.compress._gguf_contracts import expand_gguf_shard_patterns

        return expand_gguf_shard_patterns(str(recipe.gguf_file))
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import MLX_WEIGHTS

        return MLX_WEIGHTS
    return HF_WEIGHTS


def _download_total(recipe: ApplianceRecipe) -> int | None:
    from actuator.adapters.trl.methods import snapshot_bytes

    seen: dict[str, tuple[str, ...]] = {}
    for role, model in _models(recipe):
        seen.setdefault(model, _weights(recipe, role=role))
    sizes = [snapshot_bytes(model, patterns) for model, patterns in seen.items()]
    return None if None in sizes else sum(size or 0 for size in sizes)


def download(
    recipe: ApplianceRecipe, *, on_bytes: Callable[[str, int, int], None] | None = None
) -> None:
    """Fetch pinned model (and optional teacher) files into the local Hub cache."""
    from actuator.adapters.trl.methods import pinned_snapshot

    for role, model in _models(recipe):
        try:
            report = None if on_bytes is None else functools.partial(on_bytes, role)
            pinned_snapshot(model, _weights(recipe, role=role), on_bytes=report)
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


def download_phase(recipe: ApplianceRecipe, run_dir: Path | None) -> None:
    """The run's ``download`` phase in ``phases.jsonl``: a ``started`` row, at most one more a
    second while bytes arrive (:func:`_byte_rows`), then ``done``, each with ``bytes_done`` and
    ``bytes_total`` (both 0 where everything was on disk already) around :func:`download`, which
    fetches the model and teacher (offline, reads the cache alone) and says a failure plainly.
    ``bytes_total`` is told before the first row (:func:`_download_total`) and kept, and
    ``bytes_done`` never falls nor passes it; where the total cannot be told it is the
    library's own, which grows as each file starts.
    Every run that trains has it once, before ``train``, in the one process that downloads:
    :func:`measure_reference` (strict, and a launch that measures the original first), the fast
    and no-evaluation paths of :func:`run_pipeline`, and a launch with no evaluation
    (``cli/launch``), whose training processes then read the cache.
    A stop while it fetches, where the stop is a SIGTERM raised by ``cli/launch.stops_on_sigterm``
    (the command line and the Job API's cancel on Linux and macOS), ends the transfers under way
    first (``cli/launch.first_on_sigterm`` with ``methods.abort_fetch``, which says what it cannot
    end): the run then ends in seconds and the library removes its part-written files, where the
    run used to go on downloading until the files it had started were whole or it was killed. On
    Windows the Job API ends a job's processes at once, which leaves those files."""
    from actuator.adapters.trl.methods import abort_fetch
    from actuator.cli.launch import first_on_sigterm

    fetched: dict[str, tuple[int, int]] = {}
    total = None if run_dir is None else _download_total(recipe)
    _phase(run_dir, "download", "started", (0, total or 0))
    with first_on_sigterm(abort_fetch):
        download(recipe, on_bytes=_byte_rows(run_dir, fetched, total))
    _phase(run_dir, "download", "done", _summed(fetched, None) if total is None else (total, total))


def _bind_original_sources(recipe: ApplianceRecipe) -> ApplianceRecipe:
    if recipe.original_sources:
        return recipe
    from actuator.adapters.trl.methods import HF_WEIGHTS, source_binding

    if getattr(recipe, "gguf_file", None):
        from actuator.compress._gguf_contracts import expand_gguf_shard_patterns

        model_weights: Sequence[str] = expand_gguf_shard_patterns(str(recipe.gguf_file))
    elif _engine(recipe) == "mlx":
        from actuator.adapters.mlx import MLX_WEIGHTS as model_weights
    else:
        model_weights = HF_WEIGHTS
    teacher_weights = HF_WEIGHTS if _engine(recipe) != "mlx" else model_weights

    model = source_binding(recipe.model, model_weights)
    by_locator = {recipe.model: model}

    def binding(spec: str, source_weights: Sequence[str] = ()) -> dict[str, str]:
        found = by_locator.get(spec)
        if found is None:
            found = source_binding(spec, source_weights)
            by_locator[spec] = found
        return {**found, "declared": spec}

    teacher = resolve_distill_teacher(recipe.transform.teacher_model, recipe.model)
    sources = {
        "model": model,
        "tokenizer": binding(recipe.tokenizer or recipe.model),
        **(
            {"chat_template": binding(recipe.trainer_settings.chat_template)}
            if recipe.trainer_settings.chat_template is not None
            else {}
        ),
        **({"teacher": binding(teacher, teacher_weights)} if teacher is not None else {}),
        **(
            {
                f"teacher:{tid}": binding(spec, teacher_weights)
                for tid, spec in sorted(recipe.transform.teacher_models.items())
            }
            if recipe.transform.teacher_models
            else {}
        ),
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
    download_phase(recipe, run_dir)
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


def _heldout_reward_spec(recipe: ApplianceRecipe) -> str | None:
    return _effective_reward(recipe)


def _reference(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: dict[str, Any],
    **fields: Any,
) -> Reference:
    scores, heldout = _scored(_heldout_reward_spec(recipe), packs, scorers, measured)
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
    completions = (
        tuple(str(text) for text in raw.get("completions") or ())
        if raw["metric"] == "reward"
        else ()
    )
    return scores, HeldoutScore(
        raw["metric"],
        tuple(values),
        tuple(raw.get("answers") or ()),
        passes,
        answers_eos,
        completions,
        answer_tokens=tuple(raw.get("tokens") or ()),
        answer_bytes=tuple(raw.get("bytes") or ()),
        raw_answer_utf8_bytes=tuple(raw.get("raw_answer_utf8_bytes") or ()),
        total_nll_nats=tuple(raw.get("total_nll_nats") or ()),
        was_truncated=tuple(bool(x) for x in (raw.get("was_truncated") or ())),
        row_bpb=tuple(raw.get("row_bpb") or ()),
        tokenizer_fingerprint=raw.get("tokenizer_fingerprint"),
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
    from actuator.adapters.trl.appliance import appliance_device, appliance_dtype

    device = appliance_device(recipe)
    dtype = appliance_dtype(recipe)  # declared, else float32 on a processor slow in bfloat16
    return device, ("float32" if dtype is None and device == "mps" else dtype)


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def _has_shared_storage_views(model: Any) -> bool:
    """Return True when ``model`` holds zero-copy shared vLLM weights or narrowed storage views."""
    if getattr(model, "_actuator_shared_vllm", None) is not None:
        return True
    params_fn = getattr(model, "parameters", None)
    if not callable(params_fn):
        return False
    try:
        for param in params_fn():
            untyped = getattr(param, "untyped_storage", None)
            if not callable(untyped):
                continue
            nbytes = int(untyped().nbytes())
            exact = int(param.numel()) * int(param.element_size())
            if nbytes != exact or int(param.storage_offset()) != 0:
                return True
    except Exception:  # noqa: BLE001
        return False
    return False


def materialize_shared_state_dict(model: Any) -> dict[str, Any]:
    """Build a safetensors-safe ``state_dict`` for models aliasing fused vLLM storage.

    Copies only tensors whose underlying storage is larger than ``numel * element_size``,
    offset/non-contiguous, or aliased by another retained key via ``.detach().to("cpu", copy=True)``
    (allocating zero GPU memory). Discards duplicate tied ``lm_head.weight`` cleanly so
    ``safetensors`` never raises ``RuntimeError: Some tensors share memory``.
    """
    import torch

    raw_state: dict[str, Any] = model.state_dict()
    cfg = getattr(model, "config", None)
    tied = bool(getattr(cfg, "tie_word_embeddings", False))

    embed_tensor: Any = None
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        try:
            emb_mod = get_emb()
            embed_tensor = getattr(emb_mod, "weight", None)
        except Exception:  # noqa: BLE001
            embed_tensor = None
    if not isinstance(embed_tensor, torch.Tensor):
        for cand_key in ("model.embed_tokens.weight", "transformer.wte.weight", "embed_tokens.weight"):
            cand = raw_state.get(cand_key)
            if isinstance(cand, torch.Tensor):
                embed_tensor = cand
                break

    embed_sig: tuple[int, int, Any] | None = None
    if isinstance(embed_tensor, torch.Tensor):
        embed_sig = (
            int(embed_tensor.data_ptr()),
            int(embed_tensor.numel()),
            embed_tensor.dtype,
        )

    out: dict[str, Any] = {}
    seen_ptrs: set[int] = set()
    for key, value in raw_state.items():
        if not isinstance(value, torch.Tensor):
            out[key] = value
            continue
        if (
            tied
            and key == "lm_head.weight"
            and embed_sig is not None
            and (int(value.data_ptr()), int(value.numel()), value.dtype) == embed_sig
        ):
            continue
        storage = value.untyped_storage()
        storage_ptr = int(storage.data_ptr())
        nbytes = int(storage.nbytes())
        exact_bytes = int(value.numel()) * int(value.element_size())
        needs_copy = (
            nbytes != exact_bytes
            or int(value.storage_offset()) != 0
            or not value.is_contiguous()
            or (storage_ptr != 0 and storage_ptr in seen_ptrs)
        )
        if needs_copy:
            out[key] = value.detach().to("cpu", copy=True)
        else:
            out[key] = value.detach()
            if storage_ptr != 0:
                seen_ptrs.add(storage_ptr)
    return out


def save_model_and_tokenizer(source: tuple[Any, Any], path: Path) -> None:
    """Save model weights (sharded at 5 GB) and tokenizer/processor to *path*."""
    model, tokenizer = source
    save_params = inspect.signature(model.save_pretrained).parameters
    adapter = "save_embedding_layers" in save_params
    chosen: dict[str, Any] = {"save_embedding_layers": False} if adapter else {}
    if not adapter and _has_shared_storage_views(model) and "state_dict" in save_params:
        chosen["state_dict"] = materialize_shared_state_dict(model)
    model.save_pretrained(path, max_shard_size="5GB", **chosen)
    tokenizer.save_pretrained(path)


def _keep_adapter(saved: Path, target: Path, tokenizer: Any) -> None:
    target.mkdir(parents=True, exist_ok=False)
    for name in _ADAPTER_FILES:
        shutil.copy2(saved / name, target / name)
    tokenizer.save_pretrained(target)


def _maybe_export_recipe_gguf(
    recipe: ApplianceRecipe,
    gate: Any,
    run_dir: Path,
    export: dict[str, Any],
) -> dict[str, Any]:
    """Run configured post-training GGUF export when ``recipe.export.format == 'gguf'``.

    Strictly respects ``gate.blocks_export`` and ``export['performed']``. Merges LoRA adapters
    into a temporary 16-bit staging folder before invoking :func:`actuator.actuators.quantize.gguf`
    and records the resulting GGUF files under ``export['gguf']``.
    """
    export_cfg = getattr(recipe, "export", None)
    if export_cfg is None or str(getattr(export_cfg, "format", "")).strip().lower() != "gguf":
        return export
    if getattr(gate, "blocks_export", False) or not export.get("performed") or not export.get("path"):
        return export
    if export.get("gguf"):
        return export

    from actuator.actuators import quantize

    model_path = Path(str(export["path"]))
    gguf_out = run_dir / "export-gguf"

    quant_spec = getattr(export_cfg, "quant", None)
    types = (
        [t.strip().lower() for t in str(quant_spec).split(",") if t.strip()]
        if quant_spec
        else [quantize.GGUF_DEFAULT]
    )
    target_vram = export_cfg.target_vram
    max_kld = export_cfg.max_kld
    alloc_mode = export_cfg.alloc_mode or "imatrix"
    allocation = export_cfg.allocation
    calibration_mode = export_cfg.calibration_mode or "full"
    calibration_mix = 0.3 if export_cfg.calibration_mix is None else float(export_cfg.calibration_mix)
    context = None if export_cfg.context is None else int(export_cfg.context)
    kv_quant = export_cfg.kv_quant or "f16"
    prune_experts = export_cfg.prune_experts
    trim_vocab = export_cfg.trim_vocab
    allow_custom_runtime = bool(export_cfg.allow_custom_runtime)

    cal_mode_norm = str(calibration_mode).strip().lower()
    explicit_imatrix = export_cfg.imatrix
    wants_calibration = (
        explicit_imatrix is True
        or (
            explicit_imatrix is not False
            and (
                cal_mode_norm in ("assistant-only", "assistant-dense", "assistant-masked")
                or any(
                    x is not None
                    for x in (target_vram, max_kld, allocation, prune_experts, trim_vocab)
                )
            )
        )
    )

    calibration: list[Any] | None = None
    calibration_data: Path | None = None
    if wants_calibration:
        rows_file: Path | None = None
        split_train = run_dir / "data" / "train.jsonl"
        if split_train.is_file():
            rows_file = split_train
        elif recipe.transform.dataset:
            cand = Path(str(recipe.transform.dataset)).expanduser()
            if cand.is_file():
                rows_file = cand
        elif (run_dir / "receipt.json").is_file():
            rows_file = quantize.training_rows(run_dir)

        if rows_file is not None:
            if cal_mode_norm == "assistant-only":
                from actuator.data.rows import validate as validate_rows

                calibration = list(validate_rows(rows_file).rows[: quantize.CALIBRATION_ROWS])
            elif cal_mode_norm in ("assistant-dense", "assistant-masked"):
                calibration_data = rows_file
            else:
                calibration = quantize.calibration_texts(
                    model_path,
                    rows_file,
                    chat=quantize.trained_as_chat(run_dir, rows_file, recipe=recipe),
                )

    merged_staging: Path | None = None
    whole = model_path
    try:
        if quantize.is_adapter(model_path):
            merged_staging = run_dir / ".export-gguf.merged"
            if merged_staging.exists():
                shutil.rmtree(merged_staging)
            whole = quantize.merged(run_dir, model_path, merged_staging, recipe=recipe)

        written = quantize.gguf(
            whole,
            gguf_out,
            types,
            calibration=calibration,
            calibration_data=calibration_data,
            system=recipe.transform.system_prompt,
            judge_run=(
                run_dir
                if (run_dir / "receipt.json").is_file()
                or (run_dir / "data" / "train.jsonl").is_file()
                else None
            ),
            target_vram=target_vram,
            max_kld=max_kld,
            alloc_mode=alloc_mode,
            allocation=allocation,
            calibration_mode=calibration_mode,
            calibration_mix=calibration_mix,
            context=context,
            kv_quant=kv_quant,
            prune_experts=prune_experts,
            trim_vocab=trim_vocab,
            allow_custom_runtime=allow_custom_runtime,
        )
    finally:
        if merged_staging is not None:
            shutil.rmtree(merged_staging, ignore_errors=True)

    updated = dict(export)
    updated["gguf"] = {
        "path": str(gguf_out),
        "files": [str(artifact.path) for _, artifact, _ in written],
        "types": [kind for kind, _, _ in written],
    }
    formats = list(updated.get("formats") or [])
    if "gguf" not in formats:
        formats.append("gguf")
    updated["formats"] = formats
    return updated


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
    return _maybe_export_recipe_gguf(recipe, gate, run_dir, base)


# ---------------------------------------------------------------------------
# Unified 1-process pipeline: run_pipeline()
# ---------------------------------------------------------------------------


def _apply_overrides(
    recipe: ApplianceRecipe,
    *,
    eval_mode: EvalMode | None,
    strict_gate: bool | None,
    export_mode: ExportMode | None,
    canary: bool | str | Sequence[str] | None,
    judge: str | None,
    control: dict[str, Any] | None = None,
    safety_audit: bool | None = None,
    epistemic: bool | None = None,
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
    if safety_audit is not None:
        updates["safety_audit"] = safety_audit
    if epistemic is not None:
        updates["epistemic"] = epistemic
    if judge is not None:
        updates["judge"] = judge
    if control is not None:
        updates["control"] = control
    if not updates:
        return recipe
    updated = recipe.model_copy(update=updates)
    return updated


def early_stopped(recipe: ApplianceRecipe) -> ApplianceRecipe:
    """``recipe`` as ``--early-stop`` asks: TRL's EarlyStoppingCallback on the dev split, which
    keeps the best checkpoint (``training.select_best``), with a patience of 3 evaluations where
    the recipe sets none. Read by the process that launches the run (``cli/_main._cmd_run``) and
    by a training it launches, which reads the recipe file again (:func:`run_recipe`)."""
    from actuator.recipes.schema import TrainingSettings

    training = recipe.training
    if training is None:
        return recipe.model_copy(
            update={"training": TrainingSettings(select_best=True, early_stopping_patience=3)}
        )
    update: dict[str, Any] = {}
    if not training.select_best:
        update["select_best"] = True
    if training.early_stopping_patience is None:
        update["early_stopping_patience"] = 3
    if not update:
        return recipe
    return recipe.model_copy(update={"training": training.model_copy(update=update)})


def run_pipeline(
    recipe: ApplianceRecipe | PipelineRecipe | str | Path,
    *,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    eval_mode: EvalMode | None = None,
    strict_gate: bool | None = None,
    export_mode: ExportMode | None = None,
    canary: bool | str | Sequence[str] | None = None,
    safety_audit: bool | None = None,
    epistemic: bool | None = None,
    judge: str | None = None,
    verbose: bool = False,
    use_cache: bool = True,
    new_run_id: str | None = None,
    held: HeldOut | None | object = UNPLANNED,
) -> PipelineResult:
    """Execute a complete Actuator training + Verdict + export run.

    Default ``eval_mode="fast"`` runs in a single process with in-process before/after
    evaluation (or native MLX ``evaluate_pair`` on Apple Silicon), optional ML-native
    closed-loop control, and fast adapter export. ``eval_mode="strict"`` runs opt-in
    fresh-process exact-artifact certification. ``eval_mode="none"`` trains on 100% of
    rows without evaluation overhead. ``dry_run=True`` validates without writing files.

    When passed a multi-step :class:`PipelineRecipe` (or path declaring ``steps:``),
    delegates to :func:`run_pipeline_recipe`.

    The examples the run holds back are ``held``, the plan its caller made
    (:func:`plan_held_out`, ``None`` where it writes nothing; made here when not given), written
    into the run's folder before anything else is (:func:`write_held_out`).
    """
    loaded = load_recipe_or_pipeline(recipe) if isinstance(recipe, (str, Path)) else recipe
    if isinstance(loaded, PipelineRecipe):
        return run_pipeline_recipe(
            loaded,
            out_dir=out_dir,
            overwrite=overwrite,
            dry_run=dry_run,
            verbose=verbose,
            new_run_id=new_run_id,
            export_mode=export_mode,
        )
    active = _apply_overrides(
        loaded,
        eval_mode=eval_mode,
        strict_gate=strict_gate,
        export_mode=export_mode,
        canary=canary,
        safety_audit=safety_audit,
        epistemic=epistemic,
        judge=judge,
    )
    active = _resolve_auto_lr_recipe(
        active, gpus=max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    )
    target_root = Path(out_dir) if out_dir is not None else Path(active.report)
    planned_dir = target_root / new_run_id if new_run_id else target_root

    validate_document(active)
    refuse_unavailable_engine(active)
    if held is UNPLANNED:
        held = plan_held_out(active, read_hub=not dry_run)
    assert held is None or isinstance(held, HeldOut)

    if dry_run:
        return PipelineResult(
            run_dir=planned_dir,
            verdict="dry_run",
            receipt_path=None,
            artifact_path=None,
            exit_code=EXIT_OK,
            receipt=None,
        )

    from actuator.cli.launch import ensure_persistent_compile_caches

    ensure_persistent_compile_caches()

    from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE, runs_agent_tasks

    if runs_agent_tasks(active):
        from actuator.harness.contracts import (
            DOCKER_UNAVAILABLE_CODE,
            container_runs_refusal,
            container_runtime_refusal,
        )

        platform_reason = container_runs_refusal()
        if platform_reason is not None:
            raise ActuatorRefusal(
                f"{platform_reason} Nothing was run.", code=AGENT_TASKS_PLATFORM_CODE
            )
        runtime_reason = container_runtime_refusal()
        if runtime_reason is not None:
            raise ActuatorRefusal(
                f"{runtime_reason} Nothing was run.", code=DOCKER_UNAVAILABLE_CODE
            )

    if active.transform.kind == "es":
        _refuse_unavailable_es(active)
    elif active.transform.kind in ("embed", "rerank"):
        from actuator.adapters.embed import refuse_unavailable_embed

        refuse_unavailable_embed(active)
    elif active.transform.kind in ("decision", "router", "cartridge", "reward_head"):
        from actuator.adapters.specialist import refuse_unavailable_specialist

        refuse_unavailable_specialist(active)
    elif active.transform.backend == "trl" and _engine(active) != "mlx":
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(active)

    pre = active.pre_flight
    if (held is not None and (held.rows is not None or held.deferred)) or (
        pre is not None and (pre.check_env or pre.filter_pass_rate is not None)
    ):
        refuse_claimed(planned_dir, overwrite=overwrite)  # before its folder is written to
    active, advisory = write_held_out(active, held, planned_dir)
    _ADVISED[:] = [advisory]

    if active.eval_mode == "strict":
        if active.transform.kind in ("embed", "rerank"):
            raise ActuatorRefusal(
                f"transform.kind: {active.transform.kind} does not support eval_mode: strict "
                "(--verify-export); its fast Verdict already evaluates the full model before and "
                "after training on query-grouped held-out splits. Use --eval fast or --no-eval. "
                "Nothing was run."
            )
        if active.transform.kind in ("decision", "router", "cartridge", "reward_head"):
            raise ActuatorRefusal(
                f"transform.kind: {active.transform.kind} does not support eval_mode: strict "
                "(--verify-export); its fast Verdict already evaluates the trained specialist bundle "
                "on an untouched grouped report_fold. Use --eval fast or --no-eval. Nothing was run."
            )
        from actuator.recipes.schema import is_gguf_source

        if is_gguf_source(active.model, active.gguf_file) and active.trainer_settings.gguf_packed is not False:
            # Packed GGUF strict mode trains in-process, exports GGUF LoRA, then runs
            # llama-server --lora paired evaluation via judge_lora_gguf (zero 16-bit base).
            run_dir = claim_run_dir(target_root, new_run_id=new_run_id, overwrite=overwrite)
            (run_dir / PHASES_FILE).write_text("", encoding="utf-8")
            gguf_strict_recipe = active
            if gguf_strict_recipe.export_mode != "lora-gguf" and gguf_strict_recipe.lora is not None:
                gguf_strict_recipe = gguf_strict_recipe.model_copy(update={"export_mode": "lora-gguf"})
            with _pipeline_spend_scope(gguf_strict_recipe, run_dir) as spend_ledger:
                res = _run_fast_pipeline(gguf_strict_recipe, run_dir=run_dir, verbose=verbose)
                _attach_strict_gguf_lora_verdict(gguf_strict_recipe, run_dir, res)
            if spend_ledger is not None and isinstance(res.receipt, dict):
                res.receipt["spend"] = spend_ledger.snapshot()
                if res.receipt_path is not None and res.receipt_path.is_file():
                    write_receipt(run_dir, res.receipt)
            return res
        with _pipeline_spend_scope(active, planned_dir) as spend_ledger:
            res = _run_strict_pipeline(
                active,
                report_root=target_root,
                new_run_id=new_run_id,
                overwrite=overwrite,
                verbose=verbose,
                use_cache=use_cache,
            )
        if spend_ledger is not None and isinstance(res.receipt, dict):
            res.receipt["spend"] = spend_ledger.snapshot()
            if res.receipt_path is not None and res.receipt_path.is_file():
                write_receipt(res.run_dir, res.receipt)
        return res

    run_dir = claim_run_dir(target_root, new_run_id=new_run_id, overwrite=overwrite)
    (run_dir / PHASES_FILE).write_text("", encoding="utf-8")

    with _pipeline_spend_scope(active, run_dir) as spend_ledger:
        if active.eval_mode == "none":
            res = _run_no_eval_pipeline(
                active,
                run_dir=run_dir,
                verbose=verbose,
            )
        else:
            res = _run_fast_pipeline(
                active,
                run_dir=run_dir,
                verbose=verbose,
            )
    if spend_ledger is not None and isinstance(res.receipt, dict):
        res.receipt["spend"] = spend_ledger.snapshot()
        if res.receipt_path is not None and res.receipt_path.is_file():
            write_receipt(run_dir, res.receipt)
    return res


def _resolve_auto_lr_recipe(recipe: ApplianceRecipe, *, gpus: int = 1) -> ApplianceRecipe:
    """Resolve ``training.learning_rate`` via :func:`actuator.recipes.plan.resolve_auto_lr_recipe`."""
    from actuator.recipes.plan import resolve_auto_lr_recipe

    return resolve_auto_lr_recipe(recipe, gpus=gpus)


def _pipeline_budget_proxy(loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec]) -> Any:
    """Resolve a single shared budget target across a multi-step ``PipelineRecipe``."""
    from types import SimpleNamespace

    top_budget = getattr(loaded, "budget", None)
    max_cost = getattr(top_budget, "max_cost_usd", None) if top_budget is not None else None
    gpu_hourly = getattr(top_budget, "gpu_hourly_usd", None) if top_budget is not None else None
    step_caps: list[float] = []
    for s in enabled_steps:
        cfg = s.config or {}
        rec_budget = (s.recipe or {}).get("budget") if isinstance(s.recipe, Mapping) else None
        raw_cap = cfg.get("max_cost_usd")
        if raw_cap is None and isinstance(rec_budget, Mapping):
            raw_cap = rec_budget.get("max_cost_usd")
        if raw_cap is not None and not isinstance(raw_cap, bool):
            step_caps.append(float(raw_cap))
        if gpu_hourly is None:
            raw_gpu = cfg.get("gpu_hourly_usd")
            if raw_gpu is None and isinstance(rec_budget, Mapping):
                raw_gpu = rec_budget.get("gpu_hourly_usd")
            if raw_gpu is not None and not isinstance(raw_gpu, bool):
                gpu_hourly = float(raw_gpu)
    if max_cost is None and step_caps:
        max_cost = min(step_caps)
    if max_cost is None and gpu_hourly is None:
        return None
    return SimpleNamespace(
        budget=SimpleNamespace(max_cost_usd=max_cost, gpu_hourly_usd=gpu_hourly)
    )


@contextlib.contextmanager
def _pipeline_spend_scope(recipe: Any, run_dir: Path | None) -> Any:
    """Bind a :class:`SpendLedger` when ``budget.max_cost_usd`` or ``gpu_hourly_usd`` is configured.

    Reuses an existing active ledger on nested ``run_pipeline`` calls (never resetting a shared
    cap), persists via ``ACTUATOR_SPEND_LEDGER_PATH`` so child processes share ``spend.json``,
    and records only un-metered GPU wall-time non-raising on exit (avoiding double-counting when
    ``SpendLimitTrainerCallback`` already ticked) so ``spend.json`` always writes without masking
    any in-flight exception.
    """
    from actuator.audit.spend import (
        SPEND_LEDGER_PATH_ENV,
        SpendLedger,
        active_spend_ledger,
        use_spend_ledger,
    )

    budget = getattr(recipe, "budget", None) if recipe is not None else None
    max_cost = getattr(budget, "max_cost_usd", None) if budget is not None else None
    gpu_hourly = getattr(budget, "gpu_hourly_usd", None) if budget is not None else None
    existing = active_spend_ledger()
    if existing is not None:
        yield existing
        return
    env_spend_path = os.environ.get(SPEND_LEDGER_PATH_ENV, "").strip()
    if max_cost is None and gpu_hourly is None and not env_spend_path:
        yield None
        return

    target_spend_path: Path | None = (
        Path(env_spend_path)
        if env_spend_path
        else ((run_dir / "spend.json") if run_dir is not None else None)
    )
    ledger = SpendLedger.from_env_or_create(
        max_cost_usd=max_cost,
        gpu_hourly_usd=gpu_hourly,
        ledger_path=target_spend_path,
    )

    prev_spend_env = os.environ.get(SPEND_LEDGER_PATH_ENV)
    if target_spend_path is not None:
        os.environ[SPEND_LEDGER_PATH_ENV] = str(target_spend_path)
    entry_gpu_seconds = ledger.gpu_seconds
    t0 = time.perf_counter()
    with use_spend_ledger(ledger):
        try:
            yield ledger
        finally:
            elapsed = max(0.0, time.perf_counter() - t0)
            eff_gpu_hourly = gpu_hourly if gpu_hourly is not None else ledger.gpu_hourly_usd
            if eff_gpu_hourly is not None and elapsed > 0.0:
                already_metered = max(0.0, ledger.gpu_seconds - entry_gpu_seconds)
                unmetered = max(0.0, elapsed - already_metered)
                if unmetered > 0.0:
                    ledger.record_gpu_seconds(
                        unmetered, gpu_hourly_usd=eff_gpu_hourly, raise_on_exceed=False
                    )
            try:
                if target_spend_path is not None and target_spend_path.parent.is_dir():
                    ledger.write_json(target_spend_path)
                if (
                    run_dir is not None
                    and run_dir.is_dir()
                    and (target_spend_path is None or (run_dir / "spend.json") != target_spend_path)
                ):
                    ledger.write_json(run_dir / "spend.json")
            finally:
                _restore_env(SPEND_LEDGER_PATH_ENV, prev_spend_env)


def _load_es_rows(
    recipe: ApplianceRecipe,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Load training and optional held-out/dev rows for ``run_es_recipe``."""
    from actuator.data.rows import hub_validated, rows_as_trained, validate as validate_rows

    dataset = recipe.transform.dataset
    if dataset is not None:
        parts = split_parts(dataset)
        if parts is not None:
            train_rows = [
                dict(r) for r in rows_as_trained(parts["train"], "es")[0] if isinstance(r, Mapping)
            ]
            eval_rows: list[dict[str, Any]] | None = None
            for part_name in ("unseen", "dev"):
                part_file = parts.get(part_name)
                if (
                    part_file is not None
                    and part_file.is_file()
                    and part_file.read_text(encoding="utf-8").strip()
                ):
                    eval_rows = [
                        dict(r) for r in validate_rows(part_file).rows if isinstance(r, Mapping)
                    ]
                    break
            return train_rows, eval_rows
        local = local_dataset_path(dataset)
        if local is not None and local.is_file():
            train_rows = [
                dict(r) for r in rows_as_trained(local, "es")[0] if isinstance(r, Mapping)
            ]
        else:
            train_rows = [
                dict(r)
                for r in hub_validated(dataset, prefer="es").rows
                if isinstance(r, Mapping)
            ]
        return train_rows, None

    env_spec = str(recipe.transform.environment or "").strip()
    if env_spec.lower().startswith("env:"):
        from actuator.probes.envs import load_environment

        env = load_environment(env_spec)
        return [dict(r) for r in env.dataset_rows() if isinstance(r, Mapping)], None
    return [], None


def _es_opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    return None


def _es_artifact_kind(res: Any) -> str:
    kind = getattr(res, "artifact_kind", None)
    if kind in ("hf_model", "peft_adapter"):
        return str(kind)
    return "peft_adapter" if str(getattr(res, "param_space", "full")) == "lora" else "hf_model"


def _es_training_record(res: Any, recipe: ApplianceRecipe) -> dict[str, Any]:
    """Build the canonical ``training`` receipt block from an :class:`ESRunResult`."""
    summary = dict(getattr(res, "training_summary", None) or {})
    steps = int(getattr(res, "steps_completed", 0))
    es_cfg = recipe.transform.es
    rollout_backend = str(
        getattr(res, "rollout_backend", None)
        or getattr(res, "backend", None)
        or (es_cfg.rollout_backend if es_cfg is not None else "auto")
    )
    param_space = str(
        getattr(res, "param_space", None)
        or (es_cfg.param_space if es_cfg is not None else "full")
    )
    master_weights = str(
        getattr(res, "master_weights", None)
        or (es_cfg.master_weights if es_cfg is not None else "fp32_cpu")
    )
    final_reward = _es_opt_float(getattr(res, "final_reward_mean", None))
    best_reward = _es_opt_float(getattr(res, "best_reward_mean", None))
    peak_vram = _es_opt_float(getattr(res, "peak_vram_gib", None))
    raw_elapsed = getattr(res, "elapsed_seconds", None)
    if raw_elapsed is None:
        raw_elapsed = getattr(res, "elapsed_s", 0.0)
    elapsed_seconds = _es_opt_float(raw_elapsed) or 0.0
    max_steps = (
        recipe.budget.steps
        if recipe.budget is not None and recipe.budget.steps is not None
        else steps
    )
    record: dict[str, Any] = {
        **summary,
        "method": "es",
        "steps": steps,
        "steps_completed": steps,
        "max_steps": max_steps,
        "stopped_early": bool(getattr(res, "stopped_early", False)),
        "rollout_backend": rollout_backend,
        "param_space": param_space,
        "master_weights": master_weights,
        "final_reward_mean": final_reward,
        "best_reward_mean": best_reward,
        "zero_variance_steps": int(getattr(res, "zero_variance_steps", 0)),
        "total_rollouts": int(getattr(res, "total_rollouts", 0)),
        "peak_vram_gib": peak_vram,
        "elapsed_seconds": elapsed_seconds,
    }
    record.setdefault("train_runtime_s", elapsed_seconds)
    metrics = getattr(res, "metrics", None)
    if isinstance(metrics, Mapping) and metrics:
        record["metrics"] = dict(metrics)
    return record


def _export_es_artifact(
    recipe: ApplianceRecipe,
    gate: GateVerdict,
    run_dir: Path,
    es_res: Any,
) -> dict[str, Any]:
    """Promote or hold back an ES-trained full HF model or PEFT adapter."""
    from actuator.actuators.export import inspect_artifact

    out_path = Path(es_res.output_dir)
    if _es_artifact_kind(es_res) == "peft_adapter":
        if gate.blocks_export:
            return {
                "performed": False,
                "formats": [],
                "certified": gate.certified,
                "blocked": True,
                "note": (
                    "EXPORT BLOCKED (--strict-gate): a declared check regressed or failed "
                    f"generation sanity. Kept trained adapter in {ADAPTER_DIR}/."
                ),
            }
        if recipe.export_mode == "adapter" and recipe.transform.merge_back is None:
            target = run_dir / EXPORT_ADAPTER_DIR
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(out_path, target)
            report = inspect_artifact(target, format_name="adapter")
            export_doc: dict[str, Any] = {
                "performed": True,
                "formats": ["adapter"],
                "certified": gate.certified,
                "blocked": False,
                **report.as_dict(),
                "note": (
                    f"saved ES LoRA adapter ({len(report.files)} file(s)) at {report.path}; "
                    f"identity {report.digest}."
                ),
            }
            return _maybe_export_recipe_gguf(recipe, gate, run_dir, export_doc)
        from actuator.actuators import quantize

        merged_dir = run_dir / SCORED_EXPORT
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        quantize.merged(run_dir, out_path, merged_dir, recipe=recipe)
        staged = inspect_artifact(merged_dir)
        if recipe.transform.merge_back is not None:
            staged = _merge_back(recipe, staged, run_dir)
        return export_stage(recipe, gate, run_dir, None, staged)

    staged = inspect_artifact(out_path)
    if recipe.transform.merge_back is not None and not gate.blocks_export:
        staged = _merge_back(recipe, staged, run_dir)
    return export_stage(recipe, gate, run_dir, None, staged)


def _run_es_no_eval(
    recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool
) -> PipelineResult:
    """``eval_mode == 'none'`` for ``transform.kind: es``."""
    from actuator.adapters.es.trainer import run_es_recipe
    from actuator.recipes.schema import ESSection

    stages: list[StageRecord] = []
    download_phase(recipe, run_dir)
    es_cfg = recipe.transform.es or ESSection()
    output_dir = run_dir / (ADAPTER_DIR if es_cfg.param_space == "lora" else SCORED_EXPORT)
    train_rows, _ = _load_es_rows(recipe)
    no_eval_es_cfg = es_cfg.model_copy(update={"eval_every": 0})
    no_eval_recipe = recipe.model_copy(
        update={"transform": recipe.transform.model_copy(update={"es": no_eval_es_cfg})}
    )

    started = time.perf_counter()
    _phase(run_dir, "train", "started")
    es_res = run_es_recipe(
        no_eval_recipe,
        train_rows=train_rows,
        run_dir=run_dir,
        output_dir=output_dir,
        eval_rows=None,
    )
    _phase(run_dir, "train", "done")
    training = _es_training_record(es_res, recipe)
    stages.append(
        StageRecord(
            f"train (es/{training['rollout_backend']})",
            "completed",
            time.perf_counter() - started,
            f"{training['steps_completed']} steps ({training['param_space']}), eval skipped",
        )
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
    _phase(run_dir, "export", "started")
    export = _export_es_artifact(recipe, gate, run_dir, es_res)
    _phase(run_dir, "export", "done")
    stages.append(StageRecord("export + ship-gate", gate.status, 0.0, gate.reason))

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


def _load_es_eval_model(
    model_source: str | Path,
    recipe: ApplianceRecipe,
    *,
    adapter_dir: Path | None = None,
) -> tuple[Any, Any]:
    """Load a model + tokenizer for in-process ES evaluation (PEFT or full weights)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from actuator.adapters.trl.appliance import appliance_device, appliance_dtype, template_source

    device = appliance_device(recipe)
    dtype_name = appliance_dtype(recipe)
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map.get(dtype_name, "auto") if dtype_name else "auto"

    source_str = str(model_source)
    is_local = Path(source_str).expanduser().is_dir()
    repo, revision = (source_str, None) if is_local else hub_source(source_str)
    shared = dict(recipe.model_args)

    tok_source = str(model_source) if is_local else (recipe.tokenizer or recipe.model)
    tok_is_local = Path(tok_source).expanduser().is_dir()
    tok_repo, tok_rev = (tok_source, None) if tok_is_local else hub_source(tok_source)
    tokenizer = AutoTokenizer.from_pretrained(tok_repo, revision=tok_rev, **shared)
    tpl = template_source(recipe)
    if tpl is not None and not is_local:
        tpl_repo, tpl_rev = hub_source(tpl)
        tpl_tok = AutoTokenizer.from_pretrained(tpl_repo, revision=tpl_rev, **shared)
        if getattr(tpl_tok, "chat_template", None):
            tokenizer.chat_template = tpl_tok.chat_template

    load_kwargs: dict[str, Any] = {
        "revision": revision,
        "dtype": torch_dtype,
        **shared,
    }
    if adapter_dir is not None and recipe.quantization == "nf4":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=(
                torch.bfloat16
                if (device == "cuda" and torch.cuda.is_bf16_supported())
                else torch.float16
            ),
        )
        load_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(repo, **load_kwargs)
    if "device_map" not in load_kwargs:
        model = model.to(device)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def _release_eval_vram() -> None:
    """Reclaim host + CUDA memory after callers have cleared their model references."""
    import gc

    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def _run_fast_es(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    heldout_plan: dict[str, Any] | None,
    packs: Mapping[str, ProbePack],
    split_advisory: str | None,
    verbose: bool,
) -> PipelineResult:
    """``eval_mode == 'fast'`` for ``transform.kind: es``.

    - ``param_space == 'lora'``: writes PEFT adapter to ``run_dir / ADAPTER_DIR`` and scores
      baseline vs trained in one model load via ``disable_adapter()`` / ``enable_adapter()``.
    - ``param_space == 'full'``: writes full HF weights to ``run_dir / SCORED_EXPORT`` and scores
      the base model and trained full model sequentially (never calling ``disable_adapter()``),
      or natively via ``adapters.mlx.evaluate_pair`` on Apple Silicon MLX.
    """
    from actuator.adapters.es.trainer import run_es_recipe
    from actuator.audit.shipgate import apply_canary, apply_epistemic, apply_safety_audit
    from actuator.eval.spec import normalize_canary_suites
    from actuator.recipes.schema import ESSection

    stages: list[StageRecord] = []
    es_cfg = recipe.transform.es or ESSection()
    output_dir = run_dir / (ADAPTER_DIR if es_cfg.param_space == "lora" else SCORED_EXPORT)
    train_rows, eval_rows = _load_es_rows(recipe)

    started = time.perf_counter()
    _phase(run_dir, "train", "started")
    es_res = run_es_recipe(
        recipe,
        train_rows=train_rows,
        run_dir=run_dir,
        output_dir=output_dir,
        eval_rows=eval_rows,
    )
    _phase(run_dir, "train", "done")
    training = _es_training_record(es_res, recipe)
    artifact_kind = _es_artifact_kind(es_res)
    reward_note = (
        f", reward {training['final_reward_mean']:.4g}"
        if training["final_reward_mean"] is not None
        else ", stopped before step 1"
    )
    stages.append(
        StageRecord(
            f"train (es/{training['rollout_backend']})",
            "completed",
            time.perf_counter() - started,
            f"{training['steps_completed']} steps ({training['param_space']}){reward_note}",
        )
    )

    canary_suites = normalize_canary_suites(recipe.canary)
    want_general_canary = "general" in canary_suites
    want_science_canary = "science" in canary_suites
    want_safety_audit = bool(recipe.safety_audit) or ("safety" in canary_suites)
    want_epistemic = bool(recipe.epistemic) or want_science_canary
    effective_reward = _effective_reward(recipe)

    baseline_heldout: HeldoutScore | None = None
    trained_heldout: HeldoutScore | None = None
    baseline_scores: dict[str, PackScore] = {}
    trained_scores: dict[str, PackScore] = {}
    final_completions: dict[str, list[str]] = {}
    canary_cmp = None
    science_canary_cmp = None
    safety_audit_res = None
    epistemic_res = None
    judge_verdict = None
    numerics: dict[str, Any] = {}

    use_mlx_eval = (
        (_engine(recipe) == "mlx" or training["rollout_backend"] == "mlx")
        and not packs
        and not want_general_canary
        and not want_science_canary
        and not want_safety_audit
        and not want_epistemic
        and artifact_kind == "hf_model"
    )

    needs_eval = bool(
        heldout_plan is not None
        or packs
        or want_general_canary
        or want_science_canary
        or want_safety_audit
        or want_epistemic
    )

    if needs_eval and use_mlx_eval and heldout_plan is not None:
        from actuator.adapters.mlx import evaluate_pair

        eval_started = time.perf_counter()
        _phase(run_dir, "measure_original", "started")
        _phase(run_dir, "measure_trained", "started")
        base_raw, trained_raw = evaluate_pair(
            recipe.model, heldout_plan, trained_model=Path(es_res.output_dir)
        )
        _phase(run_dir, "measure_original", "done")
        _phase(run_dir, "measure_trained", "done")
        baseline_heldout = _mlx_heldout_score(effective_reward, heldout_plan, base_raw)
        trained_heldout = _mlx_heldout_score(effective_reward, heldout_plan, trained_raw)
        numerics = dict(trained_raw.get("numerics") or {"device": "mps", "dtype": "mlx"})
        stages.append(
            StageRecord(
                "evaluate (mlx native)",
                "measured",
                time.perf_counter() - eval_started,
                f"{baseline_heldout.n} unseen rows scored natively in mlx_lm",
            )
        )
    elif needs_eval:
        from actuator.adapters.trl import measure
        from actuator.adapters.trl.appliance import (
            _slice_science_canary_completions,
            generate_with,
            run_profile,
            thinking_setting,
        )
        from actuator.eval.canary import (
            _eval_generation_guard,
            compare_canary,
            run_canary_in_process,
        )

        eval_batch = recipe.evaluation.batch if recipe.evaluation is not None else 4
        canary_batch = recipe.evaluation.batch if recipe.evaluation is not None else 16
        baseline_canary = None
        trained_canary = None
        baseline_science_canary = None
        trained_science_canary = None
        baseline_epistemic = None
        trained_epistemic = None

        if artifact_kind == "peft_adapter":
            model: Any = None
            tok: Any = None
            try:
                model, tok = _load_es_eval_model(
                    recipe.model, recipe, adapter_dir=Path(es_res.output_dir)
                )
                reading = run_profile(model, recipe.run.seed)
                numerics = {"device": reading.device, "dtype": reading.dtype, "batch_size": eval_batch}
                base_started = time.perf_counter()
                _phase(run_dir, "measure_original", "started")
                if heldout_plan is not None:
                    with _eval_generation_guard(model, enable_cache=True, toggle_adapter=False):
                        baseline_heldout = measure.baseline_in_process(
                            model, tok, heldout_plan, batch_size=eval_batch,
                            reward=effective_reward, seed=recipe.run.seed,
                        )
                if packs:
                    with _eval_generation_guard(model, use_adapter=False, enable_cache=True):
                        base_comp = generate_with(model, tok, packs, profile=reading)
                    baseline_scores = {
                        name: packs[name].score(list(base_comp[name])) for name in packs
                    }
                if want_general_canary:
                    baseline_canary = run_canary_in_process(
                        model, tok, use_adapter=False, batch_size=canary_batch
                    )
                if want_science_canary:
                    from actuator.eval.canary_science import run_science_canary_in_process

                    baseline_science_canary = run_science_canary_in_process(
                        model, tok, use_adapter=False, batch_size=canary_batch
                    )
                if want_epistemic:
                    from actuator.eval.epistemic import run_epistemic_in_process

                    ab_c, gr_c = (
                        _slice_science_canary_completions(baseline_science_canary)
                        if baseline_science_canary is not None
                        else (None, None)
                    )
                    baseline_epistemic = run_epistemic_in_process(
                        model, tok, use_adapter=False, batch_size=canary_batch,
                        abstention_completions=ab_c, grounding_completions=gr_c,
                    )
                _phase(run_dir, "measure_original", "done")
                stages.append(
                    StageRecord(
                        "baseline (in-process)",
                        "measured",
                        time.perf_counter() - base_started,
                        f"{reading.device}/{reading.dtype}, adapter disabled",
                    )
                )

                eval_started = time.perf_counter()
                _phase(run_dir, "measure_trained", "started")
                if heldout_plan is not None:
                    with _eval_generation_guard(model, enable_cache=True, toggle_adapter=False):
                        trained_heldout = measure.trained_in_process(
                            model, tok, heldout_plan, batch_size=eval_batch,
                            reward=effective_reward, seed=recipe.run.seed,
                        )
                if packs:
                    with _eval_generation_guard(model, use_adapter=True, enable_cache=True):
                        final_completions = generate_with(model, tok, packs, profile=reading)
                    trained_scores = {
                        name: packs[name].score(list(final_completions[name])) for name in packs
                    }
                if want_general_canary:
                    trained_canary = run_canary_in_process(
                        model, tok, use_adapter=True, batch_size=canary_batch
                    )
                if want_science_canary:
                    from actuator.eval.canary_science import run_science_canary_in_process

                    trained_science_canary = run_science_canary_in_process(
                        model, tok, use_adapter=True, batch_size=canary_batch
                    )
                if want_epistemic:
                    from actuator.eval.epistemic import run_epistemic_in_process

                    ab_c, gr_c = (
                        _slice_science_canary_completions(trained_science_canary)
                        if trained_science_canary is not None
                        else (None, None)
                    )
                    trained_epistemic = run_epistemic_in_process(
                        model, tok, use_adapter=True, batch_size=canary_batch,
                        abstention_completions=ab_c, grounding_completions=gr_c,
                    )
                if want_safety_audit:
                    from actuator.eval.safety import run_safety_audit

                    with _eval_generation_guard(model, enable_cache=True, toggle_adapter=False):
                        safety_audit_res = run_safety_audit(
                            model, tok, judge_spec=recipe.judge, batch_size=eval_batch,
                            enable_thinking=bool(thinking_setting(recipe)),
                        )
                _phase(run_dir, "measure_trained", "done")
                stages.append(
                    StageRecord(
                        "evaluate (in-process)",
                        "measured",
                        time.perf_counter() - eval_started,
                        f"{reading.device}/{reading.dtype}, ES adapter active",
                    )
                )
            finally:
                model = None
                tok = None
                _release_eval_vram()
        else:
            base_started = time.perf_counter()
            _phase(run_dir, "measure_original", "started")
            base_model: Any = None
            base_tok: Any = None
            base_ok = False
            try:
                base_model, base_tok = _load_es_eval_model(recipe.model, recipe)
                reading = run_profile(base_model, recipe.run.seed)
                numerics = {"device": reading.device, "dtype": reading.dtype, "batch_size": eval_batch}
                if heldout_plan is not None:
                    with _eval_generation_guard(base_model, enable_cache=True, toggle_adapter=False):
                        baseline_heldout = measure.baseline_in_process(
                            base_model, base_tok, heldout_plan, batch_size=eval_batch,
                            reward=effective_reward, seed=recipe.run.seed,
                        )
                if packs:
                    with _eval_generation_guard(base_model, enable_cache=True, toggle_adapter=False):
                        base_comp = generate_with(base_model, base_tok, packs, profile=reading)
                    baseline_scores = {
                        name: packs[name].score(list(base_comp[name])) for name in packs
                    }
                if want_general_canary:
                    baseline_canary = run_canary_in_process(
                        base_model, base_tok, use_adapter=False, batch_size=canary_batch
                    )
                if want_science_canary:
                    from actuator.eval.canary_science import run_science_canary_in_process

                    baseline_science_canary = run_science_canary_in_process(
                        base_model, base_tok, use_adapter=False, batch_size=canary_batch
                    )
                if want_epistemic:
                    from actuator.eval.epistemic import run_epistemic_in_process

                    ab_c, gr_c = (
                        _slice_science_canary_completions(baseline_science_canary)
                        if baseline_science_canary is not None
                        else (None, None)
                    )
                    baseline_epistemic = run_epistemic_in_process(
                        base_model, base_tok, use_adapter=False, batch_size=canary_batch,
                        abstention_completions=ab_c, grounding_completions=gr_c,
                    )
                base_ok = True
            finally:
                if not base_ok or not want_safety_audit:
                    base_model = None
                    base_tok = None
                    _release_eval_vram()
                else:
                    # Offload base_model to CPU so base + trained full weights never
                    # exceed 1x GPU VRAM during paired safety audit.
                    if base_model is not None:
                        base_model = base_model.to("cpu")
                    _release_eval_vram()
            _phase(run_dir, "measure_original", "done")
            stages.append(
                StageRecord(
                    "baseline (base model)",
                    "measured",
                    time.perf_counter() - base_started,
                    f"{numerics.get('device')}/{numerics.get('dtype')}, base full weights",
                )
            )

            eval_started = time.perf_counter()
            _phase(run_dir, "measure_trained", "started")
            trained_model: Any = None
            trained_tok: Any = None
            try:
                trained_model, trained_tok = _load_es_eval_model(Path(es_res.output_dir), recipe)
                t_reading = run_profile(trained_model, recipe.run.seed)
                numerics = {
                    "device": t_reading.device,
                    "dtype": t_reading.dtype,
                    "batch_size": eval_batch,
                }
                if heldout_plan is not None:
                    with _eval_generation_guard(
                        trained_model, enable_cache=True, toggle_adapter=False
                    ):
                        trained_heldout = measure.trained_in_process(
                            trained_model, trained_tok, heldout_plan, batch_size=eval_batch,
                            reward=effective_reward, seed=recipe.run.seed,
                        )
                if packs:
                    with _eval_generation_guard(
                        trained_model, enable_cache=True, toggle_adapter=False
                    ):
                        final_completions = generate_with(
                            trained_model, trained_tok, packs, profile=t_reading
                        )
                    trained_scores = {
                        name: packs[name].score(list(final_completions[name])) for name in packs
                    }
                if want_general_canary:
                    trained_canary = run_canary_in_process(
                        trained_model, trained_tok, use_adapter=True, batch_size=canary_batch
                    )
                if want_science_canary:
                    from actuator.eval.canary_science import run_science_canary_in_process

                    trained_science_canary = run_science_canary_in_process(
                        trained_model, trained_tok, use_adapter=True, batch_size=canary_batch
                    )
                if want_epistemic:
                    from actuator.eval.epistemic import run_epistemic_in_process

                    ab_c, gr_c = (
                        _slice_science_canary_completions(trained_science_canary)
                        if trained_science_canary is not None
                        else (None, None)
                    )
                    trained_epistemic = run_epistemic_in_process(
                        trained_model, trained_tok, use_adapter=True, batch_size=canary_batch,
                        abstention_completions=ab_c, grounding_completions=gr_c,
                    )
                if want_safety_audit and base_model is not None:
                    from actuator.eval.safety import run_safety_audit

                    safety_audit_res = run_safety_audit(
                        trained_model,
                        trained_tok,
                        base_model=base_model,
                        base_tokenizer=base_tok,
                        judge_spec=recipe.judge,
                        batch_size=eval_batch,
                        enable_thinking=bool(thinking_setting(recipe)),
                    )
            finally:
                trained_model = None
                trained_tok = None
                base_model = None
                base_tok = None
                _release_eval_vram()
            _phase(run_dir, "measure_trained", "done")
            stages.append(
                StageRecord(
                    "evaluate (ES full model)",
                    "measured",
                    time.perf_counter() - eval_started,
                    f"{numerics.get('device')}/{numerics.get('dtype')}, ES full weights",
                )
            )

        if baseline_canary is not None and trained_canary is not None:
            canary_cmp = compare_canary(baseline_canary, trained_canary)
        if baseline_science_canary is not None and trained_science_canary is not None:
            from actuator.eval.canary_science import compare_science_canary

            science_canary_cmp = compare_science_canary(
                baseline_science_canary, trained_science_canary
            )
        if baseline_epistemic is not None and trained_epistemic is not None:
            from actuator.eval.epistemic import summarize_epistemic_calibration

            epistemic_res = summarize_epistemic_calibration(
                baseline_epistemic, trained_epistemic
            )

    gate_pairs: dict[str, tuple[Any, Any]] = {}
    if baseline_heldout is not None and trained_heldout is not None:
        gate_pairs[HELDOUT] = (baseline_heldout, trained_heldout)
    for name in packs:
        if name != REFUSALS and name in baseline_scores and name in trained_scores:
            gate_pairs[name] = (baseline_scores[name], trained_scores[name])

    gate = ship_gate(
        gate_pairs,
        strict_gate=recipe.strict_gate,
        decision_log_path=run_dir / "decision.tsv",
        run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
    )
    if canary_cmp is not None:
        gate = apply_canary(gate, canary_cmp)
    if science_canary_cmp is not None:
        gate = apply_canary(
            gate,
            science_canary_cmp,
            probe_name="canary:science",
            domain_label="scientific reasoning/grounding",
        )
    if epistemic_res is not None:
        gate = apply_epistemic(gate, epistemic_res)
    if safety_audit_res is not None:
        gate = apply_safety_audit(gate, safety_audit_res)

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
        json.dumps(final_completions, indent=1), encoding="utf-8"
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
            rows=heldout_plan["rows"],
            alpha=gate.alpha,
        )
    )
    if heldout_block is not None:
        held_label = "4-bit nf4" if recipe.quantization else numerics.get("dtype")
        heldout_block["scored"] = (
            {
                "original": f"{recipe.model} ({held_label}), with ES adapter off",
                "trained": f"the same model with the ES-trained adapter on ({held_label})",
            }
            if artifact_kind == "peft_adapter"
            else {
                "original": f"{recipe.model} ({held_label}), before ES",
                "trained": f"the ES-trained full model ({held_label})",
            }
        )

    if recipe.judge and heldout_block and heldout_block.get("examples"):
        from actuator.eval.judge_llm import evaluate_pairwise

        judge_verdict = evaluate_pairwise(heldout_block["examples"], recipe.judge)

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

    _phase(run_dir, "export", "started")
    export = _export_es_artifact(recipe, gate, run_dir, es_res)
    _phase(run_dir, "export", "done")
    stages.append(StageRecord("export + ship-gate", gate.status, 0.0, gate.reason))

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
        stages=[s.as_dict() for s in stages],
        evidence=evidence,
        packs={name: pack.as_dict() for name, pack in packs.items()},
        export=export,
        training=training,
        heldout=heldout_block,
        data=_data_block(recipe, advisory=split_advisory),
        refusals=_refusals_block(baseline_scores, trained_scores),
        canary=canary_cmp.as_dict() if canary_cmp is not None else None,
        science_canary=(
            science_canary_cmp.as_dict() if science_canary_cmp is not None else None
        ),
        safety_audit=(
            safety_audit_res.as_dict()
            if hasattr(safety_audit_res, "as_dict")
            else (dict(safety_audit_res) if isinstance(safety_audit_res, Mapping) else None)
        ),
        epistemic=(
            epistemic_res.as_dict()
            if hasattr(epistemic_res, "as_dict")
            else (dict(epistemic_res) if isinstance(epistemic_res, Mapping) else None)
        ),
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


def _load_embed_rows(
    recipe: ApplianceRecipe,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Load training and optional held-out rows for ``embed`` / ``rerank`` runs."""
    from actuator.data.rows import hub_validated, rows_as_trained
    from actuator.data.rows import validate as validate_rows

    dataset = recipe.transform.dataset
    kind = recipe.transform.kind
    if dataset is None:
        return [], None
    parts = split_parts(dataset)
    if parts is not None:
        train_rows = [
            dict(r) for r in rows_as_trained(parts["train"], kind)[0] if isinstance(r, Mapping)
        ]
        eval_rows: list[dict[str, Any]] | None = None
        for part_name in ("unseen", "dev"):
            part_file = parts.get(part_name)
            if (
                part_file is not None
                and part_file.is_file()
                and part_file.read_text(encoding="utf-8").strip()
            ):
                eval_rows = [
                    dict(r) for r in validate_rows(part_file, prefer=kind).rows if isinstance(r, Mapping)
                ]
                break
        return train_rows, eval_rows
    local = local_dataset_path(dataset)
    if local is not None and local.is_file():
        train_rows = [
            dict(r) for r in rows_as_trained(local, kind)[0] if isinstance(r, Mapping)
        ]
    else:
        train_rows = [
            dict(r) for r in hub_validated(dataset, prefer=kind).rows if isinstance(r, Mapping)
        ]
    return train_rows, None


def _export_embed_artifact(
    recipe: ApplianceRecipe,
    gate: GateVerdict,
    run_dir: Path,
    res: Any,
) -> dict[str, Any]:
    """Promote or hold back a trained embedding or reranker model / LoRA adapter."""
    from actuator.actuators.export import inspect_artifact

    out_path = Path(res.output_dir)
    if gate.blocks_export:
        return {
            "performed": False,
            "formats": [],
            "certified": gate.certified,
            "blocked": True,
            "note": (
                "EXPORT BLOCKED (--strict-gate): the held-out embedding/reranker check regressed. "
                f"Kept trained weights in {out_path.name}/."
            ),
        }
    if res.artifact_kind == "peft_adapter":
        target = run_dir / EXPORT_ADAPTER_DIR
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(out_path, target)
        report = inspect_artifact(target, format_name="adapter")
        return {
            "performed": True,
            "formats": ["adapter"],
            "certified": gate.certified,
            "blocked": False,
            **report.as_dict(),
            "note": (
                f"saved {res.kind} LoRA adapter ({len(report.files)} file(s)) at {report.path}; "
                f"identity {report.digest}."
            ),
        }
    staged = inspect_artifact(out_path)
    return export_stage(recipe, gate, run_dir, None, staged)


def _run_embed_no_eval(
    recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool
) -> PipelineResult:
    """``eval_mode == 'none'`` for ``transform.kind: embed | rerank``."""
    from actuator.adapters.embed import run_embed_recipe

    stages: list[StageRecord] = []
    download_phase(recipe, run_dir)
    output_dir = run_dir / (
        ADAPTER_DIR if (recipe.lora is not None and recipe.export_mode == "adapter") else SCORED_EXPORT
    )
    train_rows, _ = _load_embed_rows(recipe)
    started = time.perf_counter()
    _phase(run_dir, "train", "started")
    res = run_embed_recipe(
        recipe,
        train_rows=train_rows,
        eval_rows=None,
        run_dir=run_dir,
        output_dir=output_dir,
        eval_mode="none",
        verbose=verbose,
    )
    _phase(run_dir, "train", "done")
    stages.append(
        StageRecord(
            f"train ({res.kind}/{res.loss_name})",
            "completed",
            time.perf_counter() - started,
            f"{res.steps_completed} steps, eval skipped",
        )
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
    export = _export_embed_artifact(recipe, gate, run_dir, res)
    document = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=(),
        export=export,
        training=res.training_summary,
        data=_data_block(recipe),
        pre_flight=_pre_flight_record(recipe, run_dir),
    )
    document["eval_mode"] = "none"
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


def _run_fast_embed(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    heldout_plan: dict[str, Any] | None,
    split_advisory: str | None,
    verbose: bool,
) -> PipelineResult:
    """``eval_mode == 'fast'`` for ``transform.kind: embed | rerank`` with paired Before/After Verdict."""
    from actuator.adapters.embed import run_embed_recipe

    stages: list[StageRecord] = []
    output_dir = run_dir / (
        ADAPTER_DIR if (recipe.lora is not None and recipe.export_mode == "adapter") else SCORED_EXPORT
    )
    train_rows, split_eval_rows = _load_embed_rows(recipe)
    eval_rows = (
        list(heldout_plan["rows"])
        if heldout_plan is not None and heldout_plan.get("rows")
        else split_eval_rows
    )

    started = time.perf_counter()
    _phase(run_dir, "measure_original", "started")
    _phase(run_dir, "train", "started")
    res = run_embed_recipe(
        recipe,
        train_rows=train_rows,
        eval_rows=eval_rows,
        run_dir=run_dir,
        output_dir=output_dir,
        eval_mode="fast",
        verbose=verbose,
    )
    _phase(run_dir, "measure_original", "done")
    _phase(run_dir, "train", "done")
    _phase(run_dir, "measure_trained", "done")

    loss_note = f", loss {res.train_loss:.4g}" if res.train_loss is not None else ""
    stages.append(
        StageRecord(
            f"train ({res.kind}/{res.loss_name})",
            "completed",
            time.perf_counter() - started,
            f"{res.steps_completed} steps{loss_note}",
        )
    )

    gate_pairs: dict[str, tuple[Any, Any]] = {}
    if res.baseline_heldout is not None and res.trained_heldout is not None and res.baseline_heldout.n > 0:
        gate_pairs[HELDOUT] = (res.baseline_heldout, res.trained_heldout)

    gate = ship_gate(
        gate_pairs,
        strict_gate=recipe.strict_gate,
        decision_log_path=run_dir / "decision.tsv",
        run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
    )

    baseline_payload: dict[str, Any] = {
        "eval_mode": "fast",
        "metrics": res.baseline_metrics,
        "heldout": None
        if res.baseline_heldout is None
        else {
            "metric": res.baseline_heldout.metric,
            "values": list(res.baseline_heldout.values),
            "answers": list(res.baseline_heldout.answers),
        },
    }
    final_payload: dict[str, Any] = {
        "eval_mode": "fast",
        "metrics": res.trained_metrics,
        "heldout": None
        if res.trained_heldout is None
        else {
            "metric": res.trained_heldout.metric,
            "values": list(res.trained_heldout.values),
            "answers": list(res.trained_heldout.answers),
        },
        "matryoshka": res.matryoshka_summary,
    }
    (run_dir / BASELINE_MEASUREMENTS).write_text(
        json.dumps(baseline_payload, indent=1), encoding="utf-8"
    )
    (run_dir / FINAL_MEASUREMENTS).write_text(
        json.dumps(final_payload, indent=1), encoding="utf-8"
    )

    checks = {check.probe: check for check in gate.checks}
    heldout_block = None
    if (
        res.baseline_heldout is not None
        and res.trained_heldout is not None
        and HELDOUT in checks
    ):
        shown_rows = eval_rows or []
        heldout_block = heldout_check.block(
            res.baseline_heldout,
            res.trained_heldout,
            verdict=checks[HELDOUT].verdict,
            shown=(),
            rows=shown_rows,
        )
        heldout_block["embed_metrics"] = {
            "before": res.baseline_metrics,
            "after": res.trained_metrics,
            "matryoshka": res.matryoshka_summary,
        }

    outcomes = []
    if HELDOUT in checks:
        declared = next(
            (e.setpoint.text for e in recipe.preserve if e.probe == HELDOUT), "no-regression"
        )
        outcomes.append(
            heldout_outcome(declared=declared, kind="no_regression", check=checks[HELDOUT])
        )

    export = _export_embed_artifact(recipe, gate, run_dir, res)
    stages.append(
        StageRecord(
            "export + ship-gate",
            gate.status,
            0.0,
            gate.reason,
        )
    )

    training_block = dict(res.training_summary)
    if res.matryoshka_summary:
        training_block["matryoshka_summary"] = res.matryoshka_summary

    evidence = _fast_evidence(
        run_dir,
        gate=gate,
        numerics={"method": res.kind, "loss": res.loss_name},
        heldout=heldout_block,
        final_scores={},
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
        training=training_block,
        heldout=heldout_block,
        data=_data_block(recipe, advisory=split_advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
    )
    document["eval_mode"] = "fast"
    if split_advisory is not None:
        document["split_advisory"] = split_advisory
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


def _load_specialist_split_rows(
    recipe: ApplianceRecipe,
    *,
    load_heldout: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Load specialist rows, preserving explicit pre-split ``unseen`` rows as disjoint held-out data.

    When ``load_heldout=False`` (for example ``--no-eval`` / ``eval_mode == "none"``),
    ``unseen.jsonl`` is never opened or parsed.
    """
    from actuator.data.rows import hub_validated, rows_as_trained

    dataset = recipe.transform.dataset
    kind = recipe.transform.kind
    if dataset is None:
        return [], None

    def _read_raw_jsonl_or_json(path: Path) -> list[dict[str, Any]] | None:
        suffix = path.suffix.lower()
        if suffix in (".jsonl", ".ndjson"):
            from actuator.data.jsonl import iter_jsonl_lines

            out: list[dict[str, Any]] = []
            for raw_line in iter_jsonl_lines(path.read_text(encoding="utf-8")):
                obj = json.loads(raw_line.strip())
                if isinstance(obj, Mapping):
                    out.append(dict(obj))
            return out
        if suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                return [dict(r) for r in obj if isinstance(r, Mapping)]
        return None

    def _read_part(part_file: Path) -> list[dict[str, Any]]:
        if not (part_file.is_file() and part_file.read_text(encoding="utf-8").strip()):
            return []
        if kind in ("cartridge", "reward_head"):
            raw_rows = _read_raw_jsonl_or_json(part_file)
            if raw_rows is not None:
                return raw_rows
        return [dict(r) for r in rows_as_trained(part_file, kind)[0] if isinstance(r, Mapping)]

    parts = split_parts(dataset)
    if parts is not None:
        if kind == "cartridge":
            # Keep train strictly separate from dev (checkpoint selection) and unseen (certification).
            train_file = parts.get("train")
            train_rows = _read_part(train_file) if train_file is not None else []
            if not load_heldout:
                return train_rows, None
            unseen_file = parts.get("unseen")
            heldout_rows = _read_part(unseen_file) if unseen_file is not None else []
            return train_rows, heldout_rows
        combined: list[dict[str, Any]] = []
        part_names = ("train", "dev", "unseen") if load_heldout else ("train", "dev")
        for part_name in part_names:
            part_file = parts.get(part_name)
            if part_file is not None:
                combined.extend(_read_part(part_file))
        return combined, None
    local = local_dataset_path(dataset)
    if local is not None and local.is_file():
        if kind in ("cartridge", "reward_head"):
            raw_rows = _read_raw_jsonl_or_json(local)
            if raw_rows is not None:
                return raw_rows, None
        return [dict(r) for r in rows_as_trained(local, kind)[0] if isinstance(r, Mapping)], None
    return [dict(r) for r in hub_validated(dataset, prefer=kind).rows if isinstance(r, Mapping)], None


def _load_specialist_rows(recipe: ApplianceRecipe) -> list[dict[str, Any]]:
    """Load dataset rows for ``decision``, ``router``, ``cartridge``, or ``reward_head`` runs."""
    rows, heldout = _load_specialist_split_rows(recipe)
    if heldout is not None:
        return [*rows, *heldout]
    return rows


def _export_specialist_artifact(
    recipe: ApplianceRecipe,
    gate: GateVerdict,
    run_dir: Path,
    res: Any,
) -> dict[str, Any]:
    """Record or hold back a trained ``decision_bundle`` or ``router_bundle``."""
    from actuator.actuators.export import inspect_artifact
    from actuator.adapters.specialist.policy import IntegrityError, verify_bundle_manifest

    _ = recipe, run_dir
    out_path = Path(res.bundle_dir)
    verified = verify_bundle_manifest(out_path, expected_kind=res.kind)
    verified_sha = str(verified["manifest_sha256"])
    expected_sha = str(res.bundle_manifest_sha256 or "")
    if not expected_sha or verified_sha != expected_sha:
        raise IntegrityError(
            f"Specialist bundle manifest SHA-256 mismatch at export for {out_path}: "
            f"expected {expected_sha!r}, verified {verified_sha!r}.",
            facts={"expected": expected_sha, "actual": verified_sha, "bundle_dir": str(out_path)},
        )
    if gate.blocks_export:
        return {
            "performed": False,
            "formats": [],
            "artifact_kind": res.artifact_kind,
            "bundle_manifest_sha256": verified_sha,
            "certified": gate.certified,
            "blocked": True,
            "note": (
                f"EXPORT BLOCKED (--strict-gate): the untouched report_fold check for {res.kind} "
                f"was {gate.verdict}. Kept bundle in {out_path.name}/."
            ),
        }
    report = inspect_artifact(out_path, format_name=res.artifact_kind)
    return {
        "performed": True,
        "formats": [res.artifact_kind],
        "artifact_kind": res.artifact_kind,
        "bundle_manifest_sha256": verified_sha,
        "certified": gate.certified,
        "blocked": False,
        **report.as_dict(),
        "note": (
            f"saved {res.artifact_kind} ({len(report.files)} file(s)) at {report.path}; "
            f"bundle_manifest_sha256 {verified_sha}."
        ),
    }


def _specialist_bundle_evidence(run_dir: Path, res: Any) -> list[EvidenceBundle]:
    manifest_file = Path(res.bundle_dir) / "bundle_manifest.json"
    eval_file = Path(res.bundle_dir) / "eval_report.json"
    artifacts = [p for p in (manifest_file, eval_file) if p.is_file()]
    if not artifacts:
        return []
    return [
        bundle_for(
            f"the {res.kind} specialist bundle manifest",
            root=run_dir,
            artifacts=artifacts,
            comparison={
                "artifact_kind": res.artifact_kind,
                "bundle_manifest_sha256": res.bundle_manifest_sha256,
            },
        )
    ]


def _run_specialist_no_eval(
    recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool
) -> PipelineResult:
    """``eval_mode == 'none'`` for ``transform.kind: decision | router | cartridge | reward_head``."""
    from actuator.adapters.specialist import run_specialist_recipe

    stages: list[StageRecord] = []
    download_phase(recipe, run_dir)
    kind = str(recipe.transform.kind)
    output_dir = run_dir / f"{kind}_bundle"
    rows, heldout_rows = _load_specialist_split_rows(recipe, load_heldout=False)
    started = time.perf_counter()
    _phase(run_dir, "train", "started")
    spec_kwargs: dict[str, Any] = {
        "rows": rows,
        "run_dir": run_dir,
        "output_dir": output_dir,
        "eval_mode": "none",
        "verbose": verbose,
    }
    if heldout_rows is not None:
        spec_kwargs["heldout_rows"] = heldout_rows
    res = run_specialist_recipe(recipe, **spec_kwargs)
    _phase(run_dir, "train", "done")
    stages.append(
        StageRecord(
            f"train ({res.kind})",
            "completed",
            time.perf_counter() - started,
            f"{res.steps_completed} steps, eval skipped",
        )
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
    export = _export_specialist_artifact(recipe, gate, run_dir, res)
    evidence = _specialist_bundle_evidence(run_dir, res)
    document = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=evidence,
        export=export,
        training=res.training_summary,
        data=_data_block(recipe),
        pre_flight=_pre_flight_record(recipe, run_dir),
    )
    document["eval_mode"] = "none"
    document["bundle_manifest_sha256"] = res.bundle_manifest_sha256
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


def _run_fast_specialist(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    split_advisory: str | None,
    verbose: bool,
) -> PipelineResult:
    """``eval_mode == 'fast'`` for ``transform.kind: decision | router`` with specialist Ship-Gate."""
    from actuator.adapters.specialist import run_specialist_recipe

    stages: list[StageRecord] = []
    kind = str(recipe.transform.kind)
    output_dir = run_dir / f"{kind}_bundle"
    rows, heldout_rows = _load_specialist_split_rows(recipe)

    started = time.perf_counter()
    _phase(run_dir, "measure_original", "started")
    _phase(run_dir, "train", "started")
    spec_kwargs_fast: dict[str, Any] = {
        "rows": rows,
        "run_dir": run_dir,
        "output_dir": output_dir,
        "eval_mode": "fast",
        "verbose": verbose,
    }
    if heldout_rows is not None:
        spec_kwargs_fast["heldout_rows"] = heldout_rows
    res = run_specialist_recipe(recipe, **spec_kwargs_fast)
    _phase(run_dir, "measure_original", "done")
    _phase(run_dir, "train", "done")
    _phase(run_dir, "measure_trained", "done")

    loss_note = f", loss {res.train_loss:.4g}" if res.train_loss is not None else ""
    stages.append(
        StageRecord(
            f"train ({res.kind})",
            "completed",
            time.perf_counter() - started,
            f"{res.steps_completed} steps{loss_note}",
        )
    )

    heldout_block: dict[str, Any] | None = None
    outcomes: list[Any] = []
    if kind == "decision":
        gate_pairs: dict[str, tuple[Any, Any]] = {}
        if (
            res.baseline_heldout is not None
            and res.trained_heldout is not None
            and res.baseline_heldout.n > 0
        ):
            gate_pairs[HELDOUT] = (res.baseline_heldout, res.trained_heldout)
        gate = ship_gate(
            gate_pairs,
            strict_gate=recipe.strict_gate,
            decision_log_path=run_dir / "decision.tsv",
            run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
        )
        if recipe.strict_gate and (
            gate.status in ("indeterminate", "not_applicable")
            or gate.verdict in ("inconclusive", "indeterminate")
        ):
            gate = replace(gate, status="blocked", blocks_export=True)
        checks = {check.probe: check for check in gate.checks}
        if (
            res.baseline_heldout is not None
            and res.trained_heldout is not None
            and HELDOUT in checks
        ):
            heldout_block = heldout_check.block(
                res.baseline_heldout,
                res.trained_heldout,
                verdict=checks[HELDOUT].verdict,
                shown=(),
                rows=[],
            )
            heldout_block["decision_metrics"] = res.eval_report
            declared = next(
                (e.setpoint.text for e in recipe.preserve if e.probe == HELDOUT),
                "no-regression",
            )
            outcomes.append(
                heldout_outcome(declared=declared, kind="no_regression", check=checks[HELDOUT])
            )
    elif kind in ("cartridge", "reward_head"):
        if (
            not isinstance(res.ship_gate_summary, Mapping)
            or not res.ship_gate_summary
            or not res.ship_gate_summary.get("verdict")
        ):
            raise RuntimeError(
                f"{kind} specialist run returned no ship_gate_summary; refusing to proceed with an unverified gate."
            )
        sg = dict(res.ship_gate_summary)
        sg_verdict = str(sg["verdict"])
        sg_status = str(sg.get("status") or "indeterminate")
        blocks_export = bool(sg.get("blocks_export", False))
        if recipe.strict_gate and (
            sg_verdict in ("inconclusive", "indeterminate", "regressed")
            or sg_status in ("indeterminate", "blocked", "regressed")
        ):
            blocks_export = True
            if sg_status == "indeterminate":
                sg_status = "blocked"
        check_verdict = (
            "regressed"
            if sg_verdict == "regressed"
            else ("held" if sg_verdict == "improved" else "indeterminate")
        )
        if kind == "cartridge":
            raw_ref = sg.get("base_nll") if sg.get("base_nll") is not None else sg.get("base_kl")
            raw_fin = (
                sg.get("cartridge_nll")
                if sg.get("cartridge_nll") is not None
                else sg.get("cartridge_kl")
            )
            has_numeric = (
                isinstance(raw_ref, (int, float))
                and not isinstance(raw_ref, bool)
                and math.isfinite(float(raw_ref))
                and isinstance(raw_fin, (int, float))
                and not isinstance(raw_fin, bool)
                and math.isfinite(float(raw_fin))
            )
            spec_checks: tuple[GateCheck, ...] = (
                (
                    GateCheck(
                        probe=f"{kind}_report_fold",
                        reference=float(raw_ref),
                        final=float(raw_fin),
                        delta=(float(raw_fin) - float(raw_ref)),
                        verdict=check_verdict,
                        reason=str(sg.get("reason") or ""),
                        improved=(sg_verdict == "improved"),
                        statistics=dict(sg),
                    ),
                )
                if has_numeric
                else ()
            )
        else:
            raw_fin = sg.get("pairwise_accuracy")
            if raw_fin is None:
                raw_fin = sg.get("auroc")
            has_numeric = (
                isinstance(raw_fin, (int, float))
                and not isinstance(raw_fin, bool)
                and math.isfinite(float(raw_fin))
            )
            spec_checks = (
                (
                    GateCheck(
                        probe=f"{kind}_report_fold",
                        reference=0.5,
                        final=float(raw_fin),
                        delta=(float(raw_fin) - 0.5),
                        verdict=check_verdict,
                        reason=str(sg.get("reason") or ""),
                        improved=(sg_verdict == "improved"),
                        statistics=dict(sg),
                    ),
                )
                if has_numeric
                else ()
            )
        gate = GateVerdict(
            status=sg_status,
            certified=bool(sg.get("certified", False)),
            blocks_export=blocks_export,
            reason=str(sg.get("reason") or ""),
            checks=spec_checks,
            tolerance=0.0,
            strict_gate=recipe.strict_gate,
            verdict=sg_verdict,
        )
        cart_metric_label = (
            "cartridge_length_normalized_nll"
            if sg.get("metric") == "length_normalized_nll"
            else "cartridge_top_k_kl"
        )
        heldout_block = {
            "metric": cart_metric_label if kind == "cartridge" else "reward_head_metrics",
            "verdict": sg_verdict,
            f"{kind}_metrics": res.eval_report,
        }
    else:
        # Router specialist Ship-Gate enforced from untouched report_fold complete groups
        if (
            not isinstance(res.ship_gate_summary, Mapping)
            or not res.ship_gate_summary
            or not res.ship_gate_summary.get("verdict")
        ):
            raise RuntimeError(
                "Router specialist run returned no ship_gate_summary; refusing to proceed with an unverified gate."
            )
        sg = dict(res.ship_gate_summary)
        rep_fold = dict(res.eval_report.get("report_fold") or {})
        fb_q = float((rep_fold.get("fallback") or {}).get("quality") or 0.0)
        rt_q = float((rep_fold.get("router") or {}).get("quality") or 0.0)
        q_drop = rep_fold.get("quality_drop")
        sg_verdict = str(sg["verdict"])
        sg_status = str(sg.get("status") or "indeterminate")
        blocks_export = bool(sg.get("blocks_export", False))
        if recipe.strict_gate and (
            sg_verdict in ("inconclusive", "indeterminate", "regressed")
            or sg_status in ("indeterminate", "blocked", "regressed")
        ):
            blocks_export = True
            if sg_status == "indeterminate":
                sg_status = "blocked"
        check_verdict = (
            "regressed"
            if sg_verdict == "regressed"
            else ("held" if sg_verdict == "improved" else "indeterminate")
        )
        router_check = GateCheck(
            probe="router_report_fold",
            reference=fb_q,
            final=rt_q,
            delta=(rt_q - fb_q),
            verdict=check_verdict,
            reason=str(sg.get("reason") or ""),
            improved=(sg_verdict == "improved"),
            statistics={
                "complete_groups_count": rep_fold.get("complete_groups_count", 0),
                "quality_drop": q_drop,
                "quality_drop_ci": rep_fold.get("quality_drop_ci"),
                "cost_savings_pct": rep_fold.get("cost_savings_pct"),
                "offload_rate": rep_fold.get("offload_rate"),
                "ece": rep_fold.get("ece"),
                "max_quality_drop": res.eval_report.get("max_quality_drop"),
                "candidate_coverage": res.eval_report.get("candidate_coverage"),
            },
        )
        gate = GateVerdict(
            status=sg_status,
            certified=bool(sg.get("certified", False)),
            blocks_export=blocks_export,
            reason=str(sg.get("reason") or ""),
            checks=(router_check,),
            tolerance=float(res.eval_report.get("max_quality_drop") or 0.02),
            strict_gate=recipe.strict_gate,
            verdict=sg_verdict,
        )
        heldout_block = {
            "metric": "router_quality_cost",
            "verdict": sg_verdict,
            "router_metrics": res.eval_report,
        }

    baseline_payload: dict[str, Any] = {
        "eval_mode": "fast",
        "kind": kind,
        "bundle_manifest_sha256": res.bundle_manifest_sha256,
        "heldout": None
        if res.baseline_heldout is None
        else {
            "metric": res.baseline_heldout.metric,
            "values": list(res.baseline_heldout.values),
        },
        "report_fold": res.eval_report.get("report_fold") if kind == "router" else None,
    }
    final_payload: dict[str, Any] = {
        "eval_mode": "fast",
        "kind": kind,
        "bundle_manifest_sha256": res.bundle_manifest_sha256,
        "eval_report": res.eval_report,
        "heldout": None
        if res.trained_heldout is None
        else {
            "metric": res.trained_heldout.metric,
            "values": list(res.trained_heldout.values),
        },
    }
    (run_dir / BASELINE_MEASUREMENTS).write_text(
        json.dumps(baseline_payload, indent=1), encoding="utf-8"
    )
    (run_dir / FINAL_MEASUREMENTS).write_text(
        json.dumps(final_payload, indent=1), encoding="utf-8"
    )

    export = _export_specialist_artifact(recipe, gate, run_dir, res)
    stages.append(
        StageRecord(
            "export + ship-gate",
            gate.status,
            0.0,
            gate.reason,
        )
    )

    evidence = _fast_evidence(
        run_dir,
        gate=gate,
        numerics={
            "method": res.kind,
            "bundle_manifest_sha256": res.bundle_manifest_sha256,
        },
        heldout=heldout_block,
        final_scores={},
        dataset=recipe.transform.dataset,
    )
    evidence.extend(_specialist_bundle_evidence(run_dir, res))

    document = build_receipt(
        recipe=recipe,
        config=recipe_config_dict(recipe),
        outcomes=outcomes,
        gate=gate,
        stages=[s.as_dict() for s in stages],
        evidence=evidence,
        export=export,
        training=res.training_summary,
        heldout=heldout_block,
        data=_data_block(recipe, advisory=split_advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
    )
    document["eval_mode"] = "fast"
    document["bundle_manifest_sha256"] = res.bundle_manifest_sha256
    if split_advisory is not None:
        document["split_advisory"] = split_advisory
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


def _run_no_eval_pipeline(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    verbose: bool,
) -> PipelineResult:
    """``eval_mode == 'none'``: 100% of user data trains, no split/eval overhead."""
    if recipe.transform.kind == "es":
        return _run_es_no_eval(recipe, run_dir=run_dir, verbose=verbose)
    if recipe.transform.kind in ("embed", "rerank"):
        return _run_embed_no_eval(recipe, run_dir=run_dir, verbose=verbose)
    if recipe.transform.kind in ("decision", "router", "cartridge", "reward_head"):
        return _run_specialist_no_eval(recipe, run_dir=run_dir, verbose=verbose)
    stages: list[StageRecord] = []
    download_phase(recipe, run_dir)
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
        export = _maybe_export_recipe_gguf(recipe, gate, run_dir, dict(outcome["export"]))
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
        pre_flight=_pre_flight_record(recipe, run_dir),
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
        completions=(
            tuple(str(text) for text in raw.get("completions") or ())
            if metric == "reward"
            else ()
        ),
        answer_tokens=tuple(raw.get("tokens") or ()),
        answer_bytes=tuple(raw.get("bytes") or ()),
        raw_answer_utf8_bytes=tuple(raw.get("raw_answer_utf8_bytes") or ()),
        total_nll_nats=tuple(raw.get("total_nll_nats") or ()),
        was_truncated=tuple(bool(x) for x in (raw.get("was_truncated") or ())),
        row_bpb=tuple(raw.get("row_bpb") or ()),
        tokenizer_fingerprint=raw.get("tokenizer_fingerprint"),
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
    # The thinking setting it is judged and chats with (appliance.thinking_setting), recorded as
    # the TRL engines' read-back records it, where actuator chat reads it.
    from actuator.adapters.trl.appliance import thinking_setting

    training = {
        **training,
        "mlx_notes": mlx_key_notes(recipe),
        "enable_thinking": thinking_setting(recipe),
    }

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
        heldout_reward = _heldout_reward_spec(recipe)
        baseline_heldout = _mlx_heldout_score(heldout_reward, heldout_plan, base_raw)
        trained_heldout = _mlx_heldout_score(heldout_reward, heldout_plan, trained_raw)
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

    gate = ship_gate(
        pairs,
        strict_gate=recipe.strict_gate,
        decision_log_path=run_dir / "decision.tsv",
        run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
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
            rows=heldout_plan["rows"],
            alpha=gate.alpha,
        )
    )
    if heldout_block is not None:  # every answer, for `actuator eval RUN --regrade`
        heldout_check.save_heldout_traces(
            run_dir, heldout_plan, baseline_heldout, trained_heldout
        )
    if heldout_block is not None:
        # Which two models were scored (the estimate counts them: memory.Estimate.after).
        stored = (base_raw.get("numerics") or {}).get("dtype")
        fused = (trained_raw.get("numerics") or {}).get("dtype")
        heldout_block["scored"] = {
            "original": f"{recipe.model}, as stored ({stored})",
            "trained": (
                f"{Path(staged.path).name}, the adapter fused into the model as stored ({fused})"
                if recipe.lora is not None
                else f"{Path(staged.path).name}, the trained model ({fused})"
            ),
        }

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

    from actuator.adapters.trl.appliance import (
        _run_trajectory_integrity_audit,
        heldout_bits_per_byte,
    )

    bits_per_byte = heldout_bits_per_byte(baseline_heldout, trained_heldout)
    wants_audit = bool(
        recipe.integrity_audit or (recipe.eval is not None and recipe.eval.integrity_audit)
    )
    integrity_audit = (
        _run_trajectory_integrity_audit(heldout_plan, trained_heldout, run_dir)
        if wants_audit and recipe.transform.kind == "grpo"
        else None
    )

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
        pre_flight=_pre_flight_record(recipe, run_dir),
        judge=judge_block,
        bits_per_byte=bits_per_byte,
        integrity_audit=integrity_audit,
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
    recipe: ApplianceRecipe,
    *,
    run_dir: Path,
    verbose: bool,
) -> PipelineResult:
    """``eval_mode == 'fast'``: unified 1-process train + in-process Verdict, on the split
    :func:`run_pipeline` wrote."""
    split_advisory = _ADVISED.pop() if _ADVISED else None
    heldout_plan = _framed_heldout_plan(recipe) if recipe.transform.dataset is not None else None
    is_managed_env = bool(recipe.transform.environment) and str(
        recipe.transform.environment
    ).startswith(MANAGED_ENV_PREFIXES)
    if heldout_plan is None and recipe.transform.dataset is None and is_managed_env and not split_advisory:
        split_advisory = (
            f"Managed RL environment ({recipe.transform.environment}) has no separate held-out "
            f"dataset split; pass a prompt dataset or probe pack to score held-out metrics."
        )
    packs = {name: load_pack(name) for name in dict.fromkeys(recipe.probes) if is_pack(name)}
    download_phase(recipe, run_dir)

    if recipe.transform.kind == "es":
        return _run_fast_es(
            recipe,
            run_dir=run_dir,
            heldout_plan=heldout_plan,
            packs=packs,
            split_advisory=split_advisory,
            verbose=verbose,
        )

    if recipe.transform.kind in ("embed", "rerank"):
        return _run_fast_embed(
            recipe,
            run_dir=run_dir,
            heldout_plan=heldout_plan,
            split_advisory=split_advisory,
            verbose=verbose,
        )

    if recipe.transform.kind in ("decision", "router", "cartridge", "reward_head"):
        return _run_fast_specialist(
            recipe,
            run_dir=run_dir,
            split_advisory=split_advisory,
            verbose=verbose,
        )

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
        safety_audit=recipe.safety_audit,
        epistemic=recipe.epistemic,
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
    science_canary_cmp = outcome.get("science_canary_comparison")
    safety_audit_res = outcome.get("safety_audit")
    epistemic_res = outcome.get("epistemic")
    judge_verdict = outcome.get("judge_verdict")
    gate: GateVerdict = outcome["gate"]
    export: dict[str, Any] = dict(outcome["export"])
    stages = list(outcome["stages"])
    numerics: dict[str, Any] = outcome.get("numerics") or {}

    if not gate.certified:
        export["certified"] = False
        stages = [
            replace(stage, status=gate.status, detail=gate.reason)
            if stage.name == "export + ship-gate"
            else stage
            for stage in stages
        ]

    export = _maybe_export_recipe_gguf(recipe, gate, run_dir, export)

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
            rows=heldout_plan["rows"],
            alpha=gate.alpha,
        )
    )
    if heldout_block is not None:  # every answer, for `actuator eval RUN --regrade`
        heldout_check.save_heldout_traces(
            run_dir, heldout_plan, baseline_heldout, trained_heldout
        )
    training_quant = (outcome.get("training") or {}).get("quantization")
    prequant_4bit = isinstance(training_quant, Mapping) and bool(
        training_quant.get("load_in_4bit")
        or str(training_quant.get("bnb_4bit_quant_type") or "").strip()
        or str(training_quant.get("bits") or "") == "4"
    )
    is_4bit_fast = bool(
        recipe.quantization == "nf4"
        or recipe.trainer_settings.experts_in_4bit is True
        or prequant_4bit
    )
    from actuator.recipes.schema import is_gguf_source

    is_gguf_fast = is_gguf_source(recipe.model, recipe.gguf_file) and (
        recipe.trainer_settings.gguf_packed is not False
    )
    judged_precision: str | None = None
    export_precision: str | None = None
    judged_model_note: str | None = None
    if is_gguf_fast:
        gguf_quant = str(
            (outcome.get("training") or {}).get("gguf_quant_summary")
            or numerics.get("gguf_quant")
            or (Path(str(recipe.gguf_file)).stem if recipe.gguf_file else Path(str(recipe.model)).stem)
        )
        judged_precision = f"packed GGUF ({gguf_quant})"
        export_formats = export.get("formats") or []
        if "lora-gguf" in export_formats or recipe.export_mode == "lora-gguf":
            lora_dt = getattr(recipe.export, "lora_dtype", "q8_0") if recipe.export is not None else "q8_0"
            export_precision = f"GGUF LoRA adapter ({lora_dt})"
            judged_model_note = (
                f"Judged in memory on {judged_precision} + LoRA adapter; exported as a direct "
                f"llama.cpp --lora GGUF adapter ({lora_dt}). Pass --eval strict to run paired "
                "llama-server --lora verification on the exported GGUF adapter."
            )
        else:
            export_precision = "PEFT LoRA adapter"
            judged_model_note = (
                f"Judged in memory on {judged_precision} + LoRA adapter. Export with "
                "`--export lora-gguf` or `actuator export <run> --lora-gguf` to produce a "
                "llama.cpp --lora GGUF adapter."
            )
    elif is_4bit_fast:
        judged_precision = (
            "4-bit nf4"
            if recipe.quantization == "nf4"
            else ("4-bit experts" if recipe.trainer_settings.experts_in_4bit is True else "4-bit")
        )
        base_dtype = str(numerics.get("dtype") or "").strip()
        merge_dt = base_dtype if base_dtype in ("bfloat16", "float16") else "16-bit"
        export_formats = export.get("formats") or []
        merged_exported = bool(export.get("performed")) and "adapter" not in export_formats
        if merged_exported:
            export_precision = (
                f"16-bit merged ({base_dtype})"
                if base_dtype in ("bfloat16", "float16")
                else "16-bit merged"
            )
            judged_subject = (
                "the 4-bit loaded model + adapter"
                if recipe.lora is not None
                else "the 4-bit loaded model"
            )
            judged_model_note = (
                f"Judged in memory on {judged_subject}, while the exported "
                f"model was written as {export_precision} weights. Merging to 16-bit can shift "
                "outputs slightly; pass --eval strict to judge the merged export directly."
            )
        elif recipe.lora is not None:
            export_precision = f"adapter (merges to {merge_dt} on export)"
            judged_model_note = (
                "Judged in memory on the 4-bit loaded model + adapter (saved as a LoRA adapter). "
                f"Merging to {merge_dt} weights on export can shift outputs slightly; pass "
                "--eval strict --export merged to judge a merged 16-bit export directly."
            )
        else:
            judged_model_note = (
                "Judged in memory on the 4-bit loaded model; pass --eval strict to judge the "
                "serialized export directly."
            )

    if heldout_block is not None:
        # Which two models were scored: the model as it trains, before and after.
        held = (
            judged_precision
            if is_gguf_fast and judged_precision
            else ("4-bit nf4" if recipe.quantization else numerics.get("dtype"))
        )
        heldout_block["scored"] = (
            {
                "original": f"{recipe.model} as it trains ({held}), with the adapter off",
                "trained": f"the same model with the trained adapter on ({held})",
            }
            if recipe.lora is not None
            else {
                "original": f"{recipe.model} as loaded for training ({held}), before training",
                "trained": f"the trained model ({held})",
            }
        )
        if is_4bit_fast or is_gguf_fast:
            heldout_block["judged_precision"] = judged_precision
            heldout_block["export_precision"] = export_precision
            heldout_block["judged_model_note"] = judged_model_note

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
        stages=[s.as_dict() for s in stages],
        evidence=evidence,
        packs={name: pack.as_dict() for name, pack in packs.items()},
        export=export,
        training=outcome.get("training"),
        heldout=heldout_block,
        data=_data_block(recipe, advisory=split_advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
        refusals=_refusals_block(baseline_scores, trained_scores),
        control_summary=outcome.get("control_summary"),
        canary=canary_cmp.as_dict() if canary_cmp is not None else None,
        science_canary=(
            science_canary_cmp.as_dict() if science_canary_cmp is not None else None
        ),
        safety_audit=(
            safety_audit_res.as_dict()
            if hasattr(safety_audit_res, "as_dict")
            else (dict(safety_audit_res) if isinstance(safety_audit_res, Mapping) else None)
        ),
        epistemic=(
            epistemic_res.as_dict()
            if hasattr(epistemic_res, "as_dict")
            else (dict(epistemic_res) if isinstance(epistemic_res, Mapping) else None)
        ),
        judge=judge_verdict.as_dict() if judge_verdict is not None else None,
        judged_precision=judged_precision,
        export_precision=export_precision,
        judged_model_note=judged_model_note,
        bits_per_byte=outcome.get("bits_per_byte"),
        integrity_audit=outcome.get("integrity_audit"),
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


def _attach_strict_gguf_lora_verdict(
    recipe: ApplianceRecipe, run_dir: Path, res: PipelineResult
) -> None:
    """For ``--eval strict`` on packed-GGUF runs, run ``judge_lora_gguf`` via ``llama-server --lora``
    and record its paired verdict inside ``receipt.json``."""
    from actuator.compress._gguf_contracts import read_gguf_base_manifest

    adapter_dir = run_dir / EXPORT_ADAPTER_DIR
    manifest = read_gguf_base_manifest(adapter_dir) or read_gguf_base_manifest(run_dir / ADAPTER_DIR)
    base_gguf: Path | None = None
    if manifest is not None and manifest.base_gguf_paths:
        cand = Path(manifest.base_gguf_paths[0])
        if cand.is_file():
            base_gguf = cand
    if base_gguf is None:
        local = Path(recipe.model).expanduser()
        if local.is_file() and local.suffix.lower() == ".gguf":
            base_gguf = local
        elif local.is_dir() and recipe.gguf_file and (local / recipe.gguf_file).is_file():
            base_gguf = local / recipe.gguf_file

    lora_gguf_dir = run_dir / "export-lora-gguf"
    lora_gguf: Path | None = None
    if lora_gguf_dir.is_dir():
        ggufs = sorted(lora_gguf_dir.glob("*.gguf"))
        if ggufs:
            lora_gguf = ggufs[0]
    if base_gguf is None or lora_gguf is None:
        return

    from actuator.eval.quantized import judge_lora_gguf

    prompts: list[str] | None = None
    heldout = (res.receipt or {}).get("heldout") if isinstance(res.receipt, Mapping) else None
    if isinstance(heldout, Mapping):
        examples = heldout.get("examples")
        if isinstance(examples, list):
            extracted = [
                str(ex.get("prompt"))
                for ex in examples
                if isinstance(ex, Mapping) and ex.get("prompt")
            ]
            if extracted:
                prompts = extracted

    verdict = judge_lora_gguf(
        base_gguf,
        lora_gguf,
        prompts=prompts,
        output_dir=run_dir / "eval-lora-gguf",
    )
    if res.receipt is not None and res.receipt_path is not None:
        res.receipt["eval_mode"] = "strict"
        res.receipt["quantized_lora_verdict"] = verdict
        write_receipt(run_dir, res.receipt)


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
        recipe = load_recipe_or_pipeline(args.recipe)
        if isinstance(recipe, PipelineRecipe):
            result = run_pipeline_recipe(
                recipe,
                out_dir=getattr(args, "out", None),
                overwrite=bool(getattr(args, "overwrite", False)),
                dry_run=bool(getattr(args, "dry_run", False)),
                verbose=bool(getattr(args, "verbose", False)),
                new_run_id=getattr(args, "new_run_id", None),
            )
            return result.exit_code
        if stage:
            recipe = _with_handed_split(_bind_handed_off_sources(recipe))
            if recipe.transform.kind == "es":
                raw_es_workers = os.environ.get(ES_NUM_WORKERS_ENV)
                if raw_es_workers is not None:
                    try:
                        resolved_workers = int(raw_es_workers)
                    except ValueError:
                        resolved_workers = 0
                    if resolved_workers >= 1:
                        from actuator.recipes.schema import ESSection

                        es_cfg = recipe.transform.es or ESSection()
                        if es_cfg.num_workers is None:
                            recipe = recipe.model_copy(
                                update={
                                    "transform": recipe.transform.model_copy(
                                        update={
                                            "es": es_cfg.model_copy(
                                                update={"num_workers": resolved_workers}
                                            )
                                        }
                                    )
                                }
                            )
        eval_override = getattr(args, "eval_mode", None)
        strict_override = getattr(args, "strict_gate", None)
        export_override = getattr(args, "export_mode", None)
        canary_override = getattr(args, "canary", None)
        safety_override = (
            True
            if (
                getattr(args, "safety_canary", False)
                or getattr(args, "safety_audit", False)
                or getattr(args, "preserve_safety", False)
            )
            else None
        )
        epistemic_override = True if getattr(args, "epistemic", False) else None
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
            safety_audit=safety_override,
            epistemic=epistemic_override,
            judge=judge_override,
            control=getattr(args, "control", None),
        )
        if getattr(args, "early_stop", False):
            recipe = early_stopped(recipe)
        recipe = _resolve_auto_lr_recipe(recipe, gpus=max(1, processes))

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
    if recipe.transform.kind == "es":
        _refuse_unavailable_es(recipe)
    elif recipe.transform.kind in ("embed", "rerank"):
        from actuator.adapters.embed import refuse_unavailable_embed

        refuse_unavailable_embed(recipe)
    elif recipe.transform.kind in ("decision", "router", "cartridge", "reward_head"):
        from actuator.adapters.specialist import refuse_unavailable_specialist

        refuse_unavailable_specialist(recipe)
    elif recipe.transform.backend == "trl" and _engine(recipe) != "mlx":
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
        if recipe.transform.kind == "es":
            raise FlowError(
                "Evolution Strategies manages its own multi-GPU workers and must not be launched "
                "under accelerate/DDP worker ranks. Run via `actuator run RECIPE --gpus N`. "
                "Nothing was trained."
            )
        _run_trl_training_only(recipe, packs, None)
        return EXIT_OK

    verbose = bool(getattr(args, "verbose", False))
    stages: list[StageRecord] = []
    started = time.perf_counter()
    _phase(run_dir, "train", "started")

    if recipe.transform.kind == "es":
        from actuator.actuators.export import inspect_artifact
        from actuator.adapters.es.trainer import run_es_recipe
        from actuator.recipes.schema import ESSection

        es_cfg = recipe.transform.es or ESSection()
        output_dir = run_dir / (ADAPTER_DIR if es_cfg.param_space == "lora" else SCORED_EXPORT)
        train_rows, eval_rows = _load_es_rows(recipe)
        es_recipe = recipe
        if recipe.eval_mode == "none":
            eval_rows = None
            es_recipe = recipe.model_copy(
                update={
                    "transform": recipe.transform.model_copy(
                        update={"es": es_cfg.model_copy(update={"eval_every": 0})}
                    )
                }
            )
        es_res = run_es_recipe(
            es_recipe,
            train_rows=train_rows,
            run_dir=run_dir,
            output_dir=output_dir,
            eval_rows=eval_rows,
        )
        _phase(run_dir, "train", "done")
        training = _es_training_record(es_res, recipe)
        if _es_artifact_kind(es_res) == "hf_model":
            staged = inspect_artifact(Path(es_res.output_dir))
            merge = None
        else:
            staged = None
            merge = None
        control_summary = None
        exported = None
    elif _engine(recipe) == "mlx":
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
        merged_dtype,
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

    ctrl_cfg = recipe.control_config()
    control_session = attach_control(trainer, ctrl_cfg, transform_kind=recipe.transform.kind)
    safety_anchor_obj = None
    if ctrl_cfg.enabled and ctrl_cfg.preserve is not None and ctrl_cfg.preserve.safety_anchor:
        from actuator.adapters.trl.appliance import thinking_setting
        from actuator.adapters.trl.circuit_breaker import (
            SafetyAnchorConfig,
            wrap_trainer_safety_anchor,
        )

        text_tok = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
        safety_anchor_obj = wrap_trainer_safety_anchor(
            trainer,
            tokenizer=text_tok,
            config=SafetyAnchorConfig(
                kl_coef=ctrl_cfg.preserve.kl_coef if ctrl_cfg.preserve.kl_coef > 0.0 else 0.1,
                safety_every_n_steps=ctrl_cfg.preserve.safety_every_n_steps,
                safety_dataset=ctrl_cfg.preserve.safety_dataset,
                direction=ctrl_cfg.preserve.direction,
                seed=recipe.run.seed,
                enable_thinking=bool(thinking_setting(recipe)),
            ),
        )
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
                adapter_only = (
                    recipe.eval_mode == "none"
                    and recipe.export_mode == "adapter"
                    and recipe.transform.merge_back is None
                )
                held4 = recipe.quantization is not None or getattr(
                    model, "is_loaded_in_4bit", False
                )
                if not held4 and not adapter_only:
                    if getattr(trainer, "optimizer", None) is not None:
                        trainer.optimizer.state.clear()
                    model = merge_lora(model, merged_dtype(recipe))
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

    control_summary = (
        dict(control_session.state_dict()) if control_session.attached else None
    )
    if safety_anchor_obj is not None:
        control_summary = {**(control_summary or {}), "safety_anchor": safety_anchor_obj.state_dict()}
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
    advisory = _ADVISED.pop() if _ADVISED else None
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
        if (
            export_mode == "adapter"
            and recipe.transform.merge_back is None
            and (run_dir / ADAPTER_DIR).is_dir()
        ):
            _discard_scored_export(run_dir)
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
            export = _maybe_export_recipe_gguf(recipe, gate, run_dir, export)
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
            data=_data_block(recipe, advisory=advisory),
            pre_flight=_pre_flight_record(recipe, run_dir),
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
    cache_dir = reference_cache_dir(Path(getattr(args, "out", None) or recipe.report))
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

    final_scores, final_heldout = _scored(_heldout_reward_spec(recipe), packs, scorers, measured)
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
    # The held-back examples are judged wherever the run held some back, declared in preserve
    # or not, as the one-process path judges them (_run_fast_pipeline).
    if reference.heldout is not None and final_heldout is not None:
        gate_pairs[HELDOUT] = (reference.heldout, final_heldout)
    for entry in recipe.preserve:
        if entry.probe in (REFUSALS, HELDOUT):
            continue
        if entry.probe in reference.scores and entry.probe in final_scores:
            gate_pairs[entry.probe] = (reference.scores[entry.probe], final_scores[entry.probe])

    gate = ship_gate(
        gate_pairs,
        strict_gate=strict_flag,
        decision_log_path=run_dir / "decision.tsv",
        run_id=str(getattr(getattr(recipe, "run", None), "id", "") or run_dir.name),
    )
    export = export_stage(recipe, gate, run_dir, None, staged)
    _phase(run_dir, "export", "done")
    stages.append(
        StageRecord("export + ship-gate", gate.status, time.perf_counter() - started, gate.reason)
    )

    checks = {check.probe: check for check in gate.checks}
    outcomes = []
    if HELDOUT in checks:
        declared = next(
            (e.setpoint.text for e in recipe.preserve if e.probe == HELDOUT), "no-regression"
        )
        outcomes.append(heldout_outcome(declared=declared, kind="no_regression", check=checks[HELDOUT]))
    for entry in recipe.preserve:
        if entry.probe in (REFUSALS, HELDOUT):
            continue
        if entry.probe in reference.scores and entry.probe in final_scores:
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
            rows=scorers["heldout"]["rows"],
            alpha=gate.alpha,
        )
    )
    if heldout is not None:  # every answer, for `actuator eval RUN --regrade`
        heldout_check.save_heldout_traces(
            run_dir, scorers["heldout"], reference.heldout, final_heldout
        )

    if heldout is not None:
        # Which two models were scored, each loaded on its own in a fresh process.
        dtype = _scoring_numerics(recipe, reference)[1]
        heldout = {
            **heldout,
            "scored": {
                "original": f"{recipe.model}, loaded on its own ({dtype})",
                "trained": f"{Path(staged.path).name}, the exported weights, loaded on its own "
                f"({dtype})",
            },
        }

    judge_block = None
    judge_model = getattr(args, "judge", None) or recipe.judge
    if judge_model and heldout and heldout.get("examples"):
        from actuator.eval.judge_llm import evaluate_pairwise

        judge_block = evaluate_pairwise(heldout["examples"], judge_model).as_dict()

    from actuator.adapters.trl.appliance import (
        _run_trajectory_integrity_audit,
        heldout_bits_per_byte,
    )

    bits_per_byte = heldout_bits_per_byte(reference.heldout, final_heldout)
    wants_audit = bool(
        recipe.integrity_audit or (recipe.eval is not None and recipe.eval.integrity_audit)
    )
    integrity_audit = (
        _run_trajectory_integrity_audit(scorers.get("heldout"), final_heldout, run_dir)
        if wants_audit and recipe.transform.kind == "grpo"
        else None
    )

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
        data=_data_block(recipe, advisory=advisory),
        pre_flight=_pre_flight_record(recipe, run_dir),
        kl=(None if not kl else {**kl, "against": _declared_source(recipe, "model")}),
        refusals=_refusals_block(reference.scores, final_scores),
        control_summary=control_summary,
        judge=judge_block,
        bits_per_byte=bits_per_byte,
        integrity_audit=integrity_audit,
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


def _pre_flight_record(recipe: ApplianceRecipe, run_dir: Path) -> dict[str, Any] | None:
    """What this run's first step wrote (:data:`PRE_FLIGHT_FILE`), for the receipt; ``None``
    where the recipe asks for no first step (a record left by an earlier run is not this run's)."""
    section = recipe.pre_flight
    if section is None or (not section.check_env and section.filter_pass_rate is None):
        return None
    try:
        record = json.loads((Path(run_dir) / PRE_FLIGHT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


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
            # what the rows were written with, and the copies of held-back examples set aside
            # (judged once, never trained on)
            if record.get("system_prompt"):
                block["system_prompt"] = str(record["system_prompt"])
            if record.get("copies_set_aside"):
                block["copies_set_aside"] = int(record["copies_set_aside"])
            if record.get("unused_columns") is not None:
                block["unused_columns"] = [str(name) for name in record["unused_columns"]]
            if "revision_verified" in record:
                block["revision_verified"] = bool(record["revision_verified"])
            if record.get("mix") is not None:
                block["mix"] = record["mix"]
            if isinstance(record.get("unseen"), list):  # the result names it beside those judged
                block["held_back"] = len(record["unseen"])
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
    if recipe.transform.kind == "es":
        raise FlowError(
            "Evolution Strategies manages its own multi-GPU workers and must not be launched "
            f"under WORLD_SIZE={world_size} (accelerate/DDP). Run via "
            "`actuator run RECIPE --gpus N`. Nothing was trained."
        )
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
    kind, beta = recipe.transform.kind, recipe.effective_grpo_beta()
    if rank0_loading() and recipe.lora is None and (
        kind in ("dpo", "kto") or (kind == "grpo" and beta > 0.0)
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


# ---------------------------------------------------------------------------
# Multi-step PipelineRecipe runner (stages.py + harness + adapters + bundle)
# ---------------------------------------------------------------------------


def _resolve_pipeline_task_dirs(dataset: str) -> dict[str, Path]:
    """Resolve a ``harbor:<path-or-hub-id>``, ``local:<path>``, or local directory spec to ``{task_id: task_dir}``."""
    from actuator.adapters.trl.harbor_openenv import discover_harbor_tasks

    spec = str(dataset).strip()
    if not spec:
        raise FlowError("Harbor task dataset specification must be non-empty.")
    raw = spec.removeprefix("harbor:").removeprefix("local:").strip()
    local = Path(raw).expanduser()
    if local.is_dir():
        found = discover_harbor_tasks(local)
        if not found:
            raise FlowError(f"No Harbor tasks (containing task.toml) found under {local}.")
        return {p.name: p for p in found}
    if spec.startswith("local:") or looks_like_local_dataset_path(raw):
        raise FlowError(f"Harbor task directory does not exist: {local.resolve()}.")

    try:
        import huggingface_hub  # noqa: F401 - only to say plainly that it is missing
    except ImportError as exc:
        raise FlowError(
            f"Downloading Hub Harbor task set {spec!r} requires huggingface_hub: {exc}"
        ) from None
    from actuator.harness.task_sets import fetch_hub_task_set

    repo, revision = hub_source(raw)
    snap_dir = fetch_hub_task_set(repo, revision)
    found = discover_harbor_tasks(snap_dir)
    if not found:
        raise FlowError(f"No Harbor tasks (containing task.toml) found in dataset {spec!r}.")
    return {p.name: p for p in found}


def _bootstrap_editable_surface(
    step_dir: Path,
    allowlisted: Sequence[str],
    initial_patch_dir: Path | None = None,
) -> Path:
    """Create a deterministic baseline editable harness workspace inside ``step_dir``."""
    root = step_dir / "base_surface"
    if root.exists():
        shutil.rmtree(root)
    if initial_patch_dir is not None and initial_patch_dir.is_dir():
        shutil.copytree(
            initial_patch_dir,
            root,
            ignore=shutil.ignore_patterns(".git", "patch.diff", "manifest.json", "patch_metadata.json"),
        )
        return root

    root.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, str] = {
        "system_prompt.md": (
            "# Agent System Prompt\n\n"
            "Solve each task accurately, inspect files before editing, and verify changes with targeted commands.\n"
        ),
        "skills/harness_skill.md": (
            "# Reusable Task Skill\n\n"
            "1. Read the repository layout and requirements carefully.\n"
            "2. Implement minimal, well-structured changes.\n"
            "3. Run relevant checks before finishing.\n"
        ),
        "tool_rules.yaml": "max_consecutive_errors: 3\nprefer_targeted_reads: true\n",
        "compaction_config.json": json.dumps({"max_turns_before_compact": 20}, indent=2) + "\n",
    }
    for rel, content in defaults.items():
        if any(rel == entry or rel.startswith(entry.rstrip("/") + "/") for entry in allowlisted):
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    return root


_PIPELINE_STEPS_FILE = "pipeline_steps.json"
_STOP_SENTINEL = "stop"
_LORA_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write sorted JSON so live readers never observe partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _normalize_vllm_base_url(url: str) -> str:
    base = str(url).strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base


def _is_llm_endpoint_reachable(url: str, *, timeout_s: float = 2.0) -> bool:
    """Return True if an OpenAI-compatible or vLLM HTTP server responds at ``url``."""
    base = _normalize_vllm_base_url(url)
    if not base.startswith(("http://", "https://")):
        return False
    for probe in (f"{base}/v1/models", f"{base}/health"):
        req = urllib.request.Request(probe, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if 200 <= int(getattr(resp, "status", 200)) < 500:
                    return True
        except urllib.error.HTTPError as exc:
            # 401/403/405 indicate a live HTTP server behind auth or method check; 404 tries next probe.
            if exc.code in (401, 403, 405):
                return True
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue
    return False


def _served_models(url: str, *, timeout_s: float = 2.0) -> list[dict[str, Any]] | None:
    """The model entries the OpenAI-compatible server at ``url`` lists at ``GET /v1/models``
    (each ``{"id", ...}``; vLLM's also ``owned_by: "vllm"``, ``root`` and ``max_model_len``), or
    ``None`` when it does not answer that request with a model list."""
    base = _normalize_vllm_base_url(url)
    if not base.startswith(("http://", "https://")):
        return None
    req = urllib.request.Request(
        f"{base}/v1/models", method="GET", headers={"Accept": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            doc = json.loads(resp.read(2_000_000).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    data = doc.get("data") if isinstance(doc, Mapping) else None
    if not isinstance(data, list):
        return None
    return [dict(entry) for entry in data if isinstance(entry, Mapping)]


def _serves_model(entries: Sequence[Mapping[str, Any]], name: str) -> bool:
    """Whether a ``/v1/models`` listing names ``name`` (its ``id``, or vLLM's ``root``: the
    model path the server loaded), so requests for ``name`` reach that model."""
    want = str(name or "").strip().rstrip("/")
    if not want:
        return False
    wanted = {want}
    local = Path(want).expanduser()
    if local.exists():
        wanted.add(str(local.resolve()))
    for entry in entries:
        for key in ("id", "root"):
            value = str(entry.get(key) or "").strip().rstrip("/")
            if value and value in wanted:
                return True
    return False


def _listed_model_ids(entries: Sequence[Mapping[str, Any]], limit: int = 4) -> str:
    ids = [str(e.get("id")) for e in entries if e.get("id")]
    if not ids:
        return "no model"
    shown = ", ".join(ids[:limit])
    return shown + (f" and {len(ids) - limit} more" if len(ids) > limit else "")


def _refuse_wrong_served_model(url: str, names: Sequence[str]) -> None:
    """Refuse, before anything runs, a model server at ``url`` that lists its models and lists
    none of ``names`` (what the run's agent tasks ask it for): its replies would be another
    model's, or none. A server that does not list them is used as named, with a note."""
    if not names:
        return
    entries = _served_models(url)
    if entries is None:
        print(
            f"[actuator] note: the model server at {url} does not list its models, so Actuator "
            f"could not check that it serves {', '.join(names)}.",
            file=sys.stderr,
            flush=True,
        )
        return
    missing = [n for n in names if not _serves_model(entries, n)]
    if missing:
        raise ActuatorRefusal(
            f"The model server at {url} serves {_listed_model_ids(entries)}, not {missing[0]}, "
            "the model this run's agent tasks ask for, so their scores would not be that "
            f"model's. Start the server with {missing[0]} under that name, or point the run at "
            "one that serves it. Nothing was run.",
            code="refused",
            facts={"url": url, "model": missing[0]},
        )


def _bridge_run_id(run_id: str, step_id: str) -> str:
    """The rollout bridge's run id for ``step_id`` of run ``run_id``: 1 to 64 of
    ``[A-Za-z0-9_-]``, starting with a letter or digit (the trajectory-token rule the bridge
    refuses anything else by), every other character as ``-``; past 64, cut and ended with a
    digest of the whole so two long ids stay apart."""
    raw = f"{run_id}-{step_id}"
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-_")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"run-{cleaned}".rstrip("-_") if cleaned else "run"
    if len(cleaned) > 64:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        cleaned = f"{cleaned[:55].rstrip('-_')}-{digest}"
    return cleaned


def harness_runnable_refusal(name: str, pinned: str | None = None) -> str | None:
    """Why the ``name`` harness cannot run on this computer, in a sentence, or ``None`` when it
    can (or when this computer cannot tell: Harbor is not installed, which has its own check).

    A harness Actuator installs into each task's container needs an exact release, the recipe's
    ``harness_versions`` (``pinned``) or Actuator's own (``contracts.DEFAULT_HARNESS_VERSIONS``),
    so the run can say which ran and run it again. The rule is the pure
    :func:`actuator.harness.contracts.harness_runnable`; where Harbor is installed it also says
    whether a name it refused is a harness Harbor runs on the host (nothing to install) or one
    Harbor does not know at all."""
    from actuator.harness.contracts import harness_runnable

    ok, reason = harness_runnable(name, pinned)
    if ok:
        return None
    try:
        from actuator.adapters.trl.harbor_prebake import harness_install_class

        installs = harness_install_class(name) is not None
    except ImportError:
        return reason
    except (KeyError, ValueError):
        return f"Actuator knows no agent harness called {name!r}."
    return reason if installs else None


def _is_local_lora_adapter_dir(ref: str | Path | None) -> Path | None:
    """Return resolved Path when ``ref`` points to a local PEFT LoRA adapter directory."""
    if ref is None:
        return None
    text = str(ref).strip()
    if not text:
        return None
    candidate = Path(text).expanduser()
    if candidate.is_dir() and (candidate / "adapter_config.json").is_file():
        return candidate.resolve()
    return None


def _served_lora_name(adapter_path: Path, *, prefix: str = "actuator-eval") -> str:
    resolved = str(adapter_path.resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:8]
    raw = f"{prefix}-{adapter_path.parent.name}-{adapter_path.name}-{digest}"
    cleaned = _LORA_NAME_RE.sub("-", raw).strip("-")
    return cleaned[:64] or f"{prefix}-{digest}"


def _register_lora_adapter(vllm_base_url: str, lora_name: str, lora_path: Path) -> None:
    from actuator.cli import launch

    fn = getattr(launch, "register_lora_adapter", None)
    if callable(fn):
        fn(_normalize_vllm_base_url(vllm_base_url), lora_name, str(lora_path))
        return
    base = _normalize_vllm_base_url(vllm_base_url)
    req = urllib.request.Request(
        f"{base}/v1/load_lora_adapter",
        data=json.dumps({"lora_name": lora_name, "lora_path": str(lora_path)}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30.0):
            pass
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ActuatorRefusal(
            f"Failed to register LoRA adapter {lora_path} as {lora_name!r} on vLLM server "
            f"{base}: {exc}. Ensure the vLLM server was started with --enable-lora."
        ) from exc


def _unload_lora_adapter(vllm_base_url: str, lora_name: str) -> None:
    from actuator.cli import launch

    fn = getattr(launch, "unload_lora_adapter", None)
    if callable(fn):
        with contextlib.suppress(Exception):
            fn(_normalize_vllm_base_url(vllm_base_url), lora_name)
        return
    base = _normalize_vllm_base_url(vllm_base_url)
    req = urllib.request.Request(
        f"{base}/v1/unload_lora_adapter",
        data=json.dumps({"lora_name": lora_name}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with contextlib.suppress(Exception), urllib.request.urlopen(req, timeout=15.0):
        pass


def _unload_lora_prefix(vllm_base_url: str, prefix: str) -> None:
    """Best-effort unload of every served LoRA on ``vllm_base_url`` whose id starts with ``prefix``."""
    entries = _served_models(vllm_base_url, timeout_s=5.0)
    if not entries:
        return
    for entry in entries:
        model_id = str(entry.get("id") or "").strip()
        if model_id.startswith(prefix):
            _unload_lora_adapter(vllm_base_url, model_id)


@contextlib.contextmanager
def _registered_model_name(
    vllm_base_url: str,
    model_or_adapter: str | Path,
    *,
    register_live: bool,
    prefix: str = "actuator-eval",
):
    """Yield a served model name, registering/unloading local LoRA adapters on live vLLM servers."""
    adapter_dir = _is_local_lora_adapter_dir(model_or_adapter)
    if register_live and adapter_dir is not None:
        served = _served_lora_name(adapter_dir, prefix=prefix)
        _register_lora_adapter(vllm_base_url, served, adapter_dir)
        try:
            yield served
        finally:
            _unload_lora_adapter(vllm_base_url, served)
        return
    yield str(model_or_adapter)


def _score_adapter_mix(
    cand_dir: Path,
    c_idx: int,
    prefix: str,
    *,
    llm_url: str,
    targets: Sequence[Any],
    task_dirs: Mapping[str, Path],
    dev_ids: Sequence[str],
    k: int,
    runner: Any,
    base_seed: int,
    register_live: bool,
    outcomes: list[Any],
) -> dict[str, float]:
    """One candidate adapter mix's tuning-task scores: per (harness, task), the mean over the
    attempts that were scored; a task with none is absent, never 0. Every outcome is appended to
    ``outcomes`` so the infra-failure share is judged over all the mixes tried so far."""
    from actuator.harness.contracts import RolloutRequest
    from actuator.harness.refine import check_infra_failures, is_scored_rollout

    per_task: dict[str, list[float]] = {}
    with _registered_model_name(
        llm_url,
        cand_dir,
        register_live=register_live,
        prefix=f"{prefix}{c_idx}",
    ) as served_cand:
        for h_idx, h_target in enumerate(targets):
            reqs = [
                RolloutRequest(
                    task_id=tid,
                    task_dir=task_dirs[tid],
                    harness=h_target,
                    llm_url=llm_url,
                    model_name=served_cand,
                    group_id=f"tune_dev:{c_idx}:{h_target.name}:{tid}",
                    attempt_idx=att,
                    seed=base_seed + 30011 + c_idx * 1009 + h_idx * 101 + att,
                    capture_tokens=False,
                )
                for tid in dev_ids
                for att in range(k)
            ]
            for res_r in runner.run_rollouts(reqs):
                outcomes.append(res_r)
                if is_scored_rollout(res_r):
                    per_task.setdefault(f"{h_target.name}:{res_r.task_id}", []).append(
                        float(res_r.correctness)
                    )
    check_infra_failures(
        outcomes,
        what="choosing how to mix the adapters on the tuning tasks",
    )
    return {key: math.fsum(v) / len(v) for key, v in per_task.items()}


def _best_adapter_mix(per_cand: Sequence[Mapping[str, float]]) -> tuple[int, list[float], int]:
    """The candidate mix with the highest mean over the tuning tasks every candidate scored (the
    first on a tie), every candidate's mean, and that task count; refused when no task was scored
    for every candidate."""
    from actuator.harness.refine import RolloutInfraFailure

    common = set(per_cand[0])
    for scores_c in per_cand[1:]:
        common &= set(scores_c)
    if not common:
        raise RolloutInfraFailure(
            "No tuning task was scored for every candidate mix of the adapters (each failed on "
            "this computer, not in the task, for at least one mix), so the mixes cannot be "
            "compared and none was chosen. Fix the cause and run again.",
            code="refused",
            facts={"candidates": len(per_cand)},
        )
    means = [math.fsum(sc[key] for key in common) / len(common) for sc in per_cand]
    return max(range(len(means)), key=means.__getitem__), means, len(common)


def _resolve_reflection_lm_config(
    step_config: Mapping[str, Any],
    *,
    reflection_model: str | None = None,
    reflection_api_base: str | None = None,
) -> Any | None:
    from actuator.harness.refine import ReflectionLMConfig

    model = str(
        reflection_model
        or step_config.get("reflection_model")
        or os.environ.get("ACTUATOR_REFLECTION_MODEL")
        or ""
    ).strip()
    if not model:
        return None
    base_url = str(
        reflection_api_base
        or step_config.get("reflection_api_base")
        or step_config.get("reflection_base_url")
        or os.environ.get("ACTUATOR_REFLECTION_BASE_URL")
        or ""
    ).strip()
    raw_cap = step_config.get("reflection_max_tokens")  # checked when the step loads (stages)
    if raw_cap is None:
        return ReflectionLMConfig(model=model, base_url=base_url)
    return ReflectionLMConfig(model=model, base_url=base_url, max_tokens=int(raw_cap))


@contextlib.contextmanager
def _scoped_guard_proxy(
    upstream_url: str,
    *,
    enabled: bool,
    explicit_guard_url: str | None,
    live: bool,
    plugins: Sequence[str] = (),
):
    """Start/stop a loopback ``GuardProxyServer`` when ``guard: true`` on a live LLM endpoint."""
    if explicit_guard_url:
        yield explicit_guard_url, None
        return
    if not (enabled and live):
        yield None, None
        return
    from actuator.harness.guard_proxy import GuardProxyServer, ToolCallGuard

    clean_upstream = _normalize_vllm_base_url(upstream_url)
    guard_obj = ToolCallGuard(plugins=tuple(plugins)) if plugins else ToolCallGuard()
    proxy = GuardProxyServer(clean_upstream, guard=guard_obj)
    proxy.start()
    try:
        yield proxy.url, proxy
    finally:
        proxy.stop()


def _release_cuda_cache_if_loaded() -> None:
    """Release Python garbage and CUDA allocator blocks without importing ``torch``."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and cuda.is_available():
        with contextlib.suppress(Exception):
            cuda.synchronize()
            cuda.empty_cache()


def _wake_vllm_server(vllm_base_url: str | None, *, sleep_level: int = 1) -> None:
    """Best-effort wake of a managed/sleep-mode vLLM server before rollouts or LoRA loads."""
    if not vllm_base_url:
        return
    from actuator.cli import launch

    fn = getattr(launch, "wake_vllm_server", None)
    if callable(fn):
        fn(_normalize_vllm_base_url(vllm_base_url), sleep_level=max(1, int(sleep_level)))


def _sleep_vllm_server(vllm_base_url: str | None, *, sleep_level: int = 1) -> None:
    """Best-effort sleep of a managed sleep-mode vLLM server before 1-GPU training loads."""
    if not vllm_base_url:
        return
    from actuator.cli import launch

    fn = getattr(launch, "_put_vllm_to_sleep", None)
    if callable(fn):
        fn(_normalize_vllm_base_url(vllm_base_url), level=max(1, int(sleep_level)))


def _execute_training_step(
    compiled_recipe: ApplianceRecipe,
    step_dir: Path,
    *,
    step_executor: Callable[..., PipelineResult] | None,
    shared_vllm_url: str | None,
    gpus: int | None,
    verbose: bool,
) -> PipelineResult:
    """Run one compiled training step, routing vLLM/harness steps through ``cli/launch.py``."""
    if step_executor is not None:
        return step_executor(compiled_recipe, out_dir=step_dir, overwrite=True, verbose=verbose)

    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

    tr_settings = compiled_recipe.trainer_settings
    tr_transform = compiled_recipe.transform
    is_sleep_wake = tr_transform.execution_mode == "sleep_wake_1gpu"
    sleep_lvl = int(tr_transform.vllm_sleep_level or 1)
    needs_vllm_launch = (
        is_dedicated_vllm_server(tr_settings.vllm_mode, use_vllm=True)
        or tr_transform.execution_mode in ("shared_vllm_async", "sleep_wake_1gpu")
        or bool(tr_settings.use_vllm and (tr_transform.harness or tr_transform.harnesses))
    )
    if shared_vllm_url and is_sleep_wake:
        _sleep_vllm_server(shared_vllm_url, sleep_level=sleep_lvl)

    try:
        if needs_vllm_launch:
            from actuator.cli import launch

            run_with_launch = getattr(launch, "run_training_step_with_launch", None)
            if callable(run_with_launch):
                exit_code = int(
                    run_with_launch(
                        compiled_recipe,
                        step_dir,
                        gpus=gpus,
                        shared_vllm_url=(
                            _normalize_vllm_base_url(shared_vllm_url) if shared_vllm_url else None
                        ),
                    )
                )
                receipt_file = step_dir / "receipt.json"
                receipt_doc: dict[str, Any] | None = None
                if receipt_file.is_file():
                    with contextlib.suppress(OSError, ValueError):
                        loaded_rec = json.loads(receipt_file.read_text(encoding="utf-8"))
                        if isinstance(loaded_rec, dict):
                            receipt_doc = loaded_rec
                artifact_path: Path | None = None
                if isinstance(receipt_doc, Mapping):
                    exp = receipt_doc.get("export")
                    if isinstance(exp, Mapping) and exp.get("path"):
                        cand = Path(str(exp["path"]))
                        if cand.exists():
                            artifact_path = cand
                if artifact_path is None:
                    for cand_name in (EXPORT_ADAPTER_DIR, "export-native", "adapter", "model"):
                        cand = step_dir / cand_name
                        if cand.is_dir():
                            artifact_path = cand
                            break
                verdict_str = (
                    str((receipt_doc.get("ship_gate") or {}).get("verdict") or "ok")
                    if isinstance(receipt_doc, Mapping)
                    else ("ok" if exit_code == EXIT_OK else "failed")
                )
                return PipelineResult(
                    run_dir=step_dir,
                    verdict=verdict_str,
                    receipt_path=receipt_file if receipt_file.is_file() else None,
                    artifact_path=artifact_path,
                    exit_code=exit_code,
                    receipt=receipt_doc,
                )

            if shared_vllm_url:
                prev_vllm = os.environ.get("ACTUATOR_VLLM_SERVER")
                os.environ["ACTUATOR_VLLM_SERVER"] = _normalize_vllm_base_url(shared_vllm_url)
                try:
                    return run_pipeline(
                        compiled_recipe, out_dir=step_dir, overwrite=True, verbose=verbose
                    )
                finally:
                    if prev_vllm is None:
                        os.environ.pop("ACTUATOR_VLLM_SERVER", None)
                    else:
                        os.environ["ACTUATOR_VLLM_SERVER"] = prev_vllm

        return run_pipeline(compiled_recipe, out_dir=step_dir, overwrite=True, verbose=verbose)
    finally:
        if shared_vllm_url and is_sleep_wake:
            _release_cuda_cache_if_loaded()
            _wake_vllm_server(shared_vllm_url, sleep_level=sleep_lvl)


def _build_floor_guard_for_step(
    *,
    surface: Any,
    task_dirs: Mapping[str, Path],
    split: Any,
    hygiene_runner: Any | None,
    rollout_runner: Any | None = None,
    target: Any | None = None,
    llm_url: str | None = None,
    model_name: str | None = None,
    guard_url: str | None = None,
    guard_server: Any | None = None,
    seed: int = 42,
) -> Any:
    """Construct a Behavioral Semantic Floor guard evaluating candidates with active guard metrics."""
    from actuator.harness.contracts import HygieneTaskStatus, RolloutRequest
    from actuator.harness.hygiene import run_verifier_hygiene
    from actuator.harness.semantic_floor import SemanticFloorGuard

    test_set = set(getattr(split, "test_ids", ()) or ())
    control_task_ids = [
        tid
        for tid in (*getattr(split, "train_ids", ())[:2], *getattr(split, "dev_ids", ())[:2])
        if tid in task_dirs and tid not in test_set
    ]
    if not control_task_ids:
        control_task_ids = [tid for tid in sorted(task_dirs) if tid not in test_set][:2]
    control_task_dirs = [task_dirs[tid] for tid in control_task_ids]

    def _control_eval(cand_dir: Path) -> tuple[list[HygieneTaskStatus], float]:
        if not control_task_dirs:
            raise FlowError(
                "Behavioral Semantic Floor requires at least one non-test control task directory; "
                "refusing to fabricate a passing sentinel."
            )
        report = run_verifier_hygiene(
            control_task_dirs,
            dataset=split.dataset,
            runner=hygiene_runner,
        )
        no_reference = set(report.reference_unavailable_ids)
        statuses: list[HygieneTaskStatus] = [
            HygieneTaskStatus(
                task_id=tid,
                passed=True,
                reference_score=None if tid in no_reference else 1.0,
                noop_score=0.0,
                wrong_score=0.0,
                reference_available=tid not in no_reference,
            )
            for tid in report.passed_task_ids
        ]
        statuses.extend(report.quarantined)
        # A control task this computer could not check proves nothing: count it as not passed.
        statuses.extend(report.unchecked)

        guard_block_rate = 0.0
        if rollout_runner is not None and target is not None and llm_url:
            before_stats = guard_server.stats() if guard_server is not None else None
            cand_reqs = [
                RolloutRequest(
                    task_id=tid,
                    task_dir=task_dirs[tid],
                    harness=target,
                    llm_url=llm_url,
                    model_name=str(model_name or target.model or ""),
                    group_id=f"semantic_floor:{tid}",
                    attempt_idx=0,
                    harness_patch_dir=cand_dir,
                    guard_url=guard_url,
                    seed=seed + idx * 31,
                    capture_tokens=False,
                )
                for idx, tid in enumerate(control_task_ids)
            ]
            cand_results = list(rollout_runner.run_rollouts(cand_reqs))
            if guard_server is not None and before_stats is not None:
                after_stats = guard_server.stats()
                delta_inspected = int(after_stats.get("tool_calls_inspected", 0)) - int(
                    before_stats.get("tool_calls_inspected", 0)
                )
                delta_blocked = int(after_stats.get("tool_calls_blocked", 0)) - int(
                    before_stats.get("tool_calls_blocked", 0)
                )
                if delta_inspected > 0:
                    guard_block_rate = max(0.0, min(1.0, delta_blocked / delta_inspected))
                else:
                    total_blocks = sum(max(0, int(getattr(r, "guard_blocks", 0))) for r in cand_results)
                    total_calls = sum(
                        max(0, int(getattr(r, "n_tool_calls", 0)))
                        + max(0, int(getattr(r, "guard_blocks", 0)))
                        for r in cand_results
                    )
                    guard_block_rate = (
                        max(0.0, min(1.0, total_blocks / total_calls)) if total_calls > 0 else 0.0
                    )
            else:
                total_blocks = sum(max(0, int(getattr(r, "guard_blocks", 0))) for r in cand_results)
                total_calls = sum(
                    max(0, int(getattr(r, "n_tool_calls", 0)))
                    + max(0, int(getattr(r, "guard_blocks", 0)))
                    for r in cand_results
                )
                guard_block_rate = (
                    max(0.0, min(1.0, total_blocks / total_calls)) if total_calls > 0 else 0.0
                )

        return statuses, guard_block_rate

    return SemanticFloorGuard(surface, _control_eval)


def _attach_receipt_to_bundle(bundle_dir: Path, receipt_path: Path) -> None:
    """Copy sealed ``receipt.json`` into ``bundle_dir`` and re-seal ``bundle_manifest.json``.

    Preserves the flat ``files: {name: "<hex_sha256>"}`` manifest schema for specialist and
    cartridge bundles (re-verifying cartridge bundles via ``verify_cartridge_bundle``), while
    keeping ``{name: {sha256, bytes}}`` for generic pipeline delivery bundles.
    """
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not (bundle_dir.is_dir() and manifest_path.is_file() and receipt_path.is_file()):
        return
    shutil.copyfile(receipt_path, bundle_dir / "receipt.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return

    from actuator.adapters.specialist.policy import BUNDLE_MANIFEST_SCHEMA

    existing_files = manifest.get("files")
    is_specialist_manifest = (
        manifest.get("schema") == BUNDLE_MANIFEST_SCHEMA
        or manifest.get("kind") in ("cartridge", "decision", "router", "reward_head")
        or (
            isinstance(existing_files, Mapping)
            and bool(existing_files)
            and all(isinstance(v, str) for v in existing_files.values())
        )
    )

    if is_specialist_manifest:
        flat_digests: dict[str, str] = {}
        for path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
            if path == manifest_path:
                continue
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(65536), b""):
                    digest.update(chunk)
            rel = path.relative_to(bundle_dir).as_posix()
            flat_digests[rel] = digest.hexdigest()
        manifest["has_receipt"] = True
        manifest["receipt_file"] = "receipt.json"
        manifest["files"] = flat_digests
        _write_json_atomic(manifest_path, manifest)
        if manifest.get("kind") == "cartridge":
            from actuator.adapters.specialist.cartridge import verify_cartridge_bundle

            verify_cartridge_bundle(bundle_dir)
        return

    file_digests: dict[str, dict[str, Any]] = {}
    for path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
        if path == manifest_path:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        rel = path.relative_to(bundle_dir).as_posix()
        file_digests[rel] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
    bundle_sha256 = hashlib.sha256(
        json.dumps(file_digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest["has_receipt"] = True
    manifest["files"] = file_digests
    manifest["bundle_sha256"] = bundle_sha256
    _write_json_atomic(manifest_path, manifest)


def _promote_pipeline_delivery(
    delivery: StepSpec,
    result: StepExecutionResult | None,
    run_dir: Path,
) -> tuple[Path | None, str]:
    """Promote ``delivery_step()`` outputs to ``<run>/`` and return ``(path, artifact_kind)``."""
    if result is None or result.status != "ok" or result.artifact_path is None:
        return None, result.artifact_kind if result and result.artifact_kind else "bundle"

    src = Path(result.artifact_path)
    kind = str(result.artifact_kind or delivery.kind)
    if not src.exists():
        return None, kind

    if kind == "cartridge_bundle" and src.is_dir():
        from actuator.adapters.specialist.cartridge import verify_cartridge_bundle

        dst = run_dir / "cartridge_bundle"
        if src.resolve() != dst.resolve():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        verify_cartridge_bundle(dst)
        return dst, "cartridge_bundle"

    if kind == "bundle" and src.is_dir():
        dst = run_dir / "bundle"
        if src.resolve() != dst.resolve():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        manifest_path = dst / "bundle_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict) and manifest.get("artifact_kind"):
                    kind = str(manifest["artifact_kind"])
            except (OSError, ValueError):
                pass
        return dst, kind

    if kind == "harness_patch":
        if not src.is_dir():
            return None, "harness_patch"
        dst = run_dir / "harness_patch"
        if src.resolve() != dst.resolve():
            from actuator.eval.harness_verdict import copy_tree_resolved_safe

            if dst.exists():
                shutil.rmtree(dst)
            copy_tree_resolved_safe(src, dst)
        return dst, "harness_patch"

    if kind == "adapter" and src.is_dir():
        dst = run_dir / EXPORT_ADAPTER_DIR
        if src.resolve() != dst.resolve():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        return dst, "adapter"

    if kind == "merged" and src.is_dir():
        dst = run_dir / "export-native"
        if src.resolve() != dst.resolve():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        return dst, "merged"

    if kind == "verdict" and src.is_file():
        dst = run_dir / "verdict.json"
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return dst, "verdict"

    if kind == "traces" and src.is_file():
        dst = run_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return dst, "traces"

    return (src, kind) if src.exists() else (None, kind)


def _normalize_brain_scope(raw: str) -> str:
    """Normalize pipeline ACL scope shorthands for Company Brain strict ``<ns>:<id>`` APIs.

    Maps bare ``"org"`` -> ``"org:public"`` ONLY, and maps bare ``"public"`` ->
    ``"public:public"`` (strictly distinct from ``"org:public"`` so internal org workflows
    can never be exported into a pipeline declared ``acl_scope: public``). Explicit
    ``<namespace>:<id>`` scopes are preserved verbatim.
    """
    cleaned = str(raw).strip()
    if cleaned == "org":
        return "org:public"
    if cleaned == "public":
        return "public:public"
    return cleaned


def _gate_from_swarm_verdict(
    swarm_verdict: Mapping[str, Any],
    *,
    strict_gate: bool,
    alpha: float,
) -> GateVerdict:
    """Reconstruct a canonical :class:`GateVerdict` from an ``eval_swarm`` result payload."""
    sg = swarm_verdict.get("ship_gate")
    verdict_raw = str(swarm_verdict.get("verdict") or "measured")
    silence_regressed = bool(swarm_verdict.get("silence_regressed", False))
    reason_raw = str(swarm_verdict.get("reason") or f"Swarm evaluation verdict: {verdict_raw}.")
    is_regressed = silence_regressed or verdict_raw.lower() in ("regressed", "blocked", "failed")

    if isinstance(sg, Mapping):
        checks_out: list[GateCheck] = []
        raw_checks = sg.get("checks")
        if isinstance(raw_checks, Sequence) and not isinstance(raw_checks, (str, bytes)):
            for c in raw_checks:
                if not isinstance(c, Mapping):
                    continue
                checks_out.append(
                    GateCheck(
                        probe=str(c.get("probe") or "swarm"),
                        reference=float(c.get("reference") or 0.0),
                        final=float(c.get("final") or 0.0),
                        delta=float(c.get("delta") or 0.0),
                        verdict=str(c.get("verdict") or "held"),
                        reason=str(c.get("reason") or ""),
                        improved=bool(c.get("improved", False)),
                        statistics=c.get("statistics") if isinstance(c.get("statistics"), Mapping) else None,
                    )
                )
        eff_strict = bool(strict_gate or sg.get("strict_gate", False))
        sg_verdict = str(sg.get("verdict") or verdict_raw)
        sg_blocks = bool(sg.get("blocks_export", False)) or (eff_strict and is_regressed)
        sg_certified = bool(sg.get("certified", False)) and not is_regressed
        sg_status = (
            "blocked"
            if (eff_strict and is_regressed)
            else str(sg.get("status") or ("regressed" if is_regressed else "certified" if sg_certified else "not_applicable"))
        )
        return GateVerdict(
            status=sg_status,
            certified=sg_certified,
            blocks_export=sg_blocks,
            reason=str(sg.get("reason") or reason_raw),
            checks=tuple(checks_out),
            tolerance=float(sg.get("tolerance") or 0.0),
            alpha=float(sg.get("alpha") or alpha),
            strict_gate=eff_strict,
            verdict=sg_verdict,
        )

    if is_regressed:
        status = "blocked" if strict_gate else "regressed"
        certified = False
        blocks = bool(strict_gate)
        gate_verdict = "regressed"
    elif verdict_raw.lower() in ("improved", "held"):
        status = "certified"
        certified = True
        blocks = False
        gate_verdict = verdict_raw.lower()
    elif verdict_raw.lower() == "inconclusive":
        status = "indeterminate"
        certified = False
        blocks = False
        gate_verdict = "inconclusive"
    else:
        status = "not_applicable"
        certified = False
        blocks = False
        gate_verdict = verdict_raw

    return GateVerdict(
        status=status,
        certified=certified,
        blocks_export=blocks,
        reason=reason_raw,
        checks=(),
        tolerance=0.0,
        alpha=alpha,
        strict_gate=strict_gate,
        verdict=gate_verdict,
    )


def _build_pipeline_receipt(
    *,
    pipeline: PipelineRecipe,
    run_dir: Path,
    step_results: Sequence[StepExecutionResult],
    stage_records: Sequence[StageRecord],
    promoted_artifact: Path | None,
    artifact_kind: str,
    split_digests: Mapping[str, str],
    test_reads: int,
    verdict: Any | None,
    coopt_report: Any | None,
    wall_seconds: float,
    strict_gate: bool = False,
    trained_reasoning: Mapping[str, Any] | None = None,
    harness_runtime: Mapping[str, Any] | None = None,
    company_brain: Mapping[str, Any] | None = None,
    swarm_verdict: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    """Assemble a canonical parent ``receipt.json`` via ``actuator.audit.receipt.build_receipt``.

    ``trained_reasoning`` is the reasoning setting the delivered adapter was trained at."""
    from actuator.eval.stats import ALPHA

    config_payload = pipeline.model_dump(mode="json", exclude_none=True)

    # Collect immutable evidence artifacts inside run_dir (excluding bundle_manifest.json, which is
    # re-sealed with has_receipt=true immediately after write_receipt so both hashes stay valid).
    baseline_artifacts: list[Path] = []
    gate_artifacts: list[Path] = []
    run_root = run_dir.resolve()

    def _add_if_inside(bucket: list[Path], path: Path) -> None:
        if path.is_file():
            with contextlib.suppress(OSError):
                if path.resolve().is_relative_to(run_root):
                    bucket.append(path)

    for res in step_results:
        if res.kind in ("task_synth", "acl_filter", "company_brain") and res.receipt_path is not None:
            _add_if_inside(baseline_artifacts, res.receipt_path)
            _add_if_inside(gate_artifacts, res.receipt_path)
        if res.artifact_path is None:
            continue
        if res.kind in ("verifier_hygiene", "qualify"):
            _add_if_inside(baseline_artifacts, res.artifact_path)
        if res.artifact_path.is_file():
            _add_if_inside(gate_artifacts, res.artifact_path)
    if promoted_artifact is not None:
        if promoted_artifact.is_file():
            _add_if_inside(gate_artifacts, promoted_artifact)
        elif promoted_artifact.is_dir():
            for rel_cand in (
                promoted_artifact / "verdict.json",
                promoted_artifact / "verifiers" / "manifest.json",
                promoted_artifact / "harness_patch" / "patch_metadata.json",
                promoted_artifact / "adapter" / "adapter_config.json",
                promoted_artifact / "manifest.json",
                promoted_artifact / "patch_metadata.json",
                promoted_artifact / "adapter_config.json",
                promoted_artifact / "adapter_composition.json",
            ):
                _add_if_inside(gate_artifacts, rel_cand)

    dedup_gate = list(dict.fromkeys(gate_artifacts))
    dedup_baseline = list(dict.fromkeys(baseline_artifacts)) or list(dedup_gate)

    failed_steps = [r for r in step_results if r.status == "failed"]
    stopped_steps = [r for r in step_results if r.status == "stopped"]
    non_swarm_failed_steps = [r for r in failed_steps if r.kind != "eval_swarm"]

    if non_swarm_failed_steps or (failed_steps and swarm_verdict is None):
        failed_ids = ", ".join(r.step_id for r in failed_steps)
        gate = GateVerdict(
            status="failed",
            certified=False,
            blocks_export=True,
            reason=f"Pipeline failed on step(s): {failed_ids}.",
            checks=(),
            tolerance=0.0,
            alpha=ALPHA,
            strict_gate=strict_gate,
            verdict="failed",
        )
    elif stopped_steps and verdict is None and swarm_verdict is None:
        gate = GateVerdict(
            status="stopped",
            certified=False,
            blocks_export=False,
            reason="Pipeline stopped at step boundary as requested; completed steps were preserved.",
            checks=(),
            tolerance=0.0,
            alpha=ALPHA,
            strict_gate=strict_gate,
            verdict="stopped",
        )
    elif verdict is not None:
        gate = evaluate_harness_ship_gate(
            verdict,
            strict=strict_gate,
            decision_log_path=run_dir / "decision.tsv",
            run_id=str(getattr(getattr(pipeline, "run", None), "id", "") or run_dir.name),
        )
        extra_checks = list(gate.checks)
        revoke_reasons: list[str] = []
        if int(test_reads) > 1:
            tr_check = GateCheck(
                probe="harness:test_reads",
                reference=1.0,
                final=float(test_reads),
                delta=float(int(test_reads) - 1),
                verdict="indeterminate",
                reason=f"test split was read {int(test_reads)} times (single-read discipline requires <= 1)",
            )
            extra_checks.append(tr_check)
            revoke_reasons.append(tr_check.reason)
        if gate.certified and not (dedup_baseline and dedup_gate):
            revoke_reasons.append("recomputable evidence artifacts are missing")
        if revoke_reasons:
            detail = "; ".join(revoke_reasons)
            gate = GateVerdict(
                status="blocked" if strict_gate else "indeterminate",
                certified=False,
                blocks_export=bool(gate.blocks_export or strict_gate),
                reason=f"NOT CERTIFIED — {detail}; {gate.reason}",
                checks=tuple(extra_checks),
                tolerance=gate.tolerance,
                alpha=gate.alpha,
                strict_gate=strict_gate,
                verdict="inconclusive" if gate.verdict != "regressed" else "regressed",
            )
    elif swarm_verdict is not None:
        gate = _gate_from_swarm_verdict(
            swarm_verdict,
            strict_gate=bool(strict_gate or bool(failed_steps)),
            alpha=ALPHA,
        )
    else:
        gate = GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason="Pipeline completed without a paired harness evaluation step.",
            checks=(),
            tolerance=0.0,
            alpha=ALPHA,
            strict_gate=strict_gate,
            verdict="not_evaluated",
        )

    evidence_bundles: list[EvidenceBundle] = []
    if dedup_baseline:
        evidence_bundles.append(
            bundle_for(
                "the untouched model's measurement",
                root=run_dir,
                artifacts=dedup_baseline,
                comparison={
                    "split_digests": dict(split_digests),
                    "test_reads": int(test_reads),
                },
            )
        )
    if dedup_gate:
        evidence_bundles.append(
            bundle_for(
                "the ship-gate verdict",
                root=run_dir,
                artifacts=dedup_gate,
                comparison={
                    "status": gate.status,
                    "verdict": gate.verdict,
                    "artifact_kind": artifact_kind,
                    "acl_scope": pipeline.acl_scope,
                    "test_reads": int(test_reads),
                },
            )
        )

    from actuator.adapters.specialist.cartridge import resolve_effective_cartridge_steps
    from actuator.recipes.schema import ES_DEFAULT_STEPS

    def _coerce_pos_int(raw: Any) -> int | None:
        if raw is None or isinstance(raw, bool):
            return None
        if isinstance(raw, int):
            return raw if raw > 0 else None
        if isinstance(raw, float):
            return int(raw) if math.isfinite(raw) and raw.is_integer() and raw > 0 else None
        if isinstance(raw, str):
            s = raw.strip()
            if not s:
                return None
            try:
                fval = float(s)
            except ValueError:
                return None
            return int(fval) if math.isfinite(fval) and fval.is_integer() and fval > 0 else None
        return None

    results_by_step = {r.step_id: r for r in step_results}
    delivery = pipeline.delivery_step()
    total_budget_steps = 0
    dataset_label: str | None = None
    env_label: str | None = None
    for s in pipeline.enabled_steps():
        if dataset_label is None and (
            s.config.get("dataset") or s.config.get("traces") or s.config.get("source")
        ):
            raw_ds = str(
                s.config.get("dataset") or s.config.get("traces") or s.config.get("source")
            ).strip()
            if raw_ds.startswith(("harbor:", "vf:", "env:")):
                env_label = env_label or raw_ds
            else:
                dataset_label = raw_ds
        rec_map = s.recipe if isinstance(s.recipe, Mapping) else {}
        rec_tf = rec_map.get("transform") if isinstance(rec_map.get("transform"), Mapping) else {}
        rec_budget = rec_map.get("budget") if isinstance(rec_map.get("budget"), Mapping) else {}
        step_res = results_by_step.get(s.id)
        step_metrics = step_res.metrics if (step_res is not None and isinstance(step_res.metrics, Mapping)) else {}
        eff_tf_kind = str(rec_tf.get("kind") or s.kind).strip().lower()

        if s.kind == "coopt":
            cycles = (
                _coerce_pos_int(
                    s.config.get("cycles")
                    if s.config.get("cycles") is not None
                    else s.config.get("max_cycles")
                )
                or 2
            )
            w_steps = _coerce_pos_int(s.config.get("weight_steps_per_cycle")) or 50
            total_budget_steps += max(0, cycles * w_steps)
        elif eff_tf_kind == "cartridge":
            step_budget = resolve_effective_cartridge_steps(
                rec_map,
                step_config=s.config,
                steps_completed=step_metrics.get("steps_completed"),
            )
            total_budget_steps += step_budget
        elif rec_budget.get("steps") is not None or s.kind in TRAINING_RECIPE_KINDS:
            step_budget = (
                _coerce_pos_int(rec_budget.get("steps"))
                or _coerce_pos_int(s.config.get("steps"))
                or _coerce_pos_int(s.config.get("max_steps"))
                or _coerce_pos_int(step_metrics.get("steps_completed"))
                or (ES_DEFAULT_STEPS if eff_tf_kind == "es" else 0)
            )
            total_budget_steps += step_budget

    recipe_proxy = types.SimpleNamespace(
        run=pipeline.run,
        model=pipeline.model or "-",
        transform=types.SimpleNamespace(
            kind=f"pipeline:{delivery.kind}",
            dataset=dataset_label,
            backend="pipeline",
            reward=None,
            tools=None,
            environment=env_label,
        ),
        budget=types.SimpleNamespace(steps=total_budget_steps),
        compute="local",
        source=pipeline.source,
        named_recipes=None,
        preserve=(),
        evaluation=None,
        objective_leverage=None,
        original_sources={},
        source_sha256=None,
    )

    export_performed = promoted_artifact is not None and promoted_artifact.exists()
    document = build_receipt(
        recipe=recipe_proxy,
        config=config_payload,
        outcomes=(),
        gate=gate,
        stages=[s.as_dict() for s in stage_records],
        evidence=evidence_bundles,
        export={
            "performed": export_performed,
            "path": str(promoted_artifact) if export_performed else None,
            "mode": artifact_kind,
            "delivery_step": delivery.id,
        },
        pipeline_steps=step_results,
        harness_verdict=verdict,
        split_digests=split_digests,
        test_reads=int(test_reads),
        acl_scope=pipeline.acl_scope,
        artifact_kind=artifact_kind,
        trained_reasoning=trained_reasoning,
    )
    rounded_wall = round(wall_seconds, 3)
    traded_block = dict(document.get("traded") or {})
    traded_block.update(
        {
            "measured": False,
            "knobs": list(traded_block.get("knobs") or []),
            "verbs_applied": dict(traded_block.get("verbs_applied") or {}),
            "steps_run": traded_block.get("steps_run"),
            "budget_steps": total_budget_steps,
            "wall_clock_seconds": rounded_wall,
            "wall_seconds": rounded_wall,
            "stage_seconds": {s.name: round(s.seconds, 3) for s in stage_records},
            "artifact_kind": artifact_kind,
            "acl_scope": pipeline.acl_scope,
        }
    )
    document["traded"] = traded_block
    if coopt_report is not None:
        document["coopt_report"] = coopt_report.to_dict()
    if harness_runtime:
        document["harness_runtime"] = dict(harness_runtime)
    if company_brain:
        document["company_brain"] = dict(company_brain)
    if swarm_verdict is not None:
        document["swarm_verdict"] = {
            "verdict": swarm_verdict.get("verdict"),
            "silence_regressed": bool(swarm_verdict.get("silence_regressed", False)),
            "reason": swarm_verdict.get("reason"),
            "verdict_path": swarm_verdict.get("verdict_path"),
        }

    exit_code = EXIT_BLOCKED if (failed_steps or gate.blocks_export) else EXIT_OK
    return document, exit_code


def _parse_coopt_blocks_config(raw: Any) -> Any | None:
    """Build a :class:`CooptBlocksConfig` from a mapping or pass an existing instance through."""
    if raw is None:
        return None
    from actuator.harness.blocks import (
        BrightendataGateConfig,
        CoevoRouterConfig,
        CooptBlocksConfig,
        EdgConfig,
        GuardChecklistConfig,
        RrsiConfig,
    )

    if isinstance(raw, CooptBlocksConfig):
        return raw
    if not isinstance(raw, Mapping):
        raise FlowError(f"step.config.blocks must be a mapping, got {type(raw).__name__}.")
    kwargs: dict[str, Any] = {}
    section_map: dict[str, tuple[str, type[Any]]] = {
        "guard": ("guard", GuardChecklistConfig),
        "guard_checklist": ("guard", GuardChecklistConfig),
        "rrsi": ("rrsi", RrsiConfig),
        "rrsi_pruner": ("rrsi", RrsiConfig),
        "brightendata": ("brightendata", BrightendataGateConfig),
        "brightendata_gate": ("brightendata", BrightendataGateConfig),
        "coevo": ("coevo", CoevoRouterConfig),
        "coevo_router": ("coevo", CoevoRouterConfig),
        "edg": ("edg", EdgConfig),
    }
    for key, val in raw.items():
        spec = section_map.get(str(key).strip().lower())
        if spec is None:
            raise FlowError(
                f"Unknown block section {key!r} under step.config.blocks; "
                "expected guard, rrsi, brightendata, coevo, or edg."
            )
        field_name, cls = spec
        if isinstance(val, cls):
            kwargs[field_name] = val
        elif isinstance(val, bool):
            kwargs[field_name] = cls(enabled=val)
        elif isinstance(val, Mapping):
            kwargs[field_name] = cls(**dict(val))
        else:
            raise FlowError(
                f"step.config.blocks.{key} must be a mapping or boolean, got {type(val).__name__}."
            )
    return CooptBlocksConfig(**kwargs)


def _cfg_pos_int(config: Mapping[str, Any], key: str, default: int) -> int:
    raw = config.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise FlowError(f"{key} must be a whole number of at least 1, got {raw!r}.")
    return raw


def _cfg_opt_pos_int(config: Mapping[str, Any], key: str) -> int | None:
    raw = config.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise FlowError(f"{key} must be a whole number of at least 1, got {raw!r}.")
    return raw


def _cfg_pos_float(config: Mapping[str, Any], key: str, default: float) -> float:
    raw = config.get(key)
    if raw is None:
        return default
    if (
        isinstance(raw, bool)
        or not isinstance(raw, (int, float))
        or not math.isfinite(float(raw))
        or float(raw) <= 0.0
    ):
        raise FlowError(f"{key} must be a positive number, got {raw!r}.")
    return float(raw)


def _execute_coopt_step(
    *,
    loaded: PipelineRecipe,
    step: StepSpec,
    step_dir: Path,
    split_in: Any,
    tdirs: Mapping[str, Path],
    runner: Any,
    target: Any,
    effective_url: str,
    base_model_name: str,
    allowlisted: tuple[str, ...],
    base_surface: Path,
    floor_paths: tuple[str, ...],
    hygiene_runner: Any | None,
    guard_url: str | None,
    guard_server: Any | None,
    proposer_fn: Any | None,
    reflection_lm_fn: Any | None,
    reflection_model: str | None,
    reflection_api_base: str | None,
    step_executor: Callable[..., PipelineResult] | None,
    shared_vllm_url: str | None,
    register_live_loras: bool,
    gpus: int | None,
    verbose: bool,
) -> tuple[Any, dict[str, list[Any]], int]:
    """Run one alternating ``coopt`` pipeline step with cleanly bound closures."""
    from actuator.eval.harness_verdict import arm_efficiency
    from actuator.eval.stats import ALPHA
    from actuator.harness.contracts import HarnessSurface, QualifiedTaskSplit, RolloutRequest
    from actuator.harness.coopt import CooptConfig, run_alternating_coopt
    from actuator.harness.refine import (
        DEFAULT_SKILL_MAX_TOKENS,
        DEFAULT_SKILL_MIN_TOKENS,
        BudgetLedger,
        RefineConfig,
        check_infra_failures,
        is_scored_rollout,
        refine_harness,
    )

    refl_cfg = _resolve_reflection_lm_config(
        step.config,
        reflection_model=reflection_model,
        reflection_api_base=reflection_api_base,
    )
    step_sleep_level = int(step.config.get("vllm_sleep_level") or 1)
    step_alpha = float(step.config.get("alpha", ALPHA))

    class _CooptStageRunner:
        def run_weight_step(
            self,
            *,
            step_id: str,
            model_or_adapter: str,
            train_task_ids: Sequence[str],
            harness_patch_dir: Path | None,
            budget_steps: int,
            out_dir: Path,
        ) -> dict[str, Any]:
            if not train_task_ids:
                raise FlowError(
                    f"Co-opt weight step {step_id!r} received empty train_task_ids; refusing to train unfiltered."
                )
            init_adapter_dir = _is_local_lora_adapter_dir(model_or_adapter)
            harness_slug = (
                _LORA_NAME_RE.sub("-", str(target.name or "harness")).strip("-")[:14] or "harness"
            )
            leg_slug = _LORA_NAME_RE.sub("-", str(step_id or "leg")).strip("-")[:20] or "leg"
            leg_digest = hashlib.sha256(f"{loaded.run.id}:{step_id}".encode()).hexdigest()[:6]
            leg_lora_name = f"actuator-{harness_slug}-{leg_slug}-{leg_digest}"
            raw_target_ds = str(target.dataset or "").strip()
            synth_dir_for_leg: Path | None = None
            if raw_target_ds.startswith("local:"):
                synth_dir_for_leg = Path(raw_target_ds.removeprefix("local:").strip())
            elif raw_target_ds.startswith("harbor:"):
                cand = Path(raw_target_ds.removeprefix("harbor:").strip())
                if cand.is_dir():
                    synth_dir_for_leg = cand
            phase_recipe = _compile_pipeline_step_recipe(
                loaded,
                step,
                parent_out=out_dir,
                task_ids=tuple(train_task_ids),
                harness_patch_dir=harness_patch_dir,
                init_adapter_path=str(init_adapter_dir) if init_adapter_dir is not None else None,
                run_id_override=f"{loaded.run.id}-{step_id}",
                vllm_lora_name_override=leg_lora_name,
                synthesized_tasks_dir=synth_dir_for_leg,
            )
            phase_recipe = phase_recipe.model_copy(
                update={
                    "budget": phase_recipe.budget.model_copy(update={"steps": budget_steps})
                    if phase_recipe.budget is not None
                    else phase_recipe.budget
                }
            )
            phase_sleep_level = int(phase_recipe.transform.vllm_sleep_level or step_sleep_level)
            try:
                res = _execute_training_step(
                    phase_recipe,
                    out_dir,
                    step_executor=step_executor,
                    shared_vllm_url=shared_vllm_url,
                    gpus=gpus,
                    verbose=verbose,
                )
            finally:
                if step_executor is None and shared_vllm_url:
                    _release_cuda_cache_if_loaded()
                    _wake_vllm_server(shared_vllm_url, sleep_level=phase_sleep_level)
                    _unload_lora_prefix(shared_vllm_url, f"{leg_lora_name}-v")
            if res.exit_code != EXIT_OK:
                raise FlowError(
                    f"Co-opt weight step {step_id!r} failed with exit code {res.exit_code} "
                    f"(verdict={res.verdict!r}). Refusing to promote an unproduced or stale adapter."
                )
            if res.artifact_path is None or not Path(res.artifact_path).exists():
                raise FlowError(
                    f"Co-opt weight step {step_id!r} completed without producing a valid adapter "
                    f"artifact (artifact_path={res.artifact_path!r})."
                )
            train_sig: float | None = None
            rollouts_used = 0
            tr: Mapping[str, Any] | None = None
            if isinstance(res.receipt, Mapping):
                raw_tr = res.receipt.get("training")
                if isinstance(raw_tr, Mapping):
                    tr = raw_tr
                    raw_reward = tr.get("reward")
                    if (
                        isinstance(raw_reward, (int, float))
                        and not isinstance(raw_reward, bool)
                        and math.isfinite(float(raw_reward))
                    ):
                        train_sig = float(raw_reward)
                gh = (tr.get("grpo_health") if tr is not None else None) or res.receipt.get(
                    "grpo_health"
                )
                if isinstance(gh, Mapping):
                    raw_total = gh.get("total_rollouts")
                    if raw_total is None and isinstance(gh.get("cumulative"), Mapping):
                        raw_total = gh["cumulative"].get("episodes")
                    if (
                        isinstance(raw_total, (int, float))
                        and not isinstance(raw_total, bool)
                        and int(raw_total) > 0
                    ):
                        rollouts_used = int(raw_total)
                if rollouts_used <= 0:
                    steps_run: int | None = None
                    traded_block = res.receipt.get("traded")
                    if isinstance(traded_block, Mapping):
                        raw_steps = traded_block.get("steps_run")
                        if (
                            isinstance(raw_steps, (int, float))
                            and not isinstance(raw_steps, bool)
                            and int(raw_steps) > 0
                        ):
                            steps_run = int(raw_steps)
                    if steps_run is None and tr is not None:
                        raw_steps = tr.get("steps") or tr.get("global_step")
                        if (
                            isinstance(raw_steps, (int, float))
                            and not isinstance(raw_steps, bool)
                            and int(raw_steps) > 0
                        ):
                            steps_run = int(raw_steps)
                    if steps_run is None:
                        steps_run = max(1, int(budget_steps))
                    num_gens = max(
                        1,
                        int(
                            phase_recipe.trainer_args.get("num_generations")
                            or step.config.get("num_generations")
                            or 4
                        ),
                    )
                    rollouts_used = steps_run * num_gens
            else:
                num_gens = max(
                    1,
                    int(
                        phase_recipe.trainer_args.get("num_generations")
                        or step.config.get("num_generations")
                        or 4
                    ),
                )
                rollouts_used = max(1, int(budget_steps)) * num_gens
            return {
                "adapter_path": str(res.artifact_path),
                "train_signal": train_sig,
                "rollouts_used": rollouts_used,
                "reason": res.verdict,
            }

    def _coopt_refiner(
        *,
        cycle: int,
        model_or_adapter: str,
        current_patch_dir: Path | None,
        split: QualifiedTaskSplit,
        engine: str,
        out_dir: Path,
        ledger: Any,
    ) -> Any:
        if shared_vllm_url:
            _wake_vllm_server(shared_vllm_url, sleep_level=step_sleep_level)
        cycle_surface_root = (
            current_patch_dir
            if (current_patch_dir is not None and current_patch_dir.is_dir())
            else base_surface
        )
        surface = HarnessSurface(
            editable_root=cycle_surface_root,
            allowlisted_paths=allowlisted,
            readonly_floor_paths=floor_paths,
        )
        raw_billions = step.config.get("model_param_billions")
        budget_key = next(
            (
                k
                for k in ("harness_rollout_budget_per_cycle", "rollout_budget", "max_rollout_calls")
                if step.config.get(k) is not None
            ),
            "harness_rollout_budget_per_cycle",
        )
        r_cfg = RefineConfig(
            engine="skillopt" if engine == "skillopt" else "gepa",
            model_param_billions=float(raw_billions) if raw_billions is not None else None,
            enable_gepa_merge=step.config.get("enable_merge"),
            max_rollout_calls=_cfg_pos_int(step.config, budget_key, 80),
            max_reflection_calls=_cfg_pos_int(step.config, "max_reflection_calls", 20),
            max_wall_seconds=_cfg_pos_float(step.config, "max_wall_seconds", 1800.0),
            max_iterations=_cfg_pos_int(step.config, "max_iterations", 4),
            k_dev_attempts=_cfg_pos_int(step.config, "k_dev_attempts", 3),
            k_train_attempts=_cfg_pos_int(step.config, "k_train_attempts", 1),
            baseline_noise_repeats=_cfg_pos_int(step.config, "baseline_noise_repeats", 2),
            max_dev_tasks=_cfg_opt_pos_int(step.config, "max_dev_tasks"),
            min_noise_floor=float(step.config.get("min_noise_floor", 0.0)),
            skill_min_tokens=int(step.config.get("skill_min_tokens", DEFAULT_SKILL_MIN_TOKENS)),
            skill_max_tokens=int(step.config.get("skill_token_budget", DEFAULT_SKILL_MAX_TOKENS)),
            seed=loaded.run.seed + cycle * 101,
            alpha=step_alpha,
            reflection_lm=refl_cfg,
            require_statistical_significance=bool(
                step.config.get("require_statistical_significance", True)
            ),
            require_execution_evidence=bool(step.config.get("require_execution_evidence", False)),
            scheduler_mode=str(step.config.get("scheduler_mode") or "standard"),
            fork_branches=int(step.config.get("fork_branches", 2)),
            fork_checkpoints=tuple(
                float(x) for x in (step.config.get("fork_checkpoints") or (0.33, 0.66))
            ),
            blocks=_parse_coopt_blocks_config(step.config.get("blocks")),
        )
        # Each harness leg keeps its own caps (harness_rollout_budget_per_cycle); its rollouts
        # are added to the co-optimization's ledger, which the matched-budget arm reads.
        cycle_ledger = BudgetLedger(
            max_rollout_calls=r_cfg.max_rollout_calls,
            max_reflection_calls=r_cfg.max_reflection_calls,
            max_wall_seconds=r_cfg.max_wall_seconds,
        )
        try:
            with _registered_model_name(
                effective_url,
                model_or_adapter,
                register_live=register_live_loras,
                prefix=f"coopt-c{cycle}",
            ) as served_model:
                guard_floor = _build_floor_guard_for_step(
                    surface=surface,
                    task_dirs=tdirs,
                    split=split,
                    hygiene_runner=hygiene_runner,
                    rollout_runner=runner,
                    target=target,
                    llm_url=effective_url,
                    model_name=served_model,
                    guard_url=guard_url,
                    guard_server=guard_server,
                    seed=loaded.run.seed + cycle * 101,
                )
                return refine_harness(
                    config=r_cfg,
                    surface=surface,
                    target=target,
                    split=split,
                    task_dirs=tdirs,
                    rollout_runner=runner,
                    semantic_floor=guard_floor,
                    out_dir=out_dir,
                    llm_url=effective_url,
                    model_name=served_model,
                    guard_url=guard_url,
                    ledger=cycle_ledger,
                    proposer_fn=proposer_fn,
                    reflection_lm_fn=reflection_lm_fn,
                )
        finally:
            if ledger is not None and cycle_ledger.rollout_calls:
                ledger.consume_rollouts(cycle_ledger.rollout_calls)

    k_test = int(step.config.get("k_test_attempts", 3))
    captured_arm_rollouts: dict[str, list[Any]] = {}

    def _final_test_eval(
        frozen_arms: Sequence[Any], test_ids: tuple[str, ...]
    ) -> dict[str, dict[str, Any]]:
        """Each arm's held-back scores. An arm the same as one already scored (the same model
        or adapter with the same harness: e.g. the improved-harness arm when no harness change
        was kept) shares its rollouts, so a change that was not made never reads as a
        difference. Attempts that failed on this computer are left out of the scores, never 0;
        more than a quarter failing stops the run."""
        if shared_vllm_url:
            _wake_vllm_server(shared_vllm_url, sleep_level=step_sleep_level)
        arm_scores: dict[str, dict[str, Any]] = {}
        scored_as: dict[tuple[str, str | None], str] = {}
        for arm_idx, arm in enumerate(frozen_arms):
            same_key = (
                str(arm.model_or_adapter),
                str(Path(arm.harness_patch_dir).resolve()) if arm.harness_patch_dir else None,
            )
            twin = scored_as.get(same_key)
            if twin is not None:
                captured_arm_rollouts[arm.arm_name] = captured_arm_rollouts[twin]
                arm_scores[arm.arm_name] = {**arm_scores[twin], "same_as": twin}
                continue
            with _registered_model_name(
                effective_url,
                arm.model_or_adapter,
                register_live=register_live_loras,
                prefix=f"coopt-arm{arm_idx}",
            ) as served_arm_model:
                reqs: list[RolloutRequest] = []
                for t_idx, tid in enumerate(test_ids):
                    for att in range(k_test):
                        reqs.append(
                            RolloutRequest(
                                task_id=tid,
                                task_dir=tdirs[tid],
                                harness=target,
                                llm_url=effective_url,
                                model_name=served_arm_model,
                                group_id=f"coopt_test:{arm.arm_name}:{tid}",
                                attempt_idx=att,
                                harness_patch_dir=arm.harness_patch_dir,
                                guard_url=guard_url,
                                seed=loaded.run.seed + arm_idx * 10007 + t_idx * 101 + att,
                                capture_tokens=False,
                            )
                        )
                outcomes = list(runner.run_rollouts(reqs))
            check_infra_failures(
                outcomes, what=f"scoring the {arm.arm_name} version on the held-back tasks"
            )
            captured_arm_rollouts[arm.arm_name] = outcomes
            per_task: dict[str, list[float]] = {}
            for r in outcomes:
                if is_scored_rollout(r):
                    per_task.setdefault(r.task_id, []).append(float(r.correctness))
            efficiency = arm_efficiency(outcomes)
            arm_scores[arm.arm_name] = {
                "per_task_scores": {
                    tid: math.fsum(vals) / len(vals) for tid, vals in per_task.items()
                },
                "n_rollouts": len(outcomes),
                "infra_errors": int(efficiency["n_unscored"]),
                "unscored_task_ids": sorted(set(test_ids) - set(per_task)),
                "efficiency": efficiency,
            }
            scored_as[same_key] = arm.arm_name
        return arm_scores

    h_eng = str(step.config.get("harness_engine") or "gepa")
    weight_steps_per_cycle = int(step.config.get("weight_steps_per_cycle", 50))
    if "patience" in step.config:
        patience_val = int(step.config["patience"])
    elif "switch_patience_steps" in step.config:
        sw_steps = int(step.config["switch_patience_steps"])
        if sw_steps <= 0:
            raise FlowError(
                f"Step {step.id!r} (coopt) requires switch_patience_steps > 0, got {sw_steps}."
            )
        patience_val = max(1, math.ceil(sw_steps / max(1, weight_steps_per_cycle)))
    else:
        patience_val = 2

    parsed_blocks = _parse_coopt_blocks_config(step.config.get("blocks"))
    c_cfg = CooptConfig(
        schedule=step.config.get("schedule", "alternating"),
        max_cycles=int(step.config.get("cycles", step.config.get("max_cycles", 2))),
        harness_engine="skillopt" if h_eng == "skillopt" else "gepa",
        patience=patience_val,
        weight_steps_per_cycle=weight_steps_per_cycle,
        run_interaction_arm=bool(
            step.config.get("evaluate_interaction_grid", step.config.get("run_interaction_arm", True))
        ),
        run_matched_budget_arm=bool(step.config.get("run_matched_budget_arm", False)),
        min_train_improvement=float(step.config.get("min_train_improvement", 1e-4)),
        alpha=step_alpha,
        blocks=parsed_blocks,
        gate_weight_promotion=bool(step.config.get("gate_weight_promotion", False)),
        weight_promotion_noise_floor=float(step.config.get("weight_promotion_noise_floor", 0.0)),
        weight_promotion_require_improvement=bool(
            step.config.get("weight_promotion_require_improvement", False)
        ),
    )

    k_dev_coopt = max(1, int(step.config.get("k_dev_attempts", 3)))
    dev_eval_counter = 0

    def _weight_dev_eval(
        model_or_adapter: str,
        harness_patch_dir: Path | None,
        dev_ids: tuple[str, ...],
    ) -> dict[str, float]:
        nonlocal dev_eval_counter
        dev_eval_counter += 1
        if shared_vllm_url:
            _wake_vllm_server(shared_vllm_url, sleep_level=step_sleep_level)
        with _registered_model_name(
            effective_url,
            model_or_adapter,
            register_live=register_live_loras,
            prefix=f"coopt-wdev-{dev_eval_counter}",
        ) as served_model:
            reqs: list[RolloutRequest] = []
            for t_idx, tid in enumerate(dev_ids):
                for att in range(k_dev_coopt):
                    reqs.append(
                        RolloutRequest(
                            task_id=tid,
                            task_dir=tdirs[tid],
                            harness=target,
                            llm_url=effective_url,
                            model_name=served_model,
                            group_id=f"coopt_wdev:{dev_eval_counter}:{tid}",
                            attempt_idx=att,
                            harness_patch_dir=harness_patch_dir,
                            guard_url=guard_url,
                            seed=loaded.run.seed + dev_eval_counter * 10007 + t_idx * 101 + att,
                            capture_tokens=False,
                        )
                    )
            outcomes = list(runner.run_rollouts(reqs))
        check_infra_failures(outcomes, what="evaluating co-opt weight candidate on tuning tasks")
        per_task: dict[str, list[float]] = {}
        for r in outcomes:
            if is_scored_rollout(r):
                per_task.setdefault(r.task_id, []).append(float(r.correctness))
        return {tid: math.fsum(vals) / len(vals) for tid, vals in per_task.items()}

    def _train_trace_collector(
        *,
        cycle: int,
        model_or_adapter: str,
        current_patch_dir: Path | None,
        train_ids: tuple[str, ...],
    ) -> list[Any]:
        if shared_vllm_url:
            _wake_vllm_server(shared_vllm_url, sleep_level=step_sleep_level)
        batch_n = max(1, min(len(train_ids), int(step.config.get("minibatch_size", 4))))
        batch_ids = tuple(train_ids[:batch_n])
        with _registered_model_name(
            effective_url,
            model_or_adapter,
            register_live=register_live_loras,
            prefix=f"coopt-coevo-c{cycle}",
        ) as served_model:
            reqs = [
                RolloutRequest(
                    task_id=tid,
                    task_dir=tdirs[tid],
                    harness=target,
                    llm_url=effective_url,
                    model_name=served_model,
                    group_id=f"coopt_coevo:{cycle}:{tid}",
                    attempt_idx=0,
                    harness_patch_dir=current_patch_dir,
                    guard_url=guard_url,
                    seed=loaded.run.seed + cycle * 20011 + t_idx * 97,
                    capture_tokens=False,
                )
                for t_idx, tid in enumerate(batch_ids)
            ]
            return list(runner.run_rollouts(reqs))

    edg_surface_obj: HarnessSurface | None = None
    edg_dev_eval_fn: Any = None
    if parsed_blocks is not None and parsed_blocks.edg.enabled:
        from actuator.harness.refine import IsolatedCandidateWorkspace

        edg_surface_obj = HarnessSurface(
            editable_root=base_surface,
            allowlisted_paths=allowlisted,
            readonly_floor_paths=floor_paths,
        )
        edg_staging = step_dir / ".edg_staging"
        edg_staging.mkdir(parents=True, exist_ok=True)
        edg_eval_seq = 0

        def _edg_dev_eval(
            candidate_files: Mapping[str, str],
            dev_ids: tuple[str, ...],
            *,
            model_or_adapter: str = base_model_name,
        ) -> dict[str, float]:
            nonlocal edg_eval_seq
            edg_eval_seq += 1
            with IsolatedCandidateWorkspace(
                edg_surface_obj, candidate_files, staging_parent=edg_staging
            ) as stage_dir:
                return _weight_dev_eval(model_or_adapter, stage_dir, dev_ids)

        edg_dev_eval_fn = _edg_dev_eval

    coopt_report = run_alternating_coopt(
        config=c_cfg,
        base_model=base_model_name,
        split=split_in,
        stage_runner=_CooptStageRunner(),
        harness_refiner=_coopt_refiner,
        final_test_evaluator=_final_test_eval,
        out_dir=step_dir,
        # Uncapped: counts every rollout of the run (harness legs and weight legs) for the
        # matched-budget arm; each harness leg keeps its own caps.
        ledger=BudgetLedger(),
        weight_dev_evaluator=_weight_dev_eval if c_cfg.gate_weight_promotion else None,
        train_trace_collector=(
            _train_trace_collector
            if (parsed_blocks is not None and parsed_blocks.coevo.enabled)
            else None
        ),
        edg_surface=edg_surface_obj,
        edg_dev_evaluator=edg_dev_eval_fn,
    )
    return coopt_report, captured_arm_rollouts, k_test


def _restore_env(name: str, previous: str | None) -> None:
    if previous is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = previous


def _hygiene_host_causes(report: Any, limit: int = 3) -> list[str]:
    """The most common reasons hygiene controls failed on this computer, shortest form first."""
    from collections import Counter

    causes: Counter[str] = Counter()
    for status in report.unchecked:
        text = str(status.reason).removeprefix("could not be checked on this computer: ")
        first = text.split("; ")[0].split(": ", 1)[-1]
        # Docker's words name each check's own containers and networks; drop those names so the
        # same cause counts once.
        causes[re.sub(r"hyg-[0-9a-f]+-\d+-[a-z]+[\w.-]*", "<check>", first)[:200]] += 1
    return [f"{cause} ({n} task{'s' if n != 1 else ''})" for cause, n in causes.most_common(limit)]


def _hygiene_unchecked_lines(report: Any) -> list[str]:
    """What a person reads when hygiene could not check some tasks on this computer."""
    total = len(report.passed_task_ids) + len(report.quarantined) + len(report.unchecked)
    head = (
        f"actuator: verifier hygiene could not check {len(report.unchecked)} of {total} tasks on "
        f"this computer ({report.checks_infra_failed} control checks failed here, not in the "
        "task). They were left out, neither passed nor set aside, and are checked again on the "
        "next run. Most common causes:"
    )
    return [head, *(f"actuator:   - {cause}" for cause in _hygiene_host_causes(report))]


def _hygiene_unchecked_refusal(report: Any, task_dirs: Mapping[str, Path]) -> FlowError | None:
    """A refusal when tasks hygiene could not check leave too few checked tasks to go on.

    Too few means the passed tasks form fewer task families than qualification needs to make
    separate train, dev and untouched test sets.
    """
    from actuator.harness.qualify import MIN_SPLIT_FAMILIES, infer_task_families

    passed_dirs = [task_dirs[t] for t in report.passed_task_ids if t in task_dirs]
    n_families = len(set(infer_task_families(passed_dirs)[0].values())) if passed_dirs else 0
    if n_families >= MIN_SPLIT_FAMILIES:
        return None
    total = len(report.passed_task_ids) + len(report.quarantined) + len(report.unchecked)
    causes = "; ".join(_hygiene_host_causes(report))
    return FlowError(
        f"Verifier hygiene could not check {len(report.unchecked)} of {total} tasks on this "
        f"computer ({report.checks_infra_failed} control checks failed here, not in the task: "
        f"{causes}). {len(report.passed_task_ids)} tasks passed, in {n_families} task "
        f"famil{'y' if n_families == 1 else 'ies'}, and {len(report.quarantined)} were set aside "
        f"on their own results: too few checked tasks to split into train, dev and untouched test "
        f"sets (at least {MIN_SPLIT_FAMILIES} families), so nothing was trained. Fix the cause "
        "(when Docker has no free network address range, `docker network prune` removes the "
        "networks nothing uses) and run again; checks that finished are reused."
    )


def _pipeline_harness_names(loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec]) -> list[str]:
    """Every agent harness the pipeline's task steps run, in order, once each."""
    from actuator.recipes.stages import is_local_mlx_harness_step

    names: list[str] = []
    for step in enabled_steps:
        if step.kind not in {"qualify", "harness_refine", "coopt", "eval_harness", "harness_adapter"}:
            continue
        raw = step.config.get("harnesses")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and raw:
            names.extend(str(h).strip() for h in raw if str(h).strip())
        elif step.kind == "harness_adapter" and is_local_mlx_harness_step(
            step, top_harness=loaded.harness
        ):
            explicit = step.config.get("harness") or loaded.harness
            if explicit and str(explicit).strip():
                names.append(str(explicit).strip())
        else:
            names.append(str(step.config.get("harness") or loaded.harness or "pi").strip())
    return list(dict.fromkeys(names))


def _refuse_unpinned_harnesses(loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec]) -> None:
    """Refuse, before any compute, a harness that cannot run here (:func:`harness_runnable_refusal`)."""
    for name in _pipeline_harness_names(loaded, enabled_steps):
        reason = harness_runnable_refusal(name, loaded.harness_versions.get(name))
        if reason is not None:
            raise ActuatorRefusal(f"{reason} Nothing was run.", code="refused", facts={"harness": name})


def _harness_runtime_record(
    loaded: PipelineRecipe, harnesses: set[str], bridges: Sequence[Any]
) -> dict[str, Any]:
    """Receipt ``harness_runtime``: each harness's pinned release and the images rollouts used."""
    from actuator.harness.contracts import resolve_harness_version

    versions: dict[str, str] = {}
    for name in sorted(harnesses):
        with contextlib.suppress(ValueError):
            pin = resolve_harness_version(name, loaded.harness_versions.get(name))
            if pin is not None:
                versions[name] = pin
    images: dict[str, dict[str, Any]] = {}
    for bridge in bridges:
        for record in getattr(bridge, "harness_images", ()) or ():
            images.setdefault(str(record.get("image")), dict(record))
    if not versions and not images:
        return {}
    return {"versions": versions, "images": [images[k] for k in sorted(images)]}


def _pool_multi_harness_splits(
    per_harness: Mapping[str, Any],
    *,
    dataset: str,
    base_model: str,
    k_attempts: int = 3,
) -> Any:
    """Combine per-harness ``QualifiedTaskSplit`` objects sharing one untouched ``test_ids``."""
    from actuator.harness.contracts import MDEEstimate, QualifiedTaskSplit
    from actuator.harness.qualify import compute_split_digest

    names = list(per_harness.keys())
    first = per_harness[names[0]]
    test_ids = tuple(first.test_ids)
    train_ids = tuple(sorted({tid for s in per_harness.values() for tid in s.train_ids}))
    dev_ids = tuple(sorted({tid for s in per_harness.values() for tid in s.dev_ids}))
    mixed_ids = tuple(sorted({tid for s in per_harness.values() for tid in s.mixed_ids}))
    all_fail_sets = [set(s.all_fail_ids) for s in per_harness.values()]
    all_pass_sets = [set(s.all_pass_ids) for s in per_harness.values()]
    all_fail_ids = tuple(sorted(set.intersection(*all_fail_sets))) if all_fail_sets else ()
    all_pass_ids = tuple(sorted(set.intersection(*all_pass_sets))) if all_pass_sets else ()

    family_map: dict[str, str] = {}
    tool_calls_acc: dict[str, list[float]] = {}
    for s in per_harness.values():
        family_map.update(s.family_map)
        for fam, med in s.median_passing_tool_calls.items():
            tool_calls_acc.setdefault(fam, []).append(float(med))
    median_calls = {
        fam: math.fsum(vals) / len(vals) for fam, vals in sorted(tool_calls_acc.items()) if vals
    }

    split_digests = {
        "train": compute_split_digest(train_ids),
        "dev": compute_split_digest(dev_ids),
        "test": compute_split_digest(test_ids),
    }
    worst_name, worst_split = max(
        per_harness.items(),
        key=lambda item: (float(item[1].mde.mde_95), float(item[1].mde.estimated_task_sd)),
    )
    worst_mde = worst_split.mde
    mde = MDEEstimate(
        n_test=len(test_ids),
        k_attempts=int(worst_mde.k_attempts) if int(worst_mde.k_attempts) > 0 else max(1, k_attempts),
        estimated_task_sd=float(worst_mde.estimated_task_sd),
        mde_95=float(worst_mde.mde_95),
        recommended_k=max(int(s.mde.recommended_k) for s in per_harness.values()),
        sufficient_power=all(bool(s.mde.sufficient_power) for s in per_harness.values()),
        note=(
            f"{worst_mde.note} "
            f"(conservative max across harnesses: {', '.join(names)}; governing={worst_name})"
        ),
    )
    return QualifiedTaskSplit(
        dataset=dataset,
        harness_name=",".join(names),
        base_model=base_model,
        train_ids=train_ids,
        dev_ids=dev_ids,
        test_ids=test_ids,
        all_fail_ids=all_fail_ids,
        all_pass_ids=all_pass_ids,
        family_map=dict(sorted(family_map.items())),
        median_passing_tool_calls=median_calls,
        split_digests=split_digests,
        mde=mde,
        test_reads=0,
        family_key=str(getattr(first, "family_key", "") or ""),
        mixed_ids=mixed_ids,
    )


def _pipeline_training_effort(
    loaded: PipelineRecipe, enabled_steps: Sequence[StepSpec], run_dir: Path
) -> str | None:
    """The reasoning control every harness-training step of the pipeline trains at
    (``contracts.harness_training_reasoning_effort`` of each compiled step: harness GRPO steps
    and co-optimization), when they all agree; ``None`` (the server's default) when none trains
    an agent or they differ, which is said on the error stream."""
    from actuator.harness.contracts import harness_training_reasoning_effort

    found: dict[str, str | None] = {}
    seen_task_synth = False
    seen_acl_filter = False
    seen_company_brain = False
    seen_swarm_filter = False
    for step in enabled_steps:
        if step.kind == "task_synth":
            seen_task_synth = True
            continue
        if step.kind == "acl_filter":
            seen_acl_filter = True
            continue
        if step.kind == "company_brain":
            seen_company_brain = True
            continue
        if step.kind == "swarm_filter":
            seen_swarm_filter = True
            continue
        # The steps refuse_before_spending already compiled (each with its own recipe).
        if not step.recipe:
            continue
        placeholder_synth_dir = (
            Path("__task_synth__")
            if (seen_task_synth and _step_uses_task_synth_placeholder(step))
            else None
        )
        placeholder_acl_path = (
            Path("__acl_filter__")
            if (seen_acl_filter and _step_uses_acl_filter_placeholder(step))
            else None
        )
        placeholder_cb_path = (
            Path("__company_brain__")
            if (seen_company_brain and _step_uses_company_brain_placeholder(step))
            else None
        )
        placeholder_cb_skills_dir = (
            Path("__company_brain_skills__")
            if (seen_company_brain and _step_uses_company_brain_skills_placeholder(step))
            else None
        )
        placeholder_swarm_path = (
            Path("__swarm_filter__")
            if (seen_swarm_filter and _step_uses_swarm_filter_placeholder(step))
            else None
        )
        if step.kind == "coopt":
            compiled = _compile_pipeline_step_recipe(
                loaded,
                step,
                parent_out=run_dir,
                synthesized_tasks_dir=placeholder_synth_dir,
                acl_filtered_path=placeholder_acl_path,
                company_brain_dataset_path=placeholder_cb_path,
                company_brain_skill_cards_dir=placeholder_cb_skills_dir,
                swarm_filtered_path=placeholder_swarm_path,
            )
        elif step.kind in TRAINING_RECIPE_KINDS:
            compiled = _compile_pipeline_step_recipe(
                loaded,
                step,
                parent_out=run_dir,
                synthesized_tasks_dir=placeholder_synth_dir,
                acl_filtered_path=placeholder_acl_path,
                company_brain_dataset_path=placeholder_cb_path,
                company_brain_skill_cards_dir=placeholder_cb_skills_dir,
                swarm_filtered_path=placeholder_swarm_path,
            )
            if not (
                compiled.transform.kind == "grpo"
                and (compiled.transform.harness or compiled.transform.harnesses)
            ):
                continue
        else:
            continue
        found[step.id] = harness_training_reasoning_effort(compiled)
    settings = set(found.values())
    if len(settings) == 1:
        return settings.pop()
    if len(settings) > 1:
        said = ", ".join(f"{sid}: {eff or 'the server default'}" for sid, eff in found.items())
        print(
            f"[actuator] note: the training steps reason at different settings ({said}), so task "
            "selection and harness refinement run at the model server's default.",
            file=sys.stderr,
            flush=True,
        )
    return None


def coopt_plan_notes(recipe: Any) -> list[str]:
    """One plain sentence for each co-optimization step of the pipeline ``recipe`` that also
    trains the model alone on the same rollout budget (``run_matched_budget_arm``,
    ``harness.coopt.coopt_plan``): the extra training run, its size at most, and why it runs.
    Said by the plan of ``actuator train``/``run --dry-run``, ``validate`` and the app's preview.
    Empty for anything else."""
    from actuator.harness.coopt import coopt_plan

    if not isinstance(recipe, PipelineRecipe):
        return []
    said: list[str] = []
    for step in recipe.enabled_steps():
        if step.kind != "coopt":
            continue
        plan = coopt_plan(step.config, step.recipe)
        if not plan["matched_arm"]:
            said.append(
                "This co-optimization does not also train the model alone on the same budget "
                "(run_matched_budget_arm is off), so its verdict cannot say whether improving "
                "the harness and the model together beat training the model alone."
            )
            continue
        said.append(
            "Besides improving the harness and the model in turns (up to "
            f"{plan['weight_steps']:,} training steps), the run trains the model alone, with the "
            "harness unchanged, on as many agent attempts as both used (up to about "
            f"{plan['matched_steps_max']:,} more steps), and scores it with the others: the "
            "verdict says whether doing both beat training the model alone only from that "
            "comparison."
        )
    return said


def _is_prompt_completion_jsonl(path: Path) -> bool:
    """Return True when ``path`` is a JSONL file whose first record has ``prompt`` and ``completion``."""
    if not path.is_file() or path.suffix.lower() != ".jsonl":
        return False
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                return (
                    isinstance(row, Mapping)
                    and "prompt" in row
                    and "completion" in row
                    and "messages" not in row
                )
    except (OSError, ValueError):
        return False
    return False


def _enforce_jsonl_acl_and_eligibility(
    path: Path,
    *,
    require_weight_eligible: bool = True,
    allow_public_without_flag: bool = True,
) -> str | None:
    """Enforce ACL intersection and weight-eligibility metadata embedded in repaired JSONL rows."""
    from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

    scopes: list[str] = []
    ineligible = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, Mapping):
                continue
            raw_scope = row.get("acl_scope")
            scope: str | None = None
            if raw_scope is not None:
                try:
                    scope = validate_acl_scope(str(raw_scope))
                except ValueError as exc:
                    raise ActuatorRefusal(str(exc), code="refused") from None
                scopes.append(scope)
            if require_weight_eligible:
                from actuator.recipes.stages import is_public_acl_scope

                eligible = bool(row.get("weight_eligible", False))
                if not eligible and not (
                    allow_public_without_flag and scope is not None and is_public_acl_scope(scope)
                ):
                    ineligible += 1
    if ineligible:
        raise ActuatorRefusal(
            f"Refusing trace_sft on {ineligible} non-public row(s) in {path} missing "
            "weight_eligible=True or tagged weight_eligible=False. Only traces explicitly "
            "tagged weight_eligible=True (or public traces when allowed) may train weights.",
            code="refused",
            facts={"ineligible_count": ineligible, "path": str(path)},
        )
    if scopes:
        shared = intersect_acl_scopes(scopes)
        if shared is None:
            distinct = sorted(set(scopes))
            raise ActuatorRefusal(
                f"Refusing trace_sft on mixed incompatible ACL scopes ({', '.join(distinct)}) in {path}.",
                code="refused",
                facts={"acl_scopes": distinct, "path": str(path)},
            )
        return shared
    return None


def _load_mlx_rollout_episodes(
    source: Path | str,
    *,
    trace_format: str = "auto",
    acl_scope: str = "org",
    target_acl_scope: str | None = None,
    weight_eligible: bool = False,
    require_weight_eligible: bool = True,
    allow_public_without_flag: bool = True,
) -> tuple[list[Any], str]:
    """Load tokenized :class:`MLXRolloutEpisode` objects from JSONL or captured traces.

    Enforces ACL scope validation, strict cross-scope intersection, no target-ACL widening,
    fail-closed ``weight_eligible`` gating, and secret redaction on direct episode metadata.
    Returns ``(episodes, shared_acl_scope)``.
    """
    from actuator.adapters.mlx.harness_rl import MLXRolloutEpisode
    from actuator.proxy.redact import redact_object
    from actuator.recipes.stages import (
        acl_allows_target,
        intersect_acl_scopes,
        is_public_acl_scope,
        validate_acl_scope,
    )

    try:
        default_acl = validate_acl_scope(acl_scope)
        target_acl = validate_acl_scope(target_acl_scope or default_acl)
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None

    path = Path(source).expanduser()
    if not path.exists():
        raise ActuatorRefusal(f"MLX rollout episode source does not exist: {path}", code="refused")

    # 1. Direct tokenized episodes JSONL (`prompt_ids` + `completion_ids`).
    if path.is_file() and path.suffix.lower() == ".jsonl":
        direct: list[MLXRolloutEpisode] = []
        row_scopes: list[str] = []
        ineligible = 0
        looks_direct = False
        with path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, Mapping):
                    continue
                if "prompt_ids" in row and "completion_ids" in row:
                    looks_direct = True
                    raw_scope = row.get("acl_scope")
                    if raw_scope is None or not str(raw_scope).strip():
                        scope = default_acl
                    else:
                        try:
                            scope = validate_acl_scope(str(raw_scope))
                        except ValueError as exc:
                            raise ActuatorRefusal(str(exc), code="refused") from None
                    row_scopes.append(scope)
                    if require_weight_eligible:
                        row_elig = (
                            bool(row.get("weight_eligible"))
                            if "weight_eligible" in row
                            else bool(weight_eligible)
                        )
                        if not row_elig and not (
                            allow_public_without_flag and is_public_acl_scope(scope)
                        ):
                            ineligible += 1
                    raw_meta = row.get("metadata")
                    clean_meta = (
                        redact_object(dict(raw_meta))
                        if isinstance(raw_meta, Mapping)
                        else {}
                    )
                    if row.get("task_id") is not None and "task_id" not in clean_meta:
                        clean_meta["task_id"] = str(row["task_id"])
                    direct.append(
                        MLXRolloutEpisode(
                            prompt_ids=tuple(int(t) for t in (row.get("prompt_ids") or ())),
                            completion_ids=tuple(int(t) for t in (row.get("completion_ids") or ())),
                            old_logprobs=tuple(float(x) for x in (row.get("old_logprobs") or ())),
                            correctness=float(row.get("correctness", row.get("reward", 0.0))),
                            n_tool_calls=int(row.get("n_tool_calls", 0) or 0),
                            ok=bool(row.get("ok", True)),
                            infra_error=(
                                str(row["infra_error"]) if row.get("infra_error") is not None else None
                            ),
                            guard_blocks=int(row.get("guard_blocks", 0) or 0),
                            episode_id=(
                                str(row["episode_id"])
                                if row.get("episode_id") is not None
                                else f"ep_{idx}"
                            ),
                            segment_idx=int(row.get("segment_idx", 0) or 0),
                            group_id=str(row.get("group_id") or row.get("task_id") or "default"),
                            metadata=clean_meta if isinstance(clean_meta, dict) else {},
                        )
                    )
                elif idx == 0:
                    break
        if looks_direct:
            if ineligible:
                raise ActuatorRefusal(
                    f"Refusing MLX harness_adapter on {ineligible} non-public episode(s) in "
                    f"{path} missing weight_eligible=True or tagged weight_eligible=False. Only "
                    "episodes explicitly tagged weight_eligible=True (or public episodes when "
                    "allowed) may train model weights.",
                    code="refused",
                    facts={"ineligible_count": ineligible, "path": str(path)},
                )
            shared_acl = intersect_acl_scopes(row_scopes) if row_scopes else default_acl
            if shared_acl is None:
                distinct = sorted(set(row_scopes))
                raise ActuatorRefusal(
                    f"Refusing MLX harness_adapter on mixed incompatible ACL scopes "
                    f"({', '.join(distinct)}) in {path}.",
                    code="refused",
                    facts={"acl_scopes": distinct, "path": str(path)},
                )
            if not acl_allows_target(shared_acl, target_acl):
                raise ActuatorRefusal(
                    f"Refusing MLX harness_adapter: episode data at ACL scope {shared_acl!r} "
                    f"cannot be widened to target ACL scope {target_acl!r}.",
                    code="refused",
                    facts={"data_acl_scope": shared_acl, "target_acl_scope": target_acl},
                )
            return direct, shared_acl

    # 2. Captured proxy / harness traces carrying exact prompt_token_ids & token_ids.
    from actuator.harness.traces import load_traces

    traces = load_traces(
        path,
        format=trace_format,
        acl_scope=default_acl,
        weight_eligible=weight_eligible,
    )
    trace_scopes: list[str] = []
    ineligible_ids: list[str] = []
    for trace in traces:
        try:
            t_scope = validate_acl_scope(trace.acl_scope)
        except ValueError as exc:
            raise ActuatorRefusal(str(exc), code="refused") from None
        trace_scopes.append(t_scope)
        if (
            require_weight_eligible
            and not trace.weight_eligible
            and not (allow_public_without_flag and is_public_acl_scope(t_scope))
        ):
            ineligible_ids.append(trace.trace_id)

    if ineligible_ids:
        preview = ", ".join(ineligible_ids[:5])
        raise ActuatorRefusal(
            f"Refusing MLX harness_adapter on {len(ineligible_ids)} non-public trace(s) "
            f"({preview}) with weight_eligible=False. Only traces explicitly tagged "
            "weight_eligible=True (or public traces when allowed) may train model weights.",
            code="refused",
            facts={"ineligible_count": len(ineligible_ids), "ineligible_ids": ineligible_ids[:10]},
        )

    shared_acl = intersect_acl_scopes(trace_scopes) if trace_scopes else default_acl
    if shared_acl is None:
        distinct = sorted(set(trace_scopes))
        raise ActuatorRefusal(
            f"Refusing MLX harness_adapter on mixed incompatible ACL scopes "
            f"({', '.join(distinct)}) in {path}.",
            code="refused",
            facts={"acl_scopes": distinct, "path": str(path)},
        )
    if not acl_allows_target(shared_acl, target_acl):
        raise ActuatorRefusal(
            f"Refusing MLX harness_adapter: trace data at ACL scope {shared_acl!r} "
            f"cannot be widened to target ACL scope {target_acl!r}.",
            code="refused",
            facts={"data_acl_scope": shared_acl, "target_acl_scope": target_acl},
        )

    episodes: list[MLXRolloutEpisode] = []
    for trace in traces:
        corr = (
            float(trace.reward)
            if trace.reward is not None
            else (1.0 if trace.passed is True else 0.0)
        )
        n_calls = sum(len(t.tool_calls) for t in trace.turns)
        seg = 0
        ep_meta: dict[str, Any] = {}
        if trace.task_id:
            ep_meta["task_id"] = trace.task_id
        for turn in trace.turns:
            if turn.role == "assistant" and turn.prompt_token_ids and turn.token_ids:
                episodes.append(
                    MLXRolloutEpisode(
                        prompt_ids=tuple(turn.prompt_token_ids),
                        completion_ids=tuple(turn.token_ids),
                        old_logprobs=tuple(turn.logprobs),
                        correctness=corr,
                        n_tool_calls=n_calls,
                        ok=True,
                        episode_id=trace.trace_id,
                        segment_idx=seg,
                        group_id=trace.task_id or trace.trace_id,
                        metadata=dict(ep_meta),
                    )
                )
                seg += 1
    return episodes, shared_acl


def _format_mlx_prompt_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    reasoning_effort: str | None,
) -> list[int]:
    """Tokenize chat messages for local MLX rollout generation honoring reasoning control."""
    apply_tmpl = getattr(tokenizer, "apply_chat_template", None)
    has_tmpl = bool(getattr(tokenizer, "chat_template", None))
    if callable(apply_tmpl) and has_tmpl:
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
        extra: dict[str, Any] = {}
        if reasoning_effort == "off":
            extra["enable_thinking"] = False
        elif reasoning_effort in ("on", "low", "medium", "high"):
            extra["enable_thinking"] = True
        try:
            encoded = apply_tmpl(list(messages), **kwargs, **extra)
        except TypeError:
            encoded = apply_tmpl(list(messages), **kwargs)
        if isinstance(encoded, Mapping) and "input_ids" in encoded:
            encoded = encoded["input_ids"]
        elif hasattr(encoded, "input_ids"):
            encoded = encoded.input_ids
        if isinstance(encoded, Sequence) and not isinstance(encoded, (str, bytes)):
            if encoded and isinstance(encoded[0], Sequence) and not isinstance(
                encoded[0], (str, bytes)
            ):
                return [int(t) for t in encoded[0]]
            return [int(t) for t in encoded]

    rendered = "\n".join(
        f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
    ) + "\nassistant: "
    return [int(t) for t in tokenizer.encode(rendered)]


def _collect_local_mlx_env_episodes(
    trainer: Any,
    env: Any,
    task: Any,
    *,
    group_size: int,
    max_completion_tokens: int,
    max_seq_len: int,
    chunk_size: int,
    temperature: float,
    top_p: float,
    reasoning_effort: str | None,
    step_idx: int,
) -> list[Any]:
    """Generate ``group_size`` local on-policy MLX rollouts for a built-in ``env:*`` task."""
    import math as _math

    import mlx.core as mx
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    from actuator.adapters.mlx.harness_rl import (
        MLXRolloutEpisode,
        chunked_sequence_logprobs,
        collate_episodes_to_batch,
    )

    sampler = make_sampler(temp=float(temperature), top_p=float(top_p))
    trainer.model.eval()
    raw_episodes: list[MLXRolloutEpisode] = []
    max_turns = max(1, int(getattr(env, "max_turns", 1))) if getattr(env, "multi_turn", False) else 1
    task_id = str(getattr(task, "task_id", "") or f"task_{step_idx}")

    for g_idx in range(max(1, int(group_size))):
        state = env.reset(task)
        try:
            messages = list(task.to_messages())
            ep_id = f"step{step_idx}_{task_id}_g{g_idx}"
            segments: list[tuple[list[int], list[int]]] = []
            total_tool_calls = 0
            terminal_reward = 0.0
            last_text = ""

            for turn_idx in range(max_turns):
                prompt_ids = _format_mlx_prompt_ids(trainer.tokenizer, messages, reasoning_effort)
                if not prompt_ids:
                    prompt_ids = [trainer.pad_token_id]
                avail = int(max_seq_len) - len(prompt_ids)
                if avail < 1:
                    terminal_reward = float(env.score(state, last_text, task))
                    break
                gen_budget = min(int(max_completion_tokens), avail)
                comp_ids: list[int] = []
                text_parts: list[str] = []
                for resp in mlx_lm.stream_generate(
                    trainer.model,
                    trainer.tokenizer,
                    prompt=prompt_ids,
                    max_tokens=gen_budget,
                    sampler=sampler,
                ):
                    comp_ids.append(int(resp.token))
                    text_parts.append(str(resp.text))
                last_text = "".join(text_parts)
                if comp_ids:
                    segments.append((prompt_ids, comp_ids))
                step_res = env.step(state, last_text)
                total_tool_calls += len(step_res.tool_results or ())
                if step_res.done or turn_idx + 1 >= max_turns:
                    terminal_reward = (
                        float(step_res.reward)
                        if step_res.done
                        else float(env.score(state, last_text, task))
                    )
                    break
                messages.append({"role": "assistant", "content": last_text})
                messages.append({"role": "user", "content": str(step_res.observation)})
        finally:
            env.close_episode(state)

        is_ok = _math.isfinite(terminal_reward)
        corr_val = float(terminal_reward) if is_ok else 0.0
        for seg_idx, (p_ids, c_ids) in enumerate(segments):
            is_last = seg_idx == len(segments) - 1
            raw_episodes.append(
                MLXRolloutEpisode(
                    prompt_ids=tuple(p_ids),
                    completion_ids=tuple(c_ids),
                    old_logprobs=(),
                    correctness=corr_val if is_last else 0.0,
                    n_tool_calls=total_tool_calls,
                    ok=is_ok,
                    episode_id=ep_id,
                    segment_idx=seg_idx,
                    group_id=task_id,
                    metadata={"task_id": task_id},
                )
            )

    if not raw_episodes:
        return []

    tokens, prompt_lens, seq_lens, _ = collate_episodes_to_batch(
        raw_episodes,
        max_seq_len=max_seq_len,
        pad_token_id=trainer.pad_token_id,
    )
    old_lps, _mask = chunked_sequence_logprobs(
        trainer.model,
        tokens,
        prompt_lens,
        chunk_size=chunk_size,
        seq_lens=seq_lens,
        use_checkpoint=False,
    )
    old_lps = mx.stop_gradient(old_lps)
    mx.eval(old_lps)
    old_lps_py = old_lps.tolist()

    scored_episodes: list[MLXRolloutEpisode] = []
    for idx, (ep, p_len, s_len) in enumerate(
        zip(raw_episodes, prompt_lens, seq_lens, strict=True)
    ):
        eff_c = max(0, s_len - p_len)
        seg_old = tuple(
            float(x) for x in old_lps_py[idx][p_len - 1 : p_len - 1 + eff_c]
        )
        scored_episodes.append(
            MLXRolloutEpisode(
                prompt_ids=ep.prompt_ids[:p_len],
                completion_ids=ep.completion_ids[:eff_c],
                old_logprobs=seg_old,
                correctness=ep.correctness,
                n_tool_calls=ep.n_tool_calls,
                ok=ep.ok,
                infra_error=ep.infra_error,
                guard_blocks=ep.guard_blocks,
                episode_id=ep.episode_id,
                segment_idx=ep.segment_idx,
                group_id=ep.group_id,
                metadata=dict(ep.metadata),
            )
        )
    return scored_episodes


def _enforce_mlx_split_hygiene(
    step_id: str,
    batches: Sequence[Sequence[Any]],
    split_ref: Any,
) -> None:
    """Fail closed if any MLX episode intersects held-out ``dev``/``test`` or leaves ``train_ids``."""
    train_ids = {str(x) for x in (getattr(split_ref, "train_ids", ()) or ()) if str(x).strip()}
    dev_ids = {str(x) for x in (getattr(split_ref, "dev_ids", ()) or ()) if str(x).strip()}
    test_ids = {str(x) for x in (getattr(split_ref, "test_ids", ()) or ()) if str(x).strip()}
    heldout = dev_ids | test_ids

    for batch in batches:
        for ep in batch:
            if isinstance(ep, Mapping):
                raw_gid = ep.get("group_id")
                raw_tid = ep.get("task_id")
                raw_meta = ep.get("metadata")
            else:
                raw_gid = getattr(ep, "group_id", None)
                raw_tid = getattr(ep, "task_id", None)
                raw_meta = getattr(ep, "metadata", None)
            meta_tid = raw_meta.get("task_id") if isinstance(raw_meta, Mapping) else None
            cand_ids = [
                str(x).strip()
                for x in (raw_tid, meta_tid, raw_gid)
                if x is not None and str(x).strip()
            ]
            leaked = [cid for cid in cand_ids if cid in heldout]
            if leaked:
                raise ActuatorRefusal(
                    f"Refusing MLX harness_adapter step {step_id!r}: episode task/group "
                    f"{leaked[0]!r} intersects held-out dev/test split.",
                    code="refused",
                    facts={"step_id": step_id, "leaked_id": leaked[0]},
                )
            if train_ids and not any(cid in train_ids for cid in cand_ids):
                raise ActuatorRefusal(
                    f"Refusing MLX harness_adapter step {step_id!r}: episode task/group "
                    f"{cand_ids[0] if cand_ids else '<none>'!r} is outside qualified train_ids.",
                    code="refused",
                    facts={"step_id": step_id, "episode_ids": cand_ids},
                )


def run_pipeline_recipe(
    pipeline: PipelineRecipe | str | Path,
    *,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
    new_run_id: str | None = None,
    rollout_runner: Any | None = None,
    hygiene_runner: Any | None = None,
    reflection_lm_fn: Any | None = None,
    proposer_fn: Any | None = None,
    continuation_verifier: Any | None = None,
    rewriter_fn: Any | None = None,
    semantic_floor_guard: Any | None = None,
    dev_evaluator: Any | None = None,
    mlx_episodes: Any | None = None,
    reflection_model: str | None = None,
    reflection_api_base: str | None = None,
    llm_url: str | None = None,
    guard_url: str | None = None,
    step_executor: Callable[..., PipelineResult] | None = None,
    strict_gate: bool = False,
    gpus: int | None = None,
    export_mode: str | None = None,
) -> PipelineResult:
    """Execute a multi-step :class:`~actuator.recipes.stages.PipelineRecipe` in order.

    Runs every enabled step (``task_synth``, ``verifier_hygiene``, ``qualify``, training blocks
    compiled via :meth:`PipelineRecipe.compile_step_recipe`, ``harness_refine``,
    ``coopt``, ``lora_soup``, ``super_adapter``, ``eval_harness``, ``bundle``,
    and standard merge/eval/export steps), promotes ``delivery_step()`` outputs
    to ``<run>/``, and writes a verified ``<run>/receipt.json`` carrying
    ``pipeline_steps``, ``split_digests``, ``test_reads``, ``acl_scope``, and
    ``artifact_kind``.
    """
    loaded = load_recipe_or_pipeline(pipeline) if isinstance(pipeline, (str, Path)) else pipeline
    if isinstance(loaded, ApplianceRecipe):
        return run_pipeline(
            loaded,
            out_dir=out_dir,
            overwrite=overwrite,
            dry_run=dry_run,
            verbose=verbose,
            new_run_id=new_run_id,
            export_mode=export_mode,
        )

    target_root = Path(out_dir) if out_dir is not None else Path(loaded.report)
    planned_dir = target_root / new_run_id if new_run_id else target_root
    enabled_steps = list(loaded.enabled_steps())

    # Preflight any triaxis step BEFORE Docker/Hub scans or earlier steps (hygiene/qualify/etc.)
    # so unconfigured harness_enabled / enable_multi_harness_eval fails fast at zero spend.
    if not dry_run:
        from actuator.cli.launch import ensure_persistent_compile_caches

        ensure_persistent_compile_caches()
        for pre_step in enabled_steps:
            if pre_step.kind != "triaxis":
                continue
            import shlex as _shlex

            from actuator.harness.triaxis import (
                SubprocessTriAxisRunner as _PreTriAxisRunner,
                TriAxisConfig as _PreTriAxisConfig,
            )

            pre_cfg_dict: dict[str, Any] = {
                k: v for k, v in pre_step.config.items() if k in _PreTriAxisConfig.model_fields
            }
            if "op_families" not in pre_cfg_dict and pre_step.config.get("target_families"):
                pre_cfg_dict["op_families"] = tuple(pre_step.config["target_families"])
            raw_pre_cmd = pre_step.config.get("eval_command")
            if isinstance(raw_pre_cmd, str) and raw_pre_cmd.strip():
                pre_cfg_dict["eval_command"] = tuple(_shlex.split(raw_pre_cmd))
            elif isinstance(raw_pre_cmd, (list, tuple)) and raw_pre_cmd:
                pre_cfg_dict["eval_command"] = tuple(str(x) for x in raw_pre_cmd)
            pre_cfg_dict.setdefault("base_model", str(loaded.model or "placeholder"))
            pre_cfg_dict.setdefault("output_dir", str(planned_dir / "steps" / pre_step.id))
            pre_cfg_dict.setdefault("seed", int(loaded.run.seed))
            pre_tri_cfg = _PreTriAxisConfig.from_dict(pre_cfg_dict)
            _PreTriAxisRunner.from_config(pre_tri_cfg).preflight(pre_tri_cfg)

    # Pre-spend Docker runtime check on Linux BEFORE validate_document's Hub task scan,
    # credentials, dataset fetch, or vLLM boot (dry_run stays read-only).
    from actuator.recipes.stages import runs_agent_tasks

    if not dry_run and runs_agent_tasks(loaded) and rollout_runner is None:
        needs_live_containers = any(
            (s.kind == "verifier_hygiene" and hygiene_runner is None)
            or (
                s.kind == "task_synth"
                and str(s.config.get("verify_mode", "static")).strip().lower() == "docker"
                and hygiene_runner is None
            )
            or s.kind in ("qualify", "harness_refine", "coopt", "eval_harness")
            or (
                s.kind in ("lora_soup", "super_adapter")
                and s.config.get("tune_weights_on_dev") is True
            )
            or (
                step_executor is None
                and (
                    s.kind == "harness_adapter"
                    or (
                        s.kind == "grpo"
                        and bool(
                            s.config.get("harness")
                            or s.config.get("harnesses")
                            or ((s.recipe or {}).get("transform") or {}).get("harness")
                            or ((s.recipe or {}).get("transform") or {}).get("harnesses")
                            or loaded.harness
                        )
                    )
                )
            )
            for s in enabled_steps
        )
        if needs_live_containers:
            from actuator.harness.contracts import (
                DOCKER_UNAVAILABLE_CODE,
                container_runs_refusal,
                container_runtime_refusal,
            )

            if container_runs_refusal() is None:
                runtime_reason = container_runtime_refusal()
                if runtime_reason is not None:
                    raise ActuatorRefusal(
                        f"{runtime_reason} Nothing was run.", code=DOCKER_UNAVAILABLE_CODE
                    )

    has_refl_override = bool(
        proposer_fn is not None
        or reflection_lm_fn is not None
        or (reflection_model and str(reflection_model).strip())
    )
    _, val_report = validate_document(
        loaded,
        processes=gpus,
        has_reflection_lm=has_refl_override,
        export_mode=export_mode,
    )
    for warn in val_report.warnings:
        _say(verbose, f"advisory: {warn}")

    if dry_run:
        return PipelineResult(
            run_dir=planned_dir,
            verdict="dry_run",
            receipt_path=None,
            artifact_path=None,
            exit_code=EXIT_OK,
            receipt=None,
        )

    has_qualify_step = any(s.kind == "qualify" for s in enabled_steps)

    # Pre-spend reflection credential check BEFORE hygiene, qualify, or vLLM boot.
    if proposer_fn is None and reflection_lm_fn is None:
        from actuator.harness.refine import validate_reflection_credentials

        for refl_step in enabled_steps:
            if refl_step.kind in ("harness_refine", "coopt", "skillopt_sleep") or (
                refl_step.kind == "trace_repair" and rewriter_fn is None
            ):
                refl_cfg = _resolve_reflection_lm_config(
                    refl_step.config,
                    reflection_model=reflection_model,
                    reflection_api_base=reflection_api_base,
                )
                if refl_cfg is not None:
                    validate_reflection_credentials(refl_cfg)

    pipeline_sleep_level = max(
        (int(s.config.get("vllm_sleep_level") or 1) for s in enabled_steps),
        default=1,
    )

    # Pre-spend vLLM / LLM server reachability check & managed server boot for real rollouts.
    rollout_step_kinds = {"qualify", "harness_refine", "coopt", "eval_harness"}
    needs_rollout_llm = rollout_runner is None and any(
        s.kind in rollout_step_kinds
        or (s.kind in ("lora_soup", "super_adapter") and s.config.get("tune_weights_on_dev") is True)
        for s in enabled_steps
    )
    has_shared_vllm_train = step_executor is None and any(
        s.kind != "mopd"
        and (s.kind in TRAINING_RECIPE_KINDS or s.kind == "coopt")
        and (
            str(s.config.get("execution_mode") or "").strip().lower() == "shared_vllm_async"
            or str(((s.recipe or {}).get("training") or {}).get("vllm_mode") or "").strip().lower()
            == "async"
        )
        for s in enabled_steps
    )
    has_sleep_wake_train = step_executor is None and any(
        (s.kind in TRAINING_RECIPE_KINDS or s.kind == "coopt")
        and str(s.config.get("execution_mode") or "").strip().lower() == "sleep_wake_1gpu"
        for s in enabled_steps
    )

    explicit_pipeline_llm = (
        llm_url
        or next((str(s.config["llm_url"]).strip() for s in enabled_steps if s.config.get("llm_url")), "")
        or os.environ.get("ACTUATOR_LLM_URL", "").strip()
    )
    # The model names the agent tasks ask the server for, and whether any adapter (trained,
    # composed or given) is served during them: a server already running here is used only
    # when it serves those names and no adapter must be loaded into it.
    rollout_model_names = list(
        dict.fromkeys(
            name
            for s in enabled_steps
            if s.kind in rollout_step_kinds or s.kind in ("lora_soup", "super_adapter")
            for name in [str(s.config.get("model") or loaded.model or "").strip()]
            if name
        )
    )
    serves_adapters = any(
        s.kind in TRAINING_RECIPE_KINDS
        or s.kind in ("coopt", "lora_soup", "super_adapter")
        or bool(s.config.get("adapters"))
        or any(
            key.startswith("adapter")
            or (isinstance(ref, StageArtifactRef) and ref.artifact == "adapter")
            for key, ref in s.inputs.items()
        )
        for s in enabled_steps
    )

    with contextlib.ExitStack() as stack:
        managed_vllm_base: str | None = None
        if loaded.harness_versions:
            # Rollouts started by this run (including training steps in child processes) read
            # the recipe's harness pins from here (actuator.harness.contracts).
            from actuator.harness.contracts import HARNESS_VERSIONS_ENV

            prev_pins = os.environ.get(HARNESS_VERSIONS_ENV)
            merged_pins: dict[str, str] = {}
            if prev_pins:
                with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
                    merged_pins.update(
                        {str(k): str(v) for k, v in dict(json.loads(prev_pins)).items()}
                    )
            merged_pins.update(loaded.harness_versions)
            os.environ[HARNESS_VERSIONS_ENV] = json.dumps(merged_pins, sort_keys=True)
            stack.callback(_restore_env, HARNESS_VERSIONS_ENV, prev_pins)

        if needs_rollout_llm or has_shared_vllm_train:
            if explicit_pipeline_llm:
                if needs_rollout_llm and not _is_llm_endpoint_reachable(explicit_pipeline_llm):
                    raise ActuatorRefusal(
                        f"Configured LLM endpoint {explicit_pipeline_llm!r} is not reachable. "
                        "Start your OpenAI-compatible inference server (vLLM, Ollama, llama-server, "
                        "or MLX server) before running this pipeline. Nothing was run."
                    )
                if needs_rollout_llm:
                    _refuse_wrong_served_model(explicit_pipeline_llm, rollout_model_names)
            else:
                default_url = "http://127.0.0.1:8000"
                # A server already on :8000 is never used on faith: only when it lists the model
                # the agent tasks ask for and the run loads no adapter into it.
                default_entries = (
                    _served_models(default_url)
                    if needs_rollout_llm and not has_shared_vllm_train
                    else None
                )
                default_serves = default_entries is not None and all(
                    _serves_model(default_entries, n) for n in rollout_model_names
                )
                if default_entries is None:
                    default_unusable = ""
                elif not default_serves:
                    default_unusable = (
                        f"A model server answers at {default_url}, but it serves "
                        f"{_listed_model_ids(default_entries)}, not "
                        f"{', '.join(rollout_model_names) or 'the run model'}. "
                    )
                elif serves_adapters:
                    default_unusable = (
                        f"The model server at {default_url} serves "
                        f"{', '.join(rollout_model_names)}, but this run loads a trained adapter "
                        "into the server during agent tasks, which needs a vLLM server Actuator "
                        "starts itself (with adapters enabled), or one named with ACTUATOR_LLM_URL "
                        "or the step's llm_url. "
                    )
                else:
                    default_unusable = ""
                if default_serves and not serves_adapters:
                    managed_vllm_base = None
                    print(
                        f"[actuator] Using the model server already running at {default_url}: it "
                        f"serves {', '.join(rollout_model_names)}.",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    from actuator.cli import launch
                    from actuator.recipes.hardware import detect

                    managed_ctx = getattr(launch, "managed_vllm_server", None)
                    hw = detect()
                    can_boot_vllm = callable(managed_ctx) and hw.kind == "cuda" and bool(loaded.model)
                    if can_boot_vllm:
                        max_rank = max(
                            (
                                int(s.config.get("max_lora_rank") or 0)
                                for s in enabled_steps
                                if s.config.get("max_lora_rank") is not None
                            ),
                            default=64,
                        )
                        # Leave gpu_index=None so managed_vllm_server selects the last visible
                        # GPU by UUID (cards[-1][0]), guaranteeing exact parity with
                        # run_training_step_with_launch's cards[:-1] partition even under a
                        # pre-narrowed CUDA_VISIBLE_DEVICES or MIG/unknown-memory boards.
                        vllm_gpu_idx: int | None = None
                        def _first_vllm_opt(key: str) -> Any:
                            for s in enabled_steps:
                                if key in s.config and s.config[key] is not None:
                                    return s.config[key]
                                rec_targs = (s.recipe or {}).get("trainer_args")
                                if (
                                    isinstance(rec_targs, Mapping)
                                    and key in rec_targs
                                    and rec_targs[key] is not None
                                ):
                                    return rec_targs[key]
                            return getattr(loaded, key, None)

                        try:
                            managed_kwargs: dict[str, Any] = {
                                "enable_lora": True,
                                "max_loras": 6,
                                "max_lora_rank": max(64, max_rank),
                                "enable_sleep_mode": bool(
                                    has_sleep_wake_train and not has_shared_vllm_train
                                ),
                                "start_awake": True,
                                "gpu_index": vllm_gpu_idx,
                                "port": 0,
                            }
                            vllm_gpu_util = _first_vllm_opt("vllm_gpu_memory_utilization")
                            if vllm_gpu_util is not None:
                                managed_kwargs["gpu_memory_utilization"] = (
                                    vllm_gpu_util
                                    if isinstance(vllm_gpu_util, bool)
                                    else float(vllm_gpu_util)
                                )
                            vllm_max_len = _first_vllm_opt("vllm_max_model_length")
                            if vllm_max_len is not None:
                                managed_kwargs["max_model_len"] = (
                                    vllm_max_len
                                    if isinstance(vllm_max_len, bool)
                                    else int(vllm_max_len)
                                )
                            vllm_parser = _first_vllm_opt("vllm_tool_call_parser")
                            if vllm_parser is not None:
                                managed_kwargs["tool_call_parser"] = (
                                    "none" if vllm_parser is False else str(vllm_parser)
                                )
                            managed_vllm_base = _normalize_vllm_base_url(
                                stack.enter_context(
                                    managed_ctx(
                                        str(loaded.model),
                                        **managed_kwargs,
                                    )
                                )
                            )
                        except Exception as exc:
                            raise ActuatorRefusal(
                                f"{default_unusable}Starting a vLLM server for this run failed: "
                                f"{exc}. Free the graphics card, or start an OpenAI-compatible "
                                "server that serves the model and name it with ACTUATOR_LLM_URL "
                                "or the step's llm_url. Nothing was run."
                            ) from exc
                    elif needs_rollout_llm:
                        raise ActuatorRefusal(
                            (
                                default_unusable
                                or f"No OpenAI-compatible model server answers at {default_url}/v1. "
                            )
                            + "Actuator starts its own vLLM server only on an NVIDIA graphics "
                            "card. Start a server here that serves "
                            f"{', '.join(rollout_model_names) or 'the model'} under that name "
                            "(llama-server, the MLX server, vLLM or Ollama) on port 8000, or name "
                            "one with ACTUATOR_LLM_URL or the step's llm_url, then run again. "
                            "Nothing was run."
                        )

        run_dir = claim_run_dir(target_root, new_run_id=new_run_id, overwrite=overwrite)
        (run_dir / PHASES_FILE).write_text("", encoding="utf-8")

        # Open ONE shared outer spend scope for the entire pipeline step loop so all nested
        # training, harness, forge, and eval steps enforce a single unified cost cap.
        pipeline_spend_ledger = stack.enter_context(
            _pipeline_spend_scope(_pipeline_budget_proxy(loaded, enabled_steps), run_dir)
        )

        started_all = time.perf_counter()
        step_results: list[StepExecutionResult] = []
        stage_records: list[StageRecord] = []
        artifacts: dict[tuple[str, str], Path | None] = {}
        objects: dict[tuple[str, str], Any] = {}
        task_dirs_cache: dict[str, dict[str, Path]] = {}

        # Live step tracker written atomically to <run_dir>/pipeline_steps.json for Studio/CLI.
        live_steps_state: list[dict[str, Any]] = [
            {
                "step_id": s.id,
                "kind": s.kind,
                "status": "pending",
                "artifact_kind": None,
                "artifact_path": None,
                "receipt_path": None,
                "metrics": {},
                "elapsed_s": 0.0,
            }
            for s in enabled_steps
        ]
        _write_json_atomic(run_dir / _PIPELINE_STEPS_FILE, live_steps_state)

        def _record_step_running(idx: int, step_obj: StepSpec, step_dir_path: Path) -> None:
            entry = {
                "step_id": step_obj.id,
                "kind": step_obj.kind,
                "status": "running",
                "artifact_kind": None,
                "artifact_path": None,
                "receipt_path": None,
                "metrics": {},
                "elapsed_s": 0.0,
            }
            live_steps_state[idx] = entry
            _write_json_atomic(step_dir_path / "step_result.json", entry)
            _write_json_atomic(run_dir / _PIPELINE_STEPS_FILE, live_steps_state)
            _phase(run_dir, step_obj.kind, "started")

        def _record_step_done(
            idx: int,
            res: StepExecutionResult,
            step_dir_path: Path,
            *,
            emit_phase: bool = True,
        ) -> None:
            step_results.append(res)
            payload = res.to_dict()
            live_steps_state[idx] = payload
            _write_json_atomic(step_dir_path / "step_result.json", payload)
            _write_json_atomic(run_dir / _PIPELINE_STEPS_FILE, live_steps_state)
            if emit_phase:
                _phase(run_dir, res.kind, "done")

        synthesized_tasks_dir: Path | None = None
        acl_filtered_path: Path | None = None
        company_brain_dataset_path: Path | None = None
        company_brain_skill_cards_dir: Path | None = None
        swarm_rollouts_path: Path | None = None
        swarm_filtered_path: Path | None = None
        swarm_rollout_task_ids: set[str] = set()
        latest_swarm_verdict: Mapping[str, Any] | None = None
        company_brain_provenance: dict[str, Any] = {
            "source_doc_shas": [],
            "mode": None,
            "target_acl_scope": None,
            "store_dir": None,
            "out_dir": None,
            "manifest_paths": [],
        }
        has_company_brain_provenance = False
        hygiene_report: Any | None = None
        split_obj: Any | None = None
        latest_adapter_path: Path | None = None
        latest_model_artifact: tuple[Path, str] | None = None
        latest_cartridge_path: Path | None = None
        latest_harness_patch: Any | None = None
        latest_verdict: Any | None = None
        latest_coopt_report: Any | None = None
        coopt_test_rollouts: dict[str, list[Any]] | None = None
        coopt_test_k: int | None = None
        coopt_test_effort: str | None = None
        split_digests: dict[str, str] = {}
        test_reads = 0
        # The reasoning setting each step's adapter was trained at ({"effort", "thinking"}),
        # carried through composition to the verdict, the bundle and the receipt.
        trained_reasoning_by_step: dict[str, dict[str, Any]] = {}

        bridges_used: list[Any] = []
        harnesses_used: set[str] = set()

        def _get_task_dirs(dataset_spec: str) -> dict[str, Path]:
            if dataset_spec not in task_dirs_cache:
                task_dirs_cache[dataset_spec] = _resolve_pipeline_task_dirs(dataset_spec)
            return task_dirs_cache[dataset_spec]

        def _resolve_step_dataset_spec(raw_spec: Any, *, fallback: str = "") -> str:
            text = str(raw_spec or "").strip()
            if text == "$task_synth":
                if synthesized_tasks_dir is None:
                    raise FlowError(
                        "dataset='$task_synth' requires a prior task_synth step to have completed."
                    )
                return f"local:{synthesized_tasks_dir}"
            if text == "$acl_filter":
                if acl_filtered_path is None:
                    raise FlowError(
                        "dataset='$acl_filter' requires a prior acl_filter step to have completed."
                    )
                return str(acl_filtered_path)
            if text == "$company_brain":
                if company_brain_dataset_path is None:
                    raise FlowError(
                        "dataset='$company_brain' requires a prior company_brain step to have completed."
                    )
                return str(company_brain_dataset_path)
            if text == "$swarm_filter":
                if swarm_filtered_path is None:
                    raise FlowError(
                        "dataset='$swarm_filter' requires a prior swarm_filter step to have completed."
                    )
                return str(swarm_filtered_path)
            if text == "$swarm_rollout":
                if swarm_rollouts_path is None:
                    raise FlowError(
                        "input='$swarm_rollout' requires a prior swarm_rollout step to have completed."
                    )
                return str(swarm_rollouts_path)
            if text:
                return text
            if fallback:
                return fallback
            if synthesized_tasks_dir is not None:
                return f"local:{synthesized_tasks_dir}"
            return ""

        def _resolve_input(step: StepSpec, key: str, expected_artifact: str | None = None) -> Any:
            ref = step.inputs.get(key)
            if isinstance(ref, StageArtifactRef):
                val = objects.get((ref.from_step, ref.artifact))
                return val if val is not None else artifacts.get((ref.from_step, ref.artifact))
            if isinstance(ref, str):
                return Path(ref).expanduser()
            if expected_artifact is not None:
                for ref_val in step.inputs.values():
                    if isinstance(ref_val, StageArtifactRef) and ref_val.artifact == expected_artifact:
                        val = objects.get((ref_val.from_step, ref_val.artifact))
                        return (
                            val
                            if val is not None
                            else artifacts.get((ref_val.from_step, ref_val.artifact))
                        )
            return None

        def _resolve_artifact_path(
            step: StepSpec, key: str, expected_artifact: str | None = None
        ) -> Path | None:
            """Resolve a filesystem artifact path, strictly preferring ``artifacts[...]`` over metadata dicts."""
            ref = step.inputs.get(key)
            if isinstance(ref, StageArtifactRef):
                art = artifacts.get((ref.from_step, ref.artifact))
                if art is not None:
                    return Path(art)
                obj = objects.get((ref.from_step, ref.artifact))
                return Path(obj) if isinstance(obj, (str, Path)) else None
            if isinstance(ref, str):
                return Path(ref).expanduser()
            if expected_artifact is not None:
                for ref_val in step.inputs.values():
                    if isinstance(ref_val, StageArtifactRef) and ref_val.artifact == expected_artifact:
                        art = artifacts.get((ref_val.from_step, ref_val.artifact))
                        if art is not None:
                            return Path(art)
                        obj = objects.get((ref_val.from_step, ref_val.artifact))
                        return Path(obj) if isinstance(obj, (str, Path)) else None
            return None

        served_by_vllm: dict[str, bool] = {}
        rollout_concurrency: dict[str, int] = {}

        def _containers_at_once(step: StepSpec, task_dirs: Sequence[Path]) -> int:
            """``max_concurrent_containers`` for ``step``'s agent tasks: the step's own, else
            hygiene's machine-sized default (Docker's CPUs, memory and free networks) when the
            model server is vLLM, which batches concurrent requests; one at a time for a server
            that answers one request at a time (Ollama, llama-server, the MLX server), where
            parallel agents would only wait on it and time out."""
            raw = step.config.get("max_concurrent_containers")
            if raw is not None:
                return int(raw)
            url = _llm_url_for(step)
            if url not in served_by_vllm:
                entries = _served_models(url) or []
                served_by_vllm[url] = any(str(e.get("owned_by") or "") == "vllm" for e in entries)
            if not served_by_vllm[url] or not task_dirs:
                return 1
            from actuator.harness.hygiene import default_max_concurrent_containers

            return default_max_concurrent_containers(list(task_dirs))

        def _runner_for(
            step: StepSpec, step_dir: Path, task_dirs: Sequence[Path] = ()
        ) -> Any:
            if rollout_runner is not None:
                return rollout_runner
            from actuator.adapters.trl.harbor_openenv import HarborOpenEnvBridge

            concurrency = _containers_at_once(step, task_dirs)
            rollout_concurrency[step.id] = concurrency
            bridge_kwargs: dict[str, Any] = {
                "run_id": _bridge_run_id(loaded.run.id, step.id),
                "trace_dir": step_dir / "traces",
                "max_concurrent_containers": concurrency,
            }
            if step.config.get("max_output_tokens") is not None:
                bridge_kwargs["max_output_tokens"] = int(step.config["max_output_tokens"])
            bridge = HarborOpenEnvBridge(**bridge_kwargs)
            bridges_used.append(bridge)
            return bridge

        def _llm_url_for(step: StepSpec) -> str:
            if managed_vllm_base is not None:
                return f"{managed_vllm_base}/v1"
            return (
                llm_url
                or str(step.config.get("llm_url") or "")
                or os.environ.get("ACTUATOR_LLM_URL")
                or "http://127.0.0.1:8000/v1"
            )

        def _adapter_inputs_reasoning(step: StepSpec) -> dict[str, Any] | None:
            """The ``trained_reasoning`` of the adapter(s) ``step`` takes in (combined when
            several), or ``None`` when it takes no adapter."""
            from actuator.eval.harness_verdict import read_trained_reasoning
            from actuator.harness.contracts import combine_reasoning

            found: list[Any] = []
            for key, ref in step.inputs.items():
                if isinstance(ref, StageArtifactRef):
                    if ref.artifact == "adapter":
                        found.append(trained_reasoning_by_step.get(ref.from_step))
                elif key.startswith("adapter"):
                    found.append(read_trained_reasoning(ref))
            if not found and step.config.get("adapters"):
                found = [read_trained_reasoning(str(a)) for a in step.config["adapters"]]
            return combine_reasoning(found) if found else None

        def _harness_targets_for(
            step: StepSpec, dataset_spec: str, *, reasoning_effort: str | None = None
        ) -> list[Any]:
            from actuator.harness.contracts import HarnessTarget

            harnesses_raw = step.config.get("harnesses")
            if (
                isinstance(harnesses_raw, Sequence)
                and not isinstance(harnesses_raw, (str, bytes))
                and harnesses_raw
            ):
                names = list(dict.fromkeys(str(h).strip() for h in harnesses_raw if str(h).strip()))
            else:
                names = [str(step.config.get("harness") or loaded.harness or "pi").strip()]
            sandbox_raw = str(step.config.get("sandbox") or "docker")
            sandbox: Any = (
                sandbox_raw if sandbox_raw in ("docker", "podman", "apple-container") else "docker"
            )
            harnesses_used.update(names)
            return [
                HarnessTarget(
                    name=h_name,
                    dataset=dataset_spec,
                    sandbox=sandbox,
                    model=str(step.config.get("model") or loaded.model or ""),
                    reasoning_effort=reasoning_effort,
                    agent_timeout_sec=float(
                        step.config.get("agent_timeout_sec", step.config.get("timeout_sec", 600.0))
                    ),
                    agent_step_limit=int(step.config.get("agent_step_limit", 30)),
                    acl_scope=loaded.effective_acl_scope(step),
                    version=loaded.harness_versions.get(h_name),
                )
                for h_name in names
            ]

        register_live_loras = bool(managed_vllm_base is not None or rollout_runner is None)
        live_guard_eligible = bool(rollout_runner is None)
        # The reasoning setting the pipeline's weight training asks for, so task selection
        # (qualify) and harness refinement see the agent as training will: one setting when
        # every harness-training step agrees, else the server's default (with a note).
        pipeline_effort = _pipeline_training_effort(loaded, enabled_steps, run_dir)

        for step_idx, step in enumerate(enabled_steps):
            if (run_dir / _STOP_SENTINEL).exists():
                for rem_idx in range(step_idx, len(enabled_steps)):
                    rem = enabled_steps[rem_idx]
                    rem_dir = run_dir / "steps" / rem.id
                    rem_dir.mkdir(parents=True, exist_ok=True)
                    _record_step_done(
                        rem_idx,
                        StepExecutionResult(
                            step_id=rem.id,
                            kind=rem.kind,
                            status="stopped",
                            error="Stopped at step boundary as requested.",
                        ),
                        rem_dir,
                        emit_phase=False,
                    )
                    stage_records.append(StageRecord(rem.id, "stopped", 0.0, "stop requested"))
                break

            step_dir = run_dir / "steps" / step.id
            step_dir.mkdir(parents=True, exist_ok=True)
            step_t0 = time.perf_counter()
            _record_step_running(step_idx, step, step_dir)
            _say(verbose, f"step {step.id} ({step.kind}) starting")

            if step.kind == "swarm_rollout":
                from actuator.harness.swarm_board import SwarmRolloutConfig, run_swarm_rollouts

                tasks_spec = _resolve_step_dataset_spec(
                    step.config.get("tasks")
                    or step.config.get("dataset")
                    or step.config.get("source")
                )
                if not tasks_spec:
                    raise FlowError(
                        f"Step {step.id!r} (swarm_rollout) requires config.tasks (or config.dataset)."
                    )
                rollout_model = str(step.config.get("model") or loaded.model or "").strip() or None
                adapter_in = _resolve_artifact_path(step, "adapter", "adapter")
                if adapter_in is None:
                    raw_adapter = step.config.get("adapter_path") or step.config.get("adapter")
                    adapter_in = Path(str(raw_adapter)).expanduser() if raw_adapter else None
                out_dir_step = (
                    Path(str(step.config["out_dir"])).expanduser()
                    if step.config.get("out_dir")
                    else step_dir
                )
                k_agents = int(step.config.get("k_agents") or step.config.get("agents") or 4)
                max_rounds = int(step.config.get("max_rounds") or step.config.get("rounds") or 3)
                max_new_tokens = int(step.config.get("max_new_tokens", 1024))
                temperature = float(step.config.get("temperature", 0.7))
                top_p = float(step.config.get("top_p", 0.95))
                step_seed = int(step.config.get("seed", loaded.run.seed))
                solo_mode = bool(step.config.get("solo", False))
                solo_max_tok = (
                    int(step.config["solo_max_new_tokens"])
                    if step.config.get("solo_max_new_tokens") is not None
                    else None
                )
                system_prompt = (
                    str(step.config["system_prompt"])
                    if step.config.get("system_prompt") is not None
                    else None
                )
                env_name = str(
                    step.config.get("env_name")
                    or (tasks_spec if tasks_spec.startswith("env:") else "env:math-verify")
                )
                max_tasks = (
                    int(step.config["max_tasks"])
                    if step.config.get("max_tasks") is not None
                    else None
                )
                step_split = (
                    str(step.config["split"]).strip().lower()
                    if step.config.get("split") is not None
                    and str(step.config.get("split")).strip()
                    else None
                )
                step_eval_fraction = float(step.config.get("eval_fraction", 0.3))
                step_train_tasks = (
                    int(step.config["train_tasks"])
                    if step.config.get("train_tasks") is not None
                    else None
                )
                step_eval_tasks = (
                    int(step.config["eval_tasks"])
                    if step.config.get("eval_tasks") is not None
                    else None
                )
                explicit_rollout_llm_url = (
                    str(step.config["llm_url"]).strip() if step.config.get("llm_url") else None
                )
                if adapter_in is not None and explicit_rollout_llm_url:
                    raise FlowError(
                        f"Step {step.id!r} (swarm_rollout) sets both adapter_path ({adapter_in}) "
                        f"and llm_url ({explicit_rollout_llm_url}); an external HTTP server cannot "
                        "load a local LoRA adapter."
                    )
                rollout_llm_url = (
                    explicit_rollout_llm_url
                    if explicit_rollout_llm_url
                    else (None if adapter_in is not None else managed_vllm_base)
                )
                rollout_cfg = SwarmRolloutConfig(
                    k_agents=k_agents,
                    max_rounds=max_rounds,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=step_seed,
                    solo=solo_mode,
                    solo_max_new_tokens=solo_max_tok,
                    system_prompt=system_prompt,
                    env_name=env_name,
                )
                rollout_res = run_swarm_rollouts(
                    tasks_spec,
                    out_dir_step,
                    model=rollout_model,
                    adapter_path=str(adapter_in) if adapter_in is not None else None,
                    llm_url=rollout_llm_url,
                    config=rollout_cfg,
                    max_tasks=max_tasks,
                    split=step_split,
                    eval_fraction=step_eval_fraction,
                    train_tasks=step_train_tasks,
                    eval_tasks=step_eval_tasks,
                )
                rollouts_file = Path(str(rollout_res["rollouts_path"]))
                summary_file = Path(
                    str(rollout_res.get("summary_path") or (out_dir_step / "rollout_summary.json"))
                )
                swarm_rollouts_path = rollouts_file
                artifacts[(step.id, "swarm_rollouts")] = rollouts_file
                objects[(step.id, "swarm_rollouts")] = rollout_res
                metrics_map = (
                    rollout_res.get("metrics")
                    if isinstance(rollout_res.get("metrics"), Mapping)
                    else rollout_res
                )
                raw_tids = rollout_res.get("task_ids")
                if isinstance(raw_tids, Sequence) and not isinstance(raw_tids, (str, bytes)):
                    swarm_rollout_task_ids.update(str(t) for t in raw_tids if str(t).strip())
                elif isinstance(metrics_map.get("per_task"), list):
                    swarm_rollout_task_ids.update(
                        str(pt.get("task_id"))
                        for pt in metrics_map["per_task"]
                        if isinstance(pt, Mapping) and str(pt.get("task_id") or "").strip()
                    )
                elif rollouts_file.is_file():
                    from actuator.eval.swarm_eval import load_swarm_rollouts as _load_swarm_r

                    for r_row in _load_swarm_r(rollouts_file):
                        tid_s = str(r_row.get("task_id") or "").strip()
                        if tid_s:
                            swarm_rollout_task_ids.add(tid_s)
                n_tasks_val = int(metrics_map.get("n_tasks", rollout_res.get("n_tasks", 0)))
                team_acc_val = float(
                    metrics_map.get("team_accuracy", rollout_res.get("team_accuracy", 0.0))
                )
                silent_val = float(
                    metrics_map.get("silent_agent_rate", rollout_res.get("silent_agent_rate", 0.0))
                )
                anchor_val = float(
                    metrics_map.get("anchoring_rate", rollout_res.get("anchoring_rate", 0.0))
                )
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="swarm_rollouts",
                        artifact_path=rollouts_file,
                        receipt_path=summary_file if summary_file.is_file() else None,
                        metrics={
                            "n_tasks": n_tasks_val,
                            "k_agents": k_agents,
                            "team_accuracy": team_acc_val,
                            "silent_agent_rate": silent_val,
                            "anchoring_rate": anchor_val,
                            "sha256": rollout_res.get("rollouts_sha256") or rollout_res.get("sha256"),
                        },
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"Team@{k_agents} acc={team_acc_val:.1%} silent={silent_val:.1%} ({n_tasks_val} tasks)",
                    )
                )
                continue

            if step.kind == "swarm_filter":
                from actuator.data.traces import import_swarm_traces

                rollouts_in = _resolve_artifact_path(
                    step, "rollouts", "swarm_rollouts"
                ) or _resolve_artifact_path(step, "input", "swarm_rollouts")
                if rollouts_in is None:
                    raw_in = step.config.get("input") or step.config.get("rollouts")
                    if raw_in is not None:
                        resolved_in = _resolve_step_dataset_spec(raw_in)
                        rollouts_in = Path(resolved_in).expanduser() if resolved_in else None
                    elif swarm_rollouts_path is not None:
                        rollouts_in = swarm_rollouts_path
                if rollouts_in is None:
                    raise FlowError(
                        f"Step {step.id!r} (swarm_filter) requires a swarm_rollouts input "
                        "(via inputs.rollouts, config.input, or a preceding swarm_rollout step)."
                    )
                out_path_step = (
                    Path(str(step.config["out_path"])).expanduser()
                    if step.config.get("out_path")
                    else step_dir / "swarm_dataset.jsonl"
                )
                filter_res = import_swarm_traces(
                    rollouts_in,
                    out_path_step,
                    min_reward=float(step.config.get("min_reward", 1.0)),
                    min_active_agents=int(step.config.get("min_active_agents", 2)),
                    min_board_messages=int(step.config.get("min_board_messages", 2)),
                    require_pass=bool(step.config.get("require_pass", True)),
                    redact_secrets=bool(
                        step.config.get("redact_secrets", step.config.get("redact_pii", True))
                    ),
                    drop_leaked=bool(step.config.get("drop_leaked", False)),
                    strip_reasoning_blobs=bool(step.config.get("strip_reasoning_blobs", True)),
                )
                filtered_file = Path(str(filter_res.get("out") or out_path_step))
                filter_report_path = step_dir / "swarm_filter_report.json"
                _write_json_atomic(filter_report_path, dict(filter_res))
                swarm_filtered_path = filtered_file
                artifacts[(step.id, "swarm_dataset")] = filtered_file
                objects[(step.id, "swarm_dataset")] = filter_res
                kept_rows = int(filter_res.get("kept", 0))
                has_downstream_consumer = any(
                    _step_uses_swarm_filter_placeholder(rem)
                    or any(
                        isinstance(ref, StageArtifactRef) and ref.from_step == step.id
                        for ref in rem.inputs.values()
                    )
                    for rem in enabled_steps[step_idx + 1 :]
                )
                if kept_rows == 0 and has_downstream_consumer:
                    raise FlowError(
                        f"Step {step.id!r} (swarm_filter) kept 0 collaborative passing perspectives; "
                        f"downstream steps depending on $swarm_filter cannot proceed. Inspect {filter_report_path}."
                    )
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="swarm_dataset",
                        artifact_path=filtered_file,
                        receipt_path=filter_report_path,
                        metrics={
                            "kept": kept_rows,
                            "total_transcripts": int(filter_res.get("total_transcripts", 0)),
                            "dropped_failed": int(filter_res.get("dropped_failed", 0)),
                            "dropped_silent": int(filter_res.get("dropped_silent", 0)),
                            "sha256": filter_res.get("sha256"),
                        },
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"kept {kept_rows} own-turn perspective(s) from {int(filter_res.get('total_transcripts', 0))} transcript(s)",
                    )
                )
                continue

            if step.kind == "acl_filter":
                from actuator.company_brain import filter_dataset_by_acl

                dataset_spec = _resolve_step_dataset_spec(step.config.get("dataset"))
                if not dataset_spec:
                    raise FlowError(f"Step {step.id!r} (acl_filter) requires config.dataset.")
                out_path = (
                    Path(str(step.config["out_path"])).expanduser()
                    if step.config.get("out_path")
                    else step_dir / "acl_filtered.jsonl"
                )
                raw_target_acl = str(
                    step.config.get("target_acl_scope")
                    or loaded.effective_acl_scope(step)
                    or "org:public"
                ).strip()
                target_acl = _normalize_brain_scope(raw_target_acl)
                raw_source_acl = step.config.get("source_acl_scope")
                normalized_source_acl = (
                    _normalize_brain_scope(str(raw_source_acl))
                    if raw_source_acl is not None and str(raw_source_acl).strip()
                    else None
                )
                mode = str(step.config.get("mode") or "brightendata").strip().lower()
                require_weight_eligible = bool(step.config.get("weight_eligible", True))
                raw_allow_cls = step.config.get("allow_classifications")
                allow_cls: tuple[str, ...] | None = None
                if isinstance(raw_allow_cls, str):
                    allow_cls = tuple(c.strip() for c in raw_allow_cls.split(",") if c.strip())
                elif isinstance(raw_allow_cls, Sequence) and not isinstance(raw_allow_cls, (str, bytes)):
                    allow_cls = tuple(str(c).strip() for c in raw_allow_cls if str(c).strip())
                filter_res = filter_dataset_by_acl(
                    dataset_spec,
                    out_path,
                    target_acl_scope=target_acl,
                    source_acl_scope=normalized_source_acl,
                    mode=mode,
                    require_weight_eligible=require_weight_eligible,
                    allow_classifications=allow_cls,
                )
                acl_filtered_path = Path(str(filter_res.get("out_path") or out_path))
                report_path = Path(
                    str(filter_res.get("report_path") or (step_dir / "acl_filter_report.json"))
                )
                if not report_path.is_file():
                    report_path = step_dir / "acl_filter_report.json"
                    _write_json_atomic(report_path, dict(filter_res))
                artifacts[(step.id, "acl_filtered_dataset")] = acl_filtered_path
                objects[(step.id, "acl_filtered_dataset")] = filter_res
                has_downstream_consumer = any(
                    _step_uses_acl_filter_placeholder(rem)
                    or any(
                        isinstance(ref, StageArtifactRef) and ref.from_step == step.id
                        for ref in rem.inputs.values()
                    )
                    for rem in enabled_steps[step_idx + 1 :]
                )
                kept_rows = int(filter_res.get("kept", filter_res.get("kept_rows", 0)))
                dropped_rows = int(filter_res.get("dropped", filter_res.get("dropped_rows", 0)))
                if kept_rows == 0 and has_downstream_consumer:
                    raise FlowError(
                        f"Step {step.id!r} (acl_filter) kept 0 rows for target_acl_scope={target_acl!r} "
                        f"(dropped={dropped_rows}); downstream steps depending on $acl_filter cannot proceed. "
                        f"Inspect {report_path}."
                    )
                acl_source_shas = list(
                    dict.fromkeys(
                        str(s).strip().lower()
                        for s in (filter_res.get("source_doc_shas") or ())
                        if isinstance(s, str) and s.strip()
                    )
                )
                acl_out_dir = str(acl_filtered_path.parent.resolve())
                has_company_brain_provenance = True
                company_brain_provenance["source_doc_shas"] = list(
                    dict.fromkeys([*company_brain_provenance["source_doc_shas"], *acl_source_shas])
                )
                if company_brain_provenance["mode"] is None:
                    company_brain_provenance["mode"] = mode
                if company_brain_provenance["target_acl_scope"] is None:
                    company_brain_provenance["target_acl_scope"] = target_acl
                if company_brain_provenance["out_dir"] is None:
                    company_brain_provenance["out_dir"] = acl_out_dir
                resolved_report = str(report_path.resolve())
                if resolved_report not in company_brain_provenance["manifest_paths"]:
                    company_brain_provenance["manifest_paths"].append(resolved_report)
                elapsed = time.perf_counter() - step_t0
                acl_metrics: dict[str, Any] = {
                    "kept": kept_rows,
                    "dropped": dropped_rows,
                    "target_acl_scope": target_acl,
                    "mode": mode,
                    "source_doc_shas": list(acl_source_shas),
                    "store_dir": None,
                    "out_dir": acl_out_dir,
                }
                if normalized_source_acl is not None:
                    acl_metrics["source_acl_scope"] = normalized_source_acl
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="acl_filtered_dataset",
                        artifact_path=acl_filtered_path,
                        receipt_path=report_path,
                        metrics=acl_metrics,
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"kept {kept_rows} row(s), dropped {dropped_rows} for {target_acl}",
                    )
                )
                continue

            if step.kind == "company_brain":
                from actuator.company_brain import (
                    company_brain_consolidate,
                    company_brain_ingest,
                )

                store_dir = (
                    Path(str(step.config["store"])).expanduser()
                    if step.config.get("store")
                    else step_dir / "brain_store"
                )
                out_dir_step = (
                    Path(str(step.config["out_dir"])).expanduser()
                    if step.config.get("out_dir")
                    else step_dir / "consolidated"
                )
                mode = str(step.config.get("mode") or "brightendata").strip().lower()
                raw_target_acl = str(
                    step.config.get("target_acl_scope")
                    or loaded.effective_acl_scope(step)
                    or "org:public"
                ).strip()
                target_acl = _normalize_brain_scope(raw_target_acl)
                raw_source_acl = step.config.get("source_acl_scope")
                normalized_source_acl = (
                    _normalize_brain_scope(str(raw_source_acl))
                    if raw_source_acl is not None and str(raw_source_acl).strip()
                    else None
                )
                source_spec = step.config.get("source") or step.config.get("dataset")
                ingest_res: dict[str, Any] | None = None
                if source_spec:
                    resolved_src = _resolve_step_dataset_spec(source_spec)
                    ingest_res = company_brain_ingest(
                        store_dir,
                        resolved_src,
                        acl_scope=normalized_source_acl,
                        classification=step.config.get("classification"),
                        weight_eligible=step.config.get("weight_eligible"),
                        scrub_secrets=bool(step.config.get("scrub_secrets", True)),
                    )
                raw_write_cost = step.config.get("write_cost_tokens")
                cons_res = company_brain_consolidate(
                    store_dir,
                    out_dir_step,
                    mode=mode,
                    target_acl_scope=target_acl,
                    dry_run=False,
                    write_cost_tokens=int(raw_write_cost) if raw_write_cost is not None else None,
                )
                rows_path = Path(
                    str(
                        cons_res.get("rows_path")
                        or cons_res.get("consolidation_rows_path")
                        or (out_dir_step / "consolidation_rows.jsonl")
                    )
                )
                manifest_path = Path(
                    str(
                        cons_res.get("manifest_path")
                        or (out_dir_step / "consolidation_manifest.json")
                    )
                )
                if not manifest_path.is_file():
                    manifest_path = step_dir / "consolidation_manifest.json"
                    _write_json_atomic(manifest_path, dict(cons_res))
                company_brain_dataset_path = rows_path
                raw_skills_dir = cons_res.get("skill_cards_dir")
                company_brain_skill_cards_dir = (
                    Path(str(raw_skills_dir)).expanduser() if raw_skills_dir else None
                )
                artifacts[(step.id, "company_brain_dataset")] = rows_path
                objects[(step.id, "company_brain_dataset")] = cons_res
                has_downstream_consumer = any(
                    _step_uses_company_brain_placeholder(rem)
                    or any(
                        isinstance(ref, StageArtifactRef) and ref.from_step == step.id
                        for ref in rem.inputs.values()
                    )
                    for rem in enabled_steps[step_idx + 1 :]
                )
                eligible_count = int(
                    cons_res.get(
                        "eligible_doc_count",
                        cons_res.get(
                            "eligible_rows",
                            cons_res.get("rows_written", cons_res.get("eligible_docs", 0)),
                        ),
                    )
                )
                if eligible_count == 0 and has_downstream_consumer:
                    raise FlowError(
                        f"Step {step.id!r} (company_brain) produced 0 eligible rows for "
                        f"target_acl_scope={target_acl!r} (mode={mode!r}); downstream steps "
                        f"depending on $company_brain cannot proceed. Inspect {manifest_path}."
                    )
                cb_source_shas = list(
                    dict.fromkeys(
                        str(s).strip().lower()
                        for s in (
                            cons_res.get("source_doc_shas")
                            or cons_res.get("eligible_doc_shas")
                            or ()
                        )
                        if isinstance(s, str) and s.strip()
                    )
                )
                resolved_store_str = str(
                    Path(str(cons_res.get("store_dir") or store_dir)).expanduser().resolve()
                )
                resolved_out_str = str(
                    Path(str(cons_res.get("out_dir") or out_dir_step)).expanduser().resolve()
                )
                has_company_brain_provenance = True
                company_brain_provenance["source_doc_shas"] = list(
                    dict.fromkeys([*company_brain_provenance["source_doc_shas"], *cb_source_shas])
                )
                company_brain_provenance["mode"] = mode
                company_brain_provenance["target_acl_scope"] = target_acl
                company_brain_provenance["store_dir"] = resolved_store_str
                company_brain_provenance["out_dir"] = resolved_out_str
                resolved_manifest = str(manifest_path.resolve())
                if resolved_manifest not in company_brain_provenance["manifest_paths"]:
                    company_brain_provenance["manifest_paths"].append(resolved_manifest)
                elapsed = time.perf_counter() - step_t0
                cb_metrics: dict[str, Any] = {
                    "mode": mode,
                    "target_acl_scope": target_acl,
                    "eligible_doc_count": eligible_count,
                    "store_dir": resolved_store_str,
                    "out_dir": resolved_out_str,
                    "source_doc_shas": list(cb_source_shas),
                }
                if normalized_source_acl is not None:
                    cb_metrics["source_acl_scope"] = normalized_source_acl
                if ingest_res is not None:
                    cb_metrics["ingested"] = ingest_res.get(
                        "ingested", ingest_res.get("docs_ingested", 0)
                    )
                if "excluded_doc_count" in cons_res:
                    cb_metrics["excluded_doc_count"] = cons_res["excluded_doc_count"]
                if "estimated_write_tokens" in cons_res:
                    cb_metrics["estimated_write_tokens"] = cons_res["estimated_write_tokens"]
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="company_brain_dataset",
                        artifact_path=rows_path,
                        receipt_path=manifest_path,
                        metrics=cb_metrics,
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"{eligible_count} eligible row(s) consolidated ({mode}, {target_acl})",
                    )
                )
                continue

            if step.kind == "task_synth":
                from actuator.harness.task_synth import synthesize_tasks

                raw_traces = step.config.get("traces") or step.config.get("dataset")
                traces_spec = str(raw_traces or "").strip()
                if not traces_spec:
                    raise FlowError(
                        f"Step {step.id!r} (task_synth) requires config.traces (or config.dataset)."
                    )
                step_out = (
                    Path(str(step.config["out_dir"])).expanduser()
                    if step.config.get("out_dir")
                    else step_dir
                )
                raw_families = step.config.get("families")
                if raw_families is None:
                    families: tuple[str, ...] = ("repair", "build", "extend")
                elif isinstance(raw_families, str):
                    cleaned_fam = raw_families.strip().lower()
                    families = (
                        ("repair", "build", "extend")
                        if cleaned_fam == "all"
                        else tuple(f.strip() for f in raw_families.split(",") if f.strip())
                    )
                elif isinstance(raw_families, Sequence):
                    families = tuple(str(f).strip() for f in raw_families if str(f).strip())
                else:
                    raise FlowError(
                        f"Step {step.id!r} (task_synth) config.families must be a string or list."
                    )
                verify_mode = (
                    str(step.config.get("verify_mode", "static"))
                    .strip()
                    .lower()
                    .replace("-", "_")
                )
                raw_max_tasks = step.config.get("max_tasks")
                report = synthesize_tasks(
                    traces_spec,
                    step_out,
                    families=families,
                    verify_mode=verify_mode,
                    min_mutant_kill_rate=float(step.config.get("min_mutant_kill_rate", 0.5)),
                    base_image=str(step.config.get("base_image", "python:3.12-slim")),
                    max_tasks=int(raw_max_tasks) if raw_max_tasks is not None else None,
                    require_atif_scan=bool(step.config.get("require_atif_scan", False)),
                    enable_atif_scan=bool(step.config.get("enable_atif_scan", True)),
                    runner=hygiene_runner if verify_mode == "docker" else None,
                    allow_task_env=tuple(step.config.get("allow_task_env") or ()),
                    verifier_timeout_sec=float(step.config.get("verifier_timeout_sec", 60.0)),
                    agent_timeout_sec=float(step.config.get("agent_timeout_sec", 300.0)),
                    max_mutants=int(step.config.get("max_mutants", 12)),
                )
                synthesized_tasks_dir = Path(report.tasks_dir)
                manifest_path = Path(report.manifest_path)
                artifacts[(step.id, "synthesized_tasks")] = synthesized_tasks_dir
                objects[(step.id, "synthesized_tasks")] = report
                has_downstream_consumer = any(
                    _step_uses_task_synth_placeholder(rem)
                    or (
                        rem.kind in ("verifier_hygiene", "qualify")
                        and not str(rem.config.get("dataset") or "").strip()
                    )
                    or any(
                        isinstance(ref, StageArtifactRef) and ref.from_step == step.id
                        for ref in rem.inputs.values()
                    )
                    for rem in enabled_steps[step_idx + 1 :]
                )
                if len(report.passed_task_ids) == 0 and has_downstream_consumer:
                    raise FlowError(
                        f"Step {step.id!r} (task_synth) produced 0 verified tasks "
                        f"(traces_read={report.traces_read}, traces_quarantined={report.traces_quarantined}, "
                        f"candidates_built={report.candidates_built}, "
                        f"quarantined_tasks={len(report.quarantined_tasks)}); "
                        f"downstream steps depending on synthesized tasks cannot proceed. "
                        f"Inspect {manifest_path}."
                    )
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="synthesized_tasks",
                        artifact_path=synthesized_tasks_dir,
                        receipt_path=manifest_path,
                        metrics={
                            "traces_read": report.traces_read,
                            "traces_quarantined": report.traces_quarantined,
                            "candidates_built": report.candidates_built,
                            "passed_count": len(report.passed_task_ids),
                            "quarantined_count": len(report.quarantined_tasks),
                            "verify_mode": report.verify_mode,
                        },
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"{len(report.passed_task_ids)} verified of {report.candidates_built} "
                        f"candidate(s) from {report.traces_read} trace(s) ({report.verify_mode})",
                    )
                )
                continue

            if step.kind == "verifier_hygiene":
                from actuator.harness.hygiene import run_verifier_hygiene

                dataset_spec = _resolve_step_dataset_spec(step.config.get("dataset"))
                if not dataset_spec:
                    raise FlowError(f"Step {step.id!r} (verifier_hygiene) requires config.dataset.")
                tdirs = _get_task_dirs(dataset_spec)
                raw_conc = step.config.get("max_concurrent_containers")
                report = run_verifier_hygiene(
                    list(tdirs.values()),
                    dataset=dataset_spec,
                    runner=hygiene_runner,
                    out_dir=step_dir,
                    allow_task_env=tuple(step.config.get("allow_task_env") or ()),
                    min_timeout_sec=float(step.config.get("min_timeout_sec", 10.0)),
                    max_concurrent_containers=raw_conc,
                    use_cache=step.config.get("cache") is not False,
                    include_alt_valid=bool(step.config.get("include_alt_valid", False)),
                )
                if report.unchecked:
                    # Missing is never zero: tasks this computer could not check are named,
                    # and the run stops if too few checked tasks are left to go on with.
                    for line in _hygiene_unchecked_lines(report):
                        print(line, file=sys.stderr, flush=True)
                    too_few = _hygiene_unchecked_refusal(report, tdirs)
                    if too_few is not None:
                        raise too_few
                hygiene_report = report
                q_path = step_dir / "quarantined.json"
                artifacts[(step.id, "quarantine_report")] = q_path
                objects[(step.id, "quarantine_report")] = report
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="quarantine_report",
                        artifact_path=q_path,
                        metrics={
                            "passed_count": len(report.passed_task_ids),
                            "quarantined_count": len(report.quarantined),
                            "reference_unavailable_count": len(report.reference_unavailable_ids),
                            "unchecked_count": len(report.unchecked),
                            "checks_total": report.checks_total,
                            "checks_cached": report.checks_cached,
                            "checks_infra_failed": report.checks_infra_failed,
                            "max_concurrent_containers": report.max_concurrent_containers,
                        },
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                no_ref = len(report.reference_unavailable_ids)
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"{len(report.passed_task_ids)} passed, {len(report.quarantined)} quarantined"
                        + (
                            f", {len(report.unchecked)} could not be checked on this computer "
                            "(left out; checked again on the next run)"
                            if report.unchecked
                            else ""
                        )
                        + (f", {no_ref} without a reference solution (checked by noop/wrong only)" if no_ref else "")
                        + (
                            f"; {report.checks_cached} of {report.checks_total} checks reused from the hygiene cache"
                            if report.checks_cached
                            else ""
                        ),
                    )
                )
                continue

            if step.kind == "qualify":
                from actuator.harness.qualify import qualify_tasks

                q_in = _resolve_input(step, "quarantine", "quarantine_report") or hygiene_report
                q_fallback = str(getattr(q_in, "dataset", None) or "").strip() if q_in is not None else ""
                dataset_spec = _resolve_step_dataset_spec(
                    step.config.get("dataset"), fallback=q_fallback
                )
                if not dataset_spec:
                    raise FlowError(f"Step {step.id!r} (qualify) requires config.dataset.")
                tdirs = _get_task_dirs(dataset_spec)
                if q_in is not None and hasattr(q_in, "passed_task_ids"):
                    selected_dirs = [tdirs[tid] for tid in q_in.passed_task_ids if tid in tdirs]
                else:
                    selected_dirs = list(tdirs.values())
                if not selected_dirs:
                    raise FlowError(
                        f"Step {step.id!r} (qualify) received 0 passing tasks after verifier hygiene."
                    )

                targets = _harness_targets_for(step, dataset_spec, reasoning_effort=pipeline_effort)
                k_attempts = int(step.config.get("k_attempts", step.config.get("k_rollouts", 4)))
                raw_group_size = step.config.get("group_size")
                if raw_group_size is not None:
                    group_size = max(2, int(raw_group_size))
                else:
                    downstream_gens = [
                        int(
                            ((s.recipe or {}).get("trainer_args") or {}).get("num_generations")
                            or s.config.get("num_generations")
                            or 0
                        )
                        for s in enabled_steps[step_idx + 1 :]
                        if s.kind in TRAINING_RECIPE_KINDS or s.kind == "coopt"
                    ]
                    group_size = max(2, max([4, k_attempts, *downstream_gens]))
                if step.config.get("keep_all_fail") is not None:
                    keep_all_fail = bool(step.config["keep_all_fail"])
                else:
                    keep_all_fail = any(
                        s.kind in ("harness_refine", "coopt")
                        and (
                            (
                                isinstance(s.inputs.get("split"), StageArtifactRef)
                                and s.inputs["split"].from_step == step.id
                                and s.inputs["split"].artifact == "qualified_split"
                            )
                            or "split" not in s.inputs
                        )
                        for s in enabled_steps[step_idx + 1 :]
                    )
                train_frac = float(step.config.get("train_fraction", step.config.get("train_frac", 0.60)))
                dev_frac = float(step.config.get("dev_fraction", step.config.get("dev_frac", 0.20)))
                raw_test_frac = step.config.get("test_fraction", step.config.get("test_frac"))
                if raw_test_frac is not None:
                    test_frac = float(raw_test_frac)
                    if test_frac <= 0.0:
                        raise FlowError(
                            f"Step {step.id!r} (qualify) requires test_fraction > 0 to keep an untouched test split."
                        )
                    if abs((train_frac + dev_frac + test_frac) - 1.0) > 1e-3:
                        raise FlowError(
                            f"Step {step.id!r} (qualify) split fractions must sum to 1.0 "
                            f"(got train={train_frac}, dev={dev_frac}, test={test_frac})."
                        )

                runner = _runner_for(step, step_dir, selected_dirs)
                eff_url = _llm_url_for(step)
                base_model_name = str(loaded.model or targets[0].model or "base")
                min_mixed_prob = float(step.config.get("min_mixed_prob", 0.25))
                if managed_vllm_base is not None:
                    _wake_vllm_server(managed_vllm_base, sleep_level=pipeline_sleep_level)

                if len(targets) == 1:
                    split = qualify_tasks(
                        selected_dirs,
                        harness=targets[0],
                        base_model=base_model_name,
                        rollout_runner=runner,
                        llm_url=eff_url,
                        k_rollouts=k_attempts,
                        group_size=group_size,
                        seed=loaded.run.seed,
                        train_frac=train_frac,
                        dev_frac=dev_frac,
                        min_mixed_prob=min_mixed_prob,
                        keep_all_fail=keep_all_fail,
                        out_dir=step_dir,
                    )
                    per_harness_summary: dict[str, Any] = {
                        targets[0].name: {
                            "n_train": len(split.train_ids),
                            "n_dev": len(split.dev_ids),
                            "n_test": len(split.test_ids),
                        }
                    }
                else:
                    per_harness_splits: dict[str, Any] = {}
                    for h_target in targets:
                        sub_dir = step_dir / f"qualify_{h_target.name}"
                        sub_dir.mkdir(parents=True, exist_ok=True)
                        per_harness_splits[h_target.name] = qualify_tasks(
                            selected_dirs,
                            harness=h_target,
                            base_model=base_model_name,
                            rollout_runner=runner,
                            llm_url=eff_url,
                            k_rollouts=k_attempts,
                            group_size=group_size,
                            seed=loaded.run.seed,
                            train_frac=train_frac,
                            dev_frac=dev_frac,
                            min_mixed_prob=min_mixed_prob,
                            keep_all_fail=keep_all_fail,
                            out_dir=sub_dir,
                        )
                    split = _pool_multi_harness_splits(
                        per_harness_splits,
                        dataset=dataset_spec,
                        base_model=base_model_name,
                        k_attempts=k_attempts,
                    )
                    _write_json_atomic(step_dir / "qualified_tasks.json", split.to_dict())
                    _write_json_atomic(
                        step_dir / "qualified_tasks_by_harness.json",
                        {name: s.to_dict() for name, s in per_harness_splits.items()},
                    )
                    per_harness_summary = {
                        name: {
                            "n_train": len(s.train_ids),
                            "n_dev": len(s.dev_ids),
                            "n_test": len(s.test_ids),
                        }
                        for name, s in per_harness_splits.items()
                    }

                split_obj = split
                split_digests = dict(split.split_digests)
                test_reads = max(test_reads, int(split.test_reads))
                q_split_path = step_dir / "qualified_tasks.json"
                artifacts[(step.id, "qualified_split")] = q_split_path
                objects[(step.id, "qualified_split")] = split
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="qualified_split",
                        artifact_path=q_split_path,
                        metrics={
                            "harnesses": [t.name for t in targets],
                            "per_harness": per_harness_summary,
                            "n_train": len(split.train_ids),
                            "n_dev": len(split.dev_ids),
                            "n_test": len(split.test_ids),
                            "n_mixed": len(split.mixed_ids),
                            "n_all_fail": len(split.all_fail_ids),
                            "n_all_pass": len(split.all_pass_ids),
                            "keep_all_fail": keep_all_fail,
                            "mde_95": split.mde.mde_95,
                            "sufficient_power": split.mde.sufficient_power,
                            "family_key": split.family_key,
                            "n_families": len(set(split.family_map.values())),
                            "max_concurrent_containers": rollout_concurrency.get(step.id),
                            "reasoning_effort": pipeline_effort,
                        },
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"train={len(split.train_ids)} dev={len(split.dev_ids)} test={len(split.test_ids)}",
                    )
                )
                continue

            if step.kind == "trace_repair":
                from actuator.harness.trace_repair import (
                    DEFAULT_CONTINUATIONS,
                    DEFAULT_MIN_PASSES,
                    MAX_PASSING_CAP,
                    MAX_REPAIRED_CAP,
                    TraceRepairConfig,
                    build_trace_repair_dataset,
                )
                from actuator.harness.traces import load_traces

                trace_src = (
                    _resolve_artifact_path(step, "traces", "traces")
                    or step.config.get("traces")
                    or step.config.get("dataset")
                    or step.config.get("source")
                )
                if trace_src is None or not str(trace_src).strip():
                    raise ActuatorRefusal(
                        f"Step {step.id!r} (trace_repair) requires a trace source via "
                        "inputs.traces or config.traces / config.dataset.",
                        code="refused",
                    )
                trace_fmt = str(step.config.get("trace_format") or step.config.get("format") or "auto")
                default_acl = str(
                    step.config.get("source_acl_scope")
                    or step.config.get("data_acl_scope")
                    or step.config.get("dataset_acl_scope")
                    or loaded.effective_acl_scope(step)
                )
                default_elig = bool(step.config.get("weight_eligible", False))
                loaded_traces = load_traces(
                    Path(str(trace_src)).expanduser(),
                    format=trace_fmt,
                    acl_scope=default_acl,
                    weight_eligible=default_elig,
                )
                refl_cfg = _resolve_reflection_lm_config(
                    step.config,
                    reflection_model=reflection_model,
                    reflection_api_base=reflection_api_base,
                )
                verif_mode_raw = str(step.config.get("verification_mode") or "verified").strip()
                verif_mode: Any = (
                    "unverified_offline"
                    if verif_mode_raw == "unverified_offline"
                    else verif_mode_raw
                )
                passing_strat_raw = str(step.config.get("passing_turn_strategy") or "last").strip()
                passing_strat: Any = (
                    "random" if passing_strat_raw == "random" else passing_strat_raw
                )
                repair_cfg = TraceRepairConfig(
                    max_repaired=int(step.config.get("max_repaired", MAX_REPAIRED_CAP)),
                    max_passing=int(step.config.get("max_passing", MAX_PASSING_CAP)),
                    n_continuations=int(step.config.get("n_continuations", DEFAULT_CONTINUATIONS)),
                    min_passes=int(step.config.get("min_passes", DEFAULT_MIN_PASSES)),
                    verification_mode=verif_mode,
                    require_weight_eligible=bool(step.config.get("require_weight_eligible", True)),
                    allow_public_without_flag=bool(
                        step.config.get("allow_public_without_flag", True)
                    ),
                    passing_turn_strategy=passing_strat,
                    seed=int(step.config.get("seed", loaded.run.seed)),
                    reflection_lm=refl_cfg,
                    max_reflection_calls=(
                        int(step.config["max_reflection_calls"])
                        if step.config.get("max_reflection_calls") is not None
                        else None
                    ),
                    max_wall_seconds=(
                        float(step.config["max_wall_seconds"])
                        if step.config.get("max_wall_seconds") is not None
                        else None
                    ),
                )
                from actuator.recipes.stages import (
                    acl_allows_target,
                    intersect_acl_scopes,
                    validate_acl_scope,
                )

                try:
                    target_acl = validate_acl_scope(
                        str(
                            step.config.get("target_acl_scope")
                            or step.config.get("output_acl_scope")
                            or loaded.effective_acl_scope(step)
                        )
                    )
                except ValueError as exc:
                    raise ActuatorRefusal(str(exc), code="refused") from None
                if loaded_traces:
                    try:
                        trace_acls = [validate_acl_scope(t.acl_scope) for t in loaded_traces]
                    except ValueError as exc:
                        raise ActuatorRefusal(str(exc), code="refused") from None
                    pre_shared_acl = intersect_acl_scopes(trace_acls)
                    if pre_shared_acl is None:
                        distinct = sorted(set(trace_acls))
                        raise ActuatorRefusal(
                            f"Refusing trace_repair step {step.id!r}: incompatible ACL scopes "
                            f"({', '.join(distinct)}).",
                            code="refused",
                            facts={"acl_scopes": distinct},
                        )
                    if not acl_allows_target(pre_shared_acl, target_acl):
                        raise ActuatorRefusal(
                            f"Refusing trace_repair step {step.id!r}: trace data at ACL scope "
                            f"{pre_shared_acl!r} cannot be widened to target ACL scope {target_acl!r}.",
                            code="refused",
                            facts={"data_acl_scope": pre_shared_acl, "target_acl_scope": target_acl},
                        )
                out_jsonl = (
                    Path(str(step.config["out"])).expanduser()
                    if step.config.get("out")
                    else step_dir / "trace_repair.jsonl"
                )
                summary = build_trace_repair_dataset(
                    loaded_traces,
                    out_jsonl,
                    config=repair_cfg,
                    continuation_verifier=continuation_verifier,
                    rewriter_fn=rewriter_fn,
                    reflection_lm_fn=reflection_lm_fn,
                )
                effective_repair_acl = validate_acl_scope(summary.effective_acl_scope)
                if not acl_allows_target(effective_repair_acl, target_acl):
                    with contextlib.suppress(OSError):
                        summary.out_path.unlink()
                    raise ActuatorRefusal(
                        f"Refusing trace_repair step {step.id!r}: repaired dataset at ACL scope "
                        f"{effective_repair_acl!r} cannot be widened to target ACL scope {target_acl!r}.",
                        code="refused",
                        facts={
                            "data_acl_scope": effective_repair_acl,
                            "target_acl_scope": target_acl,
                        },
                    )
                manifest_payload = {
                    **summary.to_dict(),
                    "step_id": step.id,
                    "source": str(trace_src),
                    "trace_format": trace_fmt,
                    "input_trace_count": len(loaded_traces),
                }
                _write_json_atomic(step_dir / "trace_repair_manifest.json", manifest_payload)
                artifacts[(step.id, "traces")] = summary.out_path
                objects[(step.id, "traces")] = summary
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="traces",
                        artifact_path=summary.out_path,
                        metrics=manifest_payload,
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"repaired={summary.repaired_count} passing={summary.passing_count}",
                    )
                )
                continue

            if step.kind == "trace_sft":
                import importlib.util as _importlib_util

                from actuator.data import rows as data_rows
                from actuator.harness.traces import export_trace_sft_jsonl, load_traces
                from actuator.recipes.hardware import detect as _detect_hw

                upstream_obj = _resolve_input(step, "traces", "traces")
                trace_path_ref = _resolve_artifact_path(step, "traces", "traces")
                raw_source = (
                    trace_path_ref
                    or step.config.get("traces")
                    or step.config.get("dataset")
                    or step.config.get("source")
                    or ((step.recipe or {}).get("transform") or {}).get("dataset")
                )
                if raw_source is None or not str(raw_source).strip():
                    raise ActuatorRefusal(
                        f"Step {step.id!r} (trace_sft) requires a trace or repaired JSONL dataset "
                        "via inputs.traces or config.traces / config.dataset.",
                        code="refused",
                    )
                src_path = Path(str(raw_source)).expanduser()
                req_weight_elig = bool(step.config.get("require_weight_eligible", True))
                allow_pub = bool(step.config.get("allow_public_without_flag", True))
                is_repaired_pc = (
                    hasattr(upstream_obj, "repaired_count") and hasattr(upstream_obj, "out_path")
                ) or _is_prompt_completion_jsonl(src_path)

                from actuator.recipes.stages import acl_allows_target, validate_acl_scope

                try:
                    target_acl = validate_acl_scope(
                        str(
                            step.config.get("target_acl_scope")
                            or step.config.get("output_acl_scope")
                            or loaded.effective_acl_scope(step)
                        )
                    )
                except ValueError as exc:
                    raise ActuatorRefusal(str(exc), code="refused") from None

                export_meta: dict[str, Any] = {}
                if is_repaired_pc:
                    sft_jsonl_path = (
                        Path(upstream_obj.out_path)
                        if hasattr(upstream_obj, "out_path")
                        else src_path
                    )
                    validated_sft = data_rows.validate(sft_jsonl_path, kind="sft")
                    if validated_sft.shape != "prompt-completion":
                        raise ActuatorRefusal(
                            f"Step {step.id!r} (trace_sft) expected prompt-completion rows in "
                            f"{sft_jsonl_path}, got {validated_sft.shape!r}.",
                            code="refused",
                        )
                    shared_acl = _enforce_jsonl_acl_and_eligibility(
                        sft_jsonl_path,
                        require_weight_eligible=req_weight_elig,
                        allow_public_without_flag=allow_pub,
                    )
                    raw_effective_acl = (
                        shared_acl
                        or getattr(upstream_obj, "effective_acl_scope", None)
                        or step.config.get("source_acl_scope")
                        or step.config.get("data_acl_scope")
                        or step.config.get("dataset_acl_scope")
                        or target_acl
                    )
                    try:
                        effective_data_acl = validate_acl_scope(str(raw_effective_acl))
                    except ValueError as exc:
                        raise ActuatorRefusal(str(exc), code="refused") from None
                    if not acl_allows_target(effective_data_acl, target_acl):
                        raise ActuatorRefusal(
                            f"Refusing trace_sft step {step.id!r}: dataset at ACL scope "
                            f"{effective_data_acl!r} cannot be widened to target ACL scope {target_acl!r}.",
                            code="refused",
                            facts={
                                "data_acl_scope": effective_data_acl,
                                "target_acl_scope": target_acl,
                            },
                        )
                    export_meta = {
                        "dataset_shape": validated_sft.shape,
                        "row_count": len(validated_sft.rows),
                        "effective_acl_scope": effective_data_acl,
                    }
                else:
                    trace_fmt = str(
                        step.config.get("trace_format") or step.config.get("format") or "auto"
                    )
                    default_acl = str(
                        step.config.get("source_acl_scope")
                        or step.config.get("data_acl_scope")
                        or step.config.get("dataset_acl_scope")
                        or target_acl
                    )
                    default_elig = bool(step.config.get("weight_eligible", False))
                    raw_traces = load_traces(
                        src_path,
                        format=trace_fmt,
                        acl_scope=default_acl,
                        weight_eligible=default_elig,
                    )
                    exp_summary = export_trace_sft_jsonl(
                        raw_traces,
                        step_dir / "trace_sft.jsonl",
                        include_failed=bool(step.config.get("include_failed", False)),
                        require_weight_eligible=req_weight_elig,
                        allow_public_without_flag=allow_pub,
                    )
                    sft_jsonl_path = exp_summary.out_path
                    try:
                        effective_data_acl = validate_acl_scope(exp_summary.effective_acl_scope)
                    except ValueError as exc:
                        raise ActuatorRefusal(str(exc), code="refused") from None
                    if not acl_allows_target(effective_data_acl, target_acl):
                        with contextlib.suppress(OSError):
                            sft_jsonl_path.unlink()
                        raise ActuatorRefusal(
                            f"Refusing trace_sft step {step.id!r}: trace data at ACL scope "
                            f"{effective_data_acl!r} cannot be widened to target ACL scope {target_acl!r}.",
                            code="refused",
                            facts={
                                "data_acl_scope": effective_data_acl,
                                "target_acl_scope": target_acl,
                            },
                        )
                    validated_sft = data_rows.validate(sft_jsonl_path, kind="sft")
                    export_meta = {
                        **exp_summary.to_dict(),
                        "dataset_shape": validated_sft.shape,
                        "row_count": len(validated_sft.rows),
                        "effective_acl_scope": effective_data_acl,
                    }

                sft_body: dict[str, Any] = dict(step.recipe or {})
                sft_transform = dict(sft_body.get("transform") or {})
                sft_transform["kind"] = "sft"
                sft_transform["dataset"] = str(sft_jsonl_path)
                sft_transform["acl_scope"] = effective_data_acl
                sft_body["transform"] = sft_transform
                sft_training = dict(sft_body.get("training") or {})
                if validated_sft.shape == "prompt-completion":
                    # Conversational prompt+completion rows mask the entire prompt via TRL
                    # completion_only_loss=True and MLX mask_prompt=True; keep assistant_only_loss off.
                    sft_training["assistant_only_loss"] = False
                if (
                    "engine" not in sft_training
                    and not step.config.get("engine")
                    and _detect_hw().kind == "mps"
                    and _importlib_util.find_spec("mlx_lm") is not None
                    and not sft_body.get("control")
                    and not bool((sft_body.get("eval") or {}).get("canary"))
                    and not sft_training.get("select_best")
                ):
                    sft_training["engine"] = "mlx"
                if sft_training:
                    sft_body["training"] = sft_training
                sft_body.setdefault("budget", {"epochs": 1})
                sft_step = step.model_copy(update={"recipe": sft_body})
                sft_init_adapter = _resolve_artifact_path(step, "adapter", "adapter")
                compiled_sft = _compile_pipeline_step_recipe(
                    loaded,
                    sft_step,
                    parent_out=run_dir,
                    init_adapter_path=(
                        str(sft_init_adapter) if sft_init_adapter is not None else None
                    ),
                )
                sub_res = _execute_training_step(
                    compiled_sft,
                    step_dir,
                    step_executor=step_executor,
                    shared_vllm_url=None,
                    gpus=gpus,
                    verbose=verbose,
                )
                art_kind: Any = (
                    "adapter"
                    if (compiled_sft.lora is not None and compiled_sft.export_mode == "adapter")
                    else "merged"
                )
                if sub_res.exit_code == EXIT_OK and sub_res.artifact_path is not None:
                    artifacts[(step.id, art_kind)] = sub_res.artifact_path
                    if art_kind == "adapter":
                        latest_adapter_path = sub_res.artifact_path
                        latest_model_artifact = (sub_res.artifact_path, "adapter")
                    elif art_kind == "merged":
                        latest_model_artifact = (sub_res.artifact_path, "merged")
                elapsed = time.perf_counter() - step_t0
                step_failed = sub_res.exit_code != EXIT_OK
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="failed" if step_failed else "ok",
                        artifact_kind=art_kind,
                        artifact_path=sub_res.artifact_path,
                        receipt_path=sub_res.receipt_path,
                        metrics={
                            "verdict": sub_res.verdict,
                            "exit_code": sub_res.exit_code,
                            **export_meta,
                        },
                        elapsed_s=elapsed,
                        error=(
                            f"Training step {step.id!r} exited with code {sub_res.exit_code}."
                            if step_failed
                            else None
                        ),
                    ),
                    step_dir,
                )
                stage_records.append(StageRecord(step.id, sub_res.verdict, elapsed, step.kind))
                if step_failed:
                    for rem_idx in range(step_idx + 1, len(enabled_steps)):
                        rem = enabled_steps[rem_idx]
                        rem_dir = run_dir / "steps" / rem.id
                        rem_dir.mkdir(parents=True, exist_ok=True)
                        _record_step_done(
                            rem_idx,
                            StepExecutionResult(
                                step_id=rem.id,
                                kind=rem.kind,
                                status="skipped",
                                error=f"Skipped because prior step {step.id!r} failed.",
                            ),
                            rem_dir,
                            emit_phase=False,
                        )
                        stage_records.append(
                            StageRecord(rem.id, "skipped", 0.0, f"skipped after {step.id} failed")
                        )
                    break
                continue

            if step.kind == "skillopt_sleep":
                from actuator.eval.stats import ALPHA
                from actuator.harness.contracts import (
                    HarnessSurface,
                    MDEEstimate,
                    QualifiedTaskSplit,
                )
                from actuator.harness.qualify import compute_split_digest
                from actuator.harness.refine import (
                    DEFAULT_SKILL_MAX_TOKENS,
                    DEFAULT_SKILL_MIN_TOKENS,
                )
                from actuator.harness.skillopt_sleep import (
                    SkillOptSleepConfig,
                    run_skillopt_sleep,
                )
                from actuator.harness.traces import load_traces

                trace_src = (
                    _resolve_artifact_path(step, "traces", "traces")
                    or step.config.get("traces")
                    or step.config.get("dataset")
                    or step.config.get("source")
                )
                if trace_src is None or not str(trace_src).strip():
                    raise ActuatorRefusal(
                        f"Step {step.id!r} (skillopt_sleep) requires a trace source via "
                        "inputs.traces or config.traces / config.dataset.",
                        code="refused",
                    )
                trace_fmt = str(step.config.get("trace_format") or step.config.get("format") or "auto")
                default_acl = str(
                    step.config.get("source_acl_scope")
                    or step.config.get("data_acl_scope")
                    or loaded.effective_acl_scope(step)
                )
                default_elig = bool(step.config.get("weight_eligible", False))
                sleep_traces = load_traces(
                    Path(str(trace_src)).expanduser(),
                    format=trace_fmt,
                    acl_scope=default_acl,
                    weight_eligible=default_elig,
                )

                proposal_only_flag = bool(step.config.get("proposal_only", False))
                split_in = _resolve_input(step, "split", "qualified_split") or split_obj
                if isinstance(split_in, Path) and split_in.is_file():
                    split_in = QualifiedTaskSplit.from_dict(
                        json.loads(split_in.read_text(encoding="utf-8"))
                    )
                if split_in is None and step.config.get("split"):
                    cfg_split_path = Path(str(step.config["split"])).expanduser()
                    if cfg_split_path.is_file():
                        split_in = QualifiedTaskSplit.from_dict(
                            json.loads(cfg_split_path.read_text(encoding="utf-8"))
                        )
                if split_in is None and any(
                    step.config.get(k) is not None for k in ("train_ids", "dev_ids", "test_ids")
                ):
                    tr_ids = tuple(str(x) for x in (step.config.get("train_ids") or ()))
                    dv_ids = tuple(str(x) for x in (step.config.get("dev_ids") or ()))
                    te_ids = tuple(str(x) for x in (step.config.get("test_ids") or ()))
                    split_in = QualifiedTaskSplit(
                        dataset=str(trace_src),
                        harness_name=str(step.config.get("harness") or loaded.harness or "offline"),
                        base_model=str(step.config.get("model") or loaded.model or "offline"),
                        train_ids=tr_ids,
                        dev_ids=dv_ids,
                        test_ids=te_ids,
                        all_fail_ids=(),
                        all_pass_ids=(),
                        family_map={},
                        median_passing_tool_calls={},
                        split_digests={
                            "train": compute_split_digest(tr_ids),
                            "dev": compute_split_digest(dv_ids),
                            "test": compute_split_digest(te_ids),
                        },
                        mde=MDEEstimate(
                            n_test=len(te_ids),
                            k_attempts=1,
                            estimated_task_sd=0.0,
                            mde_95=1.0,
                            recommended_k=3,
                            sufficient_power=False,
                            note="offline SkillOpt-Sleep split",
                        ),
                    )
                if split_in is None and proposal_only_flag:
                    inferred_train = tuple(
                        sorted({t.task_id for t in sleep_traces if t.task_id})
                    )
                    split_in = QualifiedTaskSplit(
                        dataset=str(trace_src),
                        harness_name=str(step.config.get("harness") or loaded.harness or "offline"),
                        base_model=str(step.config.get("model") or loaded.model or "offline"),
                        train_ids=inferred_train,
                        dev_ids=(),
                        test_ids=(),
                        all_fail_ids=(),
                        all_pass_ids=(),
                        family_map={},
                        median_passing_tool_calls={},
                        split_digests={
                            "train": compute_split_digest(inferred_train),
                            "dev": compute_split_digest(()),
                            "test": compute_split_digest(()),
                        },
                        mde=MDEEstimate(
                            n_test=0,
                            k_attempts=1,
                            estimated_task_sd=0.0,
                            mde_95=1.0,
                            recommended_k=3,
                            sufficient_power=False,
                            note="proposal-only offline SkillOpt-Sleep split",
                        ),
                    )
                if split_in is None:
                    raise ActuatorRefusal(
                        f"Step {step.id!r} (skillopt_sleep) requires a qualified_split input "
                        "(or config.train_ids/dev_ids/test_ids), or proposal_only=True for "
                        "offline inspection without promotion.",
                        code="refused",
                    )

                skill_rel = str(step.config.get("skill_relative_path") or "skills/harness_skill.md")
                allowlisted = tuple(
                    step.config.get("editable_paths")
                    or step.config.get("allowlisted_paths")
                    or ("skills",)
                )
                if step.config.get("editable_root"):
                    editable_root = Path(str(step.config["editable_root"])).expanduser().resolve()
                else:
                    editable_root = _bootstrap_editable_surface(step_dir, allowlisted)
                    (editable_root / "skills").mkdir(parents=True, exist_ok=True)
                if step.config.get("readonly_floor_paths"):
                    floor_paths = tuple(str(p) for p in step.config["readonly_floor_paths"])
                else:
                    floor_split = step_dir / "floor_split.json"
                    floor_split.write_text(
                        json.dumps(split_in.to_dict(), indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    floor_paths = (str(floor_split),)

                surface = HarnessSurface(
                    editable_root=editable_root,
                    allowlisted_paths=allowlisted,
                    readonly_floor_paths=floor_paths,
                )
                refl_cfg = _resolve_reflection_lm_config(
                    step.config,
                    reflection_model=reflection_model,
                    reflection_api_base=reflection_api_base,
                )
                raw_bench = step.config.get("benchmark_names") or ()
                bench_tuple = (
                    (str(raw_bench),)
                    if isinstance(raw_bench, str)
                    else tuple(str(b) for b in raw_bench)
                )
                sleep_cfg = SkillOptSleepConfig(
                    skill_relative_path=skill_rel,
                    skill_min_tokens=int(
                        step.config.get("skill_min_tokens", DEFAULT_SKILL_MIN_TOKENS)
                    ),
                    skill_max_tokens=int(
                        step.config.get(
                            "skill_max_tokens",
                            step.config.get("skill_token_budget", DEFAULT_SKILL_MAX_TOKENS),
                        )
                    ),
                    max_clusters=int(step.config.get("max_clusters", 8)),
                    min_cluster_size=int(step.config.get("min_cluster_size", 1)),
                    max_iterations=int(step.config.get("max_iterations", 3)),
                    max_reflection_calls=int(step.config.get("max_reflection_calls", 10)),
                    max_wall_seconds=float(step.config.get("max_wall_seconds", 600.0)),
                    baseline_noise_repeats=int(step.config.get("baseline_noise_repeats", 1)),
                    min_noise_floor=float(step.config.get("min_noise_floor", 0.0)),
                    target_acl_scope=str(
                        step.config.get("target_acl_scope") or loaded.effective_acl_scope(step)
                    ),
                    allow_private_skills=bool(step.config.get("allow_private_skills", False)),
                    require_weight_eligible=bool(step.config.get("require_weight_eligible", False)),
                    allow_public_without_flag=bool(
                        step.config.get("allow_public_without_flag", True)
                    ),
                    proposal_only=proposal_only_flag,
                    require_statistical_significance=bool(
                        step.config.get("require_statistical_significance", True)
                    ),
                    has_deterministic_verifier=bool(
                        step.config.get("has_deterministic_verifier", True)
                    ),
                    alpha=float(step.config.get("alpha", ALPHA)),
                    reflection_lm=refl_cfg,
                    benchmark_names=bench_tuple,
                )
                sleep_res = run_skillopt_sleep(
                    traces=sleep_traces,
                    surface=surface,
                    split=split_in,
                    out_dir=step_dir,
                    config=sleep_cfg,
                    semantic_floor_guard=semantic_floor_guard,
                    dev_evaluator=dev_evaluator,
                    proposer_fn=proposer_fn,
                    reflection_lm_fn=reflection_lm_fn,
                )
                report_path = step_dir / "sleep_report.json"
                _write_json_atomic(report_path, sleep_res.to_dict())
                patch_art = sleep_res.artifact
                objects[(step.id, "harness_patch")] = patch_art
                promoted_patch_ready = bool(sleep_res.promoted and patch_art.patch_dir.is_dir())
                if promoted_patch_ready:
                    latest_harness_patch = patch_art
                    artifacts[(step.id, "harness_patch")] = patch_art.patch_dir
                    sleep_artifact_path = patch_art.patch_dir
                else:
                    sleep_artifact_path = report_path
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="harness_patch",
                        artifact_path=sleep_artifact_path,
                        metrics=sleep_res.to_dict(),
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "promoted" if sleep_res.promoted else "proposal_only"
                        if sleep_cfg.proposal_only
                        else "unchanged",
                        elapsed,
                        patch_art.reason,
                    )
                )
                continue

            if step.kind in TRAINING_RECIPE_KINDS:
                from actuator.harness.contracts import QualifiedTaskSplit
                from actuator.recipes.stages import is_local_mlx_harness_step

                if (
                    step.kind == "harness_adapter"
                    and is_local_mlx_harness_step(step, top_harness=loaded.harness)
                    and step_executor is None
                ):
                    import importlib.util as _importlib_util
                    import platform as _platform

                    from actuator.adapters.mlx.harness_rl import (
                        MLXHarnessGRPOTrainer,
                        MLXHarnessRLConfig,
                    )
                    from actuator.harness.contracts import (
                        empty_split_refusal,
                        reasoning_setting,
                    )
                    from actuator.recipes.stages import validate_acl_scope

                    if _platform.system() != "Darwin" or _platform.machine() != "arm64":
                        raise ActuatorRefusal(
                            "Native MLX harness_adapter RL runs on Apple Silicon Macs only.",
                            code="refused",
                        )
                    if (
                        _importlib_util.find_spec("mlx") is None
                        or _importlib_util.find_spec("mlx_lm") is None
                    ):
                        raise ActuatorRefusal(
                            'Native MLX harness_adapter RL requires mlx and mlx-lm. Install with: pip install "actuator-train[mlx]"',
                            code="refused",
                        )

                    rec_body = dict(step.recipe or {})
                    rec_lora = dict(rec_body.get("lora") or {})
                    rec_tr = dict(rec_body.get("training") or {})
                    rec_ta = dict(rec_body.get("trainer_args") or {})
                    rec_tf = dict(rec_body.get("transform") or {})
                    rec_budget = dict(rec_body.get("budget") or {})

                    env_spec = str(
                        step.config.get("environment") or rec_tf.get("environment") or ""
                    ).strip()
                    if env_spec.lower().startswith(("harbor:", "vf:")):
                        raise ActuatorRefusal(
                            f"Step {step.id!r} (harness_adapter, engine=mlx) cannot run "
                            f"{env_spec!r} locally on Apple Silicon without Linux + Docker. "
                            "Use a built-in env:* environment or tokenized episodes JSONL.",
                            code="refused",
                        )

                    eff_model = str(
                        step.config.get("model") or rec_body.get("model") or loaded.model or ""
                    ).strip()
                    if not eff_model:
                        raise ActuatorRefusal(
                            f"Step {step.id!r} (harness_adapter, engine=mlx) requires a model.",
                            code="refused",
                        )
                    try:
                        target_acl = validate_acl_scope(
                            str(
                                step.config.get("target_acl_scope")
                                or step.config.get("output_acl_scope")
                                or loaded.effective_acl_scope(step)
                            )
                        )
                    except ValueError as exc:
                        raise ActuatorRefusal(str(exc), code="refused") from None
                    source_default_acl = str(
                        step.config.get("source_acl_scope")
                        or step.config.get("data_acl_scope")
                        or step.config.get("dataset_acl_scope")
                        or target_acl
                    )
                    raw_quant = step.config.get("quantization")
                    if raw_quant is None:
                        raw_quant = rec_body.get("quantization")
                    raw_effort = step.config.get("reasoning_effort")
                    if raw_effort is None and rec_tr.get("enable_thinking") is False:
                        raw_effort = "off"
                    elif raw_effort is None and rec_tr.get("enable_thinking") is True:
                        raw_effort = "on"
                    tok_mode_raw = str(
                        step.config.get("token_weight_mode")
                        or rec_tf.get("token_weight_mode")
                        or "uniform"
                    ).strip()
                    tok_mode: Any = "dr_grpo" if tok_mode_raw == "dr_grpo" else "uniform"
                    try:
                        mlx_cfg = MLXHarnessRLConfig(
                            model=eff_model,
                            lora_rank=int(step.config.get("lora_rank", rec_lora.get("r", 16))),
                            lora_alpha=float(
                                step.config.get("lora_alpha", rec_lora.get("alpha", 32.0))
                            ),
                            lora_layers=int(step.config.get("lora_layers", 16)),
                            learning_rate=float(
                                step.config.get("learning_rate", rec_tr.get("learning_rate", 1e-5))
                            ),
                            group_size=int(
                                step.config.get(
                                    "group_size",
                                    step.config.get(
                                        "num_generations", rec_ta.get("num_generations", 4)
                                    ),
                                )
                            ),
                            kl_beta=float(step.config.get("kl_beta", rec_tr.get("beta", 0.04))),
                            clip_eps=float(step.config.get("clip_eps", 0.2)),
                            logprob_chunk_size=int(step.config.get("logprob_chunk_size", 128)),
                            token_weight_mode=tok_mode,
                            efficiency_weight=float(
                                step.config.get(
                                    "efficiency_weight", rec_tf.get("efficiency_weight", 0.0)
                                )
                            ),
                            efficiency_budget_calls=int(
                                step.config.get("efficiency_budget_calls", 30)
                            ),
                            max_seq_len=int(
                                step.config.get("max_seq_len", rec_tr.get("max_length", 4096))
                            ),
                            max_grad_norm=float(step.config.get("max_grad_norm", 1.0)),
                            seed=int(step.config.get("seed", loaded.run.seed)),
                            reasoning_effort=raw_effort,
                            quantization=str(raw_quant) if raw_quant is not None else None,
                        )
                    except ValueError as exc:
                        raise ActuatorRefusal(
                            f"Step {step.id!r} (harness_adapter, engine=mlx): {exc}",
                            code="refused",
                        ) from None

                    # Enforce qualified_split presence when pipeline includes a qualify step.
                    mlx_split_ref = _resolve_input(step, "split", "qualified_split")
                    if mlx_split_ref is None and step.config.get("split"):
                        cfg_split_p = Path(str(step.config["split"])).expanduser()
                        if cfg_split_p.is_file():
                            mlx_split_ref = cfg_split_p
                    if has_qualify_step and mlx_split_ref is None:
                        raise ActuatorRefusal(
                            f"Step {step.id!r} (harness_adapter, engine=mlx) must declare a "
                            "qualified_split input when a qualify step exists in the pipeline "
                            "so weight training stays strictly on train_ids and never trains on "
                            "dev or test tasks.",
                            code="refused",
                        )
                    if isinstance(mlx_split_ref, Path) and mlx_split_ref.is_file():
                        mlx_split_ref = QualifiedTaskSplit.from_dict(
                            json.loads(mlx_split_ref.read_text(encoding="utf-8"))
                        )
                    if (
                        mlx_split_ref is not None
                        and hasattr(mlx_split_ref, "train_ids")
                        and not tuple(mlx_split_ref.train_ids)
                        and has_qualify_step
                    ):
                        raise empty_split_refusal(
                            mlx_split_ref,
                            what=f"step {step.id!r} ({step.kind})",
                            missing="train_ids",
                        )

                    # Resolve tokenized rollout episodes (injected, JSONL/traces, or local env:*).
                    shared_acl = target_acl
                    batches: list[list[Any]] = []
                    if mlx_episodes is not None:
                        ep_obj = (
                            mlx_episodes(mlx_cfg, step_dir)
                            if callable(mlx_episodes)
                            else mlx_episodes
                        )
                        ep_seq = list(ep_obj)
                        if ep_seq and isinstance(ep_seq[0], (list, tuple)):
                            batches = [list(b) for b in ep_seq if b]
                        elif ep_seq:
                            batches = [ep_seq]
                    else:
                        ep_src = (
                            _resolve_artifact_path(step, "traces", "traces")
                            or step.config.get("episodes")
                            or step.config.get("traces")
                            or step.config.get("dataset")
                            or rec_tf.get("dataset")
                        )
                        if ep_src is not None and str(ep_src).strip():
                            ep_list, shared_acl = _load_mlx_rollout_episodes(
                                str(ep_src),
                                trace_format=str(step.config.get("trace_format") or "auto"),
                                acl_scope=source_default_acl,
                                target_acl_scope=target_acl,
                                weight_eligible=bool(step.config.get("weight_eligible", False)),
                                require_weight_eligible=bool(
                                    step.config.get("require_weight_eligible", True)
                                ),
                                allow_public_without_flag=bool(
                                    step.config.get("allow_public_without_flag", True)
                                ),
                            )
                            if ep_list:
                                g_sz = max(1, mlx_cfg.group_size)
                                batches = [
                                    ep_list[i : i + g_sz] for i in range(0, len(ep_list), g_sz)
                                ]

                    use_local_env = not batches and env_spec.startswith("env:")
                    if not batches and not use_local_env:
                        raise ActuatorRefusal(
                            f"Step {step.id!r} (harness_adapter, engine=mlx) found no tokenized "
                            "rollout episodes and no built-in env:* environment. Supply "
                            "transform.environment: env:<name>, tokenized episodes JSONL via "
                            "config.episodes / inputs.traces (captured with `actuator proxy start "
                            "--inject-token-ids`), or pass mlx_episodes=... to run_pipeline_recipe.",
                            code="refused",
                        )

                    if batches and mlx_split_ref is not None:
                        _enforce_mlx_split_hygiene(step.id, batches, mlx_split_ref)

                    raw_max_steps = step.config.get("max_steps")
                    if raw_max_steps is None:
                        raw_max_steps = step.config.get("steps")
                    if raw_max_steps is None:
                        raw_max_steps = rec_budget.get("max_steps")
                    if raw_max_steps is None:
                        raw_max_steps = rec_budget.get("steps")

                    trainer = MLXHarnessGRPOTrainer.from_pretrained(
                        mlx_cfg,
                        local_files_only=bool(step.config.get("local_files_only", False)),
                        trust_remote_code=bool(step.config.get("trust_remote_code", False)),
                    )
                    step_metrics: list[dict[str, Any]] = []
                    if use_local_env:
                        from actuator.probes.envs import load_environment

                        local_env = load_environment(env_spec)
                        env_tasks = list(local_env.tasks())
                        if mlx_split_ref is not None:
                            tr_set = {
                                str(x)
                                for x in (getattr(mlx_split_ref, "train_ids", ()) or ())
                                if str(x).strip()
                            }
                            heldout_set = {
                                str(x)
                                for x in (
                                    *(getattr(mlx_split_ref, "dev_ids", ()) or ()),
                                    *(getattr(mlx_split_ref, "test_ids", ()) or ()),
                                )
                                if str(x).strip()
                            }
                            if tr_set:
                                env_tasks = [t for t in env_tasks if t.task_id in tr_set]
                            elif heldout_set:
                                env_tasks = [t for t in env_tasks if t.task_id not in heldout_set]
                        if not env_tasks:
                            raise ActuatorRefusal(
                                f"Step {step.id!r} (harness_adapter, engine=mlx): environment "
                                f"{env_spec!r} produced zero eligible training tasks.",
                                code="refused",
                            )
                        max_steps = max(
                            1,
                            int(raw_max_steps if raw_max_steps is not None else len(env_tasks)),
                        )
                        raw_max_comp = (
                            step.config.get("max_completion_tokens")
                            or step.config.get("max_output_tokens")
                            or rec_tf.get("max_completion_tokens")
                            or rec_ta.get("max_completion_tokens")
                            or min(256, max(16, mlx_cfg.max_seq_len // 4))
                        )
                        max_comp_tokens = max(1, int(raw_max_comp))
                        rollout_temp = float(
                            step.config.get("temperature", rec_ta.get("temperature", 0.7))
                        )
                        rollout_top_p = float(
                            step.config.get("top_p", rec_ta.get("top_p", 0.95))
                        )
                        for s_idx in range(max_steps):
                            if (run_dir / _STOP_SENTINEL).exists():
                                break
                            task = env_tasks[s_idx % len(env_tasks)]
                            step_eps = _collect_local_mlx_env_episodes(
                                trainer,
                                local_env,
                                task,
                                group_size=mlx_cfg.group_size,
                                max_completion_tokens=max_comp_tokens,
                                max_seq_len=mlx_cfg.max_seq_len,
                                chunk_size=mlx_cfg.logprob_chunk_size,
                                temperature=rollout_temp,
                                top_p=rollout_top_p,
                                reasoning_effort=mlx_cfg.reasoning_effort,
                                step_idx=s_idx,
                            )
                            if mlx_split_ref is not None and step_eps:
                                _enforce_mlx_split_hygiene(step.id, [step_eps], mlx_split_ref)
                            m = trainer.train_step(step_eps, out_dir=step_dir)
                            step_metrics.append(m.to_dict())
                    else:
                        max_steps = max(
                            1,
                            int(raw_max_steps if raw_max_steps is not None else len(batches)),
                        )
                        for b_idx in range(min(max_steps, len(batches))):
                            if (run_dir / _STOP_SENTINEL).exists():
                                break
                            m = trainer.train_step(batches[b_idx], out_dir=step_dir)
                            step_metrics.append(m.to_dict())

                    adapter_out = trainer.save_adapter(
                        step_dir / EXPORT_ADAPTER_DIR,
                        extra_metadata={
                            "acl_scope": shared_acl,
                            "engine": "mlx",
                        },
                    )
                    artifacts[(step.id, "adapter")] = adapter_out
                    latest_adapter_path = adapter_out
                    latest_model_artifact = (adapter_out, "adapter")
                    trained_reasoning_by_step[step.id] = reasoning_setting(mlx_cfg.reasoning_effort)
                    elapsed = time.perf_counter() - step_t0
                    _record_step_done(
                        step_idx,
                        StepExecutionResult(
                            step_id=step.id,
                            kind=step.kind,
                            status="ok",
                            artifact_kind="adapter",
                            artifact_path=adapter_out,
                            metrics={
                                "engine": "mlx",
                                "steps_completed": trainer.step_count,
                                "last_step": step_metrics[-1] if step_metrics else {},
                                "config": mlx_cfg.to_dict(),
                            },
                            elapsed_s=elapsed,
                        ),
                        step_dir,
                    )
                    stage_records.append(
                        StageRecord(
                            step.id,
                            "ok",
                            elapsed,
                            f"mlx harness RL ({trainer.step_count} step(s))",
                        )
                    )
                    continue

                split_ref = _resolve_input(step, "split", "qualified_split")
                if step.kind == "harness_adapter" and has_qualify_step and split_ref is None:
                    raise FlowError(
                        f"Step {step.id!r} (harness_adapter) must declare a qualified_split input "
                        "when a qualify step exists in the pipeline so weight training stays "
                        "strictly on train_ids and never trains on dev or test tasks."
                    )
                if isinstance(split_ref, Path) and split_ref.is_file():
                    split_ref = QualifiedTaskSplit.from_dict(
                        json.loads(split_ref.read_text(encoding="utf-8"))
                    )
                train_ids_for_step: tuple[str, ...] | None = None
                if split_ref is not None and hasattr(split_ref, "train_ids"):
                    train_ids_for_step = tuple(split_ref.train_ids)
                    if not train_ids_for_step:
                        from actuator.harness.contracts import empty_split_refusal

                        raise empty_split_refusal(
                            split_ref,
                            what=f"step {step.id!r} ({step.kind})",
                            missing="train_ids",
                        )

                patch_in = _resolve_input(step, "harness_patch", "harness_patch")
                patch_dir_for_step: Path | None = None
                if patch_in is not None:
                    if hasattr(patch_in, "patch_dir"):
                        cand_patch_dir = Path(patch_in.patch_dir)
                        if getattr(patch_in, "promoted", True) and cand_patch_dir.is_dir():
                            patch_dir_for_step = cand_patch_dir
                    elif isinstance(patch_in, Path) and patch_in.is_dir():
                        patch_dir_for_step = patch_in

                init_adapter_in = _resolve_artifact_path(step, "adapter", "adapter")
                compiled_recipe = _compile_pipeline_step_recipe(
                    loaded,
                    step,
                    parent_out=run_dir,
                    task_ids=train_ids_for_step,
                    harness_patch_dir=patch_dir_for_step,
                    init_adapter_path=str(init_adapter_in) if init_adapter_in is not None else None,
                    synthesized_tasks_dir=synthesized_tasks_dir,
                    acl_filtered_path=acl_filtered_path,
                    company_brain_dataset_path=company_brain_dataset_path,
                    company_brain_skill_cards_dir=company_brain_skill_cards_dir,
                    swarm_filtered_path=swarm_filtered_path,
                )
                if compiled_recipe.transform.kind == "grpo" and (
                    compiled_recipe.transform.harness or compiled_recipe.transform.harnesses
                ):
                    from actuator.harness.contracts import (
                        harness_training_reasoning_effort,
                        reasoning_setting,
                    )

                    trained_reasoning_by_step[step.id] = reasoning_setting(
                        harness_training_reasoning_effort(compiled_recipe)
                    )
                sub_res = _execute_training_step(
                    compiled_recipe,
                    step_dir,
                    step_executor=step_executor,
                    shared_vllm_url=managed_vllm_base,
                    gpus=gpus,
                    verbose=verbose,
                )
                if compiled_recipe.transform.kind == "cartridge":
                    art_kind: Any = "cartridge_bundle"
                elif compiled_recipe.lora is not None and compiled_recipe.export_mode == "adapter":
                    art_kind = "adapter"
                else:
                    art_kind = "merged"
                if sub_res.exit_code == EXIT_OK and sub_res.artifact_path is not None:
                    artifacts[(step.id, art_kind)] = sub_res.artifact_path
                    if art_kind == "adapter":
                        latest_adapter_path = sub_res.artifact_path
                        latest_model_artifact = (sub_res.artifact_path, "adapter")
                    elif art_kind == "merged":
                        latest_model_artifact = (sub_res.artifact_path, "merged")
                    elif art_kind == "cartridge_bundle":
                        artifacts[(step.id, "bundle")] = sub_res.artifact_path
                        latest_cartridge_path = sub_res.artifact_path
                elapsed = time.perf_counter() - step_t0
                step_failed = sub_res.exit_code != EXIT_OK
                sub_training = (
                    sub_res.receipt.get("training")
                    if isinstance(sub_res.receipt, Mapping)
                    else None
                )
                sub_steps_done = (
                    sub_training.get("steps_completed")
                    if isinstance(sub_training, Mapping)
                    else None
                )
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="failed" if step_failed else "ok",
                        artifact_kind=art_kind,
                        artifact_path=sub_res.artifact_path,
                        receipt_path=sub_res.receipt_path,
                        metrics={
                            "verdict": sub_res.verdict,
                            "exit_code": sub_res.exit_code,
                            **({"steps_completed": sub_steps_done} if sub_steps_done is not None else {}),
                        },
                        elapsed_s=elapsed,
                        error=(
                            f"Training step {step.id!r} exited with code {sub_res.exit_code}."
                            if step_failed
                            else None
                        ),
                    ),
                    step_dir,
                )
                stage_records.append(StageRecord(step.id, sub_res.verdict, elapsed, step.kind))
                if step_failed:
                    for rem_idx in range(step_idx + 1, len(enabled_steps)):
                        rem = enabled_steps[rem_idx]
                        rem_dir = run_dir / "steps" / rem.id
                        rem_dir.mkdir(parents=True, exist_ok=True)
                        _record_step_done(
                            rem_idx,
                            StepExecutionResult(
                                step_id=rem.id,
                                kind=rem.kind,
                                status="skipped",
                                error=f"Skipped because prior step {step.id!r} failed.",
                            ),
                            rem_dir,
                            emit_phase=False,
                        )
                        stage_records.append(
                            StageRecord(rem.id, "skipped", 0.0, f"skipped after {step.id} failed")
                        )
                    break
                continue

            if step.kind == "harness_refine":
                from actuator.harness.contracts import (
                    DEFAULT_EDITABLE_ALLOWLIST,
                    HarnessSurface,
                    QualifiedTaskSplit,
                )
                from actuator.harness.refine import (
                    DEFAULT_SKILL_MAX_TOKENS,
                    DEFAULT_SKILL_MIN_TOKENS,
                    RefineConfig,
                    refine_harness,
                )

                split_in = _resolve_input(step, "split", "qualified_split") or split_obj
                if isinstance(split_in, Path) and split_in.is_file():
                    split_in = QualifiedTaskSplit.from_dict(
                        json.loads(split_in.read_text(encoding="utf-8"))
                    )
                if split_in is None:
                    raise FlowError(f"Step {step.id!r} (harness_refine) requires a qualified_split input.")
                if not split_in.train_ids:
                    from actuator.harness.contracts import empty_split_refusal

                    raise empty_split_refusal(
                        split_in,
                        what=f"step {step.id!r} (harness_refine)",
                        missing="train_ids",
                    )
                if not split_in.dev_ids:
                    from actuator.harness.contracts import empty_split_refusal

                    raise empty_split_refusal(
                        split_in,
                        what=f"step {step.id!r} (harness_refine)",
                        missing="dev_ids",
                    )
                tdirs = _get_task_dirs(split_in.dataset)

                allowlisted = tuple(
                    step.config.get("editable_paths")
                    or step.config.get("allowlisted_paths")
                    or DEFAULT_EDITABLE_ALLOWLIST
                )
                if step.config.get("editable_root"):
                    editable_root = Path(str(step.config["editable_root"])).expanduser().resolve()
                else:
                    editable_root = _bootstrap_editable_surface(step_dir, allowlisted)

                if step.config.get("readonly_floor_paths"):
                    floor_paths = tuple(str(p) for p in step.config["readonly_floor_paths"])
                else:
                    floor_split = step_dir / "floor_split.json"
                    floor_split.write_text(
                        json.dumps(split_in.to_dict(), indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                    verifier_dirs = [
                        str((tdirs[tid] / "tests") if (tdirs[tid] / "tests").is_dir() else tdirs[tid])
                        for tid in (*split_in.train_ids, *split_in.dev_ids, *split_in.test_ids)
                        if tid in tdirs
                    ]
                    floor_paths = tuple(dict.fromkeys([str(floor_split), *verifier_dirs]))

                surface = HarnessSurface(
                    editable_root=editable_root,
                    allowlisted_paths=allowlisted,
                    readonly_floor_paths=floor_paths,
                )
                engine_raw = str(step.config.get("engine") or "gepa")
                engine: Any = "skillopt" if engine_raw == "skillopt" else "gepa"
                refl_cfg = _resolve_reflection_lm_config(
                    step.config,
                    reflection_model=reflection_model,
                    reflection_api_base=reflection_api_base,
                )
                raw_billions = step.config.get("model_param_billions")
                budget_key = (
                    "rollout_budget"
                    if step.config.get("rollout_budget") is not None
                    else "max_rollout_calls"
                )
                r_cfg = RefineConfig(
                    engine=engine,
                    model_param_billions=float(raw_billions) if raw_billions is not None else None,
                    enable_gepa_merge=step.config.get("enable_merge"),
                    max_rollout_calls=_cfg_pos_int(step.config, budget_key, 120),
                    max_reflection_calls=_cfg_pos_int(step.config, "max_reflection_calls", 20),
                    max_wall_seconds=_cfg_pos_float(step.config, "max_wall_seconds", 1800.0),
                    max_iterations=_cfg_pos_int(step.config, "max_iterations", 6),
                    k_dev_attempts=_cfg_pos_int(step.config, "k_dev_attempts", 3),
                    k_train_attempts=_cfg_pos_int(step.config, "k_train_attempts", 1),
                    baseline_noise_repeats=_cfg_pos_int(step.config, "baseline_noise_repeats", 2),
                    max_dev_tasks=_cfg_opt_pos_int(step.config, "max_dev_tasks"),
                    min_noise_floor=float(step.config.get("min_noise_floor", 0.0)),
                    skill_min_tokens=int(
                        step.config.get("skill_min_tokens", DEFAULT_SKILL_MIN_TOKENS)
                    ),
                    skill_max_tokens=int(
                        step.config.get("skill_token_budget", DEFAULT_SKILL_MAX_TOKENS)
                    ),
                    seed=loaded.run.seed,
                    reflection_lm=refl_cfg,
                    require_statistical_significance=bool(
                        step.config.get("require_statistical_significance", True)
                    ),
                    require_execution_evidence=bool(
                        step.config.get("require_execution_evidence", False)
                    ),
                    scheduler_mode=str(step.config.get("scheduler_mode") or "standard"),
                    fork_branches=int(step.config.get("fork_branches", 2)),
                    fork_checkpoints=tuple(
                        float(x) for x in (step.config.get("fork_checkpoints") or (0.33, 0.66))
                    ),
                    blocks=_parse_coopt_blocks_config(step.config.get("blocks")),
                )
                target = _harness_targets_for(
                    step, split_in.dataset, reasoning_effort=pipeline_effort
                )[0]
                runner = _runner_for(
                    step,
                    step_dir,
                    [tdirs[t] for t in (*split_in.train_ids, *split_in.dev_ids) if t in tdirs],
                )
                eff_url = _llm_url_for(step)
                model_name_val = str(loaded.model or target.model or "")
                if managed_vllm_base is not None:
                    _wake_vllm_server(managed_vllm_base, sleep_level=pipeline_sleep_level)
                raw_plugins = step.config.get("guard_plugins") or ()
                plugins_tuple = (
                    tuple(p.strip() for p in raw_plugins.split(",") if p.strip())
                    if isinstance(raw_plugins, str)
                    else tuple(str(p) for p in raw_plugins)
                )
                with _scoped_guard_proxy(
                    eff_url,
                    enabled=bool(step.config.get("guard")),
                    explicit_guard_url=guard_url,
                    live=live_guard_eligible,
                    plugins=plugins_tuple,
                ) as (active_guard_url, active_guard_server):
                    floor_guard = _build_floor_guard_for_step(
                        surface=surface,
                        task_dirs=tdirs,
                        split=split_in,
                        hygiene_runner=hygiene_runner,
                        rollout_runner=runner,
                        target=target,
                        llm_url=eff_url,
                        model_name=model_name_val,
                        guard_url=active_guard_url,
                        guard_server=active_guard_server,
                        seed=loaded.run.seed,
                    )
                    patch_art = refine_harness(
                        config=r_cfg,
                        surface=surface,
                        target=target,
                        split=split_in,
                        task_dirs=tdirs,
                        rollout_runner=runner,
                        semantic_floor=floor_guard,
                        out_dir=step_dir,
                        llm_url=eff_url,
                        model_name=model_name_val,
                        guard_url=active_guard_url,
                        proposer_fn=proposer_fn,
                        reflection_lm_fn=reflection_lm_fn,
                    )
                latest_harness_patch = patch_art
                artifacts[(step.id, "harness_patch")] = patch_art.patch_dir
                objects[(step.id, "harness_patch")] = patch_art
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="harness_patch",
                        artifact_path=patch_art.patch_dir,
                        metrics={
                            **patch_art.to_dict(),
                            "max_concurrent_containers": rollout_concurrency.get(step.id),
                            "reasoning_effort": pipeline_effort,
                        },
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "promoted" if patch_art.promoted else "unchanged",
                        elapsed,
                        patch_art.reason,
                    )
                )
                continue

            if step.kind == "coopt":
                from actuator.harness.contracts import (
                    DEFAULT_EDITABLE_ALLOWLIST,
                    QualifiedTaskSplit,
                )

                split_in = _resolve_input(step, "split", "qualified_split") or split_obj
                if isinstance(split_in, Path) and split_in.is_file():
                    split_in = QualifiedTaskSplit.from_dict(
                        json.loads(split_in.read_text(encoding="utf-8"))
                    )
                if split_in is None:
                    raise FlowError(f"Step {step.id!r} (coopt) requires a qualified_split input.")
                if not split_in.train_ids:
                    from actuator.harness.contracts import empty_split_refusal

                    raise empty_split_refusal(
                        split_in,
                        what=f"step {step.id!r} (coopt)",
                        missing="train_ids",
                    )
                if not split_in.dev_ids:
                    from actuator.harness.contracts import empty_split_refusal

                    raise empty_split_refusal(
                        split_in,
                        what=f"step {step.id!r} (coopt)",
                        missing="dev_ids",
                    )
                tdirs = _get_task_dirs(split_in.dataset)
                runner = _runner_for(step, step_dir, list(tdirs.values()))
                # Every co-opt rollout (harness legs, test arms) asks for the reasoning setting
                # its weight legs train at, so the patch, the adapter and the verdict share one.
                from actuator.harness.contracts import (
                    harness_training_reasoning_effort,
                    reasoning_setting,
                )

                coopt_synth_dir = synthesized_tasks_dir
                if coopt_synth_dir is None:
                    raw_split_ds = str(split_in.dataset or "").strip()
                    if raw_split_ds.startswith("local:"):
                        coopt_synth_dir = Path(raw_split_ds.removeprefix("local:").strip())
                    elif raw_split_ds.startswith("harbor:"):
                        cand = Path(raw_split_ds.removeprefix("harbor:").strip())
                        if cand.is_dir():
                            coopt_synth_dir = cand
                coopt_effort = (
                    harness_training_reasoning_effort(
                        _compile_pipeline_step_recipe(
                            loaded,
                            step,
                            parent_out=run_dir,
                            synthesized_tasks_dir=coopt_synth_dir,
                        )
                    )
                    if step.recipe
                    else None
                )
                trained_reasoning_by_step[step.id] = reasoning_setting(coopt_effort)
                target = _harness_targets_for(
                    step, split_in.dataset, reasoning_effort=coopt_effort
                )[0]
                effective_url = _llm_url_for(step)
                base_model_name = str(loaded.model or target.model or "base")

                allowlisted = tuple(
                    step.config.get("editable_paths")
                    or step.config.get("allowlisted_paths")
                    or DEFAULT_EDITABLE_ALLOWLIST
                )
                base_surface = (
                    Path(str(step.config["editable_root"])).expanduser().resolve()
                    if step.config.get("editable_root")
                    else _bootstrap_editable_surface(step_dir, allowlisted)
                )
                if step.config.get("readonly_floor_paths"):
                    floor_paths = tuple(str(p) for p in step.config["readonly_floor_paths"])
                else:
                    floor_split = step_dir / "floor_split.json"
                    floor_split.write_text(
                        json.dumps(split_in.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
                    )
                    verifier_dirs = [
                        str((tdirs[tid] / "tests") if (tdirs[tid] / "tests").is_dir() else tdirs[tid])
                        for tid in (*split_in.train_ids, *split_in.dev_ids, *split_in.test_ids)
                        if tid in tdirs
                    ]
                    floor_paths = tuple(dict.fromkeys([str(floor_split), *verifier_dirs]))
                if managed_vllm_base is not None:
                    _wake_vllm_server(managed_vllm_base, sleep_level=pipeline_sleep_level)
                raw_plugins = step.config.get("guard_plugins") or ()
                plugins_tuple = (
                    tuple(p.strip() for p in raw_plugins.split(",") if p.strip())
                    if isinstance(raw_plugins, str)
                    else tuple(str(p) for p in raw_plugins)
                )
                with _scoped_guard_proxy(
                    effective_url,
                    enabled=bool(step.config.get("guard")),
                    explicit_guard_url=guard_url,
                    live=live_guard_eligible,
                    plugins=plugins_tuple,
                ) as (active_guard_url, active_guard_server):
                    coopt_report, captured_arm_rollouts, k_test = _execute_coopt_step(
                        loaded=loaded,
                        step=step,
                        step_dir=step_dir,
                        split_in=split_in,
                        tdirs=tdirs,
                        runner=runner,
                        target=target,
                        effective_url=effective_url,
                        base_model_name=base_model_name,
                        allowlisted=allowlisted,
                        base_surface=base_surface,
                        floor_paths=floor_paths,
                        hygiene_runner=hygiene_runner,
                        guard_url=active_guard_url,
                        guard_server=active_guard_server,
                        proposer_fn=proposer_fn,
                        reflection_lm_fn=reflection_lm_fn,
                        reflection_model=reflection_model,
                        reflection_api_base=reflection_api_base,
                        step_executor=step_executor,
                        shared_vllm_url=managed_vllm_base,
                        register_live_loras=register_live_loras,
                        gpus=gpus,
                        verbose=verbose,
                    )
                latest_coopt_report = coopt_report
                coopt_test_rollouts = captured_arm_rollouts
                coopt_test_k = k_test
                coopt_test_effort = coopt_effort
                test_reads = max(test_reads, int(coopt_report.test_reads))
                if coopt_report.adapter_path is not None:
                    latest_adapter_path = coopt_report.adapter_path
                    latest_model_artifact = (coopt_report.adapter_path, "adapter")
                    artifacts[(step.id, "adapter")] = coopt_report.adapter_path
                if coopt_report.harness_patch is not None:
                    latest_harness_patch = coopt_report.harness_patch
                    artifacts[(step.id, "harness_patch")] = coopt_report.harness_patch.patch_dir
                    objects[(step.id, "harness_patch")] = coopt_report.harness_patch
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="bundle"
                        if (coopt_report.adapter_path and coopt_report.harness_patch)
                        else "adapter",
                        artifact_path=step_dir / "coopt_report.json",
                        metrics={
                            **coopt_report.attribution.to_dict(),
                            "max_concurrent_containers": rollout_concurrency.get(step.id),
                        },
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"{coopt_report.cycles_completed} cycle(s), {coopt_report.stopped_reason}",
                    )
                )
                continue

            if step.kind == "soft_prompt_compose":
                from actuator.compress.soft_prompt import (
                    DEFAULT_MIN_REMAINING_CONTEXT,
                    compose_soft_prompts,
                )
                from actuator.recipes.stages import parse_step_input_ref

                preceding_step_ids = {s.id for s in enabled_steps[:step_idx]}
                in_bundles: list[Path] = []
                for key, ref in step.inputs.items():
                    parsed_ref = parse_step_input_ref(ref, known_step_ids=preceding_step_ids)
                    if parsed_ref is None:
                        raise FlowError(
                            f"Step {step.id!r} (soft_prompt_compose) has invalid input {key!r}: {ref!r}."
                        )
                    if parsed_ref[0] == "step":
                        _, from_id, ref_art = parsed_ref
                        norm_art = ref_art.lower().replace("-", "_") if ref_art else ""
                        if norm_art and norm_art not in ("cartridge_bundle", "bundle"):
                            raise FlowError(
                                f"Step {step.id!r} (soft_prompt_compose) input {key!r} requests "
                                f"artifact {ref_art!r} from step {from_id!r}, expected 'cartridge_bundle'."
                            )
                        resolved = (
                            (artifacts.get((from_id, ref_art)) if ref_art else None)
                            or artifacts.get((from_id, "cartridge_bundle"))
                            or artifacts.get((from_id, "bundle"))
                        )
                        if resolved is None:
                            raise FlowError(
                                f"Step {step.id!r} (soft_prompt_compose) input {key!r} references "
                                f"unresolved or non-cartridge step {from_id!r} "
                                f"(artifact={ref_art or 'cartridge_bundle'!r})."
                            )
                        in_bundles.append(Path(resolved))
                    else:
                        in_bundles.append(Path(parsed_ref[1]))
                raw_cfg_bundles = step.config.get("bundles")
                if raw_cfg_bundles is not None:
                    if isinstance(raw_cfg_bundles, (str, bytes)) or not isinstance(
                        raw_cfg_bundles, Sequence
                    ):
                        raise FlowError(
                            f"Step {step.id!r} (soft_prompt_compose) config.bundles must be a list of paths."
                        )
                    for p in raw_cfg_bundles:
                        in_bundles.append(Path(str(p)).expanduser())
                if len(in_bundles) < 2:
                    raise FlowError(
                        f"Step {step.id!r} (soft_prompt_compose) requires at least 2 input "
                        f"cartridge bundles, got {len(in_bundles)}."
                    )
                out_bundle = step_dir / "cartridge_bundle"
                summary = compose_soft_prompts(
                    in_bundles,
                    out_dir=out_bundle,
                    max_model_len=step.config.get("max_model_len"),
                    min_remaining_context=int(
                        step.config.get("min_remaining_context", DEFAULT_MIN_REMAINING_CONTEXT)
                    ),
                    expected_base_model=step.config.get("expected_base_model"),
                    expected_base_model_fingerprint=step.config.get(
                        "expected_base_model_fingerprint"
                    ),
                    model_config=step.config.get("model_config"),
                )
                artifacts[(step.id, "cartridge_bundle")] = out_bundle
                artifacts[(step.id, "bundle")] = out_bundle
                latest_cartridge_path = out_bundle
                objects[(step.id, "soft_prompt_compose")] = summary
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="cartridge_bundle",
                        artifact_path=out_bundle,
                        metrics=summary,
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "ok",
                        elapsed,
                        f"composed {len(in_bundles)} soft prompts ({summary['num_prefix_tokens']} tokens)",
                    )
                )
                continue

            if step.kind in ("lora_soup", "super_adapter"):
                from actuator.doors.adapters import compose_lora_soup, compose_super_adapter
                from actuator.harness.contracts import QualifiedTaskSplit, RolloutRequest

                in_adapters: list[Path] = []
                for key, ref in step.inputs.items():
                    if isinstance(ref, StageArtifactRef) and ref.artifact == "adapter":
                        resolved = artifacts.get((ref.from_step, "adapter"))
                        if resolved is not None:
                            in_adapters.append(Path(resolved))
                    elif isinstance(ref, str) and key not in ("split", "qualified_split"):
                        in_adapters.append(Path(ref).expanduser())
                    elif key.startswith("adapter"):
                        resolved = _resolve_artifact_path(step, key)
                        if resolved is not None:
                            in_adapters.append(resolved)
                if not in_adapters and step.config.get("adapters"):
                    in_adapters = [Path(str(p)).expanduser() for p in step.config["adapters"]]
                if len(in_adapters) < 2:
                    raise FlowError(
                        f"Step {step.id!r} ({step.kind}) requires at least 2 input adapters, got {len(in_adapters)}."
                    )

                out_adapter = step_dir / "adapter"
                tune_on_dev = bool(step.config.get("tune_weights_on_dev") is True)
                tuned_dev_scores: dict[str, float] = {}
                tuned_dev_compared: int | None = None
                chosen_weight: float | None = None
                chosen_weights_seq: list[float] | None = None

                if tune_on_dev:
                    tune_split = _resolve_input(step, "split", "qualified_split") or split_obj
                    if isinstance(tune_split, Path) and tune_split.is_file():
                        tune_split = QualifiedTaskSplit.from_dict(
                            json.loads(tune_split.read_text(encoding="utf-8"))
                        )
                    if tune_split is None or not tune_split.dev_ids:
                        raise FlowError(
                            f"Step {step.id!r} ({step.kind}) has tune_weights_on_dev=true, "
                            "which requires a qualified_split with non-empty dev_ids."
                        )
                    tdirs = _get_task_dirs(tune_split.dataset)
                    dev_runner = _runner_for(
                        step, step_dir, [tdirs[t] for t in tune_split.dev_ids if t in tdirs]
                    )
                    from actuator.harness.contracts import reasoning_effort_for

                    # Tune on dev at the setting the input adapters were trained at (none when
                    # they differ or were not recorded: the server's default).
                    dev_targets = _harness_targets_for(
                        step,
                        tune_split.dataset,
                        reasoning_effort=reasoning_effort_for(_adapter_inputs_reasoning(step)),
                    )
                    dev_url = _llm_url_for(step)
                    dev_k = int(step.config.get("dev_k_attempts", 1))
                    n_ad = len(in_adapters)
                    if managed_vllm_base is not None:
                        _wake_vllm_server(managed_vllm_base, sleep_level=pipeline_sleep_level)
                    # Bound now (not looked up later), one scorer per candidate mix.
                    score_mix = functools.partial(
                        _score_adapter_mix,
                        llm_url=dev_url,
                        targets=dev_targets,
                        task_dirs=tdirs,
                        dev_ids=tuple(tune_split.dev_ids),
                        k=dev_k,
                        runner=dev_runner,
                        base_seed=loaded.run.seed,
                        register_live=register_live_loras,
                        outcomes=[],
                    )

                    if step.kind == "super_adapter":
                        default_w = float(step.config.get("weight", 0.5))
                        candidates_w = list(dict.fromkeys([default_w, 0.25, 0.5, 0.75]))
                        per_cand: list[dict[str, float]] = []
                        for c_idx, cand_w in enumerate(candidates_w):
                            cand_dir = step_dir / f"_tune_cand_{c_idx}"
                            compose_super_adapter(
                                in_adapters,
                                weight=cand_w,
                                out_dir=cand_dir,
                                target_acl_scope=loaded.effective_acl_scope(step),
                                max_lora_rank=step.config.get("max_lora_rank"),
                                allow_rslora_rescale=bool(step.config.get("allow_rslora_rescale", False)),
                            )
                            try:
                                per_cand.append(score_mix(cand_dir, c_idx, "tune-s"))
                            finally:
                                shutil.rmtree(cand_dir, ignore_errors=True)
                        best_idx, means, n_compared = _best_adapter_mix(per_cand)
                        for cand_w, mean_sc in zip(candidates_w, means, strict=True):
                            tuned_dev_scores[f"w={cand_w:.2f}"] = round(mean_sc, 4)
                        chosen_weight = candidates_w[best_idx]
                        tuned_dev_compared = n_compared
                    else:
                        uniform_w = [1.0 / n_ad] * n_ad
                        if n_ad == 2:
                            cand_grid = [[0.5, 0.5], [0.25, 0.75], [0.75, 0.25]]
                        else:
                            cand_grid = [uniform_w]
                            for boost_i in range(n_ad):
                                rest = 0.5 / (n_ad - 1)
                                cand_grid.append(
                                    [0.5 if j == boost_i else rest for j in range(n_ad)]
                                )
                        method_raw = str(step.config.get("method") or "cat")
                        method_tune: Any = "svd" if method_raw == "svd" else "cat"
                        per_cand = []
                        for c_idx, cand_ws in enumerate(cand_grid):
                            cand_dir = step_dir / f"_tune_cand_{c_idx}"
                            compose_lora_soup(
                                in_adapters,
                                weights=cand_ws,
                                out_dir=cand_dir,
                                method=method_tune,
                                svd_rank=step.config.get("svd_rank"),
                                target_acl_scope=loaded.effective_acl_scope(step),
                                max_lora_rank=step.config.get("max_lora_rank"),
                                allow_rslora_rescale=bool(step.config.get("allow_rslora_rescale", False)),
                            )
                            try:
                                per_cand.append(score_mix(cand_dir, c_idx, "tune-l"))
                            finally:
                                shutil.rmtree(cand_dir, ignore_errors=True)
                        best_idx, means, n_compared = _best_adapter_mix(per_cand)
                        for cand_ws, mean_sc in zip(cand_grid, means, strict=True):
                            tuned_dev_scores[",".join(f"{w:.2f}" for w in cand_ws)] = round(mean_sc, 4)
                        chosen_weights_seq = cand_grid[best_idx]
                        tuned_dev_compared = n_compared

                if step.kind == "super_adapter":
                    final_weight = (
                        chosen_weight
                        if chosen_weight is not None
                        else float(step.config.get("weight", 0.5))
                    )
                    manifest = compose_super_adapter(
                        in_adapters,
                        weight=final_weight,
                        out_dir=out_adapter,
                        target_acl_scope=loaded.effective_acl_scope(step),
                        max_lora_rank=step.config.get("max_lora_rank"),
                        allow_rslora_rescale=bool(step.config.get("allow_rslora_rescale", False)),
                    )
                else:
                    if chosen_weights_seq is not None:
                        weights_seq = chosen_weights_seq
                    else:
                        raw_weights = step.config.get("weights")
                        weights_seq = (
                            [float(w) for w in raw_weights]
                            if isinstance(raw_weights, Sequence)
                            and not isinstance(raw_weights, (str, bytes))
                            else [1.0 / len(in_adapters)] * len(in_adapters)
                        )
                    method_raw = str(step.config.get("method") or "cat")
                    method: Any = "svd" if method_raw == "svd" else "cat"
                    manifest = compose_lora_soup(
                        in_adapters,
                        weights=weights_seq,
                        out_dir=out_adapter,
                        method=method,
                        svd_rank=step.config.get("svd_rank"),
                        target_acl_scope=loaded.effective_acl_scope(step),
                        max_lora_rank=step.config.get("max_lora_rank"),
                        allow_rslora_rescale=bool(step.config.get("allow_rslora_rescale", False)),
                    )
                latest_adapter_path = out_adapter
                latest_model_artifact = (out_adapter, "adapter")
                artifacts[(step.id, "adapter")] = out_adapter
                objects[(step.id, "composition_manifest")] = manifest
                composed_reasoning = _adapter_inputs_reasoning(step)
                if composed_reasoning is not None:
                    trained_reasoning_by_step[step.id] = composed_reasoning
                elapsed = time.perf_counter() - step_t0
                comp_metrics: dict[str, Any] = {
                    "effective_rank": manifest["effective_rank"],
                    "max_abs_cosine": manifest["max_abs_cosine"],
                    "warnings": manifest["warnings"],
                }
                if tuned_dev_scores:
                    comp_metrics["tuned_dev_scores"] = tuned_dev_scores
                    comp_metrics["tuned_dev_tasks_compared"] = tuned_dev_compared
                    comp_metrics["max_concurrent_containers"] = rollout_concurrency.get(step.id)
                    if chosen_weight is not None:
                        comp_metrics["tuned_weight"] = chosen_weight
                    if chosen_weights_seq is not None:
                        comp_metrics["tuned_weights"] = chosen_weights_seq
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="adapter",
                        artifact_path=out_adapter,
                        metrics=comp_metrics,
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(step.id, "ok", elapsed, f"rank={manifest['effective_rank']}")
                )
                continue

            if step.kind == "eval_swarm":
                from actuator.eval.swarm_eval import run_swarm_eval
                from actuator.harness.swarm_board import load_swarm_tasks as _load_swarm_tasks

                tasks_spec = _resolve_step_dataset_spec(
                    step.config.get("tasks")
                    or step.config.get("dataset")
                    or step.config.get("source")
                )
                if not tasks_spec:
                    raise FlowError(
                        f"Step {step.id!r} (eval_swarm) requires config.tasks (or config.dataset)."
                    )
                # Resolve explicit merged model artifact BEFORE falling back to latest_adapter_path.
                merged_in = _resolve_artifact_path(step, "model", "merged")
                if (
                    merged_in is None
                    and latest_model_artifact is not None
                    and latest_model_artifact[1] == "merged"
                ):
                    merged_in = latest_model_artifact[0]

                adapter_in = _resolve_artifact_path(step, "adapter", "adapter")
                if adapter_in is None:
                    raw_adapter = step.config.get("adapter_path") or step.config.get("adapter")
                    if raw_adapter:
                        adapter_in = Path(str(raw_adapter)).expanduser()
                    elif merged_in is None and latest_adapter_path is not None:
                        adapter_in = latest_adapter_path

                base_model_ref = str(
                    step.config.get("against")
                    or step.config.get("base_model")
                    or loaded.model
                    or ""
                ).strip() or None
                if merged_in is not None and adapter_in is None:
                    eval_model_ref = str(merged_in)
                else:
                    eval_model_ref = str(
                        step.config.get("model") or loaded.model or base_model_ref or ""
                    ).strip()
                if not eval_model_ref:
                    raise FlowError(
                        f"Step {step.id!r} (eval_swarm) requires a model (pipeline model, config.model, or upstream artifact)."
                    )
                raw_base_adapter = step.config.get("base_adapter_path") or step.config.get("base_adapter")
                out_dir_step = (
                    Path(str(step.config["out_dir"])).expanduser()
                    if step.config.get("out_dir")
                    else step_dir
                )
                k_agents = int(step.config.get("k_agents") or step.config.get("agents") or 4)
                max_rounds = int(step.config.get("max_rounds") or step.config.get("rounds") or 3)
                max_tasks = (
                    int(step.config["max_tasks"])
                    if step.config.get("max_tasks") is not None
                    else None
                )
                step_split = (
                    str(step.config["split"]).strip().lower()
                    if step.config.get("split") is not None
                    and str(step.config.get("split")).strip()
                    else None
                )
                step_eval_fraction = float(step.config.get("eval_fraction", 0.3))
                step_train_tasks = (
                    int(step.config["train_tasks"])
                    if step.config.get("train_tasks") is not None
                    else None
                )
                step_eval_tasks = (
                    int(step.config["eval_tasks"])
                    if step.config.get("eval_tasks") is not None
                    else None
                )
                include_solo = bool(step.config.get("include_solo", True))
                max_new_tokens = int(step.config.get("max_new_tokens", 1024))
                temperature = float(step.config.get("temperature", 0.7))
                step_seed = int(step.config.get("seed", loaded.run.seed))
                step_strict_gate = bool(step.config.get("strict_gate", strict_gate))

                # Fail loudly before spending compute if eval task_ids overlap prior swarm_rollout task_ids.
                if swarm_rollout_task_ids:
                    planned_eval_tasks, _ = _load_swarm_tasks(
                        tasks_spec,
                        max_tasks=max_tasks,
                        seed=step_seed,
                        split=step_split,
                        eval_fraction=step_eval_fraction,
                        train_tasks=step_train_tasks,
                        eval_tasks=step_eval_tasks,
                    )
                    planned_eval_ids = {str(t["task_id"]) for t in planned_eval_tasks}
                    overlap_ids = sorted(swarm_rollout_task_ids & planned_eval_ids)
                    if overlap_ids:
                        raise FlowError(
                            f"Step {step.id!r} (eval_swarm) refuses train-on-test leakage: "
                            f"{len(overlap_ids)} eval task_id(s) overlap earlier swarm_rollout "
                            f"task_ids ({overlap_ids[:5]}). Use disjoint split: train / split: eval "
                            "or a separate held-out .jsonl file."
                        )

                explicit_eval_llm_url = (
                    str(step.config["llm_url"]).strip() if step.config.get("llm_url") else None
                )
                if adapter_in is not None and explicit_eval_llm_url:
                    raise FlowError(
                        f"Step {step.id!r} (eval_swarm) sets both adapter_path ({adapter_in}) "
                        f"and llm_url ({explicit_eval_llm_url}); an external HTTP server cannot "
                        "load a local LoRA adapter."
                    )
                # Never route a local trained adapter or merged checkpoint through managed_vllm_base.
                candidate_llm_url = (
                    explicit_eval_llm_url
                    if explicit_eval_llm_url
                    else (None if (adapter_in is not None or merged_in is not None) else managed_vllm_base)
                )
                base_llm_url_val = (
                    str(step.config["base_llm_url"]).strip()
                    if step.config.get("base_llm_url")
                    else None
                )

                eval_res = run_swarm_eval(
                    eval_model_ref,
                    tasks_spec,
                    out_dir_step,
                    against=base_model_ref,
                    adapter_path=str(adapter_in) if adapter_in is not None else None,
                    base_adapter_path=str(Path(str(raw_base_adapter)).expanduser())
                    if raw_base_adapter
                    else None,
                    llm_url=candidate_llm_url,
                    base_llm_url=base_llm_url_val,
                    k_agents=k_agents,
                    max_rounds=max_rounds,
                    max_tasks=max_tasks,
                    split=step_split,
                    eval_fraction=step_eval_fraction,
                    train_tasks=step_train_tasks,
                    eval_tasks=step_eval_tasks,
                    include_solo=include_solo,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    seed=step_seed,
                    strict_gate=step_strict_gate,
                )
                trained_m = (
                    eval_res.get("trained") if isinstance(eval_res.get("trained"), Mapping) else {}
                )
                if swarm_rollout_task_ids and isinstance(trained_m.get("per_task"), list):
                    eval_actual_ids = {
                        str(pt.get("task_id"))
                        for pt in trained_m["per_task"]
                        if isinstance(pt, Mapping) and str(pt.get("task_id") or "").strip()
                    }
                    overlap_actual = sorted(swarm_rollout_task_ids & eval_actual_ids)
                    if overlap_actual:
                        raise FlowError(
                            f"Step {step.id!r} (eval_swarm) detected train-on-test leakage: "
                            f"{len(overlap_actual)} evaluated task_id(s) overlap earlier "
                            f"swarm_rollout task_ids ({overlap_actual[:5]})."
                        )

                verdict_path = Path(
                    str(eval_res.get("verdict_path") or (out_dir_step / "swarm_verdict.json"))
                )
                receipt_path_step = Path(
                    str(eval_res.get("receipt_path") or (out_dir_step / "receipt.json"))
                )
                artifacts[(step.id, "verdict")] = verdict_path
                objects[(step.id, "verdict")] = eval_res
                latest_swarm_verdict = eval_res
                verdict_str = str(eval_res.get("verdict") or "measured")
                silence_regressed = bool(eval_res.get("silence_regressed", False))
                elapsed = time.perf_counter() - step_t0
                blocked = step_strict_gate and (
                    silence_regressed or verdict_str.lower() in ("regressed", "blocked", "failed")
                )
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="failed" if blocked else "ok",
                        artifact_kind="verdict",
                        artifact_path=verdict_path,
                        receipt_path=receipt_path_step if receipt_path_step.is_file() else verdict_path,
                        metrics={
                            "verdict": verdict_str,
                            "silence_regressed": silence_regressed,
                            "team_accuracy": trained_m.get("team_accuracy"),
                            "solo_accuracy": trained_m.get("solo_accuracy"),
                            "silent_agent_rate": trained_m.get("silent_agent_rate"),
                            "anchoring_rate": trained_m.get("anchoring_rate"),
                        },
                        elapsed_s=elapsed,
                        error=str(eval_res.get("reason") or "swarm eval failed strict gate")
                        if blocked
                        else None,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "failed" if blocked else "ok",
                        elapsed,
                        f"verdict={verdict_str} silence_regressed={silence_regressed}",
                    )
                )
                if blocked:
                    for rem_idx in range(step_idx + 1, len(enabled_steps)):
                        rem = enabled_steps[rem_idx]
                        rem_dir = run_dir / "steps" / rem.id
                        rem_dir.mkdir(parents=True, exist_ok=True)
                        _record_step_done(
                            rem_idx,
                            StepExecutionResult(
                                step_id=rem.id,
                                kind=rem.kind,
                                status="skipped",
                                error=f"Skipped because prior step {step.id!r} failed strict swarm gate.",
                            ),
                            rem_dir,
                        )
                        stage_records.append(
                            StageRecord(
                                rem.id,
                                "skipped",
                                0.0,
                                f"skipped after {step.id} blocked",
                            )
                        )
                    break
                continue

            if step.kind == "eval_harness":
                from actuator.eval.harness_verdict import evaluate_harness_verdict
                from actuator.eval.stats import ALPHA as _EVAL_ALPHA
                from actuator.harness.contracts import QualifiedTaskSplit, RolloutRequest
                from actuator.harness.coopt import ARM_BASELINE, ARM_CO_OPTIMIZED

                split_in = _resolve_input(step, "split", "qualified_split") or split_obj
                if isinstance(split_in, Path) and split_in.is_file():
                    split_in = QualifiedTaskSplit.from_dict(
                        json.loads(split_in.read_text(encoding="utf-8"))
                    )
                if split_in is None:
                    raise FlowError(f"Step {step.id!r} (eval_harness) requires a qualified_split input.")

                k_attempts = int(step.config.get("k_attempts", 3))
                eval_alpha = float(step.config.get("alpha", _EVAL_ALPHA))
                raw_effort = step.config.get("effort_frontier", "off")
                effort_mode = (
                    ("on" if raw_effort else "off")
                    if isinstance(raw_effort, bool)
                    else str(raw_effort or "off").strip().lower()
                )
                if effort_mode not in ("off", "on"):
                    raise FlowError(
                        f"Step {step.id!r} (eval_harness) has invalid effort_frontier={raw_effort!r}; "
                        "expected 'off' or 'on'."
                    )
                from actuator.harness.contracts import (
                    reasoning_control,
                    reasoning_effort_for,
                    reasoning_setting,
                )

                # Both arms are judged at the reasoning setting the candidate adapter was trained
                # at, unless the step names one; the verdict warns when the two differ.
                cand_trained = _adapter_inputs_reasoning(step)
                eval_effort = (
                    reasoning_control(step.config.get("reasoning_effort"))
                    if "reasoning_effort" in step.config
                    else reasoning_effort_for(cand_trained)
                )
                eval_reasoning = reasoning_setting(eval_effort)
                targets = _harness_targets_for(
                    step, split_in.dataset, reasoning_effort=eval_effort
                )
                reuse_coopt = (
                    len(targets) == 1
                    and effort_mode == "off"
                    and coopt_test_rollouts is not None
                    and coopt_test_k == k_attempts
                    and coopt_test_effort == eval_effort
                    and ARM_BASELINE in coopt_test_rollouts
                    and ARM_CO_OPTIMIZED in coopt_test_rollouts
                    and any(
                        isinstance(ref, StageArtifactRef)
                        and any(s.id == ref.from_step and s.kind == "coopt" for s in loaded.steps)
                        for ref in step.inputs.values()
                    )
                )
                per_harness_verdicts: dict[str, Any] = {}
                if reuse_coopt:
                    assert coopt_test_rollouts is not None
                    base_rollouts = coopt_test_rollouts[ARM_BASELINE]
                    cand_rollouts = coopt_test_rollouts[ARM_CO_OPTIMIZED]
                    verdict_test_reads = max(1, test_reads)
                    verdict = evaluate_harness_verdict(
                        base_rollouts,
                        cand_rollouts,
                        k_attempts=k_attempts,
                        expected_n=len(split_in.test_ids),
                        split_digests=split_in.split_digests,
                        test_reads=verdict_test_reads,
                        alpha=eval_alpha,
                        trained_reasoning=cand_trained,
                        evaluated_reasoning=eval_reasoning,
                    )
                else:
                    if managed_vllm_base is not None:
                        _wake_vllm_server(managed_vllm_base, sleep_level=pipeline_sleep_level)
                    tdirs = _get_task_dirs(split_in.dataset)
                    runner = _runner_for(
                        step, step_dir, [tdirs[t] for t in split_in.test_ids if t in tdirs]
                    )
                    effective_url = _llm_url_for(step)
                    base_model_name = str(loaded.model or targets[0].model or "base")

                    adapter_declared = "adapter" in step.inputs or any(
                        isinstance(r, StageArtifactRef) and r.artifact == "adapter"
                        for r in step.inputs.values()
                    )
                    adapter_in = _resolve_artifact_path(step, "adapter", "adapter")
                    if adapter_declared and adapter_in is None:
                        raise FlowError(
                            f"Step {step.id!r} (eval_harness) declared an adapter input that resolved to None."
                        )
                    cand_model_ref = str(adapter_in) if adapter_in is not None else base_model_name
                    patch_in = _resolve_input(step, "harness_patch", "harness_patch")
                    patch_dir: Path | None = None
                    if patch_in is not None:
                        if hasattr(patch_in, "patch_dir") and getattr(patch_in, "promoted", True):
                            patch_dir = Path(patch_in.patch_dir)
                        elif isinstance(patch_in, Path) and patch_in.is_dir():
                            patch_dir = patch_in

                    raw_plugins = step.config.get("guard_plugins") or ()
                    plugins_tuple = (
                        tuple(p.strip() for p in raw_plugins.split(",") if p.strip())
                        if isinstance(raw_plugins, str)
                        else tuple(str(p) for p in raw_plugins)
                    )
                    pooled_base: list[Any] = []
                    pooled_cand: list[Any] = []
                    effort_arms: dict[str, list[Any]] | None = {} if effort_mode == "on" else None
                    with (
                        _scoped_guard_proxy(
                            effective_url,
                            enabled=bool(step.config.get("guard")),
                            explicit_guard_url=guard_url,
                            live=live_guard_eligible,
                            plugins=plugins_tuple,
                        ) as (active_guard_url, _guard_srv),
                        _registered_model_name(
                            effective_url,
                            cand_model_ref,
                            register_live=register_live_loras,
                            prefix="eval-cand",
                        ) as served_cand_model,
                    ):
                        for h_idx, h_target in enumerate(targets):
                            base_reqs: list[RolloutRequest] = []
                            cand_reqs: list[RolloutRequest] = []
                            for t_idx, tid in enumerate(split_in.test_ids):
                                for att in range(k_attempts):
                                    seed_val = (
                                        loaded.run.seed + 50021 + h_idx * 10007 + t_idx * 101 + att
                                    )
                                    base_reqs.append(
                                        RolloutRequest(
                                            task_id=tid,
                                            task_dir=tdirs[tid],
                                            harness=h_target,
                                            llm_url=effective_url,
                                            model_name=base_model_name,
                                            group_id=f"eval_base:{h_target.name}:{tid}",
                                            attempt_idx=att,
                                            harness_patch_dir=None,
                                            guard_url=active_guard_url,
                                            seed=seed_val,
                                            capture_tokens=False,
                                        )
                                    )
                                    cand_reqs.append(
                                        RolloutRequest(
                                            task_id=tid,
                                            task_dir=tdirs[tid],
                                            harness=h_target,
                                            llm_url=effective_url,
                                            model_name=served_cand_model,
                                            group_id=f"eval_cand:{h_target.name}:{tid}",
                                            attempt_idx=att,
                                            harness_patch_dir=patch_dir,
                                            guard_url=active_guard_url,
                                            seed=seed_val,
                                            capture_tokens=False,
                                        )
                                    )
                            h_base = list(runner.run_rollouts(base_reqs))
                            h_cand = list(runner.run_rollouts(cand_reqs))
                            if effort_arms is not None:
                                for eff_idx, effort in enumerate(("low", "medium", "high")):
                                    eff_target = replace(h_target, reasoning_effort=effort)
                                    eff_base_reqs: list[RolloutRequest] = []
                                    eff_cand_reqs: list[RolloutRequest] = []
                                    for t_idx, tid in enumerate(split_in.test_ids):
                                        for att in range(k_attempts):
                                            s_val = (
                                                loaded.run.seed
                                                + 70001
                                                + eff_idx * 1009
                                                + h_idx * 10007
                                                + t_idx * 101
                                                + att
                                            )
                                            eff_base_reqs.append(
                                                RolloutRequest(
                                                    task_id=tid,
                                                    task_dir=tdirs[tid],
                                                    harness=eff_target,
                                                    llm_url=effective_url,
                                                    model_name=base_model_name,
                                                    group_id=f"eval_base_{effort}:{h_target.name}:{tid}",
                                                    attempt_idx=att,
                                                    harness_patch_dir=None,
                                                    guard_url=active_guard_url,
                                                    seed=s_val,
                                                    capture_tokens=False,
                                                )
                                            )
                                            eff_cand_reqs.append(
                                                RolloutRequest(
                                                    task_id=tid,
                                                    task_dir=tdirs[tid],
                                                    harness=eff_target,
                                                    llm_url=effective_url,
                                                    model_name=served_cand_model,
                                                    group_id=f"eval_cand_{effort}:{h_target.name}:{tid}",
                                                    attempt_idx=att,
                                                    harness_patch_dir=patch_dir,
                                                    guard_url=active_guard_url,
                                                    seed=s_val,
                                                    capture_tokens=False,
                                                )
                                            )
                                    eff_b_out = list(runner.run_rollouts(eff_base_reqs))
                                    eff_c_out = list(runner.run_rollouts(eff_cand_reqs))
                                    if len(targets) > 1:
                                        eff_b_out = [
                                            replace(r, task_id=f"{h_target.name}::{r.task_id}")
                                            for r in eff_b_out
                                        ]
                                        eff_c_out = [
                                            replace(r, task_id=f"{h_target.name}::{r.task_id}")
                                            for r in eff_c_out
                                        ]
                                    effort_arms.setdefault(f"base_{effort}", []).extend(eff_b_out)
                                    effort_arms.setdefault(f"candidate_{effort}", []).extend(eff_c_out)
                            if len(targets) == 1:
                                pooled_base = h_base
                                pooled_cand = h_cand
                            else:
                                per_harness_verdicts[h_target.name] = evaluate_harness_verdict(
                                    h_base,
                                    h_cand,
                                    k_attempts=k_attempts,
                                    expected_n=len(split_in.test_ids),
                                    split_digests=split_in.split_digests,
                                    test_reads=test_reads + 1,
                                    alpha=eval_alpha,
                                    trained_reasoning=cand_trained,
                                    evaluated_reasoning=eval_reasoning,
                                )
                                pooled_base.extend(
                                    replace(r, task_id=f"{h_target.name}::{r.task_id}")
                                    for r in h_base
                                )
                                pooled_cand.extend(
                                    replace(r, task_id=f"{h_target.name}::{r.task_id}")
                                    for r in h_cand
                                )
                    test_reads += 1
                    verdict_test_reads = test_reads
                    verdict = evaluate_harness_verdict(
                        pooled_base,
                        pooled_cand,
                        k_attempts=k_attempts,
                        expected_n=len(targets) * len(split_in.test_ids),
                        split_digests=split_in.split_digests,
                        test_reads=verdict_test_reads,
                        effort_frontier_arms=effort_arms,
                        alpha=eval_alpha,
                        trained_reasoning=cand_trained,
                        evaluated_reasoning=eval_reasoning,
                    )
                    if per_harness_verdicts:
                        verdict = replace(
                            verdict,
                            descriptive_metrics={
                                **verdict.descriptive_metrics,
                                "harnesses": [t.name for t in targets],
                                "per_harness": {
                                    name: sub_v.to_dict()
                                    for name, sub_v in per_harness_verdicts.items()
                                },
                            },
                        )
                        _write_json_atomic(
                            step_dir / "verdicts_by_harness.json",
                            {name: sub_v.to_dict() for name, sub_v in per_harness_verdicts.items()},
                        )

                if step.config.get("report_attribution") is True and latest_coopt_report is not None:
                    verdict = replace(
                        verdict,
                        descriptive_metrics={
                            **verdict.descriptive_metrics,
                            "attribution": latest_coopt_report.attribution.to_dict(),
                        },
                    )

                verdict_path = step_dir / "verdict.json"
                _write_json_atomic(verdict_path, verdict.to_dict())
                latest_verdict = verdict
                if cand_trained is not None:
                    trained_reasoning_by_step[step.id] = cand_trained
                artifacts[(step.id, "verdict")] = verdict_path
                objects[(step.id, "verdict")] = verdict
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="verdict",
                        artifact_path=verdict_path,
                        metrics={
                            **verdict.to_dict(),
                            "max_concurrent_containers": rollout_concurrency.get(step.id),
                        },
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        verdict.verdict,
                        elapsed,
                        f"avg@{k_attempts}: {verdict.base_avg_at_k:.3f} -> {verdict.candidate_avg_at_k:.3f}",
                    )
                )
                continue

            if step.kind == "bundle":
                from actuator.eval.harness_verdict import write_harness_bundle

                adapter_declared = "adapter" in step.inputs or any(
                    isinstance(r, StageArtifactRef) and r.artifact == "adapter"
                    for r in step.inputs.values()
                )
                adapter_in = _resolve_artifact_path(step, "adapter", "adapter")
                adapter_path = (
                    adapter_in
                    if adapter_in is not None and adapter_in.is_dir()
                    else None
                )
                if adapter_declared and adapter_path is None:
                    raise FlowError(
                        f"Step {step.id!r} (bundle) declared an adapter input, but it resolved "
                        f"to {adapter_in!r} (not an existing directory). Refusing to emit a "
                        "bundle with has_adapter=false."
                    )
                patch_in = _resolve_input(step, "harness_patch", "harness_patch")
                patch_obj = patch_in if hasattr(patch_in, "patch_id") else None
                if patch_obj is None and "harness_patch" in step.inputs:
                    patch_obj = latest_harness_patch
                verdict_in = _resolve_input(step, "verdict", "verdict")
                verdict_obj = verdict_in if hasattr(verdict_in, "primary_metric") else latest_verdict

                verifiers_manifest: dict[str, Any] = (
                    {}
                    if step.config.get("include_verifiers_manifest") is False
                    else {
                        "pipeline_id": loaded.run.id,
                        "acl_scope": loaded.effective_acl_scope(step),
                        "split_digests": dict(split_digests),
                        "test_reads": int(test_reads),
                        **(
                            {"hygiene": hygiene_report.to_dict()}
                            if hygiene_report is not None
                            else {}
                        ),
                    }
                )

                bundle_reasoning = (
                    (_adapter_inputs_reasoning(step) or {"effort": None, "thinking": None})
                    if adapter_path is not None
                    else {"effort": None, "thinking": None}
                )
                trained_reasoning_by_step[step.id] = bundle_reasoning
                bundle_dir = write_harness_bundle(
                    step_dir,
                    adapter_dir=adapter_path,
                    harness_patch=patch_obj,
                    verifiers_manifest=verifiers_manifest,
                    verdict=verdict_obj,
                    receipt_path=None,
                    acl_scope=loaded.effective_acl_scope(step),
                    trained_reasoning=bundle_reasoning,
                )
                artifacts[(step.id, "bundle")] = bundle_dir
                objects[(step.id, "bundle")] = bundle_dir
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="ok",
                        artifact_kind="bundle",
                        artifact_path=bundle_dir,
                        metrics={"acl_scope": loaded.effective_acl_scope(step)},
                        elapsed_s=elapsed,
                    ),
                    step_dir,
                )
                stage_records.append(StageRecord(step.id, "ok", elapsed, str(bundle_dir)))
                continue

            if step.kind == "forge":
                action = str(step.config.get("action") or "run").strip().lower()
                if action == "mine":
                    from actuator.harness.pr_miner import (
                        mine_git_history,
                        mine_pr_export,
                        mine_session_traces,
                        write_mine_artifacts,
                    )

                    if step.config.get("pr_export"):
                        mined = mine_pr_export(str(step.config["pr_export"]))
                    elif step.config.get("traces"):
                        mined = mine_session_traces(
                            str(step.config["traces"]),
                            trace_format=str(step.config.get("trace_format") or "auto"),
                        )
                    else:
                        mined = mine_git_history(
                            str(step.config.get("repo") or "."),
                            max_commits=int(step.config.get("max_commits", 200)),
                            branch=step.config.get("branch"),
                            since=step.config.get("since"),
                            include_all_commits=bool(step.config.get("include_all_commits", False)),
                        )
                    mine_out = step_dir / "mined"
                    paths = write_mine_artifacts(mined, mine_out)
                    artifacts[(step.id, "traces")] = paths.out_dir
                    elapsed = time.perf_counter() - step_t0
                    _record_step_done(
                        step_idx,
                        StepExecutionResult(
                            step_id=step.id,
                            kind=step.kind,
                            status="ok",
                            artifact_kind="traces",
                            artifact_path=paths.out_dir,
                            metrics=mined.to_summary_dict(),
                            elapsed_s=elapsed,
                        ),
                        step_dir,
                    )
                    stage_records.append(StageRecord(step.id, "ok", elapsed, "forge:mine"))
                    continue

                import shlex

                from actuator.harness.forge import (
                    ForgeConfig,
                    SubprocessForgeRunner,
                    derive_splits_from_eval_env,
                    run_forge,
                )

                raw_eval_cmd = step.config.get("eval_command")
                eval_cmd: tuple[str, ...] | None = None
                if isinstance(raw_eval_cmd, str) and raw_eval_cmd.strip():
                    eval_cmd = tuple(shlex.split(raw_eval_cmd))
                elif isinstance(raw_eval_cmd, (list, tuple)) and raw_eval_cmd:
                    eval_cmd = tuple(str(x) for x in raw_eval_cmd)
                raw_eval_env = step.config.get("eval_env")
                eval_env: str | None = (
                    str(raw_eval_env).strip()
                    if isinstance(raw_eval_env, str) and raw_eval_env.strip()
                    else None
                )

                forge_cfg_dict: dict[str, Any] = {
                    k: v
                    for k, v in step.config.items()
                    if k in ForgeConfig.model_fields
                }
                if eval_cmd is not None and "eval_command" in ForgeConfig.model_fields:
                    forge_cfg_dict["eval_command"] = list(eval_cmd)
                if eval_env is not None and "eval_env" in ForgeConfig.model_fields:
                    forge_cfg_dict["eval_env"] = eval_env
                forge_cfg_dict.setdefault("base_model", str(loaded.model or ""))
                forge_cfg_dict.setdefault("output_dir", str(step_dir))
                forge_cfg_dict.setdefault("seed", int(loaded.run.seed))
                split_in = _resolve_input(step, "qualified_split", "split")
                use_upstream_split = split_in is not None
                if use_upstream_split and eval_env and eval_env.startswith("env:"):
                    from actuator.probes.envs import load_environment as _load_forge_env

                    env_task_ids = {t.task_id for t in _load_forge_env(eval_env).tasks()}
                    up_dev = list(getattr(split_in, "dev_ids", ()) or ())
                    if not up_dev or not set(up_dev).issubset(env_task_ids):
                        use_upstream_split = False
                if use_upstream_split and split_in is not None:
                    if hasattr(split_in, "train_ids") and not forge_cfg_dict.get("train_ids"):
                        forge_cfg_dict["train_ids"] = list(split_in.train_ids)
                    if hasattr(split_in, "dev_ids") and not forge_cfg_dict.get("confirmation_pool_ids"):
                        forge_cfg_dict["confirmation_pool_ids"] = list(split_in.dev_ids)
                    if hasattr(split_in, "test_ids") and not forge_cfg_dict.get("test_ids"):
                        forge_cfg_dict["test_ids"] = list(split_in.test_ids)
                if (
                    not forge_cfg_dict.get("confirmation_pool_ids")
                    and eval_env
                    and eval_env.startswith("env:")
                ):
                    derived = derive_splits_from_eval_env(
                        eval_env,
                        max_generations=int(forge_cfg_dict.get("max_generations", 3)),
                        requested_slice_size=int(forge_cfg_dict.get("confirmation_slice_size", 20)),
                        gate_mode=str(forge_cfg_dict.get("gate_mode") or "disjoint_slices"),  # type: ignore[arg-type]
                        alpha=float(forge_cfg_dict.get("alpha", 0.05)),
                        outcome_type=str(forge_cfg_dict.get("outcome_type") or "binary"),  # type: ignore[arg-type]
                        non_inferiority_margin=float(forge_cfg_dict.get("non_inferiority_margin", 0.0)),
                        evaluate_final_test=bool(forge_cfg_dict.get("evaluate_final_test", True)),
                    )
                    forge_cfg_dict.setdefault("train_ids", list(derived["train_ids"]))
                    forge_cfg_dict["confirmation_pool_ids"] = list(derived["confirmation_pool_ids"])
                    forge_cfg_dict.setdefault("test_ids", list(derived["test_ids"]))
                    merged_fmap = dict(derived["family_map"])
                    merged_fmap.update(dict(forge_cfg_dict.get("family_map") or {}))
                    forge_cfg_dict["family_map"] = merged_fmap
                    forge_cfg_dict["confirmation_slice_size"] = int(derived["confirmation_slice_size"])
                    forge_cfg_dict["max_generations"] = int(derived["max_generations"])

                # Extract base recipe overrides cleanly whether step.recipe is a dict or Pydantic model.
                recipe_overrides: dict[str, Any] = {}
                if step.recipe is not None:
                    if isinstance(step.recipe, Mapping):
                        recipe_overrides = dict(step.recipe)
                    elif hasattr(step.recipe, "model_dump"):
                        recipe_overrides = dict(step.recipe.model_dump(mode="json", exclude_none=True))
                if recipe_overrides and not forge_cfg_dict.get("base_recipe_overrides"):
                    forge_cfg_dict["base_recipe_overrides"] = recipe_overrides
                if "enable_thinking" not in forge_cfg_dict:
                    raw_tr_settings = recipe_overrides.get("training")
                    if isinstance(raw_tr_settings, Mapping) and raw_tr_settings.get("enable_thinking") is not None:
                        forge_cfg_dict["enable_thinking"] = bool(raw_tr_settings["enable_thinking"])
                harness_patch_in = (
                    _resolve_artifact_path(step, "harness_patch", "harness_patch")
                    or _resolve_artifact_path(step, "harness_patch")
                )
                if harness_patch_in is not None and not forge_cfg_dict.get("harness_patch_dir"):
                    forge_cfg_dict["harness_patch_dir"] = str(harness_patch_in)

                forge_cfg = ForgeConfig.from_dict(forge_cfg_dict)
                mined_dir = (
                    _resolve_artifact_path(step, "mined_data", "traces")
                    or _resolve_artifact_path(step, "traces", "mined_data")
                    or _resolve_artifact_path(step, "traces", "traces")
                    or _resolve_artifact_path(step, "mined_data", "mined_data")
                )
                if mined_dir is None:
                    for (_sid, art_kind), art_path in reversed(list(artifacts.items())):
                        if art_kind in ("traces", "mined_data"):
                            cand_dir = Path(art_path)
                            if cand_dir.is_dir() and (
                                (cand_dir / "sft.jsonl").is_file() or (cand_dir / "dpo.jsonl").is_file()
                            ):
                                mined_dir = cand_dir
                                break
                train_ds = step.config.get("train_dataset") or step.config.get("dataset")
                dpo_ds = step.config.get("dpo_dataset")
                if mined_dir is not None and mined_dir.is_dir():
                    if not train_ds and (mined_dir / "sft.jsonl").is_file():
                        train_ds = str(mined_dir / "sft.jsonl")
                    if not dpo_ds and (mined_dir / "dpo.jsonl").is_file():
                        dpo_ds = str(mined_dir / "dpo.jsonl")
                if step.recipe is not None:
                    tr_cfg = (
                        step.recipe.get("transform")
                        if isinstance(step.recipe, Mapping)
                        else getattr(step.recipe, "transform", None)
                    )
                    raw_rds = (
                        tr_cfg.get("dataset")
                        if isinstance(tr_cfg, Mapping)
                        else (getattr(tr_cfg, "dataset", None) if tr_cfg is not None else None)
                    )
                    tr_kind = (
                        tr_cfg.get("kind")
                        if isinstance(tr_cfg, Mapping)
                        else (getattr(tr_cfg, "kind", None) if tr_cfg is not None else None)
                    )
                    if isinstance(raw_rds, str) and raw_rds.strip():
                        if not train_ds:
                            train_ds = raw_rds.strip()
                        if not dpo_ds and tr_kind == "dpo":
                            dpo_ds = raw_rds.strip()
                runner_params = inspect.signature(SubprocessForgeRunner.__init__).parameters
                runner_kwargs: dict[str, Any] = {
                    "train_dataset": train_ds,
                    "dpo_dataset": dpo_ds,
                }
                if eval_cmd is not None and "eval_command" in runner_params:
                    runner_kwargs["eval_command"] = eval_cmd
                if eval_env is not None and "eval_env" in runner_params:
                    runner_kwargs["eval_env"] = eval_env
                if "outcome_type" in runner_params:
                    runner_kwargs["outcome_type"] = forge_cfg.outcome_type
                if "seed" in runner_params:
                    runner_kwargs["seed"] = forge_cfg.seed
                if "enable_thinking" in runner_params:
                    runner_kwargs["enable_thinking"] = forge_cfg.enable_thinking
                if "base_recipe_overrides" in runner_params:
                    runner_kwargs["base_recipe_overrides"] = forge_cfg.base_recipe_overrides
                if "harness_patch_dir" in runner_params and forge_cfg.harness_patch_dir:
                    runner_kwargs["harness_patch_dir"] = forge_cfg.harness_patch_dir
                from types import SimpleNamespace as _ForgeNS

                forge_budget_target = (
                    _ForgeNS(
                        budget=_ForgeNS(
                            max_cost_usd=step.config.get("max_cost_usd"),
                            gpu_hourly_usd=step.config.get("gpu_hourly_usd"),
                        )
                    )
                    if (
                        step.config.get("max_cost_usd") is not None
                        or step.config.get("gpu_hourly_usd") is not None
                    )
                    else None
                )
                with _pipeline_spend_scope(forge_budget_target, step_dir):
                    forge_res = run_forge(
                        forge_cfg,
                        runner=SubprocessForgeRunner(**runner_kwargs),
                    )
                forge_failed = not bool(getattr(forge_res, "overall_promoted", False))
                champ_path = Path(forge_res.lineage.current_champion)
                if not forge_failed and champ_path.exists():
                    artifacts[(step.id, "adapter")] = champ_path
                    latest_adapter_path = champ_path
                    latest_model_artifact = (champ_path, "adapter")
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="failed" if forge_failed else "ok",
                        artifact_kind="adapter",
                        artifact_path=champ_path if champ_path.exists() else step_dir,
                        metrics=forge_res.to_dict(),
                        elapsed_s=elapsed,
                        error=(
                            f"Forge step {step.id!r} did not promote a verified champion "
                            f"(overall_promoted=False, stopped_reason={forge_res.stopped_reason!r})."
                            if forge_failed
                            else None
                        ),
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "failed" if forge_failed else "ok",
                        elapsed,
                        forge_res.stopped_reason,
                    )
                )
                if forge_failed:
                    for rem_idx in range(step_idx + 1, len(enabled_steps)):
                        rem = enabled_steps[rem_idx]
                        rem_dir = run_dir / "steps" / rem.id
                        rem_dir.mkdir(parents=True, exist_ok=True)
                        _record_step_done(
                            rem_idx,
                            StepExecutionResult(
                                step_id=rem.id,
                                kind=rem.kind,
                                status="skipped",
                                error=f"Skipped because prior step {step.id!r} failed.",
                            ),
                            rem_dir,
                        )
                        stage_records.append(
                            StageRecord(rem.id, "skipped", 0.0, f"skipped after {step.id} failed")
                        )
                    break
                continue

            if step.kind == "kernel_opt":
                import argparse

                from actuator.kernels.cli import run_kernel_opt_cli

                raw_k_action = str(step.config.get("action") or "").strip().lower()
                cand = step.config.get("candidate")
                op_fam = step.config.get("op_family") or (
                    step.config["target_families"][0]
                    if isinstance(step.config.get("target_families"), (list, tuple))
                    and step.config["target_families"]
                    else None
                )
                raw_families = step.config.get("families")
                if raw_families is None and isinstance(step.config.get("target_families"), (list, tuple)):
                    raw_families = ",".join(str(x) for x in step.config["target_families"] if str(x).strip())
                elif isinstance(raw_families, (list, tuple)):
                    raw_families = ",".join(str(x) for x in raw_families if str(x).strip())

                if raw_k_action == "optimize" or (not raw_k_action and cand and op_fam):
                    k_args = argparse.Namespace(
                        kernel_opt_action="optimize",
                        op_family=str(op_fam or ""),
                        candidate=str(cand or ""),
                        model_sha=str(step.config.get("model_sha") or "default"),
                        gpu_arch=str(step.config.get("gpu_arch") or "sm_90"),
                        driver_ver=str(step.config.get("driver_ver") or "unknown"),
                        out=str(step_dir),
                        max_seconds=float(step.config.get("max_seconds", 60.0)),
                        isolation=str(step.config.get("isolation") or "subprocess_local"),
                        backend=str(step.config.get("backend") or "python_array"),
                        negative_control=bool(step.config.get("negative_control", False)),
                        parity_receipt=step.config.get("parity_receipt"),
                    )
                elif raw_k_action == "bench" or (
                    not raw_k_action
                    and (step.config.get("candidates_dir") or step.config.get("list_tasks"))
                ):
                    k_args = argparse.Namespace(
                        kernel_opt_action="bench",
                        families=raw_families or None,
                        list_tasks=bool(step.config.get("list_tasks", False)),
                        candidates_dir=step.config.get("candidates_dir"),
                        isolation=str(step.config.get("isolation") or "subprocess_local"),
                        backend=str(step.config.get("backend") or "python_array"),
                        quick=bool(step.config.get("quick", False)),
                        out=str(step_dir / "bench.json"),
                    )
                else:
                    raw_roof = step.config.get("roofline")
                    k_args = argparse.Namespace(
                        kernel_opt_action="profile",
                        model=str(step.config.get("model") or loaded.model or ""),
                        proxy_log=step.config.get("proxy_log"),
                        events_json=step.config.get("events_json"),
                        hidden_size=int(step.config.get("hidden_size", 4096)),
                        num_heads=int(step.config.get("num_heads", 32)),
                        head_dim=int(step.config.get("head_dim", 128)),
                        roofline=(
                            bool(raw_roof.get("measure_d2d", False))
                            if isinstance(raw_roof, Mapping)
                            else bool(raw_roof)
                        ),
                        device=int(step.config.get("device", 0)),
                        out=str(step_dir / "profile.json"),
                    )
                rc = run_kernel_opt_cli(k_args)
                elapsed = time.perf_counter() - step_t0
                step_failed = rc != 0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="failed" if step_failed else "ok",
                        artifact_path=step_dir,
                        metrics={"exit_code": rc, "action": k_args.kernel_opt_action},
                        elapsed_s=elapsed,
                        error=(
                            f"Kernel optimization step {step.id!r} exited with code {rc}."
                            if step_failed
                            else None
                        ),
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(step.id, "failed" if step_failed else "ok", elapsed, "kernel_opt")
                )
                if step_failed:
                    for rem_idx in range(step_idx + 1, len(enabled_steps)):
                        rem = enabled_steps[rem_idx]
                        rem_dir = run_dir / "steps" / rem.id
                        rem_dir.mkdir(parents=True, exist_ok=True)
                        _record_step_done(
                            rem_idx,
                            StepExecutionResult(
                                step_id=rem.id,
                                kind=rem.kind,
                                status="skipped",
                                error=f"Skipped because prior step {step.id!r} failed.",
                            ),
                            rem_dir,
                            emit_phase=False,
                        )
                        stage_records.append(
                            StageRecord(rem.id, "skipped", 0.0, f"skipped after {step.id} failed")
                        )
                    break
                continue

            if step.kind == "triaxis":
                import shlex

                from actuator.harness.forge import derive_splits_from_eval_env
                from actuator.harness.triaxis import (
                    SubprocessTriAxisRunner,
                    TriAxisConfig,
                    run_triaxis_coopt,
                )

                raw_eval_cmd = step.config.get("eval_command")
                eval_cmd_t: tuple[str, ...] | None = None
                if isinstance(raw_eval_cmd, str) and raw_eval_cmd.strip():
                    eval_cmd_t = tuple(shlex.split(raw_eval_cmd))
                elif isinstance(raw_eval_cmd, (list, tuple)) and raw_eval_cmd:
                    eval_cmd_t = tuple(str(x) for x in raw_eval_cmd)
                raw_eval_env_t = step.config.get("eval_env")
                eval_env_t: str | None = (
                    str(raw_eval_env_t).strip()
                    if isinstance(raw_eval_env_t, str) and raw_eval_env_t.strip()
                    else None
                )

                tri_cfg_dict: dict[str, Any] = {
                    k: v for k, v in step.config.items() if k in TriAxisConfig.model_fields
                }
                if "op_families" not in tri_cfg_dict and step.config.get("target_families"):
                    tri_cfg_dict["op_families"] = tuple(step.config["target_families"])
                if eval_cmd_t is not None:
                    tri_cfg_dict["eval_command"] = eval_cmd_t
                if eval_env_t is not None:
                    tri_cfg_dict["eval_env"] = eval_env_t
                tri_cfg_dict.setdefault("base_model", str(loaded.model or ""))
                tri_cfg_dict.setdefault("output_dir", str(step_dir))
                tri_cfg_dict.setdefault("seed", int(loaded.run.seed))

                split_in_t = _resolve_input(step, "qualified_split", "split")
                use_up_split = split_in_t is not None
                if use_up_split and eval_env_t and eval_env_t.startswith("env:"):
                    from actuator.probes.envs import load_environment as _load_tri_env

                    env_tids = {t.task_id for t in _load_tri_env(eval_env_t).tasks()}
                    up_dev_t = list(getattr(split_in_t, "dev_ids", ()) or ())
                    if not up_dev_t or not set(up_dev_t).issubset(env_tids):
                        use_up_split = False
                if use_up_split and split_in_t is not None:
                    if hasattr(split_in_t, "train_ids") and not tri_cfg_dict.get("train_ids"):
                        tri_cfg_dict["train_ids"] = list(split_in_t.train_ids)
                    if hasattr(split_in_t, "dev_ids") and not tri_cfg_dict.get("confirmation_pool_ids"):
                        tri_cfg_dict["confirmation_pool_ids"] = list(split_in_t.dev_ids)
                    if hasattr(split_in_t, "test_ids") and not tri_cfg_dict.get("test_ids"):
                        tri_cfg_dict["test_ids"] = list(split_in_t.test_ids)
                if (
                    not tri_cfg_dict.get("confirmation_pool_ids")
                    and eval_env_t
                    and eval_env_t.startswith("env:")
                ):
                    derived_t = derive_splits_from_eval_env(
                        eval_env_t,
                        max_generations=int(tri_cfg_dict.get("max_cycles", 2)),
                        requested_slice_size=int(tri_cfg_dict.get("confirmation_slice_size", 10)),
                        gate_mode=str(tri_cfg_dict.get("gate_mode") or "disjoint_slices"),  # type: ignore[arg-type]
                        alpha=float(tri_cfg_dict.get("alpha", 0.05)),
                        outcome_type=str(tri_cfg_dict.get("outcome_type") or "binary"),  # type: ignore[arg-type]
                        evaluate_final_test=True,
                    )
                    tri_cfg_dict.setdefault("train_ids", list(derived_t["train_ids"]))
                    tri_cfg_dict["confirmation_pool_ids"] = list(derived_t["confirmation_pool_ids"])
                    tri_cfg_dict.setdefault("test_ids", list(derived_t["test_ids"]))
                    merged_fmap_t = dict(derived_t["family_map"])
                    merged_fmap_t.update(dict(tri_cfg_dict.get("family_map") or {}))
                    tri_cfg_dict["family_map"] = merged_fmap_t
                    tri_cfg_dict["confirmation_slice_size"] = int(derived_t["confirmation_slice_size"])
                    tri_cfg_dict["max_cycles"] = int(derived_t["max_generations"])

                tri_recipe_overrides: dict[str, Any] = {}
                if step.recipe is not None:
                    if isinstance(step.recipe, Mapping):
                        tri_recipe_overrides = dict(step.recipe)
                    elif hasattr(step.recipe, "model_dump"):
                        tri_recipe_overrides = dict(
                            step.recipe.model_dump(mode="json", exclude_none=True)
                        )
                if tri_recipe_overrides and not tri_cfg_dict.get("base_recipe_overrides"):
                    tri_cfg_dict["base_recipe_overrides"] = tri_recipe_overrides
                if "enable_thinking" not in tri_cfg_dict:
                    raw_tri_tr = tri_recipe_overrides.get("training")
                    if isinstance(raw_tri_tr, Mapping) and raw_tri_tr.get("enable_thinking") is not None:
                        tri_cfg_dict["enable_thinking"] = bool(raw_tri_tr["enable_thinking"])
                if not tri_cfg_dict.get("train_dataset") and step.config.get("dataset"):
                    tri_cfg_dict["train_dataset"] = str(step.config["dataset"])
                if tri_recipe_overrides:
                    tr_sub = tri_recipe_overrides.get("transform")
                    if isinstance(tr_sub, Mapping) and tr_sub.get("dataset"):
                        tri_cfg_dict.setdefault("train_dataset", str(tr_sub["dataset"]))
                        if tr_sub.get("kind") == "dpo":
                            tri_cfg_dict.setdefault("dpo_dataset", str(tr_sub["dataset"]))

                tri_cfg = TriAxisConfig.from_dict(tri_cfg_dict)
                tri_runner = SubprocessTriAxisRunner.from_config(tri_cfg)
                tri_res = run_triaxis_coopt(
                    tri_cfg,
                    runner=tri_runner,
                    spend_ledger=pipeline_spend_ledger,
                )
                tri_failed = not bool(tri_res.certified)
                tri_champ_path = Path(tri_res.champion_model)
                if not tri_failed and tri_champ_path.exists():
                    artifacts[(step.id, "adapter")] = tri_champ_path
                    latest_adapter_path = tri_champ_path
                    latest_model_artifact = (tri_champ_path, "adapter")
                if tri_res.champion_harness:
                    h_path = Path(tri_res.champion_harness)
                    if h_path.exists():
                        artifacts[(step.id, "harness_patch")] = h_path
                test_reads = max(test_reads, int(tri_res.test_reads))
                elapsed = time.perf_counter() - step_t0
                _record_step_done(
                    step_idx,
                    StepExecutionResult(
                        step_id=step.id,
                        kind=step.kind,
                        status="failed" if tri_failed else "ok",
                        artifact_kind="adapter",
                        artifact_path=tri_champ_path if tri_champ_path.exists() else step_dir,
                        metrics=tri_res.to_dict(),
                        elapsed_s=elapsed,
                        error=(
                            f"Tri-axis step {step.id!r} was not certified "
                            f"(failures={list(tri_res.certification_failures)})."
                            if tri_failed
                            else None
                        ),
                    ),
                    step_dir,
                )
                stage_records.append(
                    StageRecord(
                        step.id,
                        "failed" if tri_failed else "ok",
                        elapsed,
                        tri_res.stopped_reason,
                    )
                )
                if tri_failed:
                    for rem_idx in range(step_idx + 1, len(enabled_steps)):
                        rem = enabled_steps[rem_idx]
                        rem_dir = run_dir / "steps" / rem.id
                        rem_dir.mkdir(parents=True, exist_ok=True)
                        _record_step_done(
                            rem_idx,
                            StepExecutionResult(
                                step_id=rem.id,
                                kind=rem.kind,
                                status="skipped",
                                error=f"Skipped because prior step {step.id!r} failed.",
                            ),
                            rem_dir,
                            emit_phase=False,
                        )
                        stage_records.append(
                            StageRecord(rem.id, "skipped", 0.0, f"skipped after {step.id} failed")
                        )
                    break
                continue

            if step.kind in ("export", "merge_base", "mergekit", "eval_heldout"):
                elapsed = time.perf_counter() - step_t0
                if step.kind == "export":
                    from actuator.adapters.specialist.cartridge import (
                        CARTRIDGE_CONFIG_FILENAME,
                        CARTRIDGE_WEIGHTS_FILENAME,
                        unsupported_cartridge_export_targets,
                        verify_cartridge_bundle,
                    )

                    def _is_cartridge_dir(cand: Path) -> bool:
                        return cand.is_dir() and (
                            (cand / CARTRIDGE_CONFIG_FILENAME).is_file()
                            or (cand / CARTRIDGE_WEIGHTS_FILENAME).is_file()
                        )

                    def _infer_literal_artifact_kind(cand: Path) -> str:
                        if _is_cartridge_dir(cand):
                            return "cartridge_bundle"
                        if cand.is_dir():
                            if (cand / "adapter_config.json").is_file():
                                return "adapter"
                            if (cand / "config.json").is_file():
                                return "merged"
                            if (cand / "bundle_manifest.json").is_file():
                                return "bundle"
                            return "adapter"
                        if cand.suffix.lower() == ".gguf":
                            return "gguf"
                        return "merged"

                    from actuator.recipes.stages import parse_step_input_ref

                    preceding_export_ids = {s.id for s in enabled_steps[:step_idx]}
                    cart_in: Path | None = None
                    explicit_non_cart_path: Path | None = None
                    resolved_kind: str | None = None
                    had_explicit_input = False

                    for in_key, ref in step.inputs.items():
                        had_explicit_input = True
                        parsed_exp = parse_step_input_ref(ref, known_step_ids=preceding_export_ids)
                        if parsed_exp is None:
                            raise FlowError(
                                f"Step {step.id!r} (export) has invalid input {in_key!r}: {ref!r}."
                            )
                        if parsed_exp[0] == "step":
                            _, from_id, ref_art = parsed_exp
                            norm_art = ref_art.lower().replace("-", "_") if ref_art else ""
                            resolved_c = artifacts.get((from_id, ref_art)) if ref_art else None
                            ref_kind = ref_art
                            if resolved_c is None and (not norm_art or norm_art in ("cartridge_bundle", "bundle")):
                                resolved_c = artifacts.get(
                                    (from_id, "cartridge_bundle")
                                ) or artifacts.get((from_id, "bundle"))
                                if resolved_c is not None:
                                    ref_kind = "cartridge_bundle"
                            if resolved_c is None and not norm_art:
                                for cand_k in ("adapter", "merged", "gguf", "mlx", "bundle"):
                                    if (from_id, cand_k) in artifacts:
                                        resolved_c = artifacts[(from_id, cand_k)]
                                        ref_kind = cand_k
                                        break
                            if resolved_c is None:
                                raise FlowError(
                                    f"Step {step.id!r} (export) input {in_key!r} references "
                                    f"unresolved or disabled step {from_id!r} "
                                    f"(artifact={ref_art!r})."
                                )
                            resolved_path = Path(resolved_c)
                            if not resolved_path.exists():
                                raise FlowError(
                                    f"Step {step.id!r} (export) input {in_key!r} resolved to "
                                    f"missing path {resolved_path}."
                                )
                            if (
                                norm_art in ("cartridge_bundle", "bundle")
                                or (from_id, "cartridge_bundle") in artifacts
                                or _is_cartridge_dir(resolved_path)
                            ):
                                cart_in = resolved_path
                                resolved_kind = "cartridge_bundle"
                            else:
                                explicit_non_cart_path = resolved_path
                                resolved_kind = ref_kind
                            break
                        lit_path = Path(parsed_exp[1])
                        if not lit_path.exists():
                            raise FlowError(
                                f"Step {step.id!r} (export) input {in_key!r} path does not "
                                f"exist: {lit_path}."
                            )
                        if _is_cartridge_dir(lit_path) or in_key.strip().lower() in (
                            "cartridge",
                            "cartridge_bundle",
                            "bundle",
                        ):
                            cart_in = lit_path
                            resolved_kind = "cartridge_bundle"
                        else:
                            explicit_non_cart_path = lit_path
                            resolved_kind = _infer_literal_artifact_kind(lit_path)
                        break

                    if not had_explicit_input:
                        raw_cfg_in = step.config.get("bundle") or step.config.get("input")
                        if raw_cfg_in is not None:
                            had_explicit_input = True
                            cfg_path = Path(str(raw_cfg_in)).expanduser()
                            if not cfg_path.exists():
                                raise FlowError(
                                    f"Step {step.id!r} (export) configured input path does not "
                                    f"exist: {cfg_path}."
                                )
                            if _is_cartridge_dir(cfg_path) or step.config.get("bundle") is not None:
                                cart_in = cfg_path
                                resolved_kind = "cartridge_bundle"
                            else:
                                explicit_non_cart_path = cfg_path
                                resolved_kind = _infer_literal_artifact_kind(cfg_path)
                        elif latest_model_artifact is None and latest_adapter_path is None and latest_cartridge_path is not None:
                            cart_in = latest_cartridge_path
                            resolved_kind = "cartridge_bundle"

                    if cart_in is not None:
                        rec_map_exp = step.recipe if isinstance(step.recipe, Mapping) else {}
                        rec_exp = (
                            rec_map_exp.get("export")
                            if isinstance(rec_map_exp.get("export"), Mapping)
                            else {}
                        )
                        cfg_exp = (
                            step.config.get("export")
                            if isinstance(step.config.get("export"), Mapping)
                            else {}
                        )
                        exp_ollama = bool(
                            step.config.get("ollama")
                            or cfg_exp.get("ollama")
                            or rec_exp.get("ollama")
                        )
                        bad_exp_targets = unsupported_cartridge_export_targets(
                            step.config.get("format"),
                            step.config.get("export_format"),
                            step.config.get("export_mode"),
                            cfg_exp.get("format"),
                            cfg_exp.get("export_format"),
                            cfg_exp.get("export_mode"),
                            rec_exp.get("format"),
                            rec_exp.get("export_format"),
                            rec_map_exp.get("export_mode"),
                            ollama=exp_ollama,
                        )
                        if bad_exp_targets:
                            bad_tgt = bad_exp_targets[0]
                            raise ActuatorRefusal(
                                f"Step {step.id!r} (export) cannot export a soft-prompt cartridge "
                                f"bundle to {bad_tgt!r}; soft-prompt cartridges support Hugging Face "
                                "inputs_embeds serving only (`bundle` / `cartridge_bundle` / `passthrough`).",
                                code="cartridge_unsupported_target",
                                facts={"step_id": step.id, "format": bad_tgt, "formats": bad_exp_targets},
                            )
                        if not cart_in.is_dir():
                            raise FlowError(
                                f"Step {step.id!r} (export) cartridge input is not a directory: {cart_in}."
                            )
                        verify_cartridge_bundle(cart_in)
                        dst = step_dir / "cartridge_bundle"
                        if cart_in.resolve() != dst.resolve():
                            if dst.exists():
                                shutil.rmtree(dst)
                            shutil.copytree(cart_in, dst)
                        verify_cartridge_bundle(dst)
                        artifacts[(step.id, "cartridge_bundle")] = dst
                        artifacts[(step.id, "bundle")] = dst
                        latest_cartridge_path = dst
                        _record_step_done(
                            step_idx,
                            StepExecutionResult(
                                step_id=step.id,
                                kind=step.kind,
                                status="ok",
                                artifact_kind="cartridge_bundle",
                                artifact_path=dst,
                                elapsed_s=elapsed,
                            ),
                            step_dir,
                        )
                        stage_records.append(StageRecord(step.id, "ok", elapsed, step.kind))
                        continue

                    if explicit_non_cart_path is not None:
                        src_art: Path | None = explicit_non_cart_path
                        src_kind: str = resolved_kind or _infer_literal_artifact_kind(
                            explicit_non_cart_path
                        )
                    elif latest_model_artifact is not None:
                        src_art, src_kind = latest_model_artifact
                    elif latest_adapter_path is not None:
                        src_art, src_kind = latest_adapter_path, "adapter"
                    else:
                        src_art, src_kind = None, "adapter"
                    if src_art is None or not src_art.exists():
                        raise FlowError(
                            f"Step {step.id!r} (export) has no resolved input artifact to export."
                        )
                    dst = step_dir / "export"
                    if src_art.is_dir():
                        shutil.copytree(src_art, dst, dirs_exist_ok=True)
                    else:
                        dst.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_art, dst / src_art.name)
                    art_k: Any = src_kind
                    artifacts[(step.id, art_k)] = dst
                    if art_k == "adapter":
                        latest_adapter_path = dst
                        latest_model_artifact = (dst, "adapter")
                    elif art_k == "merged":
                        latest_model_artifact = (dst, "merged")
                    _record_step_done(
                        step_idx,
                        StepExecutionResult(
                            step_id=step.id,
                            kind=step.kind,
                            status="ok",
                            artifact_kind=art_k,
                            artifact_path=dst,
                            elapsed_s=elapsed,
                        ),
                        step_dir,
                    )
                    stage_records.append(StageRecord(step.id, "ok", elapsed, step.kind))
                    continue
                raise FlowError(
                    f"Step {step.id!r} (kind={step.kind!r}) requires standalone execution via its CLI command; "
                    "use acl_filter, company_brain, task_synth, verifier_hygiene, qualify, training blocks, "
                    "harness_refine, coopt, lora_soup, super_adapter, eval_harness, or bundle inside a "
                    "multi-step pipeline."
                )

            raise FlowError(f"Unsupported pipeline step kind {step.kind!r} on step {step.id!r}.")

        delivery = loaded.delivery_step()
        delivery_res = next((r for r in step_results if r.step_id == delivery.id), None)
        if delivery_res is None:
            ok_results = [r for r in step_results if r.status == "ok"]
            delivery_res = ok_results[-1] if ok_results else None
        promoted_artifact, artifact_kind = _promote_pipeline_delivery(delivery, delivery_res, run_dir)

        delivered_reasoning = trained_reasoning_by_step.get(delivery.id)
        if delivered_reasoning is None and latest_verdict is not None:
            delivered_reasoning = getattr(latest_verdict, "trained_reasoning", None)
        receipt_doc, exit_code = _build_pipeline_receipt(
            pipeline=loaded,
            run_dir=run_dir,
            step_results=step_results,
            stage_records=stage_records,
            promoted_artifact=promoted_artifact,
            artifact_kind=artifact_kind,
            split_digests=split_digests,
            test_reads=test_reads,
            verdict=latest_verdict,
            coopt_report=latest_coopt_report,
            wall_seconds=time.perf_counter() - started_all,
            strict_gate=strict_gate,
            trained_reasoning=delivered_reasoning,
            harness_runtime=_harness_runtime_record(loaded, harnesses_used, bridges_used),
            company_brain=company_brain_provenance if has_company_brain_provenance else None,
            swarm_verdict=latest_swarm_verdict,
        )
        if pipeline_spend_ledger is not None:
            receipt_doc["spend"] = pipeline_spend_ledger.snapshot()
        receipt_path = write_receipt(run_dir, receipt_doc)
        if promoted_artifact is not None and (promoted_artifact / "bundle_manifest.json").is_file():
            _attach_receipt_to_bundle(promoted_artifact, receipt_path)
        verdict_label = str(receipt_doc["ship_gate"]["verdict"])
        return PipelineResult(
            run_dir=run_dir,
            verdict=verdict_label,
            receipt_path=receipt_path,
            artifact_path=promoted_artifact,
            exit_code=exit_code,
            receipt=receipt_doc,
        )


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print(f"[actuator] {message}")


def _quiet_the_backend() -> None:
    from actuator.adapters.trl.appliance import quiet_backend_logging

    quiet_backend_logging()
