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
    GateVerdict,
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
from actuator.recipes.schema import (
    MANAGED_ENV_PREFIXES,
    ApplianceRecipe,
    EvalMode,
    ExportMode,
    hub_source,
    load_recipe,
    recipe_config_dict,
    resolve_distill_teacher,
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
    "download",
    "download_phase",
    "early_stopped",
    "export_stage",
    "local_dataset_path",
    "looks_like_local_dataset_path",
    "mac_cannot",
    "measure_reference",
    "random_state_ranks",
    "reference_cache_dir",
    "reference_was_cached",
    "refuse_before_spending",
    "refuse_unavailable_engine",
    "refuse_unresumable",
    "refuse_unscorable_rows",
    "run_measurement",
    "run_pipeline",
    "run_recipe",
    "safetensors_tensors",
    "save_model_and_tokenizer",
    "unmade_check",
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
)

_SFT_ROW_KINDS = frozenset({"sft", "distill"})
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
    fsdp = (checkpoint / "pytorch_model_fsdp.bin").is_file() or any(
        "pytorch_model_fsdp" in child.name for child in checkpoint.iterdir() if child.is_dir()
    )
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
        for read in (
            checkpoint / "pytorch_model_fsdp.bin",
            *sorted(checkpoint.glob("pytorch_model_fsdp*_rank*.bin")),
            checkpoint / "pytorch_model_fsdp_0",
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


def validate_document(
    recipe: ApplianceRecipe,
    *,
    processes: int | None = None,
) -> tuple[ApplianceRecipe, ValidationReport]:
    """Validate *recipe* before spending compute. Returns ``(recipe, ValidationReport)``."""
    if recipe.transform.dataset is not None:
        local_dataset_path(recipe.transform.dataset)
    refuse_before_spending(recipe, processes=processes)
    plan_held_out(recipe, read_hub=False)
    for name in dict.fromkeys(recipe.probes):
        if is_pack(name):
            load_pack(name)
    warnings: list[str] = []
    warnings.extend(_check_recipe_compat(recipe))
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import mlx_key_notes

        warnings.extend(mlx_key_notes(recipe))
    return recipe, ValidationReport(ok=True, warnings=tuple(warnings))


def refuse_before_spending(
    recipe: ApplianceRecipe,
    *,
    processes: int | None = None,
) -> None:
    """Check every refusal knowable from *recipe* and local inputs before loading models."""
    # Accept a wrapper with `.recipe` attribute if passed by older callers.
    if not isinstance(recipe, ApplianceRecipe) and hasattr(recipe, "recipe"):
        recipe = recipe.recipe

    for name in (
        recipe.model,
        recipe.tokenizer,
        recipe.trainer_settings.chat_template,
        resolve_distill_teacher(recipe.transform.teacher_model, recipe.model),
    ):
        if name is not None:
            hub_source(name)

    _refuse_unmeasurable_checks(recipe)
    _refuse_unrunnable_document(recipe, processes)
    from actuator.recipes.hardware import hardware_recipe_refusal

    hw_refusal = hardware_recipe_refusal(recipe)
    if hw_refusal is not None:
        raise hw_refusal
    _refuse_unrun_on_mac(recipe)
    _check_recipe_compat(recipe)

    transform = recipe.transform
    path = None
    if transform.dataset is not None:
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


def _check_recipe_compat(recipe: ApplianceRecipe) -> list[str]:
    """Run declarative recipe compatibility validation and return warning strings."""
    from actuator.recipes import compat, hardware

    fn = getattr(compat, "validate_recipe_compatibility", None)
    if fn is not None:
        allow_custom = bool(getattr(recipe.export, "allow_custom_runtime", False))
        compat_report = fn(
            recipe,
            host_kind=hardware.detect().kind,
            allow_custom_runtime=allow_custom,
        )
        compat_report.raise_if_blocked()
        return [finding.message for finding in compat_report.warnings]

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
    return []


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
        if dataset.startswith("harbor:") or importlib.util.find_spec("datasets") is None:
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
        if any(entry == env_part or entry.startswith(f"{env_part}:") for entry in entries):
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
    from actuator.data.rows import DataRefusal, distinct_examples, prompted, with_system_prompt
    from actuator.data.rows import split as split_rows

    dataset = recipe.transform.dataset
    if dataset is None:
        return _plan_builtin_env_heldout(recipe)
    asked = asked_check(recipe)
    settings = recipe.trainer_settings
    select_best = bool(settings.select_best)
    parts = split_parts(dataset)
    if parts is not None:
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
    writes = _engine(recipe) == "mlx" or bool(recipe.transform.system_prompt)
    local = local_dataset_path(dataset)
    if not checks and not writes:
        if local is not None and local.is_file():
            from actuator.data.rows import validate as validate_rows

            try:
                read = validate_rows(local, prefer=recipe.transform.kind)
            except DataRefusal:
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
        if on_policy:
            read = prompted(read)
        if recipe.transform.system_prompt:
            read = with_system_prompt(read, recipe.transform.system_prompt)
    except DataRefusal as exc:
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
                cut = split_rows(
                    read.rows,
                    shape=read.shape,
                    seed=recipe.run.seed,
                    dev=fractions["dev"],
                    unseen=fractions["unseen"],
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
            if entry.startswith("judge:"):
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
        unseen = sum(
            1 for line in parts["unseen"].read_text(encoding="utf-8").splitlines() if line.strip()
        )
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
    if rewards and recipe.transform.kind in ("grpo", "es"):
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
    counts = held.counts() if held is not None else None
    up_to = held is not None and held.deferred  # a Hub dataset not read yet: at most MAX_ROWS
    if counts is not None:
        unseen = counts.get("unseen", 0)
    elif up_to:
        unseen = heldout_check.MAX_ROWS
    else:  # the split the recipe names, or none
        parts = split_parts(recipe.transform.dataset) if recipe.transform.dataset else None
        unseen = (
            0
            if parts is None
            else sum(1 for line in parts["unseen"].read_text(encoding="utf-8").splitlines() if line.strip())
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
    where nothing is written. A deferred plan is read and cut first."""
    if held is not None and held.deferred:
        held = plan_held_out(recipe)
    if held is None:
        return recipe, None
    if not held.write or held.rows is None:
        return recipe, held.advisory
    from actuator.data.rows import write_split

    folder = Path(run_dir) / "data"
    write_split(
        held.rows,
        held.parts,
        folder,
        source=held.source,
        seed=recipe.run.seed,
        fractions=dict(held.fractions or {}),
        system_prompt=recipe.transform.system_prompt,
    )
    return with_split(recipe, folder / "train.jsonl", processes=processes), held.advisory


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

        settings = recipe.trainer_settings
        lines = train.read_text(encoding="utf-8").splitlines()
        try:
            shape = json.loads((train.parent / "split.json").read_text(encoding="utf-8"))["shape"]
        except (OSError, ValueError, KeyError, TypeError):
            shape = None
        steps, _ = steps_for_epochs(
            sum(1 for line in lines if line.strip()),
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
    teacher = resolve_distill_teacher(recipe.transform.teacher_model, recipe.model)
    if teacher and teacher != recipe.model:
        return [("model", recipe.model), ("teacher", teacher)]
    return [("model", recipe.model)]


def _download_detail(recipe: ApplianceRecipe) -> str:
    return ", ".join(
        f"{model} (local folder)"
        if Path(hub_source(model)[0]).expanduser().exists()
        else f"{model} in cache"
        for _role, model in _models(recipe)
    )


def _weights(recipe: ApplianceRecipe) -> tuple[str, ...]:
    from actuator.adapters.trl.methods import HF_WEIGHTS

    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import MLX_WEIGHTS

        return MLX_WEIGHTS
    return HF_WEIGHTS


def _download_total(recipe: ApplianceRecipe) -> int | None:
    from actuator.adapters.trl.methods import snapshot_bytes

    models = dict.fromkeys(model for _role, model in _models(recipe))  # a teacher fetched once
    sizes = [snapshot_bytes(model, _weights(recipe)) for model in models]
    return None if None in sizes else sum(size or 0 for size in sizes)


def download(
    recipe: ApplianceRecipe, *, on_bytes: Callable[[str, int, int], None] | None = None
) -> None:
    """Fetch pinned model (and optional teacher) files into the local Hub cache."""
    from actuator.adapters.trl.methods import pinned_snapshot

    for role, model in _models(recipe):
        try:
            report = None if on_bytes is None else functools.partial(on_bytes, role)
            pinned_snapshot(model, _weights(recipe), on_bytes=report)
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

    teacher = resolve_distill_teacher(recipe.transform.teacher_model, recipe.model)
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


def _reference(
    recipe: ApplianceRecipe,
    packs: Mapping[str, ProbePack],
    scorers: Mapping[str, Any],
    measured: dict[str, Any],
    **fields: Any,
) -> Reference:
    scores, heldout = _scored(_effective_reward(recipe), packs, scorers, measured)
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
    from actuator.adapters.trl.appliance import appliance_device, appliance_dtype

    device = appliance_device(recipe)
    dtype = appliance_dtype(recipe)  # declared, else float32 on a processor slow in bfloat16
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
    recipe: ApplianceRecipe | str | Path,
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

    The examples the run holds back are ``held``, the plan its caller made
    (:func:`plan_held_out`, ``None`` where it writes nothing; made here when not given), written
    into the run's folder before anything else is (:func:`write_held_out`).
    """
    loaded = load_recipe(recipe) if isinstance(recipe, (str, Path)) else recipe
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

    if active.transform.kind == "es":
        _refuse_unavailable_es(active)
    elif active.transform.backend == "trl" and _engine(active) != "mlx":
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(active)

    if held is not None and (held.rows is not None or held.deferred):
        refuse_claimed(planned_dir, overwrite=overwrite)  # before its folder is written to
    active, advisory = write_held_out(active, held, planned_dir)
    _ADVISED[:] = [advisory]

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

    gate = ship_gate(gate_pairs, strict_gate=recipe.strict_gate)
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


def _run_no_eval_pipeline(
    recipe: ApplianceRecipe, *, run_dir: Path, verbose: bool
) -> PipelineResult:
    """``eval_mode == 'none'``: 100% of user data trains, no split/eval overhead."""
    if recipe.transform.kind == "es":
        return _run_es_no_eval(recipe, run_dir=run_dir, verbose=verbose)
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
        baseline_heldout = _mlx_heldout_score(_effective_reward(recipe), heldout_plan, base_raw)
        trained_heldout = _mlx_heldout_score(_effective_reward(recipe), heldout_plan, trained_raw)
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
            rows=heldout_plan["rows"],
            alpha=gate.alpha,
        )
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
    judged_precision: str | None = None
    export_precision: str | None = None
    judged_model_note: str | None = None
    if is_4bit_fast:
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
        held = "4-bit nf4" if recipe.quantization else numerics.get("dtype")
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
        if is_4bit_fast:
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
                held4 = recipe.quantization is not None or getattr(
                    model, "is_loaded_in_4bit", False
                )
                if not held4:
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

    final_scores, final_heldout = _scored(_effective_reward(recipe), packs, scorers, measured)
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

    gate = ship_gate(gate_pairs, strict_gate=strict_flag)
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


def _say(verbose: bool, message: str) -> None:
    if verbose:
        print(f"[actuator] {message}")


def _quiet_the_backend() -> None:
    from actuator.adapters.trl.appliance import quiet_backend_logging

    quiet_backend_logging()
