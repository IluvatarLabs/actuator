"""Core pipeline constants, exceptions, provenance context, and atomic run-directory helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import shutil
import struct
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from actuator.audit.evidence import digest_file
from actuator.data.rows import SUFFIXES
from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.eval.heldout import HeldoutScore
from actuator.io.atomic import atomic_write_bytes, atomic_write_json
from actuator.io.checkpoints import (
    checkpoint_problem,
    is_fsdp_checkpoint,
    is_torch_archive_whole,
    random_state_ranks,
    refuse_unresumable as _refuse_unresumable,
    safetensors_tensors,
    whole_checkpoint,
)
from actuator.probes.pack import PackScore
from actuator.recipes.pipeline._types_context import (
    _STEP_FORMAT_TO_SEQ_KIND as _STEP_FORMAT_TO_SEQ_KIND,
    ArtifactRecord,
    PipelineContext,
    QuantizedArtifactProvenance,
    _combine_model_and_revision as _combine_model_and_revision,
    _extract_pinned_base_ref as _extract_pinned_base_ref,
)
from actuator.recipes.schema import ApplianceRecipe
from actuator.recipes.stages import PipelineRecipe

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_BLOCKED = 2
DECODE_LENGTH = 24
SELECT_BEST_ROWS = 10
PROGRESS_FILE = "metrics.jsonl"
PHASES_FILE = "phases.jsonl"
REFUSED_FILE = "refused.txt"
PHASES = ("download", "measure_original", "train", "measure_trained", "save", "export")
BASELINE_MEASUREMENTS = "baseline-measurements.json"
FINAL_MEASUREMENTS = "final-measurements.json"
PROBE_SCORES_FILE = "probe-scores.jsonl"
TRAINED_FILE = "trained.json"
TRAINING_STAGE_ENV = "ACTUATOR_TRAINING_STAGE"
ORIGINAL_SOURCES_ENV = "ACTUATOR_ORIGINAL_SOURCES"
SCORED_EXPORT = "export-native.scoring"
ADAPTER_DIR = "adapter"
EXPORT_ADAPTER_DIR = "export-adapter"
PIPELINE_SCHEMA = "actuator.pipeline/v1"
STAGE_RECEIPT_SCHEMA = "actuator.pipeline.stage/v1"
PIPELINE_RECIPE_FILE = "pipeline.yaml"
STAGE_RECEIPT_FILE = "stage_receipt.json"
EXAMPLE = "example:"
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
    "rollouts.jsonl",
    "agent-address.txt",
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
_SEQ_KIND_TO_STEP_FORMAT: dict[str, str] = {
    "gguf": "gguf",
    "compressed-tensors": "vllm",
    "mlx": "mlx",
    "torchao": "torchao",
}
_SPECIALIST_BUNDLE_KINDS: frozenset[str] = frozenset(
    {"decision_bundle", "router_bundle", "cartridge_bundle", "reward_head_bundle"}
)
_CLAIMED: list[Path] = []
_PREPARED: list[StageRecord] = []
_ADVISED: list[str | None] = []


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
    ok: bool = True
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    compatibility: dict[str, Any] | None = None


@dataclass(frozen=True)
class StageRecord:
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
            "scores": {k: v.as_dict() for k, v in self.scores.items()},
        }


@dataclass
class PipelineResult:
    run_dir: Path
    verdict: str
    receipt_path: Path | None
    artifact_path: Path | None
    exit_code: int
    receipt: dict[str, Any] | None


def _inspect_saved_weight_artifact_kind(
    path: Path | None, *, fallback_is_adapter: bool, export_mode: str | None = None
) -> Literal["adapter", "merged", "lora_gguf"]:
    if path is not None:
        if (path.is_file() and path.suffix.lower() == ".gguf") or (
            str(path).lower().endswith(".gguf") and not path.is_dir()
        ):
            return "lora_gguf"
        if path.is_dir():
            if (path / "adapter_config.json").is_file():
                return "adapter"
            if (path / "config.json").is_file():
                return "merged"
            if path.name == EXPORT_ADAPTER_DIR:
                return "adapter"
    if str(export_mode or "").strip().lower() == "lora-gguf":
        return "lora_gguf"
    return "adapter" if fallback_is_adapter else "merged"


def refuse_claimed(run_dir: Path, *, overwrite: bool = False) -> None:
    existing = [name for name in RUN_ARTIFACTS if (Path(run_dir) / name).exists()]
    if (existing) and not overwrite:
        raise FlowError(
            (
                f"{run_dir} already holds a prior run's record ({', '.join(existing)}). Use "
                "--overwrite to replace it, --new-run-id <name> to branch into a "
                "subdirectory, or --out <dir> to write elsewhere. Nothing was run."
            )
        )


def claim_run_dir(run_dir: Path, *, new_run_id: str | None = None, overwrite: bool = False) -> Path:
    run_dir = Path(run_dir)
    if new_run_id is not None:
        if new_run_id in ("", ".", "..") or "/" in new_run_id or "\\" in new_run_id:
            raise FlowError(
                (
                    f"--new-run-id {new_run_id!r} must be a single directory name with no "
                    "path separators or parent references."
                )
            )
        run_dir = run_dir / new_run_id
    if any((run_dir / name).exists() for name in RUN_ARTIFACTS):
        refuse_claimed(run_dir, overwrite=overwrite)
        for name in (*RUN_ARTIFACTS, REFUSED_FILE, PHASES_FILE, "checkpoints"):
            target = run_dir / name
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.exists() or target.is_symlink():
                target.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / REFUSED_FILE).unlink(missing_ok=True)
    _CLAIMED[:] = [run_dir]
    return run_dir


def write_run_refused(folder: Path | None, message: str) -> Path | None:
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


def _write_json_atomic(path: Path, payload: Any) -> None:
    atomic_write_json(path, payload, sort_keys=True, mode=0o644)


def _write_whole(path: Path, payload: bytes) -> None:
    atomic_write_bytes(path, payload, mode=0o644)


def reference_cache_dir(report_root: Path) -> Path:
    return Path(report_root)


baseline_cache_dir = reference_cache_dir


def looks_like_local_dataset_path(spec: str) -> bool:
    return spec.endswith((*SUFFIXES, ".json")) or spec.startswith(("/", "./", "../", "~"))


def local_dataset_path(spec: str) -> Path | None:
    if spec.startswith(EXAMPLE):
        from importlib import resources

        shipped = resources.files("actuator.examples")
        found = shipped / f"{spec.removeprefix(EXAMPLE)}.jsonl"
        if not found.is_file():
            names = sorted(
                p.name.removesuffix(".jsonl")
                for p in shipped.iterdir()
                if p.name.endswith(".jsonl")
            )
            raise FlowError(
                (
                    f"transform.dataset: {spec!r} names no dataset shipped with Actuator; "
                    f"shipped: {', '.join(EXAMPLE + each for each in names)}. Nothing was run."
                )
            )
        return Path(str(found))
    path = Path(spec).expanduser()
    if path.exists():
        return path
    if looks_like_local_dataset_path(spec):
        raise FlowError(
            (
                f"transform.dataset: {spec!r} names a local file, and {path.resolve()} does "
                f"not exist. Relative paths resolve from the current directory ({Path.cwd()}"
                "); local paths are never looked up on the Hub."
            )
        )
    return None


def refuse_unresumable(checkpoint: str | Path) -> None:
    _refuse_unresumable(checkpoint, error_cls=FlowError)


def _engine(recipe: ApplianceRecipe) -> str:
    return recipe.trainer_settings.engine


def refuse_unavailable_engine(recipe: ApplianceRecipe) -> None:
    if _engine(recipe) == "mlx":
        from actuator.adapters.mlx import mlx_missing, mlx_unavailable

        reason = mlx_unavailable(recipe)
        if reason is not None:
            raise mlx_missing(recipe) or FlowError(f"{reason} Nothing was run.")


def early_stopped(recipe: ApplianceRecipe) -> ApplianceRecipe:
    from actuator.recipes.schema import TrainingSettings

    training = recipe.training
    if training is None:
        return recipe.model_copy(
            update={"training": TrainingSettings(select_best=True, early_stopping_patience=3)}
        )
    upd = {
        **({"select_best": True} if not training.select_best else {}),
        **({"early_stopping_patience": 3} if training.early_stopping_patience is None else {}),
    }
    return (
        recipe.model_copy(update={"training": training.model_copy(update=upd)}) if upd else recipe
    )


def _compute_artifact_digest(output_artifact: str, stage_dir: Path) -> str | None:
    """Compute a deterministic SHA-256 digest over a local stage output file or directory."""
    from actuator.actuators.quantize import is_hub_repo_id

    if is_hub_repo_id(output_artifact):
        return None
    cand = Path(output_artifact).expanduser()
    target = (
        cand
        if cand.is_absolute()
        else ((stage_dir / cand) if (stage_dir / cand).exists() else cand)
    )
    if not target.exists():
        return None
    if target.is_file():
        return digest_file(target)
    if not target.is_dir():
        return None
    stage_res = stage_dir.resolve()
    target_res = target.resolve()
    if target_res != stage_res:
        files = tuple(sorted(p for p in target_res.rglob("*") if p.is_file()))
        if not files:
            return "sha256:empty-dir"
        from actuator.actuators.export import inspect_artifact

        return inspect_artifact(target_res).digest
    excluded = {STAGE_RECEIPT_FILE, f"{STAGE_RECEIPT_FILE}.sha256"}
    files = tuple(
        sorted(
            p
            for p in target_res.rglob("*")
            if p.is_file() and not (p.parent == target_res and p.name in excluded)
        )
    )
    if not files:
        return "sha256:empty-dir"
    hasher = hashlib.sha256()
    for p in files:
        rel = p.relative_to(target_res).as_posix().encode("utf-8")
        hasher.update(struct.pack("<Q", len(rel)))
        hasher.update(rel)
        with p.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


_OVERWRITE_SKIP_KEYS = frozenset(
    {
        "out",
        "out_dir",
        "out_path",
        "output",
        "output_dir",
        "report",
        "acl_scope",
        "target_acl_scope",
        "output_acl_scope",
    }
)
_NON_PATH_TEXT_KEYS = frozenset(
    {"system_prompt", "prompt_template", "criteria", "description", "note", "reason"}
)
_PY_CALLABLE_PATH_RE = re.compile(r"^(.+\.py):([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)$")
_WEIGHT_PREFIX_RE = re.compile(r"^(?:\d+(?:\.\d+)?|\.\d+):\s*(.+)$")
_INPUT_PATH_PREFIXES = ("@", "local:", "harbor:", "file://", "rm:")
_REWARD_SPEC_MARKERS = ("judge:", "rm:", "rubric_file=", ".py:")


def _looks_like_reward_spec(text: str) -> bool:
    return any(tok in text for tok in _REWARD_SPEC_MARKERS)


def _try_resolve_local_path(raw_text: str, *, base_dir: Path | None = None) -> Path | None:
    text = raw_text.strip()
    for pref in _INPUT_PATH_PREFIXES:
        if text.startswith(pref):
            text = text[len(pref) :].strip()
            break
    if not text or len(text) > 1024 or any(c in text for c in ("\n", "\r", "\x00")):
        return None
    m = _PY_CALLABLE_PATH_RE.match(text)
    if m:
        text = m.group(1)
    try:
        cand = Path(text).expanduser()
        if not cand.exists() and base_dir is not None and not cand.is_absolute():
            cand = base_dir / text
        return cand.resolve() if cand.exists() else None
    except OSError:
        return None


def _resolve_local_input_paths(raw: Any, *, base_dir: Path | None = None) -> list[Path]:
    """Resolve existing local file/dir paths from config strings (including ``path.py:fn`` and reward specs)."""
    if not isinstance(raw, (str, Path)):
        return []
    text = str(raw).strip()
    if not text or "\x00" in text or text.startswith(("<", "$", "http://", "https://")):
        return []
    has_nl = "\n" in text or "\r" in text
    is_reward = _looks_like_reward_spec(text)
    is_multi_reward = "," in text and (is_reward or any(tok in text for tok in (":", "=", ".py")))
    if has_nl and not is_multi_reward:
        return []
    if (not has_nl) and (len(text) <= 1024):
        hit = _try_resolve_local_path(text, base_dir=base_dir)
        if hit is not None:
            return [hit]
    if not is_multi_reward and not is_reward:
        return []
    found: list[Path] = []
    for part in (p.strip() for p in text.split(",") if p.strip()):
        if "\n" in part or "\r" in part:
            continue
        wm = _WEIGHT_PREFIX_RE.match(part)
        if wm:
            part = wm.group(1).strip()
        if "rubric_file=" in part:
            q = part.split("?", 1)[1] if "?" in part else part
            for rf in urllib.parse.parse_qs(q, keep_blank_values=False).get("rubric_file", ()):
                p = _try_resolve_local_path(rf, base_dir=base_dir)
                if p is not None:
                    found.append(p)
            if part.startswith(("judge:group:", "judge:")):
                continue
        if len(part) > 1024:
            continue
        head, eq, tail = part.rpartition("=")
        if eq:
            with contextlib.suppress(ValueError):
                float(tail.strip())
                part = head.strip()
        if ".py:" in part or part.startswith("rm:"):
            p = _try_resolve_local_path(part, base_dir=base_dir)
            if (p) is not None:
                found.append(p)
    return list(dict.fromkeys(found))


def _walk_local_input_paths(
    label: str,
    raw: Any,
    *,
    parse_yaml: bool = False,
    base_dir: Path | None = None,
    allow_skip: bool = False,
    seen_yaml: set[Path] | None = None,
) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    seen = seen_yaml if seen_yaml is not None else set()
    if isinstance(raw, Mapping):
        for mk, mv in raw.items():
            sk = str(mk)
            if (allow_skip and sk in _OVERWRITE_SKIP_KEYS) or (
                sk in _NON_PATH_TEXT_KEYS
                and not (
                    isinstance(mv, str)
                    and (mv.strip().startswith("@") or _looks_like_reward_spec(mv))
                )
            ):
                continue
            out.extend(
                _walk_local_input_paths(
                    f"{label}.{mk}",
                    mv,
                    parse_yaml=(parse_yaml and sk == "config"),
                    base_dir=base_dir,
                    allow_skip=(allow_skip and sk in ("run", "export") and isinstance(mv, Mapping)),
                    seen_yaml=seen,
                )
            )
        return out
    if isinstance(raw, (list, tuple, set)):
        for i, item in enumerate(raw):
            out.extend(
                _walk_local_input_paths(f"{label}[{i}]", item, base_dir=base_dir, seen_yaml=seen)
            )
        return out
    paths = _resolve_local_input_paths(raw, base_dir=base_dir)
    for idx, cand in enumerate(paths):
        out.append((label if len(paths) == 1 else f"{label}[{idx}]", cand))
        if parse_yaml and cand.is_file() and cand not in seen:
            seen.add(cand)
            import yaml

            with contextlib.suppress(OSError, ValueError, yaml.YAMLError):
                parsed = yaml.safe_load(cand.read_text(encoding="utf-8"))
                if isinstance(parsed, Mapping):
                    out.extend(
                        _walk_local_input_paths(
                            f"{label}(yaml)", parsed, base_dir=cand.parent, seen_yaml=seen
                        )
                    )
    return out


def _paths_overlap(a: Path, b: Path) -> str | None:
    """Return overlap relationship ('is the same path as' / 'is an ancestor of' / 'lies inside') or None."""
    ar = a.expanduser().resolve()
    br = b.expanduser().resolve()
    return (
        "is the same path as"
        if ar == br
        else (
            "is an ancestor of"
            if br.is_relative_to(ar)
            else ("lies inside" if ar.is_relative_to(br) else None)
        )
    )


def refuse_overwrite_input_overlap(
    out_dir: str | Path, recipe: PipelineRecipe, *, recipe_path: Path | None = None
) -> None:
    """Refuse ``--overwrite`` when ``out_dir`` equals, contains, or lies inside a pipeline input."""
    out_resolved = Path(out_dir).expanduser().resolve()
    seen_yaml = set()
    sources = [
        ("recipe", recipe_path or recipe.source, False, False),
        ("model", recipe.model, False, False),
        ("calibration_data", recipe.calibration_data, False, False),
        ("eval_data", recipe.eval_data, False, False),
        *((f"steps.{st.id}.config", st.config, st.kind == "mergekit", True) for st in recipe.steps),
        *((f"steps.{st.id}.inputs", st.inputs, False, False) for st in recipe.steps),
        *(
            (f"steps.{st.id}.recipe", st.recipe, False, True)
            for st in recipe.steps
            if isinstance(st.recipe, Mapping)
        ),
    ]
    for lbl, val, pyaml, askip in sources:
        for label, inp in _walk_local_input_paths(
            lbl, val, parse_yaml=pyaml, allow_skip=askip, seen_yaml=seen_yaml
        ):
            with contextlib.suppress(OSError):
                rel = _paths_overlap(out_resolved, inp)
                if rel is not None:
                    raise ActuatorRefusal(
                        f"Refusing --overwrite on {out_dir}: --out ({out_resolved}) {rel} pipeline input `{label}` ({inp}), "
                        "so deleting --out would destroy or corrupt your inputs. Choose a separate --out directory. Nothing was deleted.",
                        code="refused",
                        facts={"out": str(out_resolved), "input": str(inp), "field": label},
                    )


__all__ = [
    "ADAPTER_DIR",
    "BASELINE_MEASUREMENTS",
    "DECODE_LENGTH",
    "EXAMPLE",
    "EXIT_BLOCKED",
    "EXIT_OK",
    "EXPORT_ADAPTER_DIR",
    "FINAL_MEASUREMENTS",
    "HANDLED_LAUNCHES",
    "ORIGINAL_SOURCES_ENV",
    "PHASES",
    "PHASES_FILE",
    "PIPELINE_RECIPE_FILE",
    "PIPELINE_SCHEMA",
    "PROBE_SCORES_FILE",
    "PROGRESS_FILE",
    "REFUSED_FILE",
    "RUN_ARTIFACTS",
    "SCORED_EXPORT",
    "SELECT_BEST_ROWS",
    "STAGE_RECEIPT_FILE",
    "STAGE_RECEIPT_SCHEMA",
    "TRAINED_FILE",
    "TRAINING_STAGE_ENV",
    "ArtifactRecord",
    "ChildFailed",
    "FlowError",
    "PipelineContext",
    "PipelineResult",
    "QuantizedArtifactProvenance",
    "Reference",
    "StageRecord",
    "ValidationReport",
    "baseline_cache_dir",
    "checkpoint_problem",
    "claim_run_dir",
    "early_stopped",
    "is_fsdp_checkpoint",
    "is_torch_archive_whole",
    "local_dataset_path",
    "looks_like_local_dataset_path",
    "random_state_ranks",
    "reference_cache_dir",
    "refuse_claimed",
    "refuse_overwrite_input_overlap",
    "refuse_unavailable_engine",
    "refuse_unresumable",
    "safetensors_tensors",
    "whole_checkpoint",
    "write_run_refused",
]
