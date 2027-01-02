"""Shared run-folder constants, pipeline errors/results, path/digest and endpoint helpers."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from actuator.audit.evidence import digest_file, digest_problems, write_with_digest
from actuator.data.rows import SUFFIXES
from actuator.errors import ActuatorRefusal
from actuator.eval.heldout import HeldoutScore
from actuator.io.atomic import atomic_write_bytes, atomic_write_json, file_lock, read_json
from actuator.io.safe_tree import compute_tree_manifest
from actuator.probes.pack import PackScore
from actuator.recipes.contracts import PACKED
from actuator.recipes.hardware import home
from actuator.recipes.schema import HEADS, ApplianceRecipe, hub_source
from actuator.recipes.stages import PipelineRecipe, StepSpec
from actuator.runtime.vllm_server import VllmControl

EXIT_OK = 0
EXIT_BLOCKED = 2
PROGRESS_FILE = "metrics.jsonl"
PHASES_FILE = "phases.jsonl"
REFUSED_FILE = "refused.txt"
STOP_FILE = "stop"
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
PIPELINE_RECIPE_FILE = "pipeline.yaml"
STAGE_RECEIPT_FILE = "stage_receipt.json"
RUN_ARTIFACTS = (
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
WRITTEN = (*RUN_ARTIFACTS, REFUSED_FILE, PHASES_FILE, "checkpoints")
SPECIALIST_BUNDLES = tuple(f"{name}_bundle" for name in HEADS)
QUANT_KINDS = PACKED
_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_PY_SPEC_RE = re.compile(r"^(.+\.py):([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)$")
_NOT_INPUTS = ("out", "out_dir", "out_path", "output_dir", "report", "id", "quant", "backend")


def _is_closed_enum(form: Mapping[str, Any]) -> bool:
    if "enum" in form or "const" in form:
        return True
    if "items" in form:
        return _is_closed_enum(form["items"])
    many = form.get("anyOf")
    return bool(many) and all(x.get("type") == "null" or _is_closed_enum(x) for x in many)


@functools.cache
def _skip_input_keys() -> frozenset[str]:
    from actuator.recipes import registry
    from actuator.recipes.schema.options import _models
    from actuator.recipes.schema.places import described, every_setting

    fields = [(s.name, s.field) for s in every_setting().values()] + [
        (name, field)
        for kind, block in registry.BLOCKS.items()
        if not block.unshipped
        for model in _models(kind)
        for name, field in model.model_fields.items()
    ]
    return frozenset(_NOT_INPUTS) | {n for n, f in fields if _is_closed_enum(described(f))}


_CLAIMED: list[Path] = []
_USING: dict[Path, int | None] = {}
_ADVISED: list[str | None] = []


class FlowError(ActuatorRefusal, RuntimeError):
    """A pipeline stage could not run, naming the recipe key or artifact responsible."""


def not_run(message: str, code: str | None = None, **facts: Any) -> FlowError:
    return FlowError(f"{message} Nothing was run.", code=code, facts=facts)


def refusal(step: StepSpec, why: str, code: str = "refused", **facts: Any) -> FlowError:
    return FlowError(
        f"Step {step.id!r} ({step.kind}) {why}", code=code, facts={"step_id": step.id, **facts}
    )


@dataclass(frozen=True)
class ValidationReport:
    ok: bool = True
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    compatibility: dict[str, Any] | None = None
    recipes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StageRecord:
    name: str
    status: str
    seconds: float
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Reference:
    scores: dict[str, PackScore] = field(default_factory=dict)
    cached: bool = False
    key: str = ""
    device: str = ""
    dtype: str = ""
    heldout: HeldoutScore | None = None
    batch: int | None = None
    measured: dict[str, Any] = field(default_factory=dict)


@dataclass
class Judged:
    plan: Mapping[str, Any] | None = None
    before: HeldoutScore | None = None
    after: HeldoutScore | None = None
    before_scores: Mapping[str, PackScore] = field(default_factory=dict)
    after_scores: Mapping[str, PackScore] = field(default_factory=dict)
    packs: Mapping[str, Any] = field(default_factory=dict)
    kl: Mapping[str, Any] | None = None
    numerics: Mapping[str, Any] = field(default_factory=dict)
    loaded: Mapping[str, str] = field(default_factory=dict)
    said: Mapping[str, Any] = field(default_factory=dict)
    answers: bool = True
    reference: Reference | None = None
    compared: Mapping[str, Any] = field(default_factory=dict)
    measured: tuple[Mapping[str, Any], Mapping[str, Any]] = ({}, {})


@dataclass
class Job:
    recipe: ApplianceRecipe
    dir: Path | None
    root: Path
    advisory: str | None = None
    verbose: bool = False
    log: Path | None = None
    stages: list[StageRecord] = field(default_factory=list)
    training: Mapping[str, Any] = field(default_factory=dict)
    control: Mapping[str, Any] | None = None
    judged: Judged | None = None
    weights: Any = None
    is_adapter: bool = False
    scored: Any = None

    @property
    def judges(self) -> bool:
        return self.recipe.eval.mode != "none"

    @contextlib.contextmanager
    def stage(self, phase: str, name: str = "") -> Iterator[dict[str, str]]:
        record = {"name": name, "status": "completed", "detail": ""}
        began = time.perf_counter()
        emit_progress(self.dir, phase, "started")
        yield record
        emit_progress(self.dir, phase, "done")
        if record["name"]:
            self.stages.append(StageRecord(seconds=time.perf_counter() - began, **record))


@dataclass
class PipelineResult:
    run_dir: Path
    verdict: str
    receipt_path: Path | None
    artifact_path: Path | None
    exit_code: int
    receipt: dict[str, Any] | None


def write_json(path: Path, payload: Any) -> None:
    atomic_write_json(path, payload, sort_keys=True, mode=0o644)


def write_yaml(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, yaml.safe_dump(payload, sort_keys=False).encode(), mode=0o644)
    return path


def write_digested(path: Path, payload: Mapping[str, Any]) -> Path:
    write_with_digest(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
    return path


def read_digested(path: Path) -> dict[str, Any] | None:
    return None if digest_problems(path) else read_json(path)


def emit_progress(
    run_dir: Path | None, phase: str, state: str, counts: tuple[int, int] | None = None
) -> None:
    if run_dir is None:
        return
    done, total = counts or (None, None)
    event = {
        "phase": phase,
        "state": state,
        "at": datetime.now(UTC).isoformat(),
        "bytes_done": done,
        "bytes_total": total,
    }
    with (Path(run_dir) / PHASES_FILE).open("a", buffering=1, encoding="utf-8") as sink:
        sink.write(json.dumps(event) + "\n")


def remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def run_folder(root: str | Path, new_run_id: str | None = None) -> Path:
    if new_run_id is None:
        return Path(root)
    if new_run_id in ("", ".", "..") or "/" in new_run_id or "\\" in new_run_id:
        raise FlowError(f"--new-run-id {new_run_id!r} must be a single directory name.")
    return Path(root) / new_run_id


@contextlib.contextmanager
def using(folder: str | Path) -> Iterator[None]:
    at = Path(folder).resolve()
    if at in _USING:
        yield
        return
    name = hashlib.sha256(str(at).encode()).hexdigest()[:16]
    with contextlib.ExitStack() as held:
        lock = None
        try:
            lock = held.enter_context(file_lock(home() / "locks" / name, timeout=0))
        except (ActuatorRefusal, OSError) as exc:
            if getattr(exc, "code", None) == "in_use":
                raise not_run(
                    f"Another command still writes in {folder}. Wait until it ends, "
                    f"or stop it with `actuator stop {folder}`.",
                    "in_use",
                ) from None
        _USING[at] = None if lock is None else lock.fileno()
        held.callback(_USING.pop, at)
        yield


def held_open() -> tuple[int, ...]:
    return () if os.name == "nt" else tuple(fd for fd in _USING.values() if fd is not None)


def refuse_claimed(
    run_dir: Path,
    *,
    overwrite: bool = False,
    also: Sequence[str] = (),
    recipe: ApplianceRecipe | None = None,
) -> None:
    if run_dir.is_file():
        raise not_run(f"{run_dir} is a file, not a run folder.")
    held = [name for name in (*RUN_ARTIFACTS, *also) if (run_dir / name).exists()]
    if held and not overwrite:
        raise not_run(
            f"{run_dir} already holds a prior run's record ({', '.join(held)}). "
            "Replace it with --overwrite, or write elsewhere with --new-run-id NAME or --out DIR.",
            out=str(run_dir),
            existing=held,
        )
    if overwrite and recipe is not None:
        refuse_overwrite_input_overlap(
            run_dir, {"recipe": recipe.model_dump()}, parts=(*WRITTEN, *also)
        )


def claim_run_dir(
    run_dir: Path,
    *,
    new_run_id: str | None = None,
    overwrite: bool = False,
    also: Sequence[str] = (),
    recipe: ApplianceRecipe | None = None,
) -> Path:
    run_dir = run_folder(run_dir, new_run_id)
    refuse_claimed(run_dir, overwrite=overwrite, also=also, recipe=recipe)
    if overwrite:
        for name in (*WRITTEN, *also):
            remove_path(run_dir / name)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / REFUSED_FILE).unlink(missing_ok=True)
    _CLAIMED[:] = [run_dir]
    return run_dir


def persist_run_recipe(run_dir: Path, recipe: ApplianceRecipe) -> Path:
    """Write ``recipe.yaml`` into a single-transform run folder so crash resume works."""
    target = Path(run_dir) / "recipe.yaml"
    if target.is_file() and recipe.source_sha256 and digest_file(target) == recipe.source_sha256:
        return target
    saved = (
        recipe.naming({r: f["declared"] for r, f in recipe.original_sources.items()})
        if recipe.original_sources
        else recipe
    )
    doc = saved.model_dump(mode="json", exclude_none=True, exclude_unset=True)
    model_path = Path(saved.model).expanduser()
    doc["model"] = str(model_path.resolve()) if model_path.exists() else saved.model
    doc.setdefault("transform", {})["kind"] = saved.transform.kind
    ds = saved.transform.dataset
    if ds is not None:
        local = Path(ds).expanduser()
        doc["transform"]["dataset"] = str(local.resolve()) if local.exists() else ds
    doc["report"] = str(Path(run_dir).resolve())
    return write_yaml(target, doc)


def write_run_refused(folder: Path | None, message: str) -> None:
    text = str(message or "").strip()
    if text and folder is not None and not (folder / "receipt.json").is_file():
        with contextlib.suppress(OSError):
            (folder / REFUSED_FILE).write_text(text + "\n", encoding="utf-8")


def refuse_unavailable_recipe(
    recipe: ApplianceRecipe,
    *,
    runs: bool = True,
    read_hub: bool = True,
    check_trl_with_mlx: bool = False,
) -> None:
    """Refuse a recipe this machine cannot run across embed, specialist, MLX, and TRL backends."""
    from actuator import engine

    kind = recipe.transform.kind
    named_engine = recipe.trainer_settings.engine
    if kind in ("embed", "rerank") or kind in HEADS:
        if not runs:
            return
        if kind in ("embed", "rerank"):
            from actuator.adapters.embed import refuse_unavailable_embed as refuse
        else:
            from actuator.adapters.specialist import refuse_unavailable_specialist as refuse
        refuse(recipe)
        return
    if named_engine == "mlx":
        from actuator.adapters.mlx import mlx_missing, mlx_unavailable

        problem = mlx_unavailable(recipe, read_hub=read_hub)
        if problem:
            raise mlx_missing(recipe) or not_run(problem)
        if not check_trl_with_mlx or engine.trl_missing():
            return
    elif engine.trl_missing():
        if runs:
            raise engine.refusal(named_engine)
        return
    from actuator.adapters.trl.appliance import refuse_unavailable as refuse_trl

    refuse_trl(recipe, runs=runs, read_hub=read_hub)


@contextlib.contextmanager
def scoped_env(**values: str | None) -> Iterator[None]:
    before = {name: os.environ.get(name) for name in values}
    os.environ.update({k: v for k, v in values.items() if v is not None})
    try:
        yield
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def looks_like_local_dataset_path(spec: str) -> bool:
    return spec.endswith((*SUFFIXES, ".json")) or spec.startswith(("/", "./", "../", "~"))


def local_dataset_path(spec: str, setting: str = "transform.dataset") -> Path | None:
    if spec.startswith("example:"):
        from actuator.data.rows.media import example_path
        from actuator.data.rows.types import DataRefusal

        try:
            return example_path(spec)
        except DataRefusal as exc:
            raise not_run(f"`{setting}`: {exc}.") from None
    path = Path(spec).expanduser()
    if path.exists():
        return path
    if looks_like_local_dataset_path(spec):
        raise FlowError(f"`{setting}`: {spec!r}: {path.resolve()} does not exist.")
    return None


def _compute_artifact_digest(output_artifact: str, stage_dir: Path) -> str | None:
    from actuator.actuators.export import inspect_artifact
    from actuator.actuators.quantize import is_hub_repo_id

    if is_hub_repo_id(output_artifact):
        return None
    path = Path(output_artifact).expanduser()
    if not path.is_absolute() and (stage_dir / path).exists():
        path = stage_dir / path
    if path.is_file():
        return digest_file(path)
    if not path.is_dir():
        return None
    own = (
        STAGE_RECEIPT_FILE,
        f"{STAGE_RECEIPT_FILE}.sha256",
        "step_result.json",
        "step_result.json.sha256",
    )
    if not any(p.is_file() and p.name not in own for p in path.rglob("*")):
        return "sha256:empty-dir"
    if path.resolve() != stage_dir.resolve():
        return inspect_artifact(path.resolve()).digest
    files = compute_tree_manifest(path.resolve(), exclude=own, label="artifact")
    return "sha256:" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def local_paths(
    label: str, raw: Any, *, base: Path | None = None, seen: set[Path] | None = None
) -> Iterator[tuple[str, Path]]:
    seen = set() if seen is None else seen
    if isinstance(raw, Mapping):
        named = label.endswith("teacher_models")
        skip = _skip_input_keys()
        for key, value in raw.items():
            if named or (key not in skip and not str(key).endswith("acl_scope")):
                yield from local_paths(f"{label}.{key}", value, base=base, seen=seen)
    elif isinstance(raw, (list, tuple, set)):
        for i, value in enumerate(raw):
            yield from local_paths(f"{label}[{i}]", value, base=base, seen=seen)
    elif isinstance(raw, (str, Path)):
        text = str(raw).strip()
        if text.startswith(("<", "$", "http://", "https://")):
            return
        found = [text]
        if any(mark in text for mark in ("judge:", "rm:", "rubric_file=", ".py:")):
            for entry in text.split(","):
                part = re.sub(r"^[\d.]+:", "", entry.strip())
                query = urllib.parse.parse_qs(part.partition("?")[2])
                found += query.get("rubric_file") or [part.rpartition("=")[0] or part]
        for item in found:
            cleaned = re.sub(r"^(?:@|local:|harbor:|file://|rm:)", "", item.strip()).strip()
            if not cleaned:
                continue
            match = _PY_SPEC_RE.match(cleaned)
            path = Path(match.group(1) if match else cleaned).expanduser()
            with contextlib.suppress(OSError, ValueError, yaml.YAMLError):
                if base is not None and not path.exists():
                    path = base / path
                path = path.resolve(strict=True)
                yield label, path
                if path.suffix in (".yaml", ".yml") and path not in seen:
                    seen.add(path)
                    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
                    if isinstance(doc, dict):
                        yield from local_paths(f"{label}(yaml)", doc, base=path.parent, seen=seen)


def _paths_overlap(a: Path, b: Path) -> str | None:
    left = a.expanduser().resolve()
    right = b.expanduser().resolve()
    if left == right:
        return "is the same path as"
    if right.is_relative_to(left):
        return "is an ancestor of"
    return "lies inside" if left.is_relative_to(right) else None


def refuse_overwrite_input_overlap(
    out_dir: str | Path, inputs: PipelineRecipe | Mapping[str, Any], *, parts: Sequence[str] = ()
) -> None:
    out = Path(out_dir).expanduser().resolve()
    if isinstance(inputs, PipelineRecipe):
        inputs = {
            "recipe": inputs.source,
            "pipeline": inputs.model_dump(exclude={"report", "acl_scope", "source"}),
        }
    for name, raw in inputs.items():
        for label, path in local_paths(name, raw):
            relation = _paths_overlap(out, path)
            if relation and (not parts or any(path.is_relative_to(out / part) for part in parts)):
                raise ActuatorRefusal(
                    f"Refusing --overwrite: --out {out_dir} {relation} input `{label}` ({path}). Nothing was deleted.",
                    code="refused",
                    facts={"out": str(out), "input": str(path), "field": label},
                )


def with_revision(model: str | Path | None, revision: str | None = None) -> str | None:
    text = str(model or "").strip()
    rev = str(revision or "").strip()
    if not text or not rev or Path(text).expanduser().exists():
        return text or None
    repo, current = hub_source(text)
    if current and (_SHA_RE.fullmatch(current) or not _SHA_RE.fullmatch(rev)):
        return text
    return f"{repo}@{rev}"


def is_pinned(ref: str) -> bool:
    return Path(ref).expanduser().exists() or bool(_SHA_RE.fullmatch(hub_source(ref)[1] or ""))


def model_identity(model: str) -> tuple[str, str | None]:
    source, revision = hub_source(model)
    folder = Path(source).expanduser()
    repo = folder.parent.parent.name
    if folder.parent.name == "snapshots" and repo.startswith("models--"):
        return repo.removeprefix("models--").replace("--", "/"), folder.name
    return (str(folder.resolve()), None) if folder.exists() else (source, revision)


def _sources(receipt: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    recorded = (receipt.get("provenance") or {}).get("original_sources") or {}
    return {role: given for role, given in recorded.items() if isinstance(given, Mapping)}


def base_refs(adapter_dir: Path | None, *receipts: Mapping[str, Any]) -> list[str]:
    found: list[str | None] = []
    for doc in receipts:
        source = _sources(doc).get("model") or {}
        training = doc.get("training") or {}
        found.append(
            with_revision(source.get("effective") or source.get("declared"), source.get("revision"))
        )
        found.append(with_revision(training.get("base_model"), training.get("base_model_revision")))
    if adapter_dir is not None:
        cfg = read_json(adapter_dir / "adapter_config.json") or {}
        found.append(with_revision(cfg.get("base_model_name_or_path"), cfg.get("revision")))
    return [ref for ref in found if ref]


def pinned_base_ref(
    adapter_dir: Path | None, fallback: str | None, receipt: Mapping[str, Any] | None = None
) -> str | None:
    beside = read_json(adapter_dir.parent / "receipt.json") if adapter_dir is not None else None
    named = [*base_refs(adapter_dir, receipt or {}, beside or {}), *filter(None, [fallback])]
    return next(filter(is_pinned, named), next(iter(named), None))


def started_from(model_dir: Path, receipt: Mapping[str, Any] | None = None) -> dict[str, Any]:
    places = (model_dir, model_dir.parent)
    receipt = receipt or next(filter(None, (read_json(p / "receipt.json") for p in places)), {})
    recorded = [
        (receipt.get("run") or {}).get("model"),
        *((read_json(p / "convert_manifest.json") or {}).get("source_model") for p in places),
    ]
    read = {role: given.get("effective") for role, given in _sources(receipt).items()}
    return {
        "model": pinned_base_ref(model_dir, next(filter(None, recorded), None), receipt),
        "tokenizer": read.get("tokenizer"),
        "chat_template": read.get("chat_template"),
        "model_args": dict((receipt.get("training") or {}).get("model_args") or {}),
    }


def vllm_control(url: str | None, *, timeout: float = 60.0) -> VllmControl | None:
    try:
        return VllmControl(url, timeout=timeout) if url else None
    except ValueError:
        return None


def _is_llm_endpoint_reachable(url: str, *, timeout_s: float = 2.0) -> bool:
    control = vllm_control(url, timeout=timeout_s)
    if control is None:
        return False
    try:
        urllib.request.urlopen(f"{control.base_url}/v1/models", timeout=timeout_s).close()
        return True
    except urllib.error.HTTPError as exc:
        return exc.code in (401, 403, 405)
    except (OSError, ValueError):
        return False


def _served_models(url: str, *, timeout_s: float = 2.0) -> list[dict[str, Any]] | None:
    control = vllm_control(url, timeout=timeout_s)
    return None if control is None else control.models()


def _serves_model(entries: Sequence[Mapping[str, Any]], name: str) -> bool:
    want = str(name or "").strip().rstrip("/")
    path = Path(want).expanduser()
    wanted = {want, str(path.resolve())} if path.exists() else {want}
    served = {str(e.get(k) or "").strip().rstrip("/") for e in entries for k in ("id", "root")}
    return bool(want and wanted & served)


def _listed_model_ids(entries: Sequence[Mapping[str, Any]], limit: int = 4) -> str:
    ids = [str(e["id"]) for e in entries if e.get("id")]
    if not ids:
        return "no model"
    more = f" and {len(ids) - limit} more" if len(ids) > limit else ""
    return ", ".join(ids[:limit]) + more


def harness_runnable_refusal(name: str, pinned: str | None = None) -> str | None:
    from actuator.harness.contracts import OFFERED_HARNESSES, harness_runnable

    ok, reason = harness_runnable(name, pinned)
    if ok and (name in OFFERED_HARNESSES or ":" in name):
        return None
    try:
        from actuator.adapters.trl.harbor_prebake import harness_install_class

        installed = harness_install_class(name)
    except ImportError:
        return None if ok else reason
    except ActuatorRefusal as unknown:
        return str(unknown)
    return None if ok or installed is None else reason


def _is_local_lora_adapter_dir(ref: str | Path | None) -> Path | None:
    text = str(ref or "").strip()
    if not text:
        return None
    cand = Path(text).expanduser()
    return cand.resolve() if cand.is_dir() and (cand / "adapter_config.json").is_file() else None


@contextlib.contextmanager
def _registered_model_name(
    vllm_base_url: str,
    model_or_adapter: str | Path,
    *,
    register_live: bool,
    prefix: str = "actuator-eval",
) -> Iterator[str]:
    adapter = _is_local_lora_adapter_dir(model_or_adapter) if register_live else None
    if adapter is None:
        yield str(model_or_adapter)
        return
    digest = hashlib.sha256(str(adapter).encode()).hexdigest()[:8]
    served = (
        _NAME_RE.sub("-", f"{prefix}-{adapter.parent.name}-{adapter.name}-{digest}").strip("-")[:64]
        or f"{prefix}-{digest}"
    )
    try:
        control = VllmControl(vllm_base_url, timeout=60.0)
        control.load_lora(served, adapter)
    except (RuntimeError, ValueError, OSError) as exc:
        raise ActuatorRefusal(
            f"Failed to register LoRA {adapter} on {vllm_base_url}: {exc}."
        ) from exc
    try:
        yield served
    finally:
        control.unload_lora(served)
