"""One pipeline run: artifact store, lineage, ACL scoping, and resume (v0.5 & v0.4)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib
import json
import os
import shutil
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from actuator.audit.evidence import EvidenceBundle, bundle_for, digest_file
from actuator.audit.receipt import build_receipt, render_receipt, write_receipt
from actuator.audit.shipgate import GateCheck, GateVerdict
from actuator.errors import ActuatorRefusal
from actuator.recipes import stages
from actuator.recipes.blocks import same_model
from actuator.recipes.compat.files import scope_on_disk
from actuator.recipes.pipeline import types as flow
from actuator.recipes.schema import hub_source
from actuator.recipes.stages import PipelineRecipe, StepExecutionResult, StepSpec
from actuator.recipes.train.steps import PREPARED_DATA, placeholder_owner

OPTIONS_FILE = "pipeline_options.json"
STEPS_FILE = "pipeline_steps.json"
TRY_FILE = "step_provenance.json"
WEIGHT_KINDS = ("merged", "adapter", "lora_gguf", *flow.QUANT_KINDS)
MODEL_KINDS = (*flow.SPECIALIST_BUNDLES, *flow.QUANT_KINDS, "lora_gguf", "merged", "adapter")
DATA_KINDS = (
    "acl_filtered_dataset",
    "company_brain_dataset",
    "synthesized_tasks",
    "heldout_data",
)
BARE_ORDER = (
    *MODEL_KINDS,
    "serving_kit",
    "sparse_profile",
    "verdict",
    "harness_patch",
    "traces",
    "qualified_split",
    *DATA_KINDS,
    "bundle",
)
_HASH_LIMIT = 50 * 1024 * 1024
_SERVER_KINDS = (
    stages.AGENT_TASK_STEP_KINDS
    | stages.EVAL_ONLY_BLOCK_KINDS
    | {"task_synth", "lora_soup", "super_adapter", "grpo", "dapo", "gkd", "sdft", "sdpo", "mopd"}
)
_OPTION_KINDS: dict[str, Collection[str]] = {
    "gpus": {"coopt", *(stages.TRAINING_RECIPE_KINDS - {"abliterate"})},
    "strict_gate": {"coopt", *stages.EVAL_ONLY_BLOCK_KINDS},
    "calibration_data": {
        "calibrate_sparse_attention",
        "prune_moe",
        "recover_eora",
        "quantize",
        "export",
        *stages.TRAINING_RECIPE_KINDS,
    },
    "eval_data": {"convert", "quantize", "export", *stages.EVAL_ONLY_BLOCK_KINDS},
    "reflection_model": stages.REFLECT_KINDS,
    "reflection_api_base": stages.REFLECT_KINDS,
    "llm_url": _SERVER_KINDS,
    "guard_url": _SERVER_KINDS,
}
Key = tuple[str, str]


def key_of(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def kinds_named(ending: str) -> Collection[str]:
    return {
        "bundle": ("bundle", *flow.SPECIALIST_BUNDLES),
        "model": MODEL_KINDS,
        "heldout": ("heldout_data",),
        "unseen": ("heldout_data",),
    }.get(ending, (ending,))


def same_ref(value: Any) -> str:
    text = str(value or "").strip()
    with contextlib.suppress(OSError):
        path = Path(text).expanduser()
        if text and path.exists():
            return str(path.resolve())
    return text


def valid_scope(scope: Any) -> str:
    try:
        return stages.validate_acl_scope(str(scope))
    except ValueError as exc:
        raise ActuatorRefusal(str(exc), code="refused") from None


def kind_on_disk(path: Path, default: str = "merged") -> str:
    manifest = flow.read_json(path / "bundle_manifest.json") or {}
    declared = manifest.get("kind")
    for kind in flow.HEADS:
        mark = "cartridge.safetensors" if kind == "cartridge" else f"{kind}_config.json"
        if kind == declared or (path / mark).is_file():
            return f"{kind}_bundle"
    if path.suffix.lower() == ".gguf" and not path.is_dir():
        return "gguf"
    if (path / "adapter_config.json").is_file() or path.name == flow.EXPORT_ADAPTER_DIR:
        return "adapter"
    if (path / "config.json").is_file():
        return "merged"
    return "bundle" if manifest else default


@dataclass
class Options:
    out_dir: str | None = None
    overwrite: bool = False
    resume: bool = False
    resume_from: str | None = None
    dry_run: bool = False
    verbose: bool = False
    new_run_id: str | None = None
    strict_gate: bool = False
    export_anyway: bool = False
    gpus: int | None = None
    export_mode: str | None = None
    calibration_data: str | None = None
    eval_data: str | None = None
    reflection_model: str | None = None
    reflection_api_base: str | None = None
    llm_url: str | None = None
    guard_url: str | None = None
    rollout_runner: Any = None
    reflection_lm_fn: Any = None
    proposer_fn: Any = None
    continuation_verifier: Any = None
    rewriter_fn: Any = None
    semantic_floor_guard: Any = None
    dev_evaluator: Any = None


_THIS_CALL = ("out_dir", "overwrite", "resume", "resume_from", "dry_run", "verbose", "new_run_id")
SAVED_OPTIONS = tuple(
    f.name for f in dataclasses.fields(Options) if f.name not in _THIS_CALL and f.type != "Any"
)


@dataclass(frozen=True)
class Artifact:
    kind: str
    path: Path | None = None
    name: str = ""
    step_id: str = ""
    acl: str | None = None
    run_dir: Path | None = None
    peft: Path | None = None
    source_16bit: str | None = None
    pre_prune: str | None = None
    calibration: str | None = None
    reasoning: dict[str, Any] | None = None
    parents: tuple[Key, ...] = ()
    holds: tuple[Key, ...] = ()
    scored: tuple[Key, ...] = ()
    obj: Any = None

    @property
    def ref(self) -> str:
        return self.name or str(self.path or "")

    @property
    def key(self) -> Key:
        return (self.step_id, self.kind) if self.step_id else ("", same_ref(self.ref))

    @property
    def unproven(self) -> bool:
        return getattr(self.obj, "promoted", True) is False

    def makes(self, kind: str, path: Path, **changes: Any) -> Artifact:
        return Artifact(kind, path, run_dir=self.run_dir, pre_prune=self.pre_prune, **changes)


@dataclass
class Outcome:
    made: Sequence[Artifact] = ()
    metrics: Mapping[str, Any] = field(default_factory=dict)
    gate: GateVerdict | None = None
    train_gate: GateVerdict | None = None
    sections: Mapping[str, Any] = field(default_factory=dict)
    kind: str | None = None
    path: Path | None = None
    receipt: Path | None = None
    status: str = "ok"
    stage: str | None = None
    detail: str = ""
    error: str | None = None

    def __post_init__(self) -> None:
        if self.made and self.kind is None:
            self.kind = self.made[-1].kind
            self.path = self.path or self.made[-1].path


@dataclass
class Run:
    pipeline: PipelineRecipe
    steps: list[StepSpec]
    dir: Path
    opts: Options
    vllm: str | None = None
    resume_from: Path | None = None
    effort: str | None = None
    index: int = 0
    made: list[Artifact] = field(default_factory=list)
    results: list[StepExecutionResult] = field(default_factory=list)
    stages: list[flow.StageRecord] = field(default_factory=list)
    status: list[dict[str, Any]] = field(default_factory=list)
    digests: dict[str, dict[str, Any]] = field(default_factory=dict)
    baseline: str | None = None
    reference_16bit: str | None = None
    vocab_trim: dict[str, Any] | None = None
    kept_token_ids: list[int] | None = None
    test_reads: int = 0
    gates: list[tuple[str, GateVerdict]] = field(default_factory=list)
    train_gates: list[tuple[str, GateVerdict]] = field(default_factory=list)
    sections: dict[str, Any] = field(default_factory=dict)
    used: list[Artifact] = field(default_factory=list)
    started: float = 0.0

    _SAVED = (
        "baseline",
        "reference_16bit",
        "vocab_trim",
        "kept_token_ids",
        "test_reads",
        "gates",
        "train_gates",
        "sections",
    )

    def __post_init__(self) -> None:
        self.reference_16bit = self.reference_16bit or self.pipeline.model
        if not self.status:
            self.status = [
                StepExecutionResult(s.id, s.kind, "pending").to_dict() for s in self.steps
            ]

    @property
    def earlier(self) -> list[StepSpec]:
        return self.steps[: self.index]

    @property
    def later(self) -> list[StepSpec]:
        return self.steps[self.index + 1 :]

    @property
    def eval_data(self) -> str | None:
        return self.opts.eval_data or self.pipeline.eval_data

    @property
    def calibration_data(self) -> str | None:
        return self.opts.calibration_data or self.pipeline.calibration_data

    def latest(self, *kinds: str) -> Artifact | None:
        return next((a for a in reversed(self.made) if a.kind in kinds), None)

    @property
    def active(self) -> Artifact | None:
        return self.latest(*WEIGHT_KINDS)

    @property
    def adapter(self) -> Artifact | None:
        active = self.active
        if active and active.kind == "lora_gguf" and active.peft is not None:
            return replace(active, kind="adapter", path=active.peft)
        return active if active and active.kind == "adapter" else None

    @property
    def split(self) -> Any | None:
        made = self.latest("qualified_split")
        return made.obj if made else None

    @property
    def split_digests(self) -> dict[str, str]:
        return dict(self.split.split_digests) if self.split else {}

    def use(self, artifact: Artifact, *, keeps_scope: bool = False) -> Artifact:
        step = self.steps[self.index]
        target = self.scope(step)
        if not keeps_scope and stages.STEP_BLOCKS[step.kind].scoped and artifact.acl:
            if not stages.acl_allows_target(valid_scope(artifact.acl), target):
                raise flow.refusal(
                    step,
                    f"cannot widen {artifact.ref} ({artifact.acl!r}) to its own scope {target!r}.",
                    "acl_scope_leak",
                    source=artifact.step_id or artifact.ref,
                    source_acl_scope=artifact.acl,
                    destination_acl_scope=target,
                )
        if artifact not in self.used:
            self.used.append(artifact)
        return artifact

    def upstream(self, *steps: str) -> set[str]:
        seen: set[str] = set()
        queue = list(steps)
        while queue:
            sid = queue.pop()
            if sid not in seen:
                seen.add(sid)
                queue.extend(s or r for a in self.made if a.step_id == sid for s, r in a.parents)
        return seen

    def origin(self, key: Key) -> str:
        step = next((s for s in self.steps if s.id == key[0]), None)
        made = next((a for a in self.made if a.step_id == key[0]), None)
        if step and made and made.parents and same_model(step.kind, step.config):
            return self.origin(made.parents[0])
        return key[0] or key[1]

    def parsed(self, ref: Any) -> tuple[str, str, str]:
        ids = {s.id for s in self.steps}
        where, name, made = stages.parse_step_input_ref(ref, known_step_ids=ids) or ("", "", "")
        return where, str(name), key_of(made) if where == "step" else ""

    def sources(self, step: StepSpec) -> set[str]:
        return {n for w, n, _ in map(self.parsed, step.inputs.values()) if w == "step"}

    def of_step(self, step_id: str, kinds: Collection[str]) -> Artifact | None:
        mine = {a.kind: a for a in self.made if a.step_id == step_id}
        return next((mine[k] for k in kinds if k in mine), None)

    def at(self, ref: str | Path, *, default: str = "merged") -> Artifact:
        wanted = same_ref(ref)
        for a in reversed(self.made):
            if a.path is not None and same_ref(a.path) == wanted:
                return a
        path = Path(ref).expanduser()
        return Artifact(kind_on_disk(path, default), path, name=str(ref), acl=scope_on_disk(path))

    def resolve(
        self,
        step: StepSpec,
        key: str,
        ref: Any,
        kinds: Collection[str],
        *,
        keeps_scope: bool = False,
    ) -> Artifact:
        where, name, named = self.parsed(ref)
        if not where:
            raise flow.refusal(step, f"has an invalid input {key!r}: {ref!r}.")
        if where == "path":
            return self.use(self.at(name), keeps_scope=keeps_scope)
        found = self.of_step(name, kinds_named(named) if named else kinds)
        if found is None or found.kind not in kinds:
            wanted = " / ".join((named,) if named in kinds else kinds)
            raise flow.refusal(step, f"reads {key!r} from {ref!r}, which made no {wanted}.")
        return self.use(found, keeps_scope=keeps_scope)

    def take(
        self, step: StepSpec, kinds: Collection[str], keys: Collection[str] = ()
    ) -> Artifact | None:
        for key, ref in step.inputs.items():
            if key_of(key) in (*keys, *kinds) or self.parsed(ref)[2] in kinds:
                return self.resolve(step, key, ref, kinds)
        return None

    def source(
        self,
        step: StepSpec,
        kinds: Sequence[str],
        keys: Collection[str] = (),
        *,
        named: Any = None,
        newest: Artifact | None = None,
    ) -> Artifact | None:
        found = self.take(step, kinds, keys)
        if found is not None:
            return found
        picked = self.at(named, default=kinds[0]) if named else newest
        return picked and self.use(picked)

    def weights_16bit(self, step: StepSpec) -> Artifact:
        named = self.source(
            step, ("merged",), ("model", "source", "input"), named=step.asked("model")
        )
        if self.active and named is None and self.active.kind in ("adapter", "lora_gguf"):
            why = "needs 16-bit weights, not an unmerged adapter; add a `merge_base` step first."
            raise flow.refusal(step, why, "unmerged_adapter")
        src = named or self.latest("merged") or Artifact("merged", name=self.pipeline.model or "")
        if not src.ref:
            raise flow.refusal(step, "has no 16-bit model input.")
        self.set_baseline(src.ref)
        return self.use(src)

    def data_input(self, step: StepSpec, *, calibration: bool = False) -> str | None:
        keys = ("dataset", "data", "calibration_data") if calibration else ("dataset", "data")
        found = self.take(step, DATA_KINDS, keys)
        return str(found.path) if found else None

    def dataset(self, raw: Any, *, keeps_scope: bool = False) -> str:
        text = str(raw or "").strip()
        if text not in PREPARED_DATA:
            return text
        made = self.latest(PREPARED_DATA[text][0])
        if made is None:
            owner = placeholder_owner(text)
            raise flow.FlowError(f"dataset={text!r} requires a prior {owner} step.")
        self.use(made, keeps_scope=keeps_scope)
        return f"local:{made.path}" if made.kind == "synthesized_tasks" else str(made.path)

    def data_file(self, raw: Any, *, keeps_scope: bool = False) -> str | None:
        text = self.dataset(raw, keeps_scope=keeps_scope)
        if text.startswith("example:") or flow.looks_like_local_dataset_path(text):
            return str(flow.local_dataset_path(text))
        return text or None

    def scope(self, step: StepSpec) -> str:
        vals = (step.stated(k) for k in ("target_acl_scope", "output_acl_scope", "acl_scope"))
        return valid_scope(
            next(filter(None, vals), None) or self.pipeline.effective_acl_scope(step)
        )

    def hidden_from(self, readers: str) -> dict[str, set[str]]:
        found: dict[str, set[str]] = {}
        for step in self.steps:
            stated = {**((step.recipe or {}).get("transform") or {}), **step.config}
            scopes = {str(v) for k, v in stated.items() if v and k.endswith("acl_scope")}
            scopes |= {a.acl for a in self.made if a.step_id == step.id and a.acl}
            scopes.add(self.scope(step))
            closed = {s for s in scopes if not stages.acl_allows_target(valid_scope(s), readers)}
            if closed:
                found[step.id] = closed
        return found

    def set_baseline(self, ref: str | None) -> None:
        if not ref:
            return
        if self.baseline is None:
            self.baseline = ref
            self.reference_16bit = self.reference_16bit or ref
            return
        base_repo, base_rev = hub_source(self.baseline)
        ref_repo, ref_rev = hub_source(ref)
        if not flow.is_pinned(self.baseline) and ref_repo == base_repo:
            if flow.is_pinned(ref) or (ref_rev and not base_rev):
                pinned = flow.with_revision(ref_repo, ref_rev)
                if self.reference_16bit == self.baseline:
                    self.reference_16bit = pinned
                self.baseline = pinned

    def provenance(self) -> dict[str, Any]:
        merged = self.latest("merged")
        quantized = self.latest(*flow.QUANT_KINDS)
        return {
            "behavioral_baseline": self.baseline,
            "reference_16bit": self.reference_16bit,
            "pre_prune_reference": next((a.pre_prune for a in self.made if a.pre_prune), None),
            "latest_16bit_model_path": merged and str(merged.path),
            "latest_quantized_artifact": quantized and str(quantized.path),
            "latest_quantized_format": quantized and quantized.kind,
        }

    def begin(self, index: int) -> Path:
        self.index = index
        self.started = time.perf_counter()
        self.used = []
        step = self.steps[index]
        out = self.dir / "steps" / step.id
        out.mkdir(parents=True, exist_ok=True)
        for sentinel in (flow.STOP_FILE, ".stop"):
            (out / sentinel).unlink(missing_ok=True)
        entry: dict[str, Any] = {"config": self.config_digest(step)}
        if self.resume_from is not None:
            prior = (flow.read_json(out / "step_result.json") or {}).get("step_config_sha256")
            if isinstance(prior, str):
                entry["prior"] = prior
        self.digests[step.id] = entry
        self._write_status(index, StepExecutionResult(step.id, step.kind, "running").to_dict())
        flow.emit_progress(self.dir, step.kind, "started")
        return out

    def finish(self, outcome: Outcome) -> None:
        step = self.steps[self.index]
        ok = outcome.status == "ok"
        parents = tuple(a.key for a in self.used)
        for made in outcome.made if ok else ():
            acl = made.acl or (self.scope(step) if stages.STEP_BLOCKS[step.kind].scoped else None)
            self.made.append(replace(made, name="", step_id=step.id, acl=acl, parents=parents))
            if made.kind == "merged":
                self.reference_16bit = str(made.path)
        if outcome.gate is not None:
            self.gates.append((step.id, outcome.gate))
        if outcome.train_gate is not None:
            self.train_gates.append((step.id, outcome.train_gate))
        self.sections[step.id] = outcome.sections
        dt = time.perf_counter() - self.started
        args = (
            outcome.kind,
            outcome.path,
            outcome.receipt,
            dict(outcome.metrics),
            dt,
            outcome.error,
        )
        res = StepExecutionResult(step.id, step.kind, outcome.status, *args)
        self.results.append(res)
        detail = outcome.detail or outcome.error or res.kind
        self.stages.append(
            flow.StageRecord(res.step_id, outcome.stage or outcome.status, dt, detail)
        )
        entry = res.to_dict()
        if ok:
            entry["resume_state"] = self._snapshot(step, res)
        self._write_status(self.index, entry)
        flow.emit_progress(self.dir, step.kind, "done")

    def told(self, *without: str) -> dict[str, Any]:
        return functools.reduce(
            _merged, (v for k, v in self.sections.items() if k not in without), {}
        )

    def mark_rest(self, start: int, status: str, reason: str, detail: str) -> None:
        for i, step in enumerate(self.steps[start:], start):
            res = StepExecutionResult(step.id, step.kind, status, error=reason)
            self.results.append(res)
            self.stages.append(flow.StageRecord(res.step_id, status, 0.0, detail))
            self._write_status(i, res.to_dict())

    def _write_status(self, index: int, entry: dict[str, Any]) -> None:
        target = self.dir / "steps" / self.steps[index].id / "step_result.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry["status"] == "ok":
            flow.write_digested(target, entry)
        else:
            target.with_name(target.name + ".sha256").unlink(missing_ok=True)
            flow.write_json(target, entry)
        self.status[index] = {k: v for k, v in entry.items() if k != "resume_state"}
        flow.write_json(self.dir / STEPS_FILE, self.status)

    def config_digest(self, step: StepSpec) -> str:
        roots = [r.expanduser().resolve() / "steps" for r in (self.dir, self.resume_from) if r]
        inputs = {
            "model": self.pipeline.model,
            **(
                {"calibration": self.calibration_data}
                if step.kind in _OPTION_KINDS["calibration_data"]
                else {}
            ),
            **({"eval": self.eval_data} if step.kind in _OPTION_KINDS["eval_data"] else {}),
            **step.model_dump(mode="json", include={"inputs", "config", "recipe"}),
        }
        files = [
            [label, str(path), _fingerprint(path)]
            for label, path in flow.local_paths("input", inputs)
            if not any(path.is_relative_to(root) for root in roots)
        ]
        uses_server = step.kind in _SERVER_KINDS
        options = {
            k: getattr(self.opts, k) for k in SAVED_OPTIONS if step.kind in _OPTION_KINDS.get(k, ())
        }
        body = {
            "kind": step.kind,
            "inputs": inputs,
            "files": files,
            "acl_scope": self.pipeline.effective_acl_scope(step),
            "seed": self.pipeline.run.seed,
            "harness": [self.pipeline.harness, dict(self.pipeline.harness_versions)],
            "options": options,
            "server": (os.environ.get("ACTUATOR_LLM_URL") or bool(self.vllm))
            if uses_server
            else False,
            "injected": (self.opts.rollout_runner is not None) if uses_server else False,
            "earlier": [self.digests.get(s.id) for s in self.steps[: self.steps.index(step)]],
        }
        return (
            "sha256:"
            + hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        )

    def _snapshot(self, step: StepSpec, result: StepExecutionResult) -> dict[str, Any]:
        mine = [a for a in self.made if a.step_id == step.id]
        measured = (result.metrics.get("measurement_files") or {}).values()
        out = self.dir / "steps" / step.id
        paths = (result.artifact_path, *(a.path for a in mine), *measured)
        sums = {str(p): flow._compute_artifact_digest(str(p), out) for p in paths if p}
        self.digests[step.id]["artifacts"] = sorted(str(d) for d in sums.values())
        return {
            **self.digests[step.id],
            "paths": sums,
            "made": _pack(mine),
            "result": _pack(result),
            "run": _pack({name: getattr(self, name) for name in self._SAVED}),
        }

    def restore(self, source: Path) -> int:
        """Restore verified completed steps from ``source`` (current or v0.4.0 format)."""
        for i, step in enumerate(self.steps):
            record = source / "steps" / step.id / "step_result.json"
            doc = flow.read_digested(record) or {}
            saved = doc.get("resume_state")
            ok = doc.get("status") == "ok" and (doc.get("step_id"), doc.get("kind")) == (
                step.id,
                step.kind,
            )
            if not ok or not isinstance(saved, Mapping):
                return i
            if "result" in saved:
                done = self._restore_native(step, source, record, doc, saved)
            elif "step_config_sha256" in saved:
                done = self._restore_prior(step, source, record, doc, saved)
            else:
                return i
            if done is None:
                return i
            res, note, entry = done
            if self.opts.verbose:
                print(f"[actuator] step {step.id} ({step.kind}) {note}")
            self.results.append(res)
            self.stages.append(flow.StageRecord(step.id, "resumed", 0.0, note))
            self._write_status(i, dict(entry))
        return len(self.steps)

    def _restore_native(
        self,
        step: StepSpec,
        source: Path,
        record: Path,
        doc: Mapping[str, Any],
        saved: Mapping[str, Any],
    ) -> tuple[StepExecutionResult, str, Mapping[str, Any]] | None:
        sums = (saved.get("paths") or {}).items()
        same_cfg = saved.get("config") == self.config_digest(step)
        if not same_cfg or not all(
            flow._compute_artifact_digest(str(_saved_path(p, source) or p), record.parent) == d
            for p, d in sums
        ):
            return None
        if source.resolve() != self.dir.resolve():
            doc = self._brought(doc, source)
            saved = doc["resume_state"]
        self.made.extend(_unpack(saved["made"], source))
        for name, value in _unpack(saved["run"], source).items():
            if name == "reference_16bit" and isinstance(value, str):
                found = _saved_path(value, source)
                if found is not None and found.exists():
                    value = str(found)
            setattr(self, name, value)
        self.digests[step.id] = {k: saved[k] for k in ("config", "artifacts")}
        return _unpack(saved["result"], source), f"resumed from {record.parent.name}", doc

    def prior_step_matches(
        self, step: StepSpec, prov_sha: Any = None, *, source: Path | None = None
    ) -> bool:
        """Whether a saved v0.4.0 step or provenance record matches this migrated step."""
        root = source or self.resume_from
        if root is None:
            return False
        if prov_sha is not None:
            res = flow.read_json(root / "steps" / step.id / "step_result.json") or {}
            rec = self.digests.get(step.id, {}).get("prior") or res.get("step_config_sha256")
            ok_sha = isinstance(prov_sha, str) and prov_sha.startswith("sha256:")
            if not ok_sha or (rec and rec != prov_sha):
                return False
        if root.resolve() != self.dir.resolve():
            opts = flow.read_json(root / OPTIONS_FILE) or {}
            if any(
                getattr(self.opts, k) != opts[k]
                for k in SAVED_OPTIONS
                if k != "export_anyway" and k in opts
            ):
                return False
        files = (flow.PIPELINE_RECIPE_FILE, "steps_pipeline.yaml")
        saved = next((root / n for n in files if (root / n).is_file()), None)
        if saved is None:
            return (root / STEPS_FILE).is_file()
        try:
            prior = stages.load_pipeline_document(saved)
        except (ActuatorRefusal, ValueError, OSError):
            return False
        prev = next(
            (s for s in prior.enabled_steps() if (s.id, s.kind) == (step.id, step.kind)), None
        )
        return prev is not None and _prior_sig(prior, prev) == _prior_sig(self.pipeline, step)

    def _restore_prior(
        self,
        step: StepSpec,
        source: Path,
        record: Path,
        doc: Mapping[str, Any],
        saved: Mapping[str, Any],
    ) -> tuple[StepExecutionResult, str, Mapping[str, Any]] | None:
        from actuator.actuators.quantize import is_hub_repo_id

        acl = saved.get("acl_scope")
        if acl != self.scope(step) or not self.prior_step_matches(step, source=source):
            return None
        art = _saved_path(doc.get("artifact_path"), source, saved.get("canonical_artifact_path"))
        checks = [(None, doc.get("artifact_path"), art, saved.get("artifact_digest"), True)]
        groups = (
            ("step_artifacts", "step_artifact_digests", True),
            ("eval_measurement_files", "eval_measurement_digests", False),
        )
        for grp, dig, hub in groups:
            sums = saved.get(dig) or {}
            for k, raw in (saved.get(grp) or {}).items():
                checks.append((k if hub else None, raw, _saved_path(raw, source), sums.get(k), hub))
        resolved: dict[str, Path] = {}
        for k, raw, path, exp, hub in checks:
            if not raw or (hub and is_hub_repo_id(str(raw))):
                continue
            if not (path and path.exists()):
                return None
            if flow._compute_artifact_digest(str(path), record.parent) != exp:
                return None
            if k is not None:
                resolved[str(k)] = path
        pctx = saved.get("pipeline_context") or {}
        self.set_baseline(pctx.get("behavioral_baseline"))
        self.reference_16bit = str(pctx.get("reference_16bit") or self.reference_16bit)
        if saved.get("vocab_trim"):
            self.vocab_trim = dict(saved["vocab_trim"])
        if saved.get("vocab_trim_keep_ids"):
            self.kept_token_ids = list(saved["vocab_trim_keep_ids"])
        self.test_reads = max(self.test_reads, int(saved.get("test_reads") or 0))
        run_dir = _saved_path(saved.get("originating_run_dir"), source) or record.parent
        peft = _saved_path(saved.get("peft_adapter_path"), source)
        fallback = [(str(doc["artifact_kind"]), art)] if doc.get("artifact_kind") and art else []
        items = list(resolved.items()) or fallback
        unseen = run_dir / "data" / "unseen.jsonl"
        if unseen.is_file() and unseen.stat().st_size > 0 and "heldout_data" not in resolved:
            items.insert(0, ("heldout_data", unseen))
        meta = {
            "step_id": step.id,
            "acl": str(acl),
            "run_dir": run_dir,
            "source_16bit": saved.get("source_reference_16bit"),
            "pre_prune": pctx.get("pre_prune_reference"),
            "calibration": saved.get("calibration_data"),
            "reasoning": saved.get("trained_reasoning"),
        }
        for ak, ap in items:
            self.made.append(Artifact(ak, ap, peft=peft if ak == "lora_gguf" else None, **meta))
            if ak == "merged":
                self.reference_16bit = str(ap)
        receipt = _saved_path(doc.get("receipt_path"), source)
        step_gate = gate_from_receipt(flow.read_json(receipt)) if receipt else None
        if step_gate is not None:
            bucket = self.train_gates if step.kind in stages.TRAINING_RECIPE_KINDS else self.gates
            bucket.append((step.id, step_gate))
        metrics = dict(doc.get("metrics") or {})
        dt = float(doc.get("elapsed_s") or 0.0)
        res = StepExecutionResult(
            step.id, step.kind, "ok", doc.get("artifact_kind"), art, receipt, metrics, dt
        )
        self.digests[step.id] = {"config": self.config_digest(step)}
        upgraded = {**res.to_dict(), "resume_state": self._snapshot(step, res)}
        if source.resolve() != self.dir.resolve():
            upgraded = self._brought(upgraded, source)
        return res, f"resumed from v0.4.0 {record.parent.name}", upgraded

    def _brought(self, value: Any, source: Path) -> Any:
        if isinstance(value, dict):
            return {self._brought(k, source): self._brought(v, source) for k, v in value.items()}
        if isinstance(value, list):
            return [self._brought(v, source) for v in value]
        if not isinstance(value, str):
            return value
        root = source.resolve()
        path = _saved_path(value, root)
        if path is None or not path.is_file():
            return value
        found = path.resolve()
        if not found.is_relative_to(root):
            return value
        target = self.dir / found.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        for name in (found.name, f"{found.name}.sha256"):
            if found.with_name(name).is_file():
                shutil.copy2(found.with_name(name), target.with_name(name))
        return str(target)


def _prior_sig(p: PipelineRecipe, s: StepSpec) -> tuple[Any, ...]:
    return (
        same_ref(p.model),
        p.run,
        p.harness,
        p.harness_versions,
        p.effective_acl_scope(s),
        s.inputs,
        s.config,
        s.recipe,
    )


def _saved_path(raw: Any, source: Path, canon: Any = None) -> Path | None:
    if isinstance(canon, str) and canon.startswith("run://"):
        cand = source / canon.removeprefix("run://")
        if cand.exists():
            return cand
    text = str(raw or "").strip()
    if not text:
        return None
    path = Path(text)
    if not path.exists():
        tail = text.split("/steps/", 1)[1] if "/steps/" in text else text.removeprefix("steps/")
        if tail != text and (source / "steps" / tail).exists():
            return source / "steps" / tail
    return path


def _merged(old: Any, new: Any) -> Any:
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        return {**old, **{k: _merged(old.get(k), v) for k, v in new.items()}}
    if isinstance(old, list) and isinstance(new, list):
        return [*old, *(v for v in new if v not in old)]
    return old if new is None else new


def _fingerprint(path: Path) -> Any:
    try:
        inside = sorted(path.rglob("*")) if path.is_dir() else [path]
        files = [
            (p, p.stat())
            for p in inside
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
        ]
    except OSError:
        return None
    if len(files) <= 2000 and sum(s.st_size for _, s in files) <= _HASH_LIMIT:
        if path.is_file():
            return digest_file(path)
        manifest = {p.relative_to(path).as_posix(): digest_file(p) for p, _ in files}
        return "sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return [[p.relative_to(path).as_posix(), s.st_size, s.st_mtime_ns] for p, s in files]


def _pack(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        body = {f.name: _pack(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return {**body, "$": f"{type(value).__module__}:{type(value).__qualname__}"}
    if isinstance(value, Path):
        return {"$": "path", "value": str(value)}
    if isinstance(value, tuple):
        return {"$": "tuple", "value": [_pack(v) for v in value]}
    if isinstance(value, Mapping):
        return {str(k): _pack(v) for k, v in value.items()}
    if isinstance(value, (list, set, frozenset)):
        return [_pack(v) for v in value]
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)


def _unpack(value: Any, source: Path | None = None) -> Any:
    if isinstance(value, list):
        return [_unpack(v, source) for v in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("$")
    body = {k: _unpack(v, source) for k, v in value.items() if k != "$"}
    if kind is None:
        return body
    if kind == "path":
        return (_saved_path(body["value"], source) if source else None) or Path(body["value"])
    if kind == "tuple":
        return tuple(body["value"])
    module, _, name = kind.partition(":")
    if not module.startswith(("actuator.harness.", "actuator.recipes.", "actuator.audit.")):
        raise flow.FlowError(f"A saved step names an unexpected type {kind!r}.")
    cls = getattr(importlib.import_module(module), name)
    return cls(**{f.name: body[f.name] for f in dataclasses.fields(cls) if f.name in body})


def gate_verdict(status: str, verdict: str, reason: str, **fields: Any) -> GateVerdict:
    base = {"certified": False, "blocks_export": False, "tolerance": 0.0, "checks": (), **fields}
    base["checks"] = tuple(base["checks"])
    return GateVerdict(status=status, verdict=verdict, reason=reason, **base)


def gate_check(probe: str, verdict: str, reason: str, **scores: float) -> GateCheck:
    final = 1.0 if verdict in ("held", "passed") else 0.0
    delta = -1.0 if verdict == "regressed" else 0.0
    return GateCheck(
        probe=probe,
        verdict=verdict,
        reason=reason,
        **{"reference": 1.0, "final": final, "delta": delta, **scores},
    )


def gate_from_receipt(receipt: Mapping[str, Any] | None) -> GateVerdict | None:
    """Reconstruct a ``GateVerdict`` from a step receipt when the step actually evaluated."""
    from actuator.eval.paired import _recorded_gate

    raw = (receipt or {}).get("ship_gate")
    if (
        not isinstance(raw, Mapping)
        or raw.get("status") in (None, "", "not_applicable")
        or raw.get("verdict") == "not_evaluated"
    ):
        return None
    defaults = {"certified": False, "blocks_export": False, "reason": "", "checks": ()}
    return _recorded_gate({"ship_gate": {**defaults, **raw}})


def evidence_bundles(
    claims: Sequence[tuple[str, Path, Sequence[Path], Mapping[str, Any]]],
) -> list[EvidenceBundle]:
    out = []
    for claim, root, files, comp in claims:
        kept = [p for p in files if p.is_file()]
        if kept:
            out.append(bundle_for(claim, root=root, artifacts=kept, comparison=comp))
    return out


def seal_receipt(
    run_dir: Path,
    *,
    gate: GateVerdict,
    stages: Sequence[flow.StageRecord],
    artifact: Path | None = None,
    failed: bool = False,
    sections: Mapping[str, Any] | None = None,
    traded: Mapping[str, Any] | None = None,
    verbose: bool = False,
    **facts: Any,
) -> flow.PipelineResult:
    doc = build_receipt(gate=gate, stages=[s.as_dict() for s in stages], **facts)
    doc["traded"].update(traded or {})
    doc.update({name: value for name, value in (sections or {}).items() if value})
    written = write_receipt(run_dir, doc)
    if verbose:
        print("\n".join(render_receipt(doc, verbose=True)))
    code = flow.EXIT_BLOCKED if failed or gate.blocks_export else flow.EXIT_OK
    return flow.PipelineResult(run_dir, str(gate.verdict), written, artifact, code, doc)
