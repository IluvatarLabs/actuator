# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What a job's folder says: how far it got, how it ended, and what it made that can be trusted."""

from __future__ import annotations

import functools
import importlib.util
import json
import logging
import os
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from actuator.actuators._quantize_source import _holds_model, kept_model
from actuator.audit import summary as audit
from actuator.audit.evidence import digest_problems, submap
from actuator.audit.report import read_bundle, read_pipeline_receipt, read_report
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import read_json as read_object
from actuator.io.logs import latest, position, run_logs
from actuator.io.safe_tree import check_regular_dir, scan_regular_tree, verify_manifest_files
from actuator.recipes.planner.roundtrip import step_enabled

Payload = dict[str, Any]
logger = logging.getLogger(__name__)
CONVERT_PROGRESS = "progress.jsonl"
PIPELINE_FILES = ("pipeline.yaml", "steps_pipeline.yaml")
_STEPS = "pipeline_steps.json"
_STEP_STATES = {
    **{"failed": "failed", "resumed": "resumed", "stopped": "stopped", "skipped": "stopped"},
    **{"ok": "done", "done": "done", "completed": "done", "running": "running"},
}
_MAX_DIFF = 256 * 1024
_PATCH_RECORDS = ("manifest.json", "patch_metadata.json")
_HARNESS_KINDS = ("bundle", "harness_patch")
_NO_DIGESTS = (
    "This harness patch was created without per-file SHA-256 digests and cannot be downloaded as "
    "a verified archive."
)
_HARNESS_OUTCOMES = {"improved": "better", "regressed": "worse", "tied": "same"}
_WORSE = frozenset({"regressed", "blocked", "generation_warning"})
_ADVICE = re.compile(r"Export proceeds so you can inspect the artifact; pass --strict-gate[^.]*\.")
_FLAG = re.compile(r"(?<![\w-])--[a-z]")
_REWARDS = ("reward_mean", "reward_std", "reward_min", "reward_max", "gen_len_mean", "eval_reward")
_AUDITS = (
    "safety_audit",
    "behavioral_audit",
    "rl_integrity",
    "epistemic",
    "redteam",
    "surgery",
    "training_summary",
)
_CONVERT_CHECKS = (
    ("chat", "chat_check.json", "skip_chat_check"),
    ("long_context", "niah_report.json", "skip_niah"),
    ("verdict", "against-1/receipt.json", "skip_judge"),
)
_CHECK_NAMES = {
    "chat check": "chat",
    "long-context check": "long_context",
    "paired verdict": "verdict",
}
_UNVERIFIED = {"ok": False, "outcome": "unverified", "counts": None}
_seen: dict[Path, tuple[list[Path], list[Any], Payload]] = {}


def read_json(path: Path) -> Payload:
    """The JSON object in ``path``; empty when it is missing, unreadable or something else."""
    return read_object(path) or {}


def part(obj: Any, key: str) -> Payload:
    return dict(submap(obj, key))


def _size(path: Path) -> int | None:
    try:
        if not path.is_dir():
            return path.stat().st_size
        inside = (p for p in path.rglob("*") if not p.is_symlink() and p.is_file())
        return sum(p.stat().st_size for p in inside)
    except OSError:
        return None


def _in(report: Path, raw: Any) -> Path | None:
    return report / Path(raw).expanduser() if isinstance(raw, str) and raw else None


def worse(gate: Any) -> bool:
    return isinstance(gate, dict) and gate.get("status") in _WORSE


def gate_words(reason: str) -> str:
    """A gate's reason without the terminal flags it may advise."""
    said = _ADVICE.sub("It can still be exported, so you can try it.", reason)
    return " ".join(s for s in re.split(r"(?<=\.)\s+", said) if not _FLAG.search(s))


def _evidence(document: Mapping[str, Any]) -> Iterator[Any]:
    """Every file a receipt rests on, each with its recorded digest."""
    for bundle in audit._evidence_bundles(document):
        if isinstance(bundle, str):
            raise ValueError(bundle)
        yield from filter(None, (bundle.run_record, *bundle.artifacts))


def _facts(report: Path) -> tuple[list[Path], Payload]:
    """The files the folder's record rests on, and what the record says once they all verify."""
    rests: list[Path] = []
    try:
        if not (report / "receipt.json").is_file():
            from actuator.search.document import read_search

            listed = part(read_json(report / "search.json"), "evidence").get("artifacts") or ()
            rests = [report / a["path"] for a in listed]
            found = read_search(report)
            status = found.get("status")
            if found["integrity_problems"]:
                return rests, _UNVERIFIED
            return rests, {"ok": True, "outcome": status, "counts": None}
        read = read_report(report)
        if read.kind == "pipeline":
            stages = [s["receipt_path"] for s in read.document["stages"] if s.get("receipt_path")]
            rests = [report / f"{p}{end}" for p in stages for end in ("", ".sha256")]
        else:
            rests = [report / item.path for item in _evidence(read.document)]
        if read.problems:
            return rests, _UNVERIFIED
        if read.kind == "pipeline":
            return rests, {"ok": True, "outcome": "completed", "counts": None}
        return rests, audit.summarize_receipt(read.document).studio_facts()
    except Exception as exc:
        logger.debug("the record in %s does not verify: %s", report, exc)
        return rests, _UNVERIFIED


def _stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_size, found.st_mtime_ns, found.st_ino


def verified(report: Path) -> Payload | None:
    """The verified facts of a finished run, re-read only when a file they rest on changed."""
    names = ("receipt.json", "search.json")
    if not any((report / name).is_file() for name in names):
        return None
    known = _seen.get(report)
    if known is None or [_stamp(p) for p in known[0]] != known[1]:
        rests, facts = _facts(report)
        files = [report / f"{name}{end}" for name in names for end in ("", ".sha256")] + rests
        known = _seen[report] = (files, [_stamp(p) for p in files], facts)
    return known[2]


def _sound(report: Path) -> bool:
    return (verified(report) or _UNVERIFIED)["ok"]


def _phases(folder: Path) -> list[Payload]:
    return [row for row in latest(folder / "phases.jsonl") if isinstance(row.get("phase"), str)]


def multi_step(report: Path) -> bool:
    return (report / "steps").is_dir() or (report / _STEPS).is_file()


def _logs(report: Path) -> tuple[list[Payload], list[Payload]]:
    metrics, phases = run_logs(report, "metrics.jsonl", "phases.jsonl")
    return metrics, [row for row in phases if isinstance(row.get("phase"), str)]


def _last(rows: list[Payload], key: str, read: Callable[[Any], Any]) -> Any:
    return next(
        (read(row.get(key)) for row in reversed(rows) if read(row.get(key)) is not None), None
    )


def _phase_now(phases: list[Payload]) -> str | None:
    return phases[-1]["phase"] if phases and phases[-1].get("state") == "started" else None


def stopped_at(report: Path) -> Payload | None:
    """Where a run that did not finish had got to; None when it never began."""
    metrics, phases = _logs(report)
    step, total, _ = position(metrics)
    now = _phase_now(phases)
    began = now or any(row["phase"] != "download" for row in phases)
    if step is None and not began and not completed_pipeline_steps(report):
        return None
    return {"phase": now, "step": step, "total_steps": total}


def training_ended(report: Path) -> bool:
    reached = [(row["phase"], row.get("state")) for row in _phases(report)]
    after = ("measure_trained", "save", "export")
    done = ("train", "done") in reached
    if multi_step(report):
        after = ("save", "export", "bundle")
        done = (report / "receipt.json").is_file()
    return done or any(phase in after for phase, _ in reached)


def ended(job: Payload, refusal_file: Path) -> str | None:
    """How a finished job ended, in one word."""
    if job["status"] != "finished":
        return None
    for how in ("lost", "cancelled"):
        if job.get(how):
            return how
    code = job["exit_code"]
    report = Path(job["report"])
    refused = code not in (None, 0) and refusal_file.is_file()
    if job["kind"] == "convert":
        place = convert_place(report)
        if code == 0 or (code == 2 and (report / "gates.json").is_file()):
            return "completed"
        if job.get("stop_requested") and code is not None and not 0 <= code < 128 and place:
            return "paused"
        began = place or (report / CONVERT_PROGRESS).is_file()
        return "refused" if refused and not began else "failed"
    if refused:
        return "refused" if stopped_at(report) is None else "failed"
    records = ("receipt.json", "search.json", "bundle/bundle_manifest.json")
    recorded = any((report / n).is_file() for n in records) or completed_pipeline_steps(report)
    if code != 0 and not (code in (2, 4) and recorded):
        return "failed"
    at = stopped_at(report) or {}
    reached_end = at.get("total_steps") and at["step"] >= at["total_steps"]
    early = job.get("stop_requested") and (multi_step(report) or not reached_end)
    return "stopped" if early else "completed"


def progress(report: Path) -> Payload:
    """How far a running job is, from what it has logged so far."""
    rows, phases = _logs(report)
    step, total, left = position(rows)
    phase = _phase_now(phases)
    if step is None and phase is None:
        tries = [r for r in latest(report / "events.jsonl") if audit._int(r.get("trial"))]
        if tries:
            step = max(row["trial"] for row in tries)
            total = audit._int(tries[-1].get("total_trials")) or None
            phase = "save" if total and step >= total else "search"
            if (report / "surgery_summary.json").is_file():
                phase = "measure_trained"
    own = _phases(report)
    if training_ended(report) or (step is not None and total and step >= total):
        left = None
    out: Payload = {
        "step": step,
        "total_steps": total,
        "fraction": min(1.0, max(0.0, step / total)) if step is not None and total else None,
        "loss": _last(rows, "loss", audit._num),
        "eta_seconds": left,
        "phase": phase,
        "download": {k: audit._int(own[-1].get(k)) or 0 for k in ("bytes_done", "bytes_total")}
        if _phase_now(own) == "download"
        else None,
    }
    kept = {key: _last(rows, key, audit._num) for key in _REWARDS}
    return out | {key: value for key, value in kept.items() if value is not None}


def artifact(report: Path) -> Payload | None:
    """What an export made: its one GGUF, else its folder."""
    ggufs = list(report.glob("*.gguf"))
    made = ggufs[0] if len(ggufs) == 1 else report
    if not made.exists() or not any(p.is_file() for p in report.rglob("*")):
        return None
    return {"path": str(made), "size_bytes": _size(made)}


def resume_from(job: Payload) -> Path | None:
    from actuator.cli._main import _is_pipeline_run_dir, pipeline_resume_point, resume_point

    if job["status"] != "finished" or job["kind"] not in ("train", "recipe", "resume", "pipeline"):
        return None
    report = Path(job["report"])
    try:
        if job["kind"] == "pipeline" or _is_pipeline_run_dir(report):
            pipeline_resume_point(report)
            return report
        return resume_point(report)
    except (ActuatorRefusal, OSError):
        return None


def _step_seen(folder: Path) -> tuple[float, Payload] | None:
    """One step as its own folder tells it, and when that was written."""
    step = read_json(folder / "step_result.json")
    if step:
        return (folder / "step_result.json").stat().st_mtime, step
    receipt = folder / "receipt.json"
    done = receipt.is_file()
    if not done and not any((folder / f"{n}.jsonl").is_file() for n in ("metrics", "phases")):
        return None
    return (receipt if done else folder).stat().st_mtime, {
        "step_id": folder.name,
        "kind": str(part(read_json(receipt), "run").get("transform") or "step"),
        "status": "ok" if done else "running",
        "artifact_kind": None,
        "artifact_path": None,
        "receipt_path": str(receipt) if done else None,
        "metrics": {},
        "elapsed_s": 0.0,
    }


def pipeline_steps(report: Path, facts: Payload | None = None) -> list[Payload] | None:
    """The steps a pipeline has reached: from its receipt, its own list, or the step folders."""
    if facts and not facts["ok"]:
        return None
    if facts and isinstance(facts.get("pipeline_steps"), list):
        return facts["pipeline_steps"]
    try:
        listed = json.loads((report / _STEPS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        listed = []
    listed = listed.get("steps") or [] if isinstance(listed, dict) else listed
    steps = [dict(s) for s in listed if isinstance(s, dict)]
    if steps:
        return steps
    seen = []
    for f in (report / "steps").glob("[!.]*/"):
        found = _step_seen(f)
        if found:
            seen.append(found)
    return [step for _, step in sorted(seen, key=lambda pair: pair[0])] or None


def completed_pipeline_steps(report: Path) -> list[Payload]:
    return [
        step
        for step in pipeline_steps(report) or ()
        if step.get("status") == "ok" or Path(step.get("receipt_path") or report / "-").is_file()
    ]


def pipeline_model(report: Path) -> tuple[Path, bool] | None:
    """The model a verified pipeline ended with, or the 16-bit one it exported from."""
    document = read_pipeline_receipt(report)
    if document is None or not _sound(report):
        return None
    last = _in(report, document.get("final_artifact"))
    if document.get("final_artifact_kind") in ("hf-16bit", "peft-adapter") and last:
        if _holds_model(last):
            return last, False
    base = _in(report, document.get("reference_16bit"))
    inside = base is not None and base.resolve().is_relative_to(report.resolve())
    return (base, False) if inside and _holds_model(base) else None


def _made(receipt: Mapping[str, Any]) -> tuple[Any, Any]:
    """The path and kind of what a pipeline's receipt says it delivered."""
    export = part(receipt, "export")
    path = export.get("path") if export.get("performed") else receipt.get("final_artifact")
    kind = receipt.get("artifact_kind") or export.get("mode") or receipt.get("final_artifact_kind")
    return path, kind


def pipeline_artifact(report: Path) -> Payload | None:
    if not _sound(report):
        return None
    receipt = read_json(report / "receipt.json")
    sealed = read_pipeline_receipt(report) is not None
    raw, kind = _made(receipt)
    held = part(receipt, "export").get("blocked") or kind in _HARNESS_KINDS
    if not sealed and (held or not isinstance(receipt.get("pipeline_steps"), list)):
        return None
    path = _in(report, raw)
    size = None if path is None else _size(path)
    return None if size is None else {"path": str(path), "kind": kind, "size_bytes": size}


def pipeline_plan(report: Path, *, running: bool) -> Payload | None:
    """Every step of a pipeline as it was asked for, with how far each has got."""
    recipe = next((report / n for n in PIPELINE_FILES if (report / n).is_file()), None)
    try:
        doc = yaml.safe_load(recipe.read_text(encoding="utf-8")) if recipe else None
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(doc, dict) or not (doc.get("steps") or doc.get("stages")):
        return None
    receipt = read_json(report / "receipt.json")
    ran = receipt.get("stages") or ()
    reached = {str(stage.get("stage_id")): dict(stage) for stage in ran}
    steps = receipt.get("pipeline_steps") or pipeline_steps(report) or ()
    reached |= {str(step.get("step_id")): dict(step) for step in steps}
    for name in (s.get("name") for s in ran if s.get("status") == "resumed"):
        reached.setdefault(name, {})["status"] = "resumed"
    stages = []
    asked = [step for step in doc.get("steps") or doc["stages"] if step_enabled(step)]
    for index, step in enumerate(asked, 1):
        kind = str(step.get("kind") or "")
        own = {k: v for k, v in step.items() if k not in ("id", "kind", "enabled")}
        name = str(step.get("id") or f"{index:02d}-{kind}")
        got = reached.get(name, {})
        state = _STEP_STATES.get(str(got.get("status")), "waiting")
        stages.append(
            {
                "index": index,
                "stage_id": name,
                "kind": kind,
                "config": dict(step.get("config") or own),
                "state": "stopped" if state == "running" and not running else state,
                "output_artifact": got.get("artifact_path") or got.get("output_artifact"),
                "artifact_kind": got.get("artifact_kind"),
            }
        )
    path, made = _made(receipt)
    return {
        "name": doc.get("name") or part(doc, "run").get("id"),
        **{key: doc.get(key) for key in ("model", "calibration_data", "eval_data")},
        "stages": stages,
        "final_artifact": path,
        "final_artifact_kind": made,
    }


def is_pipeline_folder(report: Path) -> bool:
    return multi_step(report) or any((report / name).is_file() for name in PIPELINE_FILES)


def quantized(report: Path, *, running: bool) -> Payload | None:
    """The newest quantized-model comparison a job wrote, once what it belongs to verifies."""
    parent = read_json(report / "receipt.json")
    if parent and not _sound(report):
        return None
    if not parent and not running and is_pipeline_folder(report):
        return None
    ran = [
        *(parent.get("stages") or ()),
        *(parent.get("pipeline_steps") or pipeline_steps(report) or ()),
    ]
    places: list[tuple[str | None, Path, Any]] = [(None, report, None)]
    for step in reversed(ran):
        name = str(step.get("step_id") or step.get("stage_id"))
        folder = report / "steps" / name if step.get("step_id") else report / name
        places.append((name, folder, step.get("artifact_path") or step.get("output_artifact")))
    for stage, folder, made in places:
        beside = _in(report, made) or folder
        for path in (folder / "quantized.json", beside / "quantized.json", beside):
            if path.name == "quantized.json" and path.is_file():
                document = read_json(path)
                problems = digest_problems(path) if document else [f"{path.name}: unreadable"]
                return {**document, "integrity_problems": problems, "stage": stage}
    return None


def kept(job: Payload) -> tuple[Path, bool] | None:
    """The model a finished job left behind, and whether its checks held it back."""
    report = Path(job["report"])
    kind = job["kind"]
    found = kept_model(report)
    if kind == "convert":
        return found and (found[0], convert_outcome(report)[0] != "passed")
    if kind.startswith("compress-") and _holds_model(report):
        return report, False
    if kind in ("pipeline", "resume") and read_pipeline_receipt(report) is not None:
        return pipeline_model(report)
    if kind == "search":
        chosen = part(part(read_json(report / "search.json"), "chosen"), "artifact").get("path")
        tried = report / str(chosen or "-")
        found = kept_model(tried.parent) if tried.is_dir() else None
        return found if found and found[0].name == tried.name else None
    export = part(read_json(report / "receipt.json"), "export")
    if kind == "abliterate" and found and (found[0] / "surgery.json").is_file():
        unexported = export.get("blocked") is False and not export.get("path")
        return (found[0], False) if unexported or not export else found
    if kind == "steer" and found is None:
        steering = ("steering.safetensors", "steering.json")
        folders = [report / "merged", report / "adapter"]
        folders += [
            f for f in (report, report / "steering") if all((f / n).is_file() for n in steering)
        ]
        ready = (f for f in folders if _holds_model(f) or (f / steering[0]).is_file())
        return next(((f, False) for f in ready), None)
    bundled = report / "bundle" / "adapter"
    if found is None and (bundled / "adapter_config.json").is_file():
        gate = part(read_json(report / "receipt.json"), "ship_gate")
        return bundled, bool(gate.get("blocks_export") or export.get("blocked"))
    return found


@functools.lru_cache(maxsize=64)
def _convert_args(command: tuple[str, ...]) -> Any:
    from actuator.server.jobs.kinds import parse_argv

    try:
        return parse_argv(list(command[3:]))
    except ActuatorRefusal:
        return None


def convert_gates(report: Path) -> Payload | None:
    gates = read_json(report / "gates.json")
    return gates if isinstance(gates.get("blocked"), list) else None


def convert_place(report: Path) -> Payload | None:
    """Where a conversion last saved its place, if it did."""
    from actuator.doors.convert import read_checkpoint_state

    saved = (read_checkpoint_state(report / f"checkpoint{end}") for end in ("", ".tmp", ".old"))
    return next(filter(None, saved), None)


def convert_resumable(job: Payload) -> bool:
    report = Path(job["report"])
    stopped = job["status"] == "finished" and job["kind"] == "convert"
    return stopped and not (report / "gates.json").is_file() and convert_place(report) is not None


def convert_outcome(
    report: Path,
) -> tuple[str | None, list[str] | None, Payload | None]:
    """Whether a conversion passed its checks, which held it back, and its verdict's facts."""
    against = verified(report / "against-1")
    if against and not against["ok"]:
        return "unverified", None, against
    gates = convert_gates(report)
    if gates is None:
        return None, None, against
    held = [_CHECK_NAMES.get(str(name), str(name)) for name in gates["blocked"]]
    found = kept_model(report)
    return "blocked" if held or (found and found[1]) else "passed", held, against


@functools.cache
def _kernels() -> dict[str, bool]:
    names = {"convolution": "causal_conv1d", "attention": "fla"}
    return {name: importlib.util.find_spec(module) is not None for name, module in names.items()}


def _convert_plan(args: Any) -> list[Payload]:
    from actuator.doors.convert import PRESETS, parse_tokens

    plan = []
    preset = PRESETS.get(getattr(args, "preset", None), {})
    for stage in ("stage1", "stage2", "chat"):
        asked = getattr(args, f"{stage}_tokens", None)
        try:
            tokens = (
                preset.get(f"{stage}_tokens", 0) if asked is None else parse_tokens(asked, stage)
            )
        except ActuatorRefusal:
            return []
        if preset and tokens > 0:
            plan.append({"stage": stage, "tokens": int(tokens)})
    return plan


def _convert_where(job: Payload) -> Payload:
    """How far a conversion is: its stage, its place in the whole plan, and what is left to do."""
    report = Path(job["report"])
    args = _convert_args(tuple(job["command"]))
    plan = _convert_plan(args)
    rows = [r for r in latest(report / CONVERT_PROGRESS) if isinstance(r.get("step"), int)]
    last = rows[-1] if rows else {}
    began = datetime.fromisoformat(job["started_at"]).timestamp() if job.get("started_at") else None
    logged = ("stage_index", "step", "steps", "tokens", "stage_tokens", "tokens_per_second")
    where: Payload = {
        "plan": plan,
        "stage": last.get("stage"),
        "stages": audit._num(last.get("stages")) or len(plan) or None,
        "fraction": None,
        "fresh": bool(rows) and (began is None or (audit._num(last.get("time")) or 0) >= began),
        "checking": None,
        "kernels": _kernels(),
        **{key: audit._num(last.get(key)) for key in (*logged, "memory_gib", "loss")},
        "stage_eta_seconds": audit._num(last.get("eta_s")),
        "run_eta_seconds": audit._num(last.get("run_eta_s")),
    }
    stages = [p["stage"] for p in plan]
    if where["stage"] in stages and where["tokens"] is not None:
        at = stages.index(where["stage"])
        sizes = [p["tokens"] for p in plan]
        sizes[at] = where["stage_tokens"] or sizes[at]
        where["fraction"] = min(1.0, (sum(sizes[:at]) + where["tokens"]) / sum(sizes))
    if (report / "convert_manifest.json").is_file():
        left = (
            name
            for name, file, skip in _CONVERT_CHECKS
            if not getattr(args, skip, False) and not (report / file).is_file()
        )
        where["checking"] = next(left, "finishing")
    elif stages and where["stage"] == stages[-1] and None not in (where["step"], where["steps"]):
        where["checking"] = "saving" if where["step"] >= where["steps"] else None
    return where


@dataclass
class Patch:
    """A harness patch folder: its files, what its own record says, and what is wrong with it."""

    files: dict[str, Payload] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    about: Payload = field(default_factory=dict)
    sealed: bool = True
    """Whether its files' digests are on record; runs before v0.3.6 kept none."""


def _inspect_patch(report: Path, folder: Path) -> Patch:
    """Every file must be one the run's receipt rests on, or be listed by a record of the patch
    that the receipt rests on (by any record, in a run that has no receipt)."""
    root, wrong = check_regular_dir(folder, label="harness_patch", within_root=report)
    if root is None:
        return Patch(problems=[wrong or f"Missing harness_patch directory: {folder}."])
    files, problems = scan_regular_tree(
        folder, root, label="harness_patch", compute_sha256=True, validate_paths=True
    )
    receipt = read_json(report / "receipt.json")
    sealed = {}
    try:
        for item in _evidence(receipt) if receipt else ():
            sealed[(report / item.path).resolve()] = str(item.sha256).removeprefix("sha256:")
    except (ValueError, TypeError, AttributeError) as exc:
        return Patch(files, [f"Could not verify harness_patch receipt evidence: {exc}"])
    vouched = {name for name, has in files.items() if sealed.get(root / name) == has["sha256"]}
    on_record = bool(vouched.difference(_PATCH_RECORDS))
    about = {}
    for name in _PATCH_RECORDS:
        if name in files and (name in vouched or not receipt):
            record = read_json(folder / name)
            covered, wrongs = verify_manifest_files(
                part(record, "files"), files, forbidden_names=_PATCH_RECORDS, label=name
            )
            problems += wrongs
            on_record |= "files" in record
            vouched |= {name, *covered}
            about = about or record
    extra = sorted((files.keys() if on_record else files.keys() & _PATCH_RECORDS) - vouched)
    problems += [f"No record of the run covers harness_patch/{name}" for name in extra]
    if not on_record:
        files = {name: {**has, "sha256": ""} for name, has in files.items()}
    return Patch(files, problems if files else ["harness_patch holds no files."], about, on_record)


def verify_harness_patch_dir(report: Path, folder: Path) -> tuple[bool, list[str]]:
    """Whether a patch folder can be sent, else why not."""
    patch = _inspect_patch(report, folder)
    wrong = patch.problems or ([] if patch.sealed else [_NO_DIGESTS])
    return not wrong, wrong


def _listed(files: Mapping[str, Any]) -> list[Payload]:
    return [
        {"path": name, "size_bytes": about.get("bytes") or 0, "sha256": about.get("sha256") or ""}
        for name, about in sorted(files.items())
    ]


def _diff_text(folder: Path, about: Mapping[str, Any]) -> str:
    """A patch as text, up to the size the app shows."""
    if not (folder / "patch.diff").is_file():
        return str(about.get("diff_text") or "")[:_MAX_DIFF]
    with (folder / "patch.diff").open("rb") as text:
        shown = text.read(_MAX_DIFF).decode("utf-8", "replace")
        return shown + ("\n... (diff truncated)\n" if text.read(1) else "")


def harness_artifact_info(
    report: Path,
    *,
    verified_ok: bool | None = None,
    has_model: bool = False,
    receipt_artifact_kind: str | None = None,
) -> Payload | None:
    """The harness bundle or patch a run delivers, as far as its records vouch for it."""
    bundle = report / "bundle"
    folder = report / "harness_patch"
    bundled = os.path.lexists(bundle)
    loose = os.path.lexists(folder)
    kind = receipt_artifact_kind if receipt_artifact_kind in _HARNESS_KINDS else None
    if verified_ok is False or not (bundled or loose or kind):
        return None
    at = bundle if bundled else folder if loose else report
    document: Payload = {}
    patch = Patch()
    if bundled:
        try:
            read = read_bundle(bundle)
            document = dict(read.document)
            patch = Patch(dict(read.files), list(read.problems))
        except (OSError, ValueError, ActuatorRefusal) as exc:
            patch = Patch(problems=[f"bundle verification failed: {exc}"])
        if (bundle / "harness_patch").is_dir() and not patch.problems:
            folder = bundle / "harness_patch"
            records = (read_json(folder / name) for name in reversed(_PATCH_RECORDS))
            patch.about = next(filter(None, records), {})
    elif loose:
        patch = _inspect_patch(report, folder)
    about = patch.about
    has_adapter = bool(has_model or document.get("has_adapter"))
    has_patch = not folder.is_symlink() and any(
        (folder / n).is_file() for n in ("patch.diff", *_PATCH_RECORDS)
    )
    whole = "bundle" if bundled and (has_adapter or not has_patch) else "harness_patch"
    named = document.get("artifact_kind")
    sealed = ("acl_scope", "bundle_sha256", "trained_reasoning", "reasoning_warning")
    return {
        "kind": named if named in _HARNESS_KINDS else kind or whole,
        "path": str(at),
        "size_bytes": _size(at),
        "has_adapter": has_adapter,
        "has_harness_patch": has_patch,
        "has_verdict": bool(document.get("has_verdict")),
        "changed_files": about.get("changed_files") or [],
        "files": [] if patch.problems else _listed(patch.files),
        "diff_text": _diff_text(folder, about) if has_patch else "",
        "engine": about.get("engine"),
        **{key: audit._num(about.get(key)) for key in ("dev_score_before", "dev_score_after")},
        **{key: document.get(key) for key in sealed},
        "verified": not patch.problems,
        "archive_sealed": patch.sealed and not patch.problems,
        "integrity_problems": patch.problems,
    }


def _summarize_conversion(job: Payload, how: str | None) -> Payload:
    outcome = blocked = against = now = at = None
    if job["status"] == "finished":
        outcome, blocked, against = convert_outcome(Path(job["report"]))
    if job["status"] == "running" or how in ("failed", "paused", "cancelled", "lost"):
        where = _convert_where(job)
        at = {
            "phase": where["checking"] or where["stage"],
            "step": where["step"],
            "total_steps": where["steps"],
            "convert": where,
        }
        now = {
            **at,
            "phase": None,
            "fraction": where["fraction"] if where["checking"] in (None, "saving") else None,
            "loss": where["loss"],
            "eta_seconds": where["run_eta_seconds"] if where["fresh"] else None,
            "download": None,
        }
    running = job["status"] == "running"
    return {
        "outcome": outcome,
        "counts": against["counts"] if against and outcome in ("passed", "blocked") else None,
        "progress": now if running else None,
        "resumable": convert_resumable(job),
        "resume_step": None,
        "stopped_at": None if running else at,
        "model": how == "completed" and kept(job) is not None,
        "model_adapter": False,
        "blocked_by": blocked,
    }


def _harness_verdict(report: Path, facts: Mapping[str, Any]) -> Payload:
    """A run's harness verdict, with what weights and harness each added when it says so."""
    verdict = part(facts, "harness_verdict") or read_json(report / "bundle" / "verdict.json")
    if verdict and not part(verdict, "attribution"):
        files = [report / "coopt_report.json", *sorted(report.glob("steps/*/coopt_report.json"))]
        found = next(filter(None, (part(read_json(f), "attribution") for f in files)), None)
        verdict |= {"attribution": found} if found else {}
    return verdict


def summarize(job: Payload, refusal_file: Path) -> Payload:
    """A job as the app shows it: its record, and what its folder adds."""
    from actuator.actuators.quantize import is_adapter

    report = Path(job["report"])
    kind = job["kind"]
    how = ended(job, refusal_file)
    shown = {**job, "ended": how}
    shown["has_diff"] = any((report / d / "diff.json").is_file() for d in ("", "diff"))
    if kind == "convert":
        return shown | _summarize_conversion(job, how)
    done = how in ("completed", "stopped")
    facts = (verified(report) if job["status"] == "finished" else None) or {}
    model = kept(job) if done else None
    place = resume_from(job)
    checkpoint = re.fullmatch(r"checkpoint-(\d+)", place.name) if place else None
    outcome = facts.get("outcome")
    made = facts.get("artifact_kind")
    ok = facts.get("ok")
    given = {"verified_ok": ok, "has_model": model is not None, "receipt_artifact_kind": made}
    info = (harness_artifact_info(report, **given) if done else None) or {}
    sound = facts.get("ok", True) and info.get("verified", True)
    made = made or info.get("kind")
    verdict: Payload = {}
    if not sound or (done and not facts and (kind == "resume" or is_pipeline_folder(report))):
        outcome = "unverified"
    if sound and (facts or done):
        verdict = _harness_verdict(report, facts)
        said = str(verdict.get("verdict") or "").lower() or None
        outcome = outcome or _HARNESS_OUTCOMES.get(said, said)
        made = made or ("model" if model else None)
    delivered: Payload | None = None
    if kind == "export":
        delivered = artifact(report) if how == "completed" else None
    elif done and kind in ("pipeline", "resume"):
        delivered = pipeline_artifact(report)
    if delivered is None and ok and info.get("verified") and info["path"] != str(report):
        delivered = info
    if delivered is not None:
        shown["artifact"] = {key: delivered[key] for key in ("path", "size_bytes")}
    digests = facts.get("split_digests") or verdict.get("split_digests")
    return shown | {
        "outcome": outcome,
        "counts": facts.get("counts"),
        "progress": progress(report) if job["status"] == "running" else None,
        "resumable": place is not None,
        "resume_step": int(checkpoint.group(1)) if checkpoint else None,
        "stopped_at": stopped_at(report) if how in ("failed", "stopped") else None,
        "model": model is not None,
        "model_adapter": model is not None and is_adapter(model[0]),
        "pipeline_steps": pipeline_steps(report, facts),
        "harness_verdict": verdict or None,
        "split_digests": digests or None if sound else None,
        "test_reads": facts.get("test_reads") or verdict.get("test_reads") if sound else None,
        "artifact_kind": made,
        **{key: facts[key] for key in _AUDITS if facts.get(key) is not None},
    }
