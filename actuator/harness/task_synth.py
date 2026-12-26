"""Make checked Harbor tasks out of the traces of real agent work (``actuator data synth-tasks``)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from pydantic import BeforeValidator, Field
from pydantic.dataclasses import dataclass as checked

from actuator.adapters.trl.harbor_openenv import _refuse_container_runs
from actuator.harness import _task_synth_parse as parse
from actuator.harness._task_synth_parse import _scrub_text as _scrub_text
from actuator.harness._task_synth_verify import TaskVerificationResult, VerifyOptions, check_task
from actuator.harness._task_synth_verify import verify_synthesized_task as verify_synthesized_task
from actuator.harness._traces_records import CapturedTrace
from actuator.harness.contracts import JsonRecord, Seconds
from actuator.harness.guard_proxy import scan_steps
from actuator.io.atomic import atomic_write_json
from actuator.proxy.store import append_message_steps
from actuator.recipes.schema.fields import Count, checked as valid, names, option
from actuator.recipes.schema.options import one_of

logger = logging.getLogger(__name__)
SUPPORTED_FAMILIES = ("repair", "build", "extend")
# A task the model solves one time in five teaches it the most.
DEFAULT_FRONTIER_TARGET_PASS_RATE = 0.2
_PEAK_SHARPNESS = 5.0


@dataclass(frozen=True)
class TaskSynthReport(JsonRecord):
    schema_version: str
    traces_path: str
    out_dir: str
    verify_mode: str
    traces_read: int
    traces_quarantined: int
    candidates_built: int
    passed_task_ids: tuple[str, ...]
    quarantined_tasks: tuple[TaskVerificationResult, ...]
    results: tuple[TaskVerificationResult, ...]
    manifest_path: str
    tasks_dir: str
    created_at: str
    quarantined_trace_reasons: tuple[dict[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        counts = {"passed": self.passed_task_ids, "quarantined": self.quarantined_tasks}
        return super().to_dict() | {f"{name}_count": len(held) for name, held in counts.items()}


def _difficulty(pass_rate: float, target: float) -> float:
    """1 at the target pass rate, falling to 0 for tasks always or never solved."""
    if not 0 < target < 1:
        raise ValueError(f"target_pass_rate must be finite in (0.0, 1.0), got {target!r}")
    if not 0 <= pass_rate <= 1:
        raise ValueError(f"pass_rate must be finite in [0.0, 1.0], got {pass_rate!r}")
    if pass_rate in (0, 1):
        return 0.0
    rise = target * math.log(pass_rate / target)
    fall = (1 - target) * math.log((1 - pass_rate) / (1 - target))
    return math.exp(_PEAK_SHARPNESS * (rise + fall))


def _add_frontier_scores(
    results: Sequence[TaskVerificationResult], pass_rates: Mapping[str, float], target: float
) -> list[TaskVerificationResult]:
    """How much each task teaches: its tests are sound, it is hard but solvable, and it is new."""
    earlier: list[set[str]] = []
    scored: list[TaskVerificationResult] = []
    for result in results:
        tests = sorted((result.task_dir / "tests").rglob("*.py"))
        files = (result.task_dir / "instruction.md", *tests)
        text = "\n".join(path.read_text("utf-8", errors="replace") for path in files)
        words = set(re.findall(r"[a-z0-9_]{2,}", text.lower()))
        alike = max((len(words & seen) / len(words | seen) for seen in earlier), default=0.0)
        rate = float(pass_rates.get(result.task_id, target))
        sound = 1.0 if result.mutant_kill_rate is None else result.mutant_kill_rate
        sound = sound if result.passed else 0.0
        parts = {"validity": sound, "difficulty": _difficulty(rate, target), "novelty": 1 - alike}
        score = {**parts, "score": math.prod(parts.values())}
        score.update(pass_rate=rate, target_pass_rate=target)
        shown = {name: round(value, 6) for name, value in score.items()}
        scored.append(replace(result, frontier_score={"task_id": result.task_id, **shown}))
        if result.passed:
            earlier.append(words)
    return scored


def _tampering(name: str, trace: CapturedTrace) -> str | None:
    """Why a trace must not become a task: ``atif-scan`` found it gaming its grader."""
    messages = [turn.to_dict() for turn in trace.turns]
    for call in (call for message in messages for call in message.get("tool_calls", ())):
        call["id"] = call.get("call_id")
    steps: list[dict[str, Any]] = []
    append_message_steps(messages, steps)
    try:
        found = {hit.spec.id for hit in scan_steps(steps, agent=trace.source_format, task_id=name)}
    except Exception as exc:  # a trace the scanner cannot read is not known to be clean
        return f"atif-scan error: {exc}"
    return f"atif-scan flagged trace: {', '.join(sorted(found))}" if found else None


def _families(said: Any) -> Any:
    listed = names(said) or ("all",)
    return SUPPORTED_FAMILIES if tuple(listed) == ("all",) else listed


@checked(frozen=True)
class SynthConfig(VerifyOptions):
    """What tasks to make of the traces, and how each is checked."""

    families: Annotated[
        tuple[one_of(*SUPPORTED_FAMILIES), ...],
        BeforeValidator(_families),
        option("Kinds of task: a fix, a new part, or an extension."),
    ] = SUPPORTED_FAMILIES
    base_image: Annotated[
        str, valid(parse._validate_base_image), option("Container image to build on.")
    ] = "python:3.12-slim"
    max_tasks: Annotated[Count | None, option("Tasks at most.")] = None
    require_atif_scan: Annotated[bool, option("Fail when no scan for cheating is possible.")] = (
        False
    )
    enable_atif_scan: Annotated[bool, option("Leave out runs that cheated their check.")] = True
    verifier_timeout_sec: Annotated[
        float, Field(ge=10, allow_inf_nan=False), option("Seconds a check may take.")
    ] = 60.0
    agent_timeout_sec: Annotated[Seconds, option("Seconds one try may take.")] = 300.0
    pass_rates: Mapping[str, float] | None = None
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE


def synthesize_tasks(
    traces_path: str | Path,
    out_dir: str | Path,
    how: SynthConfig | None = None,
    **options: Any,
) -> TaskSynthReport:
    """Write a task for each fix, build or extension in the traces, and set faulty ones aside."""
    if how is None:
        unknown = sorted(set(options) - {f.name for f in fields(SynthConfig)})
        if unknown:
            bad = ", ".join(unknown)
            raise TypeError(f"synthesize_tasks() got unexpected keyword argument(s): {bad}")
        how = SynthConfig(**options)
    elif options:
        raise TypeError(
            "synthesize_tasks() accepts either a SynthConfig or keyword options, not both."
        )
    if how.require_atif_scan and importlib.util.find_spec("atif_scan") is None:
        raise parse.refused(
            "Task synthesis requires atif-scan (require_atif_scan=True), but atif_scan is not "
            "installed.",
            "atif_scan_unavailable",
        )
    if how.verify_mode == "docker" and how.runner is None:
        _refuse_container_runs()
    traces = list(parse.read_operational_traces(traces_path))
    out = Path(out_dir).expanduser()
    staging = out / "_staging"
    shutil.rmtree(staging, ignore_errors=True)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    flagged: list[dict[str, str]] = []
    episodes = []
    for name, trace in traces:
        if how.max_tasks is not None and len(episodes) >= how.max_tasks:
            break
        why = _tampering(name, trace) if how.enable_atif_scan or how.require_atif_scan else None
        if why:
            logger.warning("Quarantined trace %s: %s", name, why)
            flagged.append({"source_trace": name, "reason": why})
        else:
            episodes += parse.find_episodes(name, trace, how.families)
    episodes = episodes[: how.max_tasks]
    results: dict[str, TaskVerificationResult] = {}
    try:
        for number, episode in enumerate(episodes):
            content: dict[str, Any] = {"source_trace": episode.source_trace}
            content["family"] = episode.family
            content |= {name: sorted(getattr(episode, name).items()) for name in ("after", "tests")}
            digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:8]
            task_id = f"{episode.source_trace[:36].rstrip('-')}-{episode.family}-{digest}"
            task_id = f"{task_id}-{number}" if task_id in results else task_id
            parse.write_task(
                staging / task_id,
                episode,
                base_image=how.base_image,
                agent_sec=how.agent_timeout_sec,
                verifier_sec=how.verifier_timeout_sec,
            )
            result = check_task(staging / task_id, how)
            if not result.passed:
                logger.warning("Quarantined task %s: %s", task_id, result.reason)
            folder = out / ("tasks" if result.passed else "quarantined") / task_id
            shutil.rmtree(folder, ignore_errors=True)
            folder.parent.mkdir(exist_ok=True)
            shutil.move(staging / task_id, folder)
            results[task_id] = replace(result, task_dir=folder)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    tried = list(results.values())
    if how.pass_rates is not None:
        tried = _add_frontier_scores(tried, how.pass_rates, how.target_pass_rate)
    report = TaskSynthReport(
        schema_version="actuator.task-synth/v1",
        traces_path=str(Path(traces_path).expanduser()),
        out_dir=str(out),
        verify_mode=how.verify_mode,
        traces_read=len(traces),
        traces_quarantined=len(flagged),
        candidates_built=len(episodes),
        passed_task_ids=tuple(result.task_id for result in tried if result.passed),
        quarantined_tasks=tuple(result for result in tried if not result.passed),
        results=tuple(tried),
        manifest_path=str(out / "synth_manifest.json"),
        tasks_dir=str(out / "tasks"),
        created_at=datetime.now(UTC).isoformat(),
        quarantined_trace_reasons=tuple(flagged),
    )
    atomic_write_json(out / "synth_manifest.json", report.to_dict(), mode=0o600)
    return report
