"""Local operational trace synthesizer for 4-control verified Harbor tasks.

Clean-room Apache-2.0 stdlib implementation emitting Harbor task bundles with
``network_mode = "no-network"``, pre-write secret/PII scrubbing, optional
``atif-scan`` quarantine gating, 4-control verifier hygiene, AST anti-cheat
auditing, and Python AST mutant kill-rate checks.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.adapters.trl.harbor_openenv import _refuse_container_runs, write_secure_json
from actuator.errors import ActuatorRefusal
from actuator.harness._task_synth_parse import (
    _CandidateEpisode,
    _emit_task_bundle,
    _extract_episodes,
    _scan_trace_with_atif_scan,
    _scrub_text,
    _slugify,
    _validate_base_image,
    parse_operational_traces,
)
from actuator.harness._task_synth_verify import (
    VERIFY_MODES,
    _warn_unsandboxed_local_python,
    audit_synthesized_verifier,
    generate_python_mutants,
    score_synthesized_tasks,
    verify_synthesized_task,
)
from actuator.harness.hygiene import ControlRunner
from actuator.harness.qualify import (
    DEFAULT_FRONTIER_TARGET_PASS_RATE,
    FrontierTaskScore,
    compute_task_novelty,
    frontier_difficulty_score,
    score_frontier_task,
)

TASK_SYNTH_SCHEMA = "actuator.task-synth/v1"
SUPPORTED_FAMILIES: tuple[str, ...] = ("repair", "build", "extend")

__all__ = [
    "DEFAULT_FRONTIER_TARGET_PASS_RATE",
    "SUPPORTED_FAMILIES",
    "TASK_SYNTH_SCHEMA",
    "VERIFY_MODES",
    "FrontierTaskScore",
    "TaskSynthConfig",
    "TaskSynthReport",
    "TaskVerificationResult",
    "audit_synthesized_verifier",
    "compute_task_novelty",
    "frontier_difficulty_score",
    "generate_python_mutants",
    "parse_operational_traces",
    "score_frontier_task",
    "score_synthesized_tasks",
    "synthesize_tasks",
    "verify_synthesized_task",
]

_PUBLIC_SECURITY_HOOKS = (_scrub_text,)


@dataclass(frozen=True)
class TaskSynthConfig:
    """Configuration for operational-trace-to-Harbor task synthesis."""

    traces_path: Path
    out_dir: Path
    families: tuple[str, ...] = ("repair", "build", "extend")
    verify_mode: str = "static"
    min_mutant_kill_rate: float = 0.5
    base_image: str = "python:3.12-slim"
    max_tasks: int | None = None
    require_atif_scan: bool = False
    enable_atif_scan: bool = True
    allow_task_env: tuple[str, ...] = ()
    verifier_timeout_sec: float = 60.0
    agent_timeout_sec: float = 300.0
    cpus: int = 1
    memory_mb: int = 2048
    max_mutants: int = 12


@dataclass(frozen=True)
class TaskVerificationResult:
    """Verification verdict for one synthesized Harbor task bundle."""

    task_id: str
    task_dir: Path
    family: str
    source_trace: str
    passed: bool
    verify_mode: str
    static_issues: tuple[str, ...] = ()
    verifier_audit_issues: tuple[str, ...] = ()
    reference_score: float | None = None
    noop_score: float | None = None
    wrong_score: float | None = None
    alt_valid_score: float | None = None
    mutants_total: int = 0
    mutants_killed: int = 0
    mutant_kill_rate: float | None = None
    reason: str = ""
    frontier_score: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_dir": str(self.task_dir),
            "family": self.family,
            "source_trace": self.source_trace,
            "passed": self.passed,
            "verify_mode": self.verify_mode,
            "static_issues": list(self.static_issues),
            "verifier_audit_issues": list(self.verifier_audit_issues),
            "reference_score": self.reference_score,
            "noop_score": self.noop_score,
            "wrong_score": self.wrong_score,
            "alt_valid_score": self.alt_valid_score,
            "mutants_total": self.mutants_total,
            "mutants_killed": self.mutants_killed,
            "mutant_kill_rate": round(self.mutant_kill_rate, 4)
            if self.mutant_kill_rate is not None
            else None,
            "reason": self.reason,
            **(
                {"frontier_score": dict(self.frontier_score)}
                if self.frontier_score is not None
                else {}
            ),
        }


@dataclass(frozen=True)
class TaskSynthReport:
    """Summary manifest produced by :func:`synthesize_tasks`."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "traces_path": self.traces_path,
            "out_dir": self.out_dir,
            "verify_mode": self.verify_mode,
            "traces_read": self.traces_read,
            "traces_quarantined": self.traces_quarantined,
            "candidates_built": self.candidates_built,
            "passed_count": len(self.passed_task_ids),
            "quarantined_count": len(self.quarantined_tasks),
            "passed_task_ids": list(self.passed_task_ids),
            "quarantined_tasks": [q.to_dict() for q in self.quarantined_tasks],
            "results": [r.to_dict() for r in self.results],
            "manifest_path": self.manifest_path,
            "tasks_dir": self.tasks_dir,
            "created_at": self.created_at,
        }


def _validate_synth_params(
    *,
    families: Sequence[str],
    verify_mode: str,
    base_image: str,
    verifier_timeout_sec: float,
    agent_timeout_sec: float,
    max_tasks: int | None,
    min_mutant_kill_rate: float,
    require_atif_scan: bool,
    runner: ControlRunner | None,
) -> tuple[tuple[str, ...], str]:
    fam_tuple = tuple(str(f).strip().lower() for f in families)
    if not fam_tuple or any(f not in SUPPORTED_FAMILIES for f in fam_tuple):
        raise ActuatorRefusal(
            (
                f"Unsupported task families {list(families)!r}; expected subset of "
                f"{list(SUPPORTED_FAMILIES)}."
            ),
            code="invalid_config",
        )
    if verify_mode not in VERIFY_MODES:
        raise ActuatorRefusal(
            f"Unsupported verify_mode {verify_mode!r}; expected one of {', '.join(VERIFY_MODES)}.",
            code="invalid_config",
        )
    validated_image = _validate_base_image(base_image)
    if (
        isinstance(verifier_timeout_sec, bool)
        or not isinstance(verifier_timeout_sec, (int, float))
        or not math.isfinite(float(verifier_timeout_sec))
        or float(verifier_timeout_sec) < 10.0
    ):
        raise ActuatorRefusal(
            f"verifier_timeout_sec must be a finite number >= 10.0, got {verifier_timeout_sec!r}.",
            code="invalid_config",
        )
    if (
        isinstance(agent_timeout_sec, bool)
        or not isinstance(agent_timeout_sec, (int, float))
        or not math.isfinite(float(agent_timeout_sec))
        or float(agent_timeout_sec) <= 0.0
    ):
        raise ActuatorRefusal(
            f"agent_timeout_sec must be a positive finite number, got {agent_timeout_sec!r}.",
            code="invalid_config",
        )
    if max_tasks is not None and (
        isinstance(max_tasks, bool) or not isinstance(max_tasks, int) or max_tasks < 1
    ):
        raise ActuatorRefusal(
            f"max_tasks must be a positive integer or None, got {max_tasks!r}.",
            code="invalid_config",
        )
    if (
        isinstance(min_mutant_kill_rate, bool)
        or not isinstance(min_mutant_kill_rate, (int, float))
        or not math.isfinite(float(min_mutant_kill_rate))
        or not (0.0 <= float(min_mutant_kill_rate) <= 1.0)
    ):
        raise ActuatorRefusal(
            f"min_mutant_kill_rate must be between 0.0 and 1.0, got {min_mutant_kill_rate!r}.",
            code="invalid_config",
        )
    if require_atif_scan and importlib.util.find_spec("atif_scan") is None:
        raise ActuatorRefusal(
            (
                "Task synthesis requires atif-scan (require_atif_scan=True), but atif_scan "
                "is not installed."
            ),
            code="atif_scan_unavailable",
        )
    if verify_mode == "docker" and runner is None:
        _refuse_container_runs()
    if verify_mode == "local_python":
        _warn_unsandboxed_local_python()
    return fam_tuple, validated_image


def _emit_and_verify_episodes(
    candidates: Sequence[_CandidateEpisode],
    cfg: TaskSynthConfig,
    *,
    tasks_dir: Path,
    quarantined_dir: Path,
    staging_dir: Path,
    runner: ControlRunner | None,
    llm_fn: Callable[[str], str] | None,
) -> tuple[list[str], list[TaskVerificationResult], list[TaskVerificationResult]]:
    passed_ids: list[str] = []
    quarantined_res: list[TaskVerificationResult] = []
    all_res: list[TaskVerificationResult] = []
    used_ids: set[str] = set()
    for idx, ep in enumerate(candidates):
        digest_in = json.dumps(
            {
                "source_trace": ep.source_trace,
                "family": ep.family,
                "after": sorted(ep.after_impl.items()),
                "tests": sorted(ep.test_files.items()),
            },
            sort_keys=True,
        )
        base_id = (
            f"{_slugify(ep.source_trace, max_len=36)}-{ep.family}-"
            f"{hashlib.sha256(digest_in.encode('utf-8')).hexdigest()[:8]}"
        )
        task_id = f"{base_id}-{idx}" if base_id in used_ids else base_id
        used_ids.add(task_id)
        staged = staging_dir / task_id
        _emit_task_bundle(
            staged,
            ep,
            base_image=cfg.base_image,
            cpus=cfg.cpus,
            memory_mb=cfg.memory_mb,
            agent_timeout_sec=cfg.agent_timeout_sec,
            verifier_timeout_sec=cfg.verifier_timeout_sec,
            llm_fn=llm_fn,
        )
        verdict = verify_synthesized_task(
            staged,
            verify_mode=cfg.verify_mode,
            min_mutant_kill_rate=cfg.min_mutant_kill_rate,
            runner=runner,
            allow_task_env=cfg.allow_task_env,
            max_mutants=cfg.max_mutants,
            _emit_local_python_warning=False,
        )
        dest_root = tasks_dir if verdict.passed else quarantined_dir
        dest_root.mkdir(parents=True, exist_ok=True)
        final_dir = dest_root / task_id
        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.move(str(staged), str(final_dir))
        final_verdict = replace(verdict, task_dir=final_dir)
        all_res.append(final_verdict)
        if verdict.passed:
            passed_ids.append(task_id)
        else:
            quarantined_res.append(final_verdict)
    return passed_ids, quarantined_res, all_res


def synthesize_tasks(
    traces_path: str | Path,
    out_dir: str | Path,
    *,
    families: Sequence[str] = ("repair", "build", "extend"),
    verify_mode: str = "static",
    min_mutant_kill_rate: float = 0.5,
    base_image: str = "python:3.12-slim",
    max_tasks: int | None = None,
    require_atif_scan: bool = False,
    enable_atif_scan: bool = True,
    runner: ControlRunner | None = None,
    llm_fn: Callable[[str], str] | None = None,
    allow_task_env: Sequence[str] = (),
    verifier_timeout_sec: float = 60.0,
    agent_timeout_sec: float = 300.0,
    max_mutants: int = 12,
    pass_rates: Mapping[str, float] | None = None,
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE,
) -> TaskSynthReport:
    """Synthesize and verify Harbor tasks from operational agent traces."""
    fam_tuple, validated_image = _validate_synth_params(
        families=families,
        verify_mode=verify_mode,
        base_image=base_image,
        verifier_timeout_sec=verifier_timeout_sec,
        agent_timeout_sec=agent_timeout_sec,
        max_tasks=max_tasks,
        min_mutant_kill_rate=min_mutant_kill_rate,
        require_atif_scan=require_atif_scan,
        runner=runner,
    )
    traces = parse_operational_traces(traces_path)
    out_root = Path(out_dir).expanduser()
    tasks_dir = out_root / "tasks"
    quarantined_dir = out_root / "quarantined"
    staging_dir = out_root / "_staging"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    traces_quarantined = 0
    candidates = []
    for trace in traces:
        safe, _ = _scan_trace_with_atif_scan(
            trace, require_atif_scan=require_atif_scan, enable_atif_scan=enable_atif_scan
        )
        if not safe:
            traces_quarantined += 1
            continue
        for ep in _extract_episodes(trace, fam_tuple):
            candidates.append(ep)
            if max_tasks is not None and len(candidates) >= max_tasks:
                break
        if max_tasks is not None and len(candidates) >= max_tasks:
            break

    cfg = TaskSynthConfig(
        traces_path=Path(traces_path).expanduser(),
        out_dir=out_root,
        families=fam_tuple,
        verify_mode=verify_mode,
        min_mutant_kill_rate=float(min_mutant_kill_rate),
        base_image=validated_image,
        max_tasks=max_tasks,
        require_atif_scan=require_atif_scan,
        enable_atif_scan=enable_atif_scan,
        allow_task_env=tuple(allow_task_env),
        verifier_timeout_sec=float(verifier_timeout_sec),
        agent_timeout_sec=float(agent_timeout_sec),
        max_mutants=max_mutants,
    )
    try:
        passed_ids, quarantined_res, all_res = _emit_and_verify_episodes(
            candidates,
            cfg,
            tasks_dir=tasks_dir,
            quarantined_dir=quarantined_dir,
            staging_dir=staging_dir,
            runner=runner,
            llm_fn=llm_fn,
        )
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    if pass_rates is not None and all_res:
        f_by_id = {
            fs.task_id: fs.to_dict()
            for fs in score_synthesized_tasks(
                all_res, pass_rates=pass_rates, target_pass_rate=target_pass_rate
            )
        }
        all_res = [replace(r, frontier_score=f_by_id.get(r.task_id)) for r in all_res]
        quarantined_res = [
            replace(r, frontier_score=f_by_id.get(r.task_id)) for r in quarantined_res
        ]

    manifest_path = out_root / "synth_manifest.json"
    report = TaskSynthReport(
        schema_version=TASK_SYNTH_SCHEMA,
        traces_path=str(Path(traces_path).expanduser()),
        out_dir=str(out_root),
        verify_mode=verify_mode,
        traces_read=len(traces),
        traces_quarantined=traces_quarantined,
        candidates_built=len(candidates),
        passed_task_ids=tuple(passed_ids),
        quarantined_tasks=tuple(quarantined_res),
        results=tuple(all_res),
        manifest_path=str(manifest_path),
        tasks_dir=str(tasks_dir),
        created_at=datetime.now(UTC).isoformat(),
    )
    write_secure_json(manifest_path, report.to_dict())
    return report
