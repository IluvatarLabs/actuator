"""Verifier anti-cheat AST audit, Python AST mutant generation, 3-control verification, and frontier scoring."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.adapters.trl.harbor_openenv import _refuse_container_runs
from actuator.errors import ActuatorRefusal
from actuator.harness._task_synth_parse import (
    _is_test_file,
    _normalize_workspace_path,
    _render_solution_script,
)
from actuator.harness._task_synth_verify_ast import (
    _ARITH_FLIPS as _ARITH_FLIPS,
    _BOOL_FLIPS as _BOOL_FLIPS,
    _CMP_FLIPS as _CMP_FLIPS,
    _check_source_text_inspection as _check_source_text_inspection,
    _collect_nodes_preorder as _collect_nodes_preorder,
    _collect_validating_helpers as _collect_validating_helpers,
    _function_has_validation as _function_has_validation,
    _is_noop_stmt as _is_noop_stmt,
    _is_pure_expr as _is_pure_expr,
    _is_tautological_assert as _is_tautological_assert,
    _strip_docstring as _strip_docstring,
    audit_synthesized_verifier,
    generate_python_mutants,
)
from actuator.harness.hygiene import (
    SCORE_TOLERANCE,
    ControlRunner,
    _run_native_batch,
    audit_task_static,
    evaluate_control_scores,
    run_verifier_hygiene,
    task_has_alt_valid,
    task_has_reference,
)
from actuator.harness.hygiene_cache import ControlResult
from actuator.harness.qualify import (
    DEFAULT_FRONTIER_TARGET_PASS_RATE,
    FrontierTaskScore,
    compute_task_novelty,
    score_frontier_task,
)

VERIFY_MODES: tuple[str, ...] = ("static", "local_python", "docker")
_PAYLOAD_BASE64_LINE_RE = re.compile(
    r"""^PAYLOAD_BASE64=(?:"([A-Za-z0-9+/=]+)"|'([A-Za-z0-9+/=]+)')$""", re.MULTILINE
)


# ---------------------------------------------------------------------------
# Local / Runner / Docker Control & Mutant Verification
# ---------------------------------------------------------------------------


def _sanitized_local_env(
    *, tmp_dir: Path, workspace_dir: Path, reward_path: Path
) -> dict[str, str]:
    sub_tmp = tmp_dir / "tmp"
    sub_home = tmp_dir / "home"
    sub_tmp.mkdir(parents=True, exist_ok=True)
    sub_home.mkdir(parents=True, exist_ok=True)
    return {
        "PATH": f"{Path(sys.executable).resolve().parent}:/usr/local/bin:/usr/bin:/bin",
        "TMPDIR": str(sub_tmp),
        "HOME": str(sub_home),
        "REWARD_PATH": str(reward_path),
        "WORKSPACE_DIR": str(workspace_dir),
        "PYTHON_BIN": sys.executable,
        "PYTHONDONTWRITEBYTECODE": "1",
        "LC_ALL": "C.UTF-8",
    }


def _read_reward_file(reward_path: Path) -> tuple[float | None, str | None]:
    if not reward_path.is_file():
        return None, "verifier did not write reward file"
    raw = reward_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return None, "verifier wrote empty reward file"
    try:
        val = float(raw.splitlines()[-1].strip())
    except ValueError:
        return None, f"non-numeric verifier reward {raw!r}"
    return (val, None) if math.isfinite(val) else (None, f"non-finite verifier reward {raw!r}")


def _run_verifier_in_workspace(
    task_dir: Path, workspace_dir: Path, tmp_dir: Path, *, timeout_sec: float
) -> tuple[float | None, str | None]:
    test_sh = task_dir / "tests" / "test.sh"
    if not test_sh.is_file():
        return None, "missing tests/test.sh"
    reward_path = tmp_dir / "reward.txt"
    try:
        proc = subprocess.run(
            ["bash", str(test_sh)],
            cwd=workspace_dir,
            env=_sanitized_local_env(
                tmp_dir=tmp_dir, workspace_dir=workspace_dir, reward_path=reward_path
            ),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"verifier timed out after {timeout_sec:.1f}s"
    except OSError as exc:
        return None, f"verifier failed to execute ({exc})"
    score, err = _read_reward_file(reward_path)
    if err is not None:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-400:]
        return None, f"{err}" + (f" ({tail})" if tail else "")
    return score, None


def _run_local_python_control(
    task_dir: Path, control: str, *, timeout_sec: float
) -> tuple[float | None, str | None]:
    root = Path(task_dir).resolve()
    with tempfile.TemporaryDirectory(prefix=f"actuator-synth-{control}-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        ws_dir = Path(tmp_raw) / "workspace"
        src_ws = root / "environment" / "workspace"
        if src_ws.is_dir():
            shutil.copytree(src_ws, ws_dir, symlinks=False)
        else:
            ws_dir.mkdir(parents=True, exist_ok=True)
        env = _sanitized_local_env(
            tmp_dir=tmp_dir, workspace_dir=ws_dir, reward_path=tmp_dir / "reward.txt"
        )
        if control in ("reference", "alt_valid"):
            fname = "solve.sh" if control == "reference" else "alt_solve.sh"
            label = "reference solution" if control == "reference" else "alternative valid solution"
            script = root / "solution" / fname
            if not script.is_file():
                return None, f"task has no {label} (solution/{fname})"
            try:
                proc = subprocess.run(
                    ["bash", str(script)],
                    cwd=ws_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return None, f"{label} timed out after {timeout_sec:.1f}s"
            if proc.returncode != 0:
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-400:]
                return None, f"{label} exited with code {proc.returncode}: {tail}"
        elif control == "wrong":
            (tmp_dir / "tmp").mkdir(parents=True, exist_ok=True)
            (tmp_dir / "tmp" / ".actuator_wrong_canary").write_text(
                "actuator-wrong-canary-sentinel\n", encoding="utf-8"
            )
        elif control != "noop":
            return None, f"unknown control {control!r}"
        return _run_verifier_in_workspace(root, ws_dir, tmp_dir, timeout_sec=timeout_sec)


def _read_workspace_files_pure_python(task_dir: Path) -> dict[str, str]:
    src_ws = task_dir / "environment" / "workspace"
    files = {}
    if not src_ws.is_dir():
        return files
    ws_res = src_ws.resolve()
    for dirpath, dirnames, filenames in os.walk(src_ws, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if not (cur / d).is_symlink() and (cur / d).resolve().is_relative_to(ws_res)
        ]
        for fn in sorted(filenames):
            fp = cur / fn
            if fn == ".gitkeep" or fp.is_symlink() or not fp.is_file():
                continue
            try:
                if not fp.resolve(strict=True).is_relative_to(ws_res):
                    continue
            except OSError:
                continue
            rel = fp.relative_to(src_ws).as_posix()
            if _normalize_workspace_path(rel) == rel:
                files[rel] = fp.read_text(encoding="utf-8", errors="replace")
    return files


def _parse_solution_payload(solve_sh: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not solve_sh.is_file():
        return None, "missing solution/solve.sh"
    try:
        text = solve_sh.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return None, f"unreadable solution/solve.sh ({exc})"
    err_prefix = "cannot materialize non-synthesized solve.sh safely without host execution"
    match = _PAYLOAD_BASE64_LINE_RE.search(text)
    if match is None:
        return None, err_prefix
    try:
        payload = json.loads(
            base64.b64decode(match.group(1) or match.group(2) or "", validate=True).decode("utf-8")
        )
    except (ValueError, UnicodeDecodeError):
        return None, f"{err_prefix} (invalid payload)"
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("writes"), list)
        or not isinstance(payload.get("deletes"), list)
    ):
        return None, f"{err_prefix} (invalid payload)"
    writes = []
    deletes = []
    for item in payload["writes"]:
        if not isinstance(item, Mapping):
            return None, f"{err_prefix} (invalid payload)"
        rel = item.get("path")
        b64_val = item.get("b64")
        if (
            not isinstance(rel, str)
            or _normalize_workspace_path(rel) != rel
            or not isinstance(b64_val, str)
        ):
            return None, f"{err_prefix} (unsafe path)"
        try:
            writes.append(
                (rel, base64.b64decode(b64_val, validate=True).decode("utf-8", errors="replace"))
            )
        except ValueError:
            return None, f"{err_prefix} (invalid payload)"
    for rel in payload["deletes"]:
        if not isinstance(rel, str) or _normalize_workspace_path(rel) != rel:
            return None, f"{err_prefix} (unsafe delete path)"
        deletes.append(rel)
    return {"writes": writes, "deletes": deletes}, None


def _extract_solved_files_pure_python(
    task_dir: Path,
) -> tuple[dict[str, str], dict[str, str], str | None]:
    before = _read_workspace_files_pure_python(task_dir)
    payload, err = _parse_solution_payload(task_dir / "solution" / "solve.sh")
    if err is not None or payload is None:
        return (
            before,
            {},
            err or "cannot materialize non-synthesized solve.sh safely without host execution",
        )
    solved = dict(before)
    for rel, content in payload["writes"]:
        solved[rel] = content
    for rel in payload["deletes"]:
        solved.pop(rel, None)
    return before, solved, None


def _collect_mutants_from_files(
    solved_files: Mapping[str, str], *, max_mutants: int
) -> list[tuple[str, str, str]]:
    if max_mutants <= 0:
        return []
    collected: list[tuple[str, str, str]] = []
    for rel in sorted(solved_files):
        if len(collected) >= max_mutants:
            break
        if rel.endswith(".py") and not _is_test_file(rel):
            for desc, mut_src in generate_python_mutants(
                solved_files[rel], max_mutants=max_mutants - len(collected)
            ):
                collected.append((rel, desc, mut_src))
    return collected


def _materialize_solved_workspace(
    task_dir: Path, dest_ws: Path, tmp_dir: Path, *, timeout_sec: float
) -> tuple[bool, str | None]:
    _, solved_files, parse_err = _extract_solved_files_pure_python(task_dir)
    if parse_err is None:
        dest_ws.mkdir(parents=True, exist_ok=True)
        for rel, content in sorted(solved_files.items()):
            dest = dest_ws / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
        return True, None
    src_ws = task_dir / "environment" / "workspace"
    if src_ws.is_dir():
        shutil.copytree(src_ws, dest_ws, symlinks=False)
    else:
        dest_ws.mkdir(parents=True, exist_ok=True)
    solve_sh = task_dir / "solution" / "solve.sh"
    if not solve_sh.is_file():
        return False, "missing solution/solve.sh"
    try:
        proc = subprocess.run(
            ["bash", str(solve_sh)],
            cwd=dest_ws,
            env=_sanitized_local_env(
                tmp_dir=tmp_dir, workspace_dir=dest_ws, reward_path=tmp_dir / "reward.txt"
            ),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"solution/solve.sh timed out after {timeout_sec:.1f}s during mutant setup"
    except OSError as exc:
        return False, f"solution/solve.sh failed to execute during mutant setup ({exc})"
    return (
        (True, None)
        if proc.returncode == 0
        else (False, f"solution/solve.sh exited with code {proc.returncode} during mutant setup")
    )


def _run_local_python_mutants(
    task_dir: Path, *, timeout_sec: float, max_mutants: int
) -> tuple[int, int, str | None]:
    root = Path(task_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="actuator-synth-mutants-") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        solved_ws = Path(tmp_raw) / "solved"
        ok, mat_err = _materialize_solved_workspace(
            root, solved_ws, tmp_dir, timeout_sec=timeout_sec
        )
        if not ok:
            return 0, 0, mat_err or "failed to materialize solved workspace for mutant check"
        files_map = {}
        for p in sorted(solved_ws.rglob("*.py")):
            if p.is_file():
                rel = p.relative_to(solved_ws).as_posix()
                if not _is_test_file(rel):
                    try:
                        files_map[rel] = p.read_text(encoding="utf-8")
                    except OSError:
                        continue
        mutants = _collect_mutants_from_files(files_map, max_mutants=max_mutants)
        if not mutants:
            return 0, 0, None
        killed = 0
        for idx, (rel, _, mut_src) in enumerate(mutants):
            run_tmp = tmp_dir / f"m{idx:03d}"
            mut_ws = run_tmp / "workspace"
            shutil.copytree(solved_ws, mut_ws, symlinks=False)
            (mut_ws / rel).write_text(mut_src, encoding="utf-8")
            score, _ = _run_verifier_in_workspace(root, mut_ws, run_tmp, timeout_sec=timeout_sec)
            if score is None or score <= SCORE_TOLERANCE:
                killed += 1
        return len(mutants), killed, None


def _stage_mutant_tasks(
    root: Path,
    tmp_dir: Path,
    before_files: Mapping[str, str],
    solved_files: Mapping[str, str],
    mutants: Sequence[tuple[str, str, str]],
) -> list[Path]:
    staged: list[Path] = []
    for idx, (rel, _, mut_src) in enumerate(mutants):
        mut_task = tmp_dir / f"mut-{idx:03d}" / root.name
        shutil.copytree(root, mut_task, symlinks=False)
        solve_path = mut_task / "solution" / "solve.sh"
        solve_path.write_text(
            _render_solution_script({**solved_files, rel: mut_src}, before_files), encoding="utf-8"
        )
        os.chmod(solve_path, 0o755)
        staged.append(mut_task)
    return staged


def _run_container_or_runner_mutants(
    task_dir: Path, *, runner: ControlRunner | None, max_mutants: int
) -> tuple[int, int, str | None]:
    root = Path(task_dir).resolve()
    before_files, solved_files, mat_err = _extract_solved_files_pure_python(root)
    if mat_err is not None:
        return 0, 0, mat_err
    mutants = _collect_mutants_from_files(solved_files, max_mutants=max_mutants)
    if not mutants:
        return 0, 0, None
    with tempfile.TemporaryDirectory(prefix="actuator-synth-mut-") as tmp_raw:
        staged = _stage_mutant_tasks(root, Path(tmp_raw), before_files, solved_files, mutants)
        if runner is not None:
            killed = sum(
                1
                for mt in staged
                if (sc := runner(mt, "reference")[0]) is None or sc <= SCORE_TOLERANCE
            )
            return len(mutants), killed, None
        results: dict[int, ControlResult] = {}
        _run_native_batch(
            [(i, mt, "reference") for i, mt in enumerate(staged)],
            max_concurrent=min(4, len(staged)),
            on_result=lambda i, _c, r: results.__setitem__(i, r),
        )
        infra_errs = []
        killed = 0
        for idx in range(len(mutants)):
            r = results.get(idx)
            if r is None:
                infra_errs.append(f"mutant {idx}: check did not return a result")
            elif r.infra:
                infra_errs.append(f"mutant {idx}: {r.error or 'container infrastructure error'}")
            elif r.score is None or r.score <= SCORE_TOLERANCE:
                killed += 1
        return (
            len(mutants),
            killed,
            ("docker mutant verification infrastructure error: " + "; ".join(infra_errs[:3]))
            if infra_errs
            else None,
        )


def _read_task_metadata(task_dir: Path) -> tuple[str, str, float]:
    toml_path = task_dir / "task.toml"
    family = "unknown"
    source_trace = task_dir.name
    timeout_sec = 60.0
    if toml_path.is_file():
        try:
            with toml_path.open("rb") as h:
                cfg = tomllib.load(h)
        except (OSError, tomllib.TOMLDecodeError):
            cfg = {}
        meta = cfg.get("metadata")
        if isinstance(meta, Mapping):
            source_trace = str(meta.get("source_trace") or source_trace)
            rf = meta.get("synth_family") or meta.get("category") or meta.get("family")
            if (
                isinstance(
                    rf,
                    str,
                )
                and rf.strip()
            ):
                family = rf.strip()
        ver = cfg.get("verifier")
        if isinstance(ver, Mapping):
            rt = ver.get("timeout_sec")
            if (
                (isinstance(rt, (int, float)))
                and (not isinstance(rt, bool))
                and (math.isfinite(float(rt)))
            ):
                timeout_sec = max(1.0, float(rt))
    return family, source_trace, timeout_sec


def _warn_unsandboxed_local_python() -> None:
    print(
        (
            "actuator: warning: verify_mode='local_python' executes synthesized task code "
            "directly on the host without container sandboxing (use for trusted traces only; "
            "prefer 'static' or 'docker')."
        ),
        file=sys.stderr,
    )


def _run_runtime_controls(
    root: Path,
    *,
    verify_mode: str,
    timeout_sec: float,
    runner: ControlRunner | None,
    allow_task_env: Sequence[str],
    max_mutants: int,
    include_alt_valid: bool = False,
) -> tuple[
    bool,
    tuple[float | None, float | None, float | None, float | None],
    tuple[int, int, str | None],
    str,
]:
    if verify_mode == "local_python":
        has_ref = task_has_reference(root)
        has_alt = bool(include_alt_valid and task_has_alt_valid(root))
        ctrl_fn: ControlRunner = (
            runner
            if runner is not None
            else (lambda td, c: _run_local_python_control(td, c, timeout_sec=timeout_sec))
        )
        ctrls = (
            (["reference"] if has_ref else [])
            + ["noop", "wrong"]
            + (["alt_valid"] if has_alt else [])
        )
        sc = {c: ctrl_fn(root, c) for c in ctrls}
        ref = sc.get("reference", (None, None))
        noop = sc.get("noop", (None, None))
        wrong = sc.get("wrong", (None, None))
        alt = sc.get("alt_valid", (None, None))
        ok, reason = evaluate_control_scores(
            ref[0],
            noop[0],
            wrong[0],
            ref_error=ref[1],
            noop_error=noop[1],
            wrong_error=wrong[1],
            reference_available=has_ref,
            alt_valid_score=alt[0],
            alt_valid_error=alt[1],
            alt_valid_available=has_alt,
        )
        if not ok:
            return False, (ref[0], noop[0], wrong[0], alt[0]), (0, 0, None), reason
        return (
            True,
            (ref[0], noop[0], wrong[0], alt[0]),
            _run_local_python_mutants(root, timeout_sec=timeout_sec, max_mutants=max_mutants),
            "",
        )

    if runner is None:
        _refuse_container_runs()
    rep = run_verifier_hygiene(
        [root],
        dataset=f"task-synth:{root.name}",
        runner=runner,
        allow_task_env=allow_task_env,
        use_cache=False,
        include_alt_valid=include_alt_valid,
    )
    if root.name not in rep.passed_task_ids:
        st = next((s for s in (*rep.quarantined, *rep.unchecked) if s.task_id == root.name), None)
        scores = (
            (st.reference_score, st.noop_score, st.wrong_score, st.alt_valid_score)
            if st
            else (None, None, None, None)
        )
        return False, scores, (0, 0, None), st.reason if st else "docker 3-control hygiene failed"
    pst = next((s for s in rep.passed if s.task_id == root.name), None)
    scores = (
        (pst.reference_score, pst.noop_score, pst.wrong_score, pst.alt_valid_score)
        if pst
        else (None, None, None, None)
    )
    return (
        True,
        scores,
        _run_container_or_runner_mutants(root, runner=runner, max_mutants=max_mutants),
        "",
    )


def verify_synthesized_task(
    task_dir: str | Path,
    *,
    verify_mode: str = "static",
    min_mutant_kill_rate: float = 0.5,
    runner: ControlRunner | None = None,
    allow_task_env: Sequence[str] = (),
    max_mutants: int = 12,
    include_alt_valid: bool = False,
    _emit_local_python_warning: bool = True,
) -> Any:
    """Verify a synthesized Harbor task bundle via static audit, AST anti-cheat, 3-control hygiene, and mutant kill-rate."""
    from actuator.harness.task_synth import TaskVerificationResult

    if verify_mode not in VERIFY_MODES:
        raise ActuatorRefusal(
            f"Unsupported verify_mode {verify_mode!r}; expected one of {', '.join(VERIFY_MODES)}.",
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
    if verify_mode == "local_python" and _emit_local_python_warning:
        _warn_unsandboxed_local_python()

    root = Path(task_dir)
    family, source_trace, timeout_sec = _read_task_metadata(root)
    static_issues = tuple(audit_task_static(root, allow_task_env=allow_task_env))
    verifier_issues = tuple(audit_synthesized_verifier(root))
    if static_issues or verifier_issues:
        reasons = (
            [f"static audit failed: {'; '.join(static_issues)}"] if static_issues else []
        ) + (
            [f"verifier anti-cheat audit failed: {'; '.join(verifier_issues)}"]
            if verifier_issues
            else []
        )
        return TaskVerificationResult(
            root.name,
            root,
            family,
            source_trace,
            False,
            verify_mode,
            static_issues=static_issues,
            verifier_audit_issues=verifier_issues,
            reason="; ".join(reasons),
        )
    if verify_mode == "static":
        return TaskVerificationResult(
            root.name,
            root,
            family,
            source_trace,
            True,
            "static",
            reason=(
                "static and verifier AST checks passed (runtime controls skipped in static mode)"
            ),
        )

    ok, (ref_s, noop_s, wrong_s, alt_s), (m_tot, m_kill, m_err), ctrl_reason = (
        _run_runtime_controls(
            root,
            verify_mode=verify_mode,
            timeout_sec=timeout_sec,
            runner=runner,
            allow_task_env=allow_task_env,
            max_mutants=max_mutants,
            include_alt_valid=include_alt_valid,
        )
    )
    if not ok:
        return TaskVerificationResult(
            root.name,
            root,
            family,
            source_trace,
            False,
            verify_mode,
            reference_score=ref_s,
            noop_score=noop_s,
            wrong_score=wrong_s,
            alt_valid_score=alt_s,
            reason=ctrl_reason,
        )

    kill_rate = (m_kill / m_tot) if m_tot > 0 else None
    fail_reason = m_err or (
        f"mutant check produced 0 mutants (min_mutant_kill_rate={float(min_mutant_kill_rate):.2f})"
        if (float(min_mutant_kill_rate) > 0.0 and m_tot == 0)
        else (
            (
                f"mutant kill rate {kill_rate:.2f} ({m_kill}/{m_tot}) is below minimum "
                f"{float(min_mutant_kill_rate):.2f}"
            )
            if (kill_rate is not None and kill_rate < float(min_mutant_kill_rate) - SCORE_TOLERANCE)
            else None
        )
    )
    return TaskVerificationResult(
        root.name,
        root,
        family,
        source_trace,
        fail_reason is None,
        verify_mode,
        reference_score=ref_s,
        noop_score=noop_s,
        wrong_score=wrong_s,
        alt_valid_score=alt_s,
        mutants_total=m_tot,
        mutants_killed=m_kill,
        mutant_kill_rate=kill_rate,
        reason=fail_reason or "passed all controls and mutant kill-rate checks",
    )


def _read_task_signature_text(task_dir: Path) -> str:
    parts = (
        [(task_dir / "instruction.md").read_text(encoding="utf-8", errors="replace")]
        if (task_dir / "instruction.md").is_file()
        else []
    )
    tests_dir = task_dir / "tests"
    if tests_dir.is_dir():
        parts.extend(
            p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(tests_dir.rglob("*.py"))
            if p.is_file()
        )
    return "\n".join(parts)


def score_synthesized_tasks(
    results: Sequence[Any],
    *,
    pass_rates: Mapping[str, float] | None = None,
    target_pass_rate: float = DEFAULT_FRONTIER_TARGET_PASS_RATE,
    existing_task_texts: Sequence[str] = (),
    concentration: float = 5.0,
) -> list[FrontierTaskScore]:
    """Score synthesized tasks with Ornith multiplicative ``V * D(p*=0.2) * N`` and rank descending."""
    rates = pass_rates or {}
    seen_texts = list(existing_task_texts)
    scored = []
    for res in results:
        validity = (
            0.0
            if not res.passed
            else (
                max(0.0, min(1.0, float(res.mutant_kill_rate)))
                if res.mutant_kill_rate is not None
                else 1.0
            )
        )
        sig_text = _read_task_signature_text(res.task_dir) or f"{res.family} {res.task_id}"
        scored.append(
            score_frontier_task(
                res.task_id,
                validity=validity,
                pass_rate=float(rates.get(res.task_id, target_pass_rate)),
                novelty=compute_task_novelty(sig_text, seen_texts),
                target_pass_rate=target_pass_rate,
                concentration=concentration,
            )
        )
        if res.passed and sig_text.strip():
            seen_texts.append(sig_text)
    scored.sort(key=lambda item: (-item.score, -item.difficulty, item.task_id))
    return scored
