"""Safe virtual-FS replay, ATIF trace scanning, episode extraction, and Harbor bundle emission."""

from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.net.redact import redact_text

_WINDOWS_DRIVE_RE = re.compile(r"[A-Za-z]:\\{1,2}")
_HOMEBREW_RE = re.compile(r"/opt/homebrew/")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SAFE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_BASE_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@:-]*$")
_ATIF_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _scrub_text(text: str, *, scrub_homebrew: bool = False) -> str:
    """Redact all secrets, PII, and developer home-directory prefixes."""
    if not text:
        return text
    cleaned, _ = redact_text(
        text, redact_secrets=True, redact_pii=True, home_replacement="/workspace"
    )
    if scrub_homebrew:
        cleaned = _WINDOWS_DRIVE_RE.sub("/workspace/", _HOMEBREW_RE.sub("/usr/local/", cleaned))
    return cleaned


def _slugify(raw: str, *, max_len: int = 36) -> str:
    slug = _SLUG_RE.sub("-", raw.strip().lower()).strip("-") or "trace"
    return slug[:max_len].rstrip("-") or "trace"


def _stable_source_trace(file_name: str, session_key: str) -> str:
    digest = hashlib.sha256(f"{file_name}::{session_key}".encode("utf-8")).hexdigest()[:8]
    stem = _slugify(Path(file_name).stem, max_len=24)
    if session_key and session_key != Path(file_name).stem:
        return f"{stem}-{_slugify(session_key, max_len=16)}-{digest}"
    return f"{stem}-{digest}"


def _validate_base_image(base_image: Any) -> str:
    if (
        not isinstance(base_image, str)
        or not base_image
        or len(base_image) > 255
        or ".." in base_image
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in base_image)
        or not _BASE_IMAGE_RE.fullmatch(base_image)
    ):
        raise ActuatorRefusal(
            (
                f"Invalid base_image {base_image!r}: must match "
                "^[A-Za-z0-9][A-Za-z0-9._/@:-]*$, be <=255 chars, and contain no whitespace, "
                "control chars, or '..'."
            ),
            code="invalid_config",
        )
    return base_image


def _synthesize_atif_from_trace(trace: Mapping[str, Any]) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    prompt = str(trace.get("user_prompt") or "")
    if prompt:
        steps.append({"step_id": 1, "source": "user", "message": prompt})
    for idx, ev in enumerate(trace.get("events") or (), start=1):
        if not isinstance(ev, Mapping):
            continue
        kind = str(ev.get("kind") or "")
        mapping = {
            "bash": (
                "bash",
                {"command": str(ev.get("command") or "")},
                str(ev.get("output") or ""),
            ),
            "write": (
                "write_file",
                {"path": str(ev.get("path") or ""), "content": str(ev.get("content") or "")},
                "ok",
            ),
            "edit": (
                "edit_file",
                {
                    "path": str(ev.get("path") or ""),
                    "old_str": str(ev.get("old_str") or ""),
                    "new_str": str(ev.get("new_str") or ""),
                },
                "ok",
            ),
            "delete": ("delete_file", {"path": str(ev.get("path") or "")}, "ok"),
        }.get(kind)
        if mapping is None:
            continue
        fn_name, args, obs_text = mapping
        cid = f"call-{idx}"
        steps.append(
            {
                "step_id": len(steps) + 1,
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": cid, "function_name": fn_name, "arguments": args}],
                "observation": {"results": [{"source_call_id": cid, "content": obs_text}]},
            }
        )
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": str(trace.get("source_trace") or "synth-session"),
        "agent": {"name": str(trace.get("format") or "agent"), "version": "0.0.0"},
        "steps": steps,
    }


def _scan_trace_with_atif_scan(
    trace: Mapping[str, Any], *, require_atif_scan: bool, enable_atif_scan: bool
) -> tuple[bool, str]:
    if not enable_atif_scan and not require_atif_scan:
        return True, ""
    if importlib.util.find_spec("atif_scan") is None:
        if require_atif_scan:
            raise ActuatorRefusal(
                (
                    "Task synthesis requires atif-scan (require_atif_scan=True), but "
                    "atif_scan is not installed."
                ),
                code="atif_scan_unavailable",
            )
        return True, ""
    try:
        import atif_scan
    except ImportError:
        if require_atif_scan:
            raise ActuatorRefusal(
                (
                    "Task synthesis requires atif-scan (require_atif_scan=True), but "
                    "importing atif_scan failed."
                ),
                code="atif_scan_unavailable",
            ) from None
        return True, ""
    raw_atif = trace.get("raw_atif")
    has_raw = isinstance(raw_atif, Mapping) and str(
        raw_atif.get("schema_version", "")
    ).upper().startswith("ATIF")
    record = dict(raw_atif) if has_raw else _synthesize_atif_from_trace(trace)
    try:
        engine = atif_scan.Engine(atif_scan.builtin_detectors())
        try:
            parsed = atif_scan.parse_trace(record)
        except Exception:
            if not has_raw:
                raise
            parsed = atif_scan.parse_trace(_synthesize_atif_from_trace(trace))
        src = str(trace.get("source_trace") or "")
        assessments = engine.evaluate(
            parsed, atif_scan.Context(task=src if _ATIF_ID_RE.fullmatch(src) else None)
        )
        threshold = atif_scan.Severity.HIGH
    except Exception as exc:
        return False, f"atif-scan error: {exc}"
    flagged = sorted(
        {
            str(a.spec.id)
            for a in assessments
            if getattr(a, "counts", False)
            and getattr(a, "spec", None) is not None
            and a.spec.severity >= threshold
        }
    )
    return (False, "atif-scan flagged trace: " + ", ".join(flagged)) if flagged else (True, "")


def _rebase_project_path(raw_path: str, project_dir: str | None) -> str:
    if not raw_path or not project_dir:
        return raw_path
    base = project_dir.strip().replace("\\", "/").rstrip("/")
    p = raw_path.strip().replace("\\", "/")
    return (
        p[len(base) + 1 :]
        if (base and p.startswith(base + "/") and len(p) > len(base) + 1)
        else raw_path
    )


def _normalize_workspace_path(raw_path: str, *, project_dir: str | None = None) -> str | None:
    if (
        not isinstance(raw_path, str)
        or not raw_path
        or "\x00" in raw_path
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path)
    ):
        return None
    cleaned = _rebase_project_path(raw_path.strip(), project_dir)
    if not cleaned or re.match(r"^[A-Za-z]:", cleaned):
        return None
    cleaned = cleaned.replace("\\", "/")
    if cleaned.startswith("/"):
        if not cleaned.startswith("/workspace/"):
            return None
        cleaned = cleaned[len("/workspace/") :]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.endswith("/"):
        return None
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(
        p in (".", "..", ".git") or p.startswith("-") or not _SAFE_PATH_SEGMENT_RE.fullmatch(p)
        for p in parts
    ):
        return None
    posix = PurePosixPath(*parts)
    return None if (posix.is_absolute() or ".." in posix.parts) else posix.as_posix()


def _is_test_file(rel_path: str) -> bool:
    posix = PurePosixPath(rel_path)
    return posix.name.endswith(".py") and (
        posix.name in ("conftest.py",)
        or posix.name.startswith("test_")
        or posix.name.endswith("_test.py")
        or "tests" in posix.parts[:-1]
    )


def _is_test_entrypoint_name(name: str) -> bool:
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _replay_trace_vfs(trace: Mapping[str, Any]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    vfs: dict[str, str] = {}
    init_raw = trace.get("initial_files")
    if isinstance(init_raw, Mapping):
        for raw_p, content in init_raw.items():
            norm = _normalize_workspace_path(str(raw_p))
            if norm and isinstance(content, str):
                vfs[norm] = content
    initial_snapshot = dict(vfs)
    timeline = []
    for idx, ev in enumerate(trace.get("events") or ()):
        if not isinstance(ev, Mapping):
            continue
        kind = str(ev.get("kind") or "")
        changed = None
        norm = (
            _normalize_workspace_path(str(ev.get("path") or ""))
            if kind in ("write", "edit", "delete")
            else None
        )
        if kind == "write" and norm and isinstance(ev.get("content"), str):
            vfs[norm], changed = ev["content"], norm
        elif (
            kind == "edit"
            and norm
            and norm in vfs
            and isinstance(ev.get("old_str"), str)
            and isinstance(ev.get("new_str"), str)
        ):
            if ev["old_str"] and ev["old_str"] in vfs[norm]:
                vfs[norm], changed = vfs[norm].replace(ev["old_str"], ev["new_str"], 1), norm
            elif not ev["old_str"]:
                vfs[norm], changed = ev["new_str"], norm
        elif kind == "delete" and norm and norm in vfs:
            del vfs[norm]
            changed = norm
        timeline.append(
            {"index": idx, "event": dict(ev), "changed_path": changed, "vfs": dict(vfs)}
        )
    return initial_snapshot, timeline


def _split_impl_and_tests(vfs: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    impl = {}
    tests = {}
    for rel, content in sorted(vfs.items()):
        (tests if _is_test_file(rel) else impl)[rel] = content
    return impl, tests


def _count_python_defs(source: str) -> int:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0
    return sum(
        1
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def _synthesize_inline_verifier(command: str) -> dict[str, str]:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return {}
    code = next((tokens[i + 1] for i, t in enumerate(tokens[:-1]) if t == "-c"), None)
    if not code or "assert" not in code:
        return {}
    try:
        ast.parse(code)
    except SyntaxError:
        return {}
    indented = "\n".join(f"    {ln}" if ln.strip() else "" for ln in code.splitlines())
    return {"test_verifier.py": f"def test_inline_check():\n{indented}\n"}


@dataclass(frozen=True)
class _CandidateEpisode:
    source_trace: str
    family: str
    user_prompt: str
    before_impl: dict[str, str]
    after_impl: dict[str, str]
    test_files: dict[str, str]


def _extract_episodes(trace: Mapping[str, Any], families: Sequence[str]) -> list[_CandidateEpisode]:
    initial_vfs, timeline = _replay_trace_vfs(trace)
    if not timeline:
        return []
    pass_idx = [
        i
        for i, s in enumerate(timeline)
        if s["event"].get("kind") == "bash"
        and s["event"].get("is_test")
        and s["event"].get("test_passed") is True
    ]
    fail_idx = [
        i
        for i, s in enumerate(timeline)
        if s["event"].get("kind") == "bash"
        and s["event"].get("is_test")
        and s["event"].get("test_passed") is False
    ]
    if not pass_idx:
        return []
    last_pass = pass_idx[-1]
    after_impl, pass_tests = _split_impl_and_tests(timeline[last_pass]["vfs"])
    pass_tests = pass_tests or _synthesize_inline_verifier(
        str(timeline[last_pass]["event"].get("command") or "")
    )
    if not after_impl or not pass_tests:
        return []

    src = str(trace.get("source_trace") or "trace")
    prompt = str(trace.get("user_prompt") or "").strip()
    req = set(families)
    episodes = []
    claimed_repair = claimed_extend = False
    if "repair" in req:
        for fi in reversed([fi for fi in fail_idx if fi < last_pass]):
            before_impl, _ = _split_impl_and_tests(timeline[fi]["vfs"])
            if before_impl and before_impl != after_impl:
                episodes.append(
                    _CandidateEpisode(src, "repair", prompt, before_impl, after_impl, pass_tests)
                )
                claimed_repair = True
                break
    init_impl, _ = _split_impl_and_tests(initial_vfs)
    if "extend" in req:
        if len(pass_idx) >= 2:
            b_impl, f_tests = _split_impl_and_tests(timeline[pass_idx[0]]["vfs"])
            if b_impl and b_impl != after_impl and pass_tests != f_tests:
                episodes.append(
                    _CandidateEpisode(src, "extend", prompt, b_impl, after_impl, pass_tests)
                )
                claimed_extend = True
        if not claimed_extend and not claimed_repair and init_impl and init_impl != after_impl:
            grew = len(after_impl) > len(init_impl) or any(
                _count_python_defs(after_impl[p]) > _count_python_defs(init_impl[p])
                for p in init_impl
                if p.endswith(".py") and p in after_impl and init_impl[p] != after_impl[p]
            )
            if grew:
                episodes.append(
                    _CandidateEpisode(src, "extend", prompt, init_impl, after_impl, pass_tests)
                )
                claimed_extend = True
    if (
        "build" in req
        and not claimed_repair
        and not claimed_extend
        and any(p not in init_impl for p in after_impl)
    ):
        episodes.append(_CandidateEpisode(src, "build", prompt, init_impl, after_impl, pass_tests))
    return episodes


def _render_task_toml(
    *,
    source_trace: str,
    family: str,
    base_image: str,
    cpus: int,
    memory_mb: int,
    agent_timeout_sec: float,
    verifier_timeout_sec: float,
) -> str:
    q = lambda v: json.dumps(v, ensure_ascii=False)
    content = (
        f"[metadata]\nsource_trace = {q(source_trace)}\nfamily = {q(source_trace)}\n"
        f"synth_family = {q(family)}\ncategory = {q(family)}\n"
        f'synthesized_by = "actuator.task_synth"\nlicense = "proprietary-derived"\nbase_image = {q(base_image)}\n\n'
        f'[environment]\nnetwork_mode = "no-network"\ncpus = {int(cpus)}\nmemory_mb = {int(memory_mb)}\n\n'
        f'[agent]\ntimeout_sec = {float(agent_timeout_sec):.1f}\nnetwork_mode = "no-network"\n\n'
        f'[verifier]\ntimeout_sec = {float(verifier_timeout_sec):.1f}\nnetwork_mode = "no-network"\n'
    )
    tomllib.loads(content)
    return content


def _render_solution_script(after_impl: Mapping[str, str], before_impl: Mapping[str, str]) -> str:
    """Emit a shell-injection-safe bash solution script embedding ``_task_synth_solve_tpl.py``."""
    writes = []
    for rel in sorted(after_impl):
        if _normalize_workspace_path(rel) != rel:
            raise ActuatorRefusal(
                f"Unsafe workspace path in synthesized solution: {rel!r}.", code="invalid_config"
            )
        writes.append(
            {"path": rel, "b64": base64.b64encode(after_impl[rel].encode("utf-8")).decode("ascii")}
        )
    deletes = []
    for rel in sorted(set(before_impl) - set(after_impl)):
        if _normalize_workspace_path(rel) != rel:
            raise ActuatorRefusal(
                f"Unsafe workspace delete path in synthesized solution: {rel!r}.",
                code="invalid_config",
            )
        deletes.append(rel)
    payload_b64 = base64.b64encode(
        json.dumps(
            {"writes": writes, "deletes": deletes}, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).decode("ascii")
    tpl = Path(__file__).with_name("_task_synth_solve_tpl.py").read_text(encoding="utf-8")
    return (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"\nPYTHON_BIN="${PYTHON_BIN:-python3}"\n'
        f'mkdir -p "${{WORKSPACE_DIR}}"\nPAYLOAD_BASE64="{payload_b64}"\nexport PAYLOAD_BASE64\n'
        f'"${{PYTHON_BIN}}" - "${{WORKSPACE_DIR}}" <<\'PY\'\n{tpl.rstrip()}\nPY\n'
    )


def _render_test_sh() -> str:
    """Emit an offline Harbor verifier script embedding ``_task_synth_verify_tpl.py``."""
    tpl = Path(__file__).with_name("_task_synth_verify_tpl.py").read_text(encoding="utf-8")
    return (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'REWARD_PATH="${REWARD_PATH:-/logs/verifier/reward.txt}"\nWORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"\n'
        'TEST_DIR="$(cd "$(dirname "$0")" && pwd)"\nPYTHON_BIN="${PYTHON_BIN:-python3}"\n'
        'mkdir -p "$(dirname "${REWARD_PATH}")"\nexport PYTHONDONTWRITEBYTECODE=1\n'
        'export PYTHONPATH="${WORKSPACE_DIR}:${TEST_DIR}${PYTHONPATH:+:${PYTHONPATH}}"\n'
        'if "${PYTHON_BIN}" -m pytest --version >/dev/null 2>&1; then\n'
        '  if "${PYTHON_BIN}" -m pytest -q -p no:cacheprovider "${TEST_DIR}"; then\n'
        "    printf '1\\n' > \"${REWARD_PATH}\"\n  else\n    printf '0\\n' > \"${REWARD_PATH}\"\n  fi\n"
        "  exit 0\nfi\n"
        f'if "${{PYTHON_BIN}}" - "${{TEST_DIR}}" <<\'PYEOF\'\n{tpl.rstrip()}\nPYEOF\n'
        "then\n  printf '1\\n' > \"${REWARD_PATH}\"\nelse\n  printf '0\\n' > \"${REWARD_PATH}\"\nfi\nexit 0\n"
    )


def _render_instruction(
    episode: _CandidateEpisode, *, llm_fn: Callable[[str], str] | None = None
) -> str:
    scrubbed_prompt = _scrub_text(episode.user_prompt, scrub_homebrew=True).strip()
    files_list = "\n".join(f"- `{p}`" for p in sorted(episode.after_impl))
    verb = {
        "repair": "Fix the bug in the workspace implementation",
        "build": "Implement the required functionality in the workspace",
        "extend": "Extend the existing workspace implementation with the requested behavior",
    }.get(episode.family, "Complete the software engineering task in the workspace")
    default_text = (
        f"# Task ({episode.family})\n\n{verb} under `/workspace` so that all behavior checks "
        "pass offline.\n\n"
    )
    if scrubbed_prompt:
        default_text += f"## Request\n\n{scrubbed_prompt}\n\n"
    default_text += f"## Workspace Files\n\n{files_list}\n"
    if llm_fn is not None:
        try:
            enriched = llm_fn(
                (
                    "Rewrite the following engineering task instruction concisely and "
                    "clearly without revealing implementation solutions or benchmark "
                    "metadata.\n\n"
                )
                + default_text
            )
        except Exception:
            enriched = ""
        if isinstance(enriched, str) and enriched.strip():
            return _scrub_text(enriched.strip(), scrub_homebrew=True) + "\n"
    return default_text


def _emit_task_bundle(
    task_dir: Path,
    episode: _CandidateEpisode,
    *,
    base_image: str,
    cpus: int,
    memory_mb: int,
    agent_timeout_sec: float,
    verifier_timeout_sec: float,
    llm_fn: Callable[[str], str] | None = None,
) -> None:
    validated_image = _validate_base_image(base_image)
    if task_dir.exists():
        shutil.rmtree(task_dir)
    env_dir = task_dir / "environment"
    ws_dir = task_dir / "environment" / "workspace"
    sol_dir = task_dir / "solution"
    tests_dir = task_dir / "tests"
    for d in (ws_dir, sol_dir, tests_dir):
        d.mkdir(parents=True, exist_ok=True)
    before = {p: _scrub_text(c) for p, c in episode.before_impl.items()}
    after = {p: _scrub_text(c) for p, c in episode.after_impl.items()}
    tests = {p: _scrub_text(c) for p, c in episode.test_files.items()}

    (env_dir / "Dockerfile").write_text(
        f"FROM {validated_image}\nWORKDIR /workspace\nCOPY workspace/ /workspace/\n",
        encoding="utf-8",
    )
    if before:
        for rel, content in sorted(before.items()):
            dest = ws_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
    else:
        (ws_dir / ".gitkeep").write_text("", encoding="utf-8")

    (task_dir / "task.toml").write_text(
        _render_task_toml(
            source_trace=episode.source_trace,
            family=episode.family,
            base_image=validated_image,
            cpus=cpus,
            memory_mb=memory_mb,
            agent_timeout_sec=agent_timeout_sec,
            verifier_timeout_sec=verifier_timeout_sec,
        ),
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        _render_instruction(episode, llm_fn=llm_fn), encoding="utf-8"
    )
    solve_sh = sol_dir / "solve.sh"
    solve_sh.write_text(_render_solution_script(after, before), encoding="utf-8")
    os.chmod(solve_sh, 0o755)
    test_sh = tests_dir / "test.sh"
    test_sh.write_text(_render_test_sh(), encoding="utf-8")
    os.chmod(test_sh, 0o755)

    mapped = [
        (
            PurePosixPath(*p.parts[1:])
            if (p.parts and p.parts[0] == "tests" and len(p.parts) > 1)
            else p,
            c,
        )
        for rel, c in sorted(tests.items())
        for p in (PurePosixPath(rel),)
    ]
    if mapped and not any(_is_test_entrypoint_name(p.name) for p, _ in mapped):
        prom = next(
            (
                i
                for i, (p, c) in enumerate(mapped)
                if p.name not in ("conftest.py", "__init__.py")
                and ("def test_" in c or "assert " in c)
            ),
            None,
        )
        if prom is None:
            prom = next(
                (
                    i
                    for i, (p, _) in enumerate(mapped)
                    if p.name not in ("conftest.py", "__init__.py")
                ),
                None,
            )
        if prom is not None:
            mapped[prom] = (
                mapped[prom][0].with_name(f"test_{mapped[prom][0].name}"),
                mapped[prom][1],
            )
    used: set[str] = set()
    for target_rel, content in mapped:
        if target_rel.as_posix() in used:
            n = 2
            while target_rel.with_name(f"{target_rel.stem}_{n}.py").as_posix() in used:
                n += 1
            target_rel = target_rel.with_name(f"{target_rel.stem}_{n}.py")
        used.add(target_rel.as_posix())
        dest = tests_dir / target_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
