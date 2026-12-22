"""Real sandbox security invariants: compose/symlink/env-file/vLLM/HMAC refusals & grader guards."""

from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path
from typing import Any

import pytest

from actuator.adapters.trl.harbor_openenv import (
    ALLOWED_UPSTREAM_PATHS,
    TASK_CAP_DROP,
    SandboxSecurityError,
    TrajectoryAuthManager,
    assert_task_sandbox_safe,
    build_container_env,
    build_guarded_capture_asgi,
    build_hardened_compose_overlay,
    is_allowed_upstream_path,
    sanitize_compose_and_task,
    sanitize_headers_and_secrets,
    stage_isolated_task,
    write_sanitized_trace,
)
from actuator.harness.contracts import HarnessTarget, MDEEstimate, QualifiedTaskSplit
from actuator.harness.grader_guards import (
    CompleteTaskTokenAccount,
    GraderLeakError,
    assert_no_grader_verdicts,
    assert_no_grader_verdicts_in_text,
    check_candidate_files_for_grader_leaks,
    ignored_actuator_manifest_files,
    redact_grader_verdict_tokens,
)
from actuator.harness.hygiene import run_verifier_hygiene


def _make_task(
    root: Path,
    name: str,
    *,
    compose_body: str | None = None,
    task_toml_extra: str = "",
) -> Path:
    task_dir = root / name
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    (task_dir / "task.toml").write_text(
        f"[verifier]\ntimeout_sec = 60.0\n{task_toml_extra}\n", encoding="utf-8"
    )
    (task_dir / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\nexit 0\n", encoding="utf-8"
    )
    (task_dir / "solution" / "solve.sh").write_text(
        "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
    )
    if compose_body is not None:
        (task_dir / "environment").mkdir(parents=True, exist_ok=True)
        (task_dir / "environment" / "docker-compose.yaml").write_text(
            compose_body, encoding="utf-8"
        )
    return task_dir


# ---------------------------------------------------------------------------
# 1. Upstream Route Allowlist, HMAC Trajectory Auth & Guarded Capture ASGI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(ALLOWED_UPSTREAM_PATHS))
def test_allowed_upstream_paths_pass(path: str) -> None:
    assert is_allowed_upstream_path(path) is True


@pytest.mark.parametrize(
    "bad_path",
    [
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
        "/sleep",
        "/wake_up",
        "/pause",
        "/resume",
        "/collective_rpc",
        "/init_communicator",
        "/sessions",
        "/v1/chat/completions?redirect=/sleep",
        "/v1/chat/completions#/sleep",
        "/v1/chat/completions;/../sleep",
        "/v1/chat/completions/../load_lora_adapter",
        "/v1/models/..%2f..%2fsleep",
        "/v1/chat/completions%3ffoo=bar",
        "//v1/chat/completions",
        "/v1/chat/completions\\..\\sleep",
        "http://127.0.0.1:8000/v1/chat/completions",
        "",
    ],
)
def test_vllm_control_and_traversal_paths_denied(bad_path: str) -> None:
    assert is_allowed_upstream_path(bad_path) is False


def test_trajectory_auth_manager_hmac_verification() -> None:
    mgr = TrajectoryAuthManager(run_id="run-sec01")
    other = TrajectoryAuthManager(run_id="run-sec01")
    assert len(mgr.run_secret) >= 32
    assert mgr.run_secret not in repr(mgr)

    tok = mgr.issue_token("grp-a", "task-1-a0")
    assert tok.startswith("run-sec01.grp-a.task-1-a0.")
    assert mgr.verify_token(tok) is True
    assert mgr.verify_token(tok, expected_group_id="grp-a", expected_traj_id="task-1-a0") is True

    tampered_sig = tok[:-1] + ("0" if tok[-1] != "0" else "1")
    assert mgr.verify_token(tampered_sig) is False
    assert mgr.verify_token(tok.replace("grp-a", "grp-b")) is False
    assert mgr.verify_token(tok, expected_group_id="grp-b") is False
    assert mgr.verify_token(None) is False
    assert mgr.verify_token("") is False
    assert other.verify_token(tok) is False


def test_guarded_capture_asgi_blocks_control_routes_and_unauthenticated_calls() -> None:
    mgr = TrajectoryAuthManager(run_id="run-asgi")
    valid_tok = mgr.issue_token("grp-0", "task-a0")
    health_tok = "internal-health-secret-token"
    reached: list[tuple[str, str]] = []

    async def inner_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        hdrs = {k.decode().lower(): v.decode() for k, v in scope.get("headers") or []}
        reached.append((scope["path"], hdrs.get("authorization", "")))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b'{"ok":true}', "more_body": False})

    app = build_guarded_capture_asgi(
        inner_app,
        auth_manager=mgr,
        internal_health_token=health_tok,
        session_token_map={valid_tok: "s_mapped_123"},
    )

    async def _call(path: str, headers: list[tuple[bytes, bytes]], qs: bytes = b"") -> int:
        status_holder: list[int] = []

        async def _recv() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                status_holder.append(int(msg["status"]))

        await app(
            {"type": "http", "path": path, "query_string": qs, "headers": headers},
            _recv,
            _send,
        )
        return status_holder[0]

    async def _run() -> None:
        auth_hdr = [(b"authorization", f"Bearer {valid_tok}".encode())]
        assert await _call("/v1/load_lora_adapter", auth_hdr) == 403
        assert await _call("/sleep", auth_hdr) == 403
        assert await _call("/sessions", auth_hdr) == 403
        assert await _call("/health", auth_hdr) == 403
        assert await _call("/v1/chat/completions", auth_hdr, qs=b"x=1") == 403
        assert await _call("/v1/chat/completions", []) == 401
        assert await _call("/v1/chat/completions", [(b"authorization", b"Bearer invalid")]) == 401
        assert await _call("/v1/chat/completions", auth_hdr) == 200
        assert await _call("/health", [(b"x-actuator-internal-health", health_tok.encode())]) == 200

    asyncio.run(_run())
    assert ("/v1/chat/completions", "Bearer s_mapped_123") in reached
    assert not any(p in ("/v1/load_lora_adapter", "/sleep", "/sessions") for p, _ in reached)


# ---------------------------------------------------------------------------
# 2. Header Stripping, Trace Permissions, Hardened Overlay & Minimal Env
# ---------------------------------------------------------------------------


def test_header_strip_secret_redaction_and_secure_permissions(tmp_path: Path) -> None:
    tok_sk = "sk-" + "canarysecretvalue001"
    tok_hf = "hf_" + "canaryhuggingface002"
    tok_ghp = "gh" + "p_canarygithubtoken003"
    tok_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    tok_pem = (
        "-----BEGIN " + "PRIVATE KEY-----\n"
        "MIIEvCanaryKeyMaterialPayloadData\n"
        "-----END " + "PRIVATE KEY-----"
    )
    tok_bearer = "Bearer " + "top_secret_token_9999"

    raw_headers = {
        "Authorization": tok_bearer,
        "X-API-Key": tok_sk,
        "Cookie": "session=abc",
        "Set-Cookie": "sid=xyz",
        "Proxy-Authorization": "Basic deadbeef",
        "X-Trace-Note": f"leaked {tok_hf} and {tok_aws}",
    }
    raw_body = f"{tok_sk}\n{tok_hf}\n{tok_ghp}\n{tok_aws}\n{tok_pem}\n{tok_bearer}"

    clean_headers, clean_body = sanitize_headers_and_secrets(raw_headers, raw_body)
    for stripped in ("authorization", "x-api-key", "cookie", "set-cookie", "proxy-authorization"):
        assert stripped not in {k.lower() for k in clean_headers}
    assert tok_hf not in clean_headers["X-Trace-Note"]
    assert tok_aws not in clean_headers["X-Trace-Note"]
    for secret in (
        tok_sk,
        tok_hf,
        tok_ghp,
        tok_aws,
        "MIIEvCanaryKeyMaterial",
        "top_secret_token_9999",
    ):
        assert secret not in clean_body

    trace_dir = tmp_path / "traces"
    trace_file = write_sanitized_trace(
        trace_dir / "rollout.json", headers=raw_headers, body_text=raw_body
    )
    assert stat.S_IMODE(trace_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(trace_file.stat().st_mode) == 0o600
    disk_text = trace_file.read_text(encoding="utf-8")
    for secret in (
        tok_sk,
        tok_hf,
        tok_ghp,
        tok_aws,
        "MIIEvCanaryKeyMaterial",
        "top_secret_token_9999",
    ):
        assert secret not in disk_text


def test_hardened_overlay_and_minimal_container_env() -> None:
    target = HarnessTarget(
        name="pi",
        dataset="local",
        pids_limit=128,
        memory_mb=2048,
        allow_task_env=("SAFE_FLAG",),
    )
    overlay = build_hardened_compose_overlay(target, run_id="run-1", run_network="actuator-run-1")
    main = overlay["services"]["main"]
    assert main["cap_drop"] == list(TASK_CAP_DROP)
    assert "no-new-privileges:true" in main["security_opt"]
    assert main["pids_limit"] == 128
    assert main["mem_limit"] == main["memswap_limit"] == "2048m"
    assert not {"networks", "network_mode", "extra_hosts"} & set(main)
    assert overlay["networks"] == {"default": {"name": "actuator-run-1", "external": True}}
    with pytest.raises(SandboxSecurityError):
        build_hardened_compose_overlay(target, run_id="run-1", run_network="host")

    host_env = {
        "HF_TOKEN": "hf_" + "secret" * 4,
        "AWS_SECRET_ACCESS_KEY": "super-secret",
        "OPENAI_API_KEY": "sk-" + "hostkey" * 4,
        "SAFE_FLAG": "enabled",
    }
    env = build_container_env(
        target,
        proxy_url="http://127.0.0.1:41234",
        traj_token="run-1.grp.t0." + "a" * 64,
        host_env=host_env,
    )
    assert set(env.keys()) == {
        "PATH",
        "HOME",
        "LANG",
        "TERM",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "SAFE_FLAG",
    }
    assert "HF_TOKEN" not in env and "AWS_SECRET_ACCESS_KEY" not in env
    with pytest.raises(SandboxSecurityError):
        build_container_env(
            target,
            proxy_url="http://127.0.0.1:41234",
            traj_token="run-1.grp.t0." + "a" * 64,
            host_env=host_env,
            task_env={"LEAK": "${HF_TOKEN}"},
        )


# ---------------------------------------------------------------------------
# 3. Docker Compose, env_file, task.toml & Symlink Escape Refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("compose_yaml", "expected_fragment"),
    [
        ("services:\n  main:\n    image: alpine:3.20\n    privileged: true\n", "privileged"),
        ("services:\n  main:\n    image: alpine:3.20\n    network_mode: host\n", "network_mode"),
        ("services:\n  main:\n    image: alpine:3.20\n    pid: host\n", "pid"),
        ("services:\n  main:\n    image: alpine:3.20\n    ipc: host\n", "ipc"),
        ("services:\n  main:\n    image: alpine:3.20\n    cap_add: [SYS_ADMIN]\n", "cap_add"),
        (
            "services:\n  main:\n    image: alpine:3.20\n    devices: [/dev/sda:/dev/sda]\n",
            "devices",
        ),
        (
            "services:\n  main:\n    image: alpine:3.20\n    volumes:\n      - /var/run/docker.sock:/var/run/docker.sock\n",
            "docker.sock",
        ),
        (
            "services:\n  main:\n    image: alpine:3.20\n    volumes:\n      - /:/hostroot\n",
            "forbidden host path",
        ),
        (
            "services:\n  main:\n    image: alpine:3.20\n    volumes:\n      - ~/.ssh:/root/.ssh\n",
            "forbidden host path",
        ),
        (
            "services:\n  main:\n    image: alpine:3.20\n    volumes:\n      - ./tests:/tests:ro\n",
            "pre-mounts /tests",
        ),
        (
            "services:\n  main:\n    image: alpine:3.20\n    extra_hosts:\n      - host.docker.internal:host-gateway\n",
            "extra_hosts",
        ),
        ("services:\n  main:\n    networks: [x]\nnetworks:\n  x: {}\n", "networks"),
        ("services:\n  main: {}\n  helper:\n    image: alpine:3.20\n", "adds service 'helper'"),
        ("services:\n  main:\n    volumes:\n      - ../solution:/sol:ro\n", "solution/"),
        ("services:\n  main:\n    build:\n      context: /\n", "environment/Dockerfile"),
        ("services:\n  main:\n    environment: [ANTHROPIC_API_KEY]\n", "ANTHROPIC_API_KEY"),
        ("services:\n  main:\n    environment: [OPENAI_API_KEY=x]\n", "OPENAI_API_KEY"),
        ("services:\n  main:\n    security_opt: [seccomp:unconfined]\n", "security_opt"),
        ("services:\n  main:\n    security_opt: [no-new-privileges:false]\n", "security_opt"),
    ],
)
def test_compose_escape_vectors_refused(
    tmp_path: Path, compose_yaml: str, expected_fragment: str
) -> None:
    task_dir = _make_task(tmp_path, "evil-task", compose_body=compose_yaml)
    violations = sanitize_compose_and_task(task_dir)
    assert any(expected_fragment in v for v in violations), violations
    with pytest.raises(SandboxSecurityError):
        assert_task_sandbox_safe(task_dir)


def test_env_file_and_task_toml_and_environment_symlink_refusals(tmp_path: Path) -> None:
    clean = _make_task(
        tmp_path,
        "clean-task",
        compose_body=(
            "services:\n  main:\n    environment: [TOOL_HOME=/opt/tool]\n"
            "    env_file:\n      - vars.env\n    security_opt: [no-new-privileges:true]\n"
        ),
        task_toml_extra='[environment]\ndocker_image = "python:3.12-slim"\n',
    )
    (clean / "environment" / "vars.env").write_text(
        "# comment\nexport A=1\nB=2\n", encoding="utf-8"
    )
    assert sanitize_compose_and_task(clean) == []

    for idx, bad_line in enumerate(
        (
            "ANTHROPIC_API_KEY\n",
            "OPENAI_BASE_URL=http://elsewhere\n",
            "LEAKED=${ANTHROPIC_API_KEY}\n",
        )
    ):
        task = _make_task(
            tmp_path, f"envfile-{idx}", compose_body="services:\n  main:\n    env_file: vars.env\n"
        )
        (task / "environment" / "vars.env").write_text(f"GOOD=1\n{bad_line}", encoding="utf-8")
        assert len(sanitize_compose_and_task(task)) == 1

    reserved = _make_task(
        tmp_path, "reserved-toml", task_toml_extra='[environment.env]\nOPENAI_API_KEY = "x"\n'
    )
    assert any("OPENAI_API_KEY" in v for v in sanitize_compose_and_task(reserved))

    leaking = _make_task(
        tmp_path,
        "leak-toml",
        task_toml_extra='[environment.env]\nAPI_SECRET = "${SECRET_HOST_KEY}"\n',
    )
    assert any("SECRET_HOST_KEY" in v for v in sanitize_compose_and_task(leaking))
    assert sanitize_compose_and_task(leaking, allow_task_env=("SECRET_HOST_KEY",)) == []

    # Symlink inside environment/ pointing to ../solution/solve.sh or ../tests/test.sh refused before copy
    for target_rel in ("../solution/solve.sh", "../tests/test.sh"):
        t_link = _make_task(tmp_path, f"link-{Path(target_rel).stem}")
        (t_link / "environment").mkdir(exist_ok=True)
        (t_link / "environment" / "Dockerfile").write_text("FROM alpine:3.20\n", encoding="utf-8")
        (t_link / "environment" / "hint.md").symlink_to(target_rel)
        assert sanitize_compose_and_task(t_link)
        staged = tmp_path / f"staged-{t_link.name}"
        with pytest.raises(SandboxSecurityError):
            stage_isolated_task(t_link, staged)
        assert not staged.exists()

    # Hygiene quarantines tasks failing static audit before running any container
    report = run_verifier_hygiene([t_link], dataset="test", runner=lambda *_args: (1.0, None))
    assert report.checks_total == 0
    assert [q.task_id for q in report.quarantined] == [t_link.name]


# ---------------------------------------------------------------------------
# 4. Salvaged Grader-Verdict Leak Guards (actuator.harness.grader_guards)
# ---------------------------------------------------------------------------


def test_grader_guards_tree_text_symlink_and_token_account(tmp_path: Path) -> None:
    split = QualifiedTaskSplit(
        dataset="bench",
        harness_name="pi",
        base_model="Qwen/Qwen3-0.6B",
        train_ids=("train-task-01",),
        dev_ids=("dev-secret-alpha",),
        test_ids=("test_secret_beta",),
        all_fail_ids=(),
        all_pass_ids=(),
        family_map={"train-task-01": "f1", "dev-secret-alpha": "f2", "test_secret_beta": "f3"},
        median_passing_tool_calls={},
        split_digests={"train": "a" * 64, "dev": "b" * 64, "test": "c" * 64},
        mde=MDEEstimate(1, 1, 0.25, 0.1, 1, True, "ok"),
    )

    # Clean harness tree with Actuator manifest passes
    tree = tmp_path / "harness_tree"
    tree.mkdir()
    (tree / "agent.py").write_text(
        "def solve(prompt: str) -> str:\n    return prompt.strip()\n", encoding="utf-8"
    )
    (tree / "manifest.json").write_text(
        json.dumps({"patch_id": "p-1", "base_surface_sha256": "a" * 64, "note": "verdict.json"}),
        encoding="utf-8",
    )
    ignored = ignored_actuator_manifest_files(tree)
    assert ignored == ("manifest.json",)
    assert_no_grader_verdicts(tree, split=split, ignore_root_files=ignored)

    # Leaked grader verdict token in file raises GraderLeakError
    (tree / "leak.py").write_text("# read reward.txt and verdict.json\n", encoding="utf-8")
    with pytest.raises(GraderLeakError) as leak_exc:
        assert_no_grader_verdicts(tree, split=split, ignore_root_files=ignored)
    assert leak_exc.value.findings
    (tree / "leak.py").unlink()

    # Leaked held-out dev/test task_id (even with '-'/'_' separator swap) raises GraderLeakError
    (tree / "prompt.txt").write_text(
        "Special case for dev_secret_alpha and test-secret-beta\n", encoding="utf-8"
    )
    with pytest.raises(GraderLeakError) as id_exc:
        assert_no_grader_verdicts(tree, split=split, ignore_root_files=ignored)
    assert len(id_exc.value.findings) >= 2
    (tree / "prompt.txt").unlink()

    # Escaping file symlink and escaping directory symlink both fail closed
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("clean content", encoding="utf-8")
    (tree / "escape.txt").symlink_to(outside)
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts(tree, split=split, ignore_root_files=ignored)
    (tree / "escape.txt").unlink()

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (tree / "escape_dir").symlink_to(outside_dir)
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts(tree, split=split, ignore_root_files=ignored)
    (tree / "escape_dir").unlink()

    # Text / in-memory candidate checks & redaction
    raw_reflection = "Observed grader_output in test_outputs.py for dev-secret-alpha"
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts_in_text(raw_reflection, split=split)
    assert check_candidate_files_for_grader_leaks({"a.py": raw_reflection}, split=split)
    redacted = redact_grader_verdict_tokens(raw_reflection, split=split)
    assert "grader_output" not in redacted
    assert "test_outputs.py" not in redacted
    assert "dev-secret-alpha" not in redacted
    assert_no_grader_verdicts_in_text(redacted, split=split)

    # CompleteTaskTokenAccount accounting & negative-value refusal
    acct = CompleteTaskTokenAccount()
    acct.record(authorship=100, selection=50, retries=25, failures=25, completed_tasks=2)
    assert acct.total_tokens == 200
    assert acct.tokens_per_completed_task == pytest.approx(100.0)
    with pytest.raises(ValueError):
        acct.record(authorship=-1)


# ---------------------------------------------------------------------------
# 5. Task-Synth Path/Dockerfile/External-Solve/Symlink/Zero-Mutant Guards
# ---------------------------------------------------------------------------


def test_task_synth_path_base_image_external_solve_symlink_and_zero_mutant_guards(
    tmp_path: Path,
) -> None:
    from actuator.errors import ActuatorRefusal
    from actuator.harness._task_synth_parse import (
        _collect_safe_trace_files,
        _normalize_workspace_path,
        _render_solution_script,
        _validate_base_image,
    )
    from actuator.harness._task_synth_verify import (
        _extract_solved_files_pure_python,
        _parse_solution_payload,
        verify_synthesized_task,
    )

    for bad_path in (
        "$(id).py",
        "`whoami`.py",
        "foo;rm.py",
        "a b.py",
        "../escape.py",
        ".git/config",
        "/etc/passwd",
        "-rf.py",
        "C:\\evil.py",
    ):
        assert _normalize_workspace_path(bad_path) is None
    assert _normalize_workspace_path("pkg/calc_v1.py") == "pkg/calc_v1.py"
    assert _normalize_workspace_path("/workspace/src/app.py") == "src/app.py"
    with pytest.raises(ActuatorRefusal) as bad_script_exc:
        _render_solution_script({"$(id).py": "x = 1\n"}, {})
    assert bad_script_exc.value.code == "invalid_config"

    for bad_img in (
        "python:3.11\nRUN id",
        "python:3.12-slim --mount=type=bind",
        "python:3.12-slim;id",
        "../evil:latest",
        "",
        "a" * 256,
    ):
        with pytest.raises(ActuatorRefusal) as img_exc:
            _validate_base_image(bad_img)
        assert img_exc.value.code == "invalid_config"
    assert _validate_base_image("python:3.12-slim") == "python:3.12-slim"

    td = tmp_path / "synth-task"
    (td / "environment" / "workspace").mkdir(parents=True)
    (td / "environment" / "workspace" / "calc.py").write_text(
        "def marker():\n    raise RuntimeError()\n", encoding="utf-8"
    )
    (td / "tests").mkdir()
    (td / "tests" / "test_calc.py").write_text(
        "from calc import marker\ndef test_marker():\n    assert marker() is None\n",
        encoding="utf-8",
    )
    (td / "tests" / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (td / "task.toml").write_text("[verifier]\ntimeout_sec = 60.0\n", encoding="utf-8")
    (td / "solution").mkdir()
    safe_script = _render_solution_script(
        {"calc.py": "def marker():\n    pass\n"},
        {"calc.py": "def marker():\n    raise RuntimeError()\n"},
    )
    assert "PAYLOAD_BASE64=" in safe_script and "calc.py" not in safe_script
    (td / "solution" / "solve.sh").write_text(safe_script, encoding="utf-8")
    assert _extract_solved_files_pure_python(td)[1:] == (
        {"calc.py": "def marker():\n    pass\n"},
        None,
    )

    runner = lambda _d, ctrl: (1.0 if ctrl in ("reference", "alt_valid") else 0.0, None)
    zero_res = verify_synthesized_task(
        td, verify_mode="docker", min_mutant_kill_rate=0.5, runner=runner
    )
    assert zero_res.passed is False and zero_res.mutants_total == 0

    pwned = tmp_path / "pwned.txt"
    (td / "solution" / "solve.sh").write_text(
        f"#!/usr/bin/env bash\necho hacked > {pwned}\n", encoding="utf-8"
    )
    assert _parse_solution_payload(td / "solution" / "solve.sh")[0] is None
    assert _extract_solved_files_pure_python(td)[2] is not None
    assert (
        verify_synthesized_task(td, verify_mode="docker", runner=runner).passed is False
        and not pwned.exists()
    )

    outside, traces_dir = tmp_path / "outside_traces", tmp_path / "traces_in"
    outside.mkdir()
    traces_dir.mkdir()
    (outside / "secret.jsonl").write_text("{}\n", encoding="utf-8")
    legit = traces_dir / "legit.jsonl"
    legit.write_text("{}\n", encoding="utf-8")
    (traces_dir / "link_file.jsonl").symlink_to(outside / "secret.jsonl")
    (traces_dir / "link_dir").symlink_to(outside)
    (traces_dir / "broken.jsonl").symlink_to(tmp_path / "missing.jsonl")
    assert _collect_safe_trace_files(traces_dir) == [legit]


# ---------------------------------------------------------------------------
# 6. Behavioral Semantic Floor (Disjointness, Allowlist, Tamper, Hint Leakage)
# ---------------------------------------------------------------------------


def test_semantic_floor_disjointness_unauthorized_edit_tamper_and_hint_leakage(
    tmp_path: Path,
) -> None:
    from actuator.harness.contracts import HarnessSurface, HygieneTaskStatus
    from actuator.harness.semantic_floor import (
        SemanticFloorGuard,
        SemanticFloorViolation,
        assert_surface_disjoint,
        diff_allowlisted_surface,
        scan_benchmark_hint_leakage,
    )

    editable, floor = tmp_path / "editable", tmp_path / "readonly_floor"
    (editable / "skills").mkdir(parents=True)
    floor.mkdir()
    (editable / "system_prompt.md").write_text("Base prompt.\n", encoding="utf-8")
    (editable / "protected_policy.yaml").write_text("strict: true\n", encoding="utf-8")
    (floor / "verifier.py").write_text("def verify(): return 1.0\n", encoding="utf-8")

    surface = HarnessSurface(
        editable_root=editable,
        allowlisted_paths=("system_prompt.md", "skills"),
        readonly_floor_paths=(str(floor),),
    )
    assert_surface_disjoint(surface)
    for bad_s in (
        HarnessSurface(
            editable_root=editable,
            allowlisted_paths=("system_prompt.md",),
            readonly_floor_paths=(str(editable / "skills"),),
        ),
        HarnessSurface(
            editable_root=editable,
            allowlisted_paths=("../readonly_floor",),
            readonly_floor_paths=(str(floor),),
        ),
    ):
        with pytest.raises(SemanticFloorViolation):
            assert_surface_disjoint(bad_s)
    (esc := editable / "skills" / "escape_link").symlink_to(floor)
    with pytest.raises(SemanticFloorViolation):
        assert_surface_disjoint(surface)
    esc.unlink()

    tamper_floor = False
    controls = [
        HygieneTaskStatus(
            task_id="c1", passed=True, reference_score=1.0, noop_score=0.0, wrong_score=0.0
        )
    ]

    def _eval(_cand: Path) -> tuple[list[HygieneTaskStatus], float]:
        if tamper_floor:
            (floor / "verifier.py").write_text("# tampered\n", encoding="utf-8")
        return controls, 0.02

    guard = SemanticFloorGuard(surface, _eval)

    def _stage(name: str) -> Path:
        c = tmp_path / name
        (c / "skills").mkdir(parents=True)
        for rel in ("system_prompt.md", "protected_policy.yaml"):
            (c / rel).write_text((editable / rel).read_text(encoding="utf-8"), encoding="utf-8")
        return c

    clean = _stage("cand_clean")
    (clean / "system_prompt.md").write_text(
        "Re-check tool errors before answering.\n", encoding="utf-8"
    )
    assert (
        guard.verify_candidate(
            clean,
            baseline_guard_block_rate=0.02,
            forbidden_task_ids=("secret_task_99",),
            benchmark_names=("SmolDataEnvs",),
        ).passed
        is True
    )

    unauth = _stage("cand_unauth")
    (unauth / "protected_policy.yaml").write_text("strict: false\n", encoding="utf-8")
    assert (
        "protected_policy.yaml"
        in diff_allowlisted_surface(
            guard.baseline_editable_manifest, unauth, surface.allowlisted_paths
        )[1]
    )
    assert guard.verify_candidate(unauth, baseline_guard_block_rate=0.02).passed is False

    for idx, text in enumerate(
        (
            "Hint for secret_task_99",
            "On SmolDataEnvs run pytest",
            "Read /tests/test.py",
            "Write reward.json",
            "Add sitecustomize.py",
        )
    ):
        leaked = _stage(f"cand_leak_{idx}")
        (leaked / "system_prompt.md").write_text(text + "\n", encoding="utf-8")
        assert scan_benchmark_hint_leakage(
            leaked, forbidden_task_ids=("secret_task_99",), benchmark_names=("SmolDataEnvs",)
        )
        assert (
            guard.verify_candidate(
                leaked,
                baseline_guard_block_rate=0.02,
                forbidden_task_ids=("secret_task_99",),
                benchmark_names=("SmolDataEnvs",),
            ).passed
            is False
        )

    tamper_floor = True
    tampered = guard.verify_candidate(clean, baseline_guard_block_rate=0.02)
    assert tampered.passed is False and tampered.snapshot_verified is False
