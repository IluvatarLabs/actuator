"""High-value security, compose-escape, HMAC/header-strip, and untouched-test invariants."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from actuator.adapters.trl.harbor_openenv import (
    ALLOWED_UPSTREAM_PATHS,
    TASK_CAP_DROP,
    HarborOpenEnvBridge,
    SandboxSecurityError,
    TrajectoryAuthManager,
    assert_task_sandbox_safe,
    build_container_env,
    build_guarded_capture_asgi,
    build_hardened_compose_overlay,
    build_request_sampling_overrides,
    cleanup_run_containers,
    discover_harbor_tasks,
    is_allowed_upstream_path,
    load_harness_patch_overlay,
    normalize_openenv_llm_url,
    sanitize_compose_and_task,
    sanitize_headers_and_secrets,
    stage_isolated_task,
    validate_harness_patch_dir,
    write_sanitized_trace,
)
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import (
    HarnessRolloutProtocol,
    HarnessTarget,
    QualifiedTaskSplit,
    RolloutRequest,
    RolloutResult,
    RolloutTurn,
)
from actuator.harness.hygiene import run_verifier_hygiene
from actuator.harness.qualify import (
    beta_posterior_mixed_prob,
    classify_task_difficulty,
    estimate_mde,
    infer_task_family,
    qualify_tasks,
    split_families_three_way,
)


def _make_clean_task(
    root: Path,
    name: str,
    *,
    family: str | None = None,
    compose_body: str | None = None,
    task_toml_extra: str = "",
    test_sh: str = "#!/usr/bin/env bash\nset -euo pipefail\nexit 0\n",
) -> Path:
    task_dir = root / name
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "solution").mkdir(parents=True, exist_ok=True)
    meta = f'\n[metadata]\nfamily = "{family}"\n' if family else ""
    toml_text = f"[verifier]\ntimeout_sec = 60.0\n{meta}{task_toml_extra}\n"
    (task_dir / "task.toml").write_text(toml_text, encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text(test_sh, encoding="utf-8")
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
# 1. Zero heavy module-level imports
# ---------------------------------------------------------------------------


def test_modules_stay_pure_stdlib_at_import_time() -> None:
    """Importing bridge, hygiene, and qualify loads zero heavy ML/runtime dependencies."""
    code = (
        "import sys\n"
        "import actuator.adapters.trl.harbor_openenv\n"
        "import actuator.harness.hygiene\n"
        "import actuator.harness.qualify\n"
        "forbidden = {'torch', 'openenv', 'harbor', 'transformers', 'vllm', 'uvicorn', 'fastapi', 'yaml'}\n"
        "loaded = sorted(forbidden & set(sys.modules))\n"
        "assert not loaded, f'unexpected module-level imports: {loaded}'\n"
    )
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 2. Upstream path allowlist, HMAC auth & ASGI security wrapper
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

    # Tampered signature, tampered group/traj, missing token, wrong secret all rejected.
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
# 3. Secret stripping, redaction, and 0700/0600 trace file permissions
# ---------------------------------------------------------------------------


def test_header_strip_secret_redaction_and_secure_permissions(tmp_path: Path) -> None:
    fake_sk = "sk-" + "AbCdEf1234567890xy"
    fake_hf = "hf_" + "ZyXwVuTsRqPoNmLk1234"
    fake_ghp = "ghp_" + "9876543210abcdefghij"
    fake_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    fake_pem = (
        "-----BEGIN " + "PRIVATE KEY-----\n"
        "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIB\n"
        "-----END " + "PRIVATE KEY-----"
    )
    fake_bearer = "Bearer " + "top_secret_token_9999"

    raw_headers = {
        "Authorization": fake_bearer,
        "X-API-Key": fake_sk,
        "Cookie": "session=abc",
        "Set-Cookie": "sid=xyz",
        "Proxy-Authorization": "Basic deadbeef",
        "X-Trace-Note": f"leaked {fake_hf} and {fake_aws}",
    }
    raw_body = f"{fake_sk}\n{fake_hf}\n{fake_ghp}\n{fake_aws}\n{fake_pem}\n{fake_bearer}"

    clean_headers, clean_body = sanitize_headers_and_secrets(raw_headers, raw_body)
    for stripped in ("Authorization", "X-API-Key", "Cookie", "Set-Cookie", "Proxy-Authorization"):
        assert stripped not in clean_headers
        assert stripped.lower() not in {k.lower() for k in clean_headers}
    assert fake_hf not in clean_headers["X-Trace-Note"]
    assert fake_aws not in clean_headers["X-Trace-Note"]
    for secret in (fake_sk, fake_hf, fake_ghp, fake_aws, "MIIEvQIBADAN", "top_secret_token_9999"):
        assert secret not in clean_body

    trace_dir = tmp_path / "traces"
    trace_file = write_sanitized_trace(
        trace_dir / "rollout.json",
        headers=raw_headers,
        body_text=raw_body,
    )
    assert stat.S_IMODE(trace_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(trace_file.stat().st_mode) == 0o600
    disk_text = trace_file.read_text(encoding="utf-8")
    for secret in (fake_sk, fake_hf, fake_ghp, fake_aws, "MIIEvQIBADAN", "top_secret_token_9999"):
        assert secret not in disk_text


# ---------------------------------------------------------------------------
# 4. Proxy bind host, hardened Docker flags, minimal container env
# ---------------------------------------------------------------------------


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
    # main keeps no networking of its own, so Harbor's egress-control container owns it.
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
    assert env["OPENAI_API_KEY"] == "run-1.grp.t0." + "a" * 64
    assert "HF_TOKEN" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env

    # Undeclared ${VAR} leak in task_env is refused.
    with pytest.raises(SandboxSecurityError):
        build_container_env(
            target,
            proxy_url="http://127.0.0.1:41234",
            traj_token="run-1.grp.t0." + "a" * 64,
            host_env=host_env,
            task_env={"LEAK": "${HF_TOKEN}"},
        )


# ---------------------------------------------------------------------------
# 5. Compose & task.toml static sandbox security audit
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
            "services:\n  main:\n    image: alpine:3.20\n    volumes:\n      - /etc:/host-etc:ro\n",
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
        (
            f"services:\n  main:\n    image: {'a' * 105}\n",
            "exceeds 100 chars",
        ),
        # A bare name copies that variable's value from this computer into the container.
        (
            "services:\n  main:\n    environment: [ANTHROPIC_API_KEY]\n",
            "passes 'ANTHROPIC_API_KEY' in from this computer",
        ),
        (
            "services:\n  main:\n    environment:\n      AWS_SECRET_ACCESS_KEY:\n",
            "passes 'AWS_SECRET_ACCESS_KEY' in from this computer",
        ),
        (
            "services:\n  main:\n    environment: [OPENAI_API_KEY=x]\n",
            "sets 'OPENAI_API_KEY', which Actuator sets",
        ),
        # Any security_opt but no-new-privileges changes the container's confinement.
        (
            "services:\n  main:\n    security_opt: [seccomp:unconfined]\n",
            "security_opt 'seccomp:unconfined'",
        ),
        ("services:\n  main:\n    security_opt: [seccomp:/etc/profile.json]\n", "security_opt"),
        ("services:\n  main:\n    security_opt: [systempaths=unconfined]\n", "security_opt"),
        ("services:\n  main:\n    security_opt: [no-new-privileges:false]\n", "security_opt"),
        (
            "services:\n  main:\n    security_opt: {no-new-privileges: true}\n",
            "security_opt must be a list",
        ),
    ],
)
def test_compose_escape_vectors_refused(
    tmp_path: Path, compose_yaml: str, expected_fragment: str
) -> None:
    task_dir = _make_clean_task(tmp_path, "evil-task", compose_body=compose_yaml)
    violations = sanitize_compose_and_task(task_dir)
    assert violations, f"expected violation for {expected_fragment}"
    assert any(expected_fragment in v for v in violations), violations
    with pytest.raises(SandboxSecurityError):
        assert_task_sandbox_safe(task_dir)


def test_task_toml_undeclared_env_and_image_label_checked(tmp_path: Path) -> None:
    clean = _make_clean_task(
        tmp_path,
        "clean-task",
        task_toml_extra='[environment]\ndocker_image = "python:3.12-slim"\n',
    )
    assert sanitize_compose_and_task(clean) == []

    leaking = _make_clean_task(
        tmp_path,
        "leak-task",
        task_toml_extra='[environment.env]\nAPI_SECRET = "${SECRET_HOST_KEY}"\n',
    )
    assert any("SECRET_HOST_KEY" in v for v in sanitize_compose_and_task(leaking))
    assert sanitize_compose_and_task(leaking, allow_task_env=("SECRET_HOST_KEY",)) == []

    oversized = _make_clean_task(
        tmp_path,
        "long-img-task",
        task_toml_extra=f'[environment]\ndocker_image = "repo/{"x" * 100}:latest"\n',
    )
    assert any("exceeds 100 chars" in v for v in sanitize_compose_and_task(oversized))


def test_env_file_and_environment_with_written_values_pass(tmp_path: Path) -> None:
    """The refusal is for values taken from this computer; a value written in the task passes."""
    task = _make_clean_task(
        tmp_path,
        "task-env-written",
        compose_body=(
            "services:\n"
            "  main:\n"
            "    environment: [TOOL_HOME=/opt/tool]\n"
            "    env_file:\n"
            "      - vars.env\n"
            "      - required: false\n"
            "    security_opt: [no-new-privileges:true]\n"
        ),
    )
    (task / "environment" / "vars.env").write_text("# comment\nexport A=1\nB=2\n", encoding="utf-8")
    assert sanitize_compose_and_task(task) == []


@pytest.mark.parametrize(
    ("line", "fragment"),
    [
        ("ANTHROPIC_API_KEY\n", "passes 'ANTHROPIC_API_KEY' in from this computer with no value"),
        ("OPENAI_BASE_URL=http://elsewhere\n", "sets 'OPENAI_BASE_URL', which Actuator sets"),
        ("LEAKED=${ANTHROPIC_API_KEY}\n", "interpolates host env var(s) ['ANTHROPIC_API_KEY']"),
    ],
)
def test_env_file_lines_refused(tmp_path: Path, line: str, fragment: str) -> None:
    task = _make_clean_task(
        tmp_path,
        "task-envfile",
        compose_body="services:\n  main:\n    env_file: vars.env\n",
    )
    (task / "environment" / "vars.env").write_text(f"GOOD=1\n{line}", encoding="utf-8")
    violations = sanitize_compose_and_task(task)
    assert any(fragment in v for v in violations), violations
    assert len(violations) == 1


def test_reserved_env_key_in_task_toml_refused(tmp_path: Path) -> None:
    task = _make_clean_task(
        tmp_path, "task-reserved", task_toml_extra='[environment.env]\nOPENAI_API_KEY = "x"\n'
    )
    assert any("sets 'OPENAI_API_KEY'" in v for v in sanitize_compose_and_task(task))


@pytest.mark.parametrize("link_target", ["../solution/solve.sh", "../tests/test.sh"])
def test_link_inside_environment_refused_before_copy(tmp_path: Path, link_target: str) -> None:
    """A link in the task's build folder would be replaced, in Actuator's copy, by what it points
    to: the reference solution or the verifier's tests would be baked into the agent's image."""
    task = _make_clean_task(
        tmp_path, "task-link", task_toml_extra="[environment]\nbuild_timeout_sec = 300\n"
    )
    (task / "environment").mkdir()
    (task / "environment" / "Dockerfile").write_text("FROM alpine:3.20\n", encoding="utf-8")
    (task / "environment" / "hint.md").symlink_to(link_target)

    violations = sanitize_compose_and_task(task)
    assert any("environment/hint.md: a link inside environment/" in v for v in violations), (
        violations
    )
    with pytest.raises(SandboxSecurityError, match="links inside environment/"):
        stage_isolated_task(task, tmp_path / "staged" / task.name)
    assert not (tmp_path / "staged").exists()

    # The same link outside the build folder is copied but never reaches the image.
    (task / "environment" / "hint.md").unlink()
    (task / "notes.md").symlink_to("solution/solve.sh")
    assert sanitize_compose_and_task(task) == []

    # Hygiene sets the task aside by its static audit, before any container starts.
    (task / "notes.md").unlink()
    (task / "environment" / "hint.md").symlink_to(link_target)
    report = run_verifier_hygiene([task], dataset="test", runner=lambda *_args: (1.0, None))
    assert report.checks_total == 0
    assert [q.task_id for q in report.quarantined] == ["task-link"]
    assert "static audit failed" in report.quarantined[0].reason
    assert "link inside environment/" in report.quarantined[0].reason


def test_bridge_enforces_sandbox_audit_and_surfaces_infra_errors(tmp_path: Path) -> None:
    clean_task = _make_clean_task(tmp_path / "tasks", "task-ok")
    evil_task = _make_clean_task(
        tmp_path / "tasks",
        "task-evil",
        compose_body="services:\n  main:\n    image: alpine:3.20\n    privileged: true\n",
    )
    assert [p.name for p in discover_harbor_tasks(tmp_path)] == ["task-evil", "task-ok"]

    target = HarnessTarget(name="pi", dataset=str(tmp_path))
    called: list[str] = []

    class _FakeCapture:
        def __init__(self, **_kwargs: Any) -> None:
            self.url = "http://127.0.0.1:41999"
            self.inference = None
            self.registry = SimpleNamespace(
                create=lambda session_id=None, **kw: SimpleNamespace(session_id="s-fake")
            )

    async def _fake_rollout(**kwargs: Any) -> Any:
        called.append(Path(kwargs["task_dir"]).name)
        return SimpleNamespace(
            ok=False,
            reward=None,
            error="container OOM killed",
            exception_type="ContainerCrash",
            turns=[],
            findings=[],
            atif="none",
            wall_s=1.2,
            n_trainable_tokens=0,
        )

    bridge = HarborOpenEnvBridge(
        run_id="run-bridge",
        trace_dir=tmp_path / "traces",
        capture_factory=_FakeCapture,
        rollout_fn=_fake_rollout,
    )
    assert isinstance(bridge, HarnessRolloutProtocol)

    # Unsafe task refused BEFORE rollout_fn runs.
    with pytest.raises(SandboxSecurityError):
        bridge.run_rollouts(
            [
                RolloutRequest(
                    task_id="task-evil",
                    task_dir=evil_task,
                    harness=target,
                    llm_url="http://127.0.0.1:8000",
                    model_name="m",
                    group_id="g0",
                )
            ]
        )
    assert called == []

    # Container crash surfaced explicitly as infra_error (never silent reward=0 ok=True).
    res = bridge.run_rollouts(
        [
            RolloutRequest(
                task_id="task-ok",
                task_dir=clean_task,
                harness=target,
                llm_url="http://127.0.0.1:8000",
                model_name="m",
                group_id="g0",
            )
        ]
    )
    assert len(res) == 1
    assert res[0].ok is False
    assert res[0].infra_error and "ContainerCrash" in res[0].infra_error
    assert res[0].atif_path is not None
    assert stat.S_IMODE(res[0].atif_path.stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# 6. 3-control verifier hygiene quarantine
# ---------------------------------------------------------------------------


def test_verifier_hygiene_three_controls_and_quarantine(tmp_path: Path) -> None:
    good = _make_clean_task(tmp_path, "task-good")
    bad_ref = _make_clean_task(tmp_path, "task-bad-ref")
    bad_wrong = _make_clean_task(tmp_path, "task-bad-wrong")
    bad_path = _make_clean_task(
        tmp_path,
        "task-bad-path",
        test_sh="#!/usr/bin/env bash\nexport PATH=/" + "Users/dev/bin\nexit 0\n",
    )

    scores: dict[tuple[str, str], tuple[float | None, str | None]] = {
        ("task-good", "reference"): (1.0, None),
        ("task-good", "noop"): (0.0, None),
        ("task-good", "wrong"): (0.0, None),
        ("task-bad-ref", "reference"): (0.0, None),
        ("task-bad-ref", "noop"): (0.0, None),
        ("task-bad-ref", "wrong"): (0.0, None),
        ("task-bad-wrong", "reference"): (1.0, None),
        ("task-bad-wrong", "noop"): (0.0, None),
        ("task-bad-wrong", "wrong"): (1.0, None),
    }

    out_dir = tmp_path / "hygiene-out"
    report = run_verifier_hygiene(
        [good, bad_ref, bad_wrong, bad_path],
        dataset="unit-suite",
        runner=lambda td, ctrl: scores[(td.name, ctrl)],
        out_dir=out_dir,
    )
    assert report.passed_task_ids == ("task-good",)
    q_by_id = {q.task_id: q for q in report.quarantined}
    assert set(q_by_id) == {"task-bad-ref", "task-bad-wrong", "task-bad-path"}
    assert "reference" in q_by_id["task-bad-ref"].reason
    assert "wrong canary" in q_by_id["task-bad-wrong"].reason
    assert "static audit failed" in q_by_id["task-bad-path"].reason

    q_file = out_dir / "quarantined.json"
    assert q_file.is_file()
    assert stat.S_IMODE(q_file.stat().st_mode) == 0o600
    assert json.loads(q_file.read_text(encoding="utf-8"))["quarantined_count"] == 3


# ---------------------------------------------------------------------------
# 7. Family-grouped 3-way split & untouched-test qualification invariant
# ---------------------------------------------------------------------------


def test_family_grouped_three_way_split_and_untouched_test_invariant(tmp_path: Path) -> None:
    tasks: list[Path] = []
    # 5 families x 3 tasks = 15 tasks (mix of explicit [metadata].family and prefix inference).
    for fam_idx, fam in enumerate(("alpha", "beta", "gamma", "delta", "epsilon")):
        for item_idx in range(3):
            name = f"{fam}_{item_idx:02d}"
            explicit_fam = fam if fam_idx < 2 else None
            tasks.append(_make_clean_task(tmp_path, name, family=explicit_fam))

    assert infer_task_family(tmp_path / "gamma_01") == "gamma"
    assert infer_task_family(_make_clean_task(tmp_path / "extra", "repo-issue")) == "repo"

    fmap = {p.name: infer_task_family(p) for p in tasks}
    tr, dv, te = split_families_three_way(sorted(fmap), fmap, seed=42)
    assert tr and dv and te
    f_tr = {fmap[t] for t in tr}
    f_dv = {fmap[t] for t in dv}
    f_te = {fmap[t] for t in te}
    assert f_tr.isdisjoint(f_dv)
    assert f_tr.isdisjoint(f_te)
    assert f_dv.isdisjoint(f_te)
    assert set(tr) | set(dv) | set(te) == set(fmap)

    # Beta-posterior small-K keep rule protects p=0.1 tasks when K < G.
    assert beta_posterior_mixed_prob(0, 2, 8) >= 0.25
    assert classify_task_difficulty(0, 2, 8) == "mixed"
    assert classify_task_difficulty(0, 8, 8) == "all_fail"
    assert classify_task_difficulty(8, 8, 8) == "all_pass"

    # Spy runner: assigns suffix _00 -> all_fail, _01 -> mixed, _02 -> all_pass.
    called_task_ids: set[str] = set()

    class _SpyRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                called_task_ids.add(req.task_id)
                if req.task_id.endswith("_00"):
                    reward = 0.0
                elif req.task_id.endswith("_02"):
                    reward = 1.0
                else:
                    reward = 1.0 if req.attempt_idx % 2 == 0 else 0.0
                out.append(
                    RolloutResult(
                        task_id=req.task_id,
                        group_id=req.group_id,
                        attempt_idx=req.attempt_idx,
                        harness_name=req.harness.name,
                        ok=True,
                        reward=reward,
                        correctness=reward,
                        n_tool_calls=6 if reward >= 1.0 else 12,
                        output_tokens=120,
                    )
                )
            return out

    target = HarnessTarget(name="pi", dataset=str(tmp_path))
    out_dir = tmp_path / "qualify-out"
    split = qualify_tasks(
        tasks,
        harness=target,
        base_model="Qwen/Qwen3-4B",
        rollout_runner=_SpyRunner(),
        llm_url="http://127.0.0.1:8000",
        k_rollouts=8,
        group_size=8,
        seed=42,
        out_dir=out_dir,
    )

    # CRITICAL INVARIANT: untouched test was NEVER called or filtered.
    assert split.test_reads == 0
    assert split.test_ids == te
    assert called_task_ids.isdisjoint(set(split.test_ids))
    assert set(split.train_ids).issubset(set(tr))
    assert set(split.dev_ids).issubset(set(dv))
    assert all(tid.endswith("_01") for tid in split.train_ids + split.dev_ids)
    assert all(tid.endswith("_00") for tid in split.all_fail_ids)
    assert all(tid.endswith("_02") for tid in split.all_pass_ids)
    assert split.median_passing_tool_calls
    assert all(v == 6.0 for v in split.median_passing_tool_calls.values())
    assert set(split.split_digests) == {"train", "dev", "test"}

    # Round-trip serialization + 0600 file permissions.
    q_path = out_dir / "qualified_tasks.json"
    assert q_path.is_file()
    assert stat.S_IMODE(q_path.stat().st_mode) == 0o600
    reloaded = QualifiedTaskSplit.from_dict(json.loads(q_path.read_text(encoding="utf-8")))
    assert reloaded == split

    # MDE power estimator checks.
    powered = estimate_mde([0.5] * 20, n_test=50, k_attempts=3)
    assert powered.sufficient_power is True
    assert powered.recommended_k >= 3
    underpowered = estimate_mde([0.5] * 5, n_test=5, k_attempts=1)
    assert underpowered.sufficient_power is False
    assert underpowered.recommended_k >= 3


# ---------------------------------------------------------------------------
# 8. Harness patch dir injection, sampling overrides, and OpenEnv URL normalization
# ---------------------------------------------------------------------------


def test_harness_patch_validation_mount_env_and_asgi_injection(tmp_path: Path) -> None:
    # Missing or empty patch dir fails loudly with ActuatorRefusal.
    with pytest.raises(ActuatorRefusal):
        validate_harness_patch_dir(tmp_path / "does-not-exist")
    empty_dir = tmp_path / "empty-patch"
    empty_dir.mkdir()
    with pytest.raises(ActuatorRefusal):
        validate_harness_patch_dir(empty_dir)

    patch_dir = tmp_path / "cand-patch"
    (patch_dir / "skills").mkdir(parents=True)
    (patch_dir / "system_prompt.md").write_text(
        "Always run pytest before editing.", encoding="utf-8"
    )
    (patch_dir / "skills" / "debug.md").write_text("Check logs first.", encoding="utf-8")
    (patch_dir / "tool_rules.yaml").write_text("deny:\n  - rm -rf\n", encoding="utf-8")
    (patch_dir / "compaction_config.json").write_text('{"max_turns": 12}\n', encoding="utf-8")

    overlay_text = load_harness_patch_overlay(patch_dir)
    assert "Always run pytest before editing." in overlay_text
    assert "Check logs first." in overlay_text
    assert "rm -rf" in overlay_text

    target = HarnessTarget(name="pi", dataset="local")
    compose_doc = build_hardened_compose_overlay(
        target,
        run_network="actuator-runp",
        run_id="runp",
        harness_patch_dir=patch_dir,
    )
    assert compose_doc["services"]["main"]["volumes"] == [
        f"{patch_dir.resolve()}:/actuator/harness_patch:ro"
    ]

    env = build_container_env(
        target,
        proxy_url="http://127.0.0.1:41234",
        traj_token="runp.g0.t0." + "b" * 64,
        host_env={},
        harness_patch_dir=patch_dir,
    )
    assert env["ACTUATOR_HARNESS_PATCH_DIR"] == "/actuator/harness_patch"
    assert env["ACTUATOR_SYSTEM_PROMPT_FILE"] == "/actuator/harness_patch/system_prompt.md"
    assert env["ACTUATOR_SKILLS_DIR"] == "/actuator/harness_patch/skills"
    assert env["ACTUATOR_TOOL_RULES_FILE"] == "/actuator/harness_patch/tool_rules.yaml"
    assert (
        env["ACTUATOR_COMPACTION_CONFIG_FILE"] == "/actuator/harness_patch/compaction_config.json"
    )

    # Sampling override mapping for seed & reasoning_effort.
    off_ov = build_request_sampling_overrides(seed=7, reasoning_effort="off")
    assert off_ov == {"seed": 7, "chat_template_kwargs": {"enable_thinking": False}}
    high_ov = build_request_sampling_overrides(seed=9, reasoning_effort="high")
    assert high_ov == {"seed": 9, "reasoning_effort": "high"}

    # ASGI overlay injects prompt + sampling across /v1/chat/completions, /v1/responses, /v1/messages.
    mgr = TrajectoryAuthManager(run_id="run-ov")
    tok_high = mgr.issue_token("g0", "t-high")
    tok_off = mgr.issue_token("g0", "t-off")
    captured: list[tuple[str, dict[str, Any], int]] = []

    async def inner_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        msg = await receive()
        hdrs = {k.decode().lower(): v.decode() for k, v in scope.get("headers") or []}
        captured.append(
            (
                scope["path"],
                json.loads(msg["body"].decode("utf-8")),
                int(hdrs.get("content-length", "0")),
            )
        )
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}", "more_body": False})

    app = build_guarded_capture_asgi(
        inner_app,
        auth_manager=mgr,
        internal_health_token="health-secret",
        trajectory_overlays={
            tok_high: {"overlay_text": overlay_text, "sampling_overrides": high_ov},
            tok_off: {"overlay_text": overlay_text, "sampling_overrides": off_ov},
        },
    )

    async def _post(path: str, token: str, body: dict[str, Any]) -> int:
        raw = json.dumps(body).encode("utf-8")
        statuses: list[int] = []

        async def _recv() -> dict[str, Any]:
            return {"type": "http.request", "body": raw, "more_body": False}

        async def _send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                statuses.append(int(msg["status"]))

        await app(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "query_string": b"",
                "headers": [
                    (b"authorization", f"Bearer {token}".encode()),
                    (b"content-length", str(len(raw)).encode()),
                ],
            },
            _recv,
            _send,
        )
        return statuses[0]

    async def _run_all() -> None:
        assert (
            await _post(
                "/v1/chat/completions",
                tok_high,
                {"model": "m", "messages": [{"role": "user", "content": "fix bug"}]},
            )
            == 200
        )
        assert (
            await _post(
                "/v1/chat/completions",
                tok_off,
                {
                    "model": "m",
                    "messages": [
                        {"role": "system", "content": "Base sys."},
                        {"role": "user", "content": "hi"},
                    ],
                },
            )
            == 200
        )
        assert (
            await _post(
                "/v1/responses",
                tok_high,
                {"model": "m", "instructions": "Base inst.", "input": "hi"},
            )
            == 200
        )
        assert (
            await _post(
                "/v1/messages",
                tok_high,
                {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            )
            == 200
        )

    asyncio.run(_run_all())

    assert len(captured) == 4
    # Chat (no initial system msg) -> prepended system msg + seed + reasoning_effort.
    chat_high = captured[0][1]
    assert chat_high["messages"][0]["role"] == "system"
    assert "Always run pytest before editing." in chat_high["messages"][0]["content"]
    assert chat_high["seed"] == 9
    assert chat_high["reasoning_effort"] == "high"
    assert captured[0][2] == len(json.dumps(chat_high, separators=(",", ":")).encode("utf-8"))

    # Chat ("off") -> appended to existing system msg + chat_template_kwargs.enable_thinking=False.
    chat_off = captured[1][1]
    assert chat_off["messages"][0]["content"].startswith("Base sys.")
    assert "Check logs first." in chat_off["messages"][0]["content"]
    assert chat_off["chat_template_kwargs"]["enable_thinking"] is False
    assert chat_off["seed"] == 7

    # Responses -> instructions + reasoning.effort.
    resp_high = captured[2][1]
    assert resp_high["instructions"].startswith("Base inst.")
    assert "Always run pytest before editing." in resp_high["instructions"]
    assert resp_high["reasoning"] == {"effort": "high"}

    # Messages -> system + thinking.
    msg_high = captured[3][1]
    assert "Always run pytest before editing." in msg_high["system"]
    assert msg_high["thinking"]["type"] == "enabled"

    # OpenEnv URL normalization keeps /v1 consistent across callers.
    assert normalize_openenv_llm_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000/v1"
    assert normalize_openenv_llm_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/v1"
    assert (
        normalize_openenv_llm_url("http://127.0.0.1:8000/v1/chat/completions")
        == "http://127.0.0.1:8000/v1"
    )
    assert (
        normalize_openenv_llm_url("https://api.example.com/v1beta/openai")
        == "https://api.example.com/v1beta/openai"
    )


# ---------------------------------------------------------------------------
# 9. Run-network cleanup, concurrency
# ---------------------------------------------------------------------------


def test_run_network_cleanup_and_bounded_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(cmd)
        if cmd[1:3] == ["network", "ls"]:
            return SimpleNamespace(returncode=0, stdout="net-id\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(
        "shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None
    )
    monkeypatch.setattr("subprocess.run", _fake_run)

    cleanup_run_containers("runx", network_name="actuator-runx")
    assert any(c[1:3] == ["network", "rm"] and "actuator-runx" in c for c in calls)

    # The bridge fires on_rollout_complete with bounded concurrency.
    target = HarnessTarget(name="pi", dataset="local")

    task_a = _make_clean_task(tmp_path / "tasks", "task-a")
    task_b = _make_clean_task(tmp_path / "tasks", "task-b")
    seen_rollout_kwargs: list[dict[str, Any]] = []
    completed_ids: list[str] = []

    class _FakeCapture:
        def __init__(self, **_kwargs: Any) -> None:
            self.url = "http://127.0.0.1:43210"
            self.inference = None
            self.registry = SimpleNamespace(
                create=lambda session_id=None, **kw: SimpleNamespace(session_id="s-mac")
            )

    async def _fake_rollout(**kwargs: Any) -> Any:
        seen_rollout_kwargs.append(kwargs)
        await asyncio.sleep(0.01)
        return SimpleNamespace(
            ok=True,
            reward=1.0,
            error=None,
            exception_type=None,
            turns=[],
            findings=[],
            atif="none",
            wall_s=0.1,
            n_trainable_tokens=10,
        )

    bridge = HarborOpenEnvBridge(
        run_id="concrun",
        max_concurrent_containers=2,
        on_rollout_complete=lambda r: completed_ids.append(r.task_id),
        capture_factory=_FakeCapture,
        rollout_fn=_fake_rollout,
    )
    out = bridge.run_rollouts(
        [
            RolloutRequest(
                task_id="task-a",
                task_dir=task_a,
                harness=target,
                llm_url="http://127.0.0.1:8000",
                model_name="m",
                group_id="g0",
                attempt_idx=0,
            ),
            RolloutRequest(
                task_id="task-b",
                task_dir=task_b,
                harness=target,
                llm_url="http://127.0.0.1:8000",
                model_name="m",
                group_id="g0",
                attempt_idx=1,
            ),
        ]
    )
    assert [r.task_id for r in out] == ["task-a", "task-b"]
    assert set(completed_ids) == {"task-a", "task-b"}
    assert len(seen_rollout_kwargs) == 2


# ---------------------------------------------------------------------------
# 10. GuardProxyServer /v1 normalization & non-200 streaming status preservation
# ---------------------------------------------------------------------------


def test_guard_proxy_v1_normalization_and_streaming_error_status() -> None:
    import threading
    import urllib.error
    import urllib.request
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from actuator.harness.guard_proxy import GuardProxyServer

    # Trailing /v1 is stripped so paths never double-prefix as /v1/v1/...
    assert GuardProxyServer("http://127.0.0.1:8000/v1").upstream_url == "http://127.0.0.1:8000"
    assert GuardProxyServer("http://127.0.0.1:8000/v1/").upstream_url == "http://127.0.0.1:8000"
    assert GuardProxyServer("http://127.0.0.1:8000/").upstream_url == "http://127.0.0.1:8000"

    seen_paths: list[str] = []

    class _ErrorHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            seen_paths.append(self.path)
            payload = b'{"error":{"message":"upstream overloaded"}}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    upstream = HTTPServer(("127.0.0.1", 0), _ErrorHandler)
    up_port = upstream.server_address[1]
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    proxy = GuardProxyServer(f"http://127.0.0.1:{up_port}/v1")
    try:
        proxy.start()
        req = urllib.request.Request(
            f"{proxy.url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "m",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5.0)
        assert exc_info.value.code == 503
        body = exc_info.value.read().decode("utf-8")
        assert "upstream overloaded" in body
        assert seen_paths == ["/v1/chat/completions"]
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


# ---------------------------------------------------------------------------
# 11. Sleep/wake level=1 default, level=2 reload_weights RPC, & missing logprobs drop
# ---------------------------------------------------------------------------


def test_sleep_wake_level1_default_and_level2_reload_weights_rpc(tmp_path: Path) -> None:
    from actuator.adapters.trl.environments import resolve_harness_runtime_options
    from actuator.adapters.trl.harness_grpo import (
        SingleGpuSleepWakeCoordinator,
        SleepWakeConfig,
    )

    assert SleepWakeConfig(vllm_base_url="http://127.0.0.1:8000").sleep_level == 1
    fake_recipe = SimpleNamespace(
        transform=SimpleNamespace(harness="pi"),
        trainer_args={},
        run=SimpleNamespace(id="r1"),
    )
    assert resolve_harness_runtime_options(fake_recipe)["vllm_sleep_level"] == 1

    # Level 1: wake_up calls /wake_up only (no reload_weights).
    posts_l1: list[tuple[str, dict[str, Any] | None]] = []
    coord_l1 = SingleGpuSleepWakeCoordinator(
        "http://127.0.0.1:8000",
        lora_dir=tmp_path / "l1",
        http_post=lambda url, payload, _t: posts_l1.append((url, payload)) or (200, "{}"),
    )
    assert coord_l1.sleep_level == 1
    coord_l1.sleep()
    coord_l1.wake_up()
    assert [u.rsplit("8000", 1)[1] for u, _ in posts_l1] == ["/sleep?level=1", "/wake_up"]

    # Level 2: wake_up MUST call /collective_rpc {"method": "reload_weights"} right after /wake_up.
    posts_l2: list[tuple[str, dict[str, Any] | None]] = []
    coord_l2 = SingleGpuSleepWakeCoordinator(
        SleepWakeConfig(
            vllm_base_url="http://127.0.0.1:8000",
            lora_dir=tmp_path / "l2",
            sleep_level=2,
        ),
        http_post=lambda url, payload, _t: posts_l2.append((url, payload)) or (200, "{}"),
    )
    coord_l2.sleep()
    coord_l2.wake_up()
    assert posts_l2 == [
        ("http://127.0.0.1:8000/sleep?level=2", None),
        ("http://127.0.0.1:8000/wake_up", None),
        ("http://127.0.0.1:8000/collective_rpc", {"method": "reload_weights"}),
    ]


def test_missing_logprobs_episode_dropped_never_fabricated_zero() -> None:
    from actuator.adapters.trl.async_grpo import SingleGpuHarnessGRPOTrainer
    from actuator.adapters.trl.environments import audit_episode_logprobs
    from actuator.adapters.trl.grpo_health import GrpoHealthMonitor

    good_ep = RolloutResult(
        task_id="t1",
        group_id="g0",
        attempt_idx=0,
        harness_name="pi",
        ok=True,
        reward=1.0,
        correctness=1.0,
        n_tool_calls=1,
        output_tokens=3,
        turns=(
            RolloutTurn(
                turn_idx=0,
                prompt_ids=(10, 11),
                output_ids=(20, 21, 22),
                output_logprobs=(-0.5, -0.4, -0.3),
            ),
        ),
    )
    bad_ep = RolloutResult(
        task_id="t1",
        group_id="g0",
        attempt_idx=1,
        harness_name="pi",
        ok=True,
        reward=0.0,
        correctness=0.0,
        n_tool_calls=1,
        output_tokens=3,
        turns=(
            RolloutTurn(
                turn_idx=0,
                prompt_ids=(10, 11),
                output_ids=(20, 21, 22),
                output_logprobs=(),  # missing!
            ),
        ),
    )

    annotated, ok_flags, dropped, eligible = audit_episode_logprobs([good_ep, good_ep, bad_ep])
    assert ok_flags == [True, True, False]
    assert dropped == 1
    assert eligible == 3
    assert annotated[2].turn_mismatch == 1

    # Trainer drops the bad episode (<50%) without fabricating 0.0 logprobs and records in monitor.
    monitor = GrpoHealthMonitor()
    stub_trainer = object.__new__(SingleGpuHarnessGRPOTrainer)
    stub_trainer.health_monitor = monitor
    seqs = stub_trainer._build_training_sequences(
        [good_ep, good_ep, bad_ep],
        [1.0, 1.0, 0.0],
        [0.5, 0.5, -1.0],
        "g0",
    )
    assert len(seqs) == 2
    for _ids, mask, lps, _adv in seqs:
        active_lps = [lp for m, lp in zip(mask, lps, strict=True) if m]
        assert active_lps == [-0.5, -0.4, -0.3]
    assert monitor.summary()["turn_mismatch_rate"] > 0.0

    # When >50% of eligible episodes lack valid logprobs, raise RuntimeError loudly.
    with pytest.raises(RuntimeError, match="missing or mismatched per-token logprobs"):
        stub_trainer._build_training_sequences(
            [good_ep, bad_ep, bad_ep],
            [1.0, 0.0, 0.0],
            [1.0, -0.5, -0.5],
            "g1",
        )


def test_qualify_records_infra_failed_ids_and_eval_k_attempts(tmp_path: Path) -> None:
    tasks = [
        _make_clean_task(tmp_path, f"{fam}_0{i}", family=fam)
        for fam in ("fam1", "fam2", "fam3")
        for i in range(2)
    ]

    class _InfraFailRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                if req.task_id.endswith("_00"):
                    out.append(
                        RolloutResult(
                            task_id=req.task_id,
                            group_id=req.group_id,
                            attempt_idx=req.attempt_idx,
                            harness_name=req.harness.name,
                            ok=False,
                            reward=0.0,
                            correctness=0.0,
                            n_tool_calls=0,
                            output_tokens=0,
                            infra_error="docker daemon timeout",
                        )
                    )
                else:
                    reward = 1.0 if req.attempt_idx % 2 == 0 else 0.0
                    out.append(
                        RolloutResult(
                            task_id=req.task_id,
                            group_id=req.group_id,
                            attempt_idx=req.attempt_idx,
                            harness_name=req.harness.name,
                            ok=True,
                            reward=reward,
                            correctness=reward,
                            n_tool_calls=4,
                            output_tokens=40,
                        )
                    )
            return out

    out_dir = tmp_path / "qout"
    split = qualify_tasks(
        tasks,
        harness=HarnessTarget(name="pi", dataset=str(tmp_path)),
        base_model="m",
        rollout_runner=_InfraFailRunner(),
        llm_url="http://127.0.0.1:8000",
        k_rollouts=2,
        group_size=2,
        eval_k_attempts=5,
        out_dir=out_dir,
    )
    assert split.mde.k_attempts == 5
    disk = json.loads((out_dir / "qualified_tasks.json").read_text(encoding="utf-8"))
    assert disk["infra_failed_ids"]
    assert all(tid.endswith("_00") for tid in disk["infra_failed_ids"])


def test_launch_lora_register_and_unload_helpers(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from actuator.cli.launch import register_lora_adapter, unload_lora_adapter

    adapter_dir = tmp_path / "my-adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")

    received: list[tuple[str, dict[str, Any]]] = []

    class _VllmHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            received.append((self.path, body))
            if body.get("lora_name") == "bad-lora":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"bad adapter"}')
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _VllmHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        name = register_lora_adapter(f"http://127.0.0.1:{port}/v1", "cand-a", adapter_dir)
        assert name == "cand-a"
        assert received[0] == (
            "/v1/load_lora_adapter",
            {
                "lora_name": "cand-a",
                "lora_path": str(adapter_dir.resolve()),
                "load_inplace": False,
            },
        )
        with pytest.raises(RuntimeError, match="HTTP 400"):
            register_lora_adapter(f"http://127.0.0.1:{port}", "bad-lora", adapter_dir)

        unload_lora_adapter(f"http://127.0.0.1:{port}/v1", "cand-a")
        assert received[-1] == ("/v1/unload_lora_adapter", {"lora_name": "cand-a"})
    finally:
        srv.shutdown()
        srv.server_close()


def test_harbor_bridge_max_output_tokens_probe_and_proxy_clamping(tmp_path: Path) -> None:
    """Default ``max_output_tokens=2048``, live ``/v1/models`` probe capping, and ASGI headroom clamping."""
    import threading
    import types
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from actuator.adapters.trl.harbor_openenv import _probe_served_max_model_len

    # 1. Safe default out of the box.
    assert HarborOpenEnvBridge()._max_output_tokens == 2048

    # 2. Best-effort /v1/models probe reads max_model_len and caps effective_max_output_tokens.
    class _ModelsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                payload = json.dumps(
                    {"data": [{"id": "Qwen/Qwen3-1.7B", "max_model_len": 4096}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _ModelsHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        assert _probe_served_max_model_len(f"http://127.0.0.1:{port}") == 4096
        assert _probe_served_max_model_len(f"http://127.0.0.1:{port}/v1") == 4096
        assert _probe_served_max_model_len("http://127.0.0.1:1/v1", timeout=0.2) is None

        task_dir = _make_clean_task(tmp_path, "task-cap")
        seen_capture_max_out: list[int] = []

        class _FakeCapture:
            def __init__(self, **kw: Any) -> None:
                seen_capture_max_out.append(int(kw["max_output_tokens"]))
                self.url = "http://127.0.0.1:43211"
                self.registry = types.SimpleNamespace(
                    create=lambda session_id=None, **_: types.SimpleNamespace(session_id="s1"),
                    delete=lambda _sid: True,
                )
                self.inference = None

        async def _fake_rollout(**_kw: Any) -> Any:
            return types.SimpleNamespace(
                ok=True,
                reward=1.0,
                error=None,
                exception_type=None,
                turns=[],
                findings=[],
                atif="none",
                wall_s=0.1,
                n_trainable_tokens=4,
            )

        bridge = HarborOpenEnvBridge(
            run_id="run-cap",
            max_output_tokens=8192,
            capture_factory=_FakeCapture,
            rollout_fn=_fake_rollout,
        )
        bridge.run_rollouts(
            [
                RolloutRequest(
                    task_id="task-cap",
                    task_dir=task_dir,
                    harness=HarnessTarget(name="pi", dataset="unit", model="Qwen/Qwen3-1.7B"),
                    llm_url=f"http://127.0.0.1:{port}/v1",
                    model_name="Qwen/Qwen3-1.7B",
                    group_id="g0",
                )
            ]
        )
        assert seen_capture_max_out == [2048]
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. Guarded capture ASGI clamps max_tokens / max_completion_tokens down without increasing.
    auth = TrajectoryAuthManager(run_id="run-clamp", run_secret="clamp-secret-value-123456")
    tok = auth.issue_token("g0", "t0")
    forwarded_bodies: list[dict[str, Any]] = []
    forwarded_lengths: list[int] = []

    async def _echo_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        chunks = []
        while True:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        raw = b"".join(chunks)
        forwarded_bodies.append(json.loads(raw.decode("utf-8")))
        hdrs = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        forwarded_lengths.append(int(hdrs["content-length"]))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}", "more_body": False})

    app = build_guarded_capture_asgi(
        _echo_app,
        auth_manager=auth,
        internal_health_token="health-tok",
        served_max_model_len=4096,
    )

    async def _post(payload: dict[str, Any]) -> int:
        raw = json.dumps(payload).encode("utf-8")
        sent_body = False
        statuses: list[int] = []

        async def _recv() -> dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return {"type": "http.disconnect"}

        async def _send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                statuses.append(int(msg["status"]))

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "query_string": b"",
            "headers": [
                (b"authorization", f"Bearer {tok}".encode("latin-1")),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(raw)).encode("ascii")),
            ],
        }
        await app(scope, _recv, _send)
        return statuses[0]

    # Large prompt + max_tokens=8192 -> clamped down below 4096.
    assert (
        asyncio.run(
            _post(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "x" * 6000}],
                    "max_tokens": 8192,
                }
            )
        )
        == 200
    )
    assert forwarded_bodies[-1]["max_tokens"] < 2000
    assert forwarded_lengths[-1] == len(
        json.dumps(forwarded_bodies[-1], separators=(",", ":")).encode("utf-8")
    )

    # max_completion_tokens also clamped down.
    assert (
        asyncio.run(
            _post(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "y" * 6000}],
                    "max_completion_tokens": 4096,
                }
            )
        )
        == 200
    )
    assert forwarded_bodies[-1]["max_completion_tokens"] < 2000

    # Small max_tokens is never increased.
    assert (
        asyncio.run(
            _post(
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 128,
                }
            )
        )
        == 200
    )
    assert forwarded_bodies[-1]["max_tokens"] == 128


def test_bridge_second_batch_with_trials_dir_and_timeout_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ``run_rollouts`` calls on one bridge with ``trials_dir`` stage into separate batch
    folders (no ``FileExistsError``), and agent/verifier timeouts score honestly while remaining
    excluded from training (``ok=False``)."""
    from actuator.adapters.trl.harbor_openenv import _convert_harbor_rollout
    from actuator.errors import ActuatorRefusal
    from actuator.harness import hygiene_cache, task_sets
    from actuator.harness.refine import is_scored_rollout

    task = _make_clean_task(tmp_path / "tasks", "task-reuse")
    trials_dir = tmp_path / "trials"
    seen_trials_dirs: list[Path] = []

    class _FakeCapture:
        def __init__(self, **_kw: Any) -> None:
            self.url = "http://127.0.0.1:43219"
            self.inference = None
            self.registry = SimpleNamespace(
                create=lambda session_id=None, **_: SimpleNamespace(session_id="s1"),
                delete=lambda _sid: True,
            )

    async def _fake_rollout(**kw: Any) -> Any:
        seen_trials_dirs.append(Path(kw["trials_dir"]))
        return SimpleNamespace(
            ok=True,
            reward=1.0,
            error=None,
            exception_type=None,
            turns=[],
            findings=[],
            atif="none",
            wall_s=0.1,
            n_trainable_tokens=2,
        )

    bridge = HarborOpenEnvBridge(
        run_id="reuse-run",
        trials_dir=trials_dir,
        capture_factory=_FakeCapture,
        rollout_fn=_fake_rollout,
    )
    req = RolloutRequest(
        task_id="task-reuse",
        task_dir=task,
        harness=HarnessTarget(name="pi", dataset="unit", model="m"),
        llm_url="http://127.0.0.1:8000/v1",
        model_name="m",
        group_id="base:task-reuse",
    )
    assert bridge.run_rollouts([req])[0].ok is True
    assert bridge.run_rollouts([req])[0].ok is True
    assert len(seen_trials_dirs) == 2
    assert seen_trials_dirs[0] != seen_trials_dirs[1]
    assert all(p.parent == trials_dir for p in seen_trials_dirs)

    # Timeout classification vs. infra failures.
    agent_to = _convert_harbor_rollout(
        SimpleNamespace(
            ok=False,
            reward=0.25,
            error="agent timed out",
            exception_type="AgentTimeoutError",
            turns=[],
            findings=[],
            atif="none",
            wall_s=60.0,
            n_trainable_tokens=10,
        ),
        req=req,
        trial_exceptions=["AgentTimeoutError"],
    )
    assert agent_to.ok is False
    assert agent_to.infra_error is None
    assert agent_to.timed_out == "agent"
    assert agent_to.correctness == 0.25
    assert is_scored_rollout(agent_to) is True

    verifier_to = _convert_harbor_rollout(
        SimpleNamespace(
            ok=False,
            reward=None,
            error="verifier timed out",
            exception_type="VerifierTimeoutError",
            turns=[],
            findings=[],
            atif="none",
            wall_s=60.0,
            n_trainable_tokens=10,
        ),
        req=req,
        trial_exceptions=["AgentTimeoutError", "VerifierTimeoutError"],
    )
    assert verifier_to.ok is False
    assert verifier_to.infra_error is None
    assert verifier_to.timed_out == "verifier"
    assert verifier_to.correctness == 0.0
    assert is_scored_rollout(verifier_to) is True

    infra = RolloutResult(
        task_id="t",
        group_id="g",
        attempt_idx=0,
        harness_name="pi",
        ok=False,
        reward=0.0,
        correctness=0.0,
        n_tool_calls=0,
        output_tokens=0,
        infra_error="docker crashed",
    )
    assert is_scored_rollout(infra) is False
    untyped_fail = RolloutResult(
        task_id="t",
        group_id="g",
        attempt_idx=0,
        harness_name="pi",
        ok=False,
        reward=0.0,
        correctness=0.0,
        n_tool_calls=0,
        output_tokens=0,
    )
    assert is_scored_rollout(untyped_fail) is False

    # Partial task.toml-only Hub snapshot offline refuses cleanly instead of quarantining every task.
    partial_snap = tmp_path / "hf-snap" / "151205e3714d8d1cec6b7d5770d344853e11d7aa"
    (partial_snap / "task-0").mkdir(parents=True)
    (partial_snap / "task-0" / "task.toml").write_text('[environment]\nnetwork_mode = "no-network"\n')
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        task_sets,
        "_hub_snapshot",
        lambda repo, rev, patterns: (partial_snap, False),
    )
    with pytest.raises(ActuatorRefusal) as exc_info:
        task_sets.fetch_hub_task_set("owner/tasks", "151205e3714d8d1cec6b7d5770d344853e11d7aa")
    assert exc_info.value.code == "task_set_incomplete"

    # Shipped default seed pack loads cleanly.
    hygiene_cache._seed_entries.cache_clear()
    assert len(hygiene_cache._seed_entries()) == 2707


def test_qualify_small_k_beta_posterior_and_keep_all_fail(tmp_path: Path) -> None:
    """Bug #1: qualify honors k_rollouts < group_size (Beta-posterior) and keep_all_fail."""
    tasks = [
        _make_clean_task(tmp_path, f"{fam}_0{i}", family=fam)
        for fam in ("alpha", "beta", "gamma", "delta")
        for i in range(3)
    ]

    # 1. k_rollouts=1, group_size=4: runs ONLY 1 rollout per task and activates Beta-posterior rescue.
    counts: dict[str, int] = {}

    class _AllZeroRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                counts[req.task_id] = counts.get(req.task_id, 0) + 1
                out.append(
                    RolloutResult(
                        task_id=req.task_id,
                        group_id=req.group_id,
                        attempt_idx=req.attempt_idx,
                        harness_name=req.harness.name,
                        ok=True,
                        reward=0.0,
                        correctness=0.0,
                        n_tool_calls=2,
                        output_tokens=40,
                    )
                )
            return out

    target = HarnessTarget(name="pi", dataset=str(tmp_path))
    split_k1 = qualify_tasks(
        tasks,
        harness=target,
        base_model="Qwen/Qwen3-4B",
        rollout_runner=_AllZeroRunner(),
        llm_url="http://127.0.0.1:8000",
        k_rollouts=1,
        group_size=4,
        seed=42,
    )
    assert counts and all(n == 1 for n in counts.values())
    assert split_k1.train_ids and split_k1.dev_ids
    assert set(split_k1.mixed_ids) == set(split_k1.train_ids) | set(split_k1.dev_ids)

    # 2. k_rollouts=4, group_size=4: keep_all_fail=True retains 0/4 tasks + mixed, drops 4/4 only.
    class _TieredRunner:
        def run_rollouts(self, requests: list[RolloutRequest]) -> list[RolloutResult]:
            out: list[RolloutResult] = []
            for req in requests:
                if req.task_id.endswith("_00"):
                    r = 0.0
                elif req.task_id.endswith("_02"):
                    r = 1.0
                else:
                    r = 1.0 if req.attempt_idx % 2 == 0 else 0.0
                out.append(
                    RolloutResult(
                        task_id=req.task_id,
                        group_id=req.group_id,
                        attempt_idx=req.attempt_idx,
                        harness_name=req.harness.name,
                        ok=True,
                        reward=r,
                        correctness=r,
                        n_tool_calls=2,
                        output_tokens=40,
                    )
                )
            return out

    split_keep = qualify_tasks(
        tasks,
        harness=target,
        base_model="Qwen/Qwen3-4B",
        rollout_runner=_TieredRunner(),
        llm_url="http://127.0.0.1:8000",
        k_rollouts=4,
        group_size=4,
        keep_all_fail=True,
        seed=42,
    )
    selected = set(split_keep.train_ids) | set(split_keep.dev_ids)
    assert split_keep.all_fail_ids and all(t.endswith("_00") for t in split_keep.all_fail_ids)
    assert split_keep.mixed_ids and all(t.endswith("_01") for t in split_keep.mixed_ids)
    assert split_keep.all_pass_ids and all(t.endswith("_02") for t in split_keep.all_pass_ids)
    assert selected == set(split_keep.mixed_ids) | set(split_keep.all_fail_ids)
    assert selected.isdisjoint(set(split_keep.all_pass_ids))


def test_harbor_bridge_sigterm_supervisor_shutdown_aborts_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug #3: supervisor shutdown immediately breaks out of rollout loop without spawning more tasks."""
    import types

    task_dir = _make_clean_task(tmp_path, "sigterm-task")
    target = HarnessTarget(name="pi", dataset=str(tmp_path))
    reqs = [
        RolloutRequest(
            task_id=task_dir.name,
            task_dir=task_dir,
            harness=target,
            llm_url="http://127.0.0.1:8000/v1",
            model_name="Qwen/Qwen3-4B",
            group_id="g0",
            attempt_idx=i,
        )
        for i in range(4)
    ]

    class _FakeCapture:
        def __init__(self, **_kw: Any) -> None:
            self.url = "http://127.0.0.1:0"
            self.registry = SimpleNamespace(
                create=lambda **_k: SimpleNamespace(session_id="s1"),
                delete=lambda _sid: True,
            )

    # Case A: rollout_fn raises RuntimeError from openenv supervisor shutdown.
    started_a: list[int] = []

    async def _raising_rollout(**_kw: Any) -> Any:
        started_a.append(1)
        raise RuntimeError("sandbox supervisor is shutting down; not starting a new sandbox")

    bridge_a = HarborOpenEnvBridge(
        max_concurrent_containers=1,
        capture_factory=_FakeCapture,
        rollout_fn=_raising_rollout,
    )
    with pytest.raises(RuntimeError, match="sandbox supervisor is shutting down"):
        bridge_a.run_rollouts(reqs)
    assert len(started_a) == 1

    # Case B: rollout_fn wraps supervisor shutdown into HarborRolloutResult(ok=False, error=...).
    started_b: list[int] = []

    async def _wrapped_rollout(**_kw: Any) -> Any:
        started_b.append(1)
        return SimpleNamespace(
            ok=False,
            reward=None,
            error="sandbox supervisor is shutting down; not starting a new sandbox",
            exception_type="RuntimeError",
            turns=[],
            findings=[],
            atif="none",
            wall_s=0.1,
            n_trainable_tokens=0,
        )

    bridge_b = HarborOpenEnvBridge(
        max_concurrent_containers=1,
        capture_factory=_FakeCapture,
        rollout_fn=_wrapped_rollout,
    )
    with pytest.raises(RuntimeError, match="sandbox supervisor is shutting down"):
        bridge_b.run_rollouts(reqs)
    assert len(started_b) == 1

    # Case C: process-wide openenv supervisor is already closing -> refuses BEFORE any task runs.
    started_c: list[int] = []

    async def _never_rollout(**_kw: Any) -> Any:
        started_c.append(1)
        return SimpleNamespace(ok=True, reward=1.0, turns=[], findings=[], atif="none", wall_s=0.1)

    fake_sup_mod = types.ModuleType("openenv.harbor.supervisor")
    fake_sup_mod._supervisor = SimpleNamespace(_closing=True, _handling=False, _previous={})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openenv.harbor.supervisor", fake_sup_mod)
    bridge_c = HarborOpenEnvBridge(
        max_concurrent_containers=1,
        capture_factory=_FakeCapture,
        rollout_fn=_never_rollout,
    )
    with pytest.raises(RuntimeError, match="sandbox supervisor is shutting down"):
        bridge_c.run_rollouts(reqs)
    assert started_c == []

    # Case D: SIGTERM trapped as _Stopped inside sup._cleanup task is re-raised directly in finally:.
    import signal

    from actuator.adapters.trl.harbor_openenv import _chain_pending_supervisor_sigterm
    from actuator.cli.launch import _Stopped

    trapped_task_holder: list[asyncio.Task[Any]] = []

    async def _simulate_cancelled_cleanup() -> None:
        async def _cleanup_then_chain() -> None:
            try:
                await asyncio.sleep(10)
            finally:
                raise _Stopped(signal.SIGTERM)

        t = asyncio.create_task(_cleanup_then_chain())
        trapped_task_holder.append(t)
        await asyncio.sleep(0)
        raise RuntimeError("sandbox supervisor is shutting down")

    with pytest.raises(RuntimeError):
        asyncio.run(_simulate_cancelled_cleanup())
    trapped_cleanup = trapped_task_holder[0]
    assert trapped_cleanup.done() and not trapped_cleanup.cancelled()

    sup_trapped = SimpleNamespace(
        _closing=True,
        _handling=False,
        _cleanup=trapped_cleanup,
        _previous={},
        _chain=lambda _s: (_ for _ in ()).throw(AssertionError("_chain must not run")),
    )
    fake_sup_mod._supervisor = sup_trapped  # type: ignore[attr-defined]
    with pytest.raises(_Stopped):
        _chain_pending_supervisor_sigterm()
    assert sup_trapped._cleanup is None

    # Case E: Ctrl-C (SIGINT) leaves _closing=True, _handling=False, SIGTERM still in _previous -> MUST NOT hijack into SIGTERM.
    chained: list[int] = []
    fake_sup_mod._supervisor = SimpleNamespace(  # type: ignore[attr-defined]
        _closing=True,
        _handling=False,
        _cleanup=None,
        _previous={signal.SIGTERM: signal.SIG_DFL},
        _chain=lambda s: chained.append(int(s)),
    )
    _chain_pending_supervisor_sigterm()
    assert chained == []

    # Case F: _handling=True, _closing=False race on main thread chains pending SIGTERM.
    fake_sup_mod._supervisor = SimpleNamespace(  # type: ignore[attr-defined]
        _closing=False,
        _handling=True,
        _cleanup=None,
        _previous={signal.SIGTERM: signal.SIG_DFL},
        _chain=lambda s: chained.append(int(s)),
    )
    _chain_pending_supervisor_sigterm()
    assert chained == [int(signal.SIGTERM)]


def test_lora_collision_recovery_and_unload_cleanup(tmp_path: Path) -> None:
    """Bug #5: HTTP 400 already-loaded LoRA unloads once + retries (load_inplace=False) and unloads on exit."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from actuator.adapters.trl.harness_grpo import SingleGpuSleepWakeCoordinator
    from actuator.cli.launch import register_lora_adapter

    adapter_dir = tmp_path / "lora-v0"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")

    # 1. SingleGpuSleepWakeCoordinator recovers from HTTP 400 already-loaded and unloads all on close.
    loaded: set[str] = {"actuator-pi-v0"}
    calls: list[tuple[str, dict[str, Any] | None]] = []

    def _fake_post(url: str, payload: dict[str, Any] | None, _t: float) -> tuple[int, str]:
        path = url.rsplit("8000", 1)[1]
        calls.append((path, payload))
        name = str((payload or {}).get("lora_name") or "")
        if path == "/v1/load_lora_adapter":
            assert payload is not None and payload["load_inplace"] is False
            if name in loaded:
                return 400, f'{{"error":{{"message":"The lora adapter \'{name}\' has already been loaded."}}}}'
            loaded.add(name)
            return 200, '{"status":"ok"}'
        if path == "/v1/unload_lora_adapter":
            loaded.discard(name)
            return 200, '{"status":"ok"}'
        return 200, "{}"

    coord = SingleGpuSleepWakeCoordinator(
        "http://127.0.0.1:8000",
        lora_name="actuator-pi",
        lora_dir=tmp_path / "loras",
        http_post=_fake_post,
    )
    coord.load_lora("actuator-pi-v0", adapter_dir)
    assert [p for p, _ in calls] == [
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
        "/v1/load_lora_adapter",
    ]
    assert "actuator-pi-v0" in loaded
    coord.unload_all_loras()
    assert "actuator-pi-v0" not in loaded

    # 2. launch.register_lora_adapter also unloads & retries once on already-loaded HTTP 400.
    srv_loaded: set[str] = {"cand-dup"}
    srv_calls: list[tuple[str, dict[str, Any]]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            srv_calls.append((self.path, body))
            name = str(body.get("lora_name") or "")
            if self.path == "/v1/load_lora_adapter" and name in srv_loaded:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(
                    f'{{"error":{{"message":"The lora adapter \'{name}\' has already been loaded."}}}}'.encode()
                )
                return
            if self.path == "/v1/unload_lora_adapter":
                srv_loaded.discard(name)
            elif self.path == "/v1/load_lora_adapter":
                srv_loaded.add(name)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        assert register_lora_adapter(f"http://127.0.0.1:{port}", "cand-dup", adapter_dir) == "cand-dup"
        assert [p for p, _ in srv_calls] == [
            "/v1/load_lora_adapter",
            "/v1/unload_lora_adapter",
            "/v1/load_lora_adapter",
        ]
    finally:
        srv.shutdown()
        srv.server_close()


def test_guarded_capture_usage_fallback_when_capture_tokens_false(tmp_path: Path) -> None:
    """Bug #8c: ASGI wrapper extracts JSON & SSE usage tokens for eval rollouts (capture_tokens=False)."""
    from actuator.adapters.trl.harbor_openenv import _convert_harbor_rollout

    auth = TrajectoryAuthManager(run_id="usage-test")
    tok = auth.issue_token("eval-g0", "traj-0")
    usage_totals: dict[str, dict[str, int]] = {}

    async def _json_upstream(scope: dict[str, Any], receive: Any, send: Any) -> None:
        body = json.dumps(
            {
                "choices": [{"message": {"role": "assistant", "content": "done"}}],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 123,
                    "completion_tokens_details": {"reasoning_tokens": 41},
                },
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def _sse_upstream(scope: dict[str, Any], receive: Any, send: Any) -> None:
        sse_body = (
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":77,'
            b'"completion_tokens_details":{"reasoning_tokens":19}}}\n\n'
            b"data: [DONE]\n\n"
        )
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        await send({"type": "http.response.body", "body": sse_body, "more_body": False})

    async def _call(app: Any) -> None:
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"authorization", f"Bearer {tok}".encode("latin-1"))],
        }
        sent: list[dict[str, Any]] = []

        async def _recv() -> dict[str, Any]:
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def _send(msg: dict[str, Any]) -> None:
            sent.append(msg)

        await app(scope, _recv, _send)

    app_json = build_guarded_capture_asgi(
        _json_upstream,
        auth_manager=auth,
        internal_health_token="h",
        usage_totals=usage_totals,
    )
    app_sse = build_guarded_capture_asgi(
        _sse_upstream,
        auth_manager=auth,
        internal_health_token="h",
        usage_totals=usage_totals,
    )
    asyncio.run(_call(app_json))
    asyncio.run(_call(app_sse))
    assert usage_totals[tok] == {"output_tokens": 200, "reasoning_tokens": 60}

    req = RolloutRequest(
        task_id="t0",
        task_dir=tmp_path,
        harness=HarnessTarget(name="pi", dataset=str(tmp_path)),
        llm_url="http://127.0.0.1:8000/v1",
        model_name="m",
        group_id="g0",
        attempt_idx=0,
        capture_tokens=False,
    )
    res = _convert_harbor_rollout(
        SimpleNamespace(
            ok=True,
            reward=1.0,
            turns=[SimpleNamespace(turn=0, text="done", tool_calls=[], n_tools=1)],
            findings=[],
            atif="none",
            wall_s=3.2,
            n_trainable_tokens=0,
        ),
        req=req,
        usage_override=usage_totals[tok],
    )
    assert res.output_tokens == 200
    assert res.reasoning_tokens == 60


def test_bridge_request_cancel_and_cleanup_active_batches_removes_suffixed_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling an in-flight rollout batch aborts promptly and cleans suffixed containers/relay."""
    import threading
    import time

    import actuator.adapters.trl.harbor_openenv as ho
    from actuator.adapters.trl.environments import HarborOpenEnvRolloutWorker

    task_dir = tmp_path / "task-cancel"
    task_dir.mkdir()
    (task_dir / "task.toml").write_text("[task]\nname = 't'\n", encoding="utf-8")

    started = threading.Event()
    cancelled = threading.Event()
    cleanup_calls: list[tuple[str, Path | None, str | None]] = []
    relay_stops: list[str] = []

    async def _slow_rollout(**_kwargs: Any) -> Any:
        started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("slow rollout should have been cancelled")

    monkeypatch.setattr(
        ho,
        "cleanup_run_containers",
        lambda rid, tdir=None, *, network_name=None, docker_bin="docker": cleanup_calls.append(
            (rid, tdir, network_name)
        ),
    )
    monkeypatch.setattr(ho, "stop_capture_relay", lambda rid: relay_stops.append(rid))

    bridge = HarborOpenEnvBridge(
        run_id="r-cancel-test",
        trials_dir=tmp_path / "trials",
        rollout_fn=_slow_rollout,
        capture_factory=lambda **_kw: SimpleNamespace(url="http://127.0.0.1:0", registry={}),
    )
    req = RolloutRequest(
        task_id="task-cancel",
        task_dir=task_dir,
        harness=HarnessTarget(name="pi", dataset=str(tmp_path)),
        llm_url="http://127.0.0.1:8000/v1",
        model_name="m",
        group_id="g0",
        attempt_idx=0,
    )

    caught: list[BaseException] = []

    def _run() -> None:
        try:
            bridge.run_rollouts([req])
        except BaseException as exc:  # noqa: BLE001
            caught.append(exc)

    worker_thread = threading.Thread(target=_run, daemon=True)
    worker_thread.start()
    assert started.wait(timeout=5.0)
    t0 = time.monotonic()
    bridge.request_cancel()
    worker_thread.join(timeout=5.0)
    elapsed = time.monotonic() - t0
    assert not worker_thread.is_alive()
    assert elapsed < 3.0
    assert cancelled.is_set()
    assert caught, "cancelled rollout batch must raise"
    assert any(
        rid.startswith("r-cancel-test-") and tdir is not None and net == f"actuator-{rid}"
        for rid, tdir, net in cleanup_calls
    )

    # Also verify forced fallback cleanup_active_batches handles an active suffixed batch
    # whose worker thread has not unwound yet.
    cleanup_calls.clear()
    relay_stops.clear()
    stuck_dir = tmp_path / "stuck-batch"
    stuck_dir.mkdir()
    stuck_relay = tmp_path / "stuck-relay"
    stuck_relay.mkdir()
    stopped_runtime: list[bool] = []
    bridge._active_batches["r-cancel-test-deadbeef"] = {
        "staged_dir": stuck_dir,
        "owns_staged_dir": True,
        "run_network": "actuator-r-cancel-test-deadbeef",
        "relay_dir": stuck_relay,
        "relay_started": True,
        "runtime": SimpleNamespace(stop=lambda: stopped_runtime.append(True)),
        "shutdown_abort": threading.Event(),
        "loop": None,
        "tasks": [],
    }
    bridge.cleanup_active_batches()
    assert stopped_runtime == [True]
    assert relay_stops == ["r-cancel-test-deadbeef"]
    assert ("r-cancel-test-deadbeef", stuck_dir, "actuator-r-cancel-test-deadbeef") in cleanup_calls
    assert ("r-cancel-test", None, None) in cleanup_calls
    assert not stuck_relay.exists()
    assert not stuck_dir.exists()
    assert not bridge._active_batches

    # Verify HarborRolloutWorker.stop() calls bridge.request_cancel() BEFORE join and
    # bridge.cleanup_active_batches() after join.
    call_order: list[str] = []

    class _FakeBridge:
        run_id = "r-worker-order"

        def reset_cancel(self) -> None:
            call_order.append("reset")

        def request_cancel(self) -> None:
            call_order.append("cancel")

        def cleanup_active_batches(self) -> None:
            call_order.append("cleanup")

    worker = HarborOpenEnvRolloutWorker(
        bridge=_FakeBridge(),
        task_dirs=[task_dir],
        targets=[HarnessTarget(name="pi", dataset=str(tmp_path))],
        llm_url="http://127.0.0.1:8000/v1",
        base_model_name="m",
        num_generations=1,
        seed=0,
    )
    worker.stop()
    assert call_order == ["cancel", "cleanup"]


