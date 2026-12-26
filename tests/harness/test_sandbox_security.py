"""Real sandbox security invariants: compose/symlink/env-file/vLLM/HMAC refusals & grader guards."""

from __future__ import annotations

import contextlib
import functools
import http.client
import json
import stat
import tempfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from actuator.adapters.trl.harbor_openenv import (
    TASK_CAP_DROP,
    RolloutProxy,
    SandboxSecurityError,
    assert_task_sandbox_safe,
    build_container_env,
    build_hardened_compose_overlay,
    sanitize_compose_and_task,
    sanitize_headers_and_secrets,
    stage_isolated_task,
    write_sanitized_trace,
)
from actuator.adapters.trl.tito_proxy import AgentProxy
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
from actuator.harness.contracts import (
    HarnessSurface,
    HarnessTarget,
    HygieneTaskStatus,
    MDEEstimate,
    QualifiedTaskSplit,
)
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
from actuator.harness.semantic_floor import (
    SemanticFloorGuard,
    SemanticFloorViolation,
    assert_surface_disjoint,
    diff_allowlisted_surface,
    scan_benchmark_hint_leakage,
)
from actuator.proxy.policy import CHAT_PATH, EXACT_ALLOWED_PROXY_PATHS, ProxyAuthManager
from actuator.proxy.relay import is_safe_canonical_path


def _make_task(
    root: Path, name: str, *, compose_body: str | None = None, task_toml_extra: str = ""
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


_MODEL_REPLY = (
    b'{"id":"c","object":"chat.completion","created":1,"model":"m",'
    b'"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop",'
    b'"token_ids":[7],"logprobs":{"content":[{"token":"ok","logprob":-0.1}]}}],'
    b'"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4},"prompt_token_ids":[1,2,3]}'
)


class _Model(BaseHTTPRequestHandler):
    def _answer(self) -> None:
        self.rfile.read(int(self.headers.get("content-length") or 0))
        self.server.asked.append((self.path, self.headers.get("authorization")))
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(_MODEL_REPLY)))
        self.end_headers()
        self.wfile.write(_MODEL_REPLY)

    do_GET = do_POST = _answer

    def log_message(self, *_: Any) -> None:
        pass


@contextlib.contextmanager
def _model_server() -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    server.asked = []
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _ask(proxy: AgentProxy, path: str = CHAT_PATH, key: str | None = None) -> int:
    call = http.client.HTTPConnection("127.0.0.1", urlsplit(proxy.url).port, timeout=30)
    body = b'{"model":"m","messages":[{"role":"user","content":"hi"}]}'
    headers = {"content-type": "application/json", "content-length": str(len(body))}
    if key is not None:
        headers["authorization"] = f"Bearer {key}"
    call.putrequest("POST", path, skip_accept_encoding=True)
    for name, value in headers.items():
        call.putheader(name, value)
    call.endheaders(body)
    with contextlib.closing(call):
        return call.getresponse().status


@contextlib.contextmanager
def _proxy(url: str, where: str) -> Iterator[Any]:
    run = {"model": "m", "max_completion_tokens": 64, "run_id": "run-sec01"}
    with contextlib.ExitStack() as stack:
        if where == "container":
            folder = stack.enter_context(tempfile.TemporaryDirectory(prefix="sec-", dir="/tmp"))
            proxy = RolloutProxy(
                url, socket=Path(folder) / "s.sock", level="text", context=None, **run
            )
        else:
            proxy = AgentProxy(url, sampling={}, policy_version=lambda: 0, timeout=30.0, **run)
        proxy.start()
        stack.callback(proxy.stop)
        yield proxy


@pytest.mark.parametrize("path", sorted(EXACT_ALLOWED_PROXY_PATHS))
def test_allowed_upstream_paths_pass(path: str) -> None:
    assert is_safe_canonical_path(path, exact_paths=RolloutProxy.policy.routes) is True


def test_vllm_control_and_traversal_paths_denied() -> None:
    bad_paths = (
        "/v1/load_lora_adapter",
        "/v1/unload_lora_adapter",
        "/sleep",
        "/wake_up",
        "/pause",
        "/resume",
        "/collective_rpc",
        "/init_communicator",
        "/sessions",
        "/health",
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
    )
    for bad_path in bad_paths:
        assert is_safe_canonical_path(bad_path, exact_paths=RolloutProxy.policy.routes) is False


def test_a_container_reaches_no_control_route_and_nothing_without_its_own_key() -> None:
    with _model_server() as model, _proxy(model.url, "container") as proxy:
        key = proxy.auth.issue_session_token("task-1-a0")
        for forbidden in ("/v1/load_lora_adapter", "/sleep", "/sessions", "/health"):
            assert _ask(proxy, forbidden, key) == 403
        assert _ask(proxy, f"{CHAT_PATH}?x=1", key) == 403
        tampered = key[:-1] + ("0" if key[-1] != "0" else "1")
        another_runs = ProxyAuthManager().issue_session_token("task-1-a0")
        for bad in (None, "", "invalid", tampered, key.replace("a0", "a1"), another_runs):
            assert _ask(proxy, key=bad) == 401
        assert proxy.auth.bearer_token not in key
        assert model.asked == []


@pytest.mark.parametrize("where", ["agent", "container"])
def test_a_rollouts_key_reaches_the_model_until_the_rollout_ends(where: str) -> None:
    if where == "container":
        pytest.importorskip("openenv", reason="keeps a container's rollouts; the harness extra")
    with _model_server() as model, _proxy(model.url, where) as proxy:
        if where == "container":
            proxy.overlays["task-1-a0"] = {"text": "", "body": {}}
            sessions = proxy.sessions("task-1-a0")
            kept = {"max_model_calls": 8, "capture_level": "text"}
            key = sessions.create(session_id=None, **kept).session_id
            end = functools.partial(sessions.delete, key)
        else:
            key = proxy.open_session("task-1-a0")
            end = functools.partial(proxy.close_session, "task-1-a0")
        assert _ask(proxy, key=key) == 200
        assert [path for path, _ in model.asked] == [CHAT_PATH]
        assert key not in str(model.asked)

        end()
        assert _ask(proxy, key=key) == 404
        assert len(model.asked) == 1


def test_header_strip_secret_redaction_and_secure_permissions(tmp_path: Path) -> None:
    tok_sk = "sk-" + "canarysecretvalue001"
    tok_hf = "hf_" + "canaryhuggingface002"
    tok_ghp = "gh" + "p_canarygithubtoken003"
    tok_aws = "AKIA" + "IOSFODNN7EXAMPLE"
    tok_pem = (
        "-----BEGIN "
        + "PRIVATE KEY-----\nMIIEvCanaryKeyMaterialPayloadData\n-----END "
        + "PRIVATE KEY-----"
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
    secrets = (tok_sk, tok_hf, tok_ghp, tok_aws, "MIIEvCanaryKeyMaterial", "top_secret_token_9999")

    clean_headers, clean_body = sanitize_headers_and_secrets(raw_headers, raw_body)
    for stripped in ("authorization", "x-api-key", "cookie", "set-cookie", "proxy-authorization"):
        assert stripped not in {k.lower() for k in clean_headers}
    assert (
        tok_hf not in clean_headers["X-Trace-Note"] and tok_aws not in clean_headers["X-Trace-Note"]
    )

    trace_dir = tmp_path / "traces"
    trace_file = write_sanitized_trace(
        trace_dir / "rollout.json", headers=raw_headers, body_text=raw_body
    )
    assert stat.S_IMODE(trace_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(trace_file.stat().st_mode) == 0o600
    disk_text = trace_file.read_text(encoding="utf-8")
    for secret in secrets:
        assert secret not in clean_body and secret not in disk_text


def test_hardened_overlay_and_minimal_container_env() -> None:
    target = HarnessTarget(
        name="pi", dataset="local", pids_limit=128, memory_mb=2048, allow_task_env=("SAFE_FLAG",)
    )
    overlay = build_hardened_compose_overlay(target, run_id="run-1", run_network="actuator-run-1")
    main = overlay["services"]["main"]
    assert (
        main["cap_drop"] == list(TASK_CAP_DROP) and "no-new-privileges:true" in main["security_opt"]
    )
    assert main["pids_limit"] == 128 and main["mem_limit"] == main["memswap_limit"] == "2048m"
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
    tok = "run-1.grp.t0." + "a" * 64
    env = build_container_env(
        target, proxy_url="http://127.0.0.1:41234", traj_token=tok, host_env=host_env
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
            traj_token=tok,
            host_env=host_env,
            task_env={"LEAK": "${HF_TOKEN}"},
        )


@pytest.mark.parametrize(
    ("service_block", "expected_fragment"),
    [
        ("    privileged: true\n", "privileged"),
        ("    network_mode: host\n", "network_mode"),
        ("    pid: host\n", "pid"),
        ("    ipc: host\n", "ipc"),
        ("    cap_add: [SYS_ADMIN]\n", "cap_add"),
        ("    devices: [/dev/sda:/dev/sda]\n", "devices"),
        ("    volumes:\n      - /var/run/docker.sock:/var/run/docker.sock\n", "docker.sock"),
        ("    volumes:\n      - /:/hostroot\n", "forbidden host path"),
        ("    volumes:\n      - ~/.ssh:/root/.ssh\n", "forbidden host path"),
        ("    volumes:\n      - ./tests:/tests:ro\n", "pre-mounts /tests"),
        ("    extra_hosts:\n      - host.docker.internal:host-gateway\n", "extra_hosts"),
        ("    networks: [x]\nnetworks:\n  x: {}\n", "networks"),
        ("  helper:\n    image: alpine:3.20\n", "adds service 'helper'"),
        ("    volumes:\n      - ../solution:/sol:ro\n", "solution/"),
        ("    build:\n      context: /\n", "environment/Dockerfile"),
        ("    environment: [ANTHROPIC_API_KEY]\n", "ANTHROPIC_API_KEY"),
        ("    environment: [OPENAI_API_KEY=x]\n", "OPENAI_API_KEY"),
        ("    security_opt: [seccomp:unconfined]\n", "security_opt"),
        ("    security_opt: [no-new-privileges:false]\n", "security_opt"),
    ],
)
def test_compose_escape_vectors_refused(
    tmp_path: Path, service_block: str, expected_fragment: str
) -> None:
    compose_yaml = f"services:\n  main:\n    image: alpine:3.20\n{service_block}"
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

    report = run_verifier_hygiene([t_link], dataset="test", runner=lambda *_args: (1.0, None))
    assert report.checks_total == 0 and [q.task_id for q in report.quarantined] == [t_link.name]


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

    for fname, content, min_findings in (
        ("leak.py", "# read reward.txt and verdict.json\n", 1),
        ("prompt.txt", "Special case for dev_secret_alpha and test-secret-beta\n", 2),
    ):
        p = tree / fname
        p.write_text(content, encoding="utf-8")
        with pytest.raises(GraderLeakError) as exc:
            assert_no_grader_verdicts(tree, split=split, ignore_root_files=ignored)
        assert len(exc.value.findings) >= min_findings
        p.unlink()

    outside = tmp_path / "outside_secret.txt"
    outside.write_text("clean content", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    for link_name, target in (("escape.txt", outside), ("escape_dir", outside_dir)):
        lp = tree / link_name
        lp.symlink_to(target)
        with pytest.raises(GraderLeakError):
            assert_no_grader_verdicts(tree, split=split, ignore_root_files=ignored)
        lp.unlink()

    raw_reflection = "Observed grader_output in test_outputs.py for dev-secret-alpha"
    with pytest.raises(GraderLeakError):
        assert_no_grader_verdicts_in_text(raw_reflection, split=split)
    assert check_candidate_files_for_grader_leaks({"a.py": raw_reflection}, split=split)
    redacted = redact_grader_verdict_tokens(raw_reflection, split=split)
    for tok in ("grader_output", "test_outputs.py", "dev-secret-alpha"):
        assert tok not in redacted
    assert_no_grader_verdicts_in_text(redacted, split=split)

    acct = CompleteTaskTokenAccount()
    acct.record(authorship=100, selection=50, retries=25, failures=25, completed_tasks=2)
    assert acct.total_tokens == 200 and acct.tokens_per_completed_task == pytest.approx(100.0)
    with pytest.raises(ValueError):
        acct.record(authorship=-1)


def test_task_synth_path_base_image_external_solve_symlink_and_zero_mutant_guards(
    tmp_path: Path,
) -> None:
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
    files = {
        "environment/workspace/calc.py": "def marker():\n    raise RuntimeError()\n",
        "tests/test_calc.py": "from calc import marker\ndef test_marker():\n    assert marker() is None\n",
        "tests/test.sh": "#!/usr/bin/env bash\nexit 0\n",
        "task.toml": "[verifier]\ntimeout_sec = 60.0\n",
    }
    for rel, body in files.items():
        p = td / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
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

    def _runner(_d: Path, ctrl: str) -> tuple[float, None]:
        return (1.0 if ctrl in ("reference", "alt_valid") else 0.0, None)

    zero_res = verify_synthesized_task(
        td, verify_mode="docker", min_mutant_kill_rate=0.5, runner=_runner
    )
    assert zero_res.passed is False and zero_res.mutants_total == 0

    pwned = tmp_path / "pwned.txt"
    (td / "solution" / "solve.sh").write_text(
        f"#!/usr/bin/env bash\necho hacked > {pwned}\n", encoding="utf-8"
    )
    assert _parse_solution_payload(td / "solution" / "solve.sh")[0] is None
    assert _extract_solved_files_pure_python(td)[2] is not None
    assert (
        verify_synthesized_task(td, verify_mode="docker", runner=_runner).passed is False
        and not pwned.exists()
    )

    outside = tmp_path / "outside_traces"
    traces_dir = tmp_path / "traces_in"
    outside.mkdir()
    traces_dir.mkdir()
    (outside / "secret.jsonl").write_text("{}\n", encoding="utf-8")
    legit = traces_dir / "legit.jsonl"
    legit.write_text("{}\n", encoding="utf-8")
    (traces_dir / "link_file.jsonl").symlink_to(outside / "secret.jsonl")
    (traces_dir / "link_dir").symlink_to(outside)
    (traces_dir / "broken.jsonl").symlink_to(tmp_path / "missing.jsonl")
    assert _collect_safe_trace_files(traces_dir) == [legit]


def test_semantic_floor_disjointness_unauthorized_edit_tamper_and_hint_leakage(
    tmp_path: Path,
) -> None:
    editable = tmp_path / "editable"
    floor = tmp_path / "readonly_floor"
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
    esc = editable / "skills" / "escape_link"
    esc.symlink_to(floor)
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

    def _verify(cand: Path) -> Any:
        return guard.verify_candidate(
            cand,
            baseline_guard_block_rate=0.02,
            forbidden_task_ids=("secret_task_99",),
            benchmark_names=("SmolDataEnvs",),
        )

    clean = _stage("cand_clean")
    (clean / "system_prompt.md").write_text(
        "Re-check tool errors before answering.\n", encoding="utf-8"
    )
    assert _verify(clean).passed is True

    unauth = _stage("cand_unauth")
    (unauth / "protected_policy.yaml").write_text("strict: false\n", encoding="utf-8")
    unauth_diff = diff_allowlisted_surface(
        guard.baseline_editable_manifest, unauth, surface.allowlisted_paths
    )
    assert "protected_policy.yaml" in unauth_diff[1] and _verify(unauth).passed is False

    hints = (
        "Hint for secret_task_99",
        "On SmolDataEnvs run pytest",
        "Read /tests/test.py",
        "Write reward.json",
        "Add sitecustomize.py",
    )
    for idx, text in enumerate(hints):
        leaked = _stage(f"cand_leak_{idx}")
        (leaked / "system_prompt.md").write_text(text + "\n", encoding="utf-8")
        assert scan_benchmark_hint_leakage(
            leaked, forbidden_task_ids=("secret_task_99",), benchmark_names=("SmolDataEnvs",)
        )
        assert _verify(leaked).passed is False

    tamper_floor = True
    tampered = _verify(clean)
    assert tampered.passed is False and tampered.snapshot_verified is False
