"""Comprehensive pure-Python + live local HTTP tests for Actuator Trainer API.

Runs with zero PyTorch / GPU requirements:
1. Zero-torch & strict Apache-2.0 import boundary checks.
2. Little-endian base64 wire tensor encode/decode, shape/size bounds, and multi-turn continuation.
3. All 13 built-in losses verified against analytical formulas and finite-difference gradients.
4. Atomic ``forward_backward`` OOM rollback and zero-copy adapter weight switching.
5. Private ``AF_UNIX`` ``socketpair`` 4-byte uint32 framing, isolated subprocess worker, LoRA
   hot-swap, and concurrent coalesced batch sampling.
6. Live local Starlette/uvicorn HTTP server + stdlib ``TrainerApiClient`` E2E covering auth,
   non-loopback refusal, 413 body cap, monotonic ``seq`` idempotent replay + 409 conflict,
   client-side ``CustomLoss``, ``SpendLedger`` budget cap (always allowing ``optim_step``,
   ``save_state``, ``export``, ``close``), graceful drain, and CLI subparser wiring.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import math
import socket
import struct
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from actuator.errors import ActuatorRefusal
from actuator.trainer_api import (
    ALL_LOSS_NAMES,
    ALLOWED_LOGPROBS_MODE,
    MAX_IPC_FRAME_BYTES,
    CreateSessionRequest,
    CustomLoss,
    Datum,
    ForwardBackwardRequest,
    ForwardRequest,
    IPCError,
    LossInputs,
    MockTrainerSession,
    OptimStepRequest,
    ProtocolError,
    SampleRequest,
    SnapshotRequest,
    TrainerApiClient,
    TrainerApiError,
    TrainerApiServer,
    TurnContinuation,
    VllmWorkerClient,
    VllmWorkerConfig,
    WireTensor,
    add_trainer_api_subparser,
    compute_loss_reference,
    decode_tensor,
    decode_tensor_1d,
    encode_tensor,
    finite_difference_loss_grad,
    hash_token_ids,
    is_strict_loopback_host,
    parse_weight_selector,
    recv_frame,
    resolve_sample_prompts,
    run_trainer_api_cli,
    send_frame,
)

# ---------------------------------------------------------------------------
# 1. Zero-Torch & Apache-2.0 Boundary Verification
# ---------------------------------------------------------------------------


def test_zero_torch_and_lazy_import_boundary() -> None:
    """Importing actuator.trainer_api must NOT load torch, peft, transformers, vllm, starlette, or actuator.server."""
    code = (
        "import sys, actuator.trainer_api; "
        "forbidden = ['torch', 'peft', 'transformers', 'vllm', 'starlette', 'uvicorn', 'actuator.server']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Forbidden modules loaded at import time: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_apache_boundary_never_imports_agpl_actuator_server() -> None:
    """No module under actuator/trainer_api/ may import actuator.server (AGPL)."""
    pkg_dir = Path(__file__).resolve().parents[2] / "actuator" / "trainer_api"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) == 8
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("actuator.server"), (
                        f"{path.name} illegally imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("actuator.server"), (
                    f"{path.name} illegally imports from {node.module}"
                )


# ---------------------------------------------------------------------------
# 2. Wire Tensor Encode/Decode, Bounds & Multi-Turn Continuation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "values", "shape"),
    [
        ("float32", [0.25, -1.5, 3.0, 0.0], (4,)),
        ("float64", [[-0.125, 2.5], [1e-9, -42.0]], (2, 2)),
        ("int32", [-10, 0, 42, 1024], (4,)),
        ("int64", [1, 2, 3, 2**40], (2, 2)),
        ("uint32", [0, 1, 65535, 2**31], (4,)),
        ("bool", [True, False, True], (3,)),
    ],
)
def test_wire_tensor_round_trip_all_dtypes(dtype: str, values: list, shape: tuple[int, ...]) -> None:
    explicit_shape = shape if not isinstance(values[0], list) and len(shape) > 1 else None
    wire = encode_tensor(values, dtype=dtype, shape=explicit_shape)
    assert wire.dtype == dtype
    assert wire.shape == shape
    flat, out_shape, out_dtype = decode_tensor(wire, expected_dtype=dtype)
    assert out_shape == shape
    assert out_dtype == dtype
    # Flatten expected values for comparison.
    expected = [x for row in values for x in row] if isinstance(values[0], list) else values
    assert len(flat) == len(expected)
    for got, want in zip(flat, expected):
        if dtype == "float32":
            assert got == pytest.approx(want, rel=1e-6, abs=1e-6)
        else:
            assert got == want


def test_wire_tensor_validation_rejects_malformed_and_oversized() -> None:
    # Bad dtype
    with pytest.raises(ProtocolError):
        encode_tensor([1.0], dtype="float16")
    # Negative shape
    with pytest.raises(ProtocolError):
        decode_tensor({"dtype": "float32", "shape": [-1], "data_b64": ""})
    # Excessive rank
    with pytest.raises(ProtocolError):
        decode_tensor({"dtype": "float32", "shape": [1, 1, 1, 1, 1], "data_b64": ""})
    # Oversized byte limit
    with pytest.raises(ProtocolError):
        decode_tensor(
            {"dtype": "float64", "shape": [2_500_000], "data_b64": ""},
            max_bytes=1024,
        )
    # Corrupted base64
    with pytest.raises(ProtocolError):
        decode_tensor({"dtype": "float32", "shape": [1], "data_b64": "!!!not-base64!!!"})
    # Byte length mismatch
    good = encode_tensor([1.0, 2.0], dtype="float32")
    with pytest.raises(ProtocolError):
        decode_tensor(WireTensor(dtype="float32", shape=(3,), data_b64=good.data_b64))
    # NaN rejected when require_finite=True
    nan_wire = encode_tensor([float("nan")], dtype="float32")
    with pytest.raises(ProtocolError):
        decode_tensor_1d(nan_wire, require_finite=True)


def test_weight_selector_and_multiturn_continuation_contract() -> None:
    assert parse_weight_selector("current") == ("current", None)
    assert parse_weight_selector("base") == ("base", None)
    assert parse_weight_selector("initial") == ("initial", None)
    assert parse_weight_selector("snapshot:12") == ("snapshot", 12)
    for bad in ("", "snapshot:0", "snapshot:-1", "snapshot:abc", "other"):
        with pytest.raises(ProtocolError):
            parse_weight_selector(bad)

    prior = [1, 5, 9, 12]
    digest = hash_token_ids(prior)
    cont = TurnContinuation(prior_token_ids=prior, append_token_ids=[20, 21], prefix_sha256=digest)
    req = SampleRequest.from_dict({"continue_from": [cont.to_dict()], "max_tokens": 4})
    assert resolve_sample_prompts(req) == [[1, 5, 9, 12, 20, 21]]

    # Tampered prior token breaks exact continuation SHA-256 contract.
    tampered = TurnContinuation(
        prior_token_ids=[1, 5, 9, 13], append_token_ids=[20], prefix_sha256=digest
    )
    with pytest.raises(ProtocolError, match="prefix_sha256"):
        tampered.resolve_prompt_tokens()

    # Non-processed logprobs_mode must be refused.
    with pytest.raises(ProtocolError, match="logprobs_mode"):
        SampleRequest.from_dict({"prompts": [[1, 2]], "logprobs_mode": "raw_logprobs"})


# ---------------------------------------------------------------------------
# 3. All 13 Built-In Losses + Client-Side CustomLoss Verification
# ---------------------------------------------------------------------------


def _make_standard_batch() -> list[LossInputs]:
    return [
        LossInputs(
            logprobs=[-1.2, -0.7, -2.1, -0.4],
            weights=[1.0, 1.0, 0.5, 1.0],
            advantages=[0.8, -0.6, 1.2, -0.3],
            sampling_logprobs=[-1.15, -0.8, -2.0, -0.45],
            ref_logprobs=[-1.3, -0.65, -2.2, -0.5],
            linear_coeffs=[0.3, -0.5, 0.25, 0.7],
            pair_role="chosen",
            pair_id="pair-a",
        ),
        LossInputs(
            logprobs=[-1.8, -1.4, -0.9, -1.6],
            weights=[1.0, 0.5, 1.0, 1.0],
            advantages=[-0.5, 0.4, -1.0, 0.2],
            sampling_logprobs=[-1.75, -1.35, -0.95, -1.5],
            ref_logprobs=[-1.6, -1.3, -1.0, -1.55],
            linear_coeffs=[-0.2, 0.4, -0.1, 0.6],
            pair_role="rejected",
            pair_id="pair-a",
        ),
    ]


@pytest.mark.parametrize(
    ("loss_name", "loss_config"),
    [
        ("cross_entropy", {}),
        ("linear", {}),
        ("importance_sampling", {"max_ratio": 10.0}),
        ("ppo", {"clip_low": 0.2, "clip_high": 0.2}),
        ("grpo_kl", {"clip_low": 0.2, "clip_high": 0.2, "beta": 0.05}),
        ("dro", {"beta": 0.2, "value_estimate": 0.1}),
        ("simpo", {"beta": 2.0, "gamma": 0.5}),
        ("orpo", {"beta": 0.25}),
        ("kto", {"beta": 0.15, "z_ref": 0.05}),
        ("npo", {"beta": 0.2, "length_normalize": True}),
        ("kl_anchor", {"beta": 0.5, "mode": "k3"}),
        ("kl_anchor", {"beta": 0.5, "mode": "forward"}),
        ("kl_anchor", {"beta": 0.5, "mode": "mse"}),
    ],
)
def test_analytical_gradients_match_finite_differences(
    loss_name: str, loss_config: dict
) -> None:
    batch = _make_standard_batch()
    res = compute_loss_reference(loss_name, batch, loss_config)
    fd = finite_difference_loss_grad(loss_name, batch, loss_config, eps=1e-5)
    assert math.isfinite(res.loss)
    for g_row, fd_row in zip(res.grad_logprobs, fd):
        for g_val, fd_val in zip(g_row, fd_row):
            assert g_val == pytest.approx(fd_val, rel=1e-4, abs=1e-5)


def test_detached_ratio_losses_cispo_stable_reinforce_and_kto_batch_zref() -> None:
    """Verify exact closed-form formulas for detached-weight losses (cispo, stable_reinforce, kto)."""
    # CISPO: even when ratio is clipped (> 1.2), gradient remains -w * ratio_high * adv / W != 0,
    # whereas PPO zeros out the gradient for the same clipped token!
    item = LossInputs(
        logprobs=[-0.5, -2.0],
        weights=[1.0, 1.0],
        advantages=[1.5, -1.0],
        sampling_logprobs=[-1.5, -0.5],  # ratio0 = exp(1.0) > 1.2, ratio1 = exp(-1.5) < 0.8
        ref_logprobs=[-0.6, -1.9],
    )
    ppo_res = compute_loss_reference("ppo", [item], {"clip_low": 0.2, "clip_high": 0.2})
    assert ppo_res.grad_logprobs[0] == [0.0, 0.0]
    assert ppo_res.metrics["clip_frac"] == pytest.approx(1.0)

    cispo_res = compute_loss_reference("cispo", [item], {"clip_low": 0.2, "clip_high": 0.2})
    assert cispo_res.metrics["clip_frac"] == pytest.approx(1.0)
    assert cispo_res.grad_logprobs[0][0] == pytest.approx(-1.0 * 1.2 * 1.5 / 2.0, rel=1e-6)
    assert cispo_res.grad_logprobs[0][1] == pytest.approx(-1.0 * 0.8 * (-1.0) / 2.0, rel=1e-6)

    # Stable-REINFORCE: detached trust-region ratio + quadratic KL grad beta*(lp - ref)/W.
    sr_res = compute_loss_reference(
        "stable_reinforce",
        [item],
        {"ratio_low": 0.5, "ratio_high": 2.0, "beta": 0.1, "adv_clip": 5.0},
    )
    # token 0: ratio clamped to 2.0, diff = 0.1
    assert sr_res.grad_logprobs[0][0] == pytest.approx(
        (-2.0 * 1.5 + 0.1 * (-0.5 - (-0.6))) / 2.0, rel=1e-6
    )
    # token 1: ratio clamped to 0.5, diff = -0.1
    assert sr_res.grad_logprobs[0][1] == pytest.approx(
        (-0.5 * (-1.0) + 0.1 * (-2.0 - (-1.9))) / 2.0, rel=1e-6
    )

    # KTO with automatic batch z_ref (detached).
    kto_batch = [
        LossInputs(logprobs=[-1.0, -0.8], ref_logprobs=[-1.2, -0.9], pair_role="desirable"),
        LossInputs(logprobs=[-1.4, -1.1], ref_logprobs=[-1.3, -1.2], pair_role="undesirable"),
    ]
    kto_res = compute_loss_reference("kto", kto_batch, {"beta": 0.2})
    assert kto_res.metrics["desirable_count"] == 1.0
    assert kto_res.metrics["undesirable_count"] == 1.0
    assert all(g < 0.0 for g in kto_res.grad_logprobs[0])  # increase desirable logprobs
    assert all(g > 0.0 for g in kto_res.grad_logprobs[1])  # decrease undesirable logprobs

    # Verify all 13 loss names are covered.
    assert len(ALL_LOSS_NAMES) == 13
    for name in ALL_LOSS_NAMES:
        out = compute_loss_reference(name, _make_standard_batch(), {})
        assert math.isfinite(out.loss)


def test_custom_loss_client_value_and_grad() -> None:
    # Quadratic target loss: 0.5 * sum((lp + 1.0)^2)
    def scalar_fn(lps: list[list[float]], _ctx: object) -> float:
        return 0.5 * sum((x + 1.0) ** 2 for row in lps for x in row)

    cl = CustomLoss(scalar_fn=scalar_fn, fd_eps=1e-5, name="quad_target")
    loss_val, grads = cl.value_and_grad([[-0.5, -1.5], [-2.0]])
    assert loss_val == pytest.approx(0.5 * (0.25 + 0.25 + 1.0), rel=1e-6)
    assert grads[0][0] == pytest.approx(0.5, abs=1e-5)
    assert grads[0][1] == pytest.approx(-0.5, abs=1e-5)
    assert grads[1][0] == pytest.approx(-1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 4. Engine Invariants: Atomic Rollback & Zero-Copy Adapter Switching
# ---------------------------------------------------------------------------


def test_mock_engine_atomic_oom_rollback_and_adapter_switching(tmp_path: Path) -> None:
    cfg = CreateSessionRequest(
        model="mock-tiny",
        backend="mock",
        lora_rank=4,
        lora_alpha=8.0,
        learning_rate=0.05,
        vocab_size=16,
        seed=7,
    )
    sess = MockTrainerSession("s-engine", cfg, work_dir=tmp_path)
    d1 = Datum(tokens=[1, 2, 3, 4, 5])
    d2 = Datum(tokens=[5, 4, 3, 2, 1])

    # Step 0: current == base == initial (LoRA B starts at 0).
    lp_cur_0 = decode_tensor_1d(sess.forward(ForwardRequest(data=[d1], weights="current"))["logprobs"][0])
    lp_base_0 = decode_tensor_1d(sess.forward(ForwardRequest(data=[d1], weights="base"))["logprobs"][0])
    lp_init_0 = decode_tensor_1d(sess.forward(ForwardRequest(data=[d1], weights="initial"))["logprobs"][0])
    assert lp_cur_0 == pytest.approx(lp_base_0, abs=1e-6)
    assert lp_cur_0 == pytest.approx(lp_init_0, abs=1e-6)

    # First forward_backward accumulates real non-zero gradients.
    fb1 = sess.forward_backward(ForwardBackwardRequest(seq=1, data=[d1], loss="cross_entropy"))
    assert fb1["pending_grad_norm"] > 0.0
    grad_a_before = [row[:] for row in sess._grad_a]
    grad_b_before = [row[:] for row in sess._grad_b]

    # Second forward_backward fails with OOM on micro-batch 1 (after micro-batch 0 ran!).
    # Pending gradients MUST roll back atomically to grad_a_before / grad_b_before!
    with pytest.raises(ActuatorRefusal) as exc_info:
        sess.forward_backward(
            ForwardBackwardRequest(
                seq=2,
                data=[d1, d2],
                loss="cross_entropy",
                micro_batch_size=1,
                loss_config={"_inject_oom_at_microbatch": 1},
            )
        )
    assert exc_info.value.code == "out_of_memory"
    assert sess._grad_a == grad_a_before
    assert sess._grad_b == grad_b_before
    assert sess.pending_micro_batches == 1

    # Session remains valid after rolled-back forward_backward; optim_step succeeds.
    opt1 = sess.optim_step(OptimStepRequest(seq=2))
    assert opt1["step"] == 1

    # Take snapshot at seq=3 (step=1).
    snap = sess.snapshot(SnapshotRequest(seq=3, name="after-step-1"))
    assert snap["snapshot_selector"] == "snapshot:3"
    lp_step1 = decode_tensor_1d(sess.forward(ForwardRequest(data=[d1], weights="current"))["logprobs"][0])
    assert lp_step1 != pytest.approx(lp_base_0, abs=1e-5)

    # Train one more step so current diverges from snapshot:3.
    sess.forward_backward(ForwardBackwardRequest(seq=4, data=[d1], loss="cross_entropy"))
    sess.optim_step(OptimStepRequest(seq=5))
    lp_step2 = decode_tensor_1d(sess.forward(ForwardRequest(data=[d1], weights="current"))["logprobs"][0])
    lp_snap3 = decode_tensor_1d(sess.forward(ForwardRequest(data=[d1], weights="snapshot:3"))["logprobs"][0])
    lp_base_now = decode_tensor_1d(sess.forward(ForwardRequest(data=[d1], weights="base"))["logprobs"][0])
    lp_init_now = decode_tensor_1d(sess.forward(ForwardRequest(data=[d1], weights="initial"))["logprobs"][0])

    assert lp_step2 != pytest.approx(lp_step1, abs=1e-5)
    assert lp_snap3 == pytest.approx(lp_step1, abs=1e-6)
    assert lp_base_now == pytest.approx(lp_base_0, abs=1e-6)
    assert lp_init_now == pytest.approx(lp_init_0, abs=1e-6)
    sess.close()


# ---------------------------------------------------------------------------
# 5. AF_UNIX Socketpair Framing & Isolated Subprocess Worker (vllm_ipc.py)
# ---------------------------------------------------------------------------


def test_af_unix_socketpair_framing_and_bounds() -> None:
    s1, s2 = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        payload = {"op": "ping", "tokens": [1, 2, 3], "mode": ALLOWED_LOGPROBS_MODE}
        sent_len = send_frame(s1, payload)
        assert sent_len > 0
        got = recv_frame(s2, timeout_s=2.0)
        assert got == payload

        # Oversized outgoing frame rejected.
        with pytest.raises(IPCError):
            send_frame(s1, {"data": "x" * 2048}, max_bytes=128)

        # Malicious oversized length header rejected BEFORE payload allocation.
        s1.sendall(struct.pack("!I", MAX_IPC_FRAME_BYTES + 1))
        with pytest.raises(IPCError, match="exceeds limit"):
            recv_frame(s2, timeout_s=2.0)
    finally:
        s1.close()
        s2.close()


def test_isolated_subprocess_worker_lora_hotswap_and_coalescing(tmp_path: Path) -> None:
    cfg = VllmWorkerConfig(
        model="mock-ipc-model",
        worker_mode="mock",
        vocab_size=24,
        coalesce_window_ms=30.0,
        max_coalesced_batch=8,
    )
    with VllmWorkerClient(cfg, startup_timeout_s=15.0, request_timeout_s=15.0) as worker:
        h = worker.health()
        assert h["ok"] is True
        assert h["ready"] is True
        assert h["pid"] != 0

        # Base sample before LoRA load must use weights="base"; unloaded non-base raises KeyError.
        base_out = worker.sample(
            [[1, 2, 3]], weights="base", max_tokens=4, temperature=0.0, seed=11
        )
        assert len(base_out) == 1
        assert base_out[0]["weights_version"] == "base"
        with pytest.raises(KeyError):
            worker.sample([[1, 2, 3]], weights="snapshot:999", max_tokens=4, temperature=0.0)

        # Hot-swap LoRA adapter A then adapter B.
        lora_a = tmp_path / "lora_a"
        lora_a.mkdir()
        (lora_a / "adapter.json").write_text('{"version": "alpha"}', encoding="utf-8")
        res_a = worker.load_lora("current", lora_a)
        assert res_a["lora_int_id"] == 1
        out_a = worker.sample([[1, 2, 3]], weights="current", max_tokens=4, temperature=0.0, seed=11)
        assert out_a[0]["weights_version"] == "current#lora_id=1"

        lora_b = tmp_path / "lora_b"
        lora_b.mkdir()
        (lora_b / "adapter.json").write_text('{"version": "beta-different"}', encoding="utf-8")
        res_b = worker.load_lora("current", lora_b)
        assert res_b["lora_int_id"] == 2
        out_b = worker.sample([[1, 2, 3]], weights="current", max_tokens=4, temperature=0.0, seed=11)
        assert out_b[0]["weights_version"] == "current#lora_id=2"
        assert out_b[0]["token_ids"] != out_a[0]["token_ids"]

        # Concurrent sample calls coalesce into fewer IPC batches.
        stats_before = worker.coalescing_stats
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    worker.sample,
                    [[i + 1, i + 2]],
                    weights="current",
                    max_tokens=3,
                    temperature=0.0,
                    seed=99,
                )
                for i in range(4)
            ]
            results = [f.result(timeout=10.0) for f in futs]
        assert all(len(r) == 1 and len(r[0]["token_ids"]) == 3 for r in results)
        stats_after = worker.coalescing_stats
        served_delta = stats_after["requests_served"] - stats_before["requests_served"]
        batches_delta = stats_after["batches_sent"] - stats_before["batches_sent"]
        assert served_delta == 4
        assert batches_delta < served_delta


# ---------------------------------------------------------------------------
# 6. Live Local HTTP Server + TrainerApiClient E2E Tests
# ---------------------------------------------------------------------------


def test_server_bind_auth_and_body_size_guards() -> None:
    assert is_strict_loopback_host("127.0.0.1") is True
    assert is_strict_loopback_host("localhost") is True
    assert is_strict_loopback_host("::1") is True
    assert is_strict_loopback_host("0.0.0.0") is False
    assert is_strict_loopback_host("203.0.113.50") is False

    # Refuse 0.0.0.0 without explicit token.
    with pytest.raises(ActuatorRefusal, match="non-loopback"):
        TrainerApiServer(host="0.0.0.0", port=0, api_token=None, default_backend="mock")

    # Non-loopback allowed when explicit token is configured.
    srv_lan = TrainerApiServer(
        host="0.0.0.0", port=0, api_token="secret-token-xyz", default_backend="mock"
    )
    assert srv_lan.auth_required is True

    # Live loopback server with bearer token + tight max_body_bytes.
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        api_token="top-secret-token",
        default_backend="mock",
        max_body_bytes=2048,
    ) as server:
        # Healthz stays open.
        unauth_client = TrainerApiClient(server.base_url)
        assert unauth_client.health()["status"] == "ok"

        # Missing token -> 401.
        with pytest.raises(TrainerApiError) as e401:
            unauth_client.list_sessions()
        assert e401.value.status_code == 401

        # Wrong token -> 401.
        wrong_client = TrainerApiClient(server.base_url, api_token="wrong-token")
        with pytest.raises(TrainerApiError) as e401_bad:
            wrong_client.list_sessions()
        assert e401_bad.value.status_code == 401

        # Valid token succeeds.
        good_client = TrainerApiClient(server.base_url, api_token="top-secret-token")
        assert good_client.list_sessions() == []

        # Oversized body -> 413 Payload Too Large.
        oversized = json.dumps({"model": "m", "pad": "a" * 4096}).encode("utf-8")
        req = urllib.request.Request(
            f"{server.base_url}/v1/sessions",
            data=oversized,
            headers={
                "Authorization": "Bearer top-secret-token",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as e413:
            urllib.request.urlopen(req, timeout=5.0)
        assert e413.value.code == 413


def test_live_http_e2e_train_idempotency_sample_custom_loss_export(tmp_path: Path) -> None:
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        api_token="e2e-token",
        default_backend="mock",
        work_dir=tmp_path / "server_work",
    ) as server:
        with TrainerApiClient(server.base_url, api_token="e2e-token") as client:
            with client.create_session(
                "mock-lm-small",
                backend="mock",
                lora_rank=4,
                lora_alpha=8.0,
                learning_rate=0.05,
                vocab_size=16,
                seed=13,
            ) as trainer:
                datum_a = Datum(tokens=[1, 2, 3, 4, 5, 6])
                datum_b = Datum(tokens=[6, 5, 4, 3, 2, 1])

                # 1. Baseline forward loss.
                fwd0 = trainer.forward([datum_a], loss="cross_entropy", weights="current")
                loss0 = fwd0["loss"]
                assert math.isfinite(loss0) and loss0 > 0.0

                # 2. forward_backward (seq=1) + exact idempotent replay + 409 conflict checks.
                fb1 = trainer.forward_backward([datum_a], loss="cross_entropy", seq=1)
                assert fb1["seq"] == 1
                assert fb1["pending_micro_batches"] == 1
                trainer._commit_seq(1)

                # Idempotent replay on identical (seq=1, body) must return cached response
                # without incrementing pending_micro_batches!
                fb1_replay = trainer.forward_backward([datum_a], loss="cross_entropy", seq=1)
                assert fb1_replay.get("_idempotent_replay") is True
                assert fb1_replay["pending_micro_batches"] == 1
                assert fb1_replay["loss"] == pytest.approx(fb1["loss"])

                # Same seq=1 with DIFFERENT body -> 409 Conflict!
                with pytest.raises(TrainerApiError) as e_conflict:
                    trainer.forward_backward([datum_b], loss="cross_entropy", seq=1)
                assert e_conflict.value.status_code == 409
                assert e_conflict.value.error_code == "seq_conflict"

                # Out-of-order seq=5 (expecting seq=2) -> 409 Conflict!
                with pytest.raises(TrainerApiError) as e_gap:
                    trainer.optim_step(seq=5)
                assert e_gap.value.status_code == 409
                assert e_gap.value.error_code == "seq_conflict"

                # 3. Real training loop drops cross_entropy loss monotonically.
                opt1 = trainer.optim_step()  # seq=2
                assert opt1["step"] == 1
                for _ in range(4):
                    trainer.forward_backward([datum_a], loss="cross_entropy")
                    trainer.optim_step()
                fwd_after = trainer.forward([datum_a], loss="cross_entropy", weights="current")
                assert fwd_after["loss"] < loss0

                # 4. Snapshot + Sample lane (multi-turn continue_from contract).
                snap = trainer.snapshot(name="post-sft")
                snap_sel = snap["snapshot_selector"]
                samp1 = trainer.sample(
                    prompts=[[1, 2, 3]],
                    weights=snap_sel,
                    max_tokens=4,
                    temperature=0.0,
                    seed=7,
                )
                comp1 = samp1["completions"][0]
                assert len(comp1["token_ids"]) == 4
                assert comp1["full_token_ids"] == [1, 2, 3] + comp1["token_ids"]
                assert comp1["full_prefix_sha256"] == hash_token_ids(comp1["full_token_ids"])
                lps1 = decode_tensor_1d(comp1["logprobs"], expected_len=4)
                assert all(lp <= 0.0 for lp in lps1)

                # Multi-turn continuation preserves exact prior token IDs.
                cont = TurnContinuation(
                    prior_token_ids=comp1["full_token_ids"],
                    append_token_ids=[14, 15],
                    prefix_sha256=comp1["full_prefix_sha256"],
                )
                samp2 = trainer.sample(
                    continue_from=[cont],
                    weights=snap_sel,
                    max_tokens=3,
                    temperature=0.0,
                    seed=7,
                )
                comp2 = samp2["completions"][0]
                assert comp2["prompt_token_ids"] == comp1["full_token_ids"] + [14, 15]
                assert len(comp2["token_ids"]) == 3

                # 5. Client-side CustomLoss step (dL/dlogp computed locally -> loss='linear').
                def custom_quad_loss(
                    lps: list[list[float]], _data: object
                ) -> tuple[float, list[list[float]]]:
                    target = -0.25
                    val = 0.5 * sum((x - target) ** 2 for row in lps for x in row)
                    grads = [[x - target for x in row] for row in lps]
                    return val, grads

                c_res1 = trainer.custom_loss_step([datum_a], custom_quad_loss)
                assert c_res1["loss_name"] == "linear"
                assert c_res1["client_grad_logprobs_l2_norm"] > 0.0
                trainer.optim_step()
                c_res2 = trainer.custom_loss_step([datum_a], custom_quad_loss)
                trainer.optim_step()
                assert c_res2["custom_loss"] < c_res1["custom_loss"]

                # 6. save_state and export (adapter + merged) strictly confined inside work_dir.
                saved = trainer.save_state("saved_state", include_optimizer=True)
                assert Path(saved["state_file"]).is_file()
                assert Path(saved["path"]).resolve().is_relative_to((tmp_path / "server_work").resolve())

                exp_a = trainer.export("export_adapter", format="adapter")
                adapter_dir = Path(exp_a["path"])
                assert (adapter_dir / "adapter_config.json").is_file()
                assert (adapter_dir / "adapter_weights.json").is_file()
                assert adapter_dir.resolve().is_relative_to((tmp_path / "server_work").resolve())
                assert len(exp_a["sha256"]) == 64

                exp_m = trainer.export("export_merged", format="merged")
                merged_dir = Path(exp_m["path"])
                assert (merged_dir / "merged_model.json").is_file()
                assert merged_dir.resolve().is_relative_to((tmp_path / "server_work").resolve())
                assert len(exp_m["sha256"]) == 64

            # Session context manager closed it cleanly.
            assert client.list_sessions() == []


def test_live_http_spend_ledger_budget_cap_always_allows_commit_save_export_close(
    tmp_path: Path,
) -> None:
    """When SpendLedger max_cost_usd is reached, compute calls return 402 while optim_step,
    save_state, export, snapshot, and close MUST still succeed."""
    # gpu_hourly_usd = 3600.0 -> $1.00/sec; estimated_call_gpu_seconds = 1.0 -> $1.00/call.
    # max_cost_usd = 1.25 allows 1 compute call ($1.00), then blocks the 2nd ($2.00 > $1.25).
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        default_max_cost_usd=1.25,
        default_gpu_hourly_usd=3600.0,
        estimated_call_gpu_seconds=1.0,
        work_dir=tmp_path / "budget_work",
    ) as server:
        with TrainerApiClient(server.base_url, api_token=server.api_token) as client:
            trainer = client.create_session("mock-budget", backend="mock", vocab_size=16)
            datum = Datum(tokens=[1, 2, 3, 4])

            # Call 1 succeeds and consumes ~$1.00.
            fb1 = trainer.forward_backward([datum], loss="cross_entropy")
            assert fb1["spend"]["gpu_usd"] >= 0.99

            # Call 2 exceeds $1.25 cap -> HTTP 402 Payment Required!
            with pytest.raises(TrainerApiError) as e_fb2:
                trainer.forward_backward([datum], loss="cross_entropy")
            assert e_fb2.value.status_code == 402
            assert e_fb2.value.error_code == "spend_limit_exceeded"

            # Sample lane is also blocked with HTTP 402!
            with pytest.raises(TrainerApiError) as e_samp:
                trainer.sample(prompts=[[1, 2]], max_tokens=2)
            assert e_samp.value.status_code == 402
            assert e_samp.value.error_code == "spend_limit_exceeded"

            # CRITICAL INVARIANT: optim_step, snapshot, save_state, export, and close ALL SUCCEED!
            opt = trainer.optim_step()
            assert opt["step"] == 1
            snap = trainer.snapshot(name="budget-final")
            assert snap["snapshot_selector"].startswith("snapshot:")
            saved = trainer.save_state("budget_state")
            assert Path(saved["state_file"]).is_file()
            exp = trainer.export("budget_export", format="adapter")
            assert (Path(exp["path"]) / "adapter_config.json").is_file()
            assert exp["format"] == "adapter"
            closed = trainer.close()
            assert closed["closed"] is True


def test_graceful_drain_and_cli_subparser_registration() -> None:
    # Graceful drain test.
    srv = TrainerApiServer(host="127.0.0.1", port=0, default_backend="mock")
    srv.start_in_thread()
    try:
        client = TrainerApiClient(srv.base_url, api_token=srv.api_token)
        h = client.create_session("mock-drain", backend="mock")
        assert len(client.list_sessions()) == 1
        srv.drain(timeout_s=2.0)
        assert srv.is_draining is True
        assert client.health()["draining"] is True
        assert client.list_sessions() == []
        # New session creation refused with 503 while draining.
        with pytest.raises(TrainerApiError) as e503:
            client.create_session("mock-drain-2", backend="mock")
        assert e503.value.status_code == 503
        _ = h
    finally:
        srv.stop()

    # CLI subparser registration & non-loopback refusal.
    root = argparse.ArgumentParser(prog="actuator")
    subs = root.add_subparsers(dest="cmd")
    add_trainer_api_subparser(subs)
    parsed = root.parse_args(
        ["trainer-api", "serve", "--host", "0.0.0.0", "--port", "8799", "--backend", "mock"]
    )
    assert parsed.trainer_api_action == "serve"
    assert parsed.host == "0.0.0.0"
    assert parsed.port == 8799
    with pytest.raises(ActuatorRefusal, match="non-loopback"):
        run_trainer_api_cli(parsed)


def test_live_http_all_13_losses_and_vllm_ipc_session_integration(tmp_path: Path) -> None:
    """Verify every one of the 13 losses over live HTTP and vLLM IPC hot-swap via snapshot."""
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        work_dir=tmp_path / "all13_work",
    ) as server:
        with TrainerApiClient(server.base_url, api_token=server.api_token) as client:
            with client.create_session(
                "mock-all13",
                backend="mock",
                vocab_size=16,
                vllm_enabled=True,
                vllm_config={"worker_mode": "mock", "coalesce_window_ms": 5.0},
            ) as trainer:
                assert trainer.status()["vllm_attached"] is True
                d_chosen = Datum(
                    tokens=[1, 2, 3, 4, 5],
                    weights=encode_tensor([1.0, 1.0, 1.0, 1.0], dtype="float32"),
                    advantages=encode_tensor([0.6, -0.3, 0.9, 0.2], dtype="float32"),
                    sampling_logprobs=encode_tensor([-2.5, -2.6, -2.4, -2.7], dtype="float32"),
                    ref_logprobs=encode_tensor([-2.4, -2.5, -2.5, -2.6], dtype="float32"),
                    linear_coeffs=encode_tensor([-0.2, 0.1, -0.3, 0.25], dtype="float32"),
                    pair_role="chosen",
                    pair_id="p-all13",
                )
                d_rejected = Datum(
                    tokens=[5, 4, 3, 2, 1],
                    weights=encode_tensor([1.0, 1.0, 1.0, 1.0], dtype="float32"),
                    advantages=encode_tensor([-0.5, 0.2, -0.7, -0.1], dtype="float32"),
                    sampling_logprobs=encode_tensor([-2.7, -2.8, -2.6, -2.9], dtype="float32"),
                    ref_logprobs=encode_tensor([-2.6, -2.7, -2.5, -2.8], dtype="float32"),
                    linear_coeffs=encode_tensor([0.1, -0.2, 0.15, -0.1], dtype="float32"),
                    pair_role="rejected",
                    pair_id="p-all13",
                )
                for loss_name in ALL_LOSS_NAMES:
                    fb = trainer.forward_backward([d_chosen, d_rejected], loss=loss_name)
                    assert fb["loss_name"] == loss_name
                    assert math.isfinite(fb["loss"])
                opt = trainer.optim_step()
                assert opt["step"] == 1
                snap = trainer.snapshot(name="sync-vllm", sync_sampler=True)
                assert snap["sampler_synced"] is True
                samp = trainer.sample(
                    prompts=[[1, 2, 3]],
                    weights=snap["snapshot_selector"],
                    max_tokens=4,
                    temperature=0.0,
                    seed=5,
                )
                comp = samp["completions"][0]
                assert comp["weights_version"].startswith(f"{snap['snapshot_selector']}#lora_id=")
                assert comp["weights_version"].endswith("@step=1")
                assert len(comp["token_ids"]) == 4


# ---------------------------------------------------------------------------
# 7. Trainer API Security, Sync, Micro-Batch & Reliability Regression Tests
# ---------------------------------------------------------------------------


def test_p1_4_vllm_step_sync_and_404_unknown_snapshot_parity(tmp_path: Path) -> None:
    """vLLM sampler auto-syncs current step (or returns 409 when auto_sync=False),
    reports real weight step in weights_version, and returns HTTP 404 for unknown snapshots
    identically on both vLLM and non-vLLM sessions."""
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        work_dir=tmp_path / "p1_4_work",
    ) as server:
        with TrainerApiClient(server.base_url, api_token=server.api_token) as client:
            # 1) Non-vLLM session: unknown snapshot -> 404.
            with client.create_session("mock-novllm", backend="mock", vocab_size=16) as s_novllm:
                with pytest.raises(TrainerApiError) as e_novllm:
                    s_novllm.sample(prompts=[[1, 2, 3]], weights="snapshot:999", max_tokens=2)
                assert e_novllm.value.status_code == 404

            # 2) vLLM session with auto_sync=True (default):
            #    - unknown snapshot -> 404 (never silently falls back to base with 200!)
            #    - sample(weights="current") after optim_step auto-syncs new step & reports @step=1
            with client.create_session(
                "mock-vllm-auto",
                backend="mock",
                vocab_size=16,
                vllm_enabled=True,
                vllm_config={"worker_mode": "mock", "coalesce_window_ms": 2.0},
            ) as s_vllm:
                with pytest.raises(TrainerApiError) as e_vllm:
                    s_vllm.sample(prompts=[[1, 2, 3]], weights="snapshot:999", max_tokens=2)
                assert e_vllm.value.status_code == 404

                samp0 = s_vllm.sample(
                    prompts=[[1, 2, 3]], weights="current", max_tokens=4, temperature=0.0, seed=7
                )
                ver0 = samp0["completions"][0]["weights_version"]
                assert ver0.startswith("current#lora_id=") and ver0.endswith("@step=0")
                assert s_vllm.status()["sampler_synced_step"] == 0

                # Train 1 step so trainer advances to step=1 while sampler is at step=0.
                s_vllm.forward_backward([Datum(tokens=[1, 2, 3, 4, 5])], loss="cross_entropy")
                s_vllm.optim_step()
                assert s_vllm.status()["step"] == 1
                assert s_vllm.status()["sampler_synced_step"] == 0

                # Sampling current auto-syncs to step=1 and reports real @step=1!
                samp1 = s_vllm.sample(
                    prompts=[[1, 2, 3]], weights="current", max_tokens=4, temperature=0.0, seed=7
                )
                ver1 = samp1["completions"][0]["weights_version"]
                assert ver1.startswith("current#lora_id=") and ver1.endswith("@step=1")
                assert ver1 != ver0
                assert s_vllm.status()["sampler_synced_step"] == 1

            # 3) vLLM session with auto_sync=False -> 409 Conflict when sampler is behind current step.
            with client.create_session(
                "mock-vllm-strict",
                backend="mock",
                vocab_size=16,
                vllm_enabled=True,
                vllm_config={"worker_mode": "mock", "coalesce_window_ms": 2.0, "auto_sync": False},
            ) as s_strict:
                with pytest.raises(TrainerApiError) as e_behind:
                    s_strict.sample(prompts=[[1, 2, 3]], weights="current", max_tokens=2)
                assert e_behind.value.status_code == 409
                assert e_behind.value.payload.get("facts", {}).get("error_detail") == (
                    "sampler_behind_current_step"
                )
                # Explicit snapshot(sync_sampler=True) brings sampler in sync; sample now succeeds.
                s_strict.snapshot(sync_sampler=True)
                ok_samp = s_strict.sample(prompts=[[1, 2, 3]], weights="current", max_tokens=2)
                assert ok_samp["completions"][0]["weights_version"].endswith("@step=0")


def test_p1_5_security_csrf_host_origin_content_type_default_auth_paths_and_vllm_allowlist(
    tmp_path: Path,
) -> None:
    """Default loopback bearer auth, Host/Origin CSRF rejection (403), Content-Type 415,
    save_state/export path confinement (403), and vLLM extra_engine_kwargs allowlist."""
    from actuator.trainer_api import validate_vllm_extra_engine_kwargs

    # 1) vLLM extra_engine_kwargs allowlist: trust_remote_code and unknown kwargs -> ValueError.
    with pytest.raises(ValueError, match="trust_remote_code"):
        validate_vllm_extra_engine_kwargs({"trust_remote_code": True})
    with pytest.raises(ValueError, match="Disallowed"):
        validate_vllm_extra_engine_kwargs({"tokenizer_mode": "auto"})
    with pytest.raises(ValueError, match="trust_remote_code"):
        VllmWorkerConfig(
            model="mock-m",
            worker_mode="mock",
            extra_engine_kwargs={"trust_remote_code": True},
        )
    safe = validate_vllm_extra_engine_kwargs(
        {
            "gpu_memory_utilization": 0.5,
            "max_model_len": 2048,
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "enable_prefix_caching": True,
            "max_lora_rank": 32,
            "max_loras": 4,
            "enforce_eager": True,
            "swap_space": 4,
        }
    )
    assert safe["dtype"] == "bfloat16" and safe["enforce_eager"] is True

    # 2) Default loopback server issues a random bearer token automatically.
    work_root = tmp_path / "sec_work"
    outside_dir = tmp_path / "outside_escape"
    outside_dir.mkdir()
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        work_dir=work_root,
    ) as server:
        assert server.auth_required is True
        assert server.token_autogenerated is True
        assert server.api_token is not None and len(server.api_token) >= 32

        # Unauthenticated loopback call -> 401.
        with pytest.raises(TrainerApiError) as e401:
            TrainerApiClient(server.base_url).list_sessions()
        assert e401.value.status_code == 401

        # Foreign Origin -> 403.
        for bad_origin in ("https://evil.com", "http://127.0.0.1:9999", "null"):
            req = urllib.request.Request(
                f"{server.base_url}/v1/sessions",
                headers={
                    "Authorization": f"Bearer {server.api_token}",
                    "Origin": bad_origin,
                },
                method="GET",
            )
            with pytest.raises(urllib.error.HTTPError) as e_orig:
                urllib.request.urlopen(req, timeout=5.0)
            assert e_orig.value.code == 403

        # Exact same-origin loopback Origin -> allowed (200).
        same_origin_req = urllib.request.Request(
            f"{server.base_url}/v1/sessions",
            headers={
                "Authorization": f"Bearer {server.api_token}",
                "Origin": f"http://127.0.0.1:{server.port}",
            },
            method="GET",
        )
        with urllib.request.urlopen(same_origin_req, timeout=5.0) as resp:
            assert resp.status == 200

        # Foreign Host header -> 403 (use raw HTTP socket so urllib doesn't overwrite Host).
        with socket.create_connection(("127.0.0.1", server.port), timeout=5.0) as raw_sock:
            raw_http = (
                f"GET /v1/sessions HTTP/1.1\r\n"
                f"Host: evil.attacker.example:{server.port}\r\n"
                f"Authorization: Bearer {server.api_token}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            raw_sock.sendall(raw_http)
            raw_resp = raw_sock.recv(4096).decode("utf-8", errors="replace")
            assert raw_resp.startswith("HTTP/1.1 403")

        # Non-JSON Content-Type on POST -> 415 Unsupported Media Type.
        for bad_ct in ("text/plain", "application/x-www-form-urlencoded", None):
            hdrs = {"Authorization": f"Bearer {server.api_token}"}
            if bad_ct is not None:
                hdrs["Content-Type"] = bad_ct
            req = urllib.request.Request(
                f"{server.base_url}/v1/sessions",
                data=b'{"model":"m","backend":"mock"}',
                headers=hdrs,
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as e415:
                urllib.request.urlopen(req, timeout=5.0)
            assert e415.value.code == 415

        # HTTP session creation with trust_remote_code -> 400.
        with TrainerApiClient(server.base_url, api_token=server.api_token) as client:
            with pytest.raises(TrainerApiError) as e_trc:
                client.create_session(
                    "mock-trc",
                    backend="mock",
                    vllm_enabled=True,
                    vllm_config={
                        "worker_mode": "mock",
                        "extra_engine_kwargs": {"trust_remote_code": True},
                    },
                )
            assert e_trc.value.status_code == 400

            # Path confinement on save_state & export: reject '..', absolute escape, '~', and symlinks!
            with client.create_session("mock-confine", backend="mock", vocab_size=16) as trainer:
                sess_dir = work_root / trainer.session_id
                symlink_escape = sess_dir / "escape_link"
                symlink_escape.symlink_to(outside_dir)

                for bad_path in (
                    "../escaped",
                    str(outside_dir / "abs_escape"),
                    "~/home_escape",
                    "escape_link/sub",
                ):
                    with pytest.raises(TrainerApiError) as e_save:
                        trainer.save_state(bad_path)
                    assert e_save.value.status_code == 403

                    with pytest.raises(TrainerApiError) as e_exp:
                        trainer.export(bad_path, format="adapter")
                    assert e_exp.value.status_code == 403

                assert list(outside_dir.iterdir()) == []

    # Explicit opt-out allow_unauthenticated_loopback=True works on loopback.
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        allow_unauthenticated_loopback=True,
        default_backend="mock",
    ) as open_srv:
        assert open_srv.auth_required is False
        assert open_srv.api_token is None
        assert TrainerApiClient(open_srv.base_url).list_sessions() == []


def test_p2_7_microbatch_exact_gradient_invariance_linear_and_unequal_ce(tmp_path: Path) -> None:
    """micro_batch_size=1 vs micro_batch_size=4 produces mathematically IDENTICAL loss
    and gradients for BOTH unequal-length cross_entropy AND linear/CustomLoss."""
    cfg = CreateSessionRequest(
        model="mock-mb",
        backend="mock",
        lora_rank=4,
        lora_alpha=8.0,
        learning_rate=0.05,
        vocab_size=16,
        seed=123,
    )

    # Unequal sequence lengths (scored lengths: 2, 4, 8, 12).
    unequal_data = [
        Datum(tokens=[1, 2, 3]),
        Datum(tokens=[4, 5, 6, 7, 8]),
        Datum(tokens=[1, 3, 5, 7, 9, 11, 13, 15, 2]),
        Datum(tokens=[2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11]),
    ]

    # 1) cross_entropy: mb=1 vs mb=4
    s_full = MockTrainerSession("ce-full", cfg, work_dir=tmp_path / "ce_full")
    s_mb1 = MockTrainerSession("ce-mb1", cfg, work_dir=tmp_path / "ce_mb1")
    res_full = s_full.forward_backward(
        ForwardBackwardRequest(seq=1, data=unequal_data, loss="cross_entropy", micro_batch_size=4)
    )
    res_mb1 = s_mb1.forward_backward(
        ForwardBackwardRequest(seq=1, data=unequal_data, loss="cross_entropy", micro_batch_size=1)
    )
    assert res_mb1["loss"] == pytest.approx(res_full["loss"], rel=1e-6, abs=1e-6)
    assert res_mb1["metrics"]["perplexity"] == pytest.approx(
        res_full["metrics"]["perplexity"], rel=1e-6, abs=1e-6
    )
    assert res_mb1["pending_grad_norm"] == pytest.approx(
        res_full["pending_grad_norm"], rel=1e-6, abs=1e-6
    )
    for row_a1, row_af in zip(s_mb1._grad_a, s_full._grad_a):
        assert row_a1 == pytest.approx(row_af, rel=1e-6, abs=1e-6)
    for row_b1, row_bf in zip(s_mb1._grad_b, s_full._grad_b):
        assert row_b1 == pytest.approx(row_bf, rel=1e-6, abs=1e-6)
    s_full.close()
    s_mb1.close()

    # 2) linear / CustomLoss: mb=1 vs mb=4 (NO 1/4 shrinkage!)
    linear_data = [
        Datum(
            tokens=d.tokens,
            linear_coeffs=encode_tensor(
                [(0.15 * ((i + j) % 5 - 2)) for j in range(d.scored_len)], dtype="float32"
            ),
        )
        for i, d in enumerate(unequal_data)
    ]
    sl_full = MockTrainerSession("lin-full", cfg, work_dir=tmp_path / "lin_full")
    sl_mb1 = MockTrainerSession("lin-mb1", cfg, work_dir=tmp_path / "lin_mb1")
    rl_full = sl_full.forward_backward(
        ForwardBackwardRequest(seq=1, data=linear_data, loss="linear", micro_batch_size=4)
    )
    rl_mb1 = sl_mb1.forward_backward(
        ForwardBackwardRequest(seq=1, data=linear_data, loss="linear", micro_batch_size=1)
    )
    assert rl_mb1["loss"] == pytest.approx(rl_full["loss"], rel=1e-6, abs=1e-6)
    assert rl_mb1["pending_grad_norm"] == pytest.approx(
        rl_full["pending_grad_norm"], rel=1e-6, abs=1e-6
    )
    for row_a1, row_af in zip(sl_mb1._grad_a, sl_full._grad_a):
        assert row_a1 == pytest.approx(row_af, rel=1e-6, abs=1e-6)
    for row_b1, row_bf in zip(sl_mb1._grad_b, sl_full._grad_b):
        assert row_b1 == pytest.approx(row_bf, rel=1e-6, abs=1e-6)
    sl_full.close()
    sl_mb1.close()

    # 3) Client-side CustomLoss over live HTTP: custom_loss_step(mb=1) vs custom_loss_step(mb=4)
    def _custom_quad(lps: list[list[float]], _ctx: object) -> tuple[float, list[list[float]]]:
        val = 0.5 * sum((x + 0.5) ** 2 for row in lps for x in row)
        grads = [[x + 0.5 for x in row] for row in lps]
        return val, grads

    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        work_dir=tmp_path / "custom_mb_work",
    ) as server:
        with TrainerApiClient(server.base_url, api_token=server.api_token) as client:
            with (
                client.create_session("mock-cl-4", backend="mock", vocab_size=16, seed=77) as h4,
                client.create_session("mock-cl-1", backend="mock", vocab_size=16, seed=77) as h1,
            ):
                r4 = h4.custom_loss_step(unequal_data, _custom_quad, micro_batch_size=4)
                r1 = h1.custom_loss_step(unequal_data, _custom_quad, micro_batch_size=1)
                assert r1["custom_loss"] == pytest.approx(r4["custom_loss"], rel=1e-6, abs=1e-6)
                assert r1["loss"] == pytest.approx(r4["loss"], rel=1e-6, abs=1e-6)
                assert r1["pending_grad_norm"] == pytest.approx(
                    r4["pending_grad_norm"], rel=1e-6, abs=1e-6
                )


def test_p2_8_non_blocking_healthz_and_status_during_slow_training(tmp_path: Path) -> None:
    """/healthz, GET /v1/sessions, and GET /v1/sessions/{id} stay fast and lock-free
    while a slow forward_backward holds the session's train lock."""
    import threading
    import time

    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        work_dir=tmp_path / "p2_8_work",
    ) as server:
        with TrainerApiClient(server.base_url, api_token=server.api_token) as client:
            with client.create_session("mock-slow", backend="mock", vocab_size=16) as trainer:
                slot = server._get_slot(trainer.session_id)
                entered = threading.Event()
                release = threading.Event()
                orig_fb = slot.session.forward_backward

                def _slow_fb(req: ForwardBackwardRequest) -> dict:
                    with slot.session._state_lock:
                        entered.set()
                        release.wait(timeout=3.0)
                    return orig_fb(req)

                slot.session.forward_backward = _slow_fb  # type: ignore[method-assign]

                fb_holder: dict = {}

                def _run_slow() -> None:
                    fb_holder["res"] = trainer.forward_backward(
                        [Datum(tokens=[1, 2, 3, 4])], loss="cross_entropy"
                    )

                worker = threading.Thread(target=_run_slow, daemon=True)
                worker.start()
                assert entered.wait(timeout=3.0)

                try:
                    t0 = time.monotonic()
                    h = client.health()
                    sessions = client.list_sessions()
                    st = client.get_session(trainer.session_id)
                    elapsed = time.monotonic() - t0
                    assert h["status"] == "ok"
                    assert len(sessions) == 1
                    assert st["session_id"] == trainer.session_id
                    # Must complete far faster than the 3.0s training block!
                    assert elapsed < 0.5
                finally:
                    release.set()
                    worker.join(timeout=5.0)
                assert fb_holder["res"]["seq"] == 1


def test_p2_9_dead_vllm_worker_503_timeout_kill_no_orphan_and_missing_logprob(
    tmp_path: Path,
) -> None:
    """Dead vLLM worker returns HTTP 503 (never silent in-process fallback); IPC timeout
    kills the subprocess immediately; model load failure never leaks a vLLM worker; missing
    vLLM logprob raises IPCError (never silent 0.0)."""
    import types
    from unittest.mock import patch

    from actuator.trainer_api.engine import LoraTrainerSession
    from actuator.trainer_api.vllm_ipc import _RealVllmSamplerBackend

    # 1) Dead vLLM worker -> HTTP 503 (no silent fallback!).
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        work_dir=tmp_path / "p2_9_work",
    ) as server:
        with TrainerApiClient(server.base_url, api_token=server.api_token) as client:
            with client.create_session(
                "mock-dead-vllm",
                backend="mock",
                vocab_size=16,
                vllm_enabled=True,
                vllm_config={"worker_mode": "mock", "coalesce_window_ms": 2.0},
            ) as trainer:
                slot = server._get_slot(trainer.session_id)
                vclient = slot.session.vllm_client
                assert vclient is not None and vclient._proc is not None
                vclient._proc.kill()
                vclient._proc.wait(timeout=3.0)
                assert vclient.is_running is False

                with pytest.raises(TrainerApiError) as e503:
                    trainer.sample(prompts=[[1, 2, 3]], weights="current", max_tokens=2)
                assert e503.value.status_code == 503

                with pytest.raises(TrainerApiError) as e503_snap:
                    trainer.snapshot(sync_sampler=True)
                assert e503_snap.value.status_code == 503

    # 2) IPC timeout kills subprocess immediately so zero stale replies desync.
    cfg = VllmWorkerConfig(model="mock-timeout", worker_mode="mock", vocab_size=16)
    w = VllmWorkerClient(cfg, startup_timeout_s=10.0, request_timeout_s=0.1)
    w.start()
    try:
        proc = w._proc
        assert proc is not None
        # Simulate timeout during recv_frame on _rpc.
        with patch("actuator.trainer_api.vllm_ipc.recv_frame", side_effect=TimeoutError("timed out")):
            with pytest.raises(IPCError, match="timed out"):
                w.health()
        assert w.is_running is False
        assert proc.poll() is not None  # Subprocess was killed immediately!
    finally:
        w.close()

    # 3) Model load failure in LoraTrainerSession NEVER starts or leaks a vLLM worker.
    start_calls: list[str] = []

    def _boom_load_model(self_sess: LoraTrainerSession) -> None:
        raise RuntimeError("simulated model load failure")

    def _track_vllm_start(self_sess: object) -> None:
        start_calls.append("started")

    with (
        patch.object(LoraTrainerSession, "_load_model", _boom_load_model),
        patch.object(LoraTrainerSession, "_start_vllm_worker", _track_vllm_start),
    ):
        with pytest.raises(RuntimeError, match="simulated model load failure"):
            LoraTrainerSession(
                "s-fail-load",
                CreateSessionRequest(
                    model="fake-model",
                    backend="torch",
                    vllm_enabled=True,
                    vllm_config={"worker_mode": "mock"},
                ),
                work_dir=tmp_path / "fail_load",
            )
    assert start_calls == []

    # 4) _RealVllmSamplerBackend.sample_batch raises IPCError if any token is missing logprob.
    backend = object.__new__(_RealVllmSamplerBackend)
    backend.model = "stub-model"
    backend.loras = {}

    fake_seq = types.SimpleNamespace(
        token_ids=[5, 6],
        logprobs=[{5: types.SimpleNamespace(logprob=-0.5)}, {}],  # token 6 missing logprob!
        finish_reason="length",
    )
    fake_req_out = types.SimpleNamespace(outputs=[fake_seq])
    backend.llm = types.SimpleNamespace(generate=lambda *a, **kw: [fake_req_out])

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = lambda **kw: kw  # type: ignore[attr-defined]
    fake_vllm_lora = types.ModuleType("vllm.lora")
    fake_vllm_lora_req = types.ModuleType("vllm.lora.request")
    fake_vllm_lora_req.LoRARequest = lambda **kw: kw  # type: ignore[attr-defined]
    with patch.dict(
        sys.modules,
        {
            "vllm": fake_vllm,
            "vllm.lora": fake_vllm_lora,
            "vllm.lora.request": fake_vllm_lora_req,
        },
    ):
        with pytest.raises(IPCError, match="missing logprob"):
            backend.sample_batch(
                [[1, 2]],
                weights="base",
                sampling_params={"max_tokens": 2, "return_logprobs": True},
            )


def test_p2_10_token_bounds_400_lru_snapshot_eviction_and_stop_trimming(tmp_path: Path) -> None:
    """Out-of-range token IDs return HTTP 400; bounded LRU snapshot eviction frees
    oldest unused snapshots (and calls delete_adapter on PEFT); stop trimming strips trailing pad."""
    from actuator.trainer_api.engine import LoraTrainerSession, _trim_generated_tokens

    # 1) Stop-token trimming for n > 1 padded sequences.
    trimmed_stop, reason_stop = _trim_generated_tokens([4, 7, 2, 0, 0], stop_token_ids=[2])
    assert trimmed_stop == [4, 7, 2]
    assert reason_stop == "stop"

    trimmed_len, reason_len = _trim_generated_tokens([4, 7, 9], stop_token_ids=[2])
    assert trimmed_len == [4, 7, 9]
    assert reason_len == "length"

    # 2) HTTP 400 on out-of-range token IDs in forward, forward_backward, and sample.
    with TrainerApiServer(
        host="127.0.0.1",
        port=0,
        default_backend="mock",
        work_dir=tmp_path / "p2_10_work",
    ) as server:
        with TrainerApiClient(server.base_url, api_token=server.api_token) as client:
            with client.create_session(
                "mock-bounds", backend="mock", vocab_size=16, max_snapshots=3
            ) as trainer:
                bad_datum = Datum(tokens=[1, 2, 16])  # vocab_size=16 -> valid range [0, 15]
                with pytest.raises(TrainerApiError) as e_fwd:
                    trainer.forward([bad_datum])
                assert e_fwd.value.status_code == 400

                with pytest.raises(TrainerApiError) as e_fb:
                    trainer.forward_backward([bad_datum], loss="cross_entropy")
                assert e_fb.value.status_code == 400

                with pytest.raises(TrainerApiError) as e_samp:
                    trainer.sample(prompts=[[1, 99]], max_tokens=2)
                assert e_samp.value.status_code == 400

                # 3) Bounded LRU snapshot eviction (max_snapshots=3).
                sn1 = trainer.snapshot(name="s1")["snapshot_selector"]
                sn2 = trainer.snapshot(name="s2")["snapshot_selector"]
                sn3 = trainer.snapshot(name="s3")["snapshot_selector"]
                # Touch sn1 so sn2 becomes LRU!
                trainer.forward([Datum(tokens=[1, 2, 3])], weights=sn1)
                sn4 = trainer.snapshot(name="s4")["snapshot_selector"]

                status = trainer.status()
                assert len(status["snapshots"]) == 3
                # sn2 was evicted; sn1, sn3, sn4 remain!
                with pytest.raises(TrainerApiError) as e_evicted:
                    trainer.forward([Datum(tokens=[1, 2, 3])], weights=sn2)
                assert e_evicted.value.status_code == 404
                for alive in (sn1, sn3, sn4):
                    assert trainer.forward([Datum(tokens=[1, 2, 3])], weights=alive)["weights"] == alive

    # 4) Verify LoraTrainerSession._on_snapshot_evicted invokes delete_adapter on PEFT model.
    deleted_adapters: list[str] = []
    active_adapter: list[str] = ["default"]

    class _FakePeftModel:
        def __init__(self) -> None:
            self.peft_config = {"default": object(), "__snap_1__": object()}

        def set_adapter(self, name: str) -> None:
            active_adapter[0] = name

        def delete_adapter(self, name: str) -> None:
            deleted_adapters.append(name)
            self.peft_config.pop(name, None)

    fake_sess = object.__new__(LoraTrainerSession)
    fake_sess._model = _FakePeftModel()
    fake_sess.synced_snapshots = set()
    fake_sess.vllm_client = None
    fake_sess._on_snapshot_evicted(1, {"adapter_name": "__snap_1__", "adapter_dir": None})
    assert deleted_adapters == ["__snap_1__"]
    assert active_adapter[0] == "default"


def test_trainer_api_wildcard_bind_lan_host_and_allowed_hosts() -> None:
    """Wildcard bind (0.0.0.0) with bearer token accepts valid LAN Host headers, rejects CRLF/empty Host,
    honors explicit --allowed-hosts, and keeps loopback binds strictly loopback-only."""
    import argparse

    # 1. Wildcard bind with token & allowed_hosts=None accepts LAN Host headers over live HTTP!
    with TrainerApiServer(
        host="0.0.0.0",
        port=0,
        api_token="lan-secret-token-123",
        default_backend="mock",
    ) as srv:
        assert srv._is_allowed_host_header("203.0.113.42:8790") is True
        assert srv._is_allowed_host_header("gpu-node.lan:8790") is True
        assert srv._is_allowed_host_header("") is False
        assert srv._is_allowed_host_header("bad host:8790") is False
        assert srv._is_allowed_host_header("evil.lan\r\nX-Injected: 1") is False

        with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as raw_sock:
            raw_http = (
                f"GET /v1/sessions HTTP/1.1\r\n"
                f"Host: 203.0.113.42:{srv.port}\r\n"
                f"Authorization: Bearer lan-secret-token-123\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            raw_sock.sendall(raw_http)
            raw_resp = raw_sock.recv(4096).decode("utf-8", errors="replace")
            assert raw_resp.startswith("HTTP/1.1 200")

    # 2. Explicit allowed_hosts restricts wildcard bind strictly to the allowlist.
    srv_restricted = TrainerApiServer(
        host="0.0.0.0",
        port=0,
        api_token="lan-secret-token-123",
        allowed_hosts=("10.0.0.5", "trainer.internal"),
        default_backend="mock",
    )
    assert srv_restricted._is_allowed_host_header("10.0.0.5:8790") is True
    assert srv_restricted._is_allowed_host_header("trainer.internal:8790") is True
    assert srv_restricted._is_allowed_host_header("203.0.113.42:8790") is False

    # 3. Loopback bind keeps strict loopback-only Host enforcement.
    srv_loop = TrainerApiServer(host="127.0.0.1", port=0, default_backend="mock")
    assert srv_loop._is_allowed_host_header("127.0.0.1:8790") is True
    assert srv_loop._is_allowed_host_header("203.0.113.42:8790") is False

    # 4. CLI parses --allowed-hosts cleanly.
    parser = argparse.ArgumentParser(prog="actuator")
    sub = parser.add_subparsers(dest="cmd")
    add_trainer_api_subparser(sub)
    parsed = parser.parse_args(
        [
            "trainer-api",
            "serve",
            "--host",
            "0.0.0.0",
            "--token",
            "tok",
            "--allowed-hosts",
            "10.0.0.5,trainer.internal",
        ]
    )
    assert parsed.allowed_hosts == "10.0.0.5,trainer.internal"



