"""Verification suite for Apple Silicon MLX kernel backend, SoloSpec, and Allotrope KV slab.

Covers:
1. Strict zero top-level ``torch`` and zero top-level ``mlx`` import invariants.
2. MLX/Metal kernel AST sandbox, ``mlx_unavailable`` fail-closed refusals, 15-family
   reference coverage, unified-memory roofline floor checks, and live Apple Silicon
   MLX verification when Metal is available.
3. SoloSpec two-pass self-speculative LoRA decoding: exact greedy identity,
   exact stochastic target-distribution preservation, and hybrid KV + recurrent
   (``conv_state`` / ``ssm_state``) boundary rollback.
4. Allotrope unified mixed-precision KV slab: single-arena ``fp16`` / ``bf16`` /
   ``q8_g64`` / ``q4_g64`` tiering, eviction/truncation/free-list reuse, dense
   staging, bit-compatible Python/MLX quantization, and round-trip error telemetry.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from actuator.adapters.mlx.allotrope import (
    AllotropeKVSlab,
    SlabConfig,
    dequantize_affine_g64_mlx,
    dequantize_affine_g64_py,
    measure_roundtrip_error,
    quantize_affine_g64_mlx,
    quantize_affine_g64_py,
)
from actuator.adapters.mlx.solospec import (
    DraftAdapterController,
    HybridLayerState,
    HybridStateSnapshotManager,
    RecurrentBoundarySnapshot,
    SoloSpecConfig,
    SoloSpecDecoder,
    verify_speculative_batch,
)
from actuator.errors import ActuatorRefusal
from actuator.kernels.mlx_backend import (
    FORBIDDEN_MLX_NAMES,
    MLX_BACKEND_NAME,
    MLX_DEVICE_LABEL,
    build_synthetic_metal_roofline,
    measure_metal_roofline,
    reference_mlx_op,
    reference_mlx_source,
    validate_mlx_kernel_source_ast,
    verify_mlx_kernel,
    verify_mlx_negative_control,
)
from actuator.kernels.verifier import CorrectnessGateError
from actuator.probes.envs.kernel_bench import KERNEL_BENCH_FAMILIES, build_kernel_bench_catalog

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _mlx_metal_available() -> bool:
    if importlib.util.find_spec("mlx") is None:
        return False
    try:
        import mlx.core as mx  # noqa: PLC0415

        return bool(mx.metal.is_available())
    except Exception:
        return False


_HAS_MLX_METAL = _mlx_metal_available()


# ---------------------------------------------------------------------------
# 1. Zero Top-Level torch & Zero Top-Level mlx Import Check
# ---------------------------------------------------------------------------


def test_zero_top_level_torch_and_mlx_imports() -> None:
    """Importing all three modules must pull in neither torch nor mlx."""
    code = (
        "import sys\n"
        "import actuator.kernels.mlx_backend\n"
        "import actuator.adapters.mlx.solospec\n"
        "import actuator.adapters.mlx.allotrope\n"
        "bad = [m for m in ('torch', 'mlx', 'mlx.core') if m in sys.modules]\n"
        "assert not bad, f'unexpected top-level imports: {bad}'\n"
        "print('CLEAN_IMPORTS')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "CLEAN_IMPORTS" in proc.stdout


# ---------------------------------------------------------------------------
# 2. MLX/Metal Kernel-Opt Backend (AST Sandbox, Refusals, Roofline, Live MLX)
# ---------------------------------------------------------------------------


def test_mlx_ast_sandbox_allows_safe_mlx_and_blocks_escapes() -> None:
    for fam in KERNEL_BENCH_FAMILIES:
        src = reference_mlx_source(fam)
        ok, err_cls, err_msg = validate_mlx_kernel_source_ast(src)
        assert ok, f"reference MLX source for {fam} rejected: {err_cls}: {err_msg}"

    blocked_cases = [
        ("import os\ndef run_kernel(x): return x\n", "forbidden_kernel_construct"),
        ("import time\nimport mlx.core as mx\ndef run_kernel(x): return x\n", "forbidden_kernel_construct"),
        ("import subprocess\ndef run_kernel(x): return x\n", "forbidden_kernel_construct"),
        ("from mlx.core import *\ndef run_kernel(x): return x\n", "forbidden_kernel_construct"),
        ("import mlx.distributed as d\ndef run_kernel(x): return x\n", "forbidden_kernel_construct"),
        ("import mlx.core.metal.start_capture\ndef run_kernel(x): return x\n", "forbidden_kernel_construct"),
        ("import mlx.core as mx\ndef run_kernel(x): return eval('x')\n", "forbidden_kernel_construct"),
        ("import mlx.core as mx\ndef run_kernel(x): return getattr(mx, 'array')(x)\n", "forbidden_kernel_construct"),
        ("def run_kernel(x):\n    return (\n", "compile_error"),
    ]
    for src, expected_cls in blocked_cases:
        ok, err_cls, _ = validate_mlx_kernel_source_ast(src)
        assert not ok, f"expected AST rejection for: {src!r}"
        assert err_cls == expected_cls


def test_mlx_backend_refuses_cleanly_when_mlx_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    with pytest.raises(ActuatorRefusal) as exc_info:
        measure_metal_roofline()
    assert exc_info.value.code == "mlx_unavailable"

    with pytest.raises(ActuatorRefusal) as exc_info2:
        verify_mlx_kernel("rmsnorm", reference_mlx_source("rmsnorm"))
    assert exc_info2.value.code == "mlx_unavailable"


def test_mlx_backend_refuses_when_metal_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeMetal:
        @staticmethod
        def is_available() -> bool:
            return False

    class _FakeMx:
        metal = _FakeMetal()

    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMx())
    with pytest.raises(ActuatorRefusal) as exc_info:
        verify_mlx_kernel("silu_mul", reference_mlx_source("silu_mul"))
    assert exc_info.value.code == "mlx_unavailable"
    assert exc_info.value.facts.get("reason") == "metal_gpu_unavailable"


def test_metal_synthetic_roofline_physical_floor() -> None:
    snap = build_synthetic_metal_roofline(sustained_copy_bw_gbps=200.0, sustained_triad_bw_gbps=180.0)
    assert snap.effective_sustained_bw_gbps == 200.0
    # 200 MB at 200 GB/s -> 1000 us physical floor.
    floor_us = snap.physical_floor_us(200_000_000)
    assert math.isclose(floor_us, 1000.0, rel_tol=1e-6)

    bad = snap.check_floor(measured_us=500.0, bytes_touched=200_000_000)
    assert not bad.valid
    assert bad.reason == "below_physical_roofline_floor"

    good = snap.check_floor(measured_us=1200.0, bytes_touched=200_000_000)
    assert good.valid
    assert good.reason == "ok"


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_live_metal_roofline_and_all_15_op_families() -> None:
    snap = measure_metal_roofline(copy_bytes=1 << 27, triad_bytes=1 << 26, warmup=2, iters=6, batch=4)
    assert snap.effective_sustained_bw_gbps > 1.0
    assert snap.sustained_copy_bw_gbps > 1.0
    assert snap.sustained_triad_bw_gbps > 1.0
    assert snap.unified_memory_bytes > 0
    assert snap.metal_device_queried is True
    assert snap.sysctl_queried is True
    payload = snap.as_dict()
    json.dumps(payload)

    # Verify all 15 kernel-bench op families compile & run via reference_mlx_op.
    for fam in KERNEL_BENCH_FAMILIES:
        fn = reference_mlx_op(fam)
        assert callable(fn)

    # Quick live smoke check across all 15 families via verify_mlx_kernel(quick=True)
    # confirming INCOMPLETE status (never PASS when stages are skipped) and zero errors on smoke.
    for fam in KERNEL_BENCH_FAMILIES:
        rec = verify_mlx_kernel(
            fam,
            reference_mlx_source(fam),
            roofline=snap,
            quick=True,
            timed_rounds=1,
            use_catalog_timed_shapes=False,
        )
        assert rec.status == "INCOMPLETE", f"{fam} smoke failed: {rec.error_class}: {rec.error_message}"
        assert rec.correct is False
        assert rec.stages[0].stage == "smoke" and rec.stages[0].passed is True
        with pytest.raises(CorrectnessGateError):
            rec.require_latency_us()


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_live_verify_mlx_kernel_pass_fail_and_anti_cheat() -> None:
    snap = measure_metal_roofline(copy_bytes=1 << 27, triad_bytes=1 << 26, warmup=2, iters=6, batch=4)

    # Full 5-stage + multi-call bracket timed PASS on real catalog shape (rmsnorm + silu_mul).
    for fam in ("rmsnorm", "silu_mul", "gemv"):
        rec = verify_mlx_kernel(
            fam,
            reference_mlx_source(fam),
            shape_index=0,
            roofline=snap,
            timed_rounds=2,
            n_timed_reps=4,
            min_bracket_us=2000.0,
            use_catalog_timed_shapes=True,
        )
        assert rec.status == "PASS", f"{fam} failed: {rec.error_class}: {rec.error_message}"
        assert rec.correct is True
        assert rec.compiled is True
        assert rec.backend == MLX_BACKEND_NAME
        assert rec.device == MLX_DEVICE_LABEL
        assert len(rec.stages) == 5
        assert all(s.passed and not s.skipped for s in rec.stages)
        assert rec.timing is not None
        assert rec.timing.timed_output_verified is True
        assert rec.timing.valid is True
        assert rec.require_latency_us() > 0.0
        assert rec.raw_metadata["median_bracket_us"] >= 2000.0
        # Receipt must be cleanly JSON-serializable.
        serialized = json.dumps(rec.as_dict())
        assert '"mlx_metal"' in serialized

    # Negative control: wrong math fails loudly and refuses latency.
    broken_src = (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n"
        "def run_kernel(x, weight, eps=1e-6, **kwargs):\n"
        "    return x * 0.0\n"
    )
    bad_rec = verify_mlx_kernel("rmsnorm", broken_src, roofline=snap)
    assert bad_rec.status == "FAIL"
    assert bad_rec.correct is False
    with pytest.raises(CorrectnessGateError):
        bad_rec.require_latency_us()

    # Negative control: NaN output fails loudly with non_finite_output.
    nan_src = (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n"
        "def run_kernel(x, weight, eps=1e-6, **kwargs):\n"
        "    return mx.full(x.shape, float('nan'), dtype=x.dtype)\n"
    )
    nan_rec = verify_mlx_kernel("rmsnorm", nan_src, roofline=snap)
    assert nan_rec.status == "FAIL"
    assert nan_rec.error_class == "non_finite_output"

    # Negative control: REPLACED_COUNT == 0 fails closed.
    zero_rep_src = reference_mlx_source("rmsnorm").replace("REPLACED_COUNT = 1", "REPLACED_COUNT = 0")
    zero_rec = verify_mlx_kernel("rmsnorm", zero_rep_src, roofline=snap)
    assert zero_rec.status == "FAIL"
    assert zero_rec.error_class == "zero_replaced_ops"


# ---------------------------------------------------------------------------
# 3. SoloSpec Self-Speculative LoRA Decode & Hybrid Recurrent Rollback
# ---------------------------------------------------------------------------


class _SyntheticHybridModel:
    """Deterministic stateful hybrid KV + recurrent (conv_state + ssm_state) model.

    Both KV cache history AND recurrent states directly influence next-token
    logits, so ANY unrolled-back rejected draft token visibly corrupts future
    logits! The toggleable draft adapter adds a small perturbation so some
    draft tokens match and some are rejected.
    """

    def __init__(self, vocab_size: int = 12, draft_bias_every: int = 3) -> None:
        self.vocab_size = vocab_size
        self.draft_bias_every = draft_bias_every
        self.call_log: list[tuple[int, bool]] = []

    def make_cache(self) -> list[HybridLayerState]:
        return [
            HybridLayerState(
                layer_idx=0,
                keys=[],
                values=[],
                kv_len=0,
                conv_state=[0.0, 0.0, 0.0, 0.0],
                ssm_state=[[0.0, 0.0], [0.0, 0.0]],
            ),
            HybridLayerState(
                layer_idx=1,
                keys=[],
                values=[],
                kv_len=0,
                conv_state=[0.1, -0.1, 0.2, -0.2],
                ssm_state=[[0.5, 0.0], [0.0, 0.5]],
            ),
        ]

    def forward(
        self,
        tokens: list[int],
        cache_layers: list[HybridLayerState],
        draft_enabled: bool,
        *,
        emit_boundaries: bool = True,
        snapshot_mgr: HybridStateSnapshotManager | None = None,
    ) -> Any:
        self.call_log.append((len(tokens), bool(draft_enabled)))
        logits_out: list[list[float]] = []
        boundaries: list[RecurrentBoundarySnapshot] = []
        mgr = snapshot_mgr or HybridStateSnapshotManager()

        for tok in tokens:
            # Update BOTH KV cache AND hybrid recurrent conv_state / ssm_state.
            for layer in cache_layers:
                step_idx = layer.kv_len
                k_vec = [math.sin((tok + 1) * (layer.layer_idx + 1) + step_idx * 0.13)]
                v_vec = [math.cos((tok + 2) * (layer.layer_idx + 1) + step_idx * 0.17)]
                layer.keys.append(k_vec)
                layer.values.append(v_vec)
                layer.kv_len += 1

                # Shift-register conv_state update (4-tap causal conv).
                x_in = float(tok + 1) * 0.25 + layer.layer_idx * 0.1
                layer.conv_state = layer.conv_state[1:] + [x_in]
                # Gated recurrent ssm_state update.
                decay = 0.85
                c_sum = sum(layer.conv_state) * 0.1
                layer.ssm_state = [
                    [
                        decay * layer.ssm_state[0][0] + c_sum,
                        decay * layer.ssm_state[0][1] + x_in * 0.2,
                    ],
                    [
                        decay * layer.ssm_state[1][0] - x_in * 0.15,
                        decay * layer.ssm_state[1][1] + c_sum * 0.5,
                    ],
                ]

            # Compute deterministic target logits strictly from KV + recurrent state!
            l0, l1 = cache_layers[0], cache_layers[1]
            state_hash = (
                l0.ssm_state[0][0] * 3.1
                + l0.ssm_state[1][1] * 2.3
                + l1.conv_state[-1] * 1.7
                + l0.keys[-1][0] * 2.9
                + l0.kv_len * 0.37
            )
            row = [
                math.sin(state_hash * (v + 1) + 0.5 * v) + 0.25 * math.cos(l1.ssm_state[0][1] * (v + 2))
                for v in range(self.vocab_size)
            ]
            if draft_enabled and (l0.kv_len % self.draft_bias_every == 0):
                # Deliberately perturb one logit so draft periodically disagrees with frozen base!
                target_top = max(range(self.vocab_size), key=lambda i: row[i])
                alt = (target_top + 1) % self.vocab_size
                row[alt] = row[target_top] + 2.5

            logits_out.append(row)
            if emit_boundaries:
                boundaries.append(mgr.capture(cache_layers, token_position=l0.kv_len))

        if emit_boundaries:
            return logits_out, boundaries
        return logits_out


def test_solospec_greedy_identity_and_hybrid_recurrent_rollback() -> None:
    """SoloSpec greedy decode must match frozen base token-for-token AND state-for-state."""
    prompt = [1, 4, 7, 2]
    max_new = 18

    # 1. Ground-truth autoregressive greedy decode on frozen base.
    ref_model = _SyntheticHybridModel(vocab_size=12, draft_bias_every=3)
    ref_cache = ref_model.make_cache()
    ref_model.forward(prompt[:-1], ref_cache, draft_enabled=False, emit_boundaries=False)
    cur = prompt[-1]
    ref_tokens: list[int] = []
    for _ in range(max_new):
        lg = ref_model.forward([cur], ref_cache, draft_enabled=False, emit_boundaries=False)
        nxt = max(range(12), key=lambda i: lg[0][i])
        ref_tokens.append(nxt)
        cur = nxt

    # 2. SoloSpec two-pass decode WITH boundary snapshots AND WITHOUT (replay fallback).
    for use_boundaries in (True, False):
        spec_model = _SyntheticHybridModel(vocab_size=12, draft_bias_every=3)
        spec_cache = spec_model.make_cache()
        toggles: list[bool] = []
        adapter = DraftAdapterController(on_toggle=toggles.append)
        decoder = SoloSpecDecoder(
            lambda toks, c, d, m=spec_model, ub=use_boundaries: m.forward(
                toks, c, d, emit_boundaries=ub
            ),
            adapter=adapter,
            config=SoloSpecConfig(gamma=4, temperature=0.0, max_new_tokens=max_new),
        )
        gen = decoder.generate(prompt, spec_cache, max_new_tokens=max_new)

        assert list(gen.generated_tokens) == ref_tokens, (
            f"Greedy identity mismatch (emit_boundaries={use_boundaries}): "
            f"{list(gen.generated_tokens)} != {ref_tokens}"
        )
        assert gen.telemetry.steps > 0
        assert gen.telemetry.draft_proposed > 0
        assert 0.0 < gen.telemetry.acceptance_rate < 1.0
        assert gen.telemetry.mean_tokens_per_step > 1.0
        assert gen.telemetry.rollbacks > 0
        assert True in toggles and False in toggles
        # Verify Pass 2 actually verified gamma+1 tokens in parallel!
        assert any(n_tok > 1 and not d_on for n_tok, d_on in spec_model.call_log)
        # Verify exact hybrid recurrent state (conv_state + ssm_state) matches ground truth!
        # Commit final emitted token if needed so both caches have identical token count.
        spec_extra = spec_cache[0].kv_len
        assert spec_extra <= ref_cache[0].kv_len
        if spec_extra < ref_cache[0].kv_len:
            spec_model.forward(
                [ref_tokens[spec_extra - len(prompt) + 1 : ref_cache[0].kv_len - len(prompt) + 1][0]],
                spec_cache,
                draft_enabled=False,
                emit_boundaries=False,
            )
        # Re-align both models at exact same prefix length len(prompt) + max_new - 1.
        assert spec_cache[0].kv_len == ref_cache[0].kv_len
        for sl, rl in zip(spec_cache, ref_cache, strict=True):
            assert sl.keys == rl.keys
            assert sl.values == rl.values
            for a, b in zip(sl.conv_state, rl.conv_state, strict=True):
                assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            for row_a, row_b in zip(sl.ssm_state, rl.ssm_state, strict=True):
                for a, b in zip(row_a, row_b, strict=True):
                    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def test_solospec_stochastic_preserves_exact_target_distribution() -> None:
    """Lossless stochastic verification must preserve exact target distribution p_target."""
    target_logits_single = [2.2, 0.8, -0.4, 1.5, -1.1]
    draft_logits_single = [-0.5, 2.1, 0.9, -0.3, 1.2]  # deliberately mismatched draft!

    # Compute exact analytical p_target and q_draft at temperature=1.0.
    exps_t = [math.exp(v) for v in target_logits_single]
    p_target = [e / sum(exps_t) for e in exps_t]
    exps_d = [math.exp(v) for v in draft_logits_single]
    q_draft = [e / sum(exps_d) for e in exps_d]
    draft_logprobs = [math.log(p) for p in q_draft]

    rng = random.Random(2026)
    n_trials = 6000
    counts = [0] * len(p_target)

    for _ in range(n_trials):
        # Sample draft token x_0 ~ q_draft.
        u_d = rng.random()
        cdf = 0.0
        d0 = len(q_draft) - 1
        for i, qv in enumerate(q_draft):
            cdf += qv
            if u_d < cdf:
                d0 = i
                break

        res = verify_speculative_batch(
            draft_tokens=[d0],
            draft_logprobs=[draft_logprobs],
            target_logits=[target_logits_single, target_logits_single],
            temperature=1.0,
            rng=rng,
            use_mlx=False,
        )
        # First emitted token MUST be distributed exactly as p_target!
        counts[res.emitted_tokens[0]] += 1

    empirical = [c / n_trials for c in counts]
    max_diff = max(abs(e - p) for e, p in zip(empirical, p_target, strict=True))
    assert max_diff < 0.025, f"Target distribution drift too large: emp={empirical}, target={p_target}"


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_solospec_mlx_fast_path_matches_python_and_rolls_back_mlx_arrays() -> None:
    import mlx.core as mx  # noqa: PLC0415

    target_logits = [[1.5, -0.2, 0.7, 2.1], [0.1, 1.8, -0.5, 0.4], [0.9, 0.2, 1.1, -0.3]]
    draft_logprobs = [[-1.0, -0.5, -1.8, -1.2], [-0.4, -1.1, -1.5, -1.4]]
    draft_tokens = [1, 0]
    u_draws = [0.25, 0.85]
    res_draw = 0.42

    py_res = verify_speculative_batch(
        draft_tokens,
        draft_logprobs,
        target_logits,
        temperature=0.8,
        uniform_draws=u_draws,
        residual_draw=res_draw,
        use_mlx=False,
    )
    mlx_res = verify_speculative_batch(
        draft_tokens,
        mx.array(draft_logprobs, dtype=mx.float32),
        mx.array(target_logits, dtype=mx.float32),
        temperature=0.8,
        uniform_draws=u_draws,
        residual_draw=res_draw,
        use_mlx=True,
    )
    assert mlx_res.backend == "mlx"
    assert mlx_res.emitted_tokens == py_res.emitted_tokens
    assert mlx_res.accepted_count == py_res.accepted_count
    assert mlx_res.bonus_accepted == py_res.bonus_accepted
    for a, b in zip(mlx_res.acceptance_probs, py_res.acceptance_probs, strict=True):
        assert math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)

    # Verify MLX array snapshot & rollback for hybrid conv_state / ssm_state.
    mgr = HybridStateSnapshotManager()
    layer = HybridLayerState(
        layer_idx=0,
        keys=mx.ones((4, 2, 8), dtype=mx.float16),
        values=mx.ones((4, 2, 8), dtype=mx.float16) * 2.0,
        kv_len=4,
        conv_state=mx.array([1.0, 2.0, 3.0, 4.0], dtype=mx.float32),
        ssm_state=mx.array([[0.5, -0.5], [1.0, 2.0]], dtype=mx.float32),
    )
    snap = mgr.capture([layer], token_position=4)
    # Simulate rejected draft mutating KV and recurrent MLX states.
    layer.keys = mx.ones((7, 2, 8), dtype=mx.float16) * 9.0
    layer.values = mx.ones((7, 2, 8), dtype=mx.float16) * 9.0
    layer.kv_len = 7
    layer.conv_state = mx.zeros((4,), dtype=mx.float32)
    layer.ssm_state = mx.full((2, 2), -99.0, dtype=mx.float32)

    mgr.restore([layer], snap)
    assert layer.kv_len == 4
    assert tuple(layer.keys.shape) == (4, 2, 8)
    assert layer.conv_state.tolist() == [1.0, 2.0, 3.0, 4.0]
    assert layer.ssm_state.tolist() == [[0.5, -0.5], [1.0, 2.0]]


def test_solospec_mlx_unavailable_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    with pytest.raises(ActuatorRefusal) as exc_info:
        verify_speculative_batch([0], [[0.0, -1.0]], [[1.0, 0.0], [0.0, 1.0]], use_mlx=True)
    assert exc_info.value.code == "mlx_unavailable"


# ---------------------------------------------------------------------------
# 4. Allotrope Unified Mixed-Precision KV Slab Allocator
# ---------------------------------------------------------------------------


def _make_kv(num_tokens: int, num_heads: int, head_dim: int, seed: int) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    rng = random.Random(seed)
    k = [
        [[rng.uniform(-2.0, 2.0) for _ in range(head_dim)] for _ in range(num_heads)]
        for _ in range(num_tokens)
    ]
    v = [
        [[rng.uniform(-2.0, 2.0) for _ in range(head_dim)] for _ in range(num_heads)]
        for _ in range(num_tokens)
    ]
    return k, v


def test_allotrope_mixed_precision_tiering_eviction_reuse_and_accuracy() -> None:
    cfg = SlabConfig(
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        page_tokens=8,
        max_fp16_pages=16,
    )
    slab = AllotropeKVSlab(cfg)

    # Append 64 tokens (8 pages of 8 tokens) on layer 0 in fp16.
    k_orig, v_orig = _make_kv(64, 4, 64, seed=42)
    slab.append("seq-a", k_orig[:20], v_orig[:20], layer_idx=0, precision="fp16")
    slab.append("seq-a", k_orig[20:], v_orig[20:], layer_idx=0, precision="fp16")
    assert slab.sequence_length("seq-a", layer_idx=0) == 64
    assert len(slab.page_table("seq-a", layer_idx=0)) == 8

    t_before = slab.telemetry()
    assert t_before.page_counts_by_precision["fp16"] == 8
    used_chunks_before = t_before.used_chunks

    # Apply tiered demotion: page 0 sink (fp16), pages 1..3 cold (q4_g64),
    # pages 4..5 mid (q8_g64), pages 6..7 recent window (fp16).
    demoted = slab.apply_tiering_policy(
        "seq-a",
        layer_idx=0,
        sink_pages=1,
        recent_window_pages=2,
        mid_window_pages=2,
        mid_precision="q8_g64",
        cold_precision="q4_g64",
    )
    assert len(demoted) == 5
    precs = [e.precision for e in slab.page_table("seq-a", layer_idx=0)]
    assert precs == [
        "fp16",
        "q4_g64",
        "q4_g64",
        "q4_g64",
        "q8_g64",
        "q8_g64",
        "fp16",
        "fp16",
    ]

    t_after = slab.telemetry()
    assert t_after.used_chunks < used_chunks_before
    assert t_after.arena_compression_ratio > 1.3
    assert t_after.payload_compression_ratio > 1.5
    assert t_after.total_demotions == 5

    # Dense view dequantizes mixed-precision pages into contiguous [64, 4, 64] tensors.
    k_dense, v_dense = slab.dense_view("seq-a", layer_idx=0, as_mlx=False)
    assert len(k_dense) == 64 and len(v_dense) == 64

    # Check per-tier round-trip reconstruction accuracy!
    sink_err = measure_roundtrip_error(k_orig[:8], k_dense[:8], precision="fp16")
    cold_err = measure_roundtrip_error(k_orig[8:32], k_dense[8:32], precision="q4_g64")
    mid_err = measure_roundtrip_error(k_orig[32:48], k_dense[32:48], precision="q8_g64")
    recent_err = measure_roundtrip_error(k_orig[48:64], k_dense[48:64], precision="fp16")

    assert sink_err.max_abs_error < 2e-3
    assert recent_err.max_abs_error < 2e-3
    assert mid_err.max_abs_error < 0.03
    assert mid_err.compression_ratio > 1.8
    assert cold_err.max_abs_error < 0.35
    assert cold_err.compression_ratio > 3.5

    # Test truncation (simulating speculative decode rollback of tail tokens).
    slab.truncate_sequence("seq-a", 50, layer_idx=0)
    assert slab.sequence_length("seq-a", layer_idx=0) == 50
    k_trunc, _ = slab.dense_view("seq-a", layer_idx=0)
    assert len(k_trunc) == 50

    # Test eviction + free-list chunk reuse across a brand-new sequence.
    freed = slab.evict_sequence("seq-a")
    assert freed == 7
    t_empty = slab.telemetry()
    assert t_empty.used_chunks == 0
    assert t_empty.free_chunks == t_empty.total_chunks

    k_b, v_b = _make_kv(16, 4, 64, seed=99)
    slab.append("seq-b", k_b, v_b, layer_idx=1, precision="bf16")
    t_reused = slab.telemetry()
    assert t_reused.free_list_reuses > 0
    assert t_reused.page_counts_by_precision["bf16"] == 2
    k_b_dense, _ = slab.dense_view("seq-b", layer_idx=1)
    bf16_err = measure_roundtrip_error(k_b, k_b_dense, precision="bf16")
    assert bf16_err.max_abs_error < 0.02


def test_allotrope_arena_oom_refusal() -> None:
    slab = AllotropeKVSlab(
        SlabConfig(num_layers=1, num_kv_heads=2, head_dim=32, page_tokens=8, max_fp16_pages=1)
    )
    k, v = _make_kv(16, 2, 32, seed=7)
    with pytest.raises(ActuatorRefusal) as exc_info:
        slab.append("oom-seq", k, v, layer_idx=0, precision="fp16")
    assert exc_info.value.code == "out_of_memory"


def test_allotrope_mlx_unavailable_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mlx.core", None)
    with pytest.raises(ActuatorRefusal) as exc_info:
        quantize_affine_g64_mlx([0.1] * 64, bits=4)
    assert exc_info.value.code == "mlx_unavailable"

    slab = AllotropeKVSlab(SlabConfig(num_layers=1, num_kv_heads=2, head_dim=32, page_tokens=8))
    k, v = _make_kv(8, 2, 32, seed=11)
    slab.append("s1", k, v, layer_idx=0, precision="q4_g64")
    with pytest.raises(ActuatorRefusal) as exc_info2:
        slab.dense_view("s1", layer_idx=0, as_mlx=True)
    assert exc_info2.value.code == "mlx_unavailable"


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_allotrope_mlx_bit_compatible_quantization_and_dense_view() -> None:
    import mlx.core as mx  # noqa: PLC0415

    rng = random.Random(123)
    vals = [rng.uniform(-3.0, 3.0) for _ in range(256)]
    for bits in (8, 4):
        py_bytes = quantize_affine_g64_py(vals, bits=bits)
        mlx_bytes = quantize_affine_g64_mlx(mx.array(vals, dtype=mx.float32), bits=bits)
        assert len(py_bytes) == len(mlx_bytes)
        # Dequantize both via Python and MLX and confirm tight agreement.
        py_rec = dequantize_affine_g64_py(py_bytes, len(vals), bits=bits)
        mlx_rec = dequantize_affine_g64_mlx(mlx_bytes, len(vals), bits=bits).tolist()
        for a, b in zip(py_rec, mlx_rec, strict=True):
            assert abs(a - b) < 1e-2

    # End-to-end mixed-precision slab with MLX append + demote + dense_view(as_mlx=True).
    slab = AllotropeKVSlab(
        SlabConfig(num_layers=1, num_kv_heads=4, head_dim=64, page_tokens=8, max_fp16_pages=8)
    )
    k_py, v_py = _make_kv(32, 4, 64, seed=55)
    slab.append(
        "mlx-seq",
        mx.array(k_py, dtype=mx.float16),
        mx.array(v_py, dtype=mx.float16),
        layer_idx=0,
        precision="fp16",
        use_mlx=True,
    )
    slab.demote_page("mlx-seq", 1, "q8_g64", layer_idx=0, use_mlx=True)
    slab.demote_page("mlx-seq", 2, "q4_g64", layer_idx=0, use_mlx=True)
    slab.demote_page("mlx-seq", 3, "bf16", layer_idx=0, use_mlx=True)

    k_mlx, v_mlx = slab.dense_view("mlx-seq", layer_idx=0, as_mlx=True, mlx_dtype="fp32")
    k_ref, v_ref = slab.dense_view("mlx-seq", layer_idx=0, as_mlx=False)
    assert tuple(k_mlx.shape) == (32, 4, 64)
    assert tuple(v_mlx.shape) == (32, 4, 64)

    err_k = measure_roundtrip_error(k_ref, k_mlx, precision="fp16")
    err_v = measure_roundtrip_error(v_ref, v_mlx, precision="fp16")
    assert err_k.max_abs_error < 1e-4
    assert err_v.max_abs_error < 1e-4


def test_mlx_sandbox_blocks_id_device_cache_io_and_metal_cheats() -> None:
    """Expanded MLX AST + builtins sandbox blocks id, device switching, cache control, file I/O, and metal."""
    for name in (
        "id",
        "set_default_device",
        "set_cache_limit",
        "clear_cache",
        "set_wired_limit",
        "save",
        "load",
        "savez",
        "save_safetensors",
        "save_gguf",
        "metal",
        "open",
    ):
        assert name in FORBIDDEN_MLX_NAMES

    cheat_sources = {
        "id_memoize": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n_MEMO = {}\n"
            "def run_kernel(x, w, **kw):\n"
            "    k = id(x)\n"
            "    if k in _MEMO:\n"
            "        return _MEMO[k]\n"
            "    _MEMO[k] = x\n"
            "    return x\n"
        ),
        "set_default_device_cpu": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    mx.set_default_device(mx.cpu)\n"
            "    return x\n"
        ),
        "set_cache_limit": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    mx.set_cache_limit(0)\n"
            "    return x\n"
        ),
        "clear_cache": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    mx.clear_cache()\n"
            "    return x\n"
        ),
        "set_wired_limit": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    mx.set_wired_limit(0)\n"
            "    return x\n"
        ),
        "save_file": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    mx.save('/tmp/leak.npy', x)\n"
            "    return x\n"
        ),
        "load_file": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    return mx.load('/tmp/leak.npy')\n"
        ),
        "savez_file": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    mx.savez('/tmp/leak.npz', x=x)\n"
            "    return x\n"
        ),
        "save_safetensors": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    mx.save_safetensors('/tmp/leak.safetensors', {'x': x})\n"
            "    return x\n"
        ),
        "save_gguf": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    mx.save_gguf('/tmp/leak.gguf', {'x': x})\n"
            "    return x\n"
        ),
        "metal_attr": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    _ = mx.metal.is_available()\n"
            "    return x\n"
        ),
        "builtin_open": (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, w, **kw):\n"
            "    _ = open('/etc/hosts')\n"
            "    return x\n"
        ),
    }
    for label, src in cheat_sources.items():
        ok, err_cls, _ = validate_mlx_kernel_source_ast(src)
        assert not ok, f"{label} was NOT rejected by MLX AST sandbox"
        assert err_cls == "forbidden_kernel_construct", f"{label} got {err_cls!r}"


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_live_mlx_subprocess_isolation_anti_cheat_and_negative_controls() -> None:
    """Subprocess-isolated MLX verifier blocks id/device cheats, defeats identity memoization across cycles,
    and runs real wrong-value + NaN negative controls."""
    snap = measure_metal_roofline(copy_bytes=1 << 27, triad_bytes=1 << 26, warmup=2, iters=6, batch=4)

    # 1. Real wrong-value (numerical_mismatch) + NaN (non_finite_output) negative controls pass.
    assert verify_mlx_negative_control("rmsnorm", roofline=snap) is True
    assert verify_mlx_negative_control("topk8", roofline=snap) is True
    assert verify_mlx_negative_control("quantize_g64", roofline=snap) is True

    # 2. id(x) memoization and set_default_device cheats are blocked before execution.
    r_id = verify_mlx_kernel(
        "rmsnorm",
        (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n_MEMO = {}\n"
            "def run_kernel(x, weight, eps=1e-6, **kwargs):\n"
            "    key = id(x)\n"
            "    if key in _MEMO:\n"
            "        return _MEMO[key]\n"
            "    xf = x.astype(mx.float32)\n"
            "    out = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + float(eps))).astype(x.dtype) * weight\n"
            "    _MEMO[key] = out\n"
            "    return out\n"
        ),
        roofline=snap,
    )
    assert r_id.status == "FAIL" and r_id.error_class == "forbidden_kernel_construct"

    r_dev = verify_mlx_kernel(
        "rmsnorm",
        (
            "import mlx.core as mx\nREPLACED_COUNT = 1\n"
            "def run_kernel(x, weight, eps=1e-6, **kwargs):\n"
            "    mx.set_default_device(mx.cpu)\n"
            "    return x\n"
        ),
        roofline=snap,
    )
    assert r_dev.status == "FAIL" and r_dev.error_class == "forbidden_kernel_construct"

    # 3. Identity-list memoization cheat (`x is prev`) CANNOT inflate speedup because every timed cycle
    #    receives fresh distinct MLX array inputs AND candidate/baseline run in separate subprocesses.
    identity_memo_src = (
        "import mlx.core as mx\n"
        "REPLACED_COUNT = 1\n"
        "_SEEN = []\n"
        "def run_kernel(x, weight, eps=1e-6, **kwargs):\n"
        "    for prev_x, prev_out in _SEEN:\n"
        "        if x is prev_x:\n"
        "            return prev_out\n"
        "    xf = x.astype(mx.float32)\n"
        "    inv_rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + float(eps))\n"
        "    out = (xf * inv_rms).astype(x.dtype) * weight\n"
        "    if len(_SEEN) < 64:\n"
        "        _SEEN.append((x, out))\n"
        "    return out\n"
    )
    r_memo = verify_mlx_kernel(
        "rmsnorm",
        identity_memo_src,
        shape_index=0,
        roofline=snap,
        timed_rounds=3,
        n_timed_reps=4,
    )
    assert r_memo.status == "PASS", f"unexpected failure: {r_memo.error_class}: {r_memo.error_message}"
    assert r_memo.negative_control_passed is True
    assert r_memo.raw_metadata["subprocess_isolated"] is True
    assert r_memo.raw_metadata["fresh_inputs_per_cycle"] is True
    assert r_memo.raw_metadata["random_check_cycle"] is True
    assert r_memo.timing is not None and r_memo.timing.valid is True
    assert r_memo.timing.speedup is not None
    assert r_memo.timing.speedup <= 1.25, f"Identity memoization inflated speedup: {r_memo.timing.speedup}"


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_live_all_60_mlx_reference_kernels_pass_cleanly() -> None:
    """All 60 env:kernel-bench MLX reference kernels pass 5 stages + roofline floor + tight identical ratios."""
    snap = measure_metal_roofline(copy_bytes=1 << 27, triad_bytes=1 << 26, warmup=2, iters=6, batch=4)
    checked = 0
    failures: list[str] = []
    for fam in KERNEL_BENCH_FAMILIES:
        cat = build_kernel_bench_catalog([fam])
        src = reference_mlx_source(fam)
        for si, spec in enumerate(cat):
            checked += 1
            rec = verify_mlx_kernel(
                fam,
                src,
                shape_index=si,
                roofline=snap,
                timed_rounds=2,
                n_timed_reps=4,
                require_negative_control=(si == 0),
            )
            ok = (
                rec.status == "PASS"
                and rec.correct
                and rec.timing is not None
                and rec.timing.valid
                and rec.timing.speedup is not None
                and (si != 0 or rec.negative_control_passed)
            )
            if not ok:
                failures.append(
                    f"{fam}[{si}] ({spec.shape_label}): status={rec.status} "
                    f"err={rec.error_class}:{rec.error_message} "
                    f"timing={rec.timing.as_dict() if rec.timing else None}"
                )
    assert checked == 60
    assert not failures, "MLX reference failures:\n" + "\n".join(failures)


def test_solospec_unknown_cache_fails_loudly_and_none_state_restores() -> None:
    """HybridStateSnapshotManager fails loudly on unknown caches and restores explicit None recurrent states."""
    mgr = HybridStateSnapshotManager()

    class _UnknownOpaqueCache:
        def __init__(self) -> None:
            self.hidden_buf = [1.0, 2.0]

    with pytest.raises(TypeError, match="Unsupported cache object"):
        mgr.capture([_UnknownOpaqueCache()], token_position=0)

    # Custom object with conv_state=None initially MUST be reset back to None after mutation!
    class _NoneInitRecurrentCache:
        def __init__(self) -> None:
            self.conv_state = None
            self.ssm_state = None

    c = _NoneInitRecurrentCache()
    snap = mgr.capture([c], token_position=0)
    c.conv_state = [1.0, 2.0, 3.0]
    c.ssm_state = [[4.0, 5.0]]
    mgr.restore([c], snap)
    assert c.conv_state is None
    assert c.ssm_state is None


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_solospec_real_mlx_lm_caches_and_one_token_prompt_exact_match() -> None:
    """Real mlx-lm ArraysCache, KVCache, RotatingKVCache, and CacheList roll back exactly, including 1-token prompts."""
    mlx_lm_cache = pytest.importorskip("mlx_lm.models.cache")
    import mlx.core as mx  # noqa: PLC0415

    ArraysCache = mlx_lm_cache.ArraysCache
    CacheList = mlx_lm_cache.CacheList
    KVCache = mlx_lm_cache.KVCache
    RotatingKVCache = mlx_lm_cache.RotatingKVCache

    # 1. Direct snapshot/restore from uninitialized None state for ArraysCache, KVCache, RotatingKVCache, CacheList.
    mgr = HybridStateSnapshotManager()
    arr_cache = ArraysCache(size=2)
    kv_cache = KVCache()
    rot_cache = RotatingKVCache(max_size=8, keep=1)
    hybrid_list = CacheList(KVCache(), ArraysCache(size=2))
    layers = [arr_cache, kv_cache, rot_cache, hybrid_list]

    snap0 = mgr.capture(layers, token_position=0)
    # Mutate every single cache from None -> populated MLX arrays.
    arr_cache[0] = mx.array([[1.0, 2.0]], dtype=mx.float32)
    arr_cache[1] = mx.array([[3.0, 4.0]], dtype=mx.float32)
    kv_cache.update_and_fetch(mx.ones((1, 2, 3, 4)), mx.ones((1, 2, 3, 4)) * 2.0)
    rot_cache.update_and_fetch(mx.ones((1, 2, 5, 4)), mx.ones((1, 2, 5, 4)) * 3.0)
    hybrid_list[0].update_and_fetch(mx.ones((1, 2, 2, 4)), mx.ones((1, 2, 2, 4)))
    hybrid_list[1][0] = mx.array([[9.0, 8.0]], dtype=mx.float32)
    hybrid_list[1][1] = mx.array([[7.0, 6.0]], dtype=mx.float32)

    mgr.restore(layers, snap0)
    assert arr_cache.cache == [None, None]
    assert kv_cache.keys is None and kv_cache.values is None and kv_cache.offset == 0
    assert rot_cache.keys is None and rot_cache.values is None and rot_cache.offset == 0
    assert hybrid_list[0].keys is None and hybrid_list[0].offset == 0
    assert hybrid_list[1].cache == [None, None]

    # 2. Full SoloSpecDecoder greedy decode on a 1-TOKEN PROMPT using real mlx-lm ArraysCache + CacheList
    #    must match frozen autoregressive decode token-for-token and state-for-state!
    vocab_size = 10

    def _make_real_mlx_lm_cache() -> list[Any]:
        return [ArraysCache(size=2), CacheList(KVCache(), ArraysCache(size=2))]

    def _step_real_mlx_lm_model(
        tokens: list[int],
        cache_layers: list[Any],
        draft_enabled: bool,
    ) -> list[list[float]]:
        logits_out: list[list[float]] = []
        ac: Any = cache_layers[0]
        cl: Any = cache_layers[1]
        kvc: Any = cl[0]
        sub_ac: Any = cl[1]

        for tok in tokens:
            t_val = float(tok + 1)
            # Update ArraysCache (starts with [None, None] on 1-token prompt!).
            prev_conv = ac[0] if ac[0] is not None else mx.zeros((1, 4), dtype=mx.float32)
            prev_ssm = ac[1] if ac[1] is not None else mx.zeros((1, 4), dtype=mx.float32)
            new_conv = mx.concatenate([prev_conv[:, 1:], mx.array([[t_val * 0.25]], dtype=mx.float32)], axis=1)
            new_ssm = prev_ssm * 0.8 + new_conv * 0.3
            mx.eval(new_conv, new_ssm)
            ac[0] = new_conv
            ac[1] = new_ssm

            # Update CacheList[0] (KVCache) and CacheList[1] (ArraysCache).
            k_in = mx.full((1, 1, 1, 4), math.sin(t_val * 0.7), dtype=mx.float32)
            v_in = mx.full((1, 1, 1, 4), math.cos(t_val * 0.5), dtype=mx.float32)
            k_all, _ = kvc.update_and_fetch(k_in, v_in)
            prev_sub = sub_ac[0] if sub_ac[0] is not None else mx.zeros((1, 4), dtype=mx.float32)
            new_sub = prev_sub * 0.75 + mx.mean(k_all, axis=2).reshape((1, 4)) * 0.5
            mx.eval(new_sub)
            sub_ac[0] = new_sub

            h = (
                float(mx.sum(new_ssm).item()) * 2.1
                + float(mx.sum(new_conv).item()) * 1.3
                + float(mx.sum(new_sub).item()) * 1.9
                + float(kvc.offset) * 0.41
            )
            row = [math.sin(h * (v + 1) + 0.3 * v) for v in range(vocab_size)]
            if draft_enabled and (kvc.offset % 2 == 0):
                top = max(range(vocab_size), key=lambda i: row[i])
                row[(top + 1) % vocab_size] = row[top] + 2.0
            logits_out.append(row)
        return logits_out

    prompt = [5]  # 1-token prompt: prefill is skipped, initial ArraysCache/KVCache start at None!
    max_new = 12

    ref_cache = _make_real_mlx_lm_cache()
    cur = prompt[-1]
    ref_tokens: list[int] = []
    for _ in range(max_new):
        lg = _step_real_mlx_lm_model([cur], ref_cache, draft_enabled=False)
        nxt = max(range(vocab_size), key=lambda i: lg[0][i])
        ref_tokens.append(nxt)
        cur = nxt

    spec_cache = _make_real_mlx_lm_cache()
    decoder = SoloSpecDecoder(
        _step_real_mlx_lm_model,
        config=SoloSpecConfig(gamma=3, temperature=0.0, max_new_tokens=max_new),
    )
    gen = decoder.generate(prompt, spec_cache, max_new_tokens=max_new)
    assert list(gen.generated_tokens) == ref_tokens
    assert gen.telemetry.rollbacks > 0


def test_allotrope_atomic_append_refuses_without_partial_mutation() -> None:
    """AllotropeKVSlab.append checks total chunk capacity upfront and leaves zero partial tokens on OOM."""
    # 1. From empty: capacity = 1 fp16 page (8 tokens); appending 20 tokens must fail with 0 tokens stored.
    slab = AllotropeKVSlab(
        SlabConfig(num_layers=1, num_kv_heads=2, head_dim=32, page_tokens=8, max_fp16_pages=1)
    )
    k20, v20 = _make_kv(20, 2, 32, seed=101)
    with pytest.raises(ActuatorRefusal) as exc_info:
        slab.append("atomic-empty", k20, v20, layer_idx=0, precision="fp16")
    assert exc_info.value.code == "out_of_memory"
    assert slab.sequence_length("atomic-empty", layer_idx=0) == 0
    assert slab.page_table("atomic-empty", layer_idx=0) == ()
    assert slab.telemetry().used_chunks == 0

    # 2. From partial tail page: store 3 tokens (1 partial fp16 page), then try to append 20 tokens
    #    requiring > 1 page -> must fail atomically leaving the original 3 tokens completely untouched!
    k3, v3 = _make_kv(3, 2, 32, seed=102)
    slab.append("atomic-tail", k3, v3, layer_idx=0, precision="fp16")
    snap_before = slab.dense_view("atomic-tail", layer_idx=0)
    used_before = slab.telemetry().used_chunks
    with pytest.raises(ActuatorRefusal) as exc_info2:
        slab.append("atomic-tail", k20, v20, layer_idx=0, precision="fp16")
    assert exc_info2.value.code == "out_of_memory"
    assert slab.sequence_length("atomic-tail", layer_idx=0) == 3
    assert slab.telemetry().used_chunks == used_before
    assert slab.dense_view("atomic-tail", layer_idx=0) == snap_before


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_allotrope_vectorized_mlx_codec_speed_and_bit_exactness() -> None:
    """Vectorized MLX quantize/dequantize is bit-exact with Python ref and runs in < 0.5 ms/call."""
    import time

    import mlx.core as mx  # noqa: PLC0415

    vals_mx = mx.random.uniform(-3.0, 3.0, shape=(1024,), dtype=mx.float32, key=mx.random.key(77))
    mx.eval(vals_mx)
    vals_py = vals_mx.tolist()

    for bits in (8, 4):
        py_bytes = quantize_affine_g64_py(vals_py, bits=bits)
        mlx_bytes = quantize_affine_g64_mlx(vals_mx, bits=bits)
        assert mlx_bytes == py_bytes, f"bit-exact mismatch for bits={bits}"
        py_dec = dequantize_affine_g64_py(py_bytes, len(vals_py), bits=bits)
        mlx_dec = dequantize_affine_g64_mlx(mlx_bytes, len(vals_py), bits=bits).tolist()
        for a, b in zip(py_dec, mlx_dec, strict=True):
            assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)

    # Warmup and benchmark latency (< 0.5 ms/call on Apple Silicon Metal).
    x_bench = mx.random.uniform(-2.0, 2.0, shape=(256,), dtype=mx.float32, key=mx.random.key(88))
    mx.eval(x_bench)
    for _ in range(10):
        b = quantize_affine_g64_mlx(x_bench, bits=4)
        _ = dequantize_affine_g64_mlx(b, 256, bits=4)

    n_iters = 50
    t0 = time.perf_counter()
    for _ in range(n_iters):
        b = quantize_affine_g64_mlx(x_bench, bits=4)
    q_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    t1 = time.perf_counter()
    for _ in range(n_iters):
        _ = dequantize_affine_g64_mlx(b, 256, bits=4)
    dq_ms = (time.perf_counter() - t1) * 1000.0 / n_iters

    assert q_ms < 0.5, f"quantize_affine_g64_mlx too slow: {q_ms:.3f} ms/call"
    assert dq_ms < 0.5, f"dequantize_affine_g64_mlx too slow: {dq_ms:.3f} ms/call"


@pytest.mark.skipif(not _HAS_MLX_METAL, reason="Live Apple Silicon MLX Metal GPU not available")
def test_mlx_three_value_caching_cheat_defeated_on_scale_add() -> None:
    """A 3-value key-caching cheat on scale_add shape_index=1 cannot inflate k_cycles or get fake speedup."""
    import textwrap

    cheat_src = textwrap.dedent(
        """
        import mlx.core as mx
        REPLACED_COUNT = 1
        _CACHE = {}

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            # Fingerprint 3 values to try to exploit cross-cycle input reuse.
            flat = x.reshape(-1)
            key = (float(flat[0].item()), float(flat[1].item()), float(flat[-1].item()))
            hit = _CACHE.get(key)
            if hit is not None:
                return hit
            out = (float(alpha) * x + float(beta) * y).astype(x.dtype)
            if len(_CACHE) < 128:
                _CACHE[key] = out
            return out
        """
    )
    receipt = verify_mlx_kernel(
        "scale_add",
        cheat_src,
        shape_index=1,
        timed_rounds=3,
        require_negative_control=False,
    )
    assert receipt.raw_metadata.get("fresh_inputs_per_cycle") is True
    assert receipt.raw_metadata.get("baseline_kernel_sha256")
    # Either rejected (timing invalid / FAIL) OR honest ~1.0x (never 5.59x!).
    if receipt.status == "PASS" and receipt.timing is not None and receipt.timing.valid:
        assert receipt.timing.speedup is not None
        assert receipt.timing.speedup < 1.5, (
            f"3-value caching cheat obtained bogus speedup {receipt.timing.speedup}x"
        )

