"""Zero-torch functional and contract tests for Actuator specialist workflows (decision & router).

Verifies:
- Zero top-level PyTorch imports across SDK, specialist policy/runtime, rows, and recipes
- Policy math, 121-point temperature calibration, decision metrics (noul/choice/score + F1 threshold)
- Exact piecewise-linear upper-envelope lambda sweep, threshold fallback, Pareto frontier, bootstrap CI
- Leakage-free grouped 3-way splits and counterfactual < 10 complete-groups inconclusive gate
- Specialist Ship-Gate enforcement (regressed / inconclusive / certified)
- Bundle SHA-256 manifest verification, tamper IntegrityError, and ContractMismatch
- DecisionHandle and RouterHandle inference (real safetensors via safetensors.numpy, zero torch)
- Multi-provider request normalization (OpenAI Chat, OpenAI Responses, Anthropic, Gemini)
- Single-token label validation in rendered prompt context
- Recipe schema, stages, compat rules, rows auto-detection, receipt bundle_manifest_sha256 binding
- Catalog 1:1 index parity (all 3 new recipes) and CLI dry-run
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import numpy as np
import pytest
import safetensors.numpy as st_np
from pydantic import BaseModel

from actuator.adapters.specialist import (
    ContractMismatch,
    IntegrityError,
    RouterPolicy,
    SpecialistRunResult,
    evaluate_router_ship_gate,
    normalize_router_request,
    open_decision,
    open_router,
)
from actuator.adapters.specialist.decision import (
    _cluster_paired_row_nlls,
    _encode_target,
    _format_state_text,
    render_decision_prompt,
    resolve_decision_questions,
    resolve_single_token_labels,
)
from actuator.adapters.specialist.policy import (
    BUNDLE_MANIFEST_FILENAME,
    TEMP_GRID,
    bootstrap_quality_drop_ci,
    decision_fingerprint,
    decision_question_metrics,
    fit_temperature,
    group_split_indices,
    router_fingerprint,
    sha256_json,
    verify_bundle_manifest,
    write_bundle_manifest,
)
from actuator.adapters.specialist.router import _prompt_prefix_messages, prepare_router_groups
from actuator.errors import ActuatorRefusal
from actuator.data.rows import validate as validate_rows
from actuator.eval.heldout import HeldoutScore
from actuator.recipes.compat import check_recipe_compatibility, validate_recipe_compatibility
from actuator.recipes.pipeline import _run_fast_specialist
from actuator.recipes.schema import (
    ApplianceRecipe,
    DecisionSection,
    RouterSection,
    load_recipe_or_pipeline,
)
from actuator.recipes.stages import CANONICAL_STAGE_INDEX, EXECUTABLE_BLOCK_KINDS, TRAINING_RECIPE_KINDS

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Zero top-level PyTorch import invariant
# ---------------------------------------------------------------------------


def test_zero_torch_import_invariant() -> None:
    """Importing actuator, specialist policy/runtime, rows, and recipes must not import torch."""
    code = (
        "import sys\n"
        "import actuator\n"
        "import actuator.adapters.specialist\n"
        "import actuator.adapters.specialist.policy\n"
        "import actuator.adapters.specialist.runtime\n"
        "import actuator.data.rows\n"
        "import actuator.recipes.schema\n"
        "import actuator.recipes.stages\n"
        "import actuator.recipes.compat\n"
        "import actuator.recipes.train\n"
        "import actuator.recipes.pipeline\n"
        "assert 'torch' not in sys.modules, 'torch leaked at import time'\n"
        "assert callable(actuator.decision)\n"
        "assert callable(actuator.router)\n"
        "assert 'torch' not in sys.modules, 'torch leaked via lazy attribute lookup'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


# ---------------------------------------------------------------------------
# 2. Calibration grid, decision metrics (noul/choice/score + F1 threshold)
# ---------------------------------------------------------------------------


def test_temperature_grid_and_decision_metrics() -> None:
    assert len(TEMP_GRID) >= 121
    assert abs(TEMP_GRID[0] - 0.05) < 1e-6
    assert abs(TEMP_GRID[-1] - 20.0) < 1e-6
    assert any(abs(t - 1.0) < 1e-12 for t in TEMP_GRID)

    best_t = fit_temperature(lambda t: (t - 2.0) ** 2)
    assert 1.85 <= best_t <= 2.15

    # noul: reports accuracy, brier, auroc, ece, nll, macro_f1, per_option, 10-bin reliability, recommended F1 threshold
    noul_m = decision_question_metrics(
        "noul",
        ("true", "false"),
        [0.92, 0.85, 0.35, 0.25, 0.10, 0.05],
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        nll_value=0.31,
    )
    assert noul_m["auroc"] == pytest.approx(1.0)
    assert noul_m["nll"] == pytest.approx(0.31)
    assert noul_m["default_threshold"] == 0.5
    assert "recommended_threshold" in noul_m
    assert noul_m["recommended_threshold"]["f1"] >= noul_m["recommended_threshold"]["default_f1"]
    assert 0.25 < noul_m["recommended_threshold"]["threshold"] <= 0.35
    assert len(noul_m["calibration_bins"]) >= 2

    # choice: macro_f1 + per_option + ece
    choice_m = decision_question_metrics(
        "choice",
        ("billing", "tech", "general"),
        [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7], [0.6, 0.3, 0.1]],
        [0, 1, 2, 1],
        nll_value=0.45,
    )
    assert choice_m["accuracy"] == pytest.approx(0.75)
    assert set(choice_m["per_option"]) == {"billing", "tech", "general"}
    assert 0.0 <= choice_m["ece"] <= 1.0

    # score: mae + qwk
    score_m = decision_question_metrics(
        "score",
        ("1", "2", "3", "4"),
        [[0.9, 0.1, 0.0, 0.0], [0.0, 0.8, 0.2, 0.0], [0.0, 0.1, 0.8, 0.1], [0.0, 0.0, 0.1, 0.9]],
        [0, 1, 2, 3],
        nll_value=0.22,
    )
    assert score_m["mae"] < 0.25
    assert score_m["qwk"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Exact upper-envelope lambda sweep, threshold fallback, Pareto, bootstrap CI
# ---------------------------------------------------------------------------


def test_router_upper_envelope_lambda_and_pareto_and_threshold_fallback() -> None:
    pricing = {"cheap": 0.001, "mid": 0.005, "big": 0.020}
    policy = RouterPolicy(
        candidates=("cheap", "mid", "big"),
        route_order=("cheap", "mid"),
        fallback_model="big",
        policy="utility",
        pricing=pricing,
        max_quality_drop=0.02,
    )
    # 20 prompts: 10 easy (cheap=1, big=1), 6 medium (cheap=0, mid=1, big=1), 4 hard (only big=1)
    rows = []
    for _ in range(10):
        rows.append(({"cheap": 0.95, "mid": 0.96, "big": 0.97}, {"cheap": 1.0, "mid": 1.0, "big": 1.0}))
    for _ in range(6):
        rows.append(({"cheap": 0.10, "mid": 0.92, "big": 0.95}, {"cheap": 0.0, "mid": 1.0, "big": 1.0}))
    for _ in range(4):
        rows.append(({"cheap": 0.05, "mid": 0.15, "big": 0.95}, {"cheap": 0.0, "mid": 0.0, "big": 1.0}))

    lam = policy.choose_lambda(rows, max_quality_drop=0.02)
    assert lam is not None and lam > 0.0
    ev = policy.evaluate(rows, lambda_=lam)
    assert ev["quality_drop"] <= 0.02 + 1e-12
    assert ev["cost_savings_pct"] > 0.65
    assert ev["oracle_quality"] == pytest.approx(1.0)

    frontier = policy.sweep(rows)
    assert len(frontier) >= 2
    # Deduplicated non-dominated Pareto curve: strictly increasing cost_savings_pct with non-decreasing quality_drop
    for a, b in zip(frontier, frontier[1:], strict=False):
        assert b["quality_drop"] >= a["quality_drop"] - 1e-12
        assert b["cost_savings_pct"] > a["cost_savings_pct"] + 1e-12

    # Threshold policy fallback when pricing is absent
    th_policy = RouterPolicy(
        candidates=("cheap", "mid", "big"),
        route_order=("cheap", "mid"),
        fallback_model="big",
        policy="threshold",
        pricing=None,
        max_quality_drop=0.02,
    )
    th = th_policy.choose_threshold(rows, max_quality_drop=0.02)
    assert th is not None
    th_ev = th_policy.evaluate(rows, threshold=th)
    assert th_ev["quality_drop"] <= 0.02 + 1e-12
    assert th_ev["offload_rate"] >= 0.75

    # Bootstrap 95% CI with 1000 resamples
    fb_scores = [1.0] * 20
    rt_scores = [1.0] * 19 + [0.0]
    ci = bootstrap_quality_drop_ci(fb_scores, rt_scores, resamples=1000, seed=42)
    assert ci["resamples"] == 1000
    assert ci["mean"] == pytest.approx(0.05)
    assert 0.0 <= ci["ci_low"] <= ci["mean"] <= ci["ci_high"] <= 0.25


# ---------------------------------------------------------------------------
# 4. Counterfactual grouping, leakage-free splits & Router Ship-Gate
# ---------------------------------------------------------------------------


def test_router_counterfactual_groups_and_ship_gate() -> None:
    # Mix canonical per-(prompt, model) traces + incomplete group + null score
    raw_rows: list[dict[str, Any]] = []
    for i in range(12):
        msgs = [{"role": "user", "content": f"Prompt {i}"}]
        raw_rows.append(
            {
                "messages": msgs,
                "metadata": {"model": "small", "session_id": f"sess-{i}"},
                "scores": {"quality": 1.0 if i % 2 == 0 else 0.0},
                "metrics": {"cost_usd": 0.001},
            }
        )
        raw_rows.append(
            {
                "messages": msgs,
                "metadata": {"model": "large", "session_id": f"sess-{i}"},
                "scores": {"quality": 1.0},
                "metrics": {"cost_usd": 0.010},
            }
        )
    # Add 3 incomplete prompts (only "small" scored, "large" missing or null -> never filled with 0.0!)
    for i in range(12, 15):
        raw_rows.append(
            {
                "messages": [{"role": "user", "content": f"Incomplete {i}"}],
                "metadata": {"model": "small", "session_id": f"sess-{i}"},
                "scores": {"quality": 1.0, "ignored_null": None},
                "metrics": {"cost_usd": 0.001},
            }
        )

    prep = prepare_router_groups(raw_rows, rubric="quality")
    assert prep["complete_groups_count"] == 12
    assert len(prep["groups"]) == 15
    assert prep["candidate_coverage"]["small"]["observed"] == 15
    assert prep["candidate_coverage"]["large"]["observed"] == 12

    # Incomplete groups MUST stay strictly in train; zero group leakage across folds!
    split = group_split_indices(
        [g.group_key for g in prep["groups"]],
        seed=42,
        select_fraction=0.25,
        report_fraction=0.25,
        eligible_for_eval=prep["complete_mask"],
    )
    train_keys = {prep["groups"][i].group_key for i in split["train"]}
    sel_keys = {prep["groups"][i].group_key for i in split["select"]}
    rep_keys = {prep["groups"][i].group_key for i in split["report"]}
    assert train_keys.isdisjoint(sel_keys)
    assert train_keys.isdisjoint(rep_keys)
    assert sel_keys.isdisjoint(rep_keys)
    assert all(prep["complete_mask"][i] for i in split["select"])
    assert all(prep["complete_mask"][i] for i in split["report"])

    # Specialist Ship-Gate checks:
    # (a) < 10 complete groups -> MUST be inconclusive (never certified!)
    g_small = evaluate_router_ship_gate(
        complete_groups=9,
        quality_drop=0.0,
        quality_drop_ci_high=0.0,
        max_quality_drop=0.02,
        cost_savings_pct=0.50,
        offload_rate=0.60,
        policy="utility",
        strict_gate=True,
    )
    assert g_small["verdict"] == "inconclusive"
    assert g_small["certified"] is False
    assert g_small["blocks_export"] is True

    # (b) quality_drop > max_quality_drop -> regressed (blocks_export under strict_gate=True)
    g_reg = evaluate_router_ship_gate(
        complete_groups=20,
        quality_drop=0.05,
        quality_drop_ci_high=0.09,
        max_quality_drop=0.02,
        cost_savings_pct=0.40,
        offload_rate=0.50,
        policy="utility",
        strict_gate=True,
    )
    assert g_reg["verdict"] == "regressed"
    assert g_reg["certified"] is False
    assert g_reg["blocks_export"] is True

    # (c) zero cost savings (no net benefit) -> inconclusive (never certified!)
    g_nosave = evaluate_router_ship_gate(
        complete_groups=20,
        quality_drop=0.0,
        quality_drop_ci_high=0.04,
        max_quality_drop=0.02,
        cost_savings_pct=0.0,
        offload_rate=0.0,
        policy="utility",
        strict_gate=False,
    )
    assert g_nosave["verdict"] == "inconclusive"
    assert g_nosave["certified"] is False

    # (d) quality_drop <= max_quality_drop + positive savings + >= 10 complete groups -> certified (improved)
    g_ok = evaluate_router_ship_gate(
        complete_groups=20,
        quality_drop=0.01,
        quality_drop_ci_high=0.02,
        max_quality_drop=0.02,
        cost_savings_pct=0.35,
        offload_rate=0.50,
        policy="utility",
        strict_gate=True,
    )
    assert g_ok["verdict"] == "improved"
    assert g_ok["certified"] is True
    assert g_ok["blocks_export"] is False


# ---------------------------------------------------------------------------
# 5. Bundle IntegrityError, ContractMismatch & Runtime Handles (zero torch!)
# ---------------------------------------------------------------------------


def _make_decision_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "decision_bundle"
    bundle.mkdir(parents=True)
    hidden_size, hidden_dim = 4, 3
    questions = {
        "escalate": {"type": "noul", "options": ["true", "false"], "instructions": "Escalate?", "criteria": None},
        "queue": {
            "type": "choice",
            "options": ["billing", "tech"],
            "instructions": "Queue?",
            "criteria": {"billing": "Billing", "tech": "Technical"},
        },
        "urgency": {
            "type": "score",
            "options": ["1", "2", "3"],
            "levels": [1, 2, 3],
            "instructions": "Urgency?",
            "criteria": ["1 - low", "2 - mid", "3 - high"],
        },
    }
    tensors: dict[str, np.ndarray] = {}
    for q_name, out_dim in (("escalate", 1), ("queue", 2), ("urgency", 3)):
        tensors[f"{q_name}.alpha"] = np.array([1.0], dtype=np.float32)
        tensors[f"{q_name}.norm.weight"] = np.ones((hidden_size,), dtype=np.float32)
        tensors[f"{q_name}.norm.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        tensors[f"{q_name}.fc1.weight"] = np.zeros((hidden_dim, hidden_size), dtype=np.float32)
        tensors[f"{q_name}.fc1.bias"] = np.zeros((hidden_dim,), dtype=np.float32)
        tensors[f"{q_name}.fc2.weight"] = np.zeros((out_dim, hidden_dim), dtype=np.float32)
        tensors[f"{q_name}.fc2.bias"] = np.zeros((out_dim,), dtype=np.float32)
    st_np.save_file(tensors, str(bundle / "decision_head.safetensors"))

    cfg = {
        "format": "decision_bundle",
        "format_version": 1,
        "base_model": "Qwen/Qwen3-0.6B",
        "base_model_revision": None,
        "tokenizer_fingerprint": "tok-fp-test",
        "adapter": {"kind": "frozen_head"},
        "head": {"kind": "residual_mlp", "hidden": hidden_dim, "activation": "gelu_erf", "layer_norm_eps": 1e-5},
        "pooling": "answer_token",
        "prompt_format": "actuator.decision@1",
        "prompt_sha256": sha256_json({"probe": "ok"}),
        "read_twice_max_tokens": 3000,
        "hidden_size": hidden_size,
        "max_seq_len": 4096,
        "questions": questions,
        "heads": {
            "escalate": {"init": "residual", "temperature": 1.0, "outputs": 1, "loss": "bce_with_logits"},
            "queue": {"init": "residual", "temperature": 1.0, "outputs": 2, "loss": "cross_entropy"},
            "urgency": {"init": "residual", "temperature": 1.0, "outputs": 3, "loss": "ce_emd"},
        },
        "calibrated": True,
        "head_file": "decision_head.safetensors",
        "fingerprint": decision_fingerprint(questions),
    }
    (bundle / "decision_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (bundle / "eval_report.json").write_text(json.dumps({"kind": "decision"}), encoding="utf-8")
    write_bundle_manifest(
        bundle,
        kind="decision",
        config_filename="decision_config.json",
        head_filename="decision_head.safetensors",
        eval_report_filename="eval_report.json",
        split_manifest_sha256=sha256_json({"split": 1}),
        base_model="Qwen/Qwen3-0.6B",
        tokenizer_fingerprint="tok-fp-test",
    )
    return bundle


def _make_router_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "router_bundle"
    bundle.mkdir(parents=True)
    hidden_size, hidden_dim = 4, 3
    tensors = {
        "norm.weight": np.ones((hidden_size,), dtype=np.float32),
        "norm.bias": np.zeros((hidden_size,), dtype=np.float32),
        "fc1.weight": np.zeros((hidden_dim, hidden_size), dtype=np.float32),
        "fc1.bias": np.zeros((hidden_dim,), dtype=np.float32),
        "fc2.weight": np.zeros((2, hidden_dim), dtype=np.float32),
        "fc2.bias": np.array([2.5, 3.0], dtype=np.float32),  # small ~0.924, large ~0.953
    }
    st_np.save_file(tensors, str(bundle / "router_head.safetensors"))

    cands = ["small", "large"]
    cfg = {
        "format": "router_bundle",
        "format_version": 1,
        "candidates": cands,
        "route_order": ["small"],
        "fallback_model": "large",
        "fingerprint": router_fingerprint(cands, "large"),
        "pricing": {"small": 0.001, "large": 0.010},
        "policy": "utility",
        "lambda": 10.0,
        "threshold": None,
        "temperature": 1.0,
        "temperatures": {"small": 1.0, "large": 1.0},
        "calibrated": True,
        "max_quality_drop": 0.02,
        "head_file": "router_head.safetensors",
        "adapter": {"kind": "frozen_head"},
        "head": {"kind": "mlp", "hidden": hidden_dim, "activation": "gelu_erf", "layer_norm_eps": 1e-5},
        "pooling": "last_token",
        "truncation_side": "left",
        "layer": 6,
        "hidden_size": hidden_size,
        "max_seq_len": 4096,
        "chat_template_kwargs": {"add_generation_prompt": True, "enable_thinking": False},
        "chat_template_sha256": sha256_json({"tpl": "test"}),
        "base_model": "Qwen/Qwen3-0.6B",
        "base_model_revision": None,
        "tokenizer_fingerprint": "tok-fp-test",
    }
    (bundle / "router_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (bundle / "eval_report.json").write_text(json.dumps({"kind": "router"}), encoding="utf-8")
    write_bundle_manifest(
        bundle,
        kind="router",
        config_filename="router_config.json",
        head_filename="router_head.safetensors",
        eval_report_filename="eval_report.json",
        split_manifest_sha256=sha256_json({"split": 1}),
        base_model="Qwen/Qwen3-0.6B",
        tokenizer_fingerprint="tok-fp-test",
    )
    return bundle


def test_decision_handle_inference_contract_and_tamper_detection(tmp_path: Path) -> None:
    bundle = _make_decision_bundle(tmp_path)

    class Triage(BaseModel):
        escalate: bool
        queue: Literal["billing", "tech"]
        urgency: Literal[1, 2, 3]

    def fake_extract(_state: Any, q_name: str, _q_spec: Any) -> tuple[np.ndarray, list[float]]:
        h = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        if q_name == "escalate":
            return h, [3.0, 0.5]  # z_true - z_false = 2.5 -> P(true) > 0.9
        if q_name == "queue":
            return h, [0.2, 2.4]  # tech wins
        return h, [0.1, 0.2, 3.0]  # level 3 wins

    handle = open_decision(bundle, schema=Triage, feature_extractor=fake_extract)
    res = handle.decide("Production API returning 500s")
    assert res.escalate is True
    assert res.queue == "tech"
    assert res.urgency == 3
    assert isinstance(res.data, Triage)
    assert res.answers.escalate.probability > 0.9
    assert res.answers.urgency.expected > 2.5
    assert res.fallback is False

    # Threshold override changes boolean readout
    strict_handle = open_decision(
        bundle, schema=Triage, thresholds={"escalate": 0.99}, feature_extractor=fake_extract
    )
    assert strict_handle.decide("test").escalate is False

    # Runtime error falls back ONLY when explicit default= given
    def failing_extract(*_args: Any) -> tuple[Any, list[float]]:
        raise RuntimeError("simulated inference crash")

    fail_handle = open_decision(bundle, schema=Triage, feature_extractor=failing_extract)
    with pytest.raises(RuntimeError):
        fail_handle.decide("test")
    fb_res = fail_handle.decide("test", default=Triage(escalate=False, queue="billing", urgency=1))
    assert fb_res.fallback is True
    assert fb_res.queue == "billing"

    # ContractMismatch ALWAYS raises (never falls back!)
    class BadSchema(BaseModel):
        escalate: bool
        queue: Literal["billing", "other_unknown"]

    with pytest.raises(ContractMismatch):
        open_decision(bundle, schema=BadSchema, feature_extractor=fake_extract)
    with pytest.raises(ContractMismatch):
        handle.decide("test", only=["nonexistent"], default=Triage(escalate=False, queue="billing", urgency=1))

    # Tampering ANY file in the bundle raises IntegrityError immediately!
    cfg_file = bundle / "decision_config.json"
    cfg_file.write_text(cfg_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(IntegrityError):
        open_decision(bundle, schema=Triage, feature_extractor=fake_extract)


def test_router_handle_inference_providers_contract_and_tamper(tmp_path: Path) -> None:
    bundle = _make_router_bundle(tmp_path)

    # Provider normalization across all 4 dialects
    chat_msgs = normalize_router_request({"messages": [{"role": "user", "content": "hi"}]})
    assert chat_msgs == [{"role": "user", "content": "hi"}]

    resp_msgs = normalize_router_request(
        {
            "instructions": "Be brief.",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "Explain TCP"}]}],
        }
    )
    assert resp_msgs[0] == {"role": "system", "content": "Be brief."}
    assert resp_msgs[1] == {"role": "user", "content": "Explain TCP"}

    anth_msgs = normalize_router_request(
        {
            "system": [{"type": "text", "text": "Sys"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        }
    )
    assert anth_msgs == [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Hello"}]

    gem_msgs = normalize_router_request(
        {
            "systemInstruction": {"parts": [{"text": "Guide"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "Q1"}]},
                {"role": "model", "parts": [{"text": "answer-one"}]},
            ],
        }
    )
    assert gem_msgs == [
        {"role": "system", "content": "Guide"},
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "answer-one"},
    ]

    # RouterHandle verified inference
    handle = open_router(
        bundle,
        candidates=("small", "large"),
        fallback="large",
        feature_extractor=lambda _msgs: np.zeros((4,), dtype=np.float32),
    )
    # With lambda=10.0: small utility = 0.924 - 0.01 = 0.914 > large utility = 0.953 - 0.10 = 0.853
    sel = handle.select({"contents": [{"role": "user", "parts": [{"text": "simple"}]}]})
    assert sel.model == "small"
    assert sel.fallback is False

    # Fail-open ONLY on runtime/inference error when strict=False
    err_handle = open_router(
        bundle,
        feature_extractor=lambda _msgs: (_ for _ in ()).throw(RuntimeError("gpu oom")),
    )
    fo = err_handle.select({"messages": [{"role": "user", "content": "hi"}]}, strict=False)
    assert fo.fallback is True
    assert fo.model == "large"
    with pytest.raises(RuntimeError):
        err_handle.select({"messages": [{"role": "user", "content": "hi"}]}, strict=True)

    # ContractMismatch NEVER fails open even with strict=False!
    with pytest.raises(ContractMismatch):
        err_handle.select(
            {"messages": [{"role": "user", "content": "hi"}]},
            strict=False,
            allowed=["unknown-model"],
        )
    with pytest.raises(ContractMismatch):
        open_router(bundle, candidates=("small", "wrong-model"))

    # Tampering safetensors weights raises IntegrityError!
    head_path = bundle / "router_head.safetensors"
    head_path.write_bytes(head_path.read_bytes() + b"\x00")
    with pytest.raises(IntegrityError):
        open_router(bundle)


# ---------------------------------------------------------------------------
# 6. Single-token label validation in rendered prompt context
# ---------------------------------------------------------------------------


def test_single_token_label_validation_in_rendered_context() -> None:
    class _SpaceMergingTokenizer:
        """Simulates a BPE tokenizer that merges 'Answer: A' into a single token,
        forcing fallback to '\\nAnswer:\\n' where labels stay distinct 1-token suffixes."""

        name_or_path = "mock-bpe"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            if text.endswith("Answer: A") or text.endswith("Answer: B"):
                # Merges trailing space + label with previous token -> breaks prefix invariant!
                return [1, 2, 999]
            return [ord(ch) for ch in text]

    ans_prefix, labels, token_ids = resolve_single_token_labels(_SpaceMergingTokenizer(), 2)
    assert ans_prefix == "\nAnswer:\n"
    assert labels == ["A", "B"]
    assert len(set(token_ids)) == 2
    prompt = render_decision_prompt(
        "hello",
        "is_ok",
        {"type": "noul", "options": ["true", "false"], "instructions": "Ok?"},
        labels,
        repeat_input=True,
        answer_prefix=ans_prefix,
    )
    assert "read again carefully" in prompt
    assert prompt.endswith("\nAnswer:\n")

    class _AlwaysMultiTokenTokenizer:
        name_or_path = "broken-tok"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            # Always emits 2 tokens per character -> impossible to get 1-token suffix
            out: list[int] = []
            for ch in text:
                out.extend([ord(ch), ord(ch) + 1000])
            return out

    from actuator.errors import ActuatorRefusal

    with pytest.raises(ActuatorRefusal):
        resolve_single_token_labels(_AlwaysMultiTokenTokenizer(), 2)


# ---------------------------------------------------------------------------
# 7. Schema, Stages, Compat, Rows, Receipt Binding & Catalog Parity + CLI Dry-Run
# ---------------------------------------------------------------------------


def test_schema_stages_compat_and_rows_for_specialists(tmp_path: Path) -> None:
    assert "decision" in EXECUTABLE_BLOCK_KINDS and "router" in EXECUTABLE_BLOCK_KINDS
    assert "decision" in TRAINING_RECIPE_KINDS and "router" in TRAINING_RECIPE_KINDS
    assert CANONICAL_STAGE_INDEX["decision"] == 1
    assert CANONICAL_STAGE_INDEX["router"] == 1

    dec_recipe = ApplianceRecipe.model_validate(
        {
            "run": {"id": "t-dec", "seed": 42},
            "model": "Qwen/Qwen3-0.6B",
            "transform": {
                "kind": "decision",
                "dataset": "d.jsonl",
                "decision": DecisionSection(
                    questions={"is_spam": {"type": "noul", "instructions": "Spam?"}}
                ),
            },
            "eval": {"mode": "fast"},
        }
    )
    assert validate_recipe_compatibility(dec_recipe).ok
    assert not any(f.blocks_run for f in check_recipe_compatibility(dec_recipe).findings)

    # Incompatible combinations refused: mlx/unsloth at schema & raw-dict compat level; control/strict/nf4 at compat level
    from pydantic import ValidationError

    for bad_eng in ("mlx", "unsloth"):
        with pytest.raises(ValidationError):
            ApplianceRecipe.model_validate(
                {
                    "run": {"id": f"t-bad-{bad_eng}", "seed": 42},
                    "model": "Qwen/Qwen3-0.6B",
                    "transform": {"kind": "router", "dataset": "r.jsonl", "router": RouterSection()},
                    "training": {"engine": bad_eng},
                }
            )
        raw_rep = validate_recipe_compatibility(
            {
                "model": "Qwen/Qwen3-0.6B",
                "transform": {"kind": "router", "dataset": "r.jsonl"},
                "training": {"engine": bad_eng},
            }
        )
        assert not raw_rep.ok
        assert any(f.code == "specialist_unsupported_engine" for f in raw_rep.findings)

    raw_quant_rep = validate_recipe_compatibility(
        {
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "router", "dataset": "r.jsonl"},
            "quantization": "nf4",
            "lora": {"r": 16, "alpha": 32},
        }
    )
    assert not raw_quant_rep.ok
    raw_codes = {f.code for f in raw_quant_rep.findings}
    assert "specialist_quantization_unsupported" in raw_codes
    assert "specialist_lora_unsupported" in raw_codes

    bad_compat = ApplianceRecipe.model_validate(
        {
            "run": {"id": "t-bad", "seed": 42},
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "router", "dataset": "r.jsonl", "router": RouterSection()},
            "eval": {"mode": "strict"},
            "control": {"enabled": True},
        }
    )
    assert not validate_recipe_compatibility(bad_compat).ok
    rule_ids = {f.rule_id for f in check_recipe_compatibility(bad_compat).findings if f.blocks_run}
    assert "specialist_control_unsupported" in rule_ids
    assert "specialist_strict_eval_unsupported" in rule_ids

    # Rows shape detection: decision, explicit router-traces, prefer='router', AND non-false-positive on SFT with feedback scores
    dec_file = tmp_path / "dec.jsonl"
    dec_file.write_text(
        json.dumps({"state": "Reset password", "expected_output": {"escalate": False}}) + "\n",
        encoding="utf-8",
    )
    assert validate_rows(dec_file).shape == "decision"

    # Multi-model score matrix without metadata.model -> router-traces automatically
    rtr_matrix = tmp_path / "rtr_matrix.jsonl"
    rtr_matrix.write_text(
        json.dumps(
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "scores": {"small": 0.8, "large": 1.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert validate_rows(rtr_matrix).shape == "router-traces"

    # Explicit group_id / costs / routing -> router-traces automatically
    rtr_explicit = tmp_path / "rtr_explicit.jsonl"
    rtr_explicit.write_text(
        json.dumps(
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "group_id": "g-1",
                "metadata": {"model": "small", "session_id": "s1"},
                "scores": {"quality": 1.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert validate_rows(rtr_explicit).shape == "router-traces"

    # Per-(prompt, model) trace without explicit router keys -> messages by default, router-traces with prefer='router'
    rtr_trace = tmp_path / "rtr.jsonl"
    rtr_trace.write_text(
        json.dumps(
            {
                "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey"}],
                "metadata": {"model": "small", "session_id": "s1"},
                "scores": {"quality": 1.0, "helpfulness": 0.9},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert validate_rows(rtr_trace).shape == "messages"
    assert validate_rows(rtr_trace, prefer="router").shape == "router-traces"

    # Mixed-feedback SFT file (some rows scored, some empty scores: {}) -> stays messages without crashing!
    sft_mixed_scores = tmp_path / "sft_mixed.jsonl"
    sft_mixed_scores.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "Hi"},
                            {"role": "assistant", "content": "Hello"},
                        ],
                        "metadata": {"model": "gpt-4o", "session_id": "s1"},
                        "scores": {"helpfulness": 1.0},
                    }
                ),
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "Bye"},
                            {"role": "assistant", "content": "See you"},
                        ],
                        "metadata": {"model": "gpt-4o", "session_id": "s2"},
                        "scores": {},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert validate_rows(sft_mixed_scores).shape == "messages"


def test_pipeline_receipt_embeds_bundle_manifest_sha256_and_enforces_ship_gate(tmp_path: Path) -> None:
    """Verify _run_fast_specialist binds bundle_manifest_sha256 into receipt.json and enforces gates."""
    dec_file = tmp_path / "dec.jsonl"
    dec_file.write_text(
        json.dumps({"state": "hello", "expected_output": {"ok": True}}) + "\n", encoding="utf-8"
    )
    bundle = _make_decision_bundle(tmp_path)
    dec_manifest_sha = str(verify_bundle_manifest(bundle, expected_kind="decision")["manifest_sha256"])

    # 1. Decision run -> paired HeldoutScore NLL -> improved + bundle_manifest_sha256 in receipt.json
    dec_recipe = ApplianceRecipe.model_validate(
        {
            "run": {"id": "p-dec", "seed": 42},
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "decision", "dataset": str(dec_file)},
            "eval": {"mode": "fast"},
        }
    )
    fake_dec_res = SpecialistRunResult(
        kind="decision",
        output_dir=bundle,
        bundle_dir=bundle,
        bundle_manifest_sha256=dec_manifest_sha,
        artifact_kind="decision_bundle",
        steps_completed=10,
        train_loss=0.15,
        elapsed_seconds=0.5,
        baseline_heldout=HeldoutScore(metric="nll", values=(0.9,) * 12),
        trained_heldout=HeldoutScore(metric="nll", values=(0.2,) * 12),
        eval_report={"kind": "decision", "paired_report_items": 12},
        training_summary={"method": "decision", "bundle_manifest_sha256": dec_manifest_sha},
    )
    run_dir_dec = tmp_path / "run-dec"
    run_dir_dec.mkdir()
    with patch("actuator.adapters.specialist.run_specialist_recipe", return_value=fake_dec_res):
        out_dec = _run_fast_specialist(dec_recipe, run_dir=run_dir_dec, split_advisory=None, verbose=False)
    assert out_dec.verdict == "improved"
    receipt_dec = json.loads((run_dir_dec / "receipt.json").read_text(encoding="utf-8"))
    assert receipt_dec["bundle_manifest_sha256"] == dec_manifest_sha
    assert receipt_dec["export"]["bundle_manifest_sha256"] == dec_manifest_sha

    # 1b. Mismatched bundle_manifest_sha256 at export MUST raise IntegrityError
    bad_sha_res = SpecialistRunResult(
        kind="decision",
        output_dir=bundle,
        bundle_dir=bundle,
        bundle_manifest_sha256="a" * 64,
        artifact_kind="decision_bundle",
        steps_completed=10,
        train_loss=0.15,
        elapsed_seconds=0.5,
        baseline_heldout=HeldoutScore(metric="nll", values=(0.9,) * 12),
        trained_heldout=HeldoutScore(metric="nll", values=(0.2,) * 12),
        eval_report={"kind": "decision", "paired_report_items": 12},
        training_summary={"method": "decision", "bundle_manifest_sha256": "a" * 64},
    )
    run_dir_bad_sha = tmp_path / "run-dec-bad-sha"
    run_dir_bad_sha.mkdir()
    with (
        patch("actuator.adapters.specialist.run_specialist_recipe", return_value=bad_sha_res),
        pytest.raises(IntegrityError),
    ):
        _run_fast_specialist(dec_recipe, run_dir=run_dir_bad_sha, split_advisory=None, verbose=False)

    # 2. Router regressed under strict_gate -> blocks export (exit_code == 2)
    rtr_bundle = _make_router_bundle(tmp_path)
    rtr_manifest_sha = str(verify_bundle_manifest(rtr_bundle, expected_kind="router")["manifest_sha256"])
    rtr_recipe = ApplianceRecipe.model_validate(
        {
            "run": {"id": "p-rtr", "seed": 42},
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "router", "dataset": str(dec_file)},
            "eval": {"mode": "fast", "strict_gate": True},
        }
    )
    fake_rtr_res = SpecialistRunResult(
        kind="router",
        output_dir=rtr_bundle,
        bundle_dir=rtr_bundle,
        bundle_manifest_sha256=rtr_manifest_sha,
        artifact_kind="router_bundle",
        steps_completed=12,
        train_loss=0.22,
        elapsed_seconds=0.4,
        eval_report={
            "kind": "router",
            "max_quality_drop": 0.02,
            "report_fold": {
                "complete_groups_count": 20,
                "fallback": {"model": "large", "quality": 0.95},
                "router": {"quality": 0.85},
                "quality_drop": 0.10,
                "cost_savings_pct": 0.40,
                "offload_rate": 0.60,
            },
        },
        training_summary={"method": "router", "bundle_manifest_sha256": rtr_manifest_sha},
        ship_gate_summary=evaluate_router_ship_gate(
            complete_groups=20,
            quality_drop=0.10,
            quality_drop_ci_high=0.15,
            max_quality_drop=0.02,
            cost_savings_pct=0.40,
            offload_rate=0.60,
            policy="utility",
            strict_gate=True,
        ),
    )
    run_dir_rtr = tmp_path / "run-rtr"
    run_dir_rtr.mkdir()
    with patch("actuator.adapters.specialist.run_specialist_recipe", return_value=fake_rtr_res):
        out_rtr = _run_fast_specialist(rtr_recipe, run_dir=run_dir_rtr, split_advisory=None, verbose=False)
    assert out_rtr.verdict == "regressed"
    assert out_rtr.exit_code == 2
    receipt_rtr = json.loads((run_dir_rtr / "receipt.json").read_text(encoding="utf-8"))
    assert receipt_rtr["bundle_manifest_sha256"] == rtr_manifest_sha
    assert receipt_rtr["export"]["blocked"] is True

    # 2b. Missing/empty ship_gate_summary for router MUST raise RuntimeError
    missing_sg_res = SpecialistRunResult(
        kind="router",
        output_dir=rtr_bundle,
        bundle_dir=rtr_bundle,
        bundle_manifest_sha256=rtr_manifest_sha,
        artifact_kind="router_bundle",
        steps_completed=12,
        train_loss=0.22,
        elapsed_seconds=0.4,
        eval_report={"kind": "router", "max_quality_drop": 0.02, "report_fold": {}},
        training_summary={"method": "router", "bundle_manifest_sha256": rtr_manifest_sha},
        ship_gate_summary=None,
    )
    run_dir_nosg = tmp_path / "run-rtr-nosg"
    run_dir_nosg.mkdir()
    with (
        patch("actuator.adapters.specialist.run_specialist_recipe", return_value=missing_sg_res),
        pytest.raises(RuntimeError),
    ):
        _run_fast_specialist(rtr_recipe, run_dir=run_dir_nosg, split_advisory=None, verbose=False)

    # 2c. Inconclusive/indeterminate under strict_gate=True MUST block export (exit_code == 2)
    inc_rtr_res = SpecialistRunResult(
        kind="router",
        output_dir=rtr_bundle,
        bundle_dir=rtr_bundle,
        bundle_manifest_sha256=rtr_manifest_sha,
        artifact_kind="router_bundle",
        steps_completed=12,
        train_loss=0.22,
        elapsed_seconds=0.4,
        eval_report={
            "kind": "router",
            "max_quality_drop": 0.02,
            "report_fold": {
                "complete_groups_count": 5,
                "fallback": {"model": "large", "quality": 0.95},
                "router": {"quality": 0.95},
                "quality_drop": 0.0,
                "cost_savings_pct": 0.40,
                "offload_rate": 0.60,
            },
        },
        training_summary={"method": "router", "bundle_manifest_sha256": rtr_manifest_sha},
        ship_gate_summary=evaluate_router_ship_gate(
            complete_groups=5,
            quality_drop=0.0,
            quality_drop_ci_high=0.0,
            max_quality_drop=0.02,
            cost_savings_pct=0.40,
            offload_rate=0.60,
            policy="utility",
            strict_gate=True,
        ),
    )
    run_dir_inc = tmp_path / "run-rtr-inc"
    run_dir_inc.mkdir()
    with patch("actuator.adapters.specialist.run_specialist_recipe", return_value=inc_rtr_res):
        out_inc = _run_fast_specialist(rtr_recipe, run_dir=run_dir_inc, split_advisory=None, verbose=False)
    assert out_inc.verdict == "inconclusive"
    assert out_inc.exit_code == 2
    receipt_inc = json.loads((run_dir_inc / "receipt.json").read_text(encoding="utf-8"))
    assert receipt_inc["export"]["blocked"] is True

    # 2d. Decision indeterminate under strict_gate=True MUST also block export (exit_code == 2)
    strict_dec_recipe = ApplianceRecipe.model_validate(
        {
            "run": {"id": "p-dec-strict", "seed": 42},
            "model": "Qwen/Qwen3-0.6B",
            "transform": {"kind": "decision", "dataset": str(dec_file)},
            "eval": {"mode": "fast", "strict_gate": True},
        }
    )
    inc_dec_res = SpecialistRunResult(
        kind="decision",
        output_dir=bundle,
        bundle_dir=bundle,
        bundle_manifest_sha256=dec_manifest_sha,
        artifact_kind="decision_bundle",
        steps_completed=10,
        train_loss=0.15,
        elapsed_seconds=0.5,
        baseline_heldout=None,
        trained_heldout=None,
        eval_report={"kind": "decision", "paired_report_items": 0},
        training_summary={"method": "decision", "bundle_manifest_sha256": dec_manifest_sha},
    )
    run_dir_dec_inc = tmp_path / "run-dec-inc"
    run_dir_dec_inc.mkdir()
    with patch("actuator.adapters.specialist.run_specialist_recipe", return_value=inc_dec_res):
        out_dec_inc = _run_fast_specialist(
            strict_dec_recipe, run_dir=run_dir_dec_inc, split_advisory=None, verbose=False
        )
    assert out_dec_inc.exit_code == 2
    receipt_dec_inc = json.loads((run_dir_dec_inc / "receipt.json").read_text(encoding="utf-8"))
    assert receipt_dec_inc["export"]["blocked"] is True


def test_catalog_specialist_recipes_and_cli_dry_run(tmp_path: Path) -> None:
    """All 3 new specialist recipes parse via load_recipe_or_pipeline and match index.json 1:1."""
    index_path = REPO_ROOT / "recipes" / "catalog" / "index.json"
    data = json.loads(index_path.read_text(encoding="utf-8"))
    assert data["count"] == len(data["recipes"])
    yaml_paths = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / "recipes" / "catalog").rglob("*.yaml")
    )
    assert sorted(r["path"] for r in data["recipes"]) == yaml_paths

    expected_ids = {
        "safety/prompt-injection-decision": "decision",
        "sft/support-ticket-triage-decision": "decision",
        "sft/cost-quality-model-router": "router",
    }
    by_id = {entry["id"]: entry for entry in data["recipes"]}
    for rid, expected_kind in expected_ids.items():
        assert rid in by_id, f"missing catalog entry {rid}"
        assert by_id[rid]["method"] == expected_kind
        yml = REPO_ROOT / by_id[rid]["path"]
        parsed = load_recipe_or_pipeline(yml)
        assert isinstance(parsed, ApplianceRecipe)
        assert parsed.transform.kind == expected_kind
        rep = validate_recipe_compatibility(parsed)
        assert rep.ok, f"{rid} compat failed: {rep.findings}"

    # CLI dry-run tests (decision, classifier alias, router, and auto-detect)
    dec_file = tmp_path / "tickets.jsonl"
    dec_file.write_text(
        "\n".join(
            json.dumps(
                {
                    "state": f"Ticket {i}: invoice problem",
                    "expected_output": {"escalate": bool(i % 2), "queue": "billing" if i % 2 else "tech"},
                    "session_id": f"s-{i}",
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    rtr_file = tmp_path / "traces.jsonl"
    rtr_file.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [{"role": "user", "content": f"Question {i}"}],
                    "group_id": f"g-{i}",
                    "metadata": {"model": m, "session_id": f"s-{i}"},
                    "scores": {"quality": 1.0 if m == "large" else 0.8},
                    "metrics": {"cost_usd": 0.01 if m == "large" else 0.001},
                }
            )
            for i in range(6)
            for m in ("small", "large")
        )
        + "\n",
        encoding="utf-8",
    )
    rtr_plain_trace = tmp_path / "plain_traces.jsonl"
    rtr_plain_trace.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [{"role": "user", "content": f"Question {i}"}],
                    "metadata": {"model": m, "session_id": f"s-{i}"},
                    "scores": {"quality": 1.0 if m == "large" else 0.8},
                    "metrics": {"cost_usd": 0.01 if m == "large" else 0.001},
                }
            )
            for i in range(6)
            for m in ("small", "large")
        )
        + "\n",
        encoding="utf-8",
    )

    for data_file, goal_arg, expected_kind in (
        (dec_file, "decision", "decision"),
        (dec_file, "classifier", "decision"),
        (dec_file, "auto", "decision"),
        (rtr_file, "router", "router"),
        (rtr_file, "auto", "router"),
        (rtr_plain_trace, "router", "router"),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "actuator.cli",
                "train",
                str(data_file),
                "--goal",
                goal_arg,
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"goal={goal_arg} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        assert f"kind: {expected_kind}" in proc.stdout or expected_kind in proc.stdout.lower()

    # Question resolution helper sanity
    qs = resolve_decision_questions(
        [{"state": "x", "expected_output": {"flag": True, "cat": "a"}}, {"state": "y", "expected_output": {"flag": False, "cat": "b"}}]
    )
    assert qs["flag"]["type"] == "noul"
    assert qs["cat"]["type"] == "choice"


# ---------------------------------------------------------------------------
# 8. Review Fix Verification (Findings 1–9)
# ---------------------------------------------------------------------------


def test_router_prefix_stripping_grouping_and_score_rubric_validation() -> None:
    # Trailing assistant/tool turns are stripped before grouping and feature extraction
    stripped = _prompt_prefix_messages(
        [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Answer 1"},
            {"role": "tool", "content": "Tool output 1"},
            {"role": "user", "content": "Turn 2"},
            {"role": "assistant", "content": "Model-specific completion"},
            {"role": "tool", "content": "Trailing tool call"},
        ]
    )
    assert [m["role"] for m in stripped] == ["system", "user", "assistant", "tool", "user"]
    assert stripped[-1]["content"] == "Turn 2"

    # Same prompt answered by two models across DIFFERENT sessions forms 1 complete group,
    # while distinct prompts in the SAME session remain separate groups sharing the same split_key!
    rows: list[dict[str, Any]] = [
        {
            "messages": [
                {"role": "user", "content": "Shared prompt across sessions"},
                {"role": "assistant", "content": "Small answer"},
            ],
            "metadata": {"model": "small", "session_id": "sess-A"},
            "scores": {"quality": 0.7},
        },
        {
            "messages": [
                {"role": "user", "content": "Shared prompt across sessions"},
                {"role": "assistant", "content": "Large answer (different completion!)"},
            ],
            "metadata": {"model": "large", "session_id": "sess-B"},
            "scores": {"quality": 1.0},
        },
        {
            "messages": [
                {"role": "user", "content": "Prompt 1 in same session"},
                {"role": "assistant", "content": "Small reply one"},
            ],
            "metadata": {"model": "small", "session_id": "sess-shared"},
            "scores": {"quality": 0.8},
        },
        {
            "messages": [
                {"role": "user", "content": "Prompt 1 in same session"},
                {"role": "assistant", "content": "Large reply one"},
            ],
            "metadata": {"model": "large", "session_id": "sess-shared"},
            "scores": {"quality": 0.9},
        },
        {
            "messages": [
                {"role": "user", "content": "Prompt 2 in same session"},
                {"role": "assistant", "content": "Small reply two"},
            ],
            "metadata": {"model": "small", "session_id": "sess-shared"},
            "scores": {"quality": 0.6},
        },
        {
            "messages": [
                {"role": "user", "content": "Prompt 2 in same session"},
                {"role": "assistant", "content": "Large reply two"},
            ],
            "metadata": {"model": "large", "session_id": "sess-shared"},
            "scores": {"quality": 0.95},
        },
    ]
    prep = prepare_router_groups(rows, rubric="quality")
    assert len(prep["groups"]) == 3
    assert prep["complete_groups_count"] == 3
    for g in prep["groups"]:
        assert all(m["role"] != "assistant" for m in g.messages)

    shared_sess_groups = [g for g in prep["groups"] if g.split_key == "sess-shared"]
    assert len(shared_sess_groups) == 2
    assert shared_sess_groups[0].group_key != shared_sess_groups[1].group_key

    # When splitting by split_key, both prompts in sess-shared land in the EXACT same fold
    split = group_split_indices(
        [g.split_key for g in prep["groups"]],
        seed=7,
        select_fraction=0.33,
        report_fraction=0.33,
        eligible_for_eval=prep["complete_mask"],
    )
    shared_idxs = [i for i, g in enumerate(prep["groups"]) if g.split_key == "sess-shared"]
    folds_for_shared = {
        fold for fold, idxs in split.items() for si in shared_idxs if si in idxs
    }
    assert len(folds_for_shared) == 1

    # Unscaled numeric scores outside [0, 1] raise ActuatorRefusal unless score_range is set
    unscaled_rows = [
        {"messages": [{"role": "user", "content": "Rate me"}], "scores": {"small": 4, "large": 5}},
    ]
    with pytest.raises(ActuatorRefusal):
        prepare_router_groups(unscaled_rows)
    scaled = prepare_router_groups(unscaled_rows, score_range=(1.0, 5.0))
    assert scaled["groups"][0].scores == {"small": pytest.approx(0.75), "large": pytest.approx(1.0)}

    # Configured rubric missing on a row skips that observation (never averages unrelated scores)
    rubric_rows = [
        {
            "messages": [{"role": "user", "content": "Q1"}],
            "metadata": {"model": "small"},
            "scores": {"accuracy": 1.0, "unrelated": 0.1},
        },
        {
            "messages": [{"role": "user", "content": "Q1"}],
            "metadata": {"model": "large"},
            "scores": {"accuracy": 0.9},
        },
        {
            "messages": [{"role": "user", "content": "Q2"}],
            "metadata": {"model": "small"},
            "scores": {"unrelated": 0.5},  # missing configured 'accuracy' -> MUST be skipped!
        },
    ]
    r_prep = prepare_router_groups(rubric_rows, rubric="accuracy")
    assert len(r_prep["groups"]) == 1
    assert r_prep["groups"][0].scores == {"small": pytest.approx(1.0), "large": pytest.approx(0.9)}


def test_decision_state_unwrap_ordinal_refusal_and_row_nll_clustering() -> None:
    # state={"messages": [...]} unwraps identically to [...]
    turns = [
        {"role": "system", "content": "You are support."},
        {"role": "user", "content": "Refund my order"},
    ]
    assert _format_state_text({"messages": turns}) == _format_state_text(turns)
    # Mapping with extra keys is NOT unwrapped (stays canonical JSON)
    assert _format_state_text({"messages": turns, "ticket_id": 42}).startswith("{")

    # Out-of-range ordinal label raises ActuatorRefusal (never positional fallback)
    q_spec = {"type": "score", "options": ["1", "2", "3"], "levels": [1, 2, 3]}
    assert _encode_target("urgency", q_spec, 1) == 0.0
    assert _encode_target("urgency", q_spec, "3") == 2.0
    with pytest.raises(ActuatorRefusal):
        _encode_target("urgency", q_spec, 0)
    with pytest.raises(ActuatorRefusal):
        _encode_target("urgency", q_spec, 4)
    with pytest.raises(ActuatorRefusal):
        _encode_target("urgency", q_spec, True)

    text_levels = {"type": "score", "options": ["low", "mid", "high"], "levels": ["low", "mid", "high"]}
    assert _encode_target("sev", text_levels, "mid") == 1.0
    with pytest.raises(ActuatorRefusal):
        _encode_target("sev", text_levels, 0)

    # Multi-question report-fold NLLs clustered per row_idx (mean across answered questions)
    before, after = _cluster_paired_row_nlls(
        {10: [0.6, 1.0], 20: [0.4], 30: [0.8, 0.4, 0.6]},
        {10: [0.2, 0.4], 20: [0.1], 30: [0.2, 0.2, 0.2]},
    )
    assert len(before) == 3
    assert len(after) == 3
    assert before == [pytest.approx(0.8), pytest.approx(0.4), pytest.approx(0.6)]
    assert after == [pytest.approx(0.3), pytest.approx(0.1), pytest.approx(0.2)]


def test_bundle_integrity_traversal_symlink_eager_contract_and_no_failopen(tmp_path: Path) -> None:
    # Path traversal, symlinks, and missing config_file/head_file in manifest
    bundle = _make_router_bundle(tmp_path / "trav")
    m_path = bundle / BUNDLE_MANIFEST_FILENAME
    m_doc = json.loads(m_path.read_text(encoding="utf-8"))

    # Path traversal in files map
    bad_trav = dict(m_doc)
    bad_trav["files"] = {**m_doc["files"], "../escape.txt": "0" * 64}
    m_path.write_text(json.dumps(bad_trav), encoding="utf-8")
    with pytest.raises(IntegrityError):
        verify_bundle_manifest(bundle)

    # Absolute path in files map
    bad_abs = dict(m_doc)
    bad_abs["files"] = {**m_doc["files"], "/etc/passwd": "0" * 64}
    m_path.write_text(json.dumps(bad_abs), encoding="utf-8")
    with pytest.raises(IntegrityError):
        verify_bundle_manifest(bundle)

    # Missing head_file from hashed files map
    bad_missing = dict(m_doc)
    bad_missing["files"] = {k: v for k, v in m_doc["files"].items() if k != m_doc["head_file"]}
    m_path.write_text(json.dumps(bad_missing), encoding="utf-8")
    with pytest.raises(IntegrityError):
        verify_bundle_manifest(bundle)

    # Restore valid manifest and test symlink escaping bundle_dir
    sym_bundle = _make_router_bundle(tmp_path / "sym")
    outside = tmp_path / "outside.json"
    outside.write_text((sym_bundle / "router_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (sym_bundle / "router_config.json").unlink()
    (sym_bundle / "router_config.json").symlink_to(outside)
    with pytest.raises(IntegrityError):
        verify_bundle_manifest(sym_bundle)

    # Verify include_bytes=True returns exact verified file bytes
    ok_bundle = _make_router_bundle(tmp_path / "ok")
    verified = verify_bundle_manifest(ok_bundle, expected_kind="router", include_bytes=True)
    assert "verified_files" in verified
    assert verified["verified_files"]["router_config.json"] == (ok_bundle / "router_config.json").read_bytes()

    # Missing fingerprint in decision_config.json / router_config.json -> ContractMismatch
    dec_nofp = _make_decision_bundle(tmp_path / "dec_nofp")
    dec_cfg = json.loads((dec_nofp / "decision_config.json").read_text(encoding="utf-8"))
    del dec_cfg["fingerprint"]
    (dec_nofp / "decision_config.json").write_text(json.dumps(dec_cfg), encoding="utf-8")
    write_bundle_manifest(
        dec_nofp,
        kind="decision",
        config_filename="decision_config.json",
        head_filename="decision_head.safetensors",
        eval_report_filename="eval_report.json",
        split_manifest_sha256=sha256_json({"s": 1}),
        base_model="Qwen/Qwen3-0.6B",
    )
    with pytest.raises(ContractMismatch):
        open_decision(dec_nofp)

    rtr_nofp = _make_router_bundle(tmp_path / "rtr_nofp")
    rtr_cfg = json.loads((rtr_nofp / "router_config.json").read_text(encoding="utf-8"))
    del rtr_cfg["fingerprint"]
    (rtr_nofp / "router_config.json").write_text(json.dumps(rtr_cfg), encoding="utf-8")
    write_bundle_manifest(
        rtr_nofp,
        kind="router",
        config_filename="router_config.json",
        head_filename="router_head.safetensors",
        eval_report_filename="eval_report.json",
        split_manifest_sha256=sha256_json({"s": 1}),
        base_model="Qwen/Qwen3-0.6B",
    )
    with pytest.raises(ContractMismatch):
        open_router(rtr_nofp)

    # Eager validation of invalid head temperature in DecisionHandle.__init__
    dec_badtemp = _make_decision_bundle(tmp_path / "dec_badtemp")
    dec_cfg2 = json.loads((dec_badtemp / "decision_config.json").read_text(encoding="utf-8"))
    dec_cfg2["heads"]["escalate"]["temperature"] = -1.0
    (dec_badtemp / "decision_config.json").write_text(json.dumps(dec_cfg2), encoding="utf-8")
    write_bundle_manifest(
        dec_badtemp,
        kind="decision",
        config_filename="decision_config.json",
        head_filename="decision_head.safetensors",
        eval_report_filename="eval_report.json",
        split_manifest_sha256=sha256_json({"s": 1}),
        base_model="Qwen/Qwen3-0.6B",
    )
    with pytest.raises(IntegrityError):
        open_decision(dec_badtemp)

    # Eager validation of router fc2 output dimension != len(candidates)
    rtr_baddim = _make_router_bundle(tmp_path / "rtr_baddim")
    bad_tensors = st_np.load((rtr_baddim / "router_head.safetensors").read_bytes())
    bad_tensors["fc2.weight"] = np.zeros((3, 3), dtype=np.float32)  # 3 != 2 candidates
    bad_tensors["fc2.bias"] = np.zeros((3,), dtype=np.float32)
    st_np.save_file(bad_tensors, str(rtr_baddim / "router_head.safetensors"))
    write_bundle_manifest(
        rtr_baddim,
        kind="router",
        config_filename="router_config.json",
        head_filename="router_head.safetensors",
        eval_report_filename="eval_report.json",
        split_manifest_sha256=sha256_json({"s": 1}),
        base_model="Qwen/Qwen3-0.6B",
    )
    with pytest.raises(ContractMismatch):
        open_router(rtr_baddim)

    # ContractMismatch from backbone reload / hidden_size drift NEVER fails open!
    rtr_handle = open_router(ok_bundle)
    with (
        patch(
            "actuator.adapters.specialist.router.load_router_backbone",
            side_effect=ContractMismatch("chat_template_sha256 drift", errors=("drift",)),
        ),
        pytest.raises(ContractMismatch),
    ):
        rtr_handle.select({"messages": [{"role": "user", "content": "hi"}]}, strict=False)

    # Hidden-size mismatch during forward raises ContractMismatch even with strict=False
    rtr_wrong_h = open_router(
        ok_bundle,
        feature_extractor=lambda _msgs: np.zeros((99,), dtype=np.float32),
    )
    with pytest.raises(ContractMismatch):
        rtr_wrong_h.select({"messages": [{"role": "user", "content": "hi"}]}, strict=False)

    dec_ok = _make_decision_bundle(tmp_path / "dec_ok")
    dec_handle = open_decision(dec_ok)
    with (
        patch(
            "actuator.adapters.specialist.decision.load_decision_backbone",
            side_effect=ContractMismatch("tokenizer_fingerprint drift", errors=("drift",)),
        ),
        pytest.raises(ContractMismatch),
    ):
        dec_handle.decide("test", default={"escalate": False, "queue": "billing", "urgency": 1})
